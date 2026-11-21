#!/usr/bin/env python3
"""Comprehensive tests for AUDIT-003 (waveform status & reduced-charge state machine)
and AUDIT-004 (64-bit event IDs, duplicate keys, corrupt payload, BCID mismatch,
counter resets / out-of-order / multi-threaded RAW files, and 80 pC shifted window).

Tests both:
  1. C++ ReducedChargePolicy unit matrix via ROOT cling (status bits 0,1,2,4,8,16,32,64,128,256,512,516,528,-1,1024).
  2. Real compiled `./build/raw_reduced_charge_dumper` on synthetic binary FASER `.raw` files:
     - 64-bit event counter separation: `e = 100` vs `e + 2^32 = 4294967396`
     - Exact Stage 218 80 pC pulse (166–174 ns) under nominal reference (160 ns -> 80.0 pC)
       vs shifted PS reference (160 - 40.295 ns -> 0 pC -> flagged kExactZeroBug, q35=NaN, valid=0)
     - Negative/sentinel localtime (-1.0 ns on digitizer 2 status=512 -> rejected BEFORE +16 ns shift!)
     - Corrupt digitizer payload (`eventSizeNoHdr % nChActive != 0`) -> header_found=1, payload_valid=0, found=0, q35=NaN
     - BCID mismatch between RAW and PHYS -> kBcidMismatch, found=0, q35=NaN
     - Run number mismatch in 24-bit RAW header -> kRunMismatch, found=0, q35=NaN
     - ADC saturation (`status=4` / `516`) -> kSaturated preserved
     - Out-of-order / counter-reset multi-file RAW directory with `-j 4` threads ->
       recovers out-of-order event 500 AND catches duplicate RAW hit on event 1001 (`kDuplicateKey`, found=0)
  3. Real compiled `./build/analysis` reading the 64-bit aux output + duplicate aux keys:
     - Distinguishes `e = 100` vs `e + 2^32 = 4294967396` with zero collision
     - Detects duplicate `(run, eventID)` keys on load and marks them FAIL-CLOSED (no silent overwrite)
     - Fails closed on BCID mismatch between PHYS and aux
"""

from __future__ import annotations

import array
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import ROOT
import yaml

REPO_DIR = Path(__file__).resolve().parents[2]
INCLUDE_DIR = REPO_DIR / "AnalysisZipFramework" / "include"
CONFIG_DIR = REPO_DIR / "AnalysisZipFramework" / "config"
BUILD_DIR = REPO_DIR / "build"
DUMPER_BIN = BUILD_DIR / "raw_reduced_charge_dumper"
ANALYSIS_BIN = BUILD_DIR / "analysis"

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from test_analysis_blinding_e2e import _make_event_dict, _write_synthetic_root, _write_synthetic_env, _run_analysis, _read_tree_rows


def test_cpp_status_and_state_machine() -> None:
    guard_header = str(INCLUDE_DIR / "TimingBlindingGuard.h")
    assert ROOT.gInterpreter.Declare(f'#include "{guard_header}"'), "Failed to compile TimingBlindingGuard.h"
    rcp = ROOT.ReducedChargePolicy

    # 1) Waveform status bitmask tests: 0, 2, 4, 16, 128, 512, 516, 528 (+ 1, 8, 32, 64, 256, -1, 1024)
    timing_expected = {
        0: True,
        1: False,     # THRESHOLD_FAILED
        2: False,     # SECONDARY (bit 1)
        4: False,     # WAVE_OVERFLOW (bit 2)
        8: False,     # BASELINE_FAILED (bit 3)
        16: False,    # GFIT_FAILED (bit 4 - MUST NOT pass!)
        32: False,    # CBFIT_FAILED (bit 5)
        64: False,    # CLOCK_INVALID (bit 6)
        128: False,   # WAVEFORM_MISSING (bit 7)
        256: False,   # WAVEFORM_INVALID (bit 8)
        512: True,    # TIMING_SHIFTED (bit 9, digitizer 2)
        516: False,   # 512 | 4 (digitizer 2 overflow)
        528: False,   # 512 | 16 (digitizer 2 GFIT_FAILED)
        -1: False,    # negative sentinel
        1024: False,  # unknown bit
    }
    for st, exp in timing_expected.items():
        got = bool(rcp.isStrictGoodTimingStatus(st))
        assert got == exp, f"isStrictGoodTimingStatus({st}) = {got}, expected {exp}"

    charge_no_ov_expected = {
        0: True,
        1: True,
        2: True,
        4: False,     # overflow disallowed when allowOverflow=False
        8: False,
        16: True,
        32: True,
        64: False,
        128: False,
        256: False,
        512: True,
        516: False,
        528: True,
        -1: False,
        1024: False,
    }
    for st, exp in charge_no_ov_expected.items():
        got_no_ov = bool(rcp.isGoodChargeWaveformStatus(st, False))
        assert got_no_ov == exp, f"isGoodChargeWaveformStatus({st}, False) = {got_no_ov}, expected {exp}"
        exp_ov = True if st in (4, 516) else exp
        got_ov = bool(rcp.isGoodChargeWaveformStatus(st, True))
        assert got_ov == exp_ov, f"isGoodChargeWaveformStatus({st}, True) = {got_ov}, expected {exp_ov}"

    # 2) EventKey 64-bit collision resistance: e vs e + 2^32
    k1 = rcp.EventKey()
    k1.run = 16023
    k1.eventID = 100
    k2 = rcp.EventKey()
    k2.run = 16023
    k2.eventID = 100 + (1 << 32)
    assert k1 != k2 and k1 < k2, "64-bit EventKey must distinguish e vs e + 2^32"

    # 3) Unified evaluateLayer state machine
    def _eval(**kw):
        inp = rcp.LayerInput()
        for k, v in kw.items():
            setattr(inp, k, v)
        return rcp.evaluateLayer(inp)

    # Normal physical Zone A
    r = _eval(qRaw=5.0, qRedIn=5.0, vnStatus=1)
    assert r.valid and r.zoneA and not r.usedFallback and int(r.reason) == int(rcp.ValidityReason.ValidPhysical)

    # Physical quiet baseline noise (-0.25 pC) with late raw=80 pC -> ValidPhysical Zone A (clamped 0.0)
    r = _eval(qRaw=80.0, qRedIn=-0.25, vnStatus=0)
    assert r.valid and r.zoneA and abs(r.effectiveRedQ) < 1e-6 and int(r.reason) == int(rcp.ValidityReason.ValidPhysical)

    # Explicit sentinel -1.0f -> SentinelNegative, fallback to raw (80 >= 40 -> Zone B; 5 < 40 -> Zone A)
    r = _eval(qRaw=80.0, qRedIn=-1.0, vnStatus=0)
    assert (not r.valid) and (not r.zoneA) and r.usedFallback and int(r.reason) == int(rcp.ValidityReason.SentinelNegative)
    r = _eval(qRaw=5.0, qRedIn=-1.0, vnStatus=1)
    assert (not r.valid) and r.zoneA and r.usedFallback and int(r.reason) == int(rcp.ValidityReason.SentinelNegative)

    # Unphysical negative (-15.0 pC) -> SentinelNegative, NEVER clamped to 0.0!
    r = _eval(qRaw=80.0, qRedIn=-15.0, vnStatus=0)
    assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.SentinelNegative)

    # Exact-zero / raw > 30 pC bug across ALL eras (both Aux and Native)
    for is_aux in (False, True):
        r = _eval(isAuxSource=is_aux, qRaw=80.0, qRedIn=0.0, vnStatus=0)
        assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.ExactZeroHighRawBug)
        assert (int(r.flags) & int(rcp.kExactZeroBug)) != 0

    # Nonfinite qRaw = NaN / +Inf / -Inf -> fail-closed Zone B
    for bad_raw in (float("nan"), float("inf"), float("-inf")):
        r = _eval(qRaw=bad_raw, qRedIn=5.0, vnStatus=0)
        assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.NonFiniteRawCharge)

    # WAVEFORM_MISSING (128) & WAVEFORM_INVALID (256) -> fail-closed Zone B even if qRaw=0
    for bad_st in (128, 256):
        r = _eval(qRaw=0.0, qRedIn=0.0, vnStatus=bad_st)
        assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.BadVetoNuWaveStatus)

    # Saturation flag preserved (status=4 and status=516)
    for sat_st in (4, 516):
        r = _eval(qRaw=200.0, qRedIn=180.0, vnStatus=sat_st)
        assert r.valid and (not r.zoneA) and r.saturated and (int(r.flags) & int(rcp.kSaturated)) != 0

    # Aux duplicate key, BCID mismatch, & missing aux key -> fail-closed even if qRaw=5
    r = _eval(isAuxSource=True, auxDuplicateConflict=True, qRaw=5.0, qRedIn=5.0)
    assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.AuxDuplicateKey)
    r = _eval(isAuxSource=True, auxBcidMismatch=True, qRaw=5.0, qRedIn=5.0)
    assert (not r.valid) and (not r.zoneA) and int(r.reason) == int(rcp.ValidityReason.AuxBcidOrRunMismatch)
    r = _eval(isAuxSource=True, auxFound=False, longTracks=1, qRaw=5.0, qRedIn=-1.0)
    assert (not r.valid) and (not r.zoneA) and abs(r.effectiveRedQ - (-99999.0)) < 1e-3 and int(r.reason) == int(rcp.ValidityReason.AuxMissingKey)
    r = _eval(isAuxSource=True, auxFound=False, longTracks=0, qRaw=5.0, qRedIn=-1.0)
    assert (not r.valid) and r.zoneA and abs(r.effectiveRedQ - (-1.0)) < 1e-3 and int(r.reason) == int(rcp.ValidityReason.NoLongTrackSkipped)

    print("PASS C++ ReducedChargePolicy status bits & state-machine unit tests")


def _build_digitizer_payload(
    *,
    ch_mask: int,
    ch_waveforms_mv: dict[int, np.ndarray],
    baseline_mv: float = 1000.0,
    range_v: float = 2.0,
    corrupt_size_mod: bool = False,
) -> bytes:
    """Build a valid (or intentionally corrupt) FASER CAEN digitizer PMT fragment payload."""
    scale = range_v / 16.384  # mV per ADC count
    active_chs = [c for c in range(16) if (ch_mask >> c) & 1]
    assert len(active_chs) > 0
    n_samples = len(next(iter(ch_waveforms_mv.values())))
    assert n_samples % 2 == 0
    words_per_ch = n_samples // 2

    words = []
    for c in active_chs:
        wave_mv = ch_waveforms_mv.get(c, np.zeros(n_samples, dtype=np.float64))
        # waveMv = baseline - scale * adc  =>  adc = round((baseline - waveMv) / scale)
        adcs = np.clip(np.rint((baseline_mv - wave_mv) / scale), 0, 16383).astype(np.uint16)
        for s in range(0, n_samples, 2):
            w = int(adcs[s]) | (int(adcs[s + 1]) << 16)
            words.append(w)

    if corrupt_size_mod:
        # Append 1 stray 32-bit word so eventSizeNoHdr % nChActive != 0 (requires nChActive >= 2)
        words.append(0xDEADBEEF)

    event_size = 4 + len(words)
    w0 = event_size & 0x0FFFFFFF
    w1 = ch_mask & 0xFF
    w2 = ((ch_mask >> 8) & 0xFF) << 24
    w3 = 0
    hdr = struct.pack("<4I", w0, w1, w2, w3)
    body = struct.pack(f"<{len(words)}I", *words)
    return hdr + body


def _pack_raw_event_exact(
    *,
    run: int,
    event_counter: int,
    bc_id: int,
    pmt_payload: bytes,
) -> bytes:
    """Exact 44-byte RawEventHeader + 36-byte RawFragmentHeader matching DAQFormats.hpp."""
    frag_hdr = struct.pack(
        "<BBHHHIIQHHQ",
        0xAA, 0, 0, 1, 36, len(pmt_payload), 0x00040000, event_counter, bc_id, 0, 0
    )
    assert len(frag_hdr) == 36
    ev_payload = frag_hdr + pmt_payload
    r0, r1, r2 = run & 0xFF, (run >> 8) & 0xFF, (run >> 16) & 0xFF
    ev_hdr = struct.pack(
        "<BBHBBHIBBBBQQHHQ",
        0xBB, 0, 0, 1, 0, 44, len(ev_payload), 1, r0, r1, r2, event_counter, event_counter, bc_id, 0, 0
    )
    assert len(ev_hdr) == 44
    return ev_hdr + ev_payload


def _write_phys_for_dumper(path: Path, rows: list[dict], *, use_u64: bool = True) -> None:
    f = ROOT.TFile(str(path), "RECREATE")
    t = ROOT.TTree("nt", "synthetic phys for dumper")

    run_b = array.array("i", [0])
    evt_b = array.array("Q" if use_u64 else "i", [0])
    bcid_b = array.array("i", [0])
    ltrk_b = array.array("i", [1])
    t.Branch("run", run_b, "run/I")
    t.Branch("eventID", evt_b, "eventID/l" if use_u64 else "eventID/I")
    t.Branch("BCID", bcid_b, "BCID/I")
    t.Branch("longTracks", ltrk_b, "longTracks/I")

    fcols = [
        "VetoNu0_baseline", "VetoNu1_baseline",
        "VetoNu0_raw_charge", "VetoNu1_raw_charge",
        "Veto20_localtime", "Veto21_localtime",
        "Preshower0_localtime", "Preshower1_localtime",
        "Timing0_localtime", "Timing1_localtime", "Timing2_localtime", "Timing3_localtime",
    ]
    icols = [
        "VetoNu0_status", "VetoNu1_status",
        "Veto20_status", "Veto21_status",
        "Preshower0_status", "Preshower1_status",
        "Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status",
    ]
    fb = {c: array.array("f", [0.0]) for c in fcols}
    ib = {c: array.array("i", [0]) for c in icols}
    for c, b in fb.items():
        t.Branch(c, b, f"{c}/F")
    for c, b in ib.items():
        t.Branch(c, b, f"{c}/I")

    for r in rows:
        run_b[0] = int(r["run"])
        evt_b[0] = int(r["eventID"])
        bcid_b[0] = int(r.get("BCID", 100))
        ltrk_b[0] = int(r.get("longTracks", 1))
        for c in fcols:
            fb[c][0] = float(r.get(c, float("nan")))
        for c in icols:
            ib[c][0] = int(r.get(c, -1))
        t.Fill()
    t.Write()
    f.Close()


def test_raw_dumper_and_64bit_aux_e2e() -> None:
    assert DUMPER_BIN.exists(), f"Build raw_reduced_charge_dumper first: {DUMPER_BIN} not found"
    assert ANALYSIS_BIN.exists(), f"Build analysis first: {ANALYSIS_BIN} not found"

    rcp = ROOT.ReducedChargePolicy
    with tempfile.TemporaryDirectory(prefix="test_raw_aux_") as td:
        tmp = Path(td)
        run = 16023
        n_samples = 324  # 2 ns ticks -> 0..646 ns (baseLo = (200 - 35)/2 - 20 = 62 -> t=124..324 ns)
        t_ns = np.arange(n_samples) * 2.0

        # Stage 218 exact 80 pC pulse at 166..174 ns (5 samples * 400 mV * 0.04 pC/mV = 80.0 pC)
        pulse_80pc = np.where((t_ns >= 166.0) & (t_ns <= 174.0), 400.0, 0.0)
        # Quiet 5 pC pulse at 166..174 ns (5 samples * 25 mV * 0.04 = 5.0 pC)
        pulse_5pc = np.where((t_ns >= 166.0) & (t_ns <= 174.0), 25.0, 0.0)

        # Two-channel mask (ch 4 and ch 5 -> 0b110000 = 0x30)
        ch_mask = (1 << 4) | (1 << 5)
        pay_5_5 = _build_digitizer_payload(ch_mask=ch_mask, ch_waveforms_mv={4: pulse_5pc, 5: pulse_5pc})
        pay_80_80 = _build_digitizer_payload(ch_mask=ch_mask, ch_waveforms_mv={4: pulse_80pc, 5: pulse_80pc})
        pay_corrupt = _build_digitizer_payload(ch_mask=ch_mask, ch_waveforms_mv={4: pulse_80pc, 5: pulse_80pc}, corrupt_size_mod=True)

        # 64-bit event IDs: e = 100 vs e + 2^32 = 4294967396
        eid_lo = 100
        eid_hi = 100 + (1 << 32)
        eid_shifted = 200      # 80 pC pulse with PS reference shifted early by 40.295 ns -> 0 pC -> ExactZeroBug
        eid_neg_lt = 300       # Negative sentinel localtime (-1.0 on dig2 status=512) -> expectedTimeValid=0, found=0
        eid_corrupt = 400      # Corrupt digitizer payload (eventSizeNoHdr % nChActive != 0) -> header_found=1, payload_valid=0, found=0
        eid_bcid_mis = 450     # BCID mismatch (RAW=111, PHYS=222) -> bcid_mismatch=1, found=0
        eid_run_mis = 460      # Run mismatch (RAW=16024, PHYS=16023) -> run_mismatch=1, found=0
        eid_sat = 470          # Saturated VetoNu0 (status=4) -> kSaturated set, valid charge preserved
        eid_out_of_order = 500 # Lives in raw file 00001 AFTER a counter reset -> recovered by pass 2!
        eid_dup_reset = 1001   # Appears in BOTH raw file 00000 AND raw file 00001 (counter reset collision!) -> kDuplicateKey, found=0
        eid_normal_tail = 2000 # Lives in raw file 00002

        # Nominal vvDiff for run 16023 (CaloNu) is 35.783 ns; vpDiff is 53.512 ns
        # So Veto2_localtime = 160.0 + 35.783 = 195.783 ns -> expectedTime = 160.0 ns -> expLim = 195.0 ns (includes 166..174 ns -> 80 pC!)
        # For shifted PS: Preshower0_localtime = (160.0 - 40.295) + 53.512 = 173.217 ns -> expectedTime = 119.705 ns -> expLim = 154.705 ns (< 166 ns -> 0 pC!)
        phys_rows = [
            dict(run=run, eventID=eid_lo, BCID=100, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=5.0, VetoNu1_raw_charge=5.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_hi, BCID=101, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_shifted, BCID=102, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=4,  # Veto2 saturated -> falls back to PS!
                 Preshower0_localtime=173.217, Preshower0_status=0),
            dict(run=run, eventID=eid_neg_lt, BCID=103, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=-1.0, Veto20_status=512,  # Negative sentinel on dig2! Must NOT become +15 ns!
                 Preshower0_localtime=-999.0, Preshower0_status=0,
                 Timing0_localtime=0.0, Timing0_status=0),
            dict(run=run, eventID=eid_corrupt, BCID=104, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_bcid_mis, BCID=222, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_run_mis, BCID=106, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_sat, BCID=107, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=4, VetoNu1_status=516,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_out_of_order, BCID=108, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_dup_reset, BCID=109, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=80.0, VetoNu1_raw_charge=80.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
            dict(run=run, eventID=eid_normal_tail, BCID=110, VetoNu0_baseline=1000.0, VetoNu1_baseline=1000.0,
                 VetoNu0_raw_charge=5.0, VetoNu1_raw_charge=5.0, VetoNu0_status=0, VetoNu1_status=0,
                 Veto20_localtime=195.783, Veto20_status=0),
        ]

        # Name PHYS file as segment 00000 so pass 1 scans 00000 + neighbor 00001, and pass 2 handles 00002 / counter reset!
        phys_path = tmp / f"Faser-Physics-{run:06d}-00000-00000-r0022-PHYS.root"
        _write_phys_for_dumper(phys_path, phys_rows, use_u64=True)

        raw_dir = tmp / "raw"
        raw_dir.mkdir()
        # File 00000: events 100, 200, 300, 400, 450, 460, 470, 1001
        raw0 = b"".join([
            _pack_raw_event_exact(run=run, event_counter=eid_lo, bc_id=100, pmt_payload=pay_5_5),
            _pack_raw_event_exact(run=run, event_counter=eid_shifted, bc_id=102, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_neg_lt, bc_id=103, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_corrupt, bc_id=104, pmt_payload=pay_corrupt),
            _pack_raw_event_exact(run=run, event_counter=eid_bcid_mis, bc_id=111, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run + 1, event_counter=eid_run_mis, bc_id=106, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_sat, bc_id=107, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_dup_reset, bc_id=109, pmt_payload=pay_80_80),
        ])
        (raw_dir / f"Faser-Physics-{run:06d}-00000.raw").write_bytes(raw0)

        # File 00001 (NOT initially in segment 00000 alone, or scanned as neighbor): counter reset to 500 + duplicate 1001!
        # Put 00001 as normal tail and put counter-reset file at 00002 so pass 2 MUST discover it!
        raw1 = b"".join([
            _pack_raw_event_exact(run=run, event_counter=eid_normal_tail, bc_id=110, pmt_payload=pay_5_5),
        ])
        (raw_dir / f"Faser-Physics-{run:06d}-00001.raw").write_bytes(raw1)

        # File 00002 (NOT in pass-1 segment 00000..00001!): counter reset starts at 500 (< 2000),
        # contains out-of-order eid_out_of_order=500, duplicate collision eid_dup_reset=1001, AND 64-bit eid_hi=100+2^32!
        raw2 = b"".join([
            _pack_raw_event_exact(run=run, event_counter=eid_out_of_order, bc_id=108, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_dup_reset, bc_id=109, pmt_payload=pay_80_80),
            _pack_raw_event_exact(run=run, event_counter=eid_hi, bc_id=101, pmt_payload=pay_80_80),
        ])
        (raw_dir / f"Faser-Physics-{run:06d}-00002.raw").write_bytes(raw2)

        aux_out = tmp / "aux_out.root"
        cmd = [
            str(DUMPER_BIN),
            "--run", str(run),
            "--phys-files", str(phys_path),
            "--raw-dir", str(raw_dir),
            "--cond-db", str(tmp / "nonexistent_use_defaults.db"),
            "--threads", "4",
            "--max-missing-frac", "1.0",
            "-o", str(aux_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"raw_reduced_charge_dumper failed:\n{proc.stdout}\n{proc.stderr}"

        fa = ROOT.TFile.Open(str(aux_out), "READ")
        tree = fa.Get("tree")
        sum_t = fa.Get("rc_summary")
        assert tree is not None and sum_t is not None
        assert tree.GetLeaf("event").GetTypeName() == "ULong64_t", "Aux output 'event' branch MUST be 64-bit ULong64_t!"

        by_evt = {}
        for i in range(tree.GetEntries()):
            tree.GetEntry(i)
            by_evt[int(tree.event)] = (
                float(tree.myVetoNu0_rawCharge35),
                float(tree.myVetoNu1_rawCharge35),
                int(tree.rc_bcid),
                int(tree.rc_flags_vn0),
                int(tree.rc_flags_vn1),
            )

        sum_t.GetEntry(0)
        summary = {
            "n_target": int(sum_t.n_target),
            "n_header_found": int(sum_t.n_header_found),
            "n_payload_valid": int(sum_t.n_payload_valid),
            "n_expected_time_valid": int(sum_t.n_expected_time_valid),
            "n_found": int(sum_t.n_found),
            "n_vn0_charge_valid": int(sum_t.n_vn0_charge_valid),
            "n_vn1_charge_valid": int(sum_t.n_vn1_charge_valid),
            "n_vn0_saturated": int(sum_t.n_vn0_saturated),
            "n_vn1_saturated": int(sum_t.n_vn1_saturated),
            "n_dup_raw_conflict": int(sum_t.n_dup_raw_conflict),
            "n_bcid_mismatch": int(sum_t.n_bcid_mismatch),
            "n_run_mismatch": int(sum_t.n_run_mismatch),
            "n_payload_corrupt": int(sum_t.n_payload_corrupt),
        }
        fa.Close()

        # Verify EVERY single event outcome
        # 1) 64-bit separation: eid_lo = 100 (5.0 pC) vs eid_hi = 100 + 2^32 (80.0 pC)
        q0, q1, bc, f0, f1 = by_evt[eid_lo]
        assert abs(q0 - 5.0) < 0.1 and abs(q1 - 5.0) < 0.1 and bc == 100 and (f0 & int(rcp.kChargeValid)) != 0
        q0, q1, bc, f0, f1 = by_evt[eid_hi]
        assert abs(q0 - 80.0) < 0.1 and abs(q1 - 80.0) < 0.1 and bc == 101 and (f0 & int(rcp.kChargeValid)) != 0

        # 2) Stage 218 shifted 80 pC pulse (40.295 ns early PS) -> exact-zero bug detected -> q35=NaN, kExactZeroBug set, kChargeValid=0
        q0, q1, _, f0, _ = by_evt[eid_shifted]
        assert math.isnan(q0) and math.isnan(q1)
        assert (f0 & int(rcp.kExactZeroBug)) != 0 and (f0 & int(rcp.kChargeValid)) == 0

        # 3) Negative sentinel localtime (-1.0 with status=512) -> expectedTimeValid=0, q35=NaN
        q0, q1, _, f0, _ = by_evt[eid_neg_lt]
        assert math.isnan(q0) and (f0 & int(rcp.kExpectedTimeValid)) == 0 and (f0 & int(rcp.kChargeValid)) == 0

        # 4) Corrupt payload (eventSizeNoHdr % nChActive != 0) -> headerFound=1, payloadValid=0, q35=NaN
        q0, q1, _, f0, _ = by_evt[eid_corrupt]
        assert math.isnan(q0) and (f0 & int(rcp.kHeaderFound)) != 0 and (f0 & int(rcp.kPayloadValid)) == 0

        # 5) BCID mismatch -> kBcidMismatch, q35=NaN
        q0, _, _, f0, _ = by_evt[eid_bcid_mis]
        assert math.isnan(q0) and (f0 & int(rcp.kBcidMismatch)) != 0

        # 6) Run mismatch -> kRunMismatch, q35=NaN
        q0, _, _, f0, _ = by_evt[eid_run_mis]
        assert math.isnan(q0) and (f0 & int(rcp.kRunMismatch)) != 0

        # 7) Saturation (status 4 / 516) -> kSaturated preserved + 80 pC charge computed
        q0, q1, _, f0, f1 = by_evt[eid_sat]
        assert abs(q0 - 80.0) < 0.1 and (f0 & int(rcp.kSaturated)) != 0 and (f1 & int(rcp.kSaturated)) != 0

        # 8) Out-of-order event 500 recovered by hardened pass 2 -> 80 pC!
        q0, q1, _, f0, _ = by_evt[eid_out_of_order]
        assert abs(q0 - 80.0) < 0.1 and (f0 & int(rcp.kChargeValid)) != 0

        # 9) Duplicate counter-reset collision on 1001 across files 00000 & 00002 -> kDuplicateKey, q35=NaN!
        q0, q1, _, f0, _ = by_evt[eid_dup_reset]
        assert math.isnan(q0) and math.isnan(q1) and (f0 & int(rcp.kDuplicateKey)) != 0 and (f0 & int(rcp.kChargeValid)) == 0

        # Verify summary counters strictly separate header_found / payload_valid / expected_time_valid / found / errors
        assert summary["n_target"] == 11
        assert summary["n_header_found"] == 11
        assert summary["n_expected_time_valid"] == 10   # all except eid_neg_lt
        assert summary["n_payload_corrupt"] == 1        # eid_corrupt
        assert summary["n_bcid_mismatch"] == 1          # eid_bcid_mis
        assert summary["n_run_mismatch"] == 1           # eid_run_mis
        assert summary["n_dup_raw_conflict"] == 1       # eid_dup_reset
        assert summary["n_vn0_saturated"] == 1 and summary["n_vn1_saturated"] == 1
        # Strictly valid found events: eid_lo, eid_hi, eid_shifted(payload+exp ok, charge_valid=0!), eid_sat, eid_out_of_order, eid_normal_tail = 6
        assert summary["n_found"] == 6, f"Unexpected n_found={summary['n_found']} ({summary})"
        # Strictly charge-valid layers: eid_lo, eid_hi, eid_sat, eid_out_of_order, eid_normal_tail = 5 (eid_shifted excluded by kExactZeroBug!)
        assert summary["n_vn0_charge_valid"] == 5 and summary["n_vn1_charge_valid"] == 5, f"Unexpected charge_valid ({summary})"
        print(f"PASS raw_reduced_charge_dumper 64-bit / shifted-80pC / corrupt / BCID / run / counter-reset tests: {summary}")

        # ── Now feed 64-bit events + duplicate aux keys directly into ./build/analysis ──
        grl_yaml, out_yaml, calib_dir = _write_synthetic_env(tmp)
        in_dir = tmp / "an_in"
        aux_dir = tmp / "an_aux"
        in_dir.mkdir()
        aux_dir.mkdir()

        # Run in --isAsimov mode with aux files to inspect all defined columns cleanly without blinding filter
        # (and test DATA mode separately for duplicate/BCID fail-closed!)
        an_events = [
            # Event e = 100 (64-bit): aux has 5.0 pC -> Zone A
            _make_event_dict(run=run, eventID=eid_lo, BCID=100, vn0_raw=80.0, vn1_raw=80.0, vn0_st=0, vn1_st=0),
            # Event e + 2^32: aux has 80.0 pC -> Zone B (distinct from e=100!)
            _make_event_dict(run=run, eventID=eid_hi, BCID=101, vn0_raw=80.0, vn1_raw=80.0, vn0_st=0, vn1_st=0),
            # Event 777: duplicate key in aux file -> MUST fail closed (AuxLookupSuccess=false, VetoNu0_zone_a=false, rc_reason=AuxDuplicateKey)!
            _make_event_dict(run=run, eventID=777, BCID=120, vn0_raw=5.0, vn1_raw=5.0, vn0_st=1, vn1_st=1),
            # Event 888: BCID mismatch (PHYS BCID=222, aux rc_bcid=111) -> MUST fail closed (AuxLookupSuccess=false, rc_reason=AuxBcidOrRunMismatch)!
            _make_event_dict(run=run, eventID=888, BCID=222, vn0_raw=5.0, vn1_raw=5.0, vn0_st=1, vn1_st=1),
            # Event 999: missing aux entry with longTracks=1 -> MUST fail closed (effectiveRedQ=-99999.0, AuxLookupSuccess=false, rc_reason=AuxMissingKey)!
            _make_event_dict(run=run, eventID=999, BCID=130, vn0_raw=5.0, vn1_raw=5.0, vn0_st=1, vn1_st=1),
        ]
        _write_synthetic_root(in_dir / "main64.root", an_events, include_native_redq=False, use_u64_event_id=True)

        # Build aux tree containing eid_lo (5 pC), eid_hi (80 pC), TWO conflicting entries for 777, and BCID-mismatched 888
        fa2 = ROOT.TFile(str(aux_dir / "aux64.root"), "RECREATE")
        ta2 = ROOT.TTree("tree", "aux64")
        r_b = array.array("i", [run])
        e_b = array.array("Q", [0])
        q0_b = array.array("f", [0.0])
        q1_b = array.array("f", [0.0])
        bc_b = array.array("H", [0])
        ta2.Branch("run", r_b, "run/I")
        ta2.Branch("event", e_b, "event/l")
        ta2.Branch("myVetoNu0_rawCharge35", q0_b, "myVetoNu0_rawCharge35/F")
        ta2.Branch("myVetoNu1_rawCharge35", q1_b, "myVetoNu1_rawCharge35/F")
        ta2.Branch("rc_bcid", bc_b, "rc_bcid/s")

        for eid, q0, q1, bc in [
            (eid_lo, 5.0, 5.0, 100),
            (eid_hi, 80.0, 80.0, 101),
            (777, 5.0, 5.0, 120),
            (777, 90.0, 90.0, 120),   # Duplicate key! Must NOT silently overwrite!
            (888, 5.0, 5.0, 111),     # BCID mismatch vs PHYS 222!
        ]:
            e_b[0] = eid
            q0_b[0] = q0
            q1_b[0] = q1
            bc_b[0] = bc
            ta2.Fill()
        ta2.Write()
        fa2.Close()

        # Pass-all cut YAML to inspect evaluated columns for every event
        inspect_cuts = tmp / "cuts_inspect.yaml"
        inspect_cuts.write_text(yaml.safe_dump({
            "Histograms": [],
            "Cuts": {
                "At least one long track": {"expression": "longTracks > 0"},
            },
        }))
        out_an = tmp / "out_an64.root"
        proc2 = _run_analysis(
            in_dir, aux_dir, out_an,
            cuts_yaml=inspect_cuts,
            defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=calib_dir,
            extra_args=["--isAsimov"],
        )
        assert "duplicate (run, eventID) entries in aux chain" in (proc2.stdout + proc2.stderr)

        fan = ROOT.TFile.Open(str(out_an), "READ")
        nt = fan.Get("nt")
        got = {}
        for i in range(nt.GetEntries()):
            nt.GetEntry(i)
            rsn_raw = nt.VetoNu0_rc_reason
            rsn_int = ord(rsn_raw) if isinstance(rsn_raw, (str, bytes)) else int(rsn_raw)
            got[int(nt.eventID)] = (
                bool(nt.AuxLookupSuccess),
                float(nt.VetoNu0_reduced_charge),
                bool(nt.VetoNu0_zone_a),
                rsn_int,
            )
        fan.Close()

        assert got[eid_lo] == (True, 5.0, True, int(rcp.ValidityReason.ValidPhysical)), f"eid_lo mismatch: {got[eid_lo]}"
        assert got[eid_hi] == (True, 80.0, False, int(rcp.ValidityReason.ValidPhysical)), f"eid_hi mismatch: {got[eid_hi]}"
        assert got[777][0] is False and got[777][2] is False and got[777][3] == int(rcp.ValidityReason.AuxDuplicateKey), f"dup 777 not fail-closed: {got[777]}"
        assert got[888][0] is False and got[888][2] is False and got[888][3] == int(rcp.ValidityReason.AuxBcidOrRunMismatch), f"bcid 888 not fail-closed: {got[888]}"
        assert got[999] == (False, -99999.0, False, int(rcp.ValidityReason.AuxMissingKey)), f"missing 999 not -99999.0f AuxMissingKey: {got[999]}"
        print("PASS Analyis.cxx 64-bit (e vs e+2^32) + duplicate aux fail-closed + BCID cross-check + -99999.0f AuxMissingKey E2E tests")


if __name__ == "__main__":
    test_cpp_status_and_state_machine()
    test_raw_dumper_and_64bit_aux_e2e()
    print("ALL AUDIT-003 & AUDIT-004 RAW/Aux/State-Machine tests PASSED.")
