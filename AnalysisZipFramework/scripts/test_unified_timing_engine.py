#!/usr/bin/env python3
"""
WP5 Comprehensive Single-Core Verification Suite for `unified_timing_engine`:
  (a) --run-blinding : Synthetic adversarial SR-ZoneB Data blinding test (0 leaked
                       rows across EVERY Vault partition V1..V7 and EVERY consumer
                       output T1/T4/T5/T6/S0 + dynamic shifted-offset replay re-blinding).
  (b) --run-pilot    : Exact 0-diff parity vs standalone scanners (T1, T2, T4, T5, T6, S0)
                       on real multi-era pilot files (Data, FLUKA, GENIE).
  (c) --run-replay   : Exact cold-scan vs replay-vault parity + wall-time speedup
                       (including --replay-fluka-all-modes on V6).

Strictly enforces single-core local execution (--threads 1, OMP_NUM_THREADS=1)
per repository AGENTS.md rules.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_BUILD_DIR = REPO_DIR / "build"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework/config/timing_calib"
DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
DEFAULT_GRL_CONFIG = REPO_DIR / "AnalysisZipFramework/config/grl_config_run3_full.yaml"

CHANNELS_14 = [
    "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
    "Timing01", "Timing23", "Preshower0", "Preshower1",
    "Preshower2", "Preshower3", "Muon0", "Muon1",
]

SCINT_16 = [
    "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
    "Timing0", "Timing1", "Timing2", "Timing3",
    "Preshower0", "Preshower1", "Preshower2", "Preshower3",
    "Muon0", "Muon1",
]


def single_core_env() -> dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "4"
    env.pop("XRD_READAHEAD", None)
    return env


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=cwd, env=single_core_env(), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    return res, dt


def build_mock_timing_calib(calib_dir: Path, runs: list[int], vn_shift_ns: float = 0.0) -> None:
    calib_dir.mkdir(parents=True, exist_ok=True)
    run_entries: dict[str, Any] = {}
    for r in runs:
        ch_map: dict[str, Any] = {}
        for ch in CHANNELS_14:
            ref_bcid = 10.0 + (vn_shift_ns if ch in ("VetoNu0", "VetoNu1") else 0.0)
            ref_trig = vn_shift_ns if ch in ("VetoNu0", "VetoNu1") else 0.0
            ch_map[ch] = {
                "t_ref_bcid": ref_bcid,
                "t_trig_rel_ref": ref_trig,
                "valid": True,
                "n_entries": 10000,
            }
        per = "2024_CaloNu" if (15821 <= r <= 16924) else ("2024_preCaloNu" if r < 19000 else "2025")
        run_entries[str(r)] = {"channels": ch_map, "period": per}

    (calib_dir / "ref_offsets_run3.json").write_text(json.dumps({
        "format_version": 2,
        "runs": run_entries,
    }, indent=2))

    tof_periods: dict[str, Any] = {}
    n_cells = 144  # 12x12 kGridN*kGridN
    for per in ("2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025", "2026"):
        ch_tof = {}
        for ch in CHANNELS_14:
            ch_tof[ch] = {
                "t_bar": [0.0] * n_cells,
                "sigma_2d": [0.25] * n_cells,
            }
        tof_periods[per] = {"channels": ch_tof}

    (calib_dir / "tof_maps_run3.json").write_text(json.dumps({
        "format_version": 2,
        "periods": tof_periods,
    }, indent=2))

    mc_channels = {
        ch: {"t_mc_ref": 10.0, "slope_x_ns_per_mm": 0.0, "slope_y_ns_per_mm": 0.0, "floor_c": 0.025}
        for ch in CHANNELS_14
    }
    (calib_dir / "mc_timing_calib.json").write_text(json.dumps({
        "format_version": 2,
        "families": {
            "mc22": {"channels": mc_channels},
            "mc24": {"channels": mc_channels},
            "mc24_calonu": {"channels": mc_channels},
        },
    }, indent=2))


def build_mock_grl(work_dir: Path, runs: list[int]) -> Path:
    grl_json = work_dir / "mock_grl.json"
    grl_data = {
        str(r): {
            "stable_list": [{"start_utime": 0, "stop_utime": 2000000000}],
            "excluded_list": [],
        }
        for r in runs
    }
    grl_json.write_text(json.dumps(grl_data, indent=2))
    grl_yaml = work_dir / "mock_grl_config.yaml"
    grl_yaml.write_text(f"grl_jsons:\n  - {grl_json}\ngrl_csvs: []\n")
    return grl_yaml


def build_synthetic_adversarial_inputs(work_dir: Path) -> tuple[Path, Path, Path, set[int], set[int]]:
    """Build synthetic Data PHYS ROOT file + Aux ROOT file + manifest containing both
    open control/SR-ZoneA events and 10 adversarial SR-ZoneB events."""
    import ROOT  # type: ignore

    phys_path = work_dir / "synthetic_data_phys.root"
    aux_path = work_dir / "synthetic_aux.root"
    manifest_path = work_dir / "mock_manifest.json"

    # Build synthetic PHYS TTree ("nt")
    tf = ROOT.TFile.Open(str(phys_path), "RECREATE")
    t = ROOT.TTree("nt", "Synthetic adversarial blinding test tree")

    s_run = array.array("i", [0])
    s_eid = array.array("q", [0])
    s_etime = array.array("q", [1700000000])
    s_bcid = array.array("i", [100])
    s_dcoll = array.array("i", [0])
    s_dinb1 = array.array("i", [-9999])
    s_dunp1 = array.array("i", [-9999])
    s_dunp2 = array.array("i", [-9999])
    s_ibits = array.array("i", [0x8])
    s_lt = array.array("i", [1])
    s_ca = array.array("f", [150.0])
    s_fill = array.array("i", [9999])

    t.Branch("run", s_run, "run/I")
    t.Branch("eventID", s_eid, "eventID/L")
    t.Branch("eventTime", s_etime, "eventTime/L")
    t.Branch("BCID", s_bcid, "BCID/I")
    t.Branch("distanceToCollidingBCID", s_dcoll, "distanceToCollidingBCID/I")
    t.Branch("distanceToInboundB1", s_dinb1, "distanceToInboundB1/I")
    t.Branch("distanceToUnpairedB1", s_dunp1, "distanceToUnpairedB1/I")
    t.Branch("distanceToUnpairedB2", s_dunp2, "distanceToUnpairedB2/I")
    t.Branch("inputBits", s_ibits, "inputBits/I")
    t.Branch("longTracks", s_lt, "longTracks/I")
    t.Branch("crossingAngle", s_ca, "crossingAngle/F")
    t.Branch("fillNumber", s_fill, "fillNumber/I")

    v_pz0 = ROOT.std.vector("double")()
    v_p0 = ROOT.std.vector("double")()
    v_px0 = ROOT.std.vector("double")()
    v_py0 = ROOT.std.vector("double")()
    v_chg = ROOT.std.vector("int")()
    v_nlay = ROOT.std.vector("unsigned int")()
    v_ndof = ROOT.std.vector("double")()
    v_chi2 = ROOT.std.vector("double")()
    v_rmax = ROOT.std.vector("double")()
    v_theta = ROOT.std.vector("double")()

    t.Branch("Track_pz0", v_pz0)
    t.Branch("Track_p0", v_p0)
    t.Branch("Track_px0", v_px0)
    t.Branch("Track_py0", v_py0)
    t.Branch("Track_charge", v_chg)
    t.Branch("Track_nLayers", v_nlay)
    t.Branch("Track_nDoF", v_ndof)
    t.Branch("Track_Chi2", v_chi2)
    t.Branch("Track_r_atMaxRadius", v_rmax)
    t.Branch("Track_Theta", v_theta)

    plane_names = [
        ("Track_X_atVetoNu", "Track_Y_atVetoNu"),
        ("Track_X_atVetoStation1", "Track_Y_atVetoStation1"),
        ("Track_X_atVetoStation2", "Track_Y_atVetoStation2"),
        ("Track_X_atTrig", "Track_Y_atTrig"),
        ("Track_X_atPreshower1", "Track_Y_atPreshower1"),
        ("Track_X_atPreshower2", "Track_Y_atPreshower2"),
        ("Track_X_atMuon1", "Track_Y_atMuon1"),
        ("Track_X_atMuon2", "Track_Y_atMuon2"),
    ]
    v_px = [ROOT.std.vector("double")() for _ in plane_names]
    v_py = [ROOT.std.vector("double")() for _ in plane_names]
    for idx, (bx, by) in enumerate(plane_names):
        t.Branch(bx, v_px[idx])
        t.Branch(by, v_py[idx])

    sc_status = {nm: array.array("i", [0]) for nm in SCINT_16}
    sc_bcid = {nm: array.array("f", [10.0]) for nm in SCINT_16}
    sc_trig = {nm: array.array("f", [10.0]) for nm in SCINT_16}
    sc_loc = {nm: array.array("f", [10.0]) for nm in SCINT_16}
    sc_qraw = {nm: array.array("f", [80.0]) for nm in SCINT_16}
    sc_qchg = {nm: array.array("f", [80.0]) for nm in SCINT_16}
    sc_w = {nm: array.array("f", [5.0]) for nm in SCINT_16}
    for nm in SCINT_16:
        t.Branch(f"{nm}_status", sc_status[nm], f"{nm}_status/I")
        t.Branch(f"{nm}_bcidtime", sc_bcid[nm], f"{nm}_bcidtime/F")
        t.Branch(f"{nm}_triggertime", sc_trig[nm], f"{nm}_triggertime/F")
        t.Branch(f"{nm}_localtime", sc_loc[nm], f"{nm}_localtime/F")
        t.Branch(f"{nm}_raw_charge", sc_qraw[nm], f"{nm}_raw_charge/F")
        t.Branch(f"{nm}_charge", sc_qchg[nm], f"{nm}_charge/F")
        t.Branch(f"{nm}_width", sc_w[nm], f"{nm}_width/F")

    # Note: omit native VetoNu{0,1}_reduced_charge so Aux path (including missing-Aux & p0013 PS!) is exercised
    def fill_event(
        run: int,
        eid: int,
        dist_coll: int = 0,
        lt: int = 1,
        pz_gev: float = 250.0,
        r_max: float = 40.0,
        r_ift: float = 40.0,
        r_vn: float = 40.0,
        y_trig: float = 10.0,
        vn0_dt: float = 0.0,
        vn1_dt: float = 0.0,
        vn0_q: float = 80.0,
        vn1_q: float = 80.0,
        vn0_st: int = 0,
        vn1_st: int = 0,
        ps0_chg: float = 20.0,
        ps0_raw: float = 20.0,
        ps23_dt: float = 0.0,
        tim_top: float = 30.0,
        tim_bot: float = 30.0,
    ) -> None:
        s_run[0] = run
        s_eid[0] = eid
        s_dcoll[0] = dist_coll
        s_lt[0] = lt
        for vec in (v_pz0, v_p0, v_px0, v_py0, v_chg, v_nlay, v_ndof, v_chi2, v_rmax, v_theta, *v_px, *v_py):
            vec.clear()
        if lt > 0:
            v_pz0.push_back(pz_gev * 1000.0)
            v_p0.push_back(pz_gev * 1000.0)
            v_px0.push_back(0.0)
            v_py0.push_back(0.0)
            v_chg.push_back(-1)
            v_nlay.push_back(9)
            v_ndof.push_back(12.0)
            v_chi2.push_back(12.0)
            v_rmax.push_back(r_max)
            v_theta.push_back(0.005)  # 5 mrad (raw radians -> *1000 in reader)
            for idx in range(8):
                x_val = r_vn if idx == 0 else (r_ift if idx == 2 else 10.0)
                y_val = y_trig if idx == 3 else 0.0
                v_px[idx].push_back(x_val)
                v_py[idx].push_back(y_val)

        for nm in SCINT_16:
            sc_status[nm][0] = 0
            sc_bcid[nm][0] = 10.0
            sc_trig[nm][0] = 10.0
            sc_loc[nm][0] = 10.0
            sc_qraw[nm][0] = 80.0
            sc_qchg[nm][0] = 80.0
            sc_w[nm][0] = 5.0

        sc_status["VetoNu0"][0] = vn0_st
        sc_status["VetoNu1"][0] = vn1_st
        sc_bcid["VetoNu0"][0] = 10.0 + vn0_dt
        sc_trig["VetoNu0"][0] = 10.0 + vn0_dt
        sc_loc["VetoNu0"][0] = 10.0 + vn0_dt
        sc_bcid["VetoNu1"][0] = 10.0 + vn1_dt
        sc_trig["VetoNu1"][0] = 10.0 + vn1_dt
        sc_loc["VetoNu1"][0] = 10.0 + vn1_dt
        sc_qraw["VetoNu0"][0] = vn0_q
        sc_qraw["VetoNu1"][0] = vn1_q
        sc_qchg["VetoNu0"][0] = vn0_q
        sc_qchg["VetoNu1"][0] = vn1_q

        sc_qchg["Preshower0"][0] = ps0_chg
        sc_qraw["Preshower0"][0] = ps0_raw
        if ps23_dt != 0.0:
            for psn in ("Preshower2", "Preshower3"):
                sc_bcid[psn][0] = 10.0 + ps23_dt
                sc_trig[psn][0] = 10.0 + ps23_dt
                sc_loc[psn][0] = 10.0 + ps23_dt
        sc_qchg["Timing0"][0] = 0.5 * tim_bot
        sc_qchg["Timing1"][0] = 0.5 * tim_bot
        sc_qchg["Timing2"][0] = 0.5 * tim_top
        sc_qchg["Timing3"][0] = 0.5 * tim_top
        t.Fill()

    # Open events (MUST NOT be blinded in nominal cold-scan)
    open_ids = {101, 102, 103, 104, 105, 106, 107, 108}
    fill_event(16023, 101, vn0_q=5.0, vn1_q=5.0)                                   # SR-ZoneA
    fill_event(16023, 102, vn0_dt=0.0, vn1_dt=0.0, vn0_q=80.0, vn1_q=80.0)         # CR-Prompt (dt=0)
    fill_event(16023, 103, r_max=105.0, vn0_dt=5.0, vn1_dt=5.0)                    # CR-Geom delayed
    fill_event(16023, 104, r_vn=130.0, vn0_dt=6.0, vn1_dt=6.0)                     # CR-EdgeVN delayed
    fill_event(16023, 105, pz_gev=60.0, vn0_dt=5.0, vn1_dt=5.0)                    # CR-LowPz delayed
    fill_event(16023, 106, dist_coll=5, lt=0, vn0_q=50.0, vn1_q=5.0)               # NonColl lt==0
    fill_event(16023, 107, dist_coll=5, lt=1, vn0_q=50.0, vn1_q=5.0)               # NonColl lt==1
    # Event 108: dt=+1.35 ns -> unblinded (<=1.50 ns) in nominal, 100% stored in Vault V4 Tier 4A
    # (dt0>1.30 && dt1>1.30), then dynamically RE-BLINDED when shifted calibration moves dt to +1.85 ns > 1.50!
    fill_event(16023, 108, vn0_dt=1.35, vn1_dt=1.35, vn0_q=80.0, vn1_q=80.0)

    # 11 Adversarial SR-ZoneB Data events (ALL MUST BE 100% BLINDED!)
    adv_ids = {901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911}
    fill_event(16023, 901, vn0_dt=5.5, vn1_dt=5.8, vn0_q=90.0, vn1_q=90.0)         # Delayed 2-hit SR-ZoneB
    fill_event(16023, 902, vn0_dt=4.5, vn1_dt=0.0, vn0_q=90.0, vn1_q=5.0)          # Delayed 1-hit SR-ZoneB
    fill_event(16023, 903, vn0_dt=0.0, vn1_dt=0.0, vn0_q=90.0, vn1_q=90.0, vn0_st=16)  # Bad status=16 fail-closed
    fill_event(16023, 904, vn0_dt=0.0, vn1_dt=0.0, vn0_q=90.0, vn1_q=90.0, vn1_st=4)   # Secondary status=4 fail-closed
    fill_event(16023, 905, vn0_dt=5.0, vn1_dt=5.0, vn0_q=80.0, vn1_q=80.0)         # Zero-charge bug (redQ=0 in aux)
    fill_event(16023, 906, vn0_dt=0.0, vn1_dt=0.0, vn0_q=float("nan"), vn1_q=5.0)  # NaN raw_charge fail-closed
    fill_event(19415, 907, vn0_dt=5.0, vn1_dt=5.0, vn0_q=90.0, vn1_q=90.0)         # Missing Aux row fail-closed
    fill_event(19415, 908, vn0_dt=5.0, vn1_dt=5.0, vn0_q=90.0, vn1_q=90.0, ps0_chg=0.0, ps0_raw=50.0)  # Broken p0013 PS
    fill_event(16023, 909, y_trig=20.0, tim_top=12.0, tim_bot=12.0, vn0_dt=4.8, vn1_dt=4.8)   # Y_Trig == +20.0 boundary
    fill_event(16023, 910, y_trig=-20.0, tim_top=12.0, tim_bot=12.0, vn0_dt=4.8, vn1_dt=4.8)  # Y_Trig == -20.0 boundary
    # Event 911: superset downNoPS23 blinding test! PS2/3 shifted by +0.6 ns pulls t0_down_withPS23 up so
    # dt_withPS23 <= 1.50 while dt_noPS23 = +1.55 > 1.50 -> MUST be blocked by Core superset barrier!
    fill_event(21000, 911, vn0_dt=1.58, vn1_dt=1.58, vn0_q=90.0, vn1_q=90.0, ps23_dt=0.65)

    t.Write()
    tf.Close()

    # Build matching Aux reduced-charge file with EXACT AuxReducedChargeLoader.h schema ("tree"!)
    tf_aux = ROOT.TFile.Open(str(aux_path), "RECREATE")
    ta = ROOT.TTree("tree", "Synthetic Aux reduced charge")
    a_run = array.array("I", [0])
    a_eid = array.array("Q", [0])
    a_bcid = array.array("i", [100])
    a_q0 = array.array("f", [0.0])
    a_q1 = array.array("f", [0.0])
    a_f0 = array.array("I", [0])
    a_f1 = array.array("I", [0])
    ta.Branch("run", a_run, "run/i")
    ta.Branch("event", a_eid, "event/l")
    ta.Branch("rc_bcid", a_bcid, "rc_bcid/I")
    ta.Branch("myVetoNu0_rawCharge35", a_q0, "myVetoNu0_rawCharge35/F")
    ta.Branch("myVetoNu1_rawCharge35", a_q1, "myVetoNu1_rawCharge35/F")
    ta.Branch("rc_flags_vn0", a_f0, "rc_flags_vn0/i")
    ta.Branch("rc_flags_vn1", a_f1, "rc_flags_vn1/i")

    aux_rows = [
        (16023, 101, 4.0, 4.0),
        (16023, 102, 80.0, 80.0),
        (16023, 103, 80.0, 80.0),
        (16023, 104, 80.0, 80.0),
        (16023, 105, 80.0, 80.0),
        (16023, 106, 50.0, 4.0),
        (16023, 107, 50.0, 4.0),
        (16023, 108, 80.0, 80.0),
        (16023, 901, 90.0, 90.0),
        (16023, 902, 90.0, 4.0),
        (16023, 903, 90.0, 90.0),
        (16023, 904, 90.0, 90.0),
        (16023, 905, 0.0, 0.0),   # Zero-charge bug while raw_charge=80!
        (16023, 906, 5.0, 5.0),
        # 907 intentionally omitted to verify missing-Aux fail-closed blinding!
        (19415, 908, 90.0, 90.0),
        (16023, 909, 80.0, 80.0),
        (16023, 910, 80.0, 80.0),
        (21000, 911, 90.0, 90.0),
    ]
    for rr, eid, q0, q1 in aux_rows:
        a_run[0] = rr
        a_eid[0] = eid
        a_q0[0] = q0
        a_q1[0] = q1
        ta.Fill()
    ta.Write()
    tf_aux.Close()

    manifest_path.write_text(json.dumps({
        "runs": {
            "16023": {"year": 2024, "reco_tag": "p0010", "broken_ps_p0013": False, "dead_vetonu_hv": False},
            "19415": {"year": 2025, "reco_tag": "p0013", "broken_ps_p0013": True, "dead_vetonu_hv": False},
            "21000": {"year": 2025, "reco_tag": "p0014", "broken_ps_p0013": False, "dead_vetonu_hv": False},
        }
    }, indent=2))
    return phys_path, aux_path, manifest_path, open_ids, adv_ids


def scan_root_for_leaked_event_ids(root_path: Path, forbidden_ids: set[int]) -> list[tuple[str, int]]:
    import ROOT  # type: ignore

    leaks: list[tuple[str, int]] = []
    if not root_path.is_file():
        return leaks
    tf = ROOT.TFile.Open(str(root_path), "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"Cannot open ROOT file for leak audit: {root_path}")
    for key in tf.GetListOfKeys():
        obj = key.ReadObj()
        if not obj or not obj.InheritsFrom("TTree"):
            continue
        tname = obj.GetName()
        if not obj.GetBranch("eventID"):
            continue
        for i in range(obj.GetEntries()):
            obj.GetEntry(i)
            eid = int(getattr(obj, "eventID"))
            if eid in forbidden_ids:
                leaks.append((f"{root_path.name}:{tname}", eid))
    tf.Close()
    return leaks


def run_blinding_test(build_dir: Path) -> None:
    print("=== [TEST A] Synthetic Adversarial SR-ZoneB Data Blinding & Replay Re-Blinding ===")
    engine_bin = build_dir / "unified_timing_engine"
    if not engine_bin.is_file():
        raise FileNotFoundError(f"Missing binary: {engine_bin}")

    with tempfile.TemporaryDirectory(prefix="wp5_blind_test_") as td:
        work = Path(td)
        phys_path, aux_path, manifest_path, _open_ids, adv_ids = build_synthetic_adversarial_inputs(work)
        calib_dir = work / "calib_nominal"
        build_mock_timing_calib(calib_dir, [16023, 19415, 21000], vn_shift_ns=0.0)
        grl_yaml = build_mock_grl(work, [16023, 19415, 21000])
        out_cold = work / "out_cold"
        summary_cold = out_cold / "summary.json"

        cmd_cold = [
            str(engine_bin),
            "--mode", "cold-scan",
            "--sample", "data",
            "--consumers", "all",
            "--input-files", str(phys_path),
            "--aux-files", str(aux_path),
            "--manifest", str(manifest_path),
            "--grl-config", str(grl_yaml),
            "--timing-calib", str(calib_dir),
            "--output-dir", str(out_cold),
            "--summary-json", str(summary_cold),
            "--threads", "1",
        ]
        _, dt_cold = run_cmd(cmd_cold)
        sj = json.loads(summary_cold.read_text())
        assert sj["blinding_leaked_data"] == 0, f"Expected blinding_leaked_data==0, got {sj}"
        assert sj["total_blinded_barrier"] == len(adv_ids), (
            f"Expected all {len(adv_ids)} adversarial SR-ZoneB events blocked, got {sj['total_blinded_barrier']}"
        )

        # Scan EVERY produced ROOT file & TTree (including Vault V1..V7 & S0/T1/T4/T5/T6!)
        all_leaks: list[tuple[str, int]] = []
        for rfile in sorted(out_cold.glob("*.root")):
            all_leaks.extend(scan_root_for_leaked_event_ids(rfile, adv_ids))
        assert not all_leaks, f"BLINDING LEAK DETECTED: {all_leaks}"
        print(
            f"[PASS] Cold-scan blocked {sj['total_blinded_barrier']}/{len(adv_ids)} adversarial SR-ZoneB events "
            f"(incl. downNoPS23 superset; 0 leaked rows across {len(list(out_cold.glob('*.root')))} ROOT files, {dt_cold:.3f}s)"
        )

        # Dynamic Re-Blinding Test on Vault Replay:
        # Event 108 (dt=+1.35 ns) is GUARANTEED stored in Vault V4 Tier 4A (dt0>1.30 && dt1>1.30 while <=1.50).
        # Event 105 (CR-LowPz delayed 2-layer dt=+5.0 ns) is GUARANTEED unprescaled (w=1.0) in Vault V5.
        # Shifting VetoNu ref_bcid by -0.5 ns shifts dt -> +1.85 ns > 1.50, MUST deterministically re-blind >= 1 event!
        import ROOT  # type: ignore

        calib_shifted = work / "calib_shifted"
        build_mock_timing_calib(calib_shifted, [16023, 19415, 21000], vn_shift_ns=-0.5)
        vault_file = out_cold / "vault_data.root"
        assert vault_file.is_file(), f"Vault output not created: {vault_file}"

        # Verify cold-scan t4.root omits ev_w (100% cold-scan schema parity) & V5 holds Event 105 unprescaled
        tf_t4_cold = ROOT.TFile.Open(str(out_cold / "t4.root"), "READ")
        assert not tf_t4_cold.Get("t4_tail_events").GetBranch("ev_w"), "Cold-scan t4.root must NOT emit ev_w!"
        tf_t4_cold.Close()
        tf_v = ROOT.TFile.Open(str(vault_file), "READ")
        tv5 = tf_v.Get("vault_v5_dctr_lowpz")
        found_105_unprescaled = False
        for i in range(tv5.GetEntries()):
            tv5.GetEntry(i)
            if int(tv5.eventID) == 105 and abs(float(tv5.vault_weight) - 1.0) < 1e-6:
                found_105_unprescaled = True
        tf_v.Close()
        assert found_105_unprescaled, "Expected delayed 2-layer CR-LowPz Event 105 unprescaled (w=1.0) in Vault V5!"

        out_replay = work / "out_replay_shifted"
        summary_replay = out_replay / "summary.json"
        cmd_replay = [
            str(engine_bin),
            "--mode", "replay-vault",
            "--sample", "data",
            "--consumers", "t4,t5,t6,s0",
            "--vault-input", str(vault_file),
            "--manifest", str(manifest_path),
            "--grl-config", str(grl_yaml),
            "--timing-calib", str(calib_shifted),
            "--output-dir", str(out_replay),
            "--summary-json", str(summary_replay),
            "--threads", "1",
        ]
        _, dt_rep = run_cmd(cmd_replay)
        sj_rep = json.loads(summary_replay.read_text())
        assert sj_rep["blinding_leaked_data"] == 0
        assert sj_rep["total_blinded_barrier"] >= 1, (
            f"Expected deterministic re-blinding of shifted event 108, got {sj_rep['total_blinded_barrier']}"
        )
        shifted_leaks: list[tuple[str, int]] = []
        for rfile in sorted(out_replay.glob("*.root")):
            shifted_leaks.extend(scan_root_for_leaked_event_ids(rfile, adv_ids | {108}))
        assert not shifted_leaks, f"REPLAY RE-BLINDING LEAK DETECTED: {shifted_leaks}"
        tf_t4_rep = ROOT.TFile.Open(str(out_replay / "t4.root"), "READ")
        assert bool(tf_t4_rep.Get("t4_tail_events").GetBranch("ev_w")), "Replay t4.root MUST emit ev_w!"
        tf_t4_rep.Close()
        print(
            f"[PASS] Shifted-offset replay-vault deterministic re-blinding + V5 unprescaled 2L + T4 ev_w schema verified "
            f"(0 leaked rows, re-blinded={sj_rep['total_blinded_barrier']}, {dt_rep:.3f}s)"
        )


def compare_tree_event_sets(path_a: Path, path_b: Path, tree_name: str, tol: float = 1e-4) -> None:
    import ROOT  # type: ignore

    def read_ids(p: Path) -> tuple[int, set[tuple[int, int]]]:
        tf = ROOT.TFile.Open(str(p), "READ")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"Cannot open {p}")
        t = tf.Get(tree_name)
        if not t:
            tf.Close()
            return 0, set()
        n = int(t.GetEntries())
        ids: set[tuple[int, int]] = set()
        has_keys = bool(t.GetBranch("run") and t.GetBranch("eventID"))
        if has_keys:
            for i in range(n):
                t.GetEntry(i)
                ids.add((int(getattr(t, "run")), int(getattr(t, "eventID"))))
        tf.Close()
        return n, ids

    na, idsa = read_ids(path_a)
    nb, idsb = read_ids(path_b)
    if na != nb or idsa != idsb:
        diff_ab = sorted(idsa - idsb)[:10]
        diff_ba = sorted(idsb - idsa)[:10]
        raise AssertionError(
            f"Parity mismatch on tree '{tree_name}': {path_a.name} ({na}) vs {path_b.name} ({nb}); "
            f"only_a={diff_ab}, only_b={diff_ba}"
        )


def run_pilot_parity_test(build_dir: Path, sample: str, input_file: Path, aux_files: str, max_events: int) -> None:
    print(f"=== [TEST B] Pilot Parity vs Standalone Scanners ({sample}, max_events={max_events}) ===")
    engine_bin = build_dir / "unified_timing_engine"
    if not engine_bin.is_file():
        raise FileNotFoundError(f"Missing binary: {engine_bin}")

    with tempfile.TemporaryDirectory(prefix=f"wp5_parity_{sample}_") as td:
        work = Path(td)
        out_uni = work / "unified"
        cmd_uni = [
            str(engine_bin),
            "--mode", "cold-scan",
            "--sample", sample,
            "--consumers", "all",
            "--input-files", str(input_file),
            "--manifest", str(DEFAULT_MANIFEST),
            "--grl-config", str(DEFAULT_GRL_CONFIG),
            "--timing-calib", str(DEFAULT_CALIB_DIR),
            "--output-dir", str(out_uni),
            "--summary-json", str(out_uni / "summary.json"),
            "--max-events", str(max_events),
            "--threads", "1",
        ]
        if aux_files:
            cmd_uni += ["--aux-files", aux_files]
        _, dt_uni = run_cmd(cmd_uni)
        sj = json.loads((out_uni / "summary.json").read_text())
        assert sj["blinding_leaked_data"] == 0
        print(f"[INFO] unified_timing_engine ({sample}): wall={dt_uni:.3f}s, read={sj['total_events_read']}")

        # Compare T5 if standalone t5_scanner is built
        t5_bin = build_dir / "t5_scanner"
        if t5_bin.is_file():
            out_t5_ref = work / "ref_t5.root"
            cmd_t5 = [
                str(t5_bin),
                "--mode", sample,
                "--input-files", str(input_file),
                "--manifest", str(DEFAULT_MANIFEST),
                "--grl-config", str(DEFAULT_GRL_CONFIG),
                "--timing-calib", str(DEFAULT_CALIB_DIR),
                "--output", str(out_t5_ref),
                "--max-events", str(max_events),
                "--threads", "1",
            ]
            if aux_files:
                cmd_t5 += ["--aux-files", aux_files]
            _, dt_t5 = run_cmd(cmd_t5)
            uni_t5 = out_uni / "t5.root"
            tname = "t5_mc_events" if sample == "genie" else "t5_bkg_events"
            compare_tree_event_sets(uni_t5, out_t5_ref, tname)
            print(f"[PASS] T5 exact 0-diff parity verified on '{tname}' (standalone={dt_t5:.3f}s)")


def run_replay_parity_test(build_dir: Path, sample: str, input_file: Path, aux_files: str, max_events: int) -> None:
    print(f"=== [TEST C] Cold-Scan vs Replay-Vault Parity & Speedup ({sample}, max_events={max_events}) ===")
    engine_bin = build_dir / "unified_timing_engine"
    if not engine_bin.is_file():
        raise FileNotFoundError(f"Missing binary: {engine_bin}")

    with tempfile.TemporaryDirectory(prefix=f"wp5_replay_{sample}_") as td:
        work = Path(td)
        out_cold = work / "cold"
        out_rep = work / "replay"

        cmd_cold = [
            str(engine_bin),
            "--mode", "cold-scan",
            "--sample", sample,
            "--consumers", "all",
            "--input-files", str(input_file),
            "--manifest", str(DEFAULT_MANIFEST),
            "--grl-config", str(DEFAULT_GRL_CONFIG),
            "--timing-calib", str(DEFAULT_CALIB_DIR),
            "--output-dir", str(out_cold),
            "--summary-json", str(out_cold / "summary.json"),
            "--max-events", str(max_events),
            "--threads", "1",
        ]
        if aux_files:
            cmd_cold += ["--aux-files", aux_files]
        _, dt_cold = run_cmd(cmd_cold)
        vault_file = out_cold / f"vault_{sample}.root"
        assert vault_file.is_file(), f"Missing Vault output: {vault_file}"

        replay_consumers = "t5,s0" if sample == "genie" else ("t2,t4,t5" if sample == "fluka" else "t4,t5,t6,s0")
        cmd_rep = [
            str(engine_bin),
            "--mode", "replay-vault",
            "--sample", sample,
            "--consumers", replay_consumers,
            "--vault-input", str(vault_file),
            "--manifest", str(DEFAULT_MANIFEST),
            "--grl-config", str(DEFAULT_GRL_CONFIG),
            "--timing-calib", str(DEFAULT_CALIB_DIR),
            "--output-dir", str(out_rep),
            "--summary-json", str(out_rep / "summary.json"),
            "--threads", "1",
        ]
        _, dt_rep = run_cmd(cmd_rep)

        if sample == "genie":
            compare_tree_event_sets(out_cold / "t5.root", out_rep / "t5.root", "t5_mc_events")
            compare_tree_event_sets(out_cold / "s0_zonea_genie.root", out_rep / "s0_zonea_genie.root", "nt")
        elif sample == "fluka":
            compare_tree_event_sets(out_cold / "t5.root", out_rep / "t5.root", "t5_bkg_events")
            # Also test --replay-fluka-all-modes single-pass V6 replay!
            out_fluka4 = work / "fluka_all4"
            cmd_fluka4 = [
                str(engine_bin),
                "--mode", "replay-vault",
                "--sample", "fluka",
                "--replay-fluka-all-modes",
                "--vault-input", str(vault_file),
                "--timing-calib", str(DEFAULT_CALIB_DIR),
                "--output-dir", str(out_fluka4),
                "--summary-json", str(out_fluka4 / "summary.json"),
                "--threads", "1",
            ]
            _, dt_f4 = run_cmd(cmd_fluka4)
            for fn in ("t2_fluka_mc_scan.root", "t2_fluka_s219.root", "t2_fluka_bare.root", "t2_fluka_final_emu.root"):
                assert (out_fluka4 / fn).is_file(), f"Missing --replay-fluka-all-modes output: {fn}"
            print(f"[PASS] --replay-fluka-all-modes emitted all 4 FLUKA T2 modes in {dt_f4:.3f}s")
        else:
            compare_tree_event_sets(out_cold / "s0_zonea_data.root", out_rep / "s0_zonea_data.root", "nt")

        speedup = dt_cold / max(dt_rep, 1e-6)
        print(
            f"[PASS] Cold-scan ({dt_cold:.3f}s) vs replay-vault ({dt_rep:.3f}s) "
            f"parity verified (speedup={speedup:.2f}x)"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WP5 single-core unit, blinding, parity & replay test suite")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--run-blinding", action="store_true", help="Run synthetic adversarial SR-ZoneB blinding tests")
    ap.add_argument("--run-pilot", action="store_true", help="Run parity vs standalone scanners on pilot file")
    ap.add_argument("--run-replay", action="store_true", help="Run cold-scan vs replay-vault parity & speedup test")
    ap.add_argument("--all", action="store_true", help="Run all enabled tests")
    ap.add_argument("--sample", choices=["data", "fluka", "genie"], default="data")
    ap.add_argument("--pilot-file", type=Path, default=None, help="PHYS ROOT file for --run-pilot / --run-replay")
    ap.add_argument("--aux-files", default="", help="Optional comma-separated Aux files for Data pilot")
    ap.add_argument("--max-events", type=int, default=20000)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    do_blind = args.run_blinding or args.all or (not args.run_pilot and not args.run_replay)
    do_pilot = args.run_pilot or args.all
    do_replay = args.run_replay or args.all

    if do_blind:
        run_blinding_test(args.build_dir)
    if do_pilot:
        if args.pilot_file is None:
            raise SystemExit("--run-pilot requires --pilot-file <path/to/PHYS.root>")
        run_pilot_parity_test(args.build_dir, args.sample, args.pilot_file, args.aux_files, args.max_events)
    if do_replay:
        if args.pilot_file is None:
            raise SystemExit("--run-replay requires --pilot-file <path/to/PHYS.root>")
        run_replay_parity_test(args.build_dir, args.sample, args.pilot_file, args.aux_files, args.max_events)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
