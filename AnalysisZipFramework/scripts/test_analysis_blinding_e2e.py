#!/usr/bin/env python3
"""End-to-end adversarial blinding verification on the compiled `./build/analysis` binary.

Mirrors and expands Stage 218 `blind_fixture.py` across ALL outputs:
  1. Static YAML contract verification on `cuts_timing*.yaml` and `definitions_timing.yaml`:
     - `t0_down_preVetoNu` MUST have `data_type: ASIMOV` (never ALL)
     - Preshower cut MUST use `Preshower0_charge_eff` and `Preshower1_charge_eff` with `std::isfinite`
     - `VetoNu_qraw_max` MUST be fail-closed on NaN/Inf (no mapping to 0.0)
     - `hitsTiming` MUST include `fabs(Lead_Track_Y_atTrig) <= 20.0`
  2. Compiled `./build/analysis` synthetic mock DATA execution (baseline open-only vs baseline +
     adversarial masked SR-ZoneB mock DATA events), testing:
     - Standard delayed 2-hit & 1-hit SR-ZoneB events
     - Contradictory phase / failed fit (`status=16 GFIT_FAILED`, `status=528`, `status=4 OVERFLOW`)
     - False zero-charge bug (`raw=80, red=0`)
     - Broken p0013 PS (`run=19415`, `Preshower*_charge=0`, `raw=4.0 -> eff=3.712 > 2.5`)
     - Exact `Y_Trig == +20.0` and `-20.0` boundaries
     - Non-finite `raw_charge = NaN / +Inf`
     - Missing aux entry for SR-ZoneB event
  3. Verifies EXACT ZERO DIFF between baseline and augmented outputs on EVERY persisted object:
     - `meta` tree (`n_events_input`, `run_number`, `lumi`, `blinding_guard_version`)
     - `cutflow` tree (every row: `cut_name`, `all`, `passed`, `efficiency`)
     - `histograms/*` (names, entries, every bin including underflow/overflow; confirms
       `t0_down_preVetoNu` is NOT booked for DATA!)
     - `eventID_pass` tree (exact entry count and every column value)
     - `nt` tree (exact entry count and every column value)
     - stdout/stderr logs (no leaked masked eventIDs, identical cutflow/fallback/missing-aux counts)
     - Single event loop (`Total event loop runs: 1`)
  4. Verifies both calibrated timing mode (`--timing-calib` across `cuts_timing.yaml`,
     `cuts_timing_s1.yaml`, `cuts_timing_strict.yaml`, `cuts_timing_s2.yaml`) AND
     uncalibrated conservative DATA mode (`cuts.yaml` without `--timing-calib`), PLUS
     verifies `--isMC` and `--isAsimov` keep delayed SR-ZoneB events UNBLINDED and book
     `t0_down_preVetoNu`.
"""

from __future__ import annotations

import argparse
import array
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import ROOT
import yaml

REPO_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_DIR / "AnalysisZipFramework" / "config"
BUILD_DIR = REPO_DIR / "build"
ANALYSIS_BIN = BUILD_DIR / "analysis"
LHC_CLOCK_PERIOD_NS = 1000.0 / 40.07897  # Calypso WaveformClock_v1.cxx:35 (24.95074100... ns)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from timing_blinding_guard import GUARD_VERSION


def _resolve_build_dir(build_dir: str | Path) -> Path:
    p = Path(build_dir)
    return p if p.is_absolute() else (REPO_DIR / p)


def verify_yaml_contracts() -> None:
    """Static verification of AUDIT-001, AUDIT-006, P2, and Stage 220 YAML contracts."""
    for fname in ("cuts_timing.yaml", "cuts_timing_s1.yaml", "cuts_timing_strict.yaml", "cuts_timing_zero_muon.yaml"):
        cfg = yaml.safe_load((CONFIG_DIR / fname).read_text())
        hists = cfg["Cuts"]["Sanity cut to remove events with missing aux data"]["histograms"]
        by_name = {h["name"]: h for h in hists}
        assert "t0_down_preVetoNu" in by_name, f"{fname} missing t0_down_preVetoNu"
        assert by_name["t0_down_preVetoNu"].get("data_type") == "ASIMOV", (
            f"{fname}: t0_down_preVetoNu MUST have data_type: ASIMOV"
        )
        for hname in ("VetoNu0_dt_preVetoNu", "VetoNu1_dt_preVetoNu"):
            assert by_name[hname].get("data_type") == "ASIMOV", f"{fname}: {hname} must be ASIMOV"

    for fname in ("cuts_timing.yaml", "cuts_timing_s1.yaml", "cuts_timing_strict.yaml", "cuts_timing_s2.yaml", "cuts_timing_zero_muon.yaml"):
        cfg = yaml.safe_load((CONFIG_DIR / fname).read_text())
        ps_expr = cfg["Cuts"]["Preshower Charge > 2.5 pC"]["expression"]
        assert "Preshower0_charge_eff" in ps_expr and "Preshower1_charge_eff" in ps_expr, (
            f"{fname}: Preshower cut must use Preshower0/1_charge_eff"
        )
        assert "std::isfinite" in ps_expr, f"{fname}: Preshower cut must guard std::isfinite"

    defs_base = yaml.safe_load((CONFIG_DIR / "definitions.yaml").read_text())["Definitions"]
    assert "<= 20.0" in defs_base["hitsTiming"]["expression"], (
        "definitions.yaml hitsTiming must use <= 20.0 matching TimingBlindingGuard.h"
    )
    assert "std::isfinite" in defs_base["hitsTiming"]["expression"], (
        "definitions.yaml hitsTiming must guard std::isfinite"
    )

    defs = yaml.safe_load((CONFIG_DIR / "definitions_timing.yaml").read_text())["Definitions"]
    assert "<= 20.0" in defs["hitsTiming"]["expression"], "definitions_timing.yaml hitsTiming must use <= 20.0"
    assert "quiet_NaN" in defs["VetoNu_qraw_max"]["expression"], "VetoNu_qraw_max must fail-closed to NaN"
    assert "n_down_stations >= 2" in defs["Timing_down_ok"]["expression"], "Timing_down_ok must enforce n_down_stations >= 2"
    for opt_col in ("Timing_pretrim_ok", "t0_down_smear_shift", "VetoNu_dt10_consistent", "VetoNu_cone_back_ok"):
        assert opt_col in defs, f"definitions_timing.yaml missing Stage 220 diagnostic column '{opt_col}'"
    print("PASS static YAML contracts (AUDIT-001, AUDIT-006, P2, Stage 220)")


def _make_event_dict(**overrides) -> dict:
    """Create one synthetic FASER NTuple event dictionary (default: open Zone A collision event)."""
    ev = dict(
        run=16023,
        eventID=100,
        eventTime=5000,
        BCID=42,
        crossingAngle=160.0,
        distanceToCollidingBCID=0,
        inputBits=0x8,
        longTracks=1,
        # Truth (for MC/Asimov checks)
        truth_pdg=[14, 13],
        truth_dec_x=[0.0],
        truth_dec_y=[0.0],
        truth_dec_z=[-2500.0],
        truth_pz=[500000.0],
        # Track (passing baseline kinematics)
        px0=1000.0,
        py0=0.0,
        pz0=250000.0,
        nLayers=9,
        nDoF=12.0,
        chi2=24.0,
        rMax=50.0,
        xVetoNu=30.0,
        yVetoNu=0.0,
        xVeto1=30.0,
        yVeto1=0.0,
        xVeto2=30.0,
        yVeto2=0.0,
        xTrig=30.0,
        yTrig=35.0,
        xPS1=30.0,
        yPS1=0.0,
        xPS2=30.0,
        yPS2=0.0,
        # Scintillator charges/widths/status/times (default prompt t_cal=0, quiet VetoNu Zone A)
        vn0_q=5.0,
        vn1_q=5.0,
        vn0_raw=5.0,
        vn1_raw=5.0,
        vn0_red=5.0,
        vn1_red=5.0,
        vn0_st=1,
        vn1_st=1,
        vn0_w=5.0,
        vn1_w=5.0,
        vn0_dt=0.0,
        vn1_dt=0.0,
        v10_dt=0.0,
        v10_q=80.0,
        v11_q=80.0,
        v20_q=80.0,
        v21_q=80.0,
        t0_q=30.0,
        t1_q=30.0,
        t2_q=30.0,
        t3_q=30.0,
        ps0_q=5.0,
        ps1_q=5.0,
        ps0_raw=5.0,
        ps1_raw=5.0,
        v20_st=0,
        v21_st=0,
        ps0_st=0,
        ps1_st=0,
        t_st=0,
        write_aux=True,
    )
    ev.update(overrides)
    return ev


def _write_synthetic_root(
    path: Path,
    events: list[dict],
    *,
    include_native_redq: bool = False,
    use_u64_event_id: bool = False,
) -> None:
    f = ROOT.TFile(str(path), "RECREATE")
    t = ROOT.TTree("nt", "synthetic nt")

    run_b = array.array("i", [0])
    evt_b = array.array("Q" if use_u64_event_id else "i", [0])
    etime_b = array.array("i", [0])
    bcid_b = array.array("i", [0])
    xing_b = array.array("f", [0.0])
    dist_b = array.array("i", [0])
    bits_b = array.array("i", [0])
    ltrk_b = array.array("i", [0])

    t.Branch("run", run_b, "run/I")
    t.Branch("eventID", evt_b, "eventID/l" if use_u64_event_id else "eventID/I")
    t.Branch("eventTime", etime_b, "eventTime/I")
    t.Branch("BCID", bcid_b, "BCID/I")
    t.Branch("crossingAngle", xing_b, "crossingAngle/F")
    t.Branch("distanceToCollidingBCID", dist_b, "distanceToCollidingBCID/I")
    t.Branch("inputBits", bits_b, "inputBits/I")
    t.Branch("longTracks", ltrk_b, "longTracks/I")

    vec_int_cols = ["truth_pdg"]
    vec_uint_cols = ["Track_nLayers"]
    vec_dbl_cols = [
        "truth_dec_x", "truth_dec_y", "truth_dec_z", "truth_pz",
        "Track_px0", "Track_py0", "Track_pz0", "Track_nDoF", "Track_Chi2",
        "Track_r_atMaxRadius", "Track_charge",
        "Track_X_atVetoNu", "Track_Y_atVetoNu",
        "Track_X_atVetoStation1", "Track_Y_atVetoStation1",
        "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
        "Track_X_atTrig", "Track_Y_atTrig",
        "Track_X_atPreshower1", "Track_Y_atPreshower1",
        "Track_X_atPreshower2", "Track_Y_atPreshower2",
    ]
    vec_i = {c: ROOT.std.vector("int")() for c in vec_int_cols}
    vec_u = {c: ROOT.std.vector("unsigned int")() for c in vec_uint_cols}
    vec_d = {c: ROOT.std.vector("double")() for c in vec_dbl_cols}
    for c, v in vec_i.items():
        t.Branch(c, v)
    for c, v in vec_u.items():
        t.Branch(c, v)
    for c, v in vec_d.items():
        t.Branch(c, v)

    channels = [
        "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
        "Timing0", "Timing1", "Timing2", "Timing3", "Preshower0", "Preshower1",
    ]
    ch_f = {}
    ch_i = {}
    for ch in channels:
        for suf in ("charge", "raw_charge", "width", "bcidtime", "triggertime", "localtime"):
            b = array.array("f", [0.0])
            ch_f[f"{ch}_{suf}"] = b
            t.Branch(f"{ch}_{suf}", b, f"{ch}_{suf}/F")
        bi = array.array("i", [0])
        ch_i[f"{ch}_status"] = bi
        t.Branch(f"{ch}_status", bi, f"{ch}_status/I")

    vn0_red_b = array.array("f", [0.0])
    vn1_red_b = array.array("f", [0.0])
    if include_native_redq:
        t.Branch("VetoNu0_reduced_charge", vn0_red_b, "VetoNu0_reduced_charge/F")
        t.Branch("VetoNu1_reduced_charge", vn1_red_b, "VetoNu1_reduced_charge/F")

    for ev in events:
        run_b[0] = int(ev["run"])
        evt_b[0] = int(ev["eventID"])
        etime_b[0] = int(ev["eventTime"])
        bcid_b[0] = int(ev["BCID"])
        xing_b[0] = float(ev["crossingAngle"])
        dist_b[0] = int(ev["distanceToCollidingBCID"])
        bits_b[0] = int(ev["inputBits"])
        ltrk_b[0] = int(ev["longTracks"])

        vec_i["truth_pdg"].clear()
        for v in ev["truth_pdg"]:
            vec_i["truth_pdg"].push_back(int(v))
        for k in ("truth_dec_x", "truth_dec_y", "truth_dec_z", "truth_pz"):
            vec_d[k].clear()
            for v in ev[k]:
                vec_d[k].push_back(float(v))

        for k in vec_uint_cols:
            vec_u[k].clear()
        for k in vec_dbl_cols:
            if k.startswith("Track_"):
                vec_d[k].clear()
        if ev["longTracks"] > 0:
            vec_u["Track_nLayers"].push_back(int(ev["nLayers"]))
            vec_d["Track_px0"].push_back(float(ev["px0"]))
            vec_d["Track_py0"].push_back(float(ev["py0"]))
            vec_d["Track_pz0"].push_back(float(ev["pz0"]))
            vec_d["Track_nDoF"].push_back(float(ev["nDoF"]))
            vec_d["Track_Chi2"].push_back(float(ev["chi2"]))
            vec_d["Track_r_atMaxRadius"].push_back(float(ev["rMax"]))
            vec_d["Track_charge"].push_back(-1.0)
            vec_d["Track_X_atVetoNu"].push_back(float(ev["xVetoNu"]))
            vec_d["Track_Y_atVetoNu"].push_back(float(ev["yVetoNu"]))
            vec_d["Track_X_atVetoStation1"].push_back(float(ev["xVeto1"]))
            vec_d["Track_Y_atVetoStation1"].push_back(float(ev["yVeto1"]))
            vec_d["Track_X_atVetoStation2"].push_back(float(ev["xVeto2"]))
            vec_d["Track_Y_atVetoStation2"].push_back(float(ev["yVeto2"]))
            vec_d["Track_X_atTrig"].push_back(float(ev["xTrig"]))
            vec_d["Track_Y_atTrig"].push_back(float(ev["yTrig"]))
            vec_d["Track_X_atPreshower1"].push_back(float(ev["xPS1"]))
            vec_d["Track_Y_atPreshower1"].push_back(float(ev["yPS1"]))
            vec_d["Track_X_atPreshower2"].push_back(float(ev["xPS2"]))
            vec_d["Track_Y_atPreshower2"].push_back(float(ev["yPS2"]))

        def _set_ch(name: str, q: float, qraw: float, w: float, st: int, dt: float = 0.0) -> None:
            ch_f[f"{name}_charge"][0] = float(q)
            ch_f[f"{name}_raw_charge"][0] = float(qraw)
            ch_f[f"{name}_width"][0] = float(w)
            # Synthetic ref_offsets_run3.json has t_ref_bcid=10.0, t_trig_rel_ref=0.0
            # and mc_timing_calib.json has t_mc_ref=800.0, zero slopes
            ch_f[f"{name}_bcidtime"][0] = float((10.0 + dt) % LHC_CLOCK_PERIOD_NS)
            ch_f[f"{name}_triggertime"][0] = float(dt)
            ch_f[f"{name}_localtime"][0] = float(800.0 + dt)
            ch_i[f"{name}_status"][0] = int(st)

        _set_ch("VetoNu0", ev["vn0_q"], ev["vn0_raw"], ev["vn0_w"], ev["vn0_st"], ev["vn0_dt"])
        _set_ch("VetoNu1", ev["vn1_q"], ev["vn1_raw"], ev["vn1_w"], ev["vn1_st"], ev["vn1_dt"])
        _set_ch("Veto10", ev["v10_q"], ev["v10_q"], 5.0, 0, ev["v10_dt"])
        _set_ch("Veto11", ev["v11_q"], ev["v11_q"], 5.0, 0, 0.0)
        _set_ch("Veto20", ev["v20_q"], ev["v20_q"], 5.0, ev["v20_st"], 0.0)
        _set_ch("Veto21", ev["v21_q"], ev["v21_q"], 5.0, ev["v21_st"], 0.0)
        _set_ch("Timing0", ev["t0_q"], ev["t0_q"], 5.0, ev["t_st"], 0.0)
        _set_ch("Timing1", ev["t1_q"], ev["t1_q"], 5.0, ev["t_st"], 0.0)
        _set_ch("Timing2", ev["t2_q"], ev["t2_q"], 5.0, ev["t_st"], 0.0)
        _set_ch("Timing3", ev["t3_q"], ev["t3_q"], 5.0, ev["t_st"], 0.0)
        _set_ch("Preshower0", ev["ps0_q"], ev["ps0_raw"], 5.0, ev["ps0_st"], 0.0)
        _set_ch("Preshower1", ev["ps1_q"], ev["ps1_raw"], 5.0, ev["ps1_st"], 0.0)

        if include_native_redq:
            vn0_red_b[0] = float(ev["vn0_red"])
            vn1_red_b[0] = float(ev["vn1_red"])

        t.Fill()

    t.Write()
    f.Close()


def _write_synthetic_aux(path: Path, events: list[dict], *, use_u64_event_id: bool = True) -> None:
    f = ROOT.TFile(str(path), "RECREATE")
    t = ROOT.TTree("tree", "synthetic aux")
    run_b = array.array("i", [0])
    evt_b = array.array("Q" if use_u64_event_id else "i", [0])
    q0_b = array.array("f", [0.0])
    q1_b = array.array("f", [0.0])
    bcid_b = array.array("H", [0xFFFF])

    t.Branch("run", run_b, "run/I")
    t.Branch("event", evt_b, "event/l" if use_u64_event_id else "event/I")
    t.Branch("myVetoNu0_rawCharge35", q0_b, "myVetoNu0_rawCharge35/F")
    t.Branch("myVetoNu1_rawCharge35", q1_b, "myVetoNu1_rawCharge35/F")
    t.Branch("rc_bcid", bcid_b, "rc_bcid/s")

    for ev in events:
        if not ev.get("write_aux", True):
            continue
        run_b[0] = int(ev["run"])
        evt_b[0] = int(ev["eventID"])
        q0_b[0] = float(ev["vn0_red"])
        q1_b[0] = float(ev["vn1_red"])
        bcid_b[0] = int(ev["BCID"])
        t.Fill()
    t.Write()
    f.Close()


def _write_synthetic_env(tmp: Path) -> tuple[Path, Path, Path]:
    # Synthetic GRL covering runs 13999, 14000, 16023, and 19415 (official FASER GRL JSON/CSV schema)
    grl_json = tmp / "grl.json"
    grl_json.write_text(json.dumps({
        "13999": {
            "stable_list": [{"start_utime": 0, "stop_utime": 1000000}],
            "excluded_list": [],
        },
        "14000": {
            "stable_list": [{"start_utime": 0, "stop_utime": 1000000}],
            "excluded_list": [],
        },
        "16023": {
            "stable_list": [{"start_utime": 0, "stop_utime": 1000000}],
            "excluded_list": [],
        },
        "19415": {
            "stable_list": [{"start_utime": 0, "stop_utime": 1000000}],
            "excluded_list": [],
        },
    }))
    grl_csv = tmp / "grl.csv"
    grl_csv.write_text(
        "Run,Fill,LumiDel,LumiRec,TimeDel,TimeRec\n"
        "13999,9998,10.00,9.90,1000.0,990.0\n"
        "14000,9998,10.00,9.90,1000.0,990.0\n"
        "16023,9999,12.50,12.34,1000.0,990.0\n"
        "19415,9999,57.00,56.78,1000.0,990.0\n"
    )
    grl_yaml = tmp / "grl_config.yaml"
    grl_yaml.write_text(yaml.safe_dump({
        "grl_jsons": [str(grl_json)],
        "grl_csvs": [str(grl_csv)],
    }))

    # Compact output columns config
    out_yaml = tmp / "output_columns.yaml"
    out_yaml.write_text(yaml.safe_dump({
        "nt": {
            "save_all_input_columns": False,
            "save_all_defined_columns": True,
            "keep": [
                "run", "eventID", "VetoNu0_raw_charge", "VetoNu1_raw_charge",
                "Preshower0_charge", "Preshower1_charge",
            ],
            "keep_mc": [],
            "keep_data": [],
            "drop": [],
        }
    }))

    # Synthetic timing_calib dir with zero-offset calibration for deterministic dt
    calib_dir = tmp / "timing_calib"
    calib_dir.mkdir()
    ch_names = [
        "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
        "Timing01", "Timing23", "Preshower0", "Preshower1",
    ]
    ch_map = {c: {"t_ref_bcid": 10.0, "t_trig_rel_ref": 0.0} for c in ch_names}
    (calib_dir / "ref_offsets_run3.json").write_text(json.dumps({
        "schema_version": 1,
        "runs": {
            "13999": {"period": "2023", "channels": ch_map},
            "14000": {"period": "2024_preCaloNu", "channels": ch_map},
            "16023": {"period": "2024_CaloNu", "channels": ch_map},
            "19415": {"period": "2025", "channels": ch_map},
        },
    }))
    tof_periods = {}
    for per in ("2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025"):
        per_chs = {}
        for c in ch_names:
            sig_val = 0.30 if c.startswith("VetoNu") else 0.26
            per_chs[c] = {
                "t_bar": [0.0] * 144,
                "sigma_2d": [sig_val] * 144,
            }
        tof_periods[per] = {"channels": per_chs}
    (calib_dir / "tof_maps_run3.json").write_text(json.dumps({
        "schema_version": 1,
        "periods": tof_periods,
    }))
    mc_ch = {
        c: {
            "t_mc_ref": 800.0,
            "slope_x_ns_per_mm": 0.0,
            "slope_y_ns_per_mm": 0.0,
            "amp_a": 0.0,
            "power_a": 0.5,
            "floor_c": 0.25,
            "has_power_law": True,
        }
        for c in ch_names
    }
    mc_run_ch = {c: {"t_mc_ref": 800.0} for c in ch_names}
    cm_periods = {
        per: {"mu_common_ns": 0.0, "sigma_common_ns": 0.10, "rho_station_smear": 0.0}
        for per in ("2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025")
    }
    (calib_dir / "mc_timing_calib.json").write_text(json.dumps({
        "schema_version": 1,
        "families": {
            "genie_2024_noCaloNu": {"channels": mc_ch},
            "genie_2024_CaloNu": {"channels": mc_ch},
            "genie_2022_2023": {"channels": mc_ch},
        },
        "runs": {
            "200094": {"family": "genie_2024_noCaloNu", "channels": mc_run_ch},
        },
        "period_common_mode": cm_periods,
    }))
    return grl_yaml, out_yaml, calib_dir


def _run_analysis(
    input_dir: Path,
    aux_dir: Path | None,
    out_root: Path,
    *,
    cuts_yaml: Path,
    defs_yaml: Path,
    out_yaml: Path,
    grl_yaml: Path,
    calib_dir: Path | None,
    extra_args: list[str] | None = None,
    analysis_bin: Path = ANALYSIS_BIN,
) -> subprocess.CompletedProcess:
    cmd = [
        str(analysis_bin),
        "--input-dir", str(input_dir),
        "--cuts-config", str(cuts_yaml),
        "--definitions-config", str(defs_yaml),
        "--output-config", str(out_yaml),
        "--grl-config", str(grl_yaml),
        "-o", str(out_root),
    ]
    if aux_dir is not None:
        cmd += ["--aux-dir", str(aux_dir)]
    if calib_dir is not None:
        cmd += ["--timing-calib", str(calib_dir)]
    if extra_args:
        cmd += extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"analysis failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _read_tree_rows(f: ROOT.TFile, name: str) -> tuple[list[str], list[tuple]]:
    t = f.Get(name)
    assert t is not None, f"Missing tree '{name}'"
    branches = sorted([b.GetName() for b in t.GetListOfBranches()])
    rows = []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        row = []
        for b in branches:
            v = getattr(t, b)
            if isinstance(v, bytes):
                row.append(v.decode("utf-8", errors="replace"))
            elif isinstance(v, (str, ROOT.std.string)):
                row.append(str(v))
            elif hasattr(v, "__len__"):
                row.append(
                    tuple(
                        ("NaN" if math.isnan(float(x)) else round(float(x), 10))
                        if isinstance(x, (float, np.floating))
                        else (str(x) if isinstance(x, (str, bytes, ROOT.std.string)) else int(x))
                        for x in v
                    )
                )
            elif isinstance(v, (float, np.floating)):
                row.append("NaN" if math.isnan(float(v)) else round(float(v), 10))
            else:
                row.append(str(v) if not isinstance(v, (int, bool, str)) else v)
        rows.append(tuple(row))
    return branches, rows


def _read_histograms(f: ROOT.TFile) -> dict[str, tuple[int, list[float]]]:
    hdir = f.Get("histograms")
    if not hdir:
        return {}
    out = {}
    for key in hdir.GetListOfKeys():
        obj = key.ReadObj()
        bins = [float(obj.GetBinContent(i)) for i in range(obj.GetNcells())]
        out[obj.GetName()] = (int(obj.GetEntries()), bins)
    return out


def _assert_exact_zero_diff(root_a: Path, root_b: Path, label: str, forbid_hists: set[str]) -> None:
    fa = ROOT.TFile.Open(str(root_a), "READ")
    fb = ROOT.TFile.Open(str(root_b), "READ")
    try:
        for tname in ("meta", "cutflow", "eventID_pass", "nt"):
            ba, ra = _read_tree_rows(fa, tname)
            bb, rb = _read_tree_rows(fb, tname)
            assert ba == bb, f"[{label}] branch mismatch in {tname}: {ba} vs {bb}"
            assert ra == rb, f"[{label}] NON-ZERO DIFF in {tname}!\n  baseline={ra}\n  augmented={rb}"

        ha = _read_histograms(fa)
        hb = _read_histograms(fb)
        assert set(ha.keys()) == set(hb.keys()), f"[{label}] histogram key mismatch: {ha.keys()} vs {hb.keys()}"
        for hname in forbid_hists:
            assert hname not in ha, f"[{label}] forbidden pre-VetoNu histogram '{hname}' leaked into DATA!"
        for hname in ha:
            assert ha[hname] == hb[hname], f"[{label}] NON-ZERO DIFF in histogram '{hname}': {ha[hname]} vs {hb[hname]}"
    finally:
        fa.Close()
        fb.Close()


def run_e2e_tests(build_dir: Path | None = None) -> None:
    resolved_build_dir = _resolve_build_dir(build_dir) if build_dir is not None else BUILD_DIR
    analysis_bin = resolved_build_dir / "analysis"
    assert analysis_bin.exists(), f"Build analysis first: {analysis_bin} not found"
    verify_yaml_contracts()

    with tempfile.TemporaryDirectory(prefix="test_blinding_e2e_") as td:
        tmp = Path(td)
        grl_yaml, out_yaml, calib_dir = _write_synthetic_env(tmp)

        # ── Suite 1: Run 16023 (CaloNu / aux reduced charge) ──
        open_16023 = [
            # 101: Open Zone A (quiet VetoNu -> passes S0 & S1)
            _make_event_dict(run=16023, eventID=101, crossingAngle=160.0, vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1),
            # 102: Open CR-Prompt (Zone B prompt mu -> dt=(0.1,-0.1) <= 1.5 -> unblinded)
            _make_event_dict(run=16023, eventID=102, crossingAngle=161.0, vn0_raw=80.0, vn1_raw=85.0, vn0_red=80.0, vn1_red=85.0, vn0_st=0, vn1_st=0, vn0_dt=0.1, vn1_dt=-0.1),
            # 103: Open CR-Geom (rMax=110 >= 95 -> unblinded even at dt=5 ns)
            _make_event_dict(run=16023, eventID=103, crossingAngle=162.0, rMax=110.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
            # 104: Open CR-EdgeVN (rVetoNu=135 >= 120 -> unblinded even at dt=5 ns)
            _make_event_dict(run=16023, eventID=104, crossingAngle=163.0, xVetoNu=135.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
            # 105: Open CR-NonColl (distBCID=5 -> unblinded even at dt=5 ns)
            _make_event_dict(run=16023, eventID=105, crossingAngle=164.0, distanceToCollidingBCID=5, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
        ]

        masked_16023 = [
            # 9001: Standard 2-hit delayed SR-ZoneB (dt=(5,5))
            _make_event_dict(run=16023, eventID=9001, crossingAngle=170.0, vn0_raw=80.0, vn1_raw=85.0, vn0_red=80.0, vn1_red=85.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
            # 9002: Standard 1-hit delayed SR-ZoneB (VN1 active dt=6.0)
            _make_event_dict(run=16023, eventID=9002, crossingAngle=171.0, vn0_raw=5.0, vn1_raw=60.0, vn0_red=5.0, vn1_red=60.0, vn0_st=1, vn1_st=0, vn0_dt=0.0, vn1_dt=6.0),
            # 9003: Contradictory fit status=16 (GFIT_FAILED -> timing invalid -> fail-closed blinded!)
            _make_event_dict(run=16023, eventID=9003, crossingAngle=172.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=16, vn1_st=0, vn0_dt=0.0, vn1_dt=0.0),
            # 9004: Digitizer-2 GFIT_FAILED status=528 -> timing invalid -> fail-closed blinded!
            _make_event_dict(run=16023, eventID=9004, crossingAngle=173.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=528, vn1_st=0, vn0_dt=0.0, vn1_dt=0.0),
            # 9005: Saturated WAVE_OVERFLOW status=4 -> timing invalid -> fail-closed blinded!
            _make_event_dict(run=16023, eventID=9005, crossingAngle=174.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=4, vn1_st=0, vn0_dt=0.0, vn1_dt=0.0),
            # 9006: False zero-charge bug (raw=80, red=0.0, dt=5 ns) -> blinded!
            _make_event_dict(run=16023, eventID=9006, crossingAngle=175.0, vn0_raw=80.0, vn1_raw=5.0, vn0_red=0.0, vn1_red=5.0, vn0_st=0, vn1_st=1, vn0_dt=5.0, vn1_dt=0.0),
            # 9007: Exact Y_Trig == +20.0 boundary SR-ZoneB -> blinded!
            _make_event_dict(run=16023, eventID=9007, crossingAngle=176.0, yTrig=20.0, t0_q=6.0, t1_q=6.0, t2_q=6.0, t3_q=6.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
            # 9008: Exact Y_Trig == -20.0 boundary SR-ZoneB -> blinded!
            _make_event_dict(run=16023, eventID=9008, crossingAngle=177.0, yTrig=-20.0, t0_q=6.0, t1_q=6.0, t2_q=6.0, t3_q=6.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
            # 9009: Non-finite raw charge (NaN / +Inf) -> fail-closed blinded!
            _make_event_dict(run=16023, eventID=9009, crossingAngle=178.0, vn0_raw=float("nan"), vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=0, vn1_st=1, vn0_dt=5.0, vn1_dt=0.0),
            _make_event_dict(run=16023, eventID=9010, crossingAngle=179.0, vn0_raw=float("inf"), vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=0, vn1_st=1, vn0_dt=5.0, vn1_dt=0.0),
            # 9011: Missing aux entry for SR-ZoneB event -> blinded with ZERO log/counter leak!
            _make_event_dict(run=16023, eventID=9011, crossingAngle=180.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0, write_aux=False),
        ]

        base_in = tmp / "in_base_16023"
        base_aux = tmp / "aux_base_16023"
        aug_in = tmp / "in_aug_16023"
        aug_aux = tmp / "aux_aug_16023"
        for d in (base_in, base_aux, aug_in, aug_aux):
            d.mkdir()
        _write_synthetic_root(base_in / "data.root", open_16023)
        _write_synthetic_aux(base_aux / "aux.root", open_16023)
        _write_synthetic_root(aug_in / "data.root", open_16023 + masked_16023)
        _write_synthetic_aux(aug_aux / "aux.root", open_16023 + masked_16023)

        for cuts_name in ("cuts_timing.yaml", "cuts_timing_s1.yaml", "cuts_timing_strict.yaml", "cuts_timing_s2.yaml", "cuts_timing_zero_muon.yaml"):
            out_base = tmp / f"out_base_{cuts_name}.root"
            out_aug = tmp / f"out_aug_{cuts_name}.root"
            p_base = _run_analysis(
                base_in, base_aux, out_base,
                cuts_yaml=CONFIG_DIR / cuts_name,
                defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
                out_yaml=out_yaml,
                grl_yaml=grl_yaml,
                calib_dir=calib_dir,
                analysis_bin=analysis_bin,
            )
            p_aug = _run_analysis(
                aug_in, aug_aux, out_aug,
                cuts_yaml=CONFIG_DIR / cuts_name,
                defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
                out_yaml=out_yaml,
                grl_yaml=grl_yaml,
                calib_dir=calib_dir,
                analysis_bin=analysis_bin,
            )
            _assert_exact_zero_diff(
                out_base, out_aug, f"DATA/{cuts_name}",
                forbid_hists={"t0_down_preVetoNu", "VetoNu0_dt_preVetoNu", "VetoNu1_dt_preVetoNu"},
            )
            # Verify single event loop, guard version recorded, and ZERO masked eventID/counter leaks in logs
            assert "Total event loop runs: 1" in p_aug.stdout
            assert GUARD_VERSION in p_aug.stdout
            for bad_id in range(9001, 9012):
                assert str(bad_id) not in p_aug.stdout and str(bad_id) not in p_aug.stderr, (
                    f"Masked eventID {bad_id} leaked into logs!"
                )
            assert "Number of VetoNu0 reduced charge fallbacks: 0" in p_aug.stdout
            assert "missing VetoNu0 auxiliary data" not in p_aug.stdout and "missing VetoNu0 auxiliary data" not in p_aug.stderr

            # Verify open Zone A event 101 passed nt, Timing_Allow_SR_ZoneB == False, no internal _timing_* columns,
            # and all 5 open events are in eventID_pass
            fa = ROOT.TFile.Open(str(out_aug), "READ")
            nt_brs, nt_rows = _read_tree_rows(fa, "nt")
            _, ep_rows = _read_tree_rows(fa, "eventID_pass")
            _, meta_rows = _read_tree_rows(fa, "meta")
            fa.Close()
            assert len(nt_rows) == 1, f"Expected 1 Zone-A event in nt, got {len(nt_rows)}"
            assert len(ep_rows) == len(open_16023), f"Expected {len(open_16023)} open rows in eventID_pass, got {len(ep_rows)}"
            assert GUARD_VERSION in str(meta_rows[0])
            assert not any(b.startswith("_timing_") for b in nt_brs), (
                f"Internal _timing_* columns leaked into DATA nt: {[b for b in nt_brs if b.startswith('_timing_')]}"
            )
            allow_idx = nt_brs.index("Timing_Allow_SR_ZoneB")
            assert nt_rows[0][allow_idx] is False, "DATA MUST lock Timing_Allow_SR_ZoneB == False"
            t0_idx = nt_brs.index("t0_down")
            t0_ns_idx = nt_brs.index("t0_down_noSmear")
            assert isinstance(nt_rows[0][t0_ns_idx], (int, float)) and abs(float(nt_rows[0][t0_ns_idx]) - float(nt_rows[0][t0_idx])) < 1e-9, (
                f"DATA t0_down_noSmear must match t0_down: {nt_rows[0][t0_ns_idx]} vs {nt_rows[0][t0_idx]}"
            )
            v20_smear_idx = nt_brs.index("Veto20_mc_sigma_smear")
            v20_t1_idx = nt_brs.index("Veto20_t1")
            assert nt_rows[0][v20_smear_idx] == 0.0, f"DATA Veto20_mc_sigma_smear must be 0.0, got {nt_rows[0][v20_smear_idx]}"
            assert nt_rows[0][v20_t1_idx] != "NaN", "DATA Veto20_t1 must be finite on valid hit"
            print(f"PASS DATA zero-diff across meta/cutflow/histograms/eventID_pass/nt/logs for {cuts_name}")

        # ── Suite 2: Uncalibrated DATA mode (cuts.yaml without --timing-calib) ──
        # Note: in uncalibrated mode, CR-Prompt (102) is ALSO conservatively blinded because
        # calibrated timing is unavailable; baseline = ZoneA(101) + CR-Geom(103) + CR-EdgeVN(104) + CR-NonColl(105).
        open_nocalib = [ev for ev in open_16023 if ev["eventID"] != 102]
        nc_base_in = tmp / "in_nc_base"
        nc_base_aux = tmp / "aux_nc_base"
        nc_base_in.mkdir()
        nc_base_aux.mkdir()
        _write_synthetic_root(nc_base_in / "data.root", open_nocalib)
        _write_synthetic_aux(nc_base_aux / "aux.root", open_nocalib)
        out_nc_base = tmp / "out_nc_base.root"
        out_nc_aug = tmp / "out_nc_aug.root"
        _run_analysis(
            nc_base_in, nc_base_aux, out_nc_base,
            cuts_yaml=CONFIG_DIR / "cuts.yaml",
            defs_yaml=CONFIG_DIR / "definitions.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=None,
            analysis_bin=analysis_bin,
        )
        _run_analysis(
            aug_in, aug_aux, out_nc_aug,
            cuts_yaml=CONFIG_DIR / "cuts.yaml",
            defs_yaml=CONFIG_DIR / "definitions.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=None,
            analysis_bin=analysis_bin,
        )
        _assert_exact_zero_diff(out_nc_base, out_nc_aug, "DATA/cuts.yaml(no-timing-calib)", set())
        print("PASS DATA uncalibrated conservative guard zero-diff for cuts.yaml (no --timing-calib)")

        # ── Suite 3: Broken p0013 PS run 19415 (no native redQ, PS_charge=0, PS_raw=4.0 -> eff=3.712) ──
        open_p13 = [
            # Zone A event with broken PS fitted charge=0, raw=4.0 (eff=3.712 > 2.5 -> MUST PASS!)
            _make_event_dict(run=19415, eventID=201, ps0_q=0.0, ps1_q=0.0, ps0_raw=4.0, ps1_raw=4.0, vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1),
        ]
        masked_p13 = [
            # Delayed SR-ZoneB event with broken PS fitted charge=0, raw=4.0 (eff=3.712 > 2.5 -> MUST BE BLINDED!)
            _make_event_dict(run=19415, eventID=9201, ps0_q=0.0, ps1_q=0.0, ps0_raw=4.0, ps1_raw=4.0, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.0, vn1_dt=5.0),
        ]
        p13_base_in, p13_base_aux = tmp / "p13_base_in", tmp / "p13_base_aux"
        p13_aug_in, p13_aug_aux = tmp / "p13_aug_in", tmp / "p13_aug_aux"
        for d in (p13_base_in, p13_base_aux, p13_aug_in, p13_aug_aux):
            d.mkdir()
        _write_synthetic_root(p13_base_in / "data.root", open_p13, include_native_redq=False)
        _write_synthetic_aux(p13_base_aux / "aux.root", open_p13)
        _write_synthetic_root(p13_aug_in / "data.root", open_p13 + masked_p13, include_native_redq=False)
        _write_synthetic_aux(p13_aug_aux / "aux.root", open_p13 + masked_p13)

        out_p13_base = tmp / "out_p13_base.root"
        out_p13_aug = tmp / "out_p13_aug.root"
        _run_analysis(
            p13_base_in, p13_base_aux, out_p13_base,
            cuts_yaml=CONFIG_DIR / "cuts_timing.yaml",
            defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=calib_dir,
            analysis_bin=analysis_bin,
        )
        _run_analysis(
            p13_aug_in, p13_aug_aux, out_p13_aug,
            cuts_yaml=CONFIG_DIR / "cuts_timing.yaml",
            defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=calib_dir,
            analysis_bin=analysis_bin,
        )
        _assert_exact_zero_diff(
            out_p13_base, out_p13_aug, "DATA/p0013-run19415",
            forbid_hists={"t0_down_preVetoNu"},
        )
        fp13 = ROOT.TFile.Open(str(out_p13_aug), "READ")
        _, p13_nt = _read_tree_rows(fp13, "nt")
        fp13.Close()
        assert len(p13_nt) == 1, f"Open p0013 Zone-A event (eff=3.712>2.5) must pass cuts_timing.yaml! got {len(p13_nt)}"
        print("PASS p0013 run 19415: open eff=3.712 passes cuts_timing.yaml & SR-ZoneB eff=3.712 zero-diff blinded")

        # ── Suite 4: MC & ASIMOV modes preserve delayed SR-ZoneB, book t0_down_preVetoNu, & verify Stage 220 columns ──
        mc_in = tmp / "mc_in"
        mc_in.mkdir()
        mc_events = [
            # Zone A MC event
            _make_event_dict(run=200094, eventID=1, vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1),
            # Delayed 2-hit Zone B MC signal (dt=(5.5, 5.5) -> rescued by S1!)
            _make_event_dict(run=200094, eventID=2, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.5, vn1_dt=5.5),
            # Delayed 1-hit Zone B MC signal (VN1 dt=5.5 -> safely above t1>4.0 threshold in WP_Primary!)
            _make_event_dict(run=200094, eventID=3, vn0_raw=5.0, vn1_raw=70.0, vn0_red=5.0, vn1_red=70.0, vn0_st=1, vn1_st=0, vn0_dt=0.0, vn1_dt=5.5),
            # Delayed 2-hit with GFIT_FAILED (status=16) -> MUST NOT be rescued (strict timing status)!
            _make_event_dict(run=200094, eventID=4, vn0_raw=80.0, vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=16, vn1_st=0, vn0_dt=5.5, vn1_dt=5.5),
            # Delayed 2-hit with nonfinite raw_charge=NaN -> VetoNu_qraw_max=NaN -> MUST FAIL S1!
            _make_event_dict(run=200094, eventID=5, vn0_raw=float("nan"), vn1_raw=80.0, vn0_red=80.0, vn1_red=80.0, vn0_st=0, vn1_st=0, vn0_dt=5.5, vn1_dt=5.5),
            # Quiet baseline noise negative reduced charge (-0.15 pC) with late raw=80 pC -> ValidPhysical Zone A!
            _make_event_dict(run=200094, eventID=6, vn0_raw=80.0, vn1_raw=5.0, vn0_red=-0.15, vn1_red=5.0, vn0_st=0, vn1_st=1, vn0_dt=0.0, vn1_dt=0.0),
            # False zero-charge bug in native MC (red=0.0, raw=80.0, prompt dt=0.0) -> ExactZeroHighRawBug -> raw fallback fails Zone A!
            _make_event_dict(run=200094, eventID=7, vn0_raw=80.0, vn1_raw=5.0, vn0_red=0.0, vn1_red=5.0, vn0_st=0, vn1_st=1, vn0_dt=0.0, vn1_dt=0.0),
        ]
        _write_synthetic_root(mc_in / "mc.root", mc_events, include_native_redq=True)

        mc_check_channels = (
            "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
            "Timing01", "Timing23", "Preshower0", "Preshower1",
        )
        for mode_flag in ("--isMC", "--isAsimov"):
            out_mc = tmp / f"out_{mode_flag.strip('-')}.root"
            _run_analysis(
                mc_in, None, out_mc,
                cuts_yaml=CONFIG_DIR / "cuts_timing.yaml",
                defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
                out_yaml=out_yaml,
                grl_yaml=grl_yaml,
                calib_dir=calib_dir,
                extra_args=[mode_flag],
                analysis_bin=analysis_bin,
            )
            fmc = ROOT.TFile.Open(str(out_mc), "READ")
            brs, rows = _read_tree_rows(fmc, "nt")
            hists = _read_histograms(fmc)
            fmc.Close()
            assert not any(b.startswith("_timing_") for b in brs), (
                f"[{mode_flag}] Internal _timing_* columns leaked into MC nt: {[b for b in brs if b.startswith('_timing_')]}"
            )
            for req_col in (
                "t0_down_noSmear", "VetoNu0_dt_noSmear", "VetoNu1_dt_noSmear",
                "VetoNu_z_comb_cone", "delta_chi2_back_cone",
                "Timing_pretrim_unwrap_anomaly", "Timing_pretrim_suspect_16ns",
            ):
                assert req_col in brs, f"[{mode_flag}] Missing Stage 220 column '{req_col}' in nt"
            eid_idx = brs.index("eventID")
            kept_ids = sorted(int(r[eid_idx]) for r in rows)
            assert kept_ids == [1, 2, 3, 6], f"[{mode_flag}] Expected kept MC eventIDs [1,2,3,6], got {kept_ids}"
            assert "t0_down_preVetoNu" in hists, f"[{mode_flag}] Expected t0_down_preVetoNu to be booked in MC/Asimov"
            assert hists["t0_down_preVetoNu"][0] == len(mc_events), f"[{mode_flag}] Expected all {len(mc_events)} MC events in pre-VetoNu hist"

            row_by_eid = {int(r[eid_idx]): dict(zip(brs, r)) for r in rows}
            for eid, rmap in row_by_eid.items():
                assert isinstance(rmap["t0_down_noSmear"], (int, float)) and abs(float(rmap["t0_down_noSmear"])) < 1e-6, (
                    f"[{mode_flag}] eid={eid}: expected finite t0_down_noSmear ~ 0, got {rmap['t0_down_noSmear']}"
                )
                for ch in mc_check_channels:
                    assert rmap[f"{ch}_t1"] == "NaN", (
                        f"[{mode_flag}] eid={eid}: {ch}_t1 MUST be NaN in MC (P0-4), got {rmap[f'{ch}_t1']}"
                    )
                    if rmap[f"{ch}_timing_valid"]:
                        sm = rmap[f"{ch}_mc_sigma_smear"]
                        assert isinstance(sm, (int, float)) and float(sm) >= 0.0, (
                            f"[{mode_flag}] eid={eid}: valid {ch}_mc_sigma_smear must be finite >= 0, got {sm}"
                        )
            # Active 2-hit Zone B event 2: verify noSmear & cone columns
            r2 = row_by_eid[2]
            assert isinstance(r2["VetoNu0_dt_noSmear"], (int, float)) and abs(float(r2["VetoNu0_dt_noSmear"]) - 5.5) < 1e-6, (
                f"[{mode_flag}] eid=2 VetoNu0_dt_noSmear mismatch: {r2['VetoNu0_dt_noSmear']}"
            )
            assert isinstance(r2["VetoNu1_dt_noSmear"], (int, float)) and abs(float(r2["VetoNu1_dt_noSmear"]) - 5.5) < 1e-6, (
                f"[{mode_flag}] eid=2 VetoNu1_dt_noSmear mismatch: {r2['VetoNu1_dt_noSmear']}"
            )
            assert isinstance(r2["VetoNu_z_comb_cone"], (int, float)) and float(r2["VetoNu_z_comb_cone"]) > 0.0, (
                f"[{mode_flag}] eid=2 VetoNu_z_comb_cone must be finite > 0, got {r2['VetoNu_z_comb_cone']}"
            )
            assert isinstance(r2["delta_chi2_back_cone"], (int, float)) and float(r2["delta_chi2_back_cone"]) > 0.0, (
                f"[{mode_flag}] eid=2 delta_chi2_back_cone must be finite > 0, got {r2['delta_chi2_back_cone']}"
            )
            # Active 1-hit Zone B event 3 (VN1 active): verify noSmear & cone columns
            r3 = row_by_eid[3]
            assert isinstance(r3["VetoNu1_dt_noSmear"], (int, float)) and abs(float(r3["VetoNu1_dt_noSmear"]) - 5.5) < 1e-6, (
                f"[{mode_flag}] eid=3 VetoNu1_dt_noSmear mismatch: {r3['VetoNu1_dt_noSmear']}"
            )
            assert isinstance(r3["delta_chi2_back_cone"], (int, float)) and float(r3["delta_chi2_back_cone"]) > 0.0, (
                f"[{mode_flag}] eid=3 delta_chi2_back_cone must be finite > 0, got {r3['delta_chi2_back_cone']}"
            )
            print(
                f"PASS {mode_flag}: unblinded delayed SR-ZoneB rescued ({kept_ids}), "
                f"<Ch>_t1==NaN, <Ch>_mc_sigma_smear>=0, noSmear & cone columns verified"
            )

        # ── Suite 5: Unified 2023/2024 period boundary at run 14000 (P2 / AUDIT-006) ──
        p14k_in, p14k_aux = tmp / "p14k_in", tmp / "p14k_aux"
        p14k_in.mkdir()
        p14k_aux.mkdir()
        p14k_events = [
            _make_event_dict(run=13999, eventID=301, vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1),
            _make_event_dict(run=14000, eventID=302, vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1),
        ]
        _write_synthetic_root(p14k_in / "data_14k.root", p14k_events)
        _write_synthetic_aux(p14k_aux / "aux_14k.root", p14k_events)
        out_14k = tmp / "out_14k.root"
        _run_analysis(
            p14k_in, p14k_aux, out_14k,
            cuts_yaml=CONFIG_DIR / "cuts_timing.yaml",
            defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=calib_dir,
            analysis_bin=analysis_bin,
        )
        f14k = ROOT.TFile.Open(str(out_14k), "READ")
        nt14k = f14k.Get("nt")
        periods_by_run = {}
        for i in range(nt14k.GetEntries()):
            nt14k.GetEntry(i)
            periods_by_run[int(nt14k.run)] = (bool(nt14k.is2023Period), bool(nt14k.is2024Period))
        f14k.Close()
        assert periods_by_run == {13999: (True, False), 14000: (False, True)}, (
            f"14000 period boundary mismatch: {periods_by_run}"
        )
        print("PASS unified 14000 period boundary (run 13999 -> 2023, run 14000 -> 2024)")

        # ── Suite 6: Stage 220 BUG-1 post-trim unwrap semantics on open Zone-A DATA ──
        # Single redundant downstream channel (Veto10) shifted by +16.0 ns while 6 other
        # downstream channels across 4 stations sit at dt=0.0 -> Trimmed3Sigma trims Veto10,
        # pre-trim anomaly flags are True, post-trim Timing_unwrap_anomaly/Timing_suspect_16ns are False!
        bug1_in, bug1_aux = tmp / "bug1_in", tmp / "bug1_aux"
        bug1_in.mkdir()
        bug1_aux.mkdir()
        bug1_events = [
            _make_event_dict(
                run=16023, eventID=401,
                vn0_raw=5.0, vn1_raw=5.0, vn0_red=5.0, vn1_red=5.0, vn0_st=1, vn1_st=1,
                v10_dt=16.0,
            ),
        ]
        _write_synthetic_root(bug1_in / "data_bug1.root", bug1_events)
        _write_synthetic_aux(bug1_aux / "aux_bug1.root", bug1_events)
        out_bug1 = tmp / "out_bug1.root"
        _run_analysis(
            bug1_in, bug1_aux, out_bug1,
            cuts_yaml=CONFIG_DIR / "cuts_timing.yaml",
            defs_yaml=CONFIG_DIR / "definitions_timing.yaml",
            out_yaml=out_yaml,
            grl_yaml=grl_yaml,
            calib_dir=calib_dir,
            analysis_bin=analysis_bin,
        )
        fbug1 = ROOT.TFile.Open(str(out_bug1), "READ")
        b1_brs, b1_rows = _read_tree_rows(fbug1, "nt")
        fbug1.Close()
        assert len(b1_rows) == 1, f"BUG-1 open Zone-A event must pass nt, got {len(b1_rows)}"
        b1 = dict(zip(b1_brs, b1_rows[0]))
        assert b1["n_down_trimmed"] == 1, f"Expected 1 trimmed channel (Veto10), got {b1['n_down_trimmed']}"
        assert b1["Timing_pretrim_unwrap_anomaly"] is True, "Expected Timing_pretrim_unwrap_anomaly == True"
        assert b1["Timing_pretrim_suspect_16ns"] is True, "Expected Timing_pretrim_suspect_16ns == True"
        assert b1["Timing_unwrap_anomaly"] is False, "Expected post-trim Timing_unwrap_anomaly == False"
        assert b1["Timing_suspect_16ns"] is False, "Expected post-trim Timing_suspect_16ns == False"
        assert b1["down_passes_station_guard"] is True, "Expected down_passes_station_guard == True after trimming"
        assert b1["Timing_down_ok"] is True, "Expected Timing_down_ok == True after trimming"
        assert isinstance(b1["t0_down"], (int, float)) and abs(float(b1["t0_down"])) < 1e-6, (
            f"Expected t0_down ~ 0 after trimming +16ns Veto10, got {b1['t0_down']}"
        )
        print("PASS Stage 220 BUG-1 post-trim unwrap semantics (pretrim=True, posttrim=False, Timing_down_ok=True)")

    print("ALL end-to-end Analysis blinding & selection tests PASSED.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end adversarial blinding & Stage 220 verification on ./analysis")
    parser.add_argument(
        "--build-dir",
        default="build",
        help="Build directory containing the compiled 'analysis' binary (relative to repo root or absolute; default: build)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_e2e_tests(build_dir=_resolve_build_dir(args.build_dir))
