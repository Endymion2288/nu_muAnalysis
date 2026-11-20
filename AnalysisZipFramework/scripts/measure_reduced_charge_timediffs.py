#!/usr/bin/env python3
"""
Step 1.1: High-statistics multi-process measurement of throughgoing-muon station
localtime differences relative to VetoNu (ch 4, 5) across all 7 Run-3 Data eras
and MC (GENIE + FLUKA), matching MyWaveformTimeRangeAlg / NtupleDumperAlg semantics:
  - strict TimingBlindingGuard (v2.0-stage219-strict) exclusion on collision DATA:
    100% of collision-DATA kinematic SR-ZoneB events are excluded BEFORE forming the
    throughgoing mask (fail-closed if any blinding column is absent; AUDIT-001)
  - accept hits with strict timing status: st >= 0 and (st & ~512) == 0
  - reject non-finite or non-positive/sentinel localtime (lt <= 0 or lt >= 10000 ns)
    BEFORE adding +16.0 ns when (status & 512) != 0 (2nd digitizer offset; AUDIT-003)
  - Veto2 = {Veto20, Veto21} (ch 6,7 / 22,23)
  - Timing = {Timing0..3} (ch 8,9,10,11)
  - Preshower01 = {Preshower0, Preshower1} (ch 12,13)
  - Preshower0123 = {Preshower0..3} (ch 12,13,24,25 in 2025-2026)

Outputs:
  - workbook/stage216_timing_t5/reduced_charge_station_timediffs.tsv
  - workbook/stage216_timing_t5/fig0_reduced_charge_timediffs.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import uproot

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from timing_blinding_guard import (
    GUARD_VERSION,
    compute_blinded_mask,
    compute_effective_preshower_charge_arrays,
)

REPO_DIR = SCRIPT_DIR.parents[1]
MANIFEST_PATH = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
OUT_DIR = REPO_DIR / "workbook/stage216_timing_t5"

MAX_VALID_LOCALTIME_NS = 10000.0


def _resolve_run_files(run: int, reco_tag: str, max_files: int = 8) -> list[str]:
    r6 = f"{run:06d}"
    cands: list[str] = []
    if reco_tag == "2022_unfilt/r0021-r0023":
        cands = glob.glob(f"/eos/experiment/faser/phys/2022_unfilt/r0021-r0023/{r6}/*-PHYS.root") or glob.glob(
            f"/eos/experiment/faser/data0/phys/2022_back/r0021/{r6}/*-PHYS.root"
        )
    elif reco_tag == "2023_unfilt/r0021-r0023":
        cands = glob.glob(f"/eos/experiment/faser/phys/2023_unfilt/r0021-r0023/{r6}/*-PHYS.root") or glob.glob(
            f"/eos/experiment/faser/data0/phys/2023_back/r0021/{r6}/*-PHYS.root"
        )
    elif reco_tag == "2024_unfilt/r0022-r0023":
        cands = glob.glob(f"/eos/experiment/faser/phys/2024_unfilt/r0022-r0023/{r6}/*-PHYS.root") or glob.glob(
            f"/eos/experiment/faser/data0/phys/2024_back/r0022/{r6}/*-PHYS.root"
        )
    elif "/" in reco_tag:
        cands = glob.glob(f"/eos/experiment/faser/phys/{reco_tag}/{r6}/*-PHYS.root")
    elif reco_tag.startswith("mc_genie_"):
        cands = glob.glob(f"/eos/experiment/fasernu-data0/faser/sim/mc24/genie/{r6}/bck/s001*/*-PHYS.root")
    elif reco_tag.startswith("mc_fluka_"):
        era = reco_tag.split("_")[-1]
        cands = glob.glob(f"/eos/experiment/faser/sim/{era}/fluka/{r6}/bck/s001*-r0019/*-PHYS.root")
    good = [f for f in sorted(cands) if os.path.getsize(f) > 500_000]
    if not good:
        good = [f for f in sorted(cands) if os.path.getsize(f) > 10_000]
    return good[:max_files]


def _extract_lead_track_kinematics(a: dict[str, Any], n: int, vpre: str) -> dict[str, np.ndarray]:
    """Extract leading-track (argmax Track_pz0) scalar kinematics for blinding guard."""
    out = {
        "lead_y_at_trig": np.full(n, np.nan, dtype=np.float64),
        "lead_pz0_gev": np.full(n, np.nan, dtype=np.float64),
        "lead_n_layers": np.zeros(n, dtype=np.uint32),
        "lead_ndof": np.full(n, np.nan, dtype=np.float64),
        "lead_chi2_ndf": np.full(n, np.nan, dtype=np.float64),
        "lead_r_max": np.full(n, np.nan, dtype=np.float64),
        "lead_r_ift": np.full(n, np.nan, dtype=np.float64),
        "lead_r_vetonu": np.full(n, np.nan, dtype=np.float64),
        "lead_theta_mrad": np.full(n, np.nan, dtype=np.float64),
    }
    pz_arr = a["Track_pz0"]
    px_arr = a["Track_px0"]
    py_arr = a["Track_py0"]
    nl_arr = a["Track_nLayers"]
    nd_arr = a["Track_nDoF"]
    c2_arr = a["Track_Chi2"]
    rm_arr = a["Track_r_atMaxRadius"]
    x2_arr = a["Track_X_atVetoStation2"]
    y2_arr = a["Track_Y_atVetoStation2"]
    xvn_arr = a["Track_X_atVetoNu"]
    yvn_arr = a["Track_Y_atVetoNu"]
    ytr_arr = a["Track_Y_atTrig"]

    for i in range(n):
        pzs = pz_arr[i]
        if len(pzs) == 0:
            continue
        pzs_np = np.asarray(pzs, dtype=np.float64)
        idx = int(np.argmax(pzs_np))
        pz = float(pzs_np[idx])
        px = float(px_arr[i][idx]) if idx < len(px_arr[i]) else np.nan
        py = float(py_arr[i][idx]) if idx < len(py_arr[i]) else np.nan
        nd = float(nd_arr[i][idx]) if idx < len(nd_arr[i]) else np.nan
        c2 = float(c2_arr[i][idx]) if idx < len(c2_arr[i]) else np.nan
        nl = float(nl_arr[i][idx]) if idx < len(nl_arr[i]) else np.nan
        out["lead_pz0_gev"][i] = pz / 1000.0
        out["lead_n_layers"][i] = int(nl) if (np.isfinite(nl) and nl >= 0.0) else 0
        out["lead_ndof"][i] = nd
        out["lead_chi2_ndf"][i] = (c2 / nd) if (np.isfinite(c2) and np.isfinite(nd) and nd != 0.0) else np.nan
        out["lead_r_max"][i] = float(rm_arr[i][idx]) if idx < len(rm_arr[i]) else np.nan
        if idx < len(x2_arr[i]) and idx < len(y2_arr[i]):
            out["lead_r_ift"][i] = float(np.hypot(x2_arr[i][idx], y2_arr[i][idx]))
        if idx < len(xvn_arr[i]) and idx < len(yvn_arr[i]):
            out["lead_r_vetonu"][i] = float(np.hypot(xvn_arr[i][idx], yvn_arr[i][idx]))
        if idx < len(ytr_arr[i]):
            out["lead_y_at_trig"][i] = float(ytr_arr[i][idx])
        if np.isfinite(px) and np.isfinite(py) and np.isfinite(pz) and pz != 0.0:
            out["lead_theta_mrad"][i] = float(np.arctan(np.hypot(px, py) / pz) * 1000.0)
    return out


def select_unblinded_throughgoing_timediffs(
    a: dict[str, Any],
    *,
    is_mc: bool,
    vpre: str = "Veto",
    has_ps23: bool = False,
    has_native_redq: bool = False,
) -> dict[str, Any]:
    """Select strictly unblinded throughgoing-muon station localtime diffs.

    On collision DATA (`is_mc=False`), enforces `timing_blinding_guard.compute_blinded_mask`
    in conservative pre-calibration mode (`has_calibrated_time=False, raw_delay_max_ns=None`),
    guaranteeing 0 collision SR-ZoneB events can ever enter the throughgoing mask.
    """
    lt_arr = np.asarray(a["longTracks"])
    n = len(lt_arr)
    if n == 0:
        return {"ok": False, "n_blinded": 0}

    vn0_raw = np.asarray(a["VetoNu0_raw_charge"], dtype=np.float32)
    vn1_raw = np.asarray(a["VetoNu1_raw_charge"], dtype=np.float32)
    v20_q = np.asarray(a[f"{vpre}20_charge"], dtype=np.float32)
    v21_q = np.asarray(a[f"{vpre}21_charge"], dtype=np.float32)

    if is_mc:
        blinded = np.zeros(n, dtype=bool)
    else:
        required_data_keys = [
            "run",
            "distanceToCollidingBCID",
            "longTracks",
            f"{vpre}20_charge",
            f"{vpre}21_charge",
            "Timing0_charge",
            "Timing1_charge",
            "Timing2_charge",
            "Timing3_charge",
            "Preshower0_charge",
            "Preshower1_charge",
            "Track_px0",
            "Track_py0",
            "Track_pz0",
            "Track_nLayers",
            "Track_nDoF",
            "Track_Chi2",
            "Track_r_atMaxRadius",
            "Track_X_atVetoStation2",
            "Track_Y_atVetoStation2",
            "Track_X_atVetoNu",
            "Track_Y_atVetoNu",
            "Track_Y_atTrig",
            "VetoNu0_raw_charge",
            "VetoNu1_raw_charge",
        ]
        missing = [k for k in required_data_keys if k not in a]
        if missing:
            raise KeyError(
                f"TimingBlindingGuard ({GUARD_VERSION}) fail-closed refusal on DATA: "
                f"missing required blinding columns {missing}"
            )

        lead = _extract_lead_track_kinematics(a, n, vpre)
        run_arr = np.asarray(a["run"], dtype=np.int64)
        broken_ps = (~bool(has_native_redq)) & (run_arr >= 19413) & (run_arr <= 20142)
        ps0_q = np.asarray(a["Preshower0_charge"], dtype=np.float32)
        ps1_q = np.asarray(a["Preshower1_charge"], dtype=np.float32)
        ps0_raw = np.asarray(a["Preshower0_raw_charge"], dtype=np.float32) if "Preshower0_raw_charge" in a else np.full(n, np.nan, dtype=np.float32)
        ps1_raw = np.asarray(a["Preshower1_raw_charge"], dtype=np.float32) if "Preshower1_raw_charge" in a else np.full(n, np.nan, dtype=np.float32)
        ps0_eff = compute_effective_preshower_charge_arrays(broken_ps, ps0_q, ps0_raw)
        ps1_eff = compute_effective_preshower_charge_arrays(broken_ps, ps1_q, ps1_raw)

        t_bot = np.asarray(a["Timing0_charge"], dtype=np.float32) + np.asarray(a["Timing1_charge"], dtype=np.float32)
        t_top = np.asarray(a["Timing2_charge"], dtype=np.float32) + np.asarray(a["Timing3_charge"], dtype=np.float32)
        vn0_red = np.asarray(a["VetoNu0_reduced_charge"], dtype=np.float32) if "VetoNu0_reduced_charge" in a else None
        vn1_red = np.asarray(a["VetoNu1_reduced_charge"], dtype=np.float32) if "VetoNu1_reduced_charge" in a else None

        # Conservative orthogonal blinding: exclude ALL collision-DATA kinematic SR-ZoneB events
        # (has_calibrated_time=False, raw_delay_max_ns=None -> blinds every SR-ZoneB candidate).
        blinded = compute_blinded_mask(
            is_mc=False,
            distance_to_colliding_bcid=np.asarray(a["distanceToCollidingBCID"], dtype=np.int32),
            long_tracks=lt_arr.astype(np.int32),
            veto20_charge=v20_q,
            veto21_charge=v21_q,
            timing_charge_top=t_top,
            timing_charge_bottom=t_bot,
            preshower0_charge=ps0_q,
            preshower1_charge=ps1_q,
            preshower0_charge_eff=ps0_eff,
            preshower1_charge_eff=ps1_eff,
            lead_y_at_trig=lead["lead_y_at_trig"],
            lead_pz0_gev=lead["lead_pz0_gev"],
            lead_n_layers=lead["lead_n_layers"],
            lead_ndof=lead["lead_ndof"],
            lead_chi2_ndf=lead["lead_chi2_ndf"],
            lead_r_max=lead["lead_r_max"],
            lead_r_ift=lead["lead_r_ift"],
            lead_r_vetonu=lead["lead_r_vetonu"],
            lead_theta_mrad=lead["lead_theta_mrad"],
            vetonu0_raw_charge=vn0_raw,
            vetonu1_raw_charge=vn1_raw,
            vetonu0_reduced_charge=vn0_red,
            vetonu1_reduced_charge=vn1_red,
            has_calibrated_time=False,
            raw_delay_max_ns=None,
        )

    # Strictly orthogonal throughgoing muon selection (never includes blinded SR-ZoneB DATA)
    m = (
        (~blinded)
        & (lt_arr > 0)
        & np.isfinite(vn0_raw)
        & np.isfinite(vn1_raw)
        & (vn0_raw > 40.0)
        & (vn1_raw > 40.0)
        & ((np.isfinite(v20_q) & (v20_q > 40.0)) | (np.isfinite(v21_q) & (v21_q > 40.0)))
    )
    if np.any(m & blinded):
        raise RuntimeError("TimingBlindingGuard invariant violated in measure_reduced_charge_timediffs.py!")

    n_blinded = int(np.sum(blinded))
    if not np.any(m):
        return {"ok": False, "n_blinded": n_blinded}

    def _mean_lt(pairs: list[tuple[str, str]]) -> np.ndarray:
        n_sel = int(np.count_nonzero(m))
        s = np.zeros(n_sel, dtype=np.float64)
        cnt = np.zeros(n_sel, dtype=np.int32)
        for lk, sk in pairs:
            st = np.asarray(a[sk])[m].astype(np.int64)
            lt = np.asarray(a[lk])[m].astype(np.float64)
            # Strict timing status (only 0 or 512) and physically valid positive localtime
            # checked BEFORE adding +16 ns for digitizer 2 (AUDIT-003).
            ok = (st >= 0) & ((st & ~512) == 0) & np.isfinite(lt) & (lt > 0.0) & (lt < MAX_VALID_LOCALTIME_NS)
            corr = np.where((st & 512) != 0, 16.0, 0.0)
            s += np.where(ok, lt + corr, 0.0)
            cnt += ok.astype(np.int32)
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)

    t_vn = _mean_lt([("VetoNu0_localtime", "VetoNu0_status"), ("VetoNu1_localtime", "VetoNu1_status")])
    t_v2 = _mean_lt([(f"{vpre}20_localtime", f"{vpre}20_status"), (f"{vpre}21_localtime", f"{vpre}21_status")])
    t_tr = _mean_lt(
        [
            ("Timing0_localtime", "Timing0_status"),
            ("Timing1_localtime", "Timing1_status"),
            ("Timing2_localtime", "Timing2_status"),
            ("Timing3_localtime", "Timing3_status"),
        ]
    )
    t_ps01 = _mean_lt([("Preshower0_localtime", "Preshower0_status"), ("Preshower1_localtime", "Preshower1_status")])
    res: dict[str, Any] = {
        "ok": True,
        "n_blinded": n_blinded,
        "n_selected": int(np.count_nonzero(m)),
        "vv": (t_v2 - t_vn).astype(np.float32),
        "vt": (t_tr - t_vn).astype(np.float32),
        "vp01": (t_ps01 - t_vn).astype(np.float32),
    }
    if has_ps23:
        t_ps0123 = _mean_lt(
            [
                ("Preshower0_localtime", "Preshower0_status"),
                ("Preshower1_localtime", "Preshower1_status"),
                ("Preshower2_localtime", "Preshower2_status"),
                ("Preshower3_localtime", "Preshower3_status"),
            ]
        )
        res["vp0123"] = (t_ps0123 - t_vn).astype(np.float32)
    return res


def _scan_single_file(task: tuple[str, str, int]) -> dict[str, Any]:
    group, path, max_entries = task
    is_mc = group.startswith("MC_")
    try:
        f = uproot.open(path)
        if "nt" not in f:
            return {"group": group, "ok": False}
        nt = f["nt"]
        if nt.num_entries == 0:
            return {"group": group, "ok": False}
        keys = set(nt.keys())
        vpre = "VetoSt" if "VetoSt20_localtime" in keys else "Veto"
        has_ps23 = "Preshower2_localtime" in keys and "Preshower3_localtime" in keys
        has_native_redq = "VetoNu0_reduced_charge" in keys and "VetoNu1_reduced_charge" in keys
        cols = [
            "longTracks",
            "VetoNu0_raw_charge",
            "VetoNu1_raw_charge",
            f"{vpre}20_charge",
            f"{vpre}21_charge",
            "VetoNu0_localtime",
            "VetoNu0_status",
            "VetoNu1_localtime",
            "VetoNu1_status",
            f"{vpre}20_localtime",
            f"{vpre}20_status",
            f"{vpre}21_localtime",
            f"{vpre}21_status",
            "Timing0_localtime",
            "Timing0_status",
            "Timing1_localtime",
            "Timing1_status",
            "Timing2_localtime",
            "Timing2_status",
            "Timing3_localtime",
            "Timing3_status",
            "Preshower0_localtime",
            "Preshower0_status",
            "Preshower1_localtime",
            "Preshower1_status",
        ]
        if not is_mc:
            # Mandatory blinding guard branches on DATA (fail-closed if absent)
            cols += [
                "run",
                "distanceToCollidingBCID",
                "Timing0_charge",
                "Timing1_charge",
                "Timing2_charge",
                "Timing3_charge",
                "Preshower0_charge",
                "Preshower1_charge",
                "Track_px0",
                "Track_py0",
                "Track_pz0",
                "Track_nLayers",
                "Track_nDoF",
                "Track_Chi2",
                "Track_r_atMaxRadius",
                "Track_X_atVetoStation2",
                "Track_Y_atVetoStation2",
                "Track_X_atVetoNu",
                "Track_Y_atVetoNu",
                "Track_Y_atTrig",
            ]
            if "Preshower0_raw_charge" in keys and "Preshower1_raw_charge" in keys:
                cols += ["Preshower0_raw_charge", "Preshower1_raw_charge"]
            if has_native_redq:
                cols += ["VetoNu0_reduced_charge", "VetoNu1_reduced_charge"]
        if has_ps23:
            cols += [
                "Preshower2_localtime",
                "Preshower2_status",
                "Preshower3_localtime",
                "Preshower3_status",
            ]
        stop = min(nt.num_entries, max_entries) if max_entries > 0 else nt.num_entries
        a = nt.arrays(cols, entry_stop=stop, library="np")
    except Exception:
        return {"group": group, "ok": False}

    try:
        res = select_unblinded_throughgoing_timediffs(
            a,
            is_mc=is_mc,
            vpre=vpre,
            has_ps23=has_ps23,
            has_native_redq=has_native_redq,
        )
    except Exception:
        return {"group": group, "ok": False}
    res["group"] = group
    return res


def _fit_peak(arr: np.ndarray, lo: float = -10.0, hi: float = 80.0) -> dict[str, Any]:
    arr = arr[np.isfinite(arr) & (arr > lo) & (arr < hi)]
    if len(arr) < 30:
        return {"n": int(len(arr)), "peak_ns": float("nan"), "sigma_ns": float("nan"), "median_ns": float("nan"), "edges": None, "counts": None}
    edges = np.arange(lo, hi + 0.02, 0.02)
    counts, _ = np.histogram(arr, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ib = int(np.argmax(counts))
    mode_c = float(centers[ib])
    fit_m = np.abs(centers - mode_c) <= 1.2
    xc = centers[fit_m]
    yc = counts[fit_m].astype(np.float64)
    win = arr[np.abs(arr - mode_c) <= 1.5]
    med = float(np.median(win)) if len(win) else mode_c
    sig_est = float(np.std(win)) if len(win) else 0.5

    def _gauss(x: np.ndarray, amp: float, mu: float, sig: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)

    peak = med
    sigma = sig_est
    try:
        popt, _ = curve_fit(
            _gauss,
            xc,
            yc,
            p0=[float(np.max(yc)), mode_c, max(0.2, sig_est)],
            bounds=([0.0, mode_c - 1.5, 0.05], [1e12, mode_c + 1.5, 5.0]),
            maxfev=2000,
        )
        peak = float(popt[1])
        sigma = float(abs(popt[2]))
    except Exception:
        pass
    return {
        "n": int(len(arr)),
        "peak_ns": round(peak, 4),
        "sigma_ns": round(sigma, 4),
        "median_ns": round(med, 4),
        "edges": centers,
        "counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--max-entries-per-file", type=int, default=250000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(MANIFEST_PATH.read_text())

    # Pick top-luminosity runs for every era + 2025/p0013 vs p0014 split
    by_tag: dict[str, list[tuple[float, int, str]]] = {}
    for r_str, info in m["runs"].items():
        per = info["period"]
        rt = info["reco_tag"]
        key = per if per != "2025" else f"2025_{rt.split('/')[-1]}"
        by_tag.setdefault(key, []).append((info["lumi_pb_inverse"], int(r_str), rt))

    groups: list[tuple[str, list[str]]] = []
    ordered_keys = ["2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025_p0013", "2025_p0014", "2026"]
    for gk in ordered_keys:
        lst = sorted(by_tag.get(gk, []), reverse=True)
        files: list[str] = []
        for _, rn, rt in lst[:3]:
            files.extend(_resolve_run_files(rn, rt, max_files=4))
        groups.append((gk, files[:8]))

    # Add 2025 combined + GENIE + FLUKA
    groups.append(("MC_GENIE_2022_23", _resolve_run_files(200082, "mc_genie_22", max_files=8)))
    groups.append(("MC_GENIE_2024_noCN", _resolve_run_files(200093, "mc_genie_24", max_files=8)))
    groups.append(("MC_GENIE_2024_CaloNu", _resolve_run_files(200139, "mc_genie_cn", max_files=8)))
    groups.append(("MC_FLUKA_2024", _resolve_run_files(210021, "mc_fluka_mc24", max_files=12)))

    tasks: list[tuple[str, str, int]] = []
    for gk, fl in groups:
        for fn in fl:
            tasks.append((gk, fn, args.max_entries_per_file))

    print(
        f"[Step 1.1] Scanning {len(tasks)} files across {len(groups)} eras using {args.workers} processes "
        f"(TimingBlindingGuard={GUARD_VERSION})...",
        flush=True,
    )
    collected: dict[str, dict[str, list[np.ndarray]]] = {gk: {"vv": [], "vt": [], "vp01": [], "vp0123": []} for gk, _ in groups}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_single_file, tasks):
            if not res.get("ok"):
                continue
            g = res["group"]
            collected[g]["vv"].append(res["vv"])
            collected[g]["vt"].append(res["vt"])
            collected[g]["vp01"].append(res["vp01"])
            if "vp0123" in res:
                collected[g]["vp0123"].append(res["vp0123"])

    # Combine 2025_p0013 + 2025_p0014 for overall 2025 and 2025+2026 unified peak check
    for comb_name, parts in [("2025_all", ["2025_p0013", "2025_p0014"]), ("2025_2026_all", ["2025_p0013", "2025_p0014", "2026"])]:
        collected[comb_name] = {
            k: sum((collected[p][k] for p in parts if collected[p][k]), [])
            for k in ("vv", "vt", "vp01", "vp0123")
        }

    rows: list[dict[str, Any]] = []
    fit_cache: dict[str, dict[str, Any]] = {}
    all_order = ordered_keys + ["2025_all", "2025_2026_all", "MC_GENIE_2022_23", "MC_GENIE_2024_noCN", "MC_GENIE_2024_CaloNu", "MC_FLUKA_2024"]
    for gk in all_order:
        d = collected[gk]
        vv_f = _fit_peak(np.concatenate(d["vv"])) if d["vv"] else _fit_peak(np.array([]))
        vt_f = _fit_peak(np.concatenate(d["vt"])) if d["vt"] else _fit_peak(np.array([]))
        vp_f = _fit_peak(np.concatenate(d["vp01"])) if d["vp01"] else _fit_peak(np.array([]))
        vp03_f = _fit_peak(np.concatenate(d["vp0123"])) if d["vp0123"] else _fit_peak(np.array([]))
        fit_cache[gk] = {"vv": vv_f, "vt": vt_f, "vp01": vp_f, "vp0123": vp03_f}
        row = {
            "era": gk,
            "N_muons": vv_f["n"],
            "Veto2_minus_VetoNu_peak_ns": vv_f["peak_ns"],
            "Veto2_minus_VetoNu_sigma_ns": vv_f["sigma_ns"],
            "Timing_minus_VetoNu_peak_ns": vt_f["peak_ns"],
            "Timing_minus_VetoNu_sigma_ns": vt_f["sigma_ns"],
            "PS01_minus_VetoNu_peak_ns": vp_f["peak_ns"],
            "PS01_minus_VetoNu_sigma_ns": vp_f["sigma_ns"],
            "PS0123_minus_VetoNu_peak_ns": vp03_f["peak_ns"],
            "PS0123_minus_VetoNu_sigma_ns": vp03_f["sigma_ns"],
        }
        rows.append(row)
        print(
            f"  {gk:22s}: N={row['N_muons']:7d} | Veto2-VN={row['Veto2_minus_VetoNu_peak_ns']:7.4f}±{row['Veto2_minus_VetoNu_sigma_ns']:.2f} "
            f"| Trig-VN={row['Timing_minus_VetoNu_peak_ns']:7.4f}±{row['Timing_minus_VetoNu_sigma_ns']:.2f} "
            f"| PS01-VN={row['PS01_minus_VetoNu_peak_ns']:7.4f}±{row['PS01_minus_VetoNu_sigma_ns']:.2f}",
            flush=True,
        )

    tsv_path = OUT_DIR / "reduced_charge_station_timediffs.tsv"
    with open(tsv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # Diagnostic Figure fig0: Veto2-VetoNu & Preshower-VetoNu spectra across Run-3 periods
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    plot_eras = [
        ("2022", "2022 (r0021-r0023)", "#1f77b4", "-"),
        ("2023", "2023 (r0021-r0023)", "#ff7f0e", "-"),
        ("2024_preCaloNu", "2024 pre-CaloNu", "#2ca02c", "-"),
        ("2024_CaloNu", "2024 CaloNu (ch 22,23 +16 ns)", "#d62728", "-"),
        ("2024_postCaloNu", "2024 post-CaloNu", "#9467bd", "-"),
        ("2025_all", "2025 (p0013+p0014, new PS PMTs)", "#8c564b", "--"),
        ("2026", "2026 (p0015, new PS PMTs)", "#e377c2", "-."),
    ]
    for ek, lbl, col, ls in plot_eras:
        fv = fit_cache[ek]["vv"]
        if fv["edges"] is not None:
            m_w = (fv["edges"] >= 30.0) & (fv["edges"] <= 39.0)
            y = fv["counts"][m_w] / max(float(np.max(fv["counts"][m_w])), 1.0)
            axes[0].plot(fv["edges"][m_w], y, color=col, ls=ls, lw=1.6, label=f"{lbl}: {fv['peak_ns']:.3f} ns")
        fp = fit_cache[ek]["vp01"]
        if fp["edges"] is not None:
            m_w = (fp["edges"] >= 10.0) & (fp["edges"] <= 58.0)
            y = fp["counts"][m_w] / max(float(np.max(fp["counts"][m_w])), 1.0)
            axes[1].plot(fp["edges"][m_w], y, color=col, ls=ls, lw=1.6, label=f"{lbl}: {fp['peak_ns']:.3f} ns")
    axes[0].set_title(r"Veto2 $-$ VetoNu localtime (unblinded orthogonal $\mu$)")
    axes[0].set_xlabel(r"$t_{\mathrm{Veto2}} - t_{\mathrm{VetoNu}}$ [ns]")
    axes[0].set_ylabel("Normalized counts / 0.02 ns")
    axes[0].legend(fontsize=8)
    axes[1].set_title(r"Preshower(0,1) $-$ VetoNu localtime (2025–2026 $-39.4$ ns shift)")
    axes[1].set_xlabel(r"$t_{\mathrm{PS01}} - t_{\mathrm{VetoNu}}$ [ns]")
    axes[1].axvline(53.625, color="black", ls=":", lw=1.2, label="Hardcoded NtupleDumper (53.625 ns)")
    axes[1].legend(fontsize=8, loc="upper center")
    fig.suptitle("Run 3 Station Localtime Differences Used in Reduced VetoNu Charge Window", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig0_reduced_charge_timediffs.png")
    plt.close(fig)
    print(f"[Step 1.1 Done] wall={time.perf_counter() - t0:.2f}s -> {tsv_path}", flush=True)


if __name__ == "__main__":
    main()
