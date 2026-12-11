#!/usr/bin/env python3
"""
explore_noredq_timing_bdt.py — Stage 223 WP-BDT Part 2 (Gates 1–5)

End-to-end No-`reduced_charge` Timing + Raw-PHYS Ntuple Pilot + Stratified Monotonic
GPU XGBoost / Native GPU TreeSHAP / Pareto Cut Distillation / Full Run-3 B1..B5
(including Multi-BCID Periodic B5) & 30-Bin nu_mu Cross-Section Unfolding.

Strict Safety & Physics Invariants:
  1. ZERO Blinding Compromise (Gate 1): Hard-asserts `blinding_leaked_data == 0`
     across 100% of raw Tier-1 Data rows (matching TimingBlindingGuard.h:99-136 &
     s223_vault_noredq_extractor.cxx:991-998,1146: `down.valid` = finite `t0_down`,
     fail-closed OR across BOTH `rawQ` and `redQ`, and `VN0/1` valid) AND 100% of
     Tier-2 Data rows (`0` Kin-SR rows).
  2. ZERO `reduced_charge`, ZERO SR/CR geometry variables, and ZERO CR-LowPz
     selection variables (`lead_pz0_gev, lead_p0_gev, lead_n_layers`) in any BDT
     feature vector.
  3. Domain-Shift Quarantine (Gate 2): Features failing CR-LowPz Data-vs-FLUKA
     audit (`|1D_AUC - 0.5| > 0.06` or `> 3x` cut-region tail mismatch, explicitly
     catching `VetoNu_width`) are quarantined in the primary BDT and evaluated in
     an explicit dual ablation; Tier-2 paired comparison uses strictly audited
     `clean_tier2` with finite-rate parity.
  4. Strict 1-CPU-Core + Single Tesla T4 GPU discipline (`OMP/OPENBLAS/MKL/NUMEXPR/NUMBA=1`).
  5. Mandatory Stage 222 Parity Check (`S0: 6.242%`, `WP_Primary: 6.247%`) and
     `timing_bkg_likelihood_fast` vs frozen `timing_bkg_likelihood` `< 1e-6` check
     executed and asserted BEFORE Gate 4 Optuna & No-RedQ reporting.
"""

from __future__ import annotations

import os

# Enforce strict single-CPU-core discipline before importing BLAS / OpenMP / Numba / Torch / XGBoost
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
import uproot
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
import optimize_freeze_t5 as t5

# ---------------------------------------------------------------------------
# Global Constants & Strict Invariants
# ---------------------------------------------------------------------------
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns

# Extended VetoNu physical paddle bounds (matching bs_hits_xy_extractor.cxx & WP-BS)
OMEGA_VN_XMIN = -140.0
OMEGA_VN_XMAX = +160.0
OMEGA_VN_YMIN = -196.0
OMEGA_VN_YMAX = +154.0

# Exact region IDs (s223_vault_noredq_extractor.cxx)
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8

# Exact 16-bit T5 flags
FLAG_HAS_REDQ = 1 << 0
FLAG_PASS_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_DOWN_A_VALID = 1 << 3
FLAG_DOWN_B_VALID = 1 << 4
FLAG_DOWN_A_GE2 = 1 << 5
FLAG_DOWN_B_GE2 = 1 << 6
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_ZONEA_RED = 1 << 9
FLAG_ZONEA_RAW = 1 << 10
FLAG_ZONEA_ERA = 1 << 11
FLAG_VN0_ACT_ERA = 1 << 12
FLAG_VN1_ACT_ERA = 1 << 13
FLAG_PASS_LEAD_TRK = 1 << 14
FLAG_PASS_NOM_SR = 1 << 15

PERIOD_ID_TO_NAME = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025",
    6: "2026",
}
W_CAPS_ORDER = [(10.0, "w10p0"), (12.0, "w12p0"), (16.0, "w16p0"), (19.5, "w19p5")]

# Non-additive metadata / string columns in run_ledger (PhysicsVaultSchema.h:716-767)
NON_ADDITIVE_LEDGER_COLS = frozenset({
    "run", "period", "fill_hist",
    "is_mc", "is_genie", "is_cosmic",
    "has_veto11", "has_ps23", "has_muon",
    "has_reduced_charge", "effective_has_reduced_charge",
    "has_vetogm", "broken_ps_p0013", "dead_vetonu_hv",
    "fill_mode", "fill_mode_cnt",
})

# Strictly forbidden from ANY BDT feature matrix:
#   - No reduced_charge (q0_red, q1_red)
#   - No SR/CR boundary geometry (r_max, r_ift, r_vn, theta_mrad, trk_x/y_vn, x/y_v1, crossing_angle)
#   - No CR-LowPz definition shortcuts (lead_pz0_gev, pz0_gev, lead_p0_gev, p0_gev, lead_n_layers)
FORBIDDEN_BDT_COLS = frozenset({
    "q0_red", "q1_red",
    "r_max", "r_ift", "r_vn", "theta_mrad",
    "trk_x_vn", "trk_y_vn", "x_vn_mm", "y_vn_mm",
    "x_v1", "y_v1", "x_v1_mm", "y_v1_mm",
    "crossing_angle", "crossing_angle_urad",
    "lead_pz0_gev", "pz0_gev", "lead_p0_gev", "p0_gev", "lead_n_layers",
})

# Stage 222 frozen parity targets (workbook/stage222_perf_100x/from_vault/t5/frozen_working_points.tsv)
S222_REF_S0_STOT = 1317.74
S222_REF_S0_XSEC_PCT = 6.242
S222_REF_PRIMARY_STOT = 1377.34
S222_REF_PRIMARY_SREC = 59.60
S222_REF_PRIMARY_BUL90 = 9.9509
S222_REF_PRIMARY_XSEC_PCT = 6.247

# Stage 222 canonical frozen WPs (with reduced_charge, for parity & apples-to-apples benchmark)
S222_FROZEN_WPS = [
    ("S0", {"name": "S0_baseline", "strategy": "S0", "wmax": 12.0, "q2hit_max": 180.0, "tmax": 16.0, "za_mode": "era"}),
    ("WP_Primary", {
        "name": "S1_t2_3.5_t1_4.0_Q180_w10_tm18", "strategy": "S1",
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True, "drop_2526_2hit": False,
        "t2": 3.5, "t1": 4.0, "q2hit_max": 180.0, "wmax": 10.0, "tmax": 18.0, "za_mode": "era",
    }),
    ("WP_Strict", {
        "name": "S1_t2_3.5_t1_4.0_Q150_w10_tm16", "strategy": "S1",
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True, "drop_2526_2hit": False,
        "t2": 3.5, "t1": 4.0, "q2hit_max": 150.0, "wmax": 10.0, "tmax": 16.0, "za_mode": "era",
    }),
    ("WP_S2", {
        "name": "S2_dc25_z2_5.5_z1_6.0_Q150_w12", "strategy": "S2",
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True,
        "dchi2": 25.0, "z2": 5.5, "z1": 6.0, "t2_floor": 1.5,
        "q2hit_max": 150.0, "wmax": 12.0, "tmax": 16.0, "za_mode": "era",
    }),
]

# Monotonic constraints (+1 signal-like, -1 background-like, 0 unconstrained) per §3.3
MONOTONE_MAP: dict[str, int] = {
    "dt_active_min": +1,
    "dt_comb_bs": +1,
    "rf_comb_dist_min": +1,
    "dchi2_back_2x2": +1,
    "v1_q_mip": +1,
    "v2_q_mip": +1,
    "long_tracks": +1,
    "q_asym": +1,
    "q_max_mip": -1,
    "abs_dt10_bs": -1,
    "dq_pileup_max_mip": -1,
    "n_down_extra_pulse_0p45": -1,
    "chi2_ndof_down": -1,
    "t0_down_abs": -1,
    "max_station_spread": -1,
}

# Candidate Tier-1 BDT features (strictly excluding q0_red/q1_red, geometry, and CR-LowPz momentum/layers!)
TIER1_BDT_CANDIDATES: list[str] = [
    # Timing & WP-BS Dual-Hypothesis
    "dt_active_min", "dt_active_max", "dt_comb_bs", "abs_dt10_bs", "dchi2_back_2x2",
    "sig_dt_min", "sig_dt_max", "pull_min", "rf_comb_dist_min", "bcid_phase_min",
    "t0_down_abs", "sig_t0_down", "chi2_ndof_down", "n_down_used", "n_down_stations",
    "trim_shift_abs", "max_station_spread", "split_station_dt_abs", "r_lr_tim_abs",
    # VetoNu charge & width (NO q0_red/q1_red; w_max/w_min subject to Gate 2 quarantine!)
    "q_max_mip", "q_min_mip", "q_asym", "w_max", "w_min", "vn_status_bad",
    # Vault-native downstream pileup (DeltaQ_pileup)
    "dq_pileup_v20_mip", "dq_pileup_v21_mip", "dq_pileup_tim_bot_mip",
    "dq_pileup_tim_top_mip", "dq_pileup_ps0_mip", "dq_pileup_ps1_mip",
    "dq_pileup_max_mip", "n_down_extra_pulse_0p45",
    # Downstream shower & track (kinematically unbiased across CR-LowPz vs Kin-SR)
    "v1_q_mip", "v2_q_mip", "ps_q_eff_sum", "tim_q_match",
    "long_tracks", "lead_chi2_ndf",
]

# Candidate Tier-2 Raw-PHYS features (joined by (sample_id, run, eventID))
TIER2_BDT_CANDIDATES: list[str] = [
    "t2_inputBitsNext_nz", "t2_dist_prev_coll", "t2_dist_train_start", "t2_clockPhase",
    "t2_calo_e_em", "t2_calo_e_dep", "t2_calo_n_ovf",
    "t2_vn_peak_over_qraw_max", "t2_vn_baseline_rms_max", "t2_vn_qfit_over_qraw_max",
    "t2_nClusters0", "t2_nClusters1", "t2_nClus0_over_1",
    "t2_SpacePoints", "t2_sp_rms_x", "t2_sp_rms_y",
    "t2_TrackSegments", "t2_vertex_valid", "t2_sublead_pz0_gev",
    "t2_lead_in_station0", "t2_lead_kink_mrad",
]

# Data-only BCID / hardware-pileup branches (unsimulated in MC; audited separately on pure Data CR!)
DATA_ONLY_BCID_TIER2_COLS = frozenset({
    "t2_inputBitsNext_nz", "t2_dist_prev_coll", "t2_dist_train_start", "t2_clockPhase",
})

# Features tested explicitly in Gate 2 R_trans audit
AUX_RTRANS_FEATURES: list[tuple[str, str, float]] = [
    ("dq_pileup_max_mip", "<", 0.45),
    ("n_down_extra_pulse_0p45", "<=", 1.0),
    ("v1_q_mip", ">", 2.5),
    ("v2_q_mip", ">", 2.5),
    ("long_tracks", ">=", 2.0),
    ("chi2_ndof_down", "<", 5.0),
    ("max_station_spread", "<", 1.5),
    ("q_max_mip", "<", 1.8),
    ("w_max", "<", 10.0),
    ("w_max", "<", 15.0),
    ("t2_inputBitsNext_nz", "==", 0.0),
    ("t2_calo_e_em", ">", 50.0),
    ("t2_nClusters0", ">", 20.0),
]


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    if fieldnames is None:
        seen: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.append(k)
        fieldnames = seen
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def _decode_str_elem(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def weighted_quantile(vals: np.ndarray, weights: np.ndarray, qs: list[float]) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(m):
        return np.full(len(qs), np.nan, dtype=np.float64)
    v, w = v[m], w[m]
    order = np.argsort(v)
    vs, ws = v[order], w[order]
    tot = float(np.sum(ws))
    if tot <= 0.0:
        return np.full(len(qs), np.nan, dtype=np.float64)
    cw = (np.cumsum(ws) - 0.5 * ws) / tot
    return np.interp(qs, cw, vs)


def weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    return float(weighted_quantile(vals, weights, [0.5])[0])


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xv) & np.isfinite(yv)
    if weights is not None:
        wv = np.asarray(weights, dtype=np.float64)
        m = m & np.isfinite(wv) & (wv > 0.0)
        if np.count_nonzero(m) < 10:
            return float("nan")
        xv, yv, wv = xv[m], yv[m], wv[m]
        p = wv / np.sum(wv)
    else:
        if np.count_nonzero(m) < 10:
            return float("nan")
        xv, yv = xv[m], yv[m]
        p = np.full(len(xv), 1.0 / len(xv), dtype=np.float64)
    mx = float(np.sum(p * xv))
    my = float(np.sum(p * yv))
    dx = xv - mx
    dy = yv - my
    vx = float(np.sum(p * dx * dx))
    vy = float(np.sum(p * dy * dy))
    denom = math.sqrt(max(vx * vy, 0.0))
    return float(np.sum(p * dx * dy) / denom) if denom > 1e-18 else 0.0


def compute_distance_correlation(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    max_n: int = 3500,
    seed: int = 20261211,
    use_cupy: bool = False,
) -> float:
    """
    Exact weighted distance correlation dCorr(x, y) in [0, 1] on finite pairs (CuPy GPU or NumPy).
    - When `weights` is supplied and `n > max_n`: draws exact probability-weighted i.i.d. subsample
      with `p = w / sum(w)` (eliminating 200:1 V5 CR-LowPz corner bias!).
    - When `weights` is supplied and `n <= max_n`: computes exact weighted doubly-centered
      `A = a - (a @ p)[:,None] - (p @ a)[None,:] + p @ a @ p`, `dcov2_xy = p @ (A * B) @ p`.
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xv) & np.isfinite(yv)
    if weights is not None:
        wv = np.asarray(weights, dtype=np.float64)
        m = m & np.isfinite(wv) & (wv > 0.0)
        if np.count_nonzero(m) < 10:
            return float("nan")
        xv, yv, wv = xv[m], yv[m], wv[m]
        p = wv / np.sum(wv)
    else:
        if np.count_nonzero(m) < 10:
            return float("nan")
        xv, yv = xv[m], yv[m]
        p = None

    n = len(xv)
    use_weighted_matrix = False
    if n > max_n:
        rng = np.random.default_rng(seed)
        if p is not None:
            idx = rng.choice(n, size=max_n, replace=True, p=p)
            xv, yv = xv[idx], yv[idx]
            p = None
        else:
            idx = rng.choice(n, size=max_n, replace=False)
            xv, yv = xv[idx], yv[idx]
    elif p is not None:
        use_weighted_matrix = True

    if use_cupy and not use_weighted_matrix:
        try:
            import cupy as cp  # type: ignore
            xg = cp.asarray(xv, dtype=cp.float64)
            yg = cp.asarray(yv, dtype=cp.float64)
            a = cp.abs(xg[:, None] - xg[None, :])
            b = cp.abs(yg[:, None] - yg[None, :])
            A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
            B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
            dcov2_xy = float(cp.mean(A * B))
            dcov2_xx = float(cp.mean(A * A))
            dcov2_yy = float(cp.mean(B * B))
            denom = math.sqrt(max(dcov2_xx * dcov2_yy, 0.0))
            return math.sqrt(max(dcov2_xy, 0.0) / denom) if denom > 1e-18 else 0.0
        except Exception:
            pass

    a = np.abs(xv[:, None] - xv[None, :])
    b = np.abs(yv[:, None] - yv[None, :])
    if use_weighted_matrix and p is not None:
        ar = a @ p
        ac = p @ a
        am = float(p @ ar)
        A = a - ar[:, None] - ac[None, :] + am
        br = b @ p
        bc = p @ b
        bm = float(p @ br)
        B = b - br[:, None] - bc[None, :] + bm
        dcov2_xy = float(p @ ((A * B) @ p))
        dcov2_xx = float(p @ ((A * A) @ p))
        dcov2_yy = float(p @ ((B * B) @ p))
    else:
        A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
        B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
        dcov2_xy = float(np.mean(A * B))
        dcov2_xx = float(np.mean(A * A))
        dcov2_yy = float(np.mean(B * B))
    denom = math.sqrt(max(dcov2_xx * dcov2_yy, 0.0))
    return math.sqrt(max(dcov2_xy, 0.0) / denom) if denom > 1e-18 else 0.0


def probe_compute_devices(device_req: str) -> tuple[str, bool, bool]:
    """Return (xgb_device, has_cupy_cuda, has_torch_cuda)."""
    if device_req == "cpu":
        return "cpu", False, False
    xgb_dev = "cpu"
    has_cupy = False
    has_torch = False
    try:
        import xgboost as xgb
        X_t = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
        y_t = np.array([0, 1, 0, 1], dtype=np.float32)
        dm = xgb.DMatrix(X_t, label=y_t)
        xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 2, "nthread": 1}, dm, num_boost_round=1)
        xgb_dev = "cuda"
    except Exception:
        xgb_dev = "cpu"
    try:
        import cupy as cp  # type: ignore
        if cp.cuda.runtime.getDeviceCount() > 0:
            _ = float(cp.asarray([1.0]).sum())
            has_cupy = True
    except Exception:
        has_cupy = False
    try:
        import torch  # type: ignore
        torch.set_num_threads(1)
        has_torch = bool(torch.cuda.is_available())
    except Exception:
        has_torch = False
    return xgb_dev, has_cupy, has_torch


# ---------------------------------------------------------------------------
# 1. Tier-1 Vault & Tier-2 PHYS Loading (Chunked Low-RAM + Exact Schema)
# ---------------------------------------------------------------------------
def _harmonize_t5_aliases(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Attach optimize_freeze_t5 column aliases in-place (zero copy) so t5 helpers work verbatim."""
    alias_pairs = [
        ("x_vn_mm", "trk_x_vn"),
        ("y_vn_mm", "trk_y_vn"),
        ("x_v1_mm", "x_v1"),
        ("y_v1_mm", "y_v1"),
        ("pz0_gev", "lead_pz0_gev"),
        ("p0_gev", "lead_p0_gev"),
        ("chi2_ndf", "lead_chi2_ndf"),
        ("crossing_angle_urad", "crossing_angle"),
        ("v20_q", "v20_q_fit"),
        ("v21_q", "v21_q_fit"),
        ("ps0_q", "ps0_q_eff"),
        ("ps1_q", "ps1_q_eff"),
        ("weight", "vault_weight"),
        ("dt0_unsmeared", "dt0_unsm"),
        ("dt1_unsmeared", "dt1_unsm"),
    ]
    for dst, src in alias_pairs:
        if dst not in ev and src in ev:
            ev[dst] = ev[src]
    return ev


def assert_tier1_data_unblinded(ev: dict[str, np.ndarray], label: str = "tier1_data") -> dict[str, int]:
    """
    Fail-closed Gate 1 Blinding Firewall assertion on Tier-1 Data events.
    Matches TimingBlindingGuard.h:99-136 & s223_vault_noredq_extractor.cxx:991-998, 1146 verbatim:
      - `down_valid = np.isfinite(t0_down)` (NOT `FLAG_DOWN_OK`!)
      - Fail-closed logical OR across BOTH `rawQ >= 30` AND `redQ >= 30` (including nonfinite/sentinel)
      - Any active Kin-SR Data layer with `!down_valid || !vn_valid || !isfinite(dt) || dt > 1.5` is blinded!
    """
    if len(ev["run"]) == 0:
        return {"n_checked": 0, "blinding_leaked_data": 0}
    reg = np.asarray(ev["region"])
    is_sr = reg == REG_KIN_SR
    if not np.any(is_sr):
        return {"n_checked": int(len(reg)), "blinding_leaked_data": 0}

    flags = np.asarray(ev["flags"])
    q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_r = np.asarray(ev["q0_red"], dtype=np.float64)
    q1_r = np.asarray(ev["q1_red"], dtype=np.float64)
    dt0 = np.asarray(ev["dt0"], dtype=np.float64)
    dt1 = np.asarray(ev["dt1"], dtype=np.float64)
    down_valid = np.isfinite(np.asarray(ev["t0_down"], dtype=np.float64))
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    has_red = (flags & FLAG_HAS_REDQ) != 0

    act0_raw = (~np.isfinite(q0)) | (q0 >= 30.0)
    act1_raw = (~np.isfinite(q1)) | (q1 >= 30.0)
    act0_red = (np.isfinite(q0_r) & (q0_r >= 30.0)) | (has_red & ((~np.isfinite(q0_r)) | (q0_r <= -50000.0)))
    act1_red = (np.isfinite(q1_r) & (q1_r >= 30.0)) | (has_red & ((~np.isfinite(q1_r)) | (q1_r <= -50000.0)))
    act0_any = act0_raw | act0_red
    act1_any = act1_raw | act1_red

    delayed_or_invalid = (
        (~down_valid)
        | (act0_any & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1_any & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    leaked = is_sr & (act0_any | act1_any) & delayed_or_invalid
    n_leaked = int(np.count_nonzero(leaked))
    if n_leaked != 0:
        raise RuntimeError(
            f"BLINDING FIREWALL VIOLATION ({label}): detected {n_leaked} blinded Kin-SR Zone-B Data rows!"
        )
    return {"n_checked": int(len(reg)), "blinding_leaked_data": 0}


def _select_physics_relevant_data_chunk(chunk: dict[str, np.ndarray]) -> np.ndarray:
    """
    Exact lossless filter for the 50.3M-row Data Vault table (applied STRICTLY AFTER the 100%
    blinding check on all raw rows!), keeping RAM ~6 GB with ZERO physics loss for Gates 1–5 & Figs 1–7:
      - Drop dead VetoNu runs (`is_dead_vn_run != 0` or `run in DEAD_VETONU_RUNS`)
      - Keep 100% of `CR-GeomHiTheta (3)`, `CR-EdgeVN (4)`, `NonCollB1 (5)`, `NonCollUnp (6)`, `CR-LowPz (8)`
      - Keep `NonCollEmp (7)` ONLY where active raw30 delayed `(act0_30 & dt0>1.4) | (act1_30 & dt1>1.4)`
        (exact superset of Gate 3 Model B `_delayed_support` on `n_act_raw30 >= 1`; B5 uses exact `h_acc_eu_*` + `run_ledger`)
      - Keep `KinSR (1)` where `is_prompt_sub != 0` OR `ZoneA(era|raw40)` OR 1-hit (`era|raw40`)
        OR `NegMirror` `(u0 < -2.4) | (u1 < -2.4)` (every WP has `t_mir = t2 >= 2.5 ns`)
      - Keep `CR-GeomOuter (2)` where `is_prompt_sub != 0` OR `ZoneA`/1-hit (`n_era<=1 | n40<=1`)
        OR simultaneous 2-hit positive tails (`dt>1.4 & dt>1.4`, `u>1.4 & u>1.4`, `pull>2.4 & pull>2.4`,
        `zu>2.4 & zu>2.4`, `dchi2_back>12`) OR single-layer tails (`u0>2.4 | u1>2.4 | dt0>15 | dt1>15`
        or one layer delayed `>1.4` while the other is NaN — exact superset of `ShowerStrat t_cut>=2.5`,
        late-2hit `>=16 ns`, Tier-2 BCID `>18 ns`, and Fig 1 `dt_active_min`)
    """
    dead = np.isin(chunk["run"], list(t5.DEAD_VETONU_RUNS))
    if "is_dead_vn_run" in chunk:
        dead |= (np.asarray(chunk["is_dead_vn_run"]) != 0)

    reg = np.asarray(chunk["region"])
    fl = np.asarray(chunk["flags"])
    q0 = np.asarray(chunk["q0_raw"], dtype=np.float32)
    q1 = np.asarray(chunk["q1_raw"], dtype=np.float32)
    dt0 = np.asarray(chunk["dt0"], dtype=np.float32)
    dt1 = np.asarray(chunk["dt1"], dtype=np.float32)
    u0 = np.asarray(chunk["u0"], dtype=np.float32)
    u1 = np.asarray(chunk["u1"], dtype=np.float32)
    p0 = np.asarray(chunk["pull0"], dtype=np.float32)
    p1 = np.asarray(chunk["pull1"], dtype=np.float32)
    zu0 = np.asarray(chunk["zu0"], dtype=np.float32)
    zu1 = np.asarray(chunk["zu1"], dtype=np.float32)
    dc = np.asarray(chunk["dchi2_back"], dtype=np.float32)
    dcr = np.asarray(chunk["dchi2_back_raw40"], dtype=np.float32)
    is_ps = np.asarray(chunk["is_prompt_sub"]) != 0

    act0_30 = np.isfinite(q0) & (q0 >= 30.0)
    act1_30 = np.isfinite(q1) & (q1 >= 30.0)
    act0_40 = np.isfinite(q0) & (q0 >= 40.0)
    act1_40 = np.isfinite(q1) & (q1 >= 40.0)
    n40 = act0_40.astype(np.int8) + act1_40.astype(np.int8)
    n_era = ((fl & FLAG_VN0_ACT_ERA) != 0).astype(np.int8) + ((fl & FLAG_VN1_ACT_ERA) != 0).astype(np.int8)

    d0_pos = np.isfinite(dt0) & (dt0 > 1.4)
    d1_pos = np.isfinite(dt1) & (dt1 > 1.4)
    u0_pos = np.isfinite(u0) & (u0 > 1.4)
    u1_pos = np.isfinite(u1) & (u1 > 1.4)
    pos_2hit = (
        (d0_pos & d1_pos)
        | (u0_pos & u1_pos)
        | (np.isfinite(p0) & (p0 > 2.4) & np.isfinite(p1) & (p1 > 2.4))
        | (np.isfinite(zu0) & (zu0 > 2.4) & np.isfinite(zu1) & (zu1 > 2.4))
        | (np.isfinite(dc) & (dc > 12.0))
        | (np.isfinite(dcr) & (dcr > 12.0))
    )

    keep = np.isin(reg, [REG_CR_GEOM_HITHETA, REG_CR_EDGE_VN, REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_CR_LOWPZ])
    keep |= (reg == REG_NONCOLL_EMP) & ((act0_30 & d0_pos) | (act1_30 & d1_pos))
    keep |= (reg == REG_KIN_SR) & (
        is_ps
        | ((fl & FLAG_ZONEA_ERA) != 0)
        | ((fl & FLAG_ZONEA_RAW) != 0)
        | (n_era == 1)
        | (n40 == 1)
        | (np.isfinite(u0) & (u0 < -2.4))
        | (np.isfinite(u1) & (u1 < -2.4))
    )
    keep |= (reg == REG_CR_GEOM_OUTER) & (
        is_ps
        | (n_era <= 1)
        | (n40 <= 1)
        | pos_2hit
        | (d0_pos & (~np.isfinite(dt1)))
        | (d1_pos & (~np.isfinite(dt0)))
        | (np.isfinite(u0) & (u0 > 2.4))
        | (np.isfinite(u1) & (u1 > 2.4))
        | (np.isfinite(dt0) & (dt0 > 15.0))
        | (np.isfinite(dt1) & (dt1 > 15.0))
    )
    return keep & (~dead)


def load_tier1_sample(
    root_path: Path,
    sample_name: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Load merged s223_vault_tier1_<sample>.root into structured dict compatible with BackgroundEngine."""
    if not root_path.is_file():
        raise FileNotFoundError(f"Missing Tier-1 ROOT file: {root_path}")
    t0 = time.perf_counter()
    man_runs = manifest.get("runs", {})

    with uproot.open(root_path) as f:
        t_ev = f["s223_events"]
        branches = [b for b in t_ev.keys() if b != "x_ml"]
        n_raw_rows = int(t_ev.num_entries)
        n_blind_checked = 0

        if sample_name == "data" and n_raw_rows > 3_000_000:
            # Chunked low-RAM streaming: 100% blinding check on ALL 50.3M rows + lossless physics filter
            acc_chunks: dict[str, list[np.ndarray]] = {b: [] for b in branches}
            for chunk in t_ev.iterate(branches, step_size=2_000_000, library="np"):
                chk = assert_tier1_data_unblinded(chunk, label=f"tier1_chunk:{root_path.name}")
                n_blind_checked += chk["n_checked"]
                km = _select_physics_relevant_data_chunk(chunk)
                if np.any(km):
                    for b in branches:
                        acc_chunks[b].append(chunk[b][km])
            ev = {
                b: (np.concatenate(acc_chunks[b], axis=0) if acc_chunks[b] else np.empty(0, dtype=np.float32))
                for b in branches
            }
            del acc_chunks
            gc.collect()
        else:
            raw_ev = t_ev.arrays(branches, library="np")
            if sample_name == "data":
                chk = assert_tier1_data_unblinded(raw_ev, label=f"tier1:{root_path.name}")
                n_blind_checked = chk["n_checked"]
                km = _select_physics_relevant_data_chunk(raw_ev)
                ev = {k: v[km] for k, v in raw_ev.items()}
            else:
                ev = raw_ev

        _harmonize_t5_aliases(ev)

        # Load run_ledger & aggregate per period (exact PhysicsVaultSchema.h:716-767 schema!)
        per_agg: dict[str, dict[str, float]] = {}
        unique_runs: set[int] = set()
        if "run_ledger" in f:
            rl = f["run_ledger"].arrays(library="np")
            n_rl = len(rl["run"])
            has_period_str = "period" in rl
            numeric_cols = [
                k for k in rl.keys()
                if k not in NON_ADDITIVE_LEDGER_COLS
                and hasattr(rl[k], "dtype")
                and np.issubdtype(rl[k].dtype, np.number)
            ]
            for i in range(n_rl):
                rn = int(rl["run"][i])
                per_raw = _decode_str_elem(rl["period"][i]).strip() if has_period_str else ""
                if sample_name == "data":
                    if rn in t5.DEAD_VETONU_RUNS:
                        continue
                    if "dead_vetonu_hv" in rl and int(rl["dead_vetonu_hv"][i]) != 0:
                        continue
                    rmeta = man_runs.get(str(rn), {})
                    if not rmeta.get("timing_valid", True) or rmeta.get("dead_vetonu_hv", False):
                        continue
                    per = str(rmeta.get("period", per_raw or "unknown"))
                else:
                    per = per_raw or "mc"
                unique_runs.add(rn)
                pa = per_agg.setdefault(per, {})
                for k in numeric_cols:
                    pa[k] = pa.get(k, 0.0) + float(rl[k][i])

        # Load unprescaled ABCD 2D/3D histograms (red30 + raw40) & v1_acc_b5 histograms
        hists: dict[str, dict[str, np.ndarray]] = {}
        edges: dict[str, list[np.ndarray]] = {}
        for k_top in f.keys(recursive=False):
            k_clean = k_top.split(";")[0]
            if k_clean.startswith("period_"):
                per = k_clean[len("period_"):]
                pdir = f[k_clean]
                hm = hists.setdefault(per, {})
                for hk in pdir.keys(recursive=False):
                    hname = hk.split(";")[0]
                    arr, *ax_edges = pdir[hk].to_numpy()
                    hm[hname] = np.asarray(arr, dtype=np.float64)
                    if hname not in edges:
                        edges[hname] = [np.asarray(e, dtype=np.float64) for e in ax_edges]
            elif k_clean == "v1_acc_b5":
                b5dir = f[k_clean]
                for pk in b5dir.keys(recursive=False):
                    per = pk.split(";")[0]
                    pdir = b5dir[pk]
                    hm = hists.setdefault(per, {})
                    for hk in pdir.keys(recursive=False):
                        hname = hk.split(";")[0]
                        arr, *ax_edges = pdir[hk].to_numpy()
                        arr64 = np.asarray(arr, dtype=np.float64)
                        hm[hname] = arr64
                        if hname.startswith("h_acc_beam1_"):
                            alias = "h_acc_b1_" + hname[len("h_acc_beam1_"):]
                            hm[alias] = arr64
                            if alias not in edges:
                                edges[alias] = [np.asarray(e, dtype=np.float64) for e in ax_edges]
                        elif hname.startswith("h_acc_empunp_"):
                            alias = "h_acc_eu_" + hname[len("h_acc_empunp_"):]
                            hm[alias] = arr64
                            if alias not in edges:
                                edges[alias] = [np.asarray(e, dtype=np.float64) for e in ax_edges]
                        if hname not in edges:
                            edges[hname] = [np.asarray(e, dtype=np.float64) for e in ax_edges]

        # Ensure every period in hists has complete ABCD + B5 histogram sets
        if sample_name != "genie" and hists:
            template_b5 = next(
                (
                    {k: np.zeros_like(v) for k, v in hm.items() if k.startswith("h_acc_")}
                    for hm in hists.values()
                    if any(k.startswith("h_acc_b1_") for k in hm)
                ),
                {},
            )
            orphan_pers = [p for p, hm in hists.items() if "h_den_sr_u_w12p0" not in hm]
            for op in orphan_pers:
                del hists[op]
            for _p, hm in hists.items():
                for bk, bzero in template_b5.items():
                    if bk not in hm:
                        hm[bk] = bzero.copy()

        # Load GENIE v7_truth_denoms (SUMMING by run across merged shards!)
        truth_by_run: dict[int, dict[str, np.ndarray]] = {}
        if "v7_truth_denoms" in f:
            td = f["v7_truth_denoms"].arrays(library="np")
            for i in range(len(td["run"])):
                rn = int(td["run"][i])
                if rn not in truth_by_run:
                    truth_by_run[rn] = {
                        k: np.asarray(td[k][i], dtype=np.float64).copy()
                        for k in td.keys() if k != "run"
                    }
                else:
                    for k in td.keys():
                        if k != "run":
                            truth_by_run[rn][k] += np.asarray(td[k][i], dtype=np.float64)

    wall = time.perf_counter() - t0
    print(
        f"[Load Tier-1 {sample_name}] {root_path.name}: retained={len(ev['run']):,} / raw={n_raw_rows:,} "
        f"(blind_checked={n_blind_checked:,}), runs={len(unique_runs)}, periods={sorted(hists.keys())}, {wall:.2f}s",
        flush=True,
    )
    return {
        "events": ev,
        "per_agg": per_agg,
        "hists": hists,
        "edges": edges,
        "truth": truth_by_run,
        "unique_runs": sorted(unique_runs),
        "n_raw_rows": n_raw_rows,
        "n_blind_checked": n_blind_checked,
    }


def load_tier2_pilot(tier2_path: Path | None) -> dict[str, np.ndarray] | None:
    """Load merged s223_tier2_phys_pilot.root with hard Data Kin-SR blinding assertion."""
    if tier2_path is None or not tier2_path.is_file():
        print(f"[Load Tier-2] Pilot file not found ({tier2_path}); Tier-2 ablation will be marked unavailable.", flush=True)
        return None
    t0 = time.perf_counter()
    with uproot.open(tier2_path) as f:
        t2 = f["s223_tier2"].arrays(library="np")
    m_t2_data = np.asarray(t2["sample_id"]) == 0
    n_t2_data_ksr = int(np.count_nonzero(m_t2_data & (np.asarray(t2["region"]) == REG_KIN_SR)))
    if n_t2_data_ksr != 0:
        raise RuntimeError(
            f"BLINDING FIREWALL VIOLATION in Tier-2 {tier2_path}: found {n_t2_data_ksr} Kin-SR Data rows!"
        )
    print(
        f"[Load Tier-2] {tier2_path.name}: {len(t2['run']):,} rows "
        f"(Data={int(np.count_nonzero(m_t2_data)):,}, FLUKA={int(np.count_nonzero(t2['sample_id']==1)):,}, "
        f"GENIE={int(np.count_nonzero(t2['sample_id']==2)):,}), Data Kin-SR=0, {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return t2


def join_tier2_onto_tier1(
    ev: dict[str, np.ndarray],
    t2: dict[str, np.ndarray] | None,
    sample_id_val: int,
) -> dict[str, Any]:
    """
    Exact collision-free 128-bit structured (run, eventID) O(N log M) join of Tier-2 Raw-PHYS columns
    onto Tier-1 `ev`. Attaches `t2_*` float32 arrays + boolean `has_tier2` mask in-place on `ev`.
    """
    n = len(ev["run"])
    has_t2 = np.zeros(n, dtype=bool)
    out_cols: dict[str, np.ndarray] = {c: np.full(n, np.nan, dtype=np.float32) for c in TIER2_BDT_CANDIDATES}

    if t2 is None or n == 0:
        ev["has_tier2"] = has_t2
        ev.update(out_cols)
        return {"n_t2_sample": 0, "n_matched": 0, "match_frac_on_pilot_runs": 0.0, "pilot_runs": []}

    m_s = np.asarray(t2["sample_id"]) == int(sample_id_val)
    if not np.any(m_s):
        ev["has_tier2"] = has_t2
        ev.update(out_cols)
        return {"n_t2_sample": 0, "n_matched": 0, "match_frac_on_pilot_runs": 0.0, "pilot_runs": []}

    t2_runs = np.asarray(t2["run"][m_s], dtype=np.int64)
    t2_eids = np.asarray(t2["eventID"][m_s], dtype=np.int64)
    key_dtype = np.dtype([("run", "<i8"), ("eid", "<i8")])
    t2_keys = np.empty(len(t2_runs), dtype=key_dtype)
    t2_keys["run"] = t2_runs
    t2_keys["eid"] = t2_eids
    order = np.argsort(t2_keys, kind="mergesort")
    t2_keys_s = t2_keys[order]
    uniq_mask = np.ones(len(t2_keys_s), dtype=bool)
    if len(t2_keys_s) > 1:
        uniq_mask[1:] = t2_keys_s[1:] != t2_keys_s[:-1]
    t2_keys_u = t2_keys_s[uniq_mask]
    src_idx_u = np.flatnonzero(m_s)[order[uniq_mask]]

    ev_keys = np.empty(n, dtype=key_dtype)
    ev_keys["run"] = np.asarray(ev["run"], dtype=np.int64)
    ev_keys["eid"] = np.asarray(ev["eventID"], dtype=np.int64)
    pos = np.searchsorted(t2_keys_u, ev_keys)
    valid = pos < len(t2_keys_u)
    matched = np.zeros(n, dtype=bool)
    matched[valid] = t2_keys_u[pos[valid]] == ev_keys[valid]
    has_t2[:] = matched

    if np.any(matched):
        mi = src_idx_u[pos[matched]]
        ib_next = np.asarray(t2["inputBitsNext"][mi], dtype=np.float32)
        out_cols["t2_inputBitsNext_nz"][matched] = np.where(ib_next >= 0.0, (ib_next > 0.0).astype(np.float32), np.nan)
        dpc = np.asarray(t2["distanceToPreviousColliding"][mi], dtype=np.float32)
        out_cols["t2_dist_prev_coll"][matched] = np.where(dpc > -9000.0, dpc, np.nan)
        dts = np.asarray(t2["distanceToTrainStart"][mi], dtype=np.float32)
        out_cols["t2_dist_train_start"][matched] = np.where(dts > -9000.0, dts, np.nan)
        out_cols["t2_clockPhase"][matched] = np.asarray(t2["clockPhase"][mi], dtype=np.float32)
        out_cols["t2_calo_e_em"][matched] = np.asarray(t2["calo_e_em_unified"][mi], dtype=np.float32)
        out_cols["t2_calo_e_dep"][matched] = np.asarray(t2["calo_e_dep_unified"][mi], dtype=np.float32)
        out_cols["t2_calo_n_ovf"][matched] = np.asarray(t2["calo_n_ovf"][mi], dtype=np.float32)

        p0 = np.asarray(t2["vn0_peak_over_qraw"][mi], dtype=np.float32)
        p1 = np.asarray(t2["vn1_peak_over_qraw"][mi], dtype=np.float32)
        out_cols["t2_vn_peak_over_qraw_max"][matched] = np.fmax(p0, p1)
        b0 = np.asarray(t2["vn0_baseline_rms"][mi], dtype=np.float32)
        b1 = np.asarray(t2["vn1_baseline_rms"][mi], dtype=np.float32)
        out_cols["t2_vn_baseline_rms_max"][matched] = np.fmax(b0, b1)
        qf0 = np.asarray(t2["vn0_charge_fit"][mi], dtype=np.float32)
        qf1 = np.asarray(t2["vn1_charge_fit"][mi], dtype=np.float32)
        qr0 = np.asarray(ev["q0_raw"][matched], dtype=np.float32)
        qr1 = np.asarray(ev["q1_raw"][matched], dtype=np.float32)
        r0 = np.where((qr0 > 5.0) & np.isfinite(qf0), qf0 / qr0, np.nan)
        r1 = np.where((qr1 > 5.0) & np.isfinite(qf1), qf1 / qr1, np.nan)
        out_cols["t2_vn_qfit_over_qraw_max"][matched] = np.fmax(r0, r1)

        c0 = np.asarray(t2["nClusters0"][mi], dtype=np.float32)
        c1 = np.asarray(t2["nClusters1"][mi], dtype=np.float32)
        out_cols["t2_nClusters0"][matched] = np.where(c0 >= 0.0, c0, np.nan)
        out_cols["t2_nClusters1"][matched] = np.where(c1 >= 0.0, c1, np.nan)
        out_cols["t2_nClus0_over_1"][matched] = np.asarray(t2["nClus0_over_1"][mi], dtype=np.float32)
        sp = np.asarray(t2["SpacePoints"][mi], dtype=np.float32)
        out_cols["t2_SpacePoints"][matched] = np.where(sp >= 0.0, sp, np.nan)
        out_cols["t2_sp_rms_x"][matched] = np.asarray(t2["sp_rms_x"][mi], dtype=np.float32)
        out_cols["t2_sp_rms_y"][matched] = np.asarray(t2["sp_rms_y"][mi], dtype=np.float32)
        ts = np.asarray(t2["TrackSegments"][mi], dtype=np.float32)
        out_cols["t2_TrackSegments"][matched] = np.where(ts >= 0.0, ts, np.nan)
        out_cols["t2_vertex_valid"][matched] = np.asarray(t2["vertex_valid"][mi], dtype=np.float32)
        out_cols["t2_sublead_pz0_gev"][matched] = np.asarray(t2["sublead_pz0_gev"][mi], dtype=np.float32)
        ls0 = np.asarray(t2["lead_in_station0"][mi], dtype=np.float32)
        out_cols["t2_lead_in_station0"][matched] = np.where(ls0 >= 0.0, ls0, np.nan)
        out_cols["t2_lead_kink_mrad"][matched] = np.asarray(t2["lead_kink_mrad"][mi], dtype=np.float32)

    ev["has_tier2"] = has_t2
    ev.update(out_cols)

    pilot_runs = sorted(int(r) for r in np.unique(t2_runs).tolist())
    in_pilot_runs = np.isin(ev["run"], pilot_runs)
    n_in_pilot = int(np.count_nonzero(in_pilot_runs))
    n_matched = int(np.count_nonzero(matched))
    return {
        "n_t2_sample": int(np.count_nonzero(m_s)),
        "n_matched": n_matched,
        "n_tier1_in_pilot_runs": n_in_pilot,
        "match_frac_on_pilot_runs": float(n_matched / max(n_in_pilot, 1)),
        "pilot_runs": pilot_runs,
    }


# ---------------------------------------------------------------------------
# 2. Gate 1 — Era-MIP Normalization & Exact WP-BS Dual-Hypothesis Surface
# ---------------------------------------------------------------------------
def compute_era_mip_scales(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute era- and channel-specific MIP medians Q_MIP(period, ch) on unblinded CR-LowPz prompt muons."""
    def _prompt_lowpz_mask(ev: dict[str, np.ndarray]) -> np.ndarray:
        fl = np.asarray(ev["flags"])
        return (
            (ev["region"] == REG_CR_LOWPZ)
            & ((fl & FLAG_DOWN_OK) != 0)
            & ((fl & FLAG_VN0_VALID) != 0)
            & ((fl & FLAG_VN1_VALID) != 0)
            & np.isfinite(ev["dt0"]) & (np.abs(ev["dt0"]) < 1.5)
            & np.isfinite(ev["dt1"]) & (np.abs(ev["dt1"]) < 1.5)
        )

    def _med_pos(arr: np.ndarray, w: np.ndarray, lo: float, default: float) -> float:
        m = np.isfinite(arr) & (arr > lo) & np.isfinite(w) & (w > 0.0)
        if np.count_nonzero(m) < 20:
            return default
        val = weighted_median(arr[m], w[m])
        return val if (math.isfinite(val) and val > lo) else default

    scales: dict[str, dict[str, float]] = {}
    m_d_base = _prompt_lowpz_mask(data_ev)
    wd = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    global_data_scale = {
        "vn0": _med_pos(data_ev["q0_raw"][m_d_base], wd[m_d_base], 20.0, 95.0),
        "vn1": _med_pos(data_ev["q1_raw"][m_d_base], wd[m_d_base], 20.0, 95.0),
        "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][m_d_base], data_ev["v11_q_raw"][m_d_base]), wd[m_d_base], 10.0, 60.0),
        "v20": _med_pos(data_ev["v20_q_fit"][m_d_base], wd[m_d_base], 10.0, 90.0),
        "v21": _med_pos(data_ev["v21_q_fit"][m_d_base], wd[m_d_base], 10.0, 90.0),
        "tim": _med_pos(data_ev["tim_q_match"][m_d_base], wd[m_d_base], 10.0, 80.0),
        "ps0": _med_pos(data_ev["ps0_q_eff"][m_d_base], wd[m_d_base], 2.0, 18.0),
        "ps1": _med_pos(data_ev["ps1_q_eff"][m_d_base], wd[m_d_base], 2.0, 18.0),
    }
    scales["data_global"] = global_data_scale

    for pid, pname in PERIOD_ID_TO_NAME.items():
        mp = m_d_base & (data_ev["period_id"] == pid)
        if np.count_nonzero(mp) < 30:
            scales[f"data_{pname}"] = dict(global_data_scale)
        else:
            scales[f"data_{pname}"] = {
                "vn0": _med_pos(data_ev["q0_raw"][mp], wd[mp], 20.0, global_data_scale["vn0"]),
                "vn1": _med_pos(data_ev["q1_raw"][mp], wd[mp], 20.0, global_data_scale["vn1"]),
                "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][mp], data_ev["v11_q_raw"][mp]), wd[mp], 10.0, global_data_scale["v1"]),
                "v20": _med_pos(data_ev["v20_q_fit"][mp], wd[mp], 10.0, global_data_scale["v20"]),
                "v21": _med_pos(data_ev["v21_q_fit"][mp], wd[mp], 10.0, global_data_scale["v21"]),
                "tim": _med_pos(data_ev["tim_q_match"][mp], wd[mp], 10.0, global_data_scale["tim"]),
                "ps0": _med_pos(data_ev["ps0_q_eff"][mp], wd[mp], 2.0, global_data_scale["ps0"]),
                "ps1": _med_pos(data_ev["ps1_q_eff"][mp], wd[mp], 2.0, global_data_scale["ps1"]),
            }

    m_f_base = _prompt_lowpz_mask(fluka_ev)
    wf = np.asarray(fluka_ev["vault_weight"], dtype=np.float64)
    scales["mc"] = {
        "vn0": _med_pos(fluka_ev["q0_raw"][m_f_base], wf[m_f_base], 20.0, 100.0),
        "vn1": _med_pos(fluka_ev["q1_raw"][m_f_base], wf[m_f_base], 20.0, 100.0),
        "v1": _med_pos(np.fmax(fluka_ev["v10_q_raw"][m_f_base], fluka_ev["v11_q_raw"][m_f_base]), wf[m_f_base], 10.0, 65.0),
        "v20": _med_pos(fluka_ev["v20_q_fit"][m_f_base], wf[m_f_base], 10.0, 95.0),
        "v21": _med_pos(fluka_ev["v21_q_fit"][m_f_base], wf[m_f_base], 10.0, 95.0),
        "tim": _med_pos(fluka_ev["tim_q_match"][m_f_base], wf[m_f_base], 10.0, 85.0),
        "ps0": _med_pos(fluka_ev["ps0_q_eff"][m_f_base], wf[m_f_base], 2.0, 18.0),
        "ps1": _med_pos(fluka_ev["ps1_q_eff"][m_f_base], wf[m_f_base], 2.0, 18.0),
    }
    return scales


def _circle_rect_intersection_area(cx: float, cy: float, r: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Analytical circle-rectangle intersection area matching TimingCalibration.cxx:2366-2449."""
    # Fast exact rejection / inclusion
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    if (nx - cx) ** 2 + (ny - cy) ** 2 >= r * r:
        return 0.0
    fx = max(abs(cx - x0), abs(cx - x1))
    fy = max(abs(cy - y0), abs(cy - y1))
    if fx * fx + fy * fy <= r * r:
        return (x1 - x0) * (y1 - y0)
    # 16-point Gauss-Legendre quadrature over x in [max(x0, cx-r), min(x1, cx+r)] (exact to <1e-7)
    ax = max(x0, cx - r)
    bx = min(x1, cx + r)
    if bx <= ax:
        return 0.0
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    xs = 0.5 * (bx - ax) * gl_x + 0.5 * (bx + ax)
    dy = np.sqrt(np.maximum(0.0, r * r - (xs - cx) ** 2))
    lo = np.maximum(y0, cy - dy)
    hi = np.minimum(y1, cy + dy)
    return float(0.5 * (bx - ax) * np.sum(gl_w * np.maximum(0.0, hi - lo)))


def _deterministic_std_normal_pair(runs: np.ndarray, eids: np.ndarray, salt: int = 22301) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized deterministic (z0, z1) ~ N(0, I_2) keyed on (run, eventID) via SplitMix64 + Box-Muller."""
    r64 = np.asarray(runs, dtype=np.uint64)
    e64 = np.asarray(eids, dtype=np.uint64)

    def _sm64(x: np.ndarray) -> np.ndarray:
        z = (x + np.uint64(0x9E3779B97F4A7C15))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    with np.errstate(over="ignore"):
        s1 = _sm64(r64 * np.uint64(0x9E3779B97F4A7C15) ^ e64 ^ np.uint64(salt))
        s2 = _sm64(s1 ^ np.uint64(0xD1B54A32D192ED03))
    inv_2_53 = 1.0 / float(1 << 53)
    u1 = np.clip(((s1 >> np.uint64(11)).astype(np.float64) + 0.5) * inv_2_53, 1e-12, 1.0 - 1e-12)
    u2 = ((s2 >> np.uint64(11)).astype(np.float64) + 0.5) * inv_2_53
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = 2.0 * math.pi * u2
    return rad * np.cos(ang), rad * np.sin(ang)


class VetoNuTofSurfaceHelper:
    """
    Exact VetoNu 2D TOF & WP-BS Dual-Hypothesis helper:
      - `_cell_eval`: exact 12x12 cell lookup matching `TimingCalibration::gridIndex` (`ix*12+iy`, clamped `[-150,+150]`)
      - `_omega_eval`: exact extended `Omega_VN = [-140,+160] x [-196,+154]` bilinear + edge-3-cell planar extrapolation
        matching `bs_hits_xy_extractor.cxx` `VetoNuTofSurface::evalOmega` & WP-BS Part 2!
      - Exact `cone75` via analytical `_circle_rect_intersection_area` (matching `TimingCalibration.cxx:2366-2449`)
      - Exact WP-BS shrinkage `r_sh = (1 - alpha) * r_trk + alpha * r_center` (`alpha=0` point, `alpha=1` target center!)
      - Exact 2x2 covariance `C_bs = C_det + Sigma_spat` including same-station/shared-board `Cov_det(VN0, VN1)` from
        `mc_timing_calib.json` + strict SPD `eigvalsh > 0`
      - Deterministic forward-folding `(e0, e1) ~ N(0, Sigma_spat)` onto GENIE `(dt0_bs, dt1_bs)` so `|dt10_bs|` and
        `dchi2_back_2x2` match real Data backscatter dispersion without optimistic bias!
    """

    def __init__(self, tof_maps_path: Path, mc_calib_path: Path, bs_params_path: Path | None):
        raw = json.loads(tof_maps_path.read_text())
        self.grid_n = int(raw.get("grid_n", 12))
        self.gmin = float(raw.get("grid_min_mm", -150.0))
        self.gmax = float(raw.get("grid_max_mm", 150.0))
        self.step = (self.gmax - self.gmin) / self.grid_n
        self.centers = self.gmin + (np.arange(self.grid_n, dtype=np.float64) + 0.5) * self.step

        # Load per-period 12x12 t_bar and sigma_2d arrays + precompute edge-3-cell planar slopes for Omega_VN
        self.maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.edge_slopes: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for per, pobj in raw.get("periods", {}).items():
            ch_obj = pobj.get("channels", {})
            self.maps[per] = {}
            self.edge_slopes[per] = {}
            for ch in ("VetoNu0", "VetoNu1"):
                if ch in ch_obj:
                    tb = np.asarray(ch_obj[ch]["t_bar"], dtype=np.float64).reshape(self.grid_n, self.grid_n)
                    sg = np.asarray(ch_obj[ch]["sigma_2d"], dtype=np.float64).reshape(self.grid_n, self.grid_n)
                    self.maps[per][ch] = (tb, sg)
                    # Outermost-3-cell OLS linear slope along each boundary (matching bs_hits_xy_extractor.cxx)
                    self.edge_slopes[per][ch] = {
                        "dx_lo": (tb[2, :] - tb[0, :]) / (2.0 * self.step),
                        "dx_hi": (tb[-1, :] - tb[-3, :]) / (2.0 * self.step),
                        "dy_lo": (tb[:, 2] - tb[:, 0]) / (2.0 * self.step),
                        "dy_hi": (tb[:, -1] - tb[:, -3]) / (2.0 * self.step),
                    }

        # Load per-period 2x2 detector covariance parameters from mc_timing_calib.json (exact parity with WP-BS!)
        self.cov_bank: dict[str, dict[str, float]] = {}
        default_cov = {
            "rho_same_station": 0.0,
            "sigma_shared_board_ns": 0.0,
            "sigma_track_extrap_ns": 0.0,
            "track_corr_length_m": 2.0,
        }
        if mc_calib_path.is_file():
            try:
                raw_mc = json.loads(mc_calib_path.read_text())
                cm = raw_mc.get("covariance_model") or raw_mc.get("period_covariance_model") or {}
                if isinstance(cm, dict):
                    if "rho_same_station" in cm:
                        default_cov = {
                            "rho_same_station": float(cm.get("rho_same_station", 0.0)),
                            "sigma_shared_board_ns": float(cm.get("sigma_shared_board_ns", 0.0)),
                            "sigma_track_extrap_ns": float(cm.get("sigma_track_extrap_ns", 0.0)),
                            "track_corr_length_m": max(0.1, float(cm.get("track_corr_length_m", 2.0))),
                        }
                    for p_k, p_v in cm.items():
                        if isinstance(p_v, dict):
                            self.cov_bank[str(p_k)] = {
                                "rho_same_station": float(p_v.get("rho_same_station", default_cov["rho_same_station"])),
                                "sigma_shared_board_ns": float(p_v.get("sigma_shared_board_ns", default_cov["sigma_shared_board_ns"])),
                                "sigma_track_extrap_ns": float(p_v.get("sigma_track_extrap_ns", default_cov["sigma_track_extrap_ns"])),
                                "track_corr_length_m": max(0.1, float(p_v.get("track_corr_length_m", default_cov["track_corr_length_m"]))),
                            }
            except Exception:
                pass
        self.default_cov = self.cov_bank.get("2024_preCaloNu", default_cov)

        # Load WP-BS Dual-Hypothesis parameters (exact optimal_bs_tof_params.json schema!)
        self.bs_loaded = False
        self.alpha_x = 0.35
        self.alpha_y = 0.35
        self.x0_mm = +10.0   # Physical target center r_W = (+10, -21) mm
        self.y0_mm = -21.0
        self.sigma_spat0 = 0.25
        self.sigma_spat1 = 0.25
        self.rho_spat = -0.43  # Mirror-WLS anti-correlated spatial covariance!
        self.per_period_spat: dict[str, tuple[float, float, float]] = {}
        if bs_params_path is not None and bs_params_path.is_file():
            try:
                bsp = json.loads(bs_params_path.read_text())
                self.alpha_x = float(bsp.get("alpha_x", bsp.get("alpha_x_opt", bsp.get("alpha", 0.35))))
                self.alpha_y = float(bsp.get("alpha_y", bsp.get("alpha_y_opt", bsp.get("alpha", 0.35))))
                rc = bsp.get("r_center_mm")
                if isinstance(rc, list) and len(rc) == 2:
                    self.x0_mm = float(rc[0])
                    self.y0_mm = float(rc[1])
                smat = bsp.get("sigma_spat_2x2_wf_peak_oof_ns2", bsp.get("Sigma_spat"))
                if isinstance(smat, list) and len(smat) == 2:
                    s00 = max(0.0, float(smat[0][0]))
                    s11 = max(0.0, float(smat[1][1]))
                    s01 = float(smat[0][1])
                    self.sigma_spat0 = math.sqrt(s00)
                    self.sigma_spat1 = math.sqrt(s11)
                    self.rho_spat = float(np.clip(s01 / max(self.sigma_spat0 * self.sigma_spat1, 1e-9), -0.95, 0.95))
                else:
                    self.sigma_spat0 = max(0.0, float(bsp.get("sigma_spat_vn0_ns", bsp.get("sigma_spat_ns", 0.25))))
                    self.sigma_spat1 = max(0.0, float(bsp.get("sigma_spat_vn1_ns", bsp.get("sigma_spat_ns", 0.25))))
                    self.rho_spat = float(np.clip(float(bsp.get("rho_spat", -0.43)), -0.95, 0.95))
                pp = bsp.get("per_period", {})
                if isinstance(pp, dict):
                    for pname, pobj in pp.items():
                        pm = pobj.get("sigma_spat_2x2_ns2") if isinstance(pobj, dict) else None
                        if isinstance(pm, list) and len(pm) == 2:
                            p00 = max(0.0, float(pm[0][0]))
                            p11 = max(0.0, float(pm[1][1]))
                            p01 = float(pm[0][1])
                            ps0, ps1 = math.sqrt(p00), math.sqrt(p11)
                            prho = float(np.clip(p01 / max(ps0 * ps1, 1e-9), -0.95, 0.95))
                            self.per_period_spat[str(pname)] = (ps0, ps1, prho)
                self.bs_loaded = True
            except Exception as exc:
                print(f"[Gate 1] WARNING: failed to parse {bs_params_path} ({exc}); using fallback WP-BS params.", flush=True)

        # Positive-definiteness guard on Sigma_spat
        s00 = self.sigma_spat0 ** 2
        s11 = self.sigma_spat1 ** 2
        s01 = self.rho_spat * self.sigma_spat0 * self.sigma_spat1
        eigs = np.linalg.eigvalsh(np.array([[s00, s01], [s01, s11]], dtype=np.float64))
        if np.any(eigs < -1e-12):
            raise ValueError(f"Non-PSD Sigma_spat from WP-BS params: eigvals={eigs}")

        # Precompute exact R=75 mm analytical circle-rectangle weighted cone surfaces
        self.cone75_maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        w_area = np.zeros((self.grid_n, self.grid_n, self.grid_n, self.grid_n), dtype=np.float64)
        for ix in range(self.grid_n):
            for iy in range(self.grid_n):
                cx_i, cy_i = self.centers[ix], self.centers[iy]
                for jx in range(self.grid_n):
                    x0 = self.gmin + jx * self.step
                    for jy in range(self.grid_n):
                        y0 = self.gmin + jy * self.step
                        w_area[ix, iy, jx, jy] = _circle_rect_intersection_area(
                            cx_i, cy_i, 75.0, x0, x0 + self.step, y0, y0 + self.step
                        )
                ws = float(np.sum(w_area[ix, iy]))
                if ws > 0.0:
                    w_area[ix, iy] /= ws

        for per, chs in self.maps.items():
            self.cone75_maps[per] = {}
            for ch, (tb, sg) in chs.items():
                tb_c = np.einsum("ijkl,kl->ij", w_area, tb)
                tb2_c = np.einsum("ijkl,kl->ij", w_area, tb * tb)
                sg2_c = np.einsum("ijkl,kl->ij", w_area, sg * sg)
                var_spat = np.maximum(0.0, tb2_c - tb_c * tb_c)
                sg_c = np.sqrt(sg2_c + var_spat)
                self.cone75_maps[per][ch] = (tb_c, sg_c)

    def _cell_eval(self, grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact 12x12 cell lookup matching TimingCalibration::gridIndex (clamped [-150, +150] mm)."""
        ix = np.clip(np.floor((x - self.gmin) / self.step).astype(np.int32), 0, self.grid_n - 1)
        iy = np.clip(np.floor((y - self.gmin) / self.step).astype(np.int32), 0, self.grid_n - 1)
        return grid[ix, iy]

    def _omega_eval(self, per: str, ch: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Extended Omega_VN = [-140,+160] x [-196,+154] bilinear + edge-3-cell planar extrapolation."""
        grid = self.maps[per][ch][0]
        sl = self.edge_slopes[per][ch]
        xc = np.clip(x, OMEGA_VN_XMIN, OMEGA_VN_XMAX)
        yc = np.clip(y, OMEGA_VN_YMIN, OMEGA_VN_YMAX)

        c_lo, c_hi = self.centers[0], self.centers[-1]
        x_in = np.clip(xc, c_lo, c_hi)
        y_in = np.clip(yc, c_lo, c_hi)
        ux = np.clip((x_in - c_lo) / self.step, 0.0, self.grid_n - 1.000001)
        uy = np.clip((y_in - c_lo) / self.step, 0.0, self.grid_n - 1.000001)
        ix = np.floor(ux).astype(np.int32)
        iy = np.floor(uy).astype(np.int32)
        fx = ux - ix
        fy = uy - iy
        val = (
            (1.0 - fx) * (1.0 - fy) * grid[ix, iy]
            + fx * (1.0 - fy) * grid[ix + 1, iy]
            + (1.0 - fx) * fy * grid[ix, iy + 1]
            + fx * fy * grid[ix + 1, iy + 1]
        )
        # Edge-3-cell linear extrapolation outside cell-center box into extended Omega_VN
        dx_lo_m = xc < c_lo
        if np.any(dx_lo_m):
            s_y = (1.0 - fy[dx_lo_m]) * sl["dx_lo"][iy[dx_lo_m]] + fy[dx_lo_m] * sl["dx_lo"][iy[dx_lo_m] + 1]
            val[dx_lo_m] += (xc[dx_lo_m] - c_lo) * s_y
        dx_hi_m = xc > c_hi
        if np.any(dx_hi_m):
            s_y = (1.0 - fy[dx_hi_m]) * sl["dx_hi"][iy[dx_hi_m]] + fy[dx_hi_m] * sl["dx_hi"][iy[dx_hi_m] + 1]
            val[dx_hi_m] += (xc[dx_hi_m] - c_hi) * s_y
        dy_lo_m = yc < c_lo
        if np.any(dy_lo_m):
            s_x = (1.0 - fx[dy_lo_m]) * sl["dy_lo"][ix[dy_lo_m]] + fx[dy_lo_m] * sl["dy_lo"][ix[dy_lo_m] + 1]
            val[dy_lo_m] += (yc[dy_lo_m] - c_lo) * s_x
        dy_hi_m = yc > c_hi
        if np.any(dy_hi_m):
            s_x = (1.0 - fx[dy_hi_m]) * sl["dy_hi"][ix[dy_hi_m]] + fx[dy_hi_m] * sl["dy_hi"][ix[dy_hi_m] + 1]
            val[dy_hi_m] += (yc[dy_hi_m] - c_hi) * s_x
        return val

    def attach_cone75_and_backscatter(self, ev: dict[str, np.ndarray], sample_kind: str) -> None:
        """
        Attach `dt0_cone75, dt1_cone75, sig_dt0_cone75, sig_dt1_cone75` (matching ConsumerT4T5T6.cxx:1770)
        AND WP-BS Dual-Hypothesis `dt0_bs, dt1_bs, dt_comb_bs, dt10_bs, dchi2_back_2x2` (prompt-null
        `dt0, dt1, u0, u1` remain strictly untouched!).
        """
        n = len(ev["run"])
        dt0 = np.asarray(ev["dt0"], dtype=np.float64)
        dt1 = np.asarray(ev["dt1"], dtype=np.float64)
        sig0 = np.asarray(ev["sig_dt0"], dtype=np.float64)
        sig1 = np.asarray(ev["sig_dt1"], dtype=np.float64)
        sig_t0 = np.asarray(ev["sig_t0_down"], dtype=np.float64)
        x_vn = np.asarray(ev["trk_x_vn"], dtype=np.float64)
        y_vn = np.asarray(ev["trk_y_vn"], dtype=np.float64)
        pids = np.asarray(ev["period_id"], dtype=np.int32)
        apply_point_to_bs_shift = sample_kind in ("data", "fluka")

        dt0_cone = dt0.copy()
        dt1_cone = dt1.copy()
        sg0_cone = sig0.copy()
        sg1_cone = sig1.copy()
        dt0_bs = dt0.copy()
        dt1_bs = dt1.copy()

        def _apply_period(mask_p: np.ndarray, per_use: str) -> None:
            if not np.any(mask_p):
                return
            xp, yp = x_vn[mask_p], y_vn[mask_p]
            tb0_grid, _ = self.maps[per_use]["VetoNu0"]
            tb1_grid, _ = self.maps[per_use]["VetoNu1"]
            c0_grid, sc0_grid = self.cone75_maps[per_use]["VetoNu0"]
            c1_grid, sc1_grid = self.cone75_maps[per_use]["VetoNu1"]

            # Exact cell lookup matching TimingCalibration::lookupPoint
            tb0_pt = self._cell_eval(tb0_grid, xp, yp)
            tb1_pt = self._cell_eval(tb1_grid, xp, yp)
            tb0_c = self._cell_eval(c0_grid, xp, yp)
            tb1_c = self._cell_eval(c1_grid, xp, yp)
            sc0_c = self._cell_eval(sc0_grid, xp, yp)
            sc1_c = self._cell_eval(sc1_grid, xp, yp)

            dt0_cone[mask_p] = dt0[mask_p] - (tb0_c - tb0_pt)
            dt1_cone[mask_p] = dt1[mask_p] - (tb1_c - tb1_pt)
            sg0_cone[mask_p] = np.hypot(sc0_c, np.where(np.isfinite(sig_t0[mask_p]), sig_t0[mask_p], 0.15))
            sg1_cone[mask_p] = np.hypot(sc1_c, np.where(np.isfinite(sig_t0[mask_p]), sig_t0[mask_p], 0.15))

            if apply_point_to_bs_shift:
                # Exact WP-BS shrinkage convention: r_sh = (1 - alpha)*r_trk + alpha*r_center
                x_sh = (1.0 - self.alpha_x) * xp + self.alpha_x * self.x0_mm
                y_sh = (1.0 - self.alpha_y) * yp + self.alpha_y * self.y0_mm
                tb0_sh = self._omega_eval(per_use, "VetoNu0", x_sh, y_sh)
                tb1_sh = self._omega_eval(per_use, "VetoNu1", x_sh, y_sh)
                dt0_bs[mask_p] = dt0[mask_p] + (tb0_pt - tb0_sh)
                dt1_bs[mask_p] = dt1[mask_p] + (tb1_pt - tb1_sh)

        pos_ok = np.isfinite(x_vn) & np.isfinite(y_vn)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            per_use = pname if pname in self.maps else "2024_preCaloNu"
            _apply_period(pos_ok & (pids == pid), per_use)
        m_fb = pos_ok & (~np.isin(pids, list(PERIOD_ID_TO_NAME.keys())))
        _apply_period(m_fb, "2024_preCaloNu" if "2024_preCaloNu" in self.maps else next(iter(self.maps.keys())))

        # Per-period Sigma_spat & exact WP-BS detector covariance parameters (R2-H2!)
        sp0_arr = np.full(n, self.sigma_spat0, dtype=np.float64)
        sp1_arr = np.full(n, self.sigma_spat1, dtype=np.float64)
        rho_arr = np.full(n, self.rho_spat, dtype=np.float64)
        rho_st = np.full(n, self.default_cov["rho_same_station"], dtype=np.float64)
        sig_brd2 = np.full(n, self.default_cov["sigma_shared_board_ns"] ** 2, dtype=np.float64)
        sig_trk2 = np.full(n, self.default_cov["sigma_track_extrap_ns"] ** 2, dtype=np.float64)
        lz_arr = np.full(n, max(0.1, self.default_cov["track_corr_length_m"]), dtype=np.float64)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            m_p = pids == pid
            if not np.any(m_p):
                continue
            if pname in self.per_period_spat:
                ps0, ps1, prho = self.per_period_spat[pname]
                sp0_arr[m_p] = ps0
                sp1_arr[m_p] = ps1
                rho_arr[m_p] = prho
            if pname in self.cov_bank:
                cp = self.cov_bank[pname]
                rho_st[m_p] = cp["rho_same_station"]
                sig_brd2[m_p] = cp["sigma_shared_board_ns"] ** 2
                sig_trk2[m_p] = cp["sigma_track_extrap_ns"] ** 2
                lz_arr[m_p] = max(0.1, cp["track_corr_length_m"])

        # On GENIE (dtime=0 optical TOF in Geant4), forward-fold deterministic (e0, e1) ~ N(0, Sigma_spat)
        # so |dt10_bs| & dchi2_back_2x2 include exact anti-correlated Sigma_spat dispersion!
        if sample_kind == "genie" and n > 0:
            z0, z1 = _deterministic_std_normal_pair(ev["run"], ev["eventID"], salt=22301)
            e0 = sp0_arr * z0
            e1 = sp1_arr * (rho_arr * z0 + np.sqrt(np.maximum(0.0, 1.0 - rho_arr * rho_arr)) * z1)
            dt0_bs = np.where(np.isfinite(dt0_bs), dt0_bs + e0, np.nan)
            dt1_bs = np.where(np.isfinite(dt1_bs), dt1_bs + e1, np.nan)

        # Exact 2x2 correlated backscatter covariance C_bs = C_det + Sigma_spat (1:1 WP-BS parity!)
        f_dig1_down = 0.70 if sample_kind == "data" else 1.0
        s_t0_sq = np.where(np.isfinite(sig_t0), np.maximum(sig_t0, 0.05) ** 2, 0.0225)
        s0_sq = np.where(np.isfinite(sig0), np.maximum(sig0, 0.05) ** 2, 0.49)
        s1_sq = np.where(np.isfinite(sig1), np.maximum(sig1, 0.05) ** 2, 0.49)
        c_k_down = f_dig1_down * sig_brd2 + sig_trk2 * np.exp(-2.7 / lz_arr)
        sig_vn0 = np.sqrt(np.maximum(1e-4, s0_sq - s_t0_sq + 2.0 * c_k_down))
        sig_vn1 = np.sqrt(np.maximum(1e-4, s1_sq - s_t0_sq + 2.0 * c_k_down))
        c01_vn = rho_st * sig_vn0 * sig_vn1 + sig_brd2 + sig_trk2 * np.exp(-0.021 / lz_arr)
        c01_det = c01_vn + s_t0_sq - 2.0 * c_k_down
        max_off_det = 0.98 * np.sqrt(s0_sq * s1_sq)
        c01_det = np.clip(c01_det, -max_off_det, max_off_det)

        c00 = s0_sq + sp0_arr ** 2
        c11 = s1_sq + sp1_arr ** 2
        c01 = c01_det + rho_arr * sp0_arr * sp1_arr
        max_c01 = 0.95 * np.sqrt(c00 * c11)
        c01 = np.clip(c01, -max_c01, max_c01)
        det = np.maximum(c00 * c11 - c01 * c01, 1e-9)
        inv00 = c11 / det
        inv11 = c00 / det
        inv01 = -c01 / det

        w_sum = inv00 + inv11 + 2.0 * inv01
        w0_gls = (inv00 + inv01) / np.maximum(w_sum, 1e-9)
        w1_gls = (inv11 + inv01) / np.maximum(w_sum, 1e-9)

        both_ok = np.isfinite(dt0_bs) & np.isfinite(dt1_bs)
        only0 = np.isfinite(dt0_bs) & (~np.isfinite(dt1_bs))
        only1 = (~np.isfinite(dt0_bs)) & np.isfinite(dt1_bs)

        dt_comb_bs = np.full(n, np.nan, dtype=np.float64)
        dt_comb_bs[both_ok] = w0_gls[both_ok] * dt0_bs[both_ok] + w1_gls[both_ok] * dt1_bs[both_ok]
        dt_comb_bs[only0] = dt0_bs[only0]
        dt_comb_bs[only1] = dt1_bs[only1]

        dt10_bs = np.where(both_ok, dt1_bs - dt0_bs, np.nan)

        tau_hat = np.maximum(0.0, dt_comb_bs)
        dchi2_2x2 = np.full(n, np.nan, dtype=np.float64)
        if np.any(both_ok):
            d0 = dt0_bs[both_ok]
            d1 = dt1_bs[both_ok]
            r0 = d0 - tau_hat[both_ok]
            r1 = d1 - tau_hat[both_ok]
            chi2_0 = inv00[both_ok] * d0 * d0 + inv11[both_ok] * d1 * d1 + 2.0 * inv01[both_ok] * d0 * d1
            chi2_b = inv00[both_ok] * r0 * r0 + inv11[both_ok] * r1 * r1 + 2.0 * inv01[both_ok] * r0 * r1
            dchi2_2x2[both_ok] = np.maximum(0.0, chi2_0 - chi2_b)
        if np.any(only0):
            dchi2_2x2[only0] = (np.maximum(0.0, dt0_bs[only0]) ** 2) / c00[only0]
        if np.any(only1):
            dchi2_2x2[only1] = (np.maximum(0.0, dt1_bs[only1]) ** 2) / c11[only1]

        ev["dt0_cone75"] = dt0_cone.astype(np.float32)
        ev["dt1_cone75"] = dt1_cone.astype(np.float32)
        ev["sig_dt0_cone75"] = sg0_cone.astype(np.float32)
        ev["sig_dt1_cone75"] = sg1_cone.astype(np.float32)
        ev["dt0_bs"] = dt0_bs.astype(np.float32)
        ev["dt1_bs"] = dt1_bs.astype(np.float32)
        ev["dt_comb_bs"] = dt_comb_bs.astype(np.float32)
        ev["dt10_bs"] = dt10_bs.astype(np.float32)
        ev["dchi2_back_2x2"] = dchi2_2x2.astype(np.float32)


def attach_derived_noredq_features(
    ev: dict[str, np.ndarray],
    mip_scales: dict[str, dict[str, float]],
    is_data: bool,
) -> None:
    """Attach all era-invariant MIP-normalized charges, Vault pileup, and active-channel summaries."""
    n = len(ev["run"])
    pids = np.asarray(ev["period_id"], dtype=np.int32)

    def _per_scale(ch: str) -> np.ndarray:
        if not is_data:
            return np.full(n, mip_scales["mc"][ch], dtype=np.float32)
        out = np.full(n, mip_scales["data_global"][ch], dtype=np.float32)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            out[pids == pid] = mip_scales[f"data_{pname}"][ch]
        return out

    q0 = np.asarray(ev["q0_raw"], dtype=np.float32)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float32)
    q_mip_0 = np.where(np.isfinite(q0), q0 / _per_scale("vn0"), np.nan).astype(np.float32)
    q_mip_1 = np.where(np.isfinite(q1), q1 / _per_scale("vn1"), np.nan).astype(np.float32)
    ev["q_mip_vn0"] = q_mip_0
    ev["q_mip_vn1"] = q_mip_1

    act0 = np.isfinite(q0) & (q0 >= 40.0)
    act1 = np.isfinite(q1) & (q1 >= 40.0)
    act0_30 = np.isfinite(q0) & (q0 >= 30.0)
    act1_30 = np.isfinite(q1) & (q1 >= 30.0)
    ev["n_act_raw40"] = (act0.astype(np.int8) + act1.astype(np.int8))
    ev["n_act_raw30"] = (act0_30.astype(np.int8) + act1_30.astype(np.int8))

    def _act_min_max(a0: np.ndarray, a1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a0f = np.asarray(a0, dtype=np.float32)
        a1f = np.asarray(a1, dtype=np.float32)
        v0 = np.where(act0_30 & np.isfinite(a0f), a0f, np.nan)
        v1 = np.where(act1_30 & np.isfinite(a1f), a1f, np.nan)
        return np.fmin(v0, v1).astype(np.float32), np.fmax(v0, v1).astype(np.float32)

    ev["dt_active_min"], ev["dt_active_max"] = _act_min_max(ev["dt0"], ev["dt1"])
    ev["sig_dt_min"], ev["sig_dt_max"] = _act_min_max(ev["sig_dt0"], ev["sig_dt1"])
    ev["pull_min"], _ = _act_min_max(ev["pull0"], ev["pull1"])
    ev["w_min"], ev["w_max"] = _act_min_max(ev["w0"], ev["w1"])
    ev["rf_comb_dist_min"], _ = _act_min_max(ev["rf_comb_dist0"], ev["rf_comb_dist1"])
    ev["bcid_phase_min"], _ = _act_min_max(ev["bcid_phase0"], ev["bcid_phase1"])
    ev["q_min_mip"], ev["q_max_mip"] = _act_min_max(q_mip_0, q_mip_1)

    # Require both layers active (or positive charge) for well-defined charge asymmetry (M4)
    q_both_pos = act0_30 & act1_30 & np.isfinite(q_mip_0) & np.isfinite(q_mip_1) & (q_mip_0 > 0.0) & (q_mip_1 > 0.0)
    ev["q_asym"] = np.where(
        q_both_pos,
        np.abs(q_mip_0 - q_mip_1) / np.maximum(q_mip_0 + q_mip_1, 1e-3),
        np.nan,
    ).astype(np.float32)

    st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int32)
    ev["vn_status_bad"] = ((act0_30 & ((st0 & ~512) != 0)) | (act1_30 & ((st1 & ~512) != 0))).astype(np.float32)

    ev["abs_dt10_bs"] = np.abs(np.asarray(ev["dt10_bs"], dtype=np.float32))
    ev["t0_down_abs"] = np.abs(np.asarray(ev["t0_down"], dtype=np.float32))
    ev["trim_shift_abs"] = np.abs(np.asarray(ev["trim_shift_ns"], dtype=np.float32))
    ev["split_station_dt_abs"] = np.abs(np.asarray(ev["split_station_dt"], dtype=np.float32))
    ev["r_lr_tim_abs"] = np.abs(np.asarray(ev["r_lr_tim"], dtype=np.float32))

    sc_v20 = _per_scale("v20")
    sc_v21 = _per_scale("v21")
    sc_tim = _per_scale("tim")
    sc_ps0 = _per_scale("ps0")
    sc_ps1 = _per_scale("ps1")

    dq_v20 = (np.asarray(ev["dq_pileup_v20"], dtype=np.float32) / sc_v20)
    dq_v21 = (np.asarray(ev["dq_pileup_v21"], dtype=np.float32) / sc_v21)
    dq_tb = (np.asarray(ev["dq_pileup_tim_bot"], dtype=np.float32) / sc_tim)
    dq_tt = (np.asarray(ev["dq_pileup_tim_top"], dtype=np.float32) / sc_tim)
    dq_p0 = (np.asarray(ev["dq_pileup_ps0"], dtype=np.float32) / sc_ps0)
    dq_p1 = (np.asarray(ev["dq_pileup_ps1"], dtype=np.float32) / sc_ps1)

    ev["dq_pileup_v20_mip"] = dq_v20
    ev["dq_pileup_v21_mip"] = dq_v21
    ev["dq_pileup_tim_bot_mip"] = dq_tb
    ev["dq_pileup_tim_top_mip"] = dq_tt
    ev["dq_pileup_ps0_mip"] = dq_p0
    ev["dq_pileup_ps1_mip"] = dq_p1

    dq_max = np.fmax(np.fmax(np.fmax(dq_v20, dq_v21), np.fmax(dq_tb, dq_tt)), np.fmax(dq_p0, dq_p1))
    ev["dq_pileup_max_mip"] = dq_max.astype(np.float32)
    ev["n_down_extra_pulse_0p45"] = (
        (np.isfinite(dq_v20) & (dq_v20 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_v21) & (dq_v21 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tb) & (dq_tb > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tt) & (dq_tt > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p0) & (dq_p0 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p1) & (dq_p1 > 0.45)).astype(np.int8)
    ).astype(np.float32)

    v1_max = np.fmax(np.asarray(ev["v10_q_raw"], dtype=np.float32), np.asarray(ev["v11_q_raw"], dtype=np.float32))
    ev["v1_q_mip"] = (v1_max / _per_scale("v1")).astype(np.float32)
    v20_m = np.asarray(ev["v20_q_fit"], dtype=np.float32) / sc_v20
    v21_m = np.asarray(ev["v21_q_fit"], dtype=np.float32) / sc_v21
    ev["v2_q_mip"] = np.where(
        np.isfinite(v20_m) & np.isfinite(v21_m), 0.5 * (v20_m + v21_m), np.fmax(v20_m, v21_m)
    ).astype(np.float32)
    ev["ps_q_eff_sum"] = (
        np.where(np.isfinite(ev["ps0_q_eff"]), ev["ps0_q_eff"], 0.0)
        + np.where(np.isfinite(ev["ps1_q_eff"]), ev["ps1_q_eff"], 0.0)
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Gate 2 — CR-LowPz Domain-Shift Audit + Transfer-Ratio (R_trans) Audit
# ---------------------------------------------------------------------------
def _stratified_group_splits(
    y: np.ndarray,
    grps: np.ndarray,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Guaranteed both-classes-present group-disjoint CV splits:
      1. Tries `StratifiedGroupKFold(n_splits=n_eff)` first.
      2. If any fold lacks either class (e.g. extreme group-size imbalance), pairs independent
         per-class `GroupKFold` splits fold-by-fold so EVERY fold has BOTH classes AND zero
         group overlap!
    """
    y_arr = np.asarray(y, dtype=np.int32)
    g_arr = np.asarray(grps, dtype=np.int64)
    idx_1 = np.flatnonzero(y_arr == 1)
    idx_0 = np.flatnonzero(y_arr == 0)
    n_g1 = len(np.unique(g_arr[idx_1]))
    n_g0 = len(np.unique(g_arr[idx_0]))
    n_eff = min(int(n_splits), n_g1, n_g0)
    if n_eff < 2:
        raise ValueError(f"Insufficient groups per class for CV: n_g1={n_g1}, n_g0={n_g0}")

    sgkf = StratifiedGroupKFold(n_splits=n_eff)
    cand = list(sgkf.split(np.zeros(len(y_arr)), y_arr, g_arr))
    if all((len(np.unique(y_arr[te])) == 2 and len(np.unique(y_arr[tr])) == 2) for tr, te in cand):
        return cand

    # Fallback: independent GroupKFold per class paired fold-by-fold (always 2 classes per fold & group-disjoint!)
    gkf1 = list(GroupKFold(n_splits=n_eff).split(np.zeros(len(idx_1)), y_arr[idx_1], g_arr[idx_1]))
    gkf0 = list(GroupKFold(n_splits=n_eff).split(np.zeros(len(idx_0)), y_arr[idx_0], g_arr[idx_0]))
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for (tr1, te1), (tr0, te0) in zip(gkf1, gkf0):
        out.append((
            np.concatenate([idx_1[tr1], idx_0[tr0]]),
            np.concatenate([idx_1[te1], idx_0[te0]]),
        ))
    return out


def _weighted_1d_auc(x_d: np.ndarray, w_d: np.ndarray, x_m: np.ndarray, w_m: np.ndarray) -> float:
    md = np.isfinite(x_d) & np.isfinite(w_d) & (w_d > 0.0)
    mm = np.isfinite(x_m) & np.isfinite(w_m) & (w_m > 0.0)
    if np.count_nonzero(md) < 30 or np.count_nonzero(mm) < 30:
        return float("nan")
    y = np.concatenate([np.ones(np.count_nonzero(md), dtype=np.int8), np.zeros(np.count_nonzero(mm), dtype=np.int8)])
    s = np.concatenate([x_d[md], x_m[mm]])
    w = np.concatenate([w_d[md] / np.sum(w_d[md]), w_m[mm] / np.sum(w_m[mm])])
    try:
        return float(roc_auc_score(y, s, sample_weight=w))
    except Exception:
        return float("nan")


def _compute_r_trans_for_feature(
    data_ev: dict[str, np.ndarray],
    feat: str,
    op: str | None = None,
    thr: float | None = None,
) -> float:
    """Compute R_trans = eff_Data(SR-Prompt) / eff_Data(CR-Geom-Prompt) on unblinded Data V4."""
    fl = np.asarray(data_ev["flags"])
    down_ok = (fl & FLAG_DOWN_OK) != 0
    prompt_t = np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.5) & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.5)
    m_sr = (data_ev["region"] == REG_KIN_SR) & down_ok & prompt_t
    m_cr = ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA)) & down_ok & prompt_t
    if feat not in data_ev:
        return float("nan")
    vals = np.asarray(data_ev[feat], dtype=np.float64)
    w = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    m_sr = m_sr & np.isfinite(vals)
    m_cr = m_cr & np.isfinite(vals)
    if np.count_nonzero(m_sr) < 30 or np.count_nonzero(m_cr) < 30:
        return float("nan")
    if thr is None or op is None:
        thr = weighted_median(vals[m_cr], w[m_cr])
        op = ">"
    if op == ">":
        p_sr, p_cr = vals[m_sr] > thr, vals[m_cr] > thr
    elif op == ">=":
        p_sr, p_cr = vals[m_sr] >= thr, vals[m_cr] >= thr
    elif op == "<":
        p_sr, p_cr = vals[m_sr] < thr, vals[m_cr] < thr
    elif op == "<=":
        p_sr, p_cr = vals[m_sr] <= thr, vals[m_cr] <= thr
    else:
        p_sr, p_cr = np.abs(vals[m_sr] - thr) < 1e-6, np.abs(vals[m_cr] - thr) < 1e-6
    e_sr = float(np.sum(w[m_sr][p_sr]) / max(np.sum(w[m_sr]), 1e-12))
    e_cr = float(np.sum(w[m_cr][p_cr]) / max(np.sum(w[m_cr]), 1e-12))
    return float(e_sr / e_cr) if e_cr > 1e-6 else float("nan")


def run_gate2_domain_shift_audit(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 2: Audit every Tier-1 & Tier-2 feature on unblinded CR-LowPz (25 <= pz0 < 90 GeV)
    Data V5 vs FLUKA V6, compute R_trans(SR-Prompt / CR-Geom-Prompt), apply hard quarantine rule,
    and measure 5-fold StratifiedGroupKFold adversarial Data-vs-FLUKA GPU XGBoost AUC.
    """
    import xgboost as xgb

    m_d_lpz = (
        (data_ev["region"] == REG_CR_LOWPZ)
        & (data_ev["lead_pz0_gev"] >= 25.0)
        & (data_ev["lead_pz0_gev"] < 90.0)
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    m_f_lpz = (
        (fluka_ev["region"] == REG_CR_LOWPZ)
        & (fluka_ev["lead_pz0_gev"] >= 25.0)
        & (fluka_ev["lead_pz0_gev"] < 90.0)
        & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    )

    wd_all = np.asarray(data_ev["vault_weight"][m_d_lpz], dtype=np.float64)
    wf_all = np.asarray(fluka_ev["vault_weight"][m_f_lpz], dtype=np.float64)

    all_cands = [(f, "Tier1") for f in TIER1_BDT_CANDIDATES] + [(f, "Tier2") for f in TIER2_BDT_CANDIDATES]
    overlap = {f for f, _ in all_cands} & FORBIDDEN_BDT_COLS
    if overlap:
        raise AssertionError(f"FORBIDDEN BDT columns detected in Gate 2 candidates: {overlap}")

    audit_rows: list[dict[str, Any]] = []
    quarantined_tier1: set[str] = set()
    clean_tier1: list[str] = []
    clean_tier2: list[str] = []

    d_wmax = np.asarray(data_ev["w_max"][m_d_lpz], dtype=np.float64)
    f_wmax = np.asarray(fluka_ev["w_max"][m_f_lpz], dtype=np.float64)
    md_w = np.isfinite(d_wmax)
    mf_w = np.isfinite(f_wmax)
    frac_w10_data = float(np.sum(wd_all[md_w & (d_wmax > 10.0)]) / max(np.sum(wd_all[md_w]), 1e-12))
    frac_w10_fluka = float(np.sum(wf_all[mf_w & (f_wmax > 10.0)]) / max(np.sum(wf_all[mf_w]), 1e-12))
    w10_mismatch_ratio = frac_w10_data / max(frac_w10_fluka, 1e-9)

    for feat, tier in all_cands:
        if feat not in data_ev or feat not in fluka_ev:
            continue
        xd = np.asarray(data_ev[feat][m_d_lpz], dtype=np.float64)
        xf = np.asarray(fluka_ev[feat][m_f_lpz], dtype=np.float64)
        md = np.isfinite(xd)
        mf = np.isfinite(xf)
        n_d, n_f = int(np.count_nonzero(md)), int(np.count_nonzero(mf))
        if feat in DATA_ONLY_BCID_TIER2_COLS:
            r_trans = _compute_r_trans_for_feature(data_ev, feat)
            audit_rows.append({
                "feature": feat, "tier": tier, "n_data": n_d, "n_fluka": n_f,
                "auc_1d": np.nan, "abs_auc_minus_0p5": np.nan,
                "w1_over_iqr": np.nan, "tail_ratio_p95": np.nan, "tail_ratio_p99": np.nan,
                "R_trans_SR_CR": round(r_trans, 4) if math.isfinite(r_trans) else np.nan,
                "quarantine_status": "DATA_ONLY_BCID", "reason": "unsimulated_in_mc",
            })
            continue

        if n_d < 30 or n_f < 30:
            audit_rows.append({
                "feature": feat, "tier": tier, "n_data": n_d, "n_fluka": n_f,
                "auc_1d": np.nan, "abs_auc_minus_0p5": np.nan,
                "w1_over_iqr": np.nan, "tail_ratio_p95": np.nan, "tail_ratio_p99": np.nan,
                "R_trans_SR_CR": np.nan, "quarantine_status": "UNAVAILABLE", "reason": "insufficient_finite",
            })
            continue

        auc = _weighted_1d_auc(xd, wd_all, xf, wf_all)
        abs_dev = abs(auc - 0.5) if math.isfinite(auc) else np.nan
        q25, _q50, q75, q95, q99 = weighted_quantile(xf[mf], wf_all[mf], [0.25, 0.50, 0.75, 0.95, 0.99])
        iqr = max(float(q75 - q25), 1e-6)
        lo_c, hi_c = weighted_quantile(xf[mf], wf_all[mf], [0.001, 0.999])
        w1 = float(wasserstein_distance(
            np.clip(xd[md], lo_c, hi_c), np.clip(xf[mf], lo_c, hi_c),
            u_weights=wd_all[md], v_weights=wf_all[mf],
        ))
        w1_iqr = w1 / iqr

        p95_d = float(np.sum(wd_all[md & (xd > q95)]) / max(np.sum(wd_all[md]), 1e-12))
        p99_d = float(np.sum(wd_all[md & (xd > q99)]) / max(np.sum(wd_all[md]), 1e-12))
        tr95 = p95_d / 0.05
        tr99 = p99_d / 0.01
        r_trans = _compute_r_trans_for_feature(data_ev, feat)

        reasons: list[str] = []
        if math.isfinite(abs_dev) and abs_dev > 0.06:
            reasons.append(f"|AUC-0.5|={abs_dev:.3f}>0.06")
        if math.isfinite(tr95) and (tr95 > 3.0 or (tr95 > 0 and tr95 < 1.0 / 3.0)):
            reasons.append(f"p95_ratio={tr95:.2f}")
        if math.isfinite(tr99) and (tr99 > 3.0 or (tr99 > 0 and tr99 < 1.0 / 3.0)):
            reasons.append(f"p99_ratio={tr99:.2f}")
        if feat in ("w_max", "w_min") and (w10_mismatch_ratio > 2.0 or w10_mismatch_ratio < 0.5):
            reasons.append(f"w>10ns_ratio={w10_mismatch_ratio:.1f}x")

        is_q = len(reasons) > 0
        status = "QUARANTINED" if is_q else "CLEAN"
        if tier == "Tier1":
            if is_q:
                quarantined_tier1.add(feat)
            else:
                clean_tier1.append(feat)
        else:
            if not is_q:
                clean_tier2.append(feat)

        audit_rows.append({
            "feature": feat, "tier": tier, "n_data": n_d, "n_fluka": n_f,
            "auc_1d": round(auc, 5) if math.isfinite(auc) else np.nan,
            "abs_auc_minus_0p5": round(abs_dev, 5) if math.isfinite(abs_dev) else np.nan,
            "w1_over_iqr": round(w1_iqr, 4) if math.isfinite(w1_iqr) else np.nan,
            "tail_ratio_p95": round(tr95, 3) if math.isfinite(tr95) else np.nan,
            "tail_ratio_p99": round(tr99, 3) if math.isfinite(tr99) else np.nan,
            "R_trans_SR_CR": round(r_trans, 4) if math.isfinite(r_trans) else np.nan,
            "quarantine_status": status,
            "reason": ";".join(reasons) if reasons else "pass",
        })

    # Pure-Data CR diagnostic for Data-only BCID hardware-pileup branches (unsimulated in MC)
    data_only_bcid_diag: dict[str, Any] = {}
    if "has_tier2" in data_ev and np.any(data_ev["has_tier2"]):
        m_cr_t2 = data_ev["has_tier2"] & np.isin(data_ev["region"], [REG_CR_LOWPZ, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA]) & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
        m_harm = m_cr_t2 & (data_ev["n_act_raw40"] >= 1) & np.isfinite(data_ev["dt_active_min"]) & (data_ev["dt_active_min"] > 18.0) & (data_ev["rf_comb_dist_min"] < 3.5)
        m_off = m_cr_t2 & (data_ev["n_act_raw40"] >= 1) & np.isfinite(data_ev["dt_active_min"]) & (data_ev["dt_active_min"] > 18.0) & (data_ev["rf_comb_dist_min"] >= 3.5)
        for bf in sorted(DATA_ONLY_BCID_TIER2_COLS):
            v_h = data_ev[bf][m_harm]
            v_o = data_ev[bf][m_off]
            vh_f = v_h[np.isfinite(v_h)]
            vo_f = v_o[np.isfinite(v_o)]
            data_only_bcid_diag[bf] = {
                "n_rf_harmonic": int(len(vh_f)),
                "mean_rf_harmonic": round(float(np.mean(vh_f)), 4) if len(vh_f) > 0 else None,
                "n_off_harmonic": int(len(vo_f)),
                "mean_off_harmonic": round(float(np.mean(vo_f)), 4) if len(vo_f) > 0 else None,
            }

    rtrans_cuts: list[dict[str, Any]] = []
    for feat, op, thr in AUX_RTRANS_FEATURES:
        rt = _compute_r_trans_for_feature(data_ev, feat, op=op, thr=thr)
        rtrans_cuts.append({
            "cut": f"{feat} {op} {thr}",
            "R_trans_SR_CR": round(rt, 5) if math.isfinite(rt) else None,
            "flagged_gt_5pct": bool(math.isfinite(rt) and abs(rt - 1.0) > 0.05),
        })

    # 5-fold StratifiedGroupKFold adversarial Data-vs-FLUKA GPU XGBoost AUC (C5)
    def _run_adversarial_xgb(feat_list: list[str], max_n_per_class: int = 80000) -> tuple[float, list[tuple[str, float]]]:
        if not feat_list:
            return float("nan"), []
        rng = np.random.default_rng(seed)
        idx_d = np.flatnonzero(m_d_lpz)
        idx_f = np.flatnonzero(m_f_lpz)
        if len(idx_d) > max_n_per_class:
            idx_d = rng.choice(idx_d, size=max_n_per_class, replace=False)
        if len(idx_f) > max_n_per_class:
            idx_f = rng.choice(idx_f, size=max_n_per_class, replace=False)
        Xd = np.column_stack([np.asarray(data_ev[f][idx_d], dtype=np.float32) for f in feat_list])
        Xf = np.column_stack([np.asarray(fluka_ev[f][idx_f], dtype=np.float32) for f in feat_list])
        wd = np.asarray(data_ev["vault_weight"][idx_d], dtype=np.float64)
        wf = np.asarray(fluka_ev["vault_weight"][idx_f], dtype=np.float64)
        wd = wd / max(np.sum(wd), 1e-12) * len(idx_d)
        wf = wf / max(np.sum(wf), 1e-12) * len(idx_d)

        X = np.vstack([Xd, Xf])
        y = np.concatenate([np.ones(len(idx_d), dtype=np.int32), np.zeros(len(idx_f), dtype=np.int32)])
        w = np.concatenate([wd, wf])
        grps = np.concatenate([
            np.asarray(data_ev["run"][idx_d], dtype=np.int64),
            np.asarray(fluka_ev["run"][idx_f], dtype=np.int64) + np.int64(1 << 60),
        ])
        splits = _stratified_group_splits(y, grps, n_splits=5)
        oof = np.full(len(y), 0.5, dtype=np.float64)
        gain_acc = np.zeros(len(feat_list), dtype=np.float64)
        params = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist", "device": xgb_device,
            "max_depth": 4, "eta": 0.06, "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 20.0, "nthread": 1,
        }
        for fi, (tr, va) in enumerate(splits):
            dtr = xgb.DMatrix(X[tr], label=y[tr], weight=w[tr], feature_names=feat_list)
            dva = xgb.DMatrix(X[va], feature_names=feat_list)
            bst = xgb.train({**params, "seed": seed + fi}, dtr, num_boost_round=120)
            oof[va] = bst.predict(dva)
            sc = bst.get_score(importance_type="gain")
            tot = sum(sc.values()) or 1.0
            for j, fn in enumerate(feat_list):
                gain_acc[j] += sc.get(fn, 0.0) / tot / len(splits)
        auc_adv = float(roc_auc_score(y, oof, sample_weight=w))
        ranked = sorted(zip(feat_list, gain_acc.tolist()), key=lambda kv: kv[1], reverse=True)
        return auc_adv, ranked

    if len(clean_tier1) < 5:
        sorted_t1 = sorted(
            [r for r in audit_rows if r["tier"] == "Tier1" and r["feature"] not in ("w_max", "w_min") and math.isfinite(r["abs_auc_minus_0p5"])],
            key=lambda r: r["abs_auc_minus_0p5"],
        )
        clean_tier1 = [r["feature"] for r in sorted_t1[:12]]

    adv_auc_clean, adv_top_clean = _run_adversarial_xgb(clean_tier1)
    adv_auc_full, adv_top_full = _run_adversarial_xgb(TIER1_BDT_CANDIDATES)

    strict_clean_tier1 = list(clean_tier1)
    adv_auc_strict = adv_auc_clean
    core_timing = {"dt_active_min", "dt_comb_bs", "abs_dt10_bs", "dchi2_back_2x2", "rf_comb_dist_min", "q_max_mip", "q_min_mip", "q_asym"}
    dropped_for_adv: list[str] = []
    cur_ranked = adv_top_clean
    for _ in range(8):
        if not math.isfinite(adv_auc_strict) or adv_auc_strict < 0.56 or len(strict_clean_tier1) <= 8:
            break
        cand_drop = next((fn for fn, _ in cur_ranked if fn not in core_timing and fn in strict_clean_tier1), None)
        if cand_drop is None:
            break
        strict_clean_tier1.remove(cand_drop)
        dropped_for_adv.append(cand_drop)
        adv_auc_strict, cur_ranked = _run_adversarial_xgb(strict_clean_tier1)

    print(
        f"[Gate 2 Domain-Shift] CR-LowPz Data={int(np.count_nonzero(m_d_lpz)):,}, FLUKA={int(np.count_nonzero(m_f_lpz)):,} | "
        f"w>10ns Data/FLUKA={frac_w10_data:.4e}/{frac_w10_fluka:.4e} ({w10_mismatch_ratio:.1f}x) | "
        f"Adv AUC: full={adv_auc_full:.4f}, quarantined({len(clean_tier1)})={adv_auc_clean:.4f}, "
        f"strict_clean({len(strict_clean_tier1)})={adv_auc_strict:.4f}, clean_tier2={len(clean_tier2)}",
        flush=True,
    )
    return {
        "audit_rows": audit_rows,
        "rtrans_cuts": rtrans_cuts,
        "data_only_bcid_diag": data_only_bcid_diag,
        "clean_tier1": clean_tier1,
        "strict_clean_tier1": strict_clean_tier1,
        "clean_tier2": clean_tier2,
        "quarantined_tier1": sorted(quarantined_tier1),
        "dropped_for_adv_auc": dropped_for_adv,
        "frac_w10_data": frac_w10_data,
        "frac_w10_fluka": frac_w10_fluka,
        "w10_mismatch_ratio": w10_mismatch_ratio,
        "adv_auc_full_with_width": adv_auc_full,
        "adv_auc_quarantined": adv_auc_clean,
        "adv_auc_strict_clean": adv_auc_strict,
        "adv_top_full": adv_top_full[:10],
        "adv_top_clean": adv_top_clean[:10],
    }


# ---------------------------------------------------------------------------
# 4. Gate 3 — Stratified Monotonic GPU XGBoost + Native GPU TreeSHAP & Tier-2
# ---------------------------------------------------------------------------
def _genie_parent_groups(ev: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Deterministic (geom_group, canonical_flux, eventID) 60-bit group IDs (non-overlapping with bkg 1<<61)."""
    r_map = t5.build_run_to_cflux_map()
    runs = np.asarray(ev["run"][mask], dtype=np.int64)
    eids = np.asarray(ev["eventID"][mask], dtype=np.int64)
    out = np.empty(len(runs), dtype=np.int64)
    mask60 = (1 << 60) - 1
    for i, (r, e) in enumerate(zip(runs.tolist(), eids.tolist())):
        key = f"{t5.run_to_geom_group(r)}:{r_map.get(r, str(r))}:{e}"
        h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        out[i] = int.from_bytes(h, "little", signed=False) & mask60
    return out


def _eff_at_bkg_rej(y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray, bkg_rej: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores, sample_weight=weights)
    target_fpr = 1.0 - float(bkg_rej)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = int(np.clip(idx, 0, len(tpr) - 1))
    return float(tpr[idx])


def _run_nested_xgb_experiment(
    X_sig: np.ndarray,
    w_sig: np.ndarray,
    g_sig: np.ndarray,
    X_bkg: np.ndarray,
    w_bkg: np.ndarray,
    g_bkg: np.ndarray,
    feat_names: list[str],
    *,
    xgb_device: str,
    seed: int,
    monotonic: bool = False,
    compute_shap: bool = False,
    compute_interactions: bool = False,
    compute_perm: bool = False,
    n_outer: int = 5,
    n_inner: int = 4,
) -> dict[str, Any]:
    """
    5x4 Nested StratifiedGroupKFold GPU XGBoost with native GPU TreeSHAP (`pred_contribs=True`)
    and pairwise SHAP interactions (`pred_interactions=True`).
    """
    import xgboost as xgb

    bad_cols = set(feat_names) & FORBIDDEN_BDT_COLS
    if bad_cols:
        raise AssertionError(f"FORBIDDEN columns in BDT training matrix: {bad_cols}")

    n_s, n_b = len(X_sig), len(X_bkg)
    if n_s < 40 or n_b < 40:
        return {
            "n_sig": n_s, "n_bkg": n_b, "roc_auc": float("nan"), "pr_auc": float("nan"),
            "s_eff_rej99": float("nan"), "s_eff_rej999": float("nan"), "oof_scores": np.array([]),
        }

    ws = np.asarray(w_sig, dtype=np.float64)
    wb = np.asarray(w_bkg, dtype=np.float64)
    ws_bal = ws / max(np.sum(ws), 1e-12) * 1000.0
    wb_bal = wb / max(np.sum(wb), 1e-12) * 1000.0

    X = np.vstack([X_sig, X_bkg]).astype(np.float32)
    y = np.concatenate([np.ones(n_s, dtype=np.int32), np.zeros(n_b, dtype=np.int32)])
    w = np.concatenate([ws_bal, wb_bal])
    # Strictly disjoint 60-bit sig vs (1<<61)-offset bkg namespaces (C5)
    g_sig_m = g_sig.astype(np.int64) & np.int64((1 << 60) - 1)
    g_bkg_m = (g_bkg.astype(np.int64) & np.int64((1 << 60) - 1)) | np.int64(1 << 61)
    if min(len(np.unique(g_sig_m)), len(np.unique(g_bkg_m))) < 2:
        return {
            "n_sig": n_s, "n_bkg": n_b, "roc_auc": float("nan"), "pr_auc": float("nan"),
            "s_eff_rej99": float("nan"), "s_eff_rej999": float("nan"), "oof_scores": np.array([]),
        }
    grps = np.concatenate([g_sig_m, g_bkg_m])

    outer_splits = _stratified_group_splits(y, grps, n_splits=n_outer)
    n_out_eff = len(outer_splits)

    mono_tuple = tuple(MONOTONE_MAP.get(f, 0) for f in feat_names) if monotonic else None
    base_params: dict[str, Any] = {
        "objective": "binary:logistic", "eval_metric": "aucpr",
        "tree_method": "hist", "device": xgb_device,
        "max_depth": 4, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 5.0, "nthread": 1,
    }
    if mono_tuple is not None and any(v != 0 for v in mono_tuple):
        base_params["monotone_constraints"] = "(" + ",".join(str(v) for v in mono_tuple) + ")"

    oof = np.full(len(y), 0.5, dtype=np.float64)
    outer_models: list[Any] = []
    gain_acc = np.zeros(len(feat_names), dtype=np.float64)
    shap_oof = np.zeros((len(y), len(feat_names)), dtype=np.float32) if compute_shap else None
    perm_imp = np.zeros(len(feat_names), dtype=np.float64)
    outer_fold_ids = np.full(len(y), -1, dtype=np.int32)

    t0 = time.perf_counter()
    for fold, (tr_idx, te_idx) in enumerate(outer_splits):
        outer_fold_ids[te_idx] = fold
        y_tr_f = y[tr_idx]
        g_tr_f = grps[tr_idx]
        n_g1_tr = len(np.unique(g_tr_f[y_tr_f == 1]))
        n_g0_tr = len(np.unique(g_tr_f[y_tr_f == 0]))
        best_cfg = (150, 2.0)
        if min(n_g1_tr, n_g0_tr) >= 2:
            inner_splits = _stratified_group_splits(y_tr_f, g_tr_f, n_splits=n_inner)
            best_in_auc = -1.0
            for reg_l in (1.0, 5.0):
                in_oof = np.full(len(tr_idx), 0.5, dtype=np.float64)
                best_rounds_list: list[int] = []
                for inf, (itr, iva) in enumerate(inner_splits):
                    gi_tr, gi_va = tr_idx[itr], tr_idx[iva]
                    d_itr = xgb.DMatrix(X[gi_tr], label=y[gi_tr], weight=w[gi_tr], feature_names=feat_names)
                    d_iva = xgb.DMatrix(X[gi_va], label=y[gi_va], weight=w[gi_va], feature_names=feat_names)
                    bst_in = xgb.train(
                        {**base_params, "lambda": reg_l, "seed": seed + 100 * fold + inf},
                        d_itr, num_boost_round=220, evals=[(d_iva, "va")],
                        early_stopping_rounds=25, verbose_eval=False,
                    )
                    br = int(getattr(bst_in, "best_iteration", 120)) + 1
                    best_rounds_list.append(max(30, br))
                    in_oof[iva] = bst_in.predict(d_iva)
                try:
                    in_auc = float(roc_auc_score(y_tr_f, in_oof, sample_weight=w[tr_idx]))
                except Exception:
                    in_auc = 0.5
                if in_auc > best_in_auc:
                    best_in_auc = in_auc
                    best_cfg = (int(np.median(best_rounds_list)), reg_l)

        n_rounds, best_lam = best_cfg
        d_tr = xgb.DMatrix(X[tr_idx], label=y[tr_idx], weight=w[tr_idx], feature_names=feat_names)
        d_te = xgb.DMatrix(X[te_idx], feature_names=feat_names)
        bst = xgb.train({**base_params, "lambda": best_lam, "seed": seed + fold}, d_tr, num_boost_round=n_rounds)
        outer_models.append(bst)
        pred_te = bst.predict(d_te)
        oof[te_idx] = pred_te

        sc = bst.get_score(importance_type="gain")
        tot_sc = sum(sc.values()) or 1.0
        for j, fn in enumerate(feat_names):
            gain_acc[j] += sc.get(fn, 0.0) / tot_sc / n_out_eff

        if compute_shap and shap_oof is not None:
            contrib = bst.predict(d_te, pred_contribs=True)
            shap_oof[te_idx] = contrib[:, :-1]

        if compute_perm and len(np.unique(y[te_idx])) == 2:
            rng_p = np.random.default_rng(seed + 777 + fold)
            base_te_auc = float(roc_auc_score(y[te_idx], pred_te, sample_weight=w[te_idx]))
            X_te_work = X[te_idx].copy()
            for j in range(len(feat_names)):
                saved_col = X_te_work[:, j].copy()
                rng_p.shuffle(X_te_work[:, j])
                p_shuf = bst.predict(xgb.DMatrix(X_te_work, feature_names=feat_names))
                auc_shuf = float(roc_auc_score(y[te_idx], p_shuf, sample_weight=w[te_idx]))
                perm_imp[j] += max(0.0, base_te_auc - auc_shuf) / n_out_eff
                X_te_work[:, j] = saved_col

    fold_grps = [set(grps[outer_fold_ids == k].tolist()) for k in range(n_out_eff)]
    for a in range(n_out_eff):
        for b in range(a + 1, n_out_eff):
            if fold_grps[a] & fold_grps[b]:
                raise AssertionError(f"GroupKFold parent leakage detected between folds {a} and {b}!")

    roc_val = float(roc_auc_score(y, oof, sample_weight=w))
    pr_val = float(average_precision_score(y, oof, sample_weight=w))
    s99 = _eff_at_bkg_rej(y, oof, w, 0.99)
    s999 = _eff_at_bkg_rej(y, oof, w, 0.999)

    res: dict[str, Any] = {
        "n_sig": n_s, "n_bkg": n_b, "roc_auc": roc_val, "pr_auc": pr_val,
        "s_eff_rej99": s99, "s_eff_rej999": s999, "wall_s": time.perf_counter() - t0,
        "gain": {fn: float(g) for fn, g in zip(feat_names, gain_acc)},
        "perm_imp": {fn: float(p) for fn, p in zip(feat_names, perm_imp)},
        "oof_scores": oof, "y": y, "w": w, "X": X, "outer_fold_ids": outer_fold_ids,
        "feat_names": list(feat_names), "outer_models": outer_models,
    }

    if compute_shap and shap_oof is not None:
        mean_abs_shap = np.average(np.abs(shap_oof), axis=0, weights=w)
        res["mean_abs_shap"] = {fn: float(v) for fn, v in zip(feat_names, mean_abs_shap)}
        res["shap_oof"] = shap_oof

    if compute_interactions and outer_models:
        rng_i = np.random.default_rng(seed + 999)
        n_int = min(2500, len(X))
        idx_i = rng_i.choice(len(X), size=n_int, replace=False)
        dm_i = xgb.DMatrix(X[idx_i], feature_names=feat_names)
        n_f = len(feat_names)
        inter_mat = np.zeros((n_f, n_f), dtype=np.float64)
        for bst in outer_models:
            raw_int = bst.predict(dm_i, pred_interactions=True)[:, :n_f, :n_f]
            inter_mat += np.mean(np.abs(raw_int), axis=0) / len(outer_models)
        res["shap_interactions"] = inter_mat

    return res


def run_gate3_bdt_and_treeshap(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate2: dict[str, Any],
    xgb_device: str,
    use_cupy: bool,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 3: Run Model A (GENIE vs FLUKA) and Model B (GENIE vs Data CR-LowPz+NonColl) across
    regimes, constraints, native GPU TreeSHAP + pairwise interactions, AND paired Tier-1 vs
    Tier-1+Tier-2 pilot overlap comparison (using strictly Gate-2 audited `clean_tier2`!).
    """
    def _delayed_support(ev: dict[str, np.ndarray]) -> np.ndarray:
        return (
            ((ev["flags"] & FLAG_DOWN_OK) != 0)
            & (ev["n_act_raw30"] >= 1)
            & np.isfinite(ev["dt_active_min"])
            & (ev["dt_active_min"] > 1.5)
            & (ev["dt_active_min"] <= 95.0)
        )

    m_g_base = (
        (genie_ev["region"] == REG_KIN_SR)
        & ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0)
        & (genie_ev["genie_class"] == 1)
        & (w_genie_nom > 0.0)
        & _delayed_support(genie_ev)
    )
    m_f_base = (
        np.isin(fluka_ev["region"], [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
        & _delayed_support(fluka_ev)
    )
    m_d_base = (
        np.isin(data_ev["region"], [REG_CR_LOWPZ, REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP])
        & _delayed_support(data_ev)
    )

    def _regime_mask(ev: dict[str, np.ndarray], regime: str) -> np.ndarray:
        n40 = ev["n_act_raw40"]
        dt_m = ev["dt_active_min"]
        if regime == "All_Delayed":
            return np.ones(len(dt_m), dtype=bool)
        if regime == "1Hit_Early":
            return (n40 == 1) & (dt_m > 1.5) & (dt_m <= 18.0)
        if regime == "1Hit_Late":
            return (n40 == 1) & (dt_m > 18.0) & (dt_m <= 95.0)
        if regime == "2Hit_Early":
            return (n40 == 2) & (dt_m > 1.5) & (dt_m <= 18.0)
        if regime == "2Hit_Late":
            return (n40 == 2) & (dt_m > 18.0) & (dt_m <= 95.0)
        raise ValueError(regime)

    # Determine ABCD-Safe subset using EXACT WEIGHTED dCorr(f, u0/u1) on CR-LowPz (H4)
    clean_feats = list(gate2["strict_clean_tier1"])
    rtrans_by_feat = {r["feature"]: r["R_trans_SR_CR"] for r in gate2["audit_rows"]}
    m_lpz_d = (data_ev["region"] == REG_CR_LOWPZ) & np.isfinite(data_ev["u0"]) & np.isfinite(data_ev["u1"])
    w_lpz_d = np.asarray(data_ev["vault_weight"][m_lpz_d], dtype=np.float64)
    abcd_safe_feats: list[str] = []
    feat_dcorr_u: dict[str, float] = {}
    for fn in clean_feats:
        rt = rtrans_by_feat.get(fn, 1.0)
        dc0 = compute_distance_correlation(
            data_ev[fn][m_lpz_d], data_ev["u0"][m_lpz_d], weights=w_lpz_d,
            max_n=2500, seed=seed, use_cupy=use_cupy,
        )
        dc1 = compute_distance_correlation(
            data_ev[fn][m_lpz_d], data_ev["u1"][m_lpz_d], weights=w_lpz_d,
            max_n=2500, seed=seed + 1, use_cupy=use_cupy,
        )
        dc_max = float(np.nanmax([dc0, dc1])) if (math.isfinite(dc0) or math.isfinite(dc1)) else 0.0
        feat_dcorr_u[fn] = dc_max
        rt_ok = (not math.isfinite(rt)) or (abs(rt - 1.0) <= 0.05)
        if fn in ("dt_active_min", "dt_active_max", "dt_comb_bs", "abs_dt10_bs", "dchi2_back_2x2", "rf_comb_dist_min", "pull_min"):
            abcd_safe_feats.append(fn)
        elif rt_ok and dc_max <= 0.10:
            abcd_safe_feats.append(fn)

    if len(abcd_safe_feats) < 5:
        abcd_safe_feats = list(clean_feats)

    def _extract_matrix(ev: dict[str, np.ndarray], mask: np.ndarray, feats: list[str]) -> np.ndarray:
        return np.column_stack([np.asarray(ev[f][mask], dtype=np.float32) for f in feats])

    cv_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    inter_rows: list[dict[str, Any]] = []
    stored_runs: dict[str, dict[str, Any]] = {}

    regimes = ["All_Delayed", "1Hit_Early", "1Hit_Late", "2Hit_Early", "2Hit_Late"]
    for model_tag in ("ModelA_MC", "ModelB_Data"):
        bkg_ev = fluka_ev if model_tag == "ModelA_MC" else data_ev
        m_b_root = m_f_base if model_tag == "ModelA_MC" else m_d_base

        for regime in regimes:
            ms = m_g_base & _regime_mask(genie_ev, regime)
            mb = m_b_root & _regime_mask(bkg_ev, regime)
            if np.count_nonzero(ms) < 60 or np.count_nonzero(mb) < 60:
                continue

            # Deterministic seed via crc32 (M2: never Python salted hash!)
            det_off = zlib.crc32(f"{model_tag}_{regime}".encode("utf-8")) % 100000
            rng_s = np.random.default_rng(seed + det_off)
            idx_s = np.flatnonzero(ms)
            idx_b = np.flatnonzero(mb)
            if len(idx_b) > 60000:
                idx_b = rng_s.choice(idx_b, size=60000, replace=False)

            ms_sub = np.zeros(len(ms), dtype=bool)
            ms_sub[idx_s] = True
            mb_sub = np.zeros(len(mb), dtype=bool)
            mb_sub[idx_b] = True

            gs = _genie_parent_groups(genie_ev, ms_sub)
            gb = np.asarray(bkg_ev["run"][mb_sub], dtype=np.int64)
            ws = w_genie_nom[ms_sub]
            wb = np.asarray(bkg_ev["vault_weight"][mb_sub], dtype=np.float64)

            variants = [
                ("Monotonic_Clean", clean_feats, True, regime in ("All_Delayed", "1Hit_Early", "1Hit_Late", "2Hit_Early")),
                ("Unconstrained_Clean", clean_feats, False, False),
                ("ABCD_Safe", abcd_safe_feats, True, False),
            ]
            if regime == "All_Delayed":
                variants.append(("Full_With_Width", TIER1_BDT_CANDIDATES, False, False))

            for vtag, flist, is_mono, want_shap in variants:
                Xs = _extract_matrix(genie_ev, ms_sub, flist)
                Xb = _extract_matrix(bkg_ev, mb_sub, flist)
                res = _run_nested_xgb_experiment(
                    Xs, ws, gs, Xb, wb, gb, flist,
                    xgb_device=xgb_device, seed=seed, monotonic=is_mono,
                    compute_shap=want_shap,
                    compute_interactions=(want_shap and regime == "All_Delayed"),
                    compute_perm=(want_shap and regime == "All_Delayed"),
                )
                key = f"{model_tag}__{regime}__{vtag}"
                stored_runs[key] = res
                cv_rows.append({
                    "model": model_tag, "regime": regime, "variant": vtag, "tier_set": "Tier1",
                    "n_features": len(flist), "n_sig": res["n_sig"], "n_bkg": res["n_bkg"],
                    "roc_auc": round(res["roc_auc"], 5) if math.isfinite(res["roc_auc"]) else np.nan,
                    "pr_auc": round(res["pr_auc"], 5) if math.isfinite(res["pr_auc"]) else np.nan,
                    "s_eff_rej99": round(res["s_eff_rej99"], 5) if math.isfinite(res["s_eff_rej99"]) else np.nan,
                    "s_eff_rej999": round(res["s_eff_rej999"], 5) if math.isfinite(res["s_eff_rej999"]) else np.nan,
                    "wall_s": round(res["wall_s"], 2),
                })

                if want_shap and "mean_abs_shap" in res:
                    for fn in flist:
                        shap_rows.append({
                            "model": model_tag, "regime": regime, "variant": vtag, "feature": fn,
                            "mean_abs_shap": round(res["mean_abs_shap"][fn], 6),
                            "gain": round(res["gain"][fn], 6),
                            "perm_imp": round(res["perm_imp"][fn], 6),
                        })
                if "shap_interactions" in res:
                    mat = res["shap_interactions"]
                    pairs: list[tuple[float, str, str]] = []
                    for i in range(len(flist)):
                        for j in range(i + 1, len(flist)):
                            pairs.append((float(mat[i, j] + mat[j, i]), flist[i], flist[j]))
                    pairs.sort(reverse=True)
                    for rank, (val, f1, f2) in enumerate(pairs[:20], start=1):
                        inter_rows.append({
                            "model": model_tag, "regime": regime, "rank": rank,
                            "feature_i": f1, "feature_j": f2, "mean_abs_interaction": round(val, 6),
                        })

    # Paired Tier-1 vs Tier-1+Tier-2 comparison on EXACT matched pilot overlap using STRICTLY Gate-2 clean_tier2! (C4)
    tier2_verdict_rows: list[dict[str, Any]] = []
    t2_clean_pool = [f for f in gate2["clean_tier2"] if f not in DATA_ONLY_BCID_TIER2_COLS and f in genie_ev]
    if t2_clean_pool and np.any(genie_ev["has_tier2"]):
        for model_tag in ("ModelA_MC", "ModelB_Data"):
            bkg_ev = fluka_ev if model_tag == "ModelA_MC" else data_ev
            m_b_root = m_f_base if model_tag == "ModelA_MC" else m_d_base
            for sub_reg in ("All_Delayed", "1Hit_Early", "2Hit_Early"):
                ms = m_g_base & genie_ev["has_tier2"] & _regime_mask(genie_ev, sub_reg)
                mb = m_b_root & bkg_ev["has_tier2"] & _regime_mask(bkg_ev, sub_reg)
                if np.count_nonzero(ms) < 50 or np.count_nonzero(mb) < 50:
                    continue
                # Enforce finite-rate parity in BOTH sig & bkg so missingness cannot leak class!
                t2_paired = []
                for tf in t2_clean_pool:
                    fs = float(np.mean(np.isfinite(genie_ev[tf][ms])))
                    fb = float(np.mean(np.isfinite(bkg_ev[tf][mb])))
                    if fs >= 0.20 and fb >= 0.20 and abs(fs - fb) <= 0.15:
                        t2_paired.append(tf)
                if not t2_paired:
                    continue

                gs = _genie_parent_groups(genie_ev, ms)
                gb = np.asarray(bkg_ev["run"][mb], dtype=np.int64)
                ws = w_genie_nom[ms]
                wb = np.asarray(bkg_ev["vault_weight"][mb], dtype=np.float64)

                r_t1 = _run_nested_xgb_experiment(
                    _extract_matrix(genie_ev, ms, clean_feats), ws, gs,
                    _extract_matrix(bkg_ev, mb, clean_feats), wb, gb,
                    clean_feats, xgb_device=xgb_device, seed=seed + 500, monotonic=True,
                )
                f_t12 = clean_feats + t2_paired
                r_t12 = _run_nested_xgb_experiment(
                    _extract_matrix(genie_ev, ms, f_t12), ws, gs,
                    _extract_matrix(bkg_ev, mb, f_t12), wb, gb,
                    f_t12, xgb_device=xgb_device, seed=seed + 500, monotonic=True,
                    compute_shap=(sub_reg == "All_Delayed"),
                )
                for tset, rr, nf in [("Tier1_PilotOverlap", r_t1, len(clean_feats)), ("Tier1+Tier2_Clean_PilotOverlap", r_t12, len(f_t12))]:
                    cv_rows.append({
                        "model": model_tag, "regime": sub_reg, "variant": "Paired_Pilot",
                        "tier_set": tset, "n_features": nf, "n_sig": rr["n_sig"], "n_bkg": rr["n_bkg"],
                        "roc_auc": round(rr["roc_auc"], 5), "pr_auc": round(rr["pr_auc"], 5),
                        "s_eff_rej99": round(rr["s_eff_rej99"], 5), "s_eff_rej999": round(rr["s_eff_rej999"], 5),
                        "wall_s": round(rr["wall_s"], 2),
                    })
                top_t2_shap = []
                if "mean_abs_shap" in r_t12:
                    top_t2_shap = sorted(
                        [(f, r_t12["mean_abs_shap"][f]) for f in t2_paired],
                        key=lambda kv: kv[1], reverse=True,
                    )[:5]
                tier2_verdict_rows.append({
                    "model": model_tag, "regime": sub_reg, "t2_features_used": t2_paired,
                    "n_sig_overlap": int(np.count_nonzero(ms)), "n_bkg_overlap": int(np.count_nonzero(mb)),
                    "roc_auc_t1": round(r_t1["roc_auc"], 5), "roc_auc_t12": round(r_t12["roc_auc"], 5),
                    "delta_roc_auc": round(r_t12["roc_auc"] - r_t1["roc_auc"], 5),
                    "pr_auc_t1": round(r_t1["pr_auc"], 5), "pr_auc_t12": round(r_t12["pr_auc"], 5),
                    "delta_pr_auc": round(r_t12["pr_auc"] - r_t1["pr_auc"], 5),
                    "delta_s_eff_rej99": round(r_t12["s_eff_rej99"] - r_t1["s_eff_rej99"], 5),
                    "delta_s_eff_rej999": round(r_t12["s_eff_rej999"] - r_t1["s_eff_rej999"], 5),
                    "top_t2_shap": [(f, round(v, 5)) for f, v in top_t2_shap],
                })
                stored_runs[f"T1vsT2__{model_tag}__{sub_reg}"] = {"t1": r_t1, "t12": r_t12}

    max_d_auc = max((r["delta_roc_auc"] for r in tier2_verdict_rows if math.isfinite(r["delta_roc_auc"])), default=0.0)
    max_d_s99 = max((r["delta_s_eff_rej99"] for r in tier2_verdict_rows if math.isfinite(r["delta_s_eff_rej99"])), default=0.0)
    vault_v2_verdict = (
        "GO_VAULT_V2_RECOMMENDED"
        if (max_d_auc >= 0.015 or max_d_s99 >= 0.03)
        else "NO_GO_TIER1_VAULT_SUFFICIENT"
    )
    print(
        f"[Gate 3 BDT+SHAP] Completed {len(cv_rows)} CV runs | Tier-2 clean paired max ΔAUC={max_d_auc:+.4f}, "
        f"max ΔS_eff@99%={max_d_s99:+.4f} -> {vault_v2_verdict}",
        flush=True,
    )
    return {
        "cv_rows": cv_rows, "shap_rows": shap_rows, "inter_rows": inter_rows,
        "stored_runs": stored_runs, "clean_feats": clean_feats,
        "abcd_safe_feats": abcd_safe_feats, "feat_dcorr_u": feat_dcorr_u,
        "tier2_verdict_rows": tier2_verdict_rows, "vault_v2_verdict": vault_v2_verdict,
    }


# ---------------------------------------------------------------------------
# 5. Gate 4 & 5 — No-RedQ WP Mask Evaluator, Multi-BCID B5, & Full B1..B5
# ---------------------------------------------------------------------------
def compute_unnotched_intervals(
    t_lo: float,
    t_hi: float,
    rf_notch_ns: float = 0.0,
) -> list[tuple[float, float]]:
    """Return sorted disjoint intervals inside (t_lo, t_hi) excluding |dt - k*T_BCID| <= rf_notch_ns (k=1..4)."""
    if t_hi <= t_lo:
        return []
    segs = [(float(t_lo), float(t_hi))]
    if rf_notch_ns <= 0.0:
        return segs
    for k in range(1, 5):
        n_lo = k * T_BCID_NS - rf_notch_ns
        n_hi = k * T_BCID_NS + rf_notch_ns
        nxt: list[tuple[float, float]] = []
        for a, b in segs:
            if b <= n_lo or a >= n_hi:
                nxt.append((a, b))
            else:
                if a < n_lo:
                    nxt.append((a, n_lo))
                if b > n_hi:
                    nxt.append((n_hi, b))
        segs = nxt
    return [(a, b) for a, b in segs if b - a > 1e-9]


def merge_interval_union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return sorted disjoint union of arbitrary (a, b) intervals."""
    valid = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a) + 1e-9)
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def periodic_b5_hits_from_v1_grid(
    h_2d: np.ndarray,
    dt_edges: np.ndarray,
    intervals: list[tuple[float, float]],
    q_col_end: int = 5,
) -> tuple[float, float]:
    """
    Exact periodic modulo-T_BCID (`24.950741 ns`) integration of `v1_acc_b5` histogram (`dt in [0, 25] ns`)
    over disjoint merged intervals `intervals` extending up to `100 ns`.
    Clamps each period `k` strictly to `[k*T_BCID, (k+1)*T_BCID)` so the 0.04926 ns excess of `25.0 > T_BCID`
    NEVER double-counts across period boundaries (H3)!
    """
    merged = merge_interval_union(intervals)
    if not merged:
        return 0.0, 0.0
    col_sum = np.sum(h_2d[:, :q_col_end], axis=1)
    n_bins = len(col_sum)
    bin_mult = np.zeros(n_bins, dtype=np.float64)
    total_width = sum(b - a for a, b in merged)

    for k in range(0, 5):
        base = k * T_BCID_NS
        per_hi = (k + 1) * T_BCID_NS
        for a, b in merged:
            if b <= base or a >= per_hi:
                continue
            for bi in range(n_bins):
                lo_b = base + dt_edges[bi]
                hi_b = min(base + dt_edges[bi + 1], per_hi)
                if hi_b <= lo_b:
                    continue
                ov = min(b, hi_b) - max(a, lo_b)
                if ov > 0.0:
                    bin_mult[bi] += ov / (dt_edges[bi + 1] - dt_edges[bi])

    return float(np.sum(col_sum * bin_mult)), float(total_width)


def eval_any_wp_mask(
    ev: dict[str, np.ndarray],
    wp: dict[str, Any],
    *,
    dt0_override: np.ndarray | None = None,
    dt1_override: np.ndarray | None = None,
    pull0_override: np.ndarray | None = None,
    pull1_override: np.ndarray | None = None,
    dchi2_override: np.ndarray | None = None,
    za_mode: str | None = None,
    down_chi2_max: float = 10.0,
    q2_shift: float = 0.0,
    wmax_shift: float = 0.0,
) -> dict[str, np.ndarray]:
    """Unified WP mask evaluator for Stage 222 `S0/S1/S2` WPs AND Stage 223 `NoRedQ` WPs."""
    eff_za = wp.get("za_mode", "era") if za_mode is None else za_mode
    if wp["strategy"] in ("S0", "S1", "S2"):
        wp_use = dict(wp)
        if wmax_shift != 0.0:
            wp_use["wmax"] = float(wp.get("wmax", 12.0)) + wmax_shift
        return t5.eval_wp_mask(
            ev, wp_use,
            dt0_override=dt0_override, dt1_override=dt1_override,
            pull0_override=pull0_override, pull1_override=pull1_override,
            dchi2_override=dchi2_override,
            za_mode=eff_za, down_chi2_max=down_chi2_max, q2_shift=q2_shift,
        )

    if eff_za == "era":
        eff_za = "raw40"
    elif eff_za == "era_p2":
        eff_za = "raw40_p2"
    elif eff_za == "era_m2":
        eff_za = "raw40_m2"

    act0, act1, n_act = t5._zone_a_mask(ev, mode=eff_za)
    s0 = n_act == 0

    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    dt0_bs = np.asarray(ev["dt0_bs"], dtype=np.float64)
    dt1_bs = np.asarray(ev["dt1_bs"], dtype=np.float64)
    if dt0_override is not None:
        dt0_bs = dt0_bs + (dt0 - np.asarray(ev["dt0"], dtype=np.float64))
    if dt1_override is not None:
        dt1_bs = dt1_bs + (dt1 - np.asarray(ev["dt1"], dtype=np.float64))
    abs_dt10_bs = np.abs(dt1_bs - dt0_bs)

    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_mip = np.asarray(ev["q_mip_vn0"], dtype=np.float64)
    q1_mip = np.asarray(ev["q_mip_vn1"], dtype=np.float64)
    w0 = np.asarray(ev["w0"], dtype=np.float64)
    w1 = np.asarray(ev["w1"], dtype=np.float64)
    flags = np.asarray(ev["flags"])

    wmin = float(wp.get("wmin", 1.5))
    wmax = float(wp.get("wmax", 15.0)) + float(wmax_shift)
    t0_max = float(wp.get("t0_down_max", 2.5))
    c2_max = float(wp.get("down_chi2_max", down_chi2_max))
    down_ok = t5._down_ok_mask(ev, t0_max=t0_max, c2_max=c2_max, require_station_guard=True)

    vn0_w_ok = np.isfinite(w0) & (w0 > wmin) & (w0 < wmax)
    vn1_w_ok = np.isfinite(w1) & (w1 > wmin) & (w1 < wmax)
    vn0_ok = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(q0_raw) & np.isfinite(dt0) & vn0_w_ok
    vn1_ok = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(q1_raw) & np.isfinite(dt1) & vn1_w_ok

    if wp.get("require_clean_status", False):
        st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
        st1 = np.asarray(ev["vn1_status"], dtype=np.int32)
        vn0_ok = vn0_ok & ((st0 & ~512) == 0)
        vn1_ok = vn1_ok & ((st1 & ~512) == 0)

    act_wave_ok = (~act0 | vn0_ok) & (~act1 | vn1_ok)

    aux_ok = np.ones(len(dt0), dtype=bool)
    max_extra = wp.get("max_down_extra_pulse", None)
    if max_extra is not None:
        aux_ok = aux_ok & (np.asarray(ev["n_down_extra_pulse_0p45"], dtype=np.float64) <= float(max_extra))

    shower_mask = np.zeros(len(dt0), dtype=bool)
    if wp.get("shower_strat", False):
        shower_mask = (
            (np.isfinite(ev["v1_q_mip"]) & (ev["v1_q_mip"] > float(wp.get("shower_v1_mip", 2.5))))
            | (np.isfinite(ev["v2_q_mip"]) & (ev["v2_q_mip"] > float(wp.get("shower_v2_mip", 2.5))))
            | (np.asarray(ev["long_tracks"]) >= int(wp.get("shower_long_tracks", 2)))
        )

    q_both_ok = np.isfinite(q0_raw) & np.isfinite(q1_raw)
    if wp.get("q_max_mip") is not None:
        qcap_m = float(wp["q_max_mip"]) + float(q2_shift) / 100.0
        q2_ok = q_both_ok & np.isfinite(q0_mip) & np.isfinite(q1_mip) & (np.maximum(q0_mip, q1_mip) < qcap_m)
    else:
        qcap_raw = float(wp.get("q2hit_max", 180.0)) + float(q2_shift)
        q2_ok = q_both_ok & (np.maximum(q0_raw, q1_raw) < qcap_raw)

    dt10_max = wp.get("dt10_bs_max", None)
    dt10_ok = np.ones(len(dt0), dtype=bool) if dt10_max is None else (np.isfinite(abs_dt10_bs) & (abs_dt10_bs < float(dt10_max)))

    t2_base = float(wp.get("t2", 3.5))
    t2_sh = float(wp.get("t2_shower", t2_base))
    t2_arr = np.where(shower_mask, t2_sh, t2_base)
    tmax_2h = float(wp.get("tmax_2h", wp.get("tmax", 18.0)))

    z2_early = (
        (n_act == 2) & down_ok & act_wave_ok & aux_ok & q2_ok & dt10_ok
        & (dt0 > t2_arr) & (dt0 < tmax_2h)
        & (dt1 > t2_arr) & (dt1 < tmax_2h)
    )

    z2_late = np.zeros(len(dt0), dtype=bool)
    if wp.get("allow_late_2hit", False):
        t2_late_hi = float(wp.get("tmax_2h_late", 95.0))
        notch_2h = float(wp.get("rf_notch_2h", 4.0))
        dt10_late = float(wp.get("dt10_bs_late_max", 2.2))
        qmin_late = float(wp.get("q_min_mip_late_max", 0.78))
        # Reuse precomputed rf_comb_dist0/1 when unshifted (exact k=1..4 parity; R2-M1!)
        if dt0_override is None and "rf_comb_dist0" in ev:
            rf0 = np.asarray(ev["rf_comb_dist0"], dtype=np.float64)
        else:
            rf0 = np.min(np.abs(dt0[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        if dt1_override is None and "rf_comb_dist1" in ev:
            rf1 = np.asarray(ev["rf_comb_dist1"], dtype=np.float64)
        else:
            rf1 = np.min(np.abs(dt1[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        z2_late = (
            (n_act == 2) & down_ok & act_wave_ok & aux_ok
            & (dt0 >= tmax_2h) & (dt0 < t2_late_hi) & (rf0 > notch_2h)
            & (dt1 >= tmax_2h) & (dt1 < t2_late_hi) & (rf1 > notch_2h)
            & np.isfinite(abs_dt10_bs) & (abs_dt10_bs < dt10_late)
            & np.isfinite(q0_mip) & np.isfinite(q1_mip) & (np.minimum(q0_mip, q1_mip) < qmin_late)
        )

    z2 = (z2_early | z2_late) if bool(wp.get("allow_2hit", True)) else np.zeros(len(dt0), dtype=bool)

    t1_base = float(wp.get("t1", 4.0))
    t1_sh = float(wp.get("t1_shower", t1_base))
    t1_arr = np.where(shower_mask, t1_sh, t1_base)
    tmax_1h = float(wp.get("tmax_1h", wp.get("tmax", 18.0)))
    notch_1h = float(wp.get("rf_notch_1h", 0.0))

    if bool(wp.get("allow_1hit", True)):
        if notch_1h > 0.0:
            if dt0_override is None and "rf_comb_dist0" in ev:
                rf0_1 = np.asarray(ev["rf_comb_dist0"], dtype=np.float64)
            else:
                rf0_1 = np.min(np.abs(dt0[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
            if dt1_override is None and "rf_comb_dist1" in ev:
                rf1_1 = np.asarray(ev["rf_comb_dist1"], dtype=np.float64)
            else:
                rf1_1 = np.min(np.abs(dt1[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
            n0_ok, n1_ok = (rf0_1 > notch_1h), (rf1_1 > notch_1h)
        else:
            n0_ok = np.ones(len(dt0), dtype=bool)
            n1_ok = np.ones(len(dt1), dtype=bool)

        z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & aux_ok & (dt0 > t1_arr) & (dt0 < tmax_1h) & n0_ok
        z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & aux_ok & (dt1 > t1_arr) & (dt1 < tmax_1h) & n1_ok
    else:
        z10 = np.zeros(len(dt0), dtype=bool)
        z11 = np.zeros(len(dt0), dtype=bool)

    zb = z2 | z10 | z11
    return {
        "s0": s0, "zb": zb, "z2": z2, "z10": z10, "z11": z11,
        "pass": s0 | zb, "n_act": n_act, "shower_mask": shower_mask,
    }


class NoRedQBackgroundEngine:
    """
    Extended Run-3 B1..B5 Background Engine:
      - Delegates Stage 222 `S0/S1/S2` directly to `t5.BackgroundEngine` (bit-for-bit parity!).
      - For Stage 223 `NoRedQ` WPs:
        * Exact unprescaled `raw40` ABCD grids on `<= 25 ns` + exact unprescaled event-level `V4`
          RF-notched single-layer tails above `25 ns` (H2: zero 5-ns bin-snapping RF harmonic bleed!).
        * Exact `q_idx_end` using true max era `Q_MIP` (H2: zero `min(180, ...)` under-count!).
        * Exact Stratified ABCD (`MIP` vs `Shower`) with full `|u_other|<1` Region B/C orthogonality
          and stratum-weighted `T_SR/CR` propagation into `B3` (H1).
        * Exact Multi-BCID `B5` over merged union of ALL active 1-hit + 2-hit (early + late) un-notched
          intervals with `T_BCID` boundary clamping + exact inclusive full-window `V1 q40` & `V3 NonColl`
          cross-check (H3).
    """

    def __init__(
        self,
        data_agg: dict[str, Any],
        fluka_agg: dict[str, Any],
        genie_ev: dict[str, np.ndarray],
        w_genie_nom: np.ndarray,
        mip_scales: dict[str, dict[str, float]],
    ):
        self.t5_eng = t5.BackgroundEngine(data_agg, fluka_agg, genie_ev, w_genie_nom)
        self.data_agg = data_agg
        self.data_ev = data_agg["events"]
        self.genie_ev = genie_ev
        self.genie_w = np.asarray(w_genie_nom, dtype=np.float64)
        self.mip_scales = mip_scales
        self.max_data_q_mip_vn = max(
            max(sc["vn0"], sc["vn1"]) for k, sc in mip_scales.items() if k.startswith("data_")
        )

        # Harmonize Stage-222 S0/S1/S2 `sr_1hit{0,1}_tot` on `self.t5_eng` with ConsumerT4T5T6.cxx:L1559
        # (which required both VN0 & VN1 valid and dt<=1.5 even on the inactive <30 pC layer), while
        # retaining the strictly more conservative true unblinded counts on all Stage-223 NoRedQ WPs!
        dev = self.data_ev
        fl_d = np.asarray(dev["flags"])
        m_sr = dev["region"] == REG_KIN_SR
        a0_e = (fl_d & FLAG_VN0_ACT_ERA) != 0
        a1_e = (fl_d & FLAG_VN1_ACT_ERA) != 0
        v0_e = (fl_d & FLAG_VN0_VALID) != 0
        v1_e = (fl_d & FLAG_VN1_VALID) != 0
        dok_e = (fl_d & FLAG_DOWN_OK) != 0
        d0_e = np.asarray(dev["dt0"], dtype=np.float64)
        d1_e = np.asarray(dev["dt1"], dtype=np.float64)
        wd_e = np.asarray(dev["vault_weight"], dtype=np.float64)
        t5_l1559_ok = v0_e & v1_e & np.isfinite(d0_e) & np.isfinite(d1_e) & (d0_e <= 1.5) & (d1_e <= 1.5)
        sr0_t5 = float(np.sum(wd_e[m_sr & a0_e & (~a1_e) & dok_e & (np.abs(d0_e) <= 1.0) & t5_l1559_ok]))
        sr1_t5 = float(np.sum(wd_e[m_sr & (~a0_e) & a1_e & dok_e & (np.abs(d1_e) <= 1.0) & t5_l1559_ok]))
        self.sr_1hit_parity_audit = {
            "extractor_era_unblinded": [float(self.t5_eng.sr_1hit0_tot), float(self.t5_eng.sr_1hit1_tot)],
            "consumer_t5_l1559_parity": [sr0_t5, sr1_t5],
            "extractor_raw40_used_for_noredq": [
                float(sum(d.get("n_sr_1hit0_raw40", 0.0) for d in data_agg["per_agg"].values())),
                float(sum(d.get("n_sr_1hit1_raw40", 0.0) for d in data_agg["per_agg"].values())),
            ],
        }
        self.t5_eng.sr_1hit0_tot = sr0_t5
        self.t5_eng.sr_1hit1_tot = sr1_t5

        self.t_edges_ext = np.asarray(
            data_agg["edges"].get("h_raw40_tail_geom_u0_pos_w12p0", data_agg["edges"]["h_tail_geom_u0_pos_w12p0"])[2],
            dtype=np.float64,
        )
        self.t_edges_b5 = np.asarray(data_agg["edges"]["h_acc_b1_vn0_w12p0"][0], dtype=np.float64)
        self.data_pers = data_agg["per_agg"]
        self.sr_za_raw40_tot = sum(d.get("n_sr_zonea_raw40", 0.0) for d in self.data_pers.values())
        self.sr_1hit0_raw40_tot = sum(d.get("n_sr_1hit0_raw40", 0.0) for d in self.data_pers.values())
        self.sr_1hit1_raw40_tot = sum(d.get("n_sr_1hit1_raw40", 0.0) for d in self.data_pers.values())
        self.acc_vn_q40_tot = sum(
            d.get("n_acc_vn0_q40", 0.0) + d.get("n_acc_vn1_q40", 0.0) for d in self.data_pers.values()
        )
        self.acc_denom_noncoll = sum(d.get("n_acc_denom_noncoll", 0.0) for d in self.data_pers.values())
        self.acc_denom_b1 = self.t5_eng.acc_denom_b1
        self.acc_denom_eu = self.t5_eng.acc_denom_eu

        m_gsr_r40 = (genie_ev["region"] == REG_KIN_SR) & ((genie_ev["flags"] & FLAG_ZONEA_RAW) != 0) & (self.genie_w > 0)
        self.genie_sr_za_raw40 = float(np.sum(self.genie_w[m_gsr_r40]))
        self.genie_sr_za_raw40_err = math.hypot(
            math.sqrt(float(np.sum(self.genie_w[m_gsr_r40] ** 2))) if np.any(m_gsr_r40) else 0.0,
            0.05 * self.genie_sr_za_raw40,
        )

    def _pick_wcap_name(self, wmax: float) -> str:
        for wv, wn in W_CAPS_ORDER:
            if wmax <= wv + 1e-6:
                return wn
        return "w19p5"

    def _integrate_fine_upto25(self, h3d: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
        """Integrate 3D histogram strictly over [t_lo, min(t_hi, 25.0)] on the exact fine grid."""
        hi_c = min(float(t_hi), 25.0)
        if hi_c <= t_lo:
            return np.zeros(h3d.shape[:2], dtype=np.float64)
        i_lo = int(np.searchsorted(self.t_edges_ext, t_lo, side="right")) - 1
        i_hi = int(np.searchsorted(self.t_edges_ext, hi_c, side="left"))
        i_lo = max(0, min(len(self.t_edges_ext) - 2, i_lo))
        i_hi = max(i_lo + 1, min(len(self.t_edges_ext) - 1, i_hi))
        return np.sum(h3d[:, :, i_lo:i_hi], axis=2)

    def _event_level_late_2hit_tails(
        self,
        wp: dict[str, Any],
        per_id: int,
        r_edges: np.ndarray,
        q_edges: np.ndarray,
        q_idx_end: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Exact unprescaled (`w=1` in V4 Tier-4A) CR-Geom single-layer late `u0/u1` tails above `tmax_2h`
        with exact RF comb notch `rf_comb_dist > notch_2h` and WP non-time cuts (H2!).
        """
        t0_mat = np.zeros((5, q_idx_end), dtype=np.float64)
        t1_mat = np.zeros((5, q_idx_end), dtype=np.float64)
        if not wp.get("allow_late_2hit", False):
            return t0_mat, t1_mat
        t_lo = float(wp.get("tmax_2h", 19.5))
        t_hi = float(wp.get("tmax_2h_late", 95.0))
        notch = float(wp.get("rf_notch_2h", 4.0))
        wmin, wmax = float(wp.get("wmin", 1.5)), float(wp.get("wmax", 15.0))
        ev = self.data_ev
        fl = np.asarray(ev["flags"])
        base = (
            self.t5_eng.m_d_geom
            & (ev["period_id"] == per_id)
            & ((fl & FLAG_DOWN_OK) != 0)
            & ((fl & FLAG_DOWN_A_VALID) != 0)
            & ((fl & FLAG_DOWN_B_VALID) != 0)
            & ((fl & FLAG_VN0_VALID) != 0)
            & ((fl & FLAG_VN1_VALID) != 0)
            & (ev["n_act_raw40"] == 2)
            & np.isfinite(ev["w0"]) & (ev["w0"] > wmin) & (ev["w0"] < wmax)
            & np.isfinite(ev["w1"]) & (ev["w1"] > wmin) & (ev["w1"] < wmax)
            & np.isfinite(ev["u0"]) & np.isfinite(ev["u1"])
        )
        if wp.get("require_clean_status", False):
            base &= ((ev["vn0_status"] & ~512) == 0) & ((ev["vn1_status"] & ~512) == 0)
        if wp.get("max_down_extra_pulse") is not None:
            base &= (ev["n_down_extra_pulse_0p45"] <= float(wp["max_down_extra_pulse"]))
        idx_b = np.flatnonzero(base)
        if len(idx_b) == 0:
            return t0_mat, t1_mat

        # Slice BEFORE computing (M, 4) RF comb distance to avoid full-array broadcasts inside Optuna (R2-M1!)
        u0 = np.asarray(ev["u0"][idx_b], dtype=np.float64)
        u1 = np.asarray(ev["u1"][idx_b], dtype=np.float64)
        rf0 = np.min(np.abs(u0[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        rf1 = np.min(np.abs(u1[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        m_b = (u0 >= t_lo) & (u0 < t_hi) & (rf0 > notch) & (np.abs(u1) < 1.0)
        m_c = (u1 >= t_lo) & (u1 < t_hi) & (rf1 > notch) & (np.abs(u0) < 1.0)

        r_sub = ev["r_vn"][idx_b]
        qmax = np.maximum(ev["q0_raw"][idx_b], ev["q1_raw"][idx_b])
        wd = np.asarray(ev["vault_weight"][idx_b], dtype=np.float64)
        for m_sel, out_m in [(m_b, t0_mat), (m_c, t1_mat)]:
            if not np.any(m_sel):
                continue
            ir = np.digitize(r_sub[m_sel], r_edges) - 1
            iq = np.digitize(qmax[m_sel], q_edges) - 1
            ok = (ir >= 0) & (ir < 5) & (iq >= 0) & (iq < q_idx_end)
            if np.any(ok):
                np.add.at(out_m, (ir[ok], iq[ok]), wd[m_sel][ok])
        return t0_mat, t1_mat

    def build_wp_counts_kwargs(
        self,
        wp: dict[str, Any],
        run_zero_genie: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if wp["strategy"] in ("S0", "S1", "S2"):
            kw, meta = self.t5_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=run_zero_genie)
            meta["b5_crosscheck"] = {
                "wp": wp["name"],
                "periodic_b1_hits": float(kw.get("n_acc_hits_beam1", 0.0)),
                "periodic_eu_hits": float(kw.get("n_acc_hits_emp_unp", 0.0)),
                "unnotched_width_ns": float(wp.get("tmax", 16.0) - wp.get("t1", wp.get("t2", 4.0))) if wp["strategy"] != "S0" else 0.0,
                "v1_q40_fullwindow_hits": float(self.acc_vn_q40_tot),
                "v1_q40_fullwindow_rate": float(self.acc_vn_q40_tot / max(self.acc_denom_noncoll, 1.0)),
                "v3_nc_direct_sr_zb": float(meta.get("n_nc_b1_zb", 0.0)),
            }
            return kw, meta

        wn = self._pick_wcap_name(float(wp.get("wmax", 15.0)))
        # Exact conservative q_idx_end using true max era Q_MIP (H2: NO min(180, ...)!)
        if wp.get("q_max_mip") is not None:
            qcap_raw = float(wp["q_max_mip"]) * self.max_data_q_mip_vn
        else:
            qcap_raw = float(wp.get("q2hit_max", 180.0))
        q_idx_end = 5
        for qv, qn in [(130.0, 2), (150.0, 3), (180.0, 4)]:
            if qcap_raw <= qv + 1e-6:
                q_idx_end = qn
                break

        allow_2h = bool(wp.get("allow_2hit", True))
        allow_1h = bool(wp.get("allow_1hit", True))

        # 1. B1 Strata
        b1_strata: list[tbl_frozen.B1StratumInput] = []
        t2_lo = float(wp.get("t2", 3.5))
        t2_eff_c = min(t2_lo, float(wp.get("t2_shower", t2_lo)))
        tmax_2h = float(wp.get("tmax_2h", wp.get("tmax", 18.0)))
        c_t0, c_t0_err = self.t5_eng._c_t0_for(t2_eff_c)
        b1_c_t0 = c_t0
        b1_sig_ln_ct0 = c_t0_err / max(c_t0, 1e-6)

        dm = eval_any_wp_mask(self.data_ev, wp)
        gm = eval_any_wp_mask(self.genie_ev, wp)
        m_d_geom = self.t5_eng.m_d_geom
        m_g_geom = self.t5_eng.m_g_geom
        wd = np.asarray(self.data_ev["vault_weight"], dtype=np.float64)

        if allow_2h:
            if wp.get("shower_strat", False):
                # H1: Exact Stratified ABCD (MIP vs Shower) with full Region D / B / C orthogonality!
                sh_d = dm["shower_mask"]
                fl_d = np.asarray(self.data_ev["flags"])
                wmin, wmax = float(wp.get("wmin", 1.5)), float(wp.get("wmax", 15.0))
                q0m, q1m = np.asarray(self.data_ev["q_mip_vn0"], dtype=np.float64), np.asarray(self.data_ev["q_mip_vn1"], dtype=np.float64)
                base_2h = (
                    ((fl_d & FLAG_DOWN_OK) != 0)
                    & ((fl_d & FLAG_DOWN_A_VALID) != 0)
                    & ((fl_d & FLAG_DOWN_B_VALID) != 0)
                    & ((fl_d & FLAG_VN0_VALID) != 0)
                    & ((fl_d & FLAG_VN1_VALID) != 0)
                    & (self.data_ev["n_act_raw40"] == 2)
                    & np.isfinite(self.data_ev["w0"]) & (self.data_ev["w0"] > wmin) & (self.data_ev["w0"] < wmax)
                    & np.isfinite(self.data_ev["w1"]) & (self.data_ev["w1"] > wmin) & (self.data_ev["w1"] < wmax)
                    & np.isfinite(self.data_ev["u0"]) & np.isfinite(self.data_ev["u1"])
                )
                if wp.get("q_max_mip") is not None:
                    base_2h &= np.isfinite(q0m) & np.isfinite(q1m) & (np.maximum(q0m, q1m) < float(wp["q_max_mip"]))
                if wp.get("require_clean_status", False):
                    base_2h &= ((self.data_ev["vn0_status"] & ~512) == 0) & ((self.data_ev["vn1_status"] & ~512) == 0)

                p_u = base_2h & (np.abs(self.data_ev["u0"]) < 1.0) & (np.abs(self.data_ev["u1"]) < 1.0)
                m_sr_p = (self.data_ev["region"] == REG_KIN_SR) & p_u
                m_cr_p = m_d_geom & p_u
                sr_unp_tot = sum(float(np.sum(hm[f"h_raw40_den_sr_u_{wn}"][:5, :q_idx_end])) for hm in self.data_agg["hists"].values() if f"h_raw40_den_sr_u_{wn}" in hm)
                cr_unp_tot = sum(float(np.sum(hm[f"h_raw40_den_geom_u_{wn}"][:5, :q_idx_end])) for hm in self.data_agg["hists"].values() if f"h_raw40_den_geom_u_{wn}" in hm)
                sr_w_sum = max(float(np.sum(wd[m_sr_p])), 1.0)
                cr_w_sum = max(float(np.sum(wd[m_cr_p])), 1.0)
                for z_lbl, z_m, t_cut in [("MIP", ~sh_d, t2_lo), ("Shower", sh_d, float(wp.get("t2_shower", t2_lo)))]:
                    f_sr_z = float(np.sum(wd[m_sr_p & z_m])) / sr_w_sum
                    f_cr_z = float(np.sum(wd[m_cr_p & z_m])) / cr_w_sum
                    n_sr_z = sr_unp_tot * f_sr_z if sr_unp_tot > 0 else float(np.sum(wd[m_sr_p & z_m]))
                    n_cr_z = cr_unp_tot * f_cr_z if cr_unp_tot > 0 else float(np.sum(wd[m_cr_p & z_m]))
                    # Strict Region B (|u1|<1) and Region C (|u0|<1) orthogonality!
                    m_cr_z = m_d_geom & base_2h & z_m
                    t0_z = float(np.sum(wd[m_cr_z & (self.data_ev["u0"] > t_cut) & (self.data_ev["u0"] < tmax_2h) & (np.abs(self.data_ev["u1"]) < 1.0)]))
                    t1_z = float(np.sum(wd[m_cr_z & (self.data_ev["u1"] > t_cut) & (self.data_ev["u1"] < tmax_2h) & (np.abs(self.data_ev["u0"]) < 1.0)]))
                    b1_strata.append(tbl_frozen.B1StratumInput(
                        label=f"strat_{z_lbl}",
                        n_sr_prompt=max(n_sr_z, 0.0),
                        n_cr_prompt=max(n_cr_z, 1.0),
                        n_cr_tail0=t0_z,
                        n_cr_tail1=t1_z,
                    ))
            else:
                r_edges = np.asarray(self.data_agg["edges"][f"h_raw40_den_sr_u_{wn}"][0], dtype=np.float64)
                q_edges = np.asarray(self.data_agg["edges"][f"h_raw40_den_sr_u_{wn}"][1], dtype=np.float64)
                name_to_pid = {v: k for k, v in PERIOD_ID_TO_NAME.items()}
                for per, hm in self.data_agg["hists"].items():
                    if f"h_raw40_den_sr_u_{wn}" not in hm:
                        continue
                    den_sr = hm[f"h_raw40_den_sr_u_{wn}"][:5, :q_idx_end]
                    den_cr = hm[f"h_raw40_den_geom_u_{wn}"][:5, :q_idx_end]
                    t0 = self._integrate_fine_upto25(hm[f"h_raw40_tail_geom_u0_pos_{wn}"][:5, :q_idx_end, :], t2_lo, tmax_2h)
                    t1 = self._integrate_fine_upto25(hm[f"h_raw40_tail_geom_u1_pos_{wn}"][:5, :q_idx_end, :], t2_lo, tmax_2h)
                    if wp.get("allow_late_2hit", False) and per in name_to_pid:
                        t0_l, t1_l = self._event_level_late_2hit_tails(wp, name_to_pid[per], r_edges, q_edges, q_idx_end)
                        t0 = t0 + t0_l
                        t1 = t1 + t1_l
                    for ir in range(den_sr.shape[0]):
                        for iq in range(den_sr.shape[1]):
                            b1_strata.append(tbl_frozen.B1StratumInput(
                                label=f"{per}_r{ir}_q{iq}",
                                n_sr_prompt=float(den_sr[ir, iq]),
                                n_cr_prompt=float(den_cr[ir, iq]),
                                n_cr_tail0=float(t0[ir, iq]),
                                n_cr_tail1=float(t1[ir, iq]),
                            ))

        # 2. Mutually exclusive event-level evaluation on Data & GENIE CR-Geom, CR-EdgeVN, NonColl
        m_d_2h = m_d_geom & dm["z2"]
        m_d_1h0 = m_d_geom & dm["z10"]
        m_d_1h1 = m_d_geom & dm["z11"]
        n_cr_2h = float(np.sum(wd[m_d_2h]))
        n_cr_1h0 = float(np.sum(wd[m_d_1h0]))
        n_cr_1h1 = float(np.sum(wd[m_d_1h1]))
        n_cr_1h = n_cr_1h0 + n_cr_1h1

        m_g_2h = m_g_geom & gm["z2"]
        m_g_1h0 = m_g_geom & gm["z10"]
        m_g_1h1 = m_g_geom & gm["z11"]
        m_g_1h = m_g_1h0 | m_g_1h1
        g_cr_2h = float(np.sum(self.genie_w[m_g_2h]))
        g_cr_2h_sumw2 = float(np.sum(self.genie_w[m_g_2h] ** 2)) if np.any(m_g_2h) else 0.0
        g_cr_1h0 = float(np.sum(self.genie_w[m_g_1h0]))
        g_cr_1h1 = float(np.sum(self.genie_w[m_g_1h1]))
        g_cr_1h = g_cr_1h0 + g_cr_1h1
        g_cr_1h_sumw2 = float(np.sum(self.genie_w[m_g_1h] ** 2)) if np.any(m_g_1h) else 0.0

        m_cr_1h_all = m_d_geom & (dm["n_act"] == 1)
        n_cr_1h_all = max(1.0, float(np.sum(wd[m_cr_1h_all])))
        act0_r40 = np.isfinite(self.data_ev["q0_raw"]) & (self.data_ev["q0_raw"] >= 40.0)
        n_cr_1h0_prompt = float(np.sum(wd[m_cr_1h_all & act0_r40]))
        n_cr_1h1_prompt = max(0.0, n_cr_1h_all - n_cr_1h0_prompt)
        n_tail0_single = max(0.0, n_cr_1h0 - g_cr_1h0)
        n_tail1_single = max(0.0, n_cr_1h1 - g_cr_1h1)

        # Transfer ratio T_SR/CR + auxiliary / stratum-specific R_trans propagation (H1!)
        sr_p_tot = sum(float(np.sum(hm[f"h_raw40_den_sr_u_{wn}"][:5, :5])) for hm in self.data_agg["hists"].values() if f"h_raw40_den_sr_u_{wn}" in hm)
        cr_p_tot = sum(float(np.sum(hm[f"h_raw40_den_geom_u_{wn}"][:5, :5])) for hm in self.data_agg["hists"].values() if f"h_raw40_den_geom_u_{wn}" in hm)
        if sr_p_tot <= 0.0 or cr_p_tot <= 0.0:
            sr_p_tot = self.t5_eng.sr_prompt_tot
            cr_p_tot = self.t5_eng.geom_prompt_tot
        t_sr_cr = sr_p_tot / max(cr_p_tot, 1.0)
        sig_ln_t = math.hypot(1.0 / math.sqrt(max(sr_p_tot, 1.0)), 1.0 / math.sqrt(max(cr_p_tot, 1.0)))

        fl_p = np.asarray(self.data_ev["flags"])
        p_ok = ((fl_p & FLAG_DOWN_OK) != 0) & np.isfinite(self.data_ev["dt0"]) & (np.abs(self.data_ev["dt0"]) < 1.5) & np.isfinite(self.data_ev["dt1"]) & (np.abs(self.data_ev["dt1"]) < 1.5)
        m_sr_a = (self.data_ev["region"] == REG_KIN_SR) & p_ok
        m_cr_a = m_d_geom & p_ok
        if wp.get("max_down_extra_pulse") is not None:
            aux_p = self.data_ev["n_down_extra_pulse_0p45"] <= float(wp["max_down_extra_pulse"])
            e_sr_a = float(np.sum(wd[m_sr_a & aux_p]) / max(np.sum(wd[m_sr_a]), 1e-12))
            e_cr_a = float(np.sum(wd[m_cr_a & aux_p]) / max(np.sum(wd[m_cr_a]), 1e-12))
            if e_cr_a > 1e-6 and e_sr_a > 1e-6:
                r_tr_aux = e_sr_a / e_cr_a
                t_sr_cr *= r_tr_aux
                if abs(r_tr_aux - 1.0) > 0.05:
                    sig_ln_t = math.hypot(sig_ln_t, abs(math.log(r_tr_aux)))
        if wp.get("shower_strat", False):
            # Exact MIP vs Shower stratum-specific transfer ratio propagation into B3!
            sh_d = dm["shower_mask"]
            f_sr_sh = float(np.sum(wd[m_sr_a & sh_d]) / max(np.sum(wd[m_sr_a]), 1e-12))
            f_cr_sh = float(np.sum(wd[m_cr_a & sh_d]) / max(np.sum(wd[m_cr_a]), 1e-12))
            r_sh = (f_sr_sh / f_cr_sh) if (f_cr_sh > 1e-6 and f_sr_sh > 1e-6) else 1.0
            r_mip = ((1.0 - f_sr_sh) / (1.0 - f_cr_sh)) if (f_cr_sh < 1.0 - 1e-6) else 1.0
            n_cr_tot_obs = n_cr_2h + n_cr_1h
            w_sh_obs = float(np.sum(wd[(m_d_2h | m_d_1h0 | m_d_1h1) & sh_d])) / n_cr_tot_obs if n_cr_tot_obs > 0 else 0.5
            r_eff = (1.0 - w_sh_obs) * r_mip + w_sh_obs * r_sh
            t_sr_cr *= r_eff
            sig_ln_t = math.hypot(sig_ln_t, abs(math.log(max(r_sh, 1e-3) / max(r_mip, 1e-3))) * 0.5)

        # B4 (Grazing / Edge-VetoNu)
        n_edge_pass = float(np.sum(wd[self.t5_eng.m_d_edge & dm["zb"]]))
        m_g_edge = (self.genie_ev["region"] == REG_CR_EDGE_VN) & gm["zb"] & (self.genie_w > 0)
        g_edge_pass = float(np.sum(self.genie_w[m_g_edge]))
        g_edge_sumw2 = float(np.sum(self.genie_w[m_g_edge] ** 2)) if np.any(m_g_edge) else 0.0

        # B5: EXACT merged UNION of ALL active 1-hit + 2-hit (early + late) un-notched intervals (H3!)
        b5_raw_intervals: list[tuple[float, float]] = []
        if allow_1h:
            t1_min = min(float(wp.get("t1", 4.0)), float(wp.get("t1_shower", wp.get("t1", 4.0))))
            b5_raw_intervals.extend(compute_unnotched_intervals(t1_min, float(wp.get("tmax_1h", wp.get("tmax", 18.0))), float(wp.get("rf_notch_1h", 0.0))))
        if allow_2h:
            b5_raw_intervals.extend(compute_unnotched_intervals(t2_eff_c, tmax_2h, 0.0))
            if wp.get("allow_late_2hit", False):
                b5_raw_intervals.extend(compute_unnotched_intervals(tmax_2h, float(wp.get("tmax_2h_late", 95.0)), float(wp.get("rf_notch_2h", 4.0))))
        b5_intervals = merge_interval_union(b5_raw_intervals)

        acc_b1_hits = 0.0
        acc_eu_hits = 0.0
        unnotched_w = 0.0
        for hm in self.data_agg["hists"].values():
            if f"h_acc_b1_vn0_{wn}" not in hm:
                continue
            h0_b1, uw = periodic_b5_hits_from_v1_grid(hm[f"h_acc_b1_vn0_{wn}"], self.t_edges_b5, b5_intervals)
            h1_b1, _ = periodic_b5_hits_from_v1_grid(hm[f"h_acc_b1_vn1_{wn}"], self.t_edges_b5, b5_intervals)
            h0_eu, _ = periodic_b5_hits_from_v1_grid(hm[f"h_acc_eu_vn0_{wn}"], self.t_edges_b5, b5_intervals)
            h1_eu, _ = periodic_b5_hits_from_v1_grid(hm[f"h_acc_eu_vn1_{wn}"], self.t_edges_b5, b5_intervals)
            acc_b1_hits += h0_b1 + h1_b1
            acc_eu_hits += h0_eu + h1_eu
            unnotched_w = uw

        n_nc_b1_zb = int(np.count_nonzero(self.t5_eng.m_d_ncb1 & dm["zb"]))

        kw = {
            "allow_2hit": allow_2h, "allow_1hit": allow_1h,
            "b1_strata": b1_strata, "b1_c_t0": b1_c_t0, "b1_sigma_ln_c_t0": b1_sig_ln_ct0,
            "n_sr_1hit_prompt_0": self.sr_1hit0_raw40_tot, "n_sr_1hit_prompt_1": self.sr_1hit1_raw40_tot,
            "n_cr_1hit_prompt_0": n_cr_1h0_prompt, "n_cr_1hit_prompt_1": n_cr_1h1_prompt,
            "n_tail0_single": n_tail0_single, "n_tail1_single": n_tail1_single, "n_tail_denom": n_cr_1h_all,
            "n_cr_obs_2h": n_cr_2h, "mu_cr_genie_2h": g_cr_2h, "mu_cr_genie_2h_sumw2": g_cr_2h_sumw2,
            "n_cr_obs_1h": n_cr_1h, "mu_cr_genie_1h": g_cr_1h, "mu_cr_genie_1h_sumw2": g_cr_1h_sumw2,
            "transfer_sr_cr": t_sr_cr, "sigma_ln_transfer": sig_ln_t,
            "n_edge_obs": n_edge_pass, "mu_edge_genie": g_edge_pass, "mu_edge_genie_sumw2": g_edge_sumw2,
            "n_edge_denom": max(self.t5_eng.edge_vn_tot, 1.0), "grazing_sr_za_bound": 25.0,
            "n_sr_za_obs": self.sr_za_raw40_tot, "mu_sr_za_genie": self.genie_sr_za_raw40,
            "mu_sr_za_genie_sumw2": self.genie_sr_za_raw40_err ** 2,
            "n_acc_hits_beam1": acc_b1_hits, "n_acc_denom_beam1": max(self.acc_denom_b1, 1.0),
            "n_acc_hits_emp_unp": acc_eu_hits, "n_acc_denom_emp_unp": max(self.acc_denom_eu, 1.0),
            "n_nc_direct_sr_zb": float(n_nc_b1_zb), "run_zero_genie": run_zero_genie,
        }
        meta = {
            "is_s0": 0.0, "n_cr_2h": n_cr_2h, "n_cr_1h": n_cr_1h,
            "g_cr_2h": g_cr_2h, "g_cr_1h": g_cr_1h, "n_nc_b1_zb": float(n_nc_b1_zb),
            "b5_crosscheck": {
                "wp": wp["name"],
                "periodic_b1_hits": acc_b1_hits,
                "periodic_eu_hits": acc_eu_hits,
                "unnotched_width_ns": unnotched_w,
                "n_bcid_equiv": unnotched_w / T_BCID_NS,
                "v1_q40_fullwindow_hits": float(self.acc_vn_q40_tot),
                "v1_q40_fullwindow_rate": float(self.acc_vn_q40_tot / max(self.acc_denom_noncoll, 1.0)),
                "v3_nc_direct_sr_zb": float(n_nc_b1_zb),
                "acc_denom_beam1": float(self.acc_denom_b1),
                "acc_denom_emp_unp": float(self.acc_denom_eu),
            },
        }
        return kw, meta

    def evaluate(
        self,
        wp: dict[str, Any],
        *,
        backend: str = "auto",
        device: str = "cpu",
        run_zero_genie: bool = True,
    ) -> dict[str, Any]:
        kw, meta = self.build_wp_counts_kwargs(wp, run_zero_genie=run_zero_genie)
        res = tbl_fast.evaluate_wp_batch_from_counts_fast(
            [kw], run_zero_genie=run_zero_genie, backend=backend, device=device
        )[0]
        fin = t5.BackgroundEngine.finalize_eval_result(res, meta)
        fin["b5_crosscheck"] = meta.get("b5_crosscheck", {})
        return fin


def evaluate_abcd_and_closure(
    data_ev: dict[str, np.ndarray],
    wp: dict[str, Any],
    *,
    use_cupy: bool,
    seed: int,
) -> dict[str, float]:
    """
    Compute WP-specific closure diagnostics with EXACT weighting on CR-LowPz & complete WP non-time
    cuts on NegMirror (H4!):
      - Weighted (u0, u1) Pearson r & GPU/NumPy DisCo dCorr on CR-LowPz
      - Kinematic_SR_NegMirror kappa_hat (strictly unblinded negative-time u0<-t2, u1<-t2)
      - R_trans = eff_Data(SR-Prompt) / eff_Data(CR-Geom-Prompt)
      - CR-LowPz (25-90 GeV) muon rejection factor N_tot / max(N_pass_ZB, 0.5)
    """
    dm = eval_any_wp_mask(data_ev, wp)
    fl = np.asarray(data_ev["flags"])
    wd = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    down_ok = (fl & FLAG_DOWN_OK) != 0

    wmin, wmax = float(wp.get("wmin", 1.5)), float(wp.get("wmax", 15.0))
    nontime_ok = (
        down_ok
        & ((fl & FLAG_DOWN_A_VALID) != 0)
        & ((fl & FLAG_DOWN_B_VALID) != 0)
        & ((fl & FLAG_VN0_VALID) != 0)
        & ((fl & FLAG_VN1_VALID) != 0)
        & np.isfinite(data_ev["w0"]) & (data_ev["w0"] > wmin) & (data_ev["w0"] < wmax)
        & np.isfinite(data_ev["w1"]) & (data_ev["w1"] > wmin) & (data_ev["w1"] < wmax)
    )
    if wp.get("q_max_mip") is not None:
        nontime_ok &= np.isfinite(data_ev["q_mip_vn0"]) & np.isfinite(data_ev["q_mip_vn1"]) & (np.maximum(data_ev["q_mip_vn0"], data_ev["q_mip_vn1"]) < float(wp["q_max_mip"]))
    elif wp.get("q2hit_max", 1e9) < 1e8:
        nontime_ok &= np.isfinite(data_ev["q0_raw"]) & np.isfinite(data_ev["q1_raw"]) & (np.maximum(data_ev["q0_raw"], data_ev["q1_raw"]) < float(wp["q2hit_max"]))
    if wp.get("max_down_extra_pulse") is not None:
        nontime_ok &= (data_ev["n_down_extra_pulse_0p45"] <= float(wp["max_down_extra_pulse"]))
    if wp.get("require_clean_status", False):
        nontime_ok &= ((data_ev["vn0_status"] & ~512) == 0) & ((data_ev["vn1_status"] & ~512) == 0)
    # Note (R2-H1): abs_dt10_bs is a 2-layer timing coincidence cut and MUST NOT enter nontime_ok
    # (putting |dt1-dt0|<2.8 into nontime_ok artificially couples (u0,u1) and wipes out NegMirror Regions B/C!).

    # 1. Exact weighted (u0, u1) Pearson & DisCo on CR-LowPz 2-hit events passing WP non-time cuts (H4)
    m_lpz = (data_ev["region"] == REG_CR_LOWPZ) & nontime_ok & np.isfinite(data_ev["u0"]) & np.isfinite(data_ev["u1"])
    if np.count_nonzero(m_lpz) >= 20:
        pear = weighted_pearson(data_ev["u0"][m_lpz], data_ev["u1"][m_lpz], weights=wd[m_lpz])
        dcorr = compute_distance_correlation(
            data_ev["u0"][m_lpz], data_ev["u1"][m_lpz], weights=wd[m_lpz],
            max_n=3500, seed=seed, use_cupy=use_cupy,
        )
    else:
        pear, dcorr = float("nan"), float("nan")

    # 2. NegMirror kappa_hat on strictly unblinded Kin-SR negative-time mirror with ALL WP non-time cuts (H4)
    t_mir = float(wp.get("t2", 3.5))
    m_sr_2h = (data_ev["region"] == REG_KIN_SR) & nontime_ok & np.isfinite(data_ev["u0"]) & np.isfinite(data_ev["u1"])
    if wp.get("strategy") == "NoRedQ":
        m_sr_2h = m_sr_2h & (data_ev["n_act_raw40"] == 2)
    else:
        m_sr_2h = m_sr_2h & (((fl & FLAG_VN0_ACT_ERA) != 0) & ((fl & FLAG_VN1_ACT_ERA) != 0))
    n_D = float(np.sum(wd[m_sr_2h & (np.abs(data_ev["u0"]) < 1.0) & (np.abs(data_ev["u1"]) < 1.0)]))
    n_B = float(np.sum(wd[m_sr_2h & (data_ev["u0"] < -t_mir) & (np.abs(data_ev["u1"]) < 1.0)]))
    n_C = float(np.sum(wd[m_sr_2h & (data_ev["u1"] < -t_mir) & (np.abs(data_ev["u0"]) < 1.0)]))
    n_A = float(np.sum(wd[m_sr_2h & (data_ev["u0"] < -t_mir) & (data_ev["u1"] < -t_mir)]))
    kap_res = tbl_frozen.estimate_odds_ratio_kappa(n_A, n_B, n_C, n_D)

    # 3. R_trans (aux cut acceptance ratio SR-Prompt vs CR-Geom-Prompt)
    prompt_t = down_ok & np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.5) & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.5)
    m_sr_p = (data_ev["region"] == REG_KIN_SR) & prompt_t
    m_cr_p = ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA)) & prompt_t
    e_sr = float(np.sum(wd[m_sr_p & nontime_ok]) / max(np.sum(wd[m_sr_p]), 1e-12))
    e_cr = float(np.sum(wd[m_cr_p & nontime_ok]) / max(np.sum(wd[m_cr_p]), 1e-12))
    r_trans = (e_sr / e_cr) if e_cr > 1e-6 else float("nan")

    # 4. CR-LowPz (25-90 GeV) muon rejection factor
    m_lpz_all = (data_ev["region"] == REG_CR_LOWPZ) & (data_ev["lead_pz0_gev"] >= 25.0) & (data_ev["lead_pz0_gev"] < 90.0) & down_ok
    n_lpz_tot = float(np.sum(wd[m_lpz_all]))
    n_lpz_zb = float(np.sum(wd[m_lpz_all & dm["zb"]]))
    lpz_rej = n_lpz_tot / max(n_lpz_zb, 0.5)

    return {
        "pearson_u0u1": pear,
        "dCorr_u0u1": dcorr,
        "kappa_negmirror": float(kap_res["kappa_hat"]),
        "kappa_negmirror_UL90": float(kap_res["kappa_UL90"]),
        "R_trans": r_trans,
        "CR_LowPz_tot": n_lpz_tot,
        "CR_LowPz_pass_ZB": n_lpz_zb,
        "CR_LowPz_rej": lpz_rej,
    }


def run_gate4_distillation_and_optuna(
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    bkg_eng: NoRedQBackgroundEngine,
    gate3: dict[str, Any],
    *,
    n_trials: int,
    lik_backend: str,
    lik_device: str,
    seed: int,
    run_abcdisco: bool,
    has_torch_cuda: bool,
) -> dict[str, Any]:
    """
    Gate 4:
      1. Depth-3 surrogate tree on top SHAP features (human-readable cut elbows).
      2. Optuna 4.4.0 Pareto search over clean No-RedQ cut parameters (`wmax <= 19.5`).
      3. Optional PyTorch GPU ABCDisCo 2-branch ceiling check split strictly by parent/run group (M3!).
      4. Freeze all 5 explicit No-RedQ working points.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    surrogate_rules: dict[str, Any] = {}
    ref_key = "ModelB_Data__All_Delayed__Monotonic_Clean"
    if ref_key not in gate3["stored_runs"]:
        ref_key = "ModelA_MC__All_Delayed__Monotonic_Clean"
    if ref_key in gate3["stored_runs"]:
        sr = gate3["stored_runs"][ref_key]
        if "mean_abs_shap" in sr and len(sr["X"]) > 100:
            top_f = sorted(sr["mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)[:8]
            top_names = [f for f, _ in top_f]
            f_idx = [sr["feat_names"].index(f) for f in top_names]
            X_sur = np.nan_to_num(sr["X"][:, f_idx], nan=-999.0, posinf=999.0, neginf=-999.0)
            y_sur = (sr["oof_scores"] >= np.median(sr["oof_scores"][sr["y"] == 1])).astype(np.int32)
            dt_sur = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=seed)
            dt_sur.fit(X_sur, y_sur, sample_weight=sr["w"])
            surrogate_rules = {
                "ref_model": ref_key,
                "top_features": top_names,
                "surrogate_fidelity_auc": float(roc_auc_score(sr["y"], dt_sur.predict_proba(X_sur)[:, 1], sample_weight=sr["w"])),
                "tree_text": export_text(dt_sur, feature_names=top_names),
            }

    m_fid_sr = ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0) & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)
    pareto_trials: list[dict[str, Any]] = []

    def _objective(trial: optuna.Trial) -> float:
        t2 = trial.suggest_float("t2", 3.0, 6.0, step=0.5)
        t1 = trial.suggest_float("t1", 3.5, 6.5, step=0.5)
        tmax_2h = trial.suggest_categorical("tmax_2h", [16.0, 18.0, 19.5])
        tmax_1h = trial.suggest_categorical("tmax_1h", [18.0, 45.0, 70.0, 95.0])
        rf_notch = trial.suggest_float("rf_notch_1h", 2.5, 5.0, step=0.5) if tmax_1h > 20.0 else 0.0
        q_max_mip = trial.suggest_float("q_max_mip", 1.3, 2.2, step=0.1)
        dt10_max = trial.suggest_float("dt10_bs_max", 2.0, 4.0, step=0.4)
        wmax = trial.suggest_categorical("wmax", [12.0, 15.0, 16.0, 19.5])
        use_pileup = trial.suggest_categorical("use_pileup_veto", [False, True])
        allow_late_2h = trial.suggest_categorical("allow_late_2hit", [False, True])

        wp_cand = {
            "name": f"opt_t{trial.number}", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": t2, "t1": t1, "tmax_2h": tmax_2h, "tmax_1h": tmax_1h,
            "rf_notch_1h": rf_notch, "q_max_mip": q_max_mip, "dt10_bs_max": dt10_max,
            "wmax": wmax, "require_clean_status": True,
            "max_down_extra_pulse": 1 if use_pileup else None,
            "allow_late_2hit": allow_late_2h, "tmax_2h_late": 95.0,
            "rf_notch_2h": 4.0, "dt10_bs_late_max": 2.2, "q_min_mip_late_max": 0.78,
        }
        gm = eval_any_wp_mask(genie_ev, wp_cand)
        s_tot = float(np.sum(w_genie_nom[m_fid_sr & gm["pass"]]))
        s_rec = float(np.sum(w_genie_nom[m_fid_sr & gm["zb"]]))
        b_res = bkg_eng.evaluate(wp_cand, backend=lik_backend, device=lik_device, run_zero_genie=False)
        b_ul90 = float(b_res["B_tot_UL90"])
        b_cent = float(b_res["B_tot_central"])
        score = s_tot - 1.5 * b_cent - 0.8 * b_ul90 - 4.0 * max(0.0, b_ul90 - 10.5)
        pareto_trials.append({
            "trial": trial.number, "S_tot": s_tot, "S_rec": s_rec,
            "B_tot_central": b_cent, "B_tot_UL90": b_ul90,
            "B1": float(b_res["B1"]), "B3": float(b_res["B3"]), "B5": float(b_res["B5"]),
            "score": score,
            "params": {k: wp_cand[k] for k in ("t2", "t1", "tmax_2h", "tmax_1h", "rf_notch_1h", "q_max_mip", "dt10_bs_max", "wmax", "max_down_extra_pulse", "allow_late_2hit")},
        })
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(_objective, n_trials=max(10, int(n_trials)), n_jobs=1)
    best_trial = max(pareto_trials, key=lambda r: r["score"])
    bp = best_trial["params"]

    noredq_wps: list[tuple[str, dict[str, Any]]] = [
        ("WP_NoRedQ_Raw40", {
            "name": "WP_NoRedQ_Raw40", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": 3.5, "t1": 4.0, "tmax_2h": 18.0, "tmax_1h": 18.0,
            "q2hit_max": 180.0, "wmax": 10.0, "rf_notch_1h": 0.0,
        }),
        ("WP_NoRedQ_Comb1H", {
            "name": "WP_NoRedQ_Comb1H", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": 3.5, "t1": 4.0, "tmax_2h": 19.5, "tmax_1h": 95.0,
            "q_max_mip": 1.80, "dt10_bs_max": 2.8, "wmax": 15.0,
            "rf_notch_1h": 3.5, "require_clean_status": True,
        }),
        ("WP_NoRedQ_PileupVeto", {
            "name": "WP_NoRedQ_PileupVeto", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": 3.5, "t1": 4.0, "tmax_2h": 19.5, "tmax_1h": 95.0,
            "q_max_mip": 1.80, "dt10_bs_max": 2.8, "wmax": 15.0,
            "rf_notch_1h": 3.5, "require_clean_status": True,
            "max_down_extra_pulse": 1,
            "allow_late_2hit": True, "tmax_2h_late": 95.0, "rf_notch_2h": 4.0,
            "dt10_bs_late_max": 2.2, "q_min_mip_late_max": 0.78,
        }),
        ("WP_NoRedQ_ShowerStrat", {
            "name": "WP_NoRedQ_ShowerStrat", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": 3.5, "t1": 4.0, "t2_shower": 2.5, "t1_shower": 3.0,
            "tmax_2h": 19.5, "tmax_1h": 95.0,
            "q_max_mip": 1.80, "dt10_bs_max": 2.8, "wmax": 15.0,
            "rf_notch_1h": 3.5, "require_clean_status": True,
            "shower_strat": True, "shower_v1_mip": 2.5, "shower_v2_mip": 2.5, "shower_long_tracks": 2,
        }),
        ("WP_NoRedQ_BDTDistilled", {
            "name": "WP_NoRedQ_BDTDistilled", "strategy": "NoRedQ", "za_mode": "raw40",
            "allow_2hit": True, "allow_1hit": True,
            "t2": float(bp["t2"]), "t1": float(bp["t1"]),
            "tmax_2h": float(bp["tmax_2h"]), "tmax_1h": float(bp["tmax_1h"]),
            "rf_notch_1h": float(bp["rf_notch_1h"]),
            "q_max_mip": float(bp["q_max_mip"]), "dt10_bs_max": float(bp["dt10_bs_max"]),
            "wmax": float(bp["wmax"]), "require_clean_status": True,
            "max_down_extra_pulse": bp["max_down_extra_pulse"],
            "allow_late_2hit": bool(bp["allow_late_2hit"]),
            "tmax_2h_late": 95.0, "rf_notch_2h": 4.0,
            "dt10_bs_late_max": 2.2, "q_min_mip_late_max": 0.78,
        }),
    ]

    # Optional PyTorch GPU ABCDisCo 2-branch ceiling check split strictly by parent/run group fold (M3!)
    abcdisco_summary: dict[str, Any] = {"executed": False}
    if run_abcdisco and ref_key in gate3["stored_runs"]:
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
            torch.set_num_threads(1)
            tdev = torch.device("cuda" if has_torch_cuda else "cpu")
            sr = gate3["stored_runs"][ref_key]
            X_raw = np.nan_to_num(sr["X"], nan=0.0, posinf=0.0, neginf=0.0)
            fold_ids = np.asarray(sr["outer_fold_ids"], dtype=np.int32)
            tr_pool = np.flatnonzero(fold_ids != 0)
            va_pool = np.flatnonzero(fold_ids == 0)
            rng_a = np.random.default_rng(seed + 314)
            tr_i = rng_a.choice(tr_pool, size=min(15000, len(tr_pool)), replace=False)
            va_i = rng_a.choice(va_pool, size=min(5000, len(va_pool)), replace=False)

            mu = np.mean(X_raw[tr_i], axis=0, keepdims=True)
            sd = np.maximum(np.std(X_raw[tr_i], axis=0, keepdims=True), 1e-6)
            Xn = ((X_raw - mu) / sd).astype(np.float32)
            nf = Xn.shape[1]
            half = max(1, nf // 2)
            torch.manual_seed(seed)

            class _BranchNet(nn.Module):
                def __init__(self, d_in: int):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(d_in, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
                def forward(self, x: Any) -> Any:
                    return self.net(x).squeeze(-1)

            def _torch_disco(a: Any, b: Any) -> Any:
                da = torch.abs(a[:, None] - a[None, :])
                db = torch.abs(b[:, None] - b[None, :])
                A = da - da.mean(0, keepdim=True) - da.mean(1, keepdim=True) + da.mean()
                B = db - db.mean(0, keepdim=True) - db.mean(1, keepdim=True) + db.mean()
                return (A * B).mean() / torch.sqrt(torch.clamp((A * A).mean() * (B * B).mean(), min=1e-12))

            m1 = _BranchNet(half).to(tdev)
            m2 = _BranchNet(nf - half).to(tdev)
            opt = torch.optim.Adam(list(m1.parameters()) + list(m2.parameters()), lr=3e-3)
            bce = nn.BCEWithLogitsLoss(reduction="none")
            X1_tr = torch.tensor(Xn[tr_i, :half], device=tdev)
            X2_tr = torch.tensor(Xn[tr_i, half:], device=tdev)
            y_tr = torch.tensor(sr["y"][tr_i].astype(np.float32), device=tdev)
            w_tr = torch.tensor(sr["w"][tr_i].astype(np.float32), device=tdev)
            w_tr = w_tr / torch.clamp(w_tr.mean(), min=1e-6)

            bs = 512
            for _ep in range(15):
                perm = torch.randperm(len(tr_i), device=tdev)
                for st in range(0, len(tr_i), bs):
                    bi = perm[st : st + bs]
                    if len(bi) < 32:
                        continue
                    o1 = m1(X1_tr[bi])
                    o2 = m2(X2_tr[bi])
                    loss_cls = (bce(o1, y_tr[bi]) * w_tr[bi]).mean() + (bce(o2, y_tr[bi]) * w_tr[bi]).mean()
                    mb = y_tr[bi] < 0.5
                    loss_dc = _torch_disco(torch.sigmoid(o1[mb]), torch.sigmoid(o2[mb])) if int(mb.sum()) >= 16 else 0.0
                    loss = loss_cls + 10.0 * loss_dc
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                p1 = torch.sigmoid(m1(torch.tensor(Xn[va_i, :half], device=tdev))).cpu().numpy()
                p2 = torch.sigmoid(m2(torch.tensor(Xn[va_i, half:], device=tdev))).cpu().numpy()
            y_va = sr["y"][va_i]
            w_va = sr["w"][va_i]
            p_comb = 0.5 * (p1 + p2)
            dc_bkg = compute_distance_correlation(p1[y_va == 0], p2[y_va == 0], weights=w_va[y_va == 0], max_n=2500, seed=seed)
            abcdisco_summary = {
                "executed": True, "device": str(tdev), "group_split": "outer_fold_0_heldout",
                "auc_branch1": round(float(roc_auc_score(y_va, p1, sample_weight=w_va)), 5),
                "auc_branch2": round(float(roc_auc_score(y_va, p2, sample_weight=w_va)), 5),
                "auc_combined": round(float(roc_auc_score(y_va, p_comb, sample_weight=w_va)), 5),
                "bkg_branch_dCorr": round(float(dc_bkg), 5),
            }
        except Exception as exc:
            abcdisco_summary = {"executed": False, "error": str(exc)}

    print(
        f"[Gate 4 Distill+Optuna] {len(pareto_trials)} trials -> best WP_NoRedQ_BDTDistilled "
        f"(S_tot={best_trial['S_tot']:.2f}, S_rec={best_trial['S_rec']:.2f}, B_UL90={best_trial['B_tot_UL90']:.2f}) | "
        f"ABCDisCo={abcdisco_summary}",
        flush=True,
    )
    return {
        "surrogate_rules": surrogate_rules,
        "pareto_trials": pareto_trials,
        "noredq_wps": noredq_wps,
        "abcdisco": abcdisco_summary,
    }


# ---------------------------------------------------------------------------
# 6. Gate 5 — Mandatory Pre-Optuna Parity Check + Exact 30-Bin Unfolding Suite
# ---------------------------------------------------------------------------
def evaluate_full_30bin_suite(
    wp_suite: list[tuple[str, dict[str, Any]]],
    data_agg: dict[str, Any],
    genie_agg: dict[str, Any],
    bkg_eng: NoRedQBackgroundEngine,
    manifest: dict[str, Any],
    *,
    lik_backend: str,
    lik_device: str,
    use_cupy: bool,
    seed: int,
    assert_s222_parity: bool = False,
) -> dict[str, Any]:
    """
    Exact Stage 222-compatible 30-bin nu_mu cross-section unfolding & decoupled systematic covariance
    using exact `build_30bin_covariance_and_diagnostics` nested return keys (`u_stat`, `u_tot`,
    `group_breakdown` — C2!).
    """
    mc = genie_agg["events"]
    dev = data_agg["events"]
    g4_wmaps, flux_wmaps = t5.build_genie_run_weights(manifest, t5.RUN3_GEOM_LUMI_FB)

    nom_run_w: dict[int, float] = {}
    for geom in t5.GEOM_TRIPLETS:
        nom_run_w.update(g4_wmaps[(geom, "FTFP_BERT")])

    def _ev_weights(rw_map: dict[int, float]) -> np.ndarray:
        w = np.zeros(len(mc["run"]), dtype=np.float64)
        for r, wt in rw_map.items():
            m = mc["run"] == r
            if np.any(m):
                w[m] = wt
        return w

    w_nom = _ev_weights(nom_run_w)
    canon_sign = t5.CANONICAL_LOS_SIGN_MM
    canon_tb_key = "truth_bin30_p12" if canon_sign > 0 else "truth_bin30_m12"
    canon_tbox_key = "bin30_box_p12" if canon_sign > 0 else "bin30_box_m12"
    canon_tlead_key = "bin30_lead_p12" if canon_sign > 0 else "bin30_lead_m12"

    y_mu_nom, _, reco_b30_nom = t5.reco_bin30_arrays(mc, los_sign=canon_sign)
    truth_b30 = mc[canon_tb_key]

    den30_box = np.zeros(30, dtype=np.float64)
    den30_lead = np.zeros(30, dtype=np.float64)
    for rn, wt in nom_run_w.items():
        th = genie_agg["truth"][rn]
        den30_box += wt * th[canon_tbox_key]
        den30_lead += wt * th[canon_tlead_key]
    den30_tot = den30_box + den30_lead

    kin_ok_nom_full, _ = t5.fast_kin_sr_mask(mc)

    fast_vs_frozen_max_diff = 0.0
    bkg_by_label: dict[str, dict[str, Any]] = {}
    closure_by_label: dict[str, dict[str, float]] = {}
    b5_crosscheck_rows: list[dict[str, Any]] = []

    for lbl, wp in wp_suite:
        kw, meta = bkg_eng.build_wp_counts_kwargs(wp, run_zero_genie=True)
        res_fast = tbl_fast.evaluate_wp_batch_from_counts_fast(
            [kw], run_zero_genie=True, backend=lik_backend, device=lik_device
        )[0]
        if lbl in ("WP_Primary", "WP_NoRedQ_Raw40", "WP_NoRedQ_Comb1H"):
            res_ref = tbl_frozen.evaluate_wp_from_counts(**kw)
            for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
                fast_vs_frozen_max_diff = max(fast_vs_frozen_max_diff, abs(float(res_fast[ck]) - float(res_ref[ck])))
        fin = t5.BackgroundEngine.finalize_eval_result(res_fast, meta)
        bkg_by_label[lbl] = fin
        closure_by_label[lbl] = evaluate_abcd_and_closure(dev, wp, use_cupy=use_cupy, seed=seed)
        if "b5_crosscheck" in meta:
            row_b5 = dict(meta["b5_crosscheck"])
            row_b5["label"] = lbl
            row_b5["B5_central"] = round(float(fin["B5"]), 5)
            row_b5["B5_UL90"] = round(float(fin.get("B5_UL90", 0.0)), 5)
            b5_crosscheck_rows.append(row_b5)

    if fast_vs_frozen_max_diff >= 1e-6:
        raise RuntimeError(
            f"FAST VS FROZEN LIKELIHOOD PARITY FAILED: max_abs_diff={fast_vs_frozen_max_diff:.3e} >= 1e-6!"
        )

    sel_nom_by_wp: dict[str, np.ndarray] = {}
    zb_nom_by_wp: dict[str, np.ndarray] = {}
    wp_bitmask_nom = np.zeros(len(mc["run"]), dtype=np.uint64)
    for wi, (lbl, wp) in enumerate(wp_suite):
        r = eval_any_wp_mask(mc, wp)
        sel_s = kin_ok_nom_full & r["pass"]
        zb_s = kin_ok_nom_full & r["zb"]
        sel_nom_by_wp[lbl] = sel_s
        zb_nom_by_wp[lbl] = zb_s
        wp_bitmask_nom |= (sel_s.astype(np.uint64) << np.uint64(wi))

    weight_map_list: list[dict[int, float]] = [nom_run_w]
    weight_map_col: dict[frozenset[tuple[int, float]], int] = {frozenset(nom_run_w.items()): 0}

    def _register_rw(rw_d: dict[int, float]) -> int:
        key = frozenset(rw_d.items())
        if key not in weight_map_col:
            weight_map_col[key] = len(weight_map_list)
            weight_map_list.append(rw_d)
        return weight_map_col[key]

    for g4_m in t5.G4_MODELS:
        _register_rw(g4_wmaps[("2022_2023", g4_m)])
        _register_rw(g4_wmaps[("2024_noCaloNu", g4_m)])
    _register_rw(g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
    for g4_m in t5.G4_ALT_MODELS:
        _register_rw(g4_wmaps[("2024_CaloNu", g4_m)])

    flux_names_order = ["EPOS_central", "SIBYLL", "QGSJET", "PythiaForward", "CharmMin", "CharmMax"]
    flux_rw_cols: dict[str, int] = {}
    flux_den30_by_name: dict[str, np.ndarray] = {}
    for fname in flux_names_order:
        rw_f: dict[int, float] = {}
        den30_f = np.zeros(30, dtype=np.float64)
        for geom in t5.FLUX_VARIANTS:
            r_map = flux_wmaps[(geom, fname)]
            rw_f.update(r_map)
            for rn, wt in r_map.items():
                th = genie_agg["truth"][rn]
                den30_f += wt * (th[canon_tbox_key] + th[canon_tlead_key])
        flux_rw_cols[fname] = _register_rw(rw_f)
        flux_den30_by_name[fname] = den30_f

    uniq_runs_mc, run_idx_mc = np.unique(mc["run"], return_inverse=True)
    run_weights_rk = np.zeros((len(uniq_runs_mc), len(weight_map_list)), dtype=np.float64)
    run_to_uid = {int(r): i for i, r in enumerate(uniq_runs_mc.tolist())}
    for col_i, rw_d in enumerate(weight_map_list):
        for rn, wt in rw_d.items():
            uid = run_to_uid.get(int(rn))
            if uid is not None:
                run_weights_rk[uid, col_i] = float(wt)

    Y_all_wk, B_nf_all_wk, B_ot_all_wk = t5.accumulate_30bin_jacobian_by_run(
        wp_bitmask_nom, reco_b30_nom, truth_b30, mc["genie_class"],
        run_idx_mc, run_weights_rk, n_wps=len(wp_suite), use_numba=False,
    )

    nom_idx = np.flatnonzero(w_nom > 0)
    mc_nom = {k: v[nom_idx] for k, v in mc.items()}
    w_nom_sub = w_nom[nom_idx]
    rb30_nom_sub = reco_b30_nom[nom_idx]
    tb30_nom_sub = truth_b30[nom_idx]
    gc_nom_sub = mc["genie_class"][nom_idx]
    kin_ok_nom_sub = kin_ok_nom_full[nom_idx]

    dt_old_term_sub = (
        np.where(np.isfinite(mc_nom["dt0"]), (mc_nom["dt0"] / np.maximum(mc_nom["sig_dt0"], 0.05)) ** 2, 0.0)
        + np.where(np.isfinite(mc_nom["dt1"]), (mc_nom["dt1"] / np.maximum(mc_nom["sig_dt1"], 0.05)) ** 2, 0.0)
    )
    kin_var_specs = [
        ("scint_up", t5.fast_kin_sr_mask(mc_nom, v20_thr=48.0, tim_thr=24.0, ps_thr=3.0)[0]),
        ("scint_dn", t5.fast_kin_sr_mask(mc_nom, v20_thr=32.0, tim_thr=16.0, ps_thr=2.0)[0]),
        ("th_up", t5.fast_kin_sr_mask(mc_nom, theta_max=26.0)[0]),
        ("th_dn", t5.fast_kin_sr_mask(mc_nom, theta_max=24.0)[0]),
        ("rmax_up", t5.fast_kin_sr_mask(mc_nom, rmax_max=96.0)[0]),
        ("rmax_dn", t5.fast_kin_sr_mask(mc_nom, rmax_max=94.0)[0]),
        ("rift_up", t5.fast_kin_sr_mask(mc_nom, rift_max=98.0)[0]),
        ("rift_dn", t5.fast_kin_sr_mask(mc_nom, rift_max=92.0)[0]),
        ("rvn_up", t5.fast_kin_sr_mask(mc_nom, rvn_max=125.0)[0]),
        ("rvn_dn", t5.fast_kin_sr_mask(mc_nom, rvn_max=115.0)[0]),
    ]
    kin_ok_mis, _ = t5.fast_kin_sr_mask(mc_nom, misalign_sigma_qop=2.6e-4)

    qop_raw_sub = mc_nom["lead_q"] / np.maximum(mc_nom["p0_gev"], 1.0)
    qop_s_sub = qop_raw_sub + 2.6e-4 * mc_nom["z_misalign"]
    qop_prime_sub = np.sign(qop_s_sub) * (np.abs(qop_s_sub) * 0.8)
    ie_mis_sub = np.digitize(qop_prime_sub, t5.QOP_EDGES) - 1
    iy_mis_sub = np.digitize(y_mu_nom[nom_idx], t5.Y_EDGES) - 1
    rb30_mis_sub = np.where(
        (iy_mis_sub >= 0) & (iy_mis_sub < 5) & (ie_mis_sub >= 0) & (ie_mis_sub < 6) & np.isfinite(qop_prime_sub),
        iy_mis_sub * 6 + ie_mis_sub, -1,
    )
    _, _, rb30_los_p1_sub = t5.reco_bin30_arrays(mc_nom, los_sign=canon_sign + 1.0)
    _, _, rb30_los_m1_sub = t5.reco_bin30_arrays(mc_nom, los_sign=canon_sign - 1.0)

    geom_names_order = list(t5.GEOM_TRIPLETS.keys())
    weights_nom_geom = np.zeros((len(nom_idx), 1 + len(geom_names_order)), dtype=np.float64)
    weights_nom_geom[:, 0] = w_nom_sub
    for gi, geom in enumerate(geom_names_order):
        for rn, wt in g4_wmaps[(geom, "FTFP_BERT")].items():
            m_rg = mc_nom["run"] == rn
            if np.any(m_rg):
                weights_nom_geom[m_rg, 1 + gi] = float(wt)

    active_period_lumi = t5.compute_active_period_luminosities_fb(manifest)
    geom_active_lumi: dict[str, float] = {}
    for p_name in t5.PERIODS:
        g_name = t5.PERIOD_TO_GEOM[p_name]
        geom_active_lumi[g_name] = geom_active_lumi.get(g_name, 0.0) + active_period_lumi[p_name]

    def _build_shifted_pass(
        wp: dict[str, Any],
        *,
        dt_shift: float = 0.0,
        dt0_shift: float = 0.0,
        dt1_shift: float = 0.0,
        smear_scale: float = 1.0,
        use_cone75: bool = False,
        down_chi2_max: float = 10.0,
        za_mode: str | None = None,
        q2_shift: float = 0.0,
        wmax_shift: float = 0.0,
    ) -> np.ndarray:
        is_nom_t = (not use_cone75) and (smear_scale == 1.0) and (dt_shift == 0.0) and (dt0_shift == 0.0) and (dt1_shift == 0.0)
        if is_nom_t:
            r = eval_any_wp_mask(mc_nom, wp, za_mode=za_mode, down_chi2_max=down_chi2_max, q2_shift=q2_shift, wmax_shift=wmax_shift)
        else:
            dt0_v = mc_nom["dt0_cone75"] if use_cone75 else mc_nom["dt0_unsmeared"] + smear_scale * (mc_nom["dt0"] - mc_nom["dt0_unsmeared"]) + dt_shift + dt0_shift
            dt1_v = mc_nom["dt1_cone75"] if use_cone75 else mc_nom["dt1_unsmeared"] + smear_scale * (mc_nom["dt1"] - mc_nom["dt1_unsmeared"]) + dt_shift + dt1_shift
            sig0_v = mc_nom["sig_dt0_cone75"] if use_cone75 else mc_nom["sig_dt0"]
            sig1_v = mc_nom["sig_dt1_cone75"] if use_cone75 else mc_nom["sig_dt1"]
            pull0_v = dt0_v / np.maximum(sig0_v, 0.05)
            pull1_v = dt1_v / np.maximum(sig1_v, 0.05)
            dt_new_term = np.where(np.isfinite(dt0_v), pull0_v ** 2, 0.0) + np.where(np.isfinite(dt1_v), pull1_v ** 2, 0.0)
            dchi2_v = mc_nom["dchi2_back"] + (dt_new_term - dt_old_term_sub)
            r = eval_any_wp_mask(
                mc_nom, wp,
                dt0_override=dt0_v, dt1_override=dt1_v,
                pull0_override=pull0_v, pull1_override=pull1_v, dchi2_override=dchi2_v,
                za_mode=za_mode, down_chi2_max=down_chi2_max, q2_shift=q2_shift, wmax_shift=wmax_shift,
            )
        return kin_ok_nom_sub & r["pass"]

    master_rows: list[dict[str, Any]] = []
    syst_breakdowns: dict[str, dict[str, float]] = {}

    for wi, (label, wp) in enumerate(wp_suite):
        Y_nom = Y_all_wk[wi, :, :, 0]
        B_nu_nf_nom = B_nf_all_wk[wi, :, 0]
        B_nu_ot_nom = B_ot_all_wk[wi, :, 0]
        s_tot = float(np.sum(Y_nom))
        s_rec = float(np.sum(w_nom[zb_nom_by_wp[label] & (w_nom > 0) & (mc["genie_class"] == 1)]))

        b_eval = bkg_by_label[label]
        b_zb_tot = float(b_eval["B_tot_central"])
        b_zb_err = float(b_eval["B_tot_err_sym"])
        b_zb_ul90 = float(b_eval["B_tot_UL90"])
        b_zb_ul95 = float(b_eval["B_tot_UL95"])
        b_zb_zg90 = float(b_eval["B_tot_zero_genie_UL90"])
        b_zb_ul90_sig = max(b_zb_err, (b_zb_ul90 - b_zb_tot) / 1.28155)

        if wp["strategy"] in ("S0", "S1", "S2"):
            B_mu_zb, B_mu_zb_ul_vec, B_cr_shape_vec = t5.build_cr_data_driven_bkg_shape(
                dev, wp, b_zb_tot, b_zb_ul90_sig, los_sign=canon_sign
            )
        else:
            m_cr_all = (dev["region"] == REG_CR_GEOM_OUTER) | (dev["region"] == REG_CR_GEOM_HITHETA) | (dev["region"] == REG_CR_EDGE_VN)
            dm_d = eval_any_wp_mask(dev, wp)
            m_cr_zb = m_cr_all & dm_d["zb"]
            _, _, b30_d = t5.reco_bin30_arrays(dev, los_sign=canon_sign)
            wd_d = np.asarray(dev["vault_weight"], dtype=np.float64)
            h_zb = np.bincount(b30_d[m_cr_zb & (b30_d >= 0)], weights=wd_d[m_cr_zb & (b30_d >= 0)], minlength=30).astype(np.float64)
            h_inc = np.bincount(b30_d[m_cr_all & (b30_d >= 0)], weights=wd_d[m_cr_all & (b30_d >= 0)], minlength=30).astype(np.float64)
            zb_sh = (h_zb / np.sum(h_zb)) if np.sum(h_zb) > 0 else ((h_inc / np.sum(h_inc)) if np.sum(h_inc) > 0 else np.full(30, 1.0 / 30.0))
            inc_sh = (h_inc / np.sum(h_inc)) if np.sum(h_inc) > 0 else zb_sh
            B_mu_zb = b_zb_tot * zb_sh
            B_mu_zb_ul_vec = b_zb_ul90_sig * zb_sh
            B_cr_shape_vec = max(b_zb_tot, b_zb_ul90_sig) * (zb_sh - inc_sh)

        nu_nom_sig_bkg = np.sum(Y_nom, axis=1) + B_nu_nf_nom + B_nu_ot_nom
        nuisances: list[tuple[str, str, np.ndarray]] = []

        def _lookup_2d(rw: dict[int, float], _wi: int = wi) -> dict[str, np.ndarray]:
            col_i = weight_map_col[frozenset(rw.items())]
            return {
                "Y_ik": Y_all_wk[_wi, :, :, col_i],
                "B_nu_nonfid": B_nf_all_wk[_wi, :, col_i],
                "B_nu_other": B_ot_all_wk[_wi, :, col_i],
            }

        g4_dec = t5.compute_matched_g4_and_calonu_nuisances(
            _lookup_2d, genie_agg["truth"], canon_tbox_key, canon_tlead_key, g4_wmaps,
        )
        nuisances.extend(g4_dec["g4_modes"])
        nuisances.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", g4_dec["calonu_shift_vec"]))

        flux_vecs = []
        for fname in flux_names_order:
            col_f = flux_rw_cols[fname]
            den30_f = flux_den30_by_name[fname]
            scale_k = np.where(den30_f > 0, den30_tot / np.maximum(den30_f, 1.0), 1.0)
            Y_f_s = Y_all_wk[wi, :, :, col_f] * scale_k[None, :]
            flux_vecs.append(np.sum(Y_f_s, axis=1) + B_nf_all_wk[wi, :, col_f] + B_ot_all_wk[wi, :, col_f])
        f_nom = flux_vecs[0]
        for fname, idx_f in [("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)]:
            nuisances.append((fname, "Forward_Flux", (flux_vecs[idx_f] - f_nom) / math.sqrt(3.0)))
        nuisances.append(("Flux_Charm", "Forward_Flux", 0.5 * (flux_vecs[5] - flux_vecs[4])))

        wp_pass_nom_sub = eval_any_wp_mask(mc_nom, wp)["pass"]
        var_masks: dict[str, np.ndarray] = {}
        var_order: list[str] = []

        def _add_v(vk: str, m_arr: np.ndarray) -> None:
            var_masks[vk] = m_arr
            var_order.append(vk)

        has_q2_syst = (label != "S0") and ((wp.get("q2hit_max", 1e9) < 1e8) or (wp.get("q_max_mip") is not None))
        if label != "S0":
            for vk, vkw in [
                ("dt_up", {"dt_shift": +0.15}), ("dt_dn", {"dt_shift": -0.15}),
                ("res_up", {"smear_scale": 1.15}), ("res_dn", {"smear_scale": 0.85}),
                ("cone75", {"use_cone75": True}),
                ("c2_up", {"down_chi2_max": 10.0 / 1.49}), ("c2_dn", {"down_chi2_max": 10.0 * 1.49}),
                ("asym_up", {"dt0_shift": +0.15, "dt1_shift": -0.15}), ("asym_dn", {"dt0_shift": -0.15, "dt1_shift": +0.15}),
                ("wmax_up", {"wmax_shift": +1.0}), ("wmax_dn", {"wmax_shift": -1.0}),
            ]:
                _add_v(vk, _build_shifted_pass(wp, **vkw))
            if has_q2_syst:
                _add_v("q2_up", _build_shifted_pass(wp, q2_shift=+10.0))
                _add_v("q2_dn", _build_shifted_pass(wp, q2_shift=-10.0))

        base_za = "raw40" if wp["strategy"] == "NoRedQ" else "era"
        _add_v("za_up", _build_shifted_pass(wp, za_mode=f"{base_za}_p2"))
        _add_v("za_dn", _build_shifted_pass(wp, za_mode=f"{base_za}_m2"))
        for kname, km in kin_var_specs:
            _add_v(kname, km & wp_pass_nom_sub)

        var_bm = np.zeros(len(nom_idx), dtype=np.uint64)
        var_bit_of: dict[str, int] = {}
        for bi_v, vk in enumerate(var_order):
            var_bit_of[vk] = bi_v
            var_bm |= (var_masks[vk].astype(np.uint64) << np.uint64(bi_v))

        Y_var, B_nf_var, B_ot_var = t5.accumulate_30bin_jacobian(
            var_bm, rb30_nom_sub, tb30_nom_sub, weights_nom_geom,
            n_wps=len(var_order), genie_class=gc_nom_sub, use_numba=False,
        )

        def _vv(vk: str, col: int = 0) -> np.ndarray:
            bi_v = var_bit_of[vk]
            return np.sum(Y_var[bi_v, :, :, col], axis=1) + B_nf_var[bi_v, :, col] + B_ot_var[bi_v, :, col]

        def _v_rb(m_arr: np.ndarray, rb_arr: np.ndarray) -> np.ndarray:
            Yv, Bnf, Bot = t5.accumulate_30bin_jacobian(
                m_arr.astype(np.uint64), rb_arr, tb30_nom_sub, w_nom_sub,
                n_wps=1, genie_class=gc_nom_sub, use_numba=False,
            )
            return np.sum(Yv[0, :, :, 0], axis=1) + Bnf[0, :, 0] + Bot[0, :, 0]

        if label != "S0":
            nuisances.append(("Timing_Scale_0p15ns", "Timing_Calib", 0.5 * (_vv("dt_up") - _vv("dt_dn"))))
            nuisances.append(("Timing_Res_15pct", "Timing_Calib", 0.5 * (_vv("res_up") - _vv("res_dn"))))
            nuisances.append(("Timing_ConeLookup_75mm", "Timing_Calib", _vv("cone75") - nu_nom_sig_bkg))
            nuisances.append(("Timing_DownChi2SF", "Timing_Calib", 0.5 * (_vv("c2_up") - _vv("c2_dn"))))
            nuisances.append(("Timing_Channel_VN0_VN1_Asym", "Timing_Calib", 0.5 * (_vv("asym_up") - _vv("asym_dn"))))
            nuisances.append(("Waveform_Width_Window", "Timing_Calib", 0.5 * (_vv("wmax_up") - _vv("wmax_dn"))))
            delta_dt_by_geom = {geom: 0.5 * (_vv("dt_up", 1 + gi) - _vv("dt_dn", 1 + gi)) for gi, geom in enumerate(geom_names_order)}
            for p_name in t5.PERIODS:
                geom = t5.PERIOD_TO_GEOM[p_name]
                frac_p = active_period_lumi[p_name] / max(geom_active_lumi.get(geom, 1.0), 1e-12)
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", frac_p * delta_dt_by_geom[geom]))
            nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_zb_ul_vec))
            nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_shape_vec))
        else:
            for nm, gp in [
                ("Timing_Scale_0p15ns", "Timing_Calib"), ("Timing_Res_15pct", "Timing_Calib"),
                ("Timing_ConeLookup_75mm", "Timing_Calib"), ("Timing_DownChi2SF", "Timing_Calib"),
                ("Timing_Channel_VN0_VN1_Asym", "Timing_Calib"), ("Waveform_Width_Window", "Timing_Calib"),
                ("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg"), ("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg"),
            ]:
                nuisances.append((nm, gp, np.zeros(30, dtype=np.float64)))
            for p_name in t5.PERIODS:
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", np.zeros(30, dtype=np.float64)))

        nuisances.append(("VetoNu_ZoneA_2pC", "Detector_Selection", 0.5 * (_vv("za_up") - _vv("za_dn"))))
        if has_q2_syst:
            nuisances.append(("VetoNu_Q2hit_10pC", "Detector_Selection", 0.5 * (_vv("q2_up") - _vv("q2_dn"))))
        nuisances.append(("Downstream_Scint_20pct", "Detector_Selection", 0.5 * (_vv("scint_up") - _vv("scint_dn"))))
        nuisances.append(("Track_Theta_1mrad", "Detector_Selection", 0.5 * (_vv("th_up") - _vv("th_dn"))))
        nuisances.append(("Track_Rmax_1mm", "Detector_Selection", 0.5 * (_vv("rmax_up") - _vv("rmax_dn"))))
        nuisances.append(("Track_RIFT_3mm", "Detector_Selection", 0.5 * (_vv("rift_up") - _vv("rift_dn"))))
        nuisances.append(("Track_RVetoNu_5mm", "Detector_Selection", 0.5 * (_vv("rvn_up") - _vv("rvn_dn"))))
        nuisances.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_nom_sig_bkg))
        nuisances.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_nom_sig_bkg))
        nuisances.append(("Misalign_qOp_PRD", "Misalignment", _v_rb(kin_ok_mis & wp_pass_nom_sub, rb30_mis_sub) - nu_nom_sig_bkg))
        sel_nom_sub = sel_nom_by_wp[label][nom_idx]
        nuisances.append(("LOS_Survey_1mm", "Alignment_LOS", 0.5 * (_v_rb(sel_nom_sub, rb30_los_p1_sub) - _v_rb(sel_nom_sub, rb30_los_m1_sub))))
        f_2526 = t5.UPGRADE_2025_2026_LUMI_FB / sum(t5.RUN3_GEOM_LUMI_FB.values())
        nuisances.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", f_2526 * (0.02 * nu_nom_sig_bkg + 0.5 * np.abs(g4_dec["calonu_shift_vec"]))))

        m_mc_v = sel_nom_sub & (rb30_nom_sub >= 0)
        mc_stat_cov = np.zeros((30, 30), dtype=np.float64)
        w2_sub = w_nom_sub ** 2
        np.fill_diagonal(mc_stat_cov, np.bincount(rb30_nom_sub[m_mc_v], weights=w2_sub[m_mc_v], minlength=30))
        m_sig_v = m_mc_v & (gc_nom_sub == 1) & (tb30_nom_sub >= 0)
        if np.any(m_sig_v):
            Y_w2 = np.bincount(rb30_nom_sub[m_sig_v] * 30 + tb30_nom_sub[m_sig_v], weights=w2_sub[m_sig_v], minlength=900).reshape(30, 30)
            col_s = np.sum(Y_nom, axis=0)
            for k in range(30):
                if col_s[k] > 0 and den30_tot[k] > 0:
                    eps_k = min(1.0, col_s[k] / den30_tot[k])
                    col_vec = Y_nom[:, k] / col_s[k]
                    mc_stat_cov += (float(np.sum(Y_w2[:, k])) * (1.0 - eps_k) / max(col_s[k], 1.0)) * np.outer(col_vec, col_vec)

        cov_res = t5.build_30bin_covariance_and_diagnostics(
            Y_nom=Y_nom, B_nu_nonfid=B_nu_nf_nom, B_nu_other=B_nu_ot_nom, B_mu_zb=B_mu_zb,
            den30_tot=den30_tot, den30_box=den30_box, den30_lead=den30_lead,
            nuisances=nuisances, mc_stat_cov=mc_stat_cov,
        )
        # Exact nested return schema from optimize_freeze_t5.py:3807-3860 (C2!)
        rel_stat_pct = float(cov_res["u_stat"]["rel_yield_tot_pct"])
        rel_xsec_pct = float(cov_res["u_tot"]["rel_xsec_tot_pct"])
        syst_breakdowns[label] = {
            str(g): round(float(gd["tot_yield_rel_pct"]), 4)
            for g, gd in cov_res.get("group_breakdown", {}).items()
            if isinstance(gd, dict) and "tot_yield_rel_pct" in gd
        }
        cl = closure_by_label[label]
        master_rows.append({
            "label": label, "name": wp["name"], "strategy": wp["strategy"],
            "uses_redq": int(wp["strategy"] != "NoRedQ"),
            "S_rec": round(s_rec, 3), "S_tot": round(s_tot, 3),
            "B1": round(float(b_eval["B1"]), 4), "B2": round(float(b_eval["B2"]), 4),
            "B3_2h": round(float(b_eval.get("B3_2hit_central", 0.0)), 4),
            "B3_1h": round(float(b_eval.get("B3_1hit_central", 0.0)), 4),
            "B4": round(float(b_eval["B4"]), 4), "B5": round(float(b_eval["B5"]), 4),
            "B_tot": round(b_zb_tot, 4), "B_UL90": round(b_zb_ul90, 4),
            "B_UL95": round(b_zb_ul95, 4), "zero_genie_UL90": round(b_zb_zg90, 4),
            "dCorr_u0u1": round(cl["dCorr_u0u1"], 5) if math.isfinite(cl["dCorr_u0u1"]) else np.nan,
            "kappa_negmirror": round(cl["kappa_negmirror"], 4) if math.isfinite(cl["kappa_negmirror"]) else np.nan,
            "R_trans": round(cl["R_trans"], 4) if math.isfinite(cl["R_trans"]) else np.nan,
            "CR_LowPz_rej": round(cl["CR_LowPz_rej"], 1) if math.isfinite(cl["CR_LowPz_rej"]) else np.nan,
            "G4_spread_pct": round(float(g4_dec["g4_spread_selected_yield_matched_pct"]), 3),
            "CaloNu_shift_pct": round(float(g4_dec["calonu_geom_emulsion_shift_pct"]), 3),
            "rel_xsec_stat_pct": round(rel_stat_pct, 3),
            "rel_xsec_tot_pct": round(rel_xsec_pct, 3),
        })

    by_lbl = {r["label"]: r for r in master_rows}
    parity_info: dict[str, Any] = {"fast_vs_frozen_max_abs_diff": fast_vs_frozen_max_diff}
    if "S0" in by_lbl and "WP_Primary" in by_lbl:
        s0_r, pr_r = by_lbl["S0"], by_lbl["WP_Primary"]
        s0_diff = round(abs(s0_r["rel_xsec_tot_pct"] - S222_REF_S0_XSEC_PCT), 4)
        pr_diff = round(abs(pr_r["rel_xsec_tot_pct"] - S222_REF_PRIMARY_XSEC_PCT), 4)
        s0_ok = s0_diff < 0.005
        pr_ok = pr_diff < 0.02
        parity_info.update({
            "S0_S_tot": s0_r["S_tot"], "S0_S_tot_ref": S222_REF_S0_STOT,
            "S0_rel_xsec_tot_pct": s0_r["rel_xsec_tot_pct"], "S0_rel_xsec_tot_pct_ref": S222_REF_S0_XSEC_PCT,
            "S0_xsec_abs_diff_pct": s0_diff, "S0_parity_pass_0p005": s0_ok,
            "WP_Primary_S_tot": pr_r["S_tot"], "WP_Primary_S_tot_ref": S222_REF_PRIMARY_STOT,
            "WP_Primary_S_rec": pr_r["S_rec"], "WP_Primary_S_rec_ref": S222_REF_PRIMARY_SREC,
            "WP_Primary_B_UL90": pr_r["B_UL90"], "WP_Primary_B_UL90_ref": S222_REF_PRIMARY_BUL90,
            "WP_Primary_rel_xsec_tot_pct": pr_r["rel_xsec_tot_pct"], "WP_Primary_rel_xsec_tot_pct_ref": S222_REF_PRIMARY_XSEC_PCT,
            "WP_Primary_xsec_abs_diff_pct": pr_diff, "WP_Primary_parity_pass_0p02": pr_ok,
        })
        print(
            f"[Stage-222 Parity Gate] fast_vs_frozen={fast_vs_frozen_max_diff:.2e} | "
            f"S0: S_tot={s0_r['S_tot']:.2f} (ref {S222_REF_S0_STOT}), xsec={s0_r['rel_xsec_tot_pct']:.3f}% "
            f"(ref {S222_REF_S0_XSEC_PCT}%, Δ={s0_diff:.4f}%, pass={s0_ok}) | "
            f"WP_Primary: S_tot={pr_r['S_tot']:.2f} (ref {S222_REF_PRIMARY_STOT}), B_UL90={pr_r['B_UL90']:.3f} "
            f"(ref {S222_REF_PRIMARY_BUL90}), xsec={pr_r['rel_xsec_tot_pct']:.3f}% "
            f"(ref {S222_REF_PRIMARY_XSEC_PCT}%, Δ={pr_diff:.4f}%, pass={pr_ok})",
            flush=True,
        )
        if assert_s222_parity and (not s0_ok or not pr_ok):
            raise RuntimeError(
                f"STAGE 222 PARITY GATE FAILED BEFORE NO-REDQ EVAL: S0 Δ={s0_diff:.4f}% (tol 0.005%), "
                f"WP_Primary Δ={pr_diff:.4f}% (tol 0.02%)"
            )

    return {
        "master_rows": master_rows,
        "b5_crosscheck_rows": b5_crosscheck_rows,
        "syst_breakdowns": syst_breakdowns,
        "parity": parity_info,
    }


# ---------------------------------------------------------------------------
# 7. Publication Figures (All 7 PNGs at 300 dpi — zero \text{} LaTeX!)
# ---------------------------------------------------------------------------
def generate_all_figures(
    out_dir: Path,
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate2: dict[str, Any],
    gate3: dict[str, Any],
    gate4: dict[str, Any],
    gate5: dict[str, Any],
) -> list[str]:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 300,
    })
    figs: list[str] = []

    # Fig 1: Late-Neutron Cliff (GENIE red30 vs raw40) & Data CR-Geom +25k ns RF Comb
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    m_g_sr = ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0) & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0) & ((genie_ev["flags"] & FLAG_DOWN_OK) != 0)
    m_g_r40 = m_g_sr & (genie_ev["n_act_raw40"] >= 1) & np.isfinite(genie_ev["dt_active_min"])
    m_g_red = m_g_sr & ((genie_ev["flags"] & FLAG_ZONEA_ERA) == 0) & np.isfinite(genie_ev["dt_active_min"])
    bins_t = np.linspace(0.0, 100.0, 101)
    ax1.hist(genie_ev["dt_active_min"][m_g_r40], bins=bins_t, weights=w_genie_nom[m_g_r40], histtype="step", lw=2.0, color="#1f77b4", label="GENIE SR (No-RedQ rawQ>=40)")
    ax1.hist(genie_ev["dt_active_min"][m_g_red], bins=bins_t, weights=w_genie_nom[m_g_red], histtype="step", lw=1.8, ls="--", color="#d62728", label="GENIE SR (Era redQ>=30)")
    for k in range(1, 5):
        ax1.axvspan(k * T_BCID_NS - 3.5, k * T_BCID_NS + 3.5, color="gray", alpha=0.18, label="RF Comb Notch (±3.5 ns)" if k == 1 else None)
    ax1.set_yscale("log")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel(r"Active VetoNu $\Delta t_{\min}$ [ns]")
    ax1.set_ylabel(r"Weighted GENIE Events / 1 ns (336 fb$^{-1}$)")
    ax1.set_title("Late-Neutron Cliff: Era red30 vs No-RedQ raw40")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    m_d_cr = ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA)) & ((data_ev["flags"] & FLAG_DOWN_OK) != 0) & (data_ev["n_act_raw40"] >= 1) & np.isfinite(data_ev["dt_active_min"])
    m_d_lpz = (data_ev["region"] == REG_CR_LOWPZ) & ((data_ev["flags"] & FLAG_DOWN_OK) != 0) & (data_ev["n_act_raw40"] >= 1) & np.isfinite(data_ev["dt_active_min"])
    ax2.hist(data_ev["dt_active_min"][m_d_cr], bins=bins_t, histtype="step", lw=1.8, color="#2ca02c", label="Data CR-Geom (rawQ>=40, unprescaled tails)")
    ax2.hist(data_ev["dt_active_min"][m_d_lpz], bins=bins_t, histtype="step", lw=1.6, color="#9467bd", label="Data CR-LowPz (rawQ>=40, unprescaled tails)")
    for k in range(1, 5):
        ax2.axvline(k * T_BCID_NS, color="crimson", ls=":", lw=1.1, label=r"$k \cdot T_{\mathrm{BCID}}$ (24.95 ns)" if k == 1 else None)
    ax2.set_yscale("log")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel(r"Active VetoNu $\Delta t_{\min}$ [ns]")
    ax2.set_ylabel("Unprescaled Data CR Counts / 1 ns")
    ax2.set_title("Data CR Late Harmonics & LHC RF Comb Notches")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "fig1_late_neutron_cliff_and_rf_comb.png"
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1.name)

    # Fig 2: Domain-Shift Audit (CR-LowPz 1D AUC + VetoNu_width hazard + dq_pileup validation)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4))
    valid_a = [r for r in gate2["audit_rows"] if r["tier"] == "Tier1" and math.isfinite(r["abs_auc_minus_0p5"])]
    valid_a.sort(key=lambda r: r["abs_auc_minus_0p5"], reverse=True)
    top_a = valid_a[:18][::-1]
    y_pos = np.arange(len(top_a))
    colors_a = ["#d62728" if r["quarantine_status"] == "QUARANTINED" else "#2ca02c" for r in top_a]
    ax1.barh(y_pos, [r["abs_auc_minus_0p5"] for r in top_a], color=colors_a, alpha=0.85)
    ax1.axvline(0.06, color="black", ls="--", lw=1.2, label="Quarantine |AUC-0.5|=0.06")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["feature"] for r in top_a], fontsize=8)
    ax1.set_xlabel("|1D ROC-AUC(Data vs FLUKA) - 0.5|")
    ax1.set_title("CR-LowPz Tier-1 Domain-Shift Audit")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    m_dl = (data_ev["region"] == REG_CR_LOWPZ) & np.isfinite(data_ev["w_max"])
    m_fl = (fluka_ev["region"] == REG_CR_LOWPZ) & np.isfinite(fluka_ev["w_max"])
    wbins = np.linspace(0.0, 25.0, 51)
    ax2.hist(data_ev["w_max"][m_dl], bins=wbins, weights=data_ev["vault_weight"][m_dl], density=True, histtype="step", lw=2.0, color="#d62728", label="Data V5 CR-LowPz")
    ax2.hist(fluka_ev["w_max"][m_fl], bins=wbins, weights=fluka_ev["vault_weight"][m_fl], density=True, histtype="step", lw=2.0, color="#1f77b4", label="FLUKA V6 CR-LowPz")
    ax2.axvline(10.0, color="k", ls="--", lw=1.1, label=f"w=10 ns ({gate2['w10_mismatch_ratio']:.1f}x ratio)")
    ax2.set_yscale("log")
    ax2.set_xlabel("VetoNu Active Max Width [ns]")
    ax2.set_ylabel("Normalized Density")
    ax2.set_title("VetoNu Width Digitization Hazard")
    ax2.legend()
    ax2.grid(alpha=0.25)

    m_dp = (data_ev["region"] == REG_CR_LOWPZ) & np.isfinite(data_ev["dq_pileup_max_mip"])
    m_fp = (fluka_ev["region"] == REG_CR_LOWPZ) & np.isfinite(fluka_ev["dq_pileup_max_mip"])
    pbins = np.linspace(-0.5, 2.5, 61)
    ax3.hist(data_ev["dq_pileup_max_mip"][m_dp], bins=pbins, weights=data_ev["vault_weight"][m_dp], density=True, histtype="step", lw=2.0, color="#d62728", label="Data V5 CR-LowPz")
    ax3.hist(fluka_ev["dq_pileup_max_mip"][m_fp], bins=pbins, weights=fluka_ev["vault_weight"][m_fp], density=True, histtype="step", lw=2.0, color="#1f77b4", label="FLUKA V6 CR-LowPz")
    ax3.axvline(0.45, color="green", ls="--", lw=1.2, label="Pileup Tag (0.45 Q_MIP)")
    ax3.set_yscale("log")
    ax3.set_xlabel(r"Max Downstream $\Delta Q_{\mathrm{pileup}} / Q_{\mathrm{MIP}}$")
    ax3.set_ylabel("Normalized Density")
    ax3.set_title(r"Vault-Native $\Delta Q_{\mathrm{pileup}}$ Validation")
    ax3.legend()
    ax3.grid(alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "fig2_domain_shift_cr_lowpz_and_width_hazard.png"
    fig.savefig(p2)
    plt.close(fig)
    figs.append(p2.name)

    # Fig 3: GPU BDT ROC Curves & Tier-1 vs Tier-1+Tier-2 Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for k_lbl, k_key, col, ls in [
        ("Model A (MC) All Mono", "ModelA_MC__All_Delayed__Monotonic_Clean", "#1f77b4", "-"),
        ("Model A (MC) All Unc", "ModelA_MC__All_Delayed__Unconstrained_Clean", "#1f77b4", "--"),
        ("Model B (Data) All Mono", "ModelB_Data__All_Delayed__Monotonic_Clean", "#d62728", "-"),
        ("Model B (Data) All ABCD-Safe", "ModelB_Data__All_Delayed__ABCD_Safe", "#ff7f0e", ":"),
        ("Model B (Data) 1Hit Early", "ModelB_Data__1Hit_Early__Monotonic_Clean", "#2ca02c", "-."),
        ("Model B (Data) 2Hit Early", "ModelB_Data__2Hit_Early__Monotonic_Clean", "#9467bd", "-."),
    ]:
        sr = gate3["stored_runs"].get(k_key)
        if sr and len(sr.get("oof_scores", [])) > 10:
            fpr, tpr, _ = roc_curve(sr["y"], sr["oof_scores"], sample_weight=sr["w"])
            ax1.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{k_lbl} (AUC={sr['roc_auc']:.4f})")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-4, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Background Mistag Rate (FPR)")
    ax1.set_ylabel("Delayed Neutrino Signal Efficiency (TPR)")
    ax1.set_title("Nested 5x4 StratifiedGroupKFold GPU XGBoost ROC")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    t2_rows = gate3["tier2_verdict_rows"]
    if t2_rows:
        lbls = [f"{r['model'].replace('Model','M')}\n{r['regime']}" for r in t2_rows]
        x_p = np.arange(len(lbls))
        w_b = 0.35
        ax2.bar(x_p - w_b / 2, [r["roc_auc_t1"] for r in t2_rows], width=w_b, color="#1f77b4", label="Tier-1 Vault Only")
        ax2.bar(x_p + w_b / 2, [r["roc_auc_t12"] for r in t2_rows], width=w_b, color="#ff7f0e", label="Tier-1 + Clean Tier-2 PHYS")
        for i, r in enumerate(t2_rows):
            ax2.text(i, max(r["roc_auc_t1"], r["roc_auc_t12"]) + 0.005, f"Δ={r['delta_roc_auc']:+.4f}", ha="center", fontsize=8)
        ax2.set_xticks(x_p)
        ax2.set_xticklabels(lbls, fontsize=8)
        ax2.set_ylim(max(0.5, min(r["roc_auc_t1"] for r in t2_rows) - 0.05), 1.03)
        ax2.set_ylabel("Paired 5-Fold StratifiedGroupKFold ROC-AUC")
        ax2.set_title(f"Tier-1 vs Tier-1+Tier-2 Pilot ({gate3['vault_v2_verdict']})")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)
    else:
        ax2.text(0.5, 0.5, "Tier-2 Clean Pilot Overlap Unavailable", ha="center", va="center", transform=ax2.transAxes)
    fig.tight_layout()
    p3 = out_dir / "fig3_gpu_bdt_roc_and_tier2_ablation.png"
    fig.savefig(p3)
    plt.close(fig)
    figs.append(p3.name)

    # Fig 4: Native GPU TreeSHAP Summary + Top-3 Dependence Elbows + Pairwise Interaction Heatmap
    ref_k = "ModelB_Data__All_Delayed__Monotonic_Clean"
    if ref_k not in gate3["stored_runs"]:
        ref_k = "ModelA_MC__All_Delayed__Monotonic_Clean"
    sr = gate3["stored_runs"].get(ref_k, {})
    fig = plt.figure(figsize=(16.0, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0:2])
    ax_int = fig.add_subplot(gs[0, 2])
    if "mean_abs_shap" in sr:
        top_sh = sorted(sr["mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)[:12]
        top_rev = top_sh[::-1]
        yp = np.arange(len(top_rev))
        ax_bar.barh(yp, [v for _, v in top_rev], color="#1f77b4", alpha=0.88)
        ax_bar.set_yticks(yp)
        ax_bar.set_yticklabels([k for k, _ in top_rev], fontsize=9)
        ax_bar.set_xlabel("Mean |TreeSHAP| (log-odds)")
        ax_bar.set_title(f"Native GPU TreeSHAP Ranking ({ref_k})")
        ax_bar.grid(axis="x", alpha=0.25)

        if "shap_interactions" in sr:
            top8 = [k for k, _ in top_sh[:8]]
            idx8 = [sr["feat_names"].index(k) for k in top8]
            mat8 = sr["shap_interactions"][np.ix_(idx8, idx8)]
            im = ax_int.imshow(mat8, cmap="viridis", aspect="auto")
            ax_int.set_xticks(range(len(top8)))
            ax_int.set_xticklabels(top8, rotation=45, ha="right", fontsize=7.5)
            ax_int.set_yticks(range(len(top8)))
            ax_int.set_yticklabels(top8, fontsize=7.5)
            ax_int.set_title(r"Pairwise $|\Phi_{ij}|$ Heatmap")
            fig.colorbar(im, ax=ax_int, fraction=0.046)

        for idx_p, (fn, _) in enumerate(top_sh[:3]):
            ax_d = fig.add_subplot(gs[1, idx_p])
            fi = sr["feat_names"].index(fn)
            xv = sr["X"][:, fi]
            sv = sr["shap_oof"][:, fi]
            mf = np.isfinite(xv) & np.isfinite(sv)
            if np.count_nonzero(mf) > 50:
                q_edges = np.unique(np.percentile(xv[mf], np.linspace(2, 98, 25)))
                if len(q_edges) >= 3:
                    mids, means, stds = [], [], []
                    for bi in range(len(q_edges) - 1):
                        mb = mf & (xv >= q_edges[bi]) & (xv < q_edges[bi + 1])
                        if np.count_nonzero(mb) >= 10:
                            mids.append(float(np.median(xv[mb])))
                            means.append(float(np.mean(sv[mb])))
                            stds.append(float(np.std(sv[mb])))
                    ax_d.plot(mids, means, "o-", color="#d62728", lw=1.8, ms=4)
                    ax_d.fill_between(mids, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color="#d62728", alpha=0.18)
                    ax_d.axhline(0.0, color="k", ls="--", lw=1.0)
            ax_d.set_xlabel(fn)
            ax_d.set_ylabel("SHAP contribution")
            ax_d.set_title(f"SHAP Dependence Elbow: {fn}")
            ax_d.grid(alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "fig4_treeshap_summary_and_dependence_elbows.png"
    fig.savefig(p4)
    plt.close(fig)
    figs.append(p4.name)

    # Fig 5: Optuna Pareto Frontier vs Frozen WPs on (S_tot, B_tot_UL90)
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    pts = gate4["pareto_trials"]
    if pts:
        ax.scatter([r["B_tot_UL90"] for r in pts], [r["S_tot"] for r in pts], s=22, alpha=0.45, color="#7f7f7f", label="Optuna No-RedQ Trials")
    for r in gate5["master_rows"]:
        is_red = r["uses_redq"] == 1
        marker = "s" if is_red else "D"
        col = "#1f77b4" if is_red else "#d62728"
        ax.scatter([r["B_UL90"]], [r["S_tot"]], s=95, marker=marker, color=col, edgecolor="black", zorder=5)
        ax.annotate(r["label"], (r["B_UL90"], r["S_tot"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel(r"Total Background Upper Limit $B_{\mathrm{tot}}^{\mathrm{UL90}}$ (336 fb$^{-1}$)")
    ax.set_ylabel(r"Total Selected Fiducial $\nu_\mu$ Yield $S_{\mathrm{tot}}$ (336 fb$^{-1}$)")
    ax.set_title("Pareto Frontier: Stage 222 (with RedQ) vs Stage 223 No-RedQ WPs")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p5 = out_dir / "fig5_pareto_frontier_srec_vs_bul90.png"
    fig.savefig(p5)
    plt.close(fig)
    figs.append(p5.name)

    # Fig 6: ABCD DisCo, NegMirror kappa, R_trans, and CR-LowPz Rejection
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    rows_m = gate5["master_rows"]
    lbls_m = [r["label"] for r in rows_m]
    x_m = np.arange(len(rows_m))
    cols_m = ["#1f77b4" if r["uses_redq"] == 1 else "#d62728" for r in rows_m]

    for ax, key, title, ref_v, logy in [
        (axes[0, 0], "dCorr_u0u1", r"Weighted $(u_0, u_1)$ DisCo on CR-LowPz", 0.05, False),
        (axes[0, 1], "kappa_negmirror", r"Kin-SR Negative-Time Mirror $\hat{\kappa}$", 1.0, False),
        (axes[1, 0], "R_trans", r"Prompt Transfer Ratio $\mathcal{R}_{\mathrm{trans}}$ (SR / CR-Geom)", 1.0, False),
        (axes[1, 1], "CR_LowPz_rej", r"Neutrino-Free CR-LowPz Muon Rejection Factor", None, True),
    ]:
        vals = [r[key] if (r[key] is not None and math.isfinite(r[key])) else 0.0 for r in rows_m]
        ax.bar(x_m, vals, color=cols_m, alpha=0.85)
        if ref_v is not None:
            ax.axhline(ref_v, color="k", ls="--", lw=1.1)
        if logy and any(v > 0 for v in vals):
            ax.set_yscale("log")
        ax.set_xticks(x_m)
        ax.set_xticklabels(lbls_m, rotation=32, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p6 = out_dir / "fig6_abcd_disco_and_transfer_closure.png"
    fig.savefig(p6)
    plt.close(fig)
    figs.append(p6.name)

    # Fig 7: 30-Bin Cross-Section Precision & Systematic Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    ax1.bar(x_m - 0.18, [r["rel_xsec_stat_pct"] for r in rows_m], width=0.36, color="#aec7e8", label="Stat Unc (%)")
    ax1.bar(x_m + 0.18, [r["rel_xsec_tot_pct"] for r in rows_m], width=0.36, color=cols_m, label="Total 30-Bin XSec Unc (%)")
    for i, r in enumerate(rows_m):
        ax1.text(i + 0.18, r["rel_xsec_tot_pct"] + 0.06, f"{r['rel_xsec_tot_pct']:.3f}%", ha="center", fontsize=7.5, rotation=45)
    ax1.axhline(S222_REF_S0_XSEC_PCT, color="gray", ls="--", lw=1.1, label=f"S0 Ref ({S222_REF_S0_XSEC_PCT}%)")
    ax1.set_xticks(x_m)
    ax1.set_xticklabels(lbls_m, rotation=32, ha="right", fontsize=8)
    ax1.set_ylabel("Relative 30-Bin Total XSec Uncertainty [%]")
    ax1.set_title("30-Bin Cross-Section Precision: RedQ vs No-RedQ")
    ax1.set_ylim(0, max(r["rel_xsec_tot_pct"] for r in rows_m) * 1.22)
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    key_groups = ["Geant4_Albedo", "CaloNu_Geom_Emulsion", "Forward_Flux", "Timing_Calib", "ZoneB_Bkg", "Detector_Selection"]
    x_g = np.arange(len(key_groups))
    sel_lbls = [l for l in ("S0", "WP_Primary", "WP_NoRedQ_Raw40", "WP_NoRedQ_Comb1H", "WP_NoRedQ_BDTDistilled") if l in gate5["syst_breakdowns"]]
    bw = 0.8 / max(len(sel_lbls), 1)
    for ii, sl in enumerate(sel_lbls):
        sb = gate5["syst_breakdowns"][sl]
        ax2.bar(x_g + (ii - 0.5 * (len(sel_lbls) - 1)) * bw, [sb.get(g, 0.0) for g in key_groups], width=bw, label=sl)
    ax2.set_xticks(x_g)
    ax2.set_xticklabels([g.replace("_", "\n") for g in key_groups], fontsize=8)
    ax2.set_ylabel("Post-Fit Unfolded Yield Uncertainty [%]")
    ax2.set_title("30-Bin Systematic Group Breakdown")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p7 = out_dir / "fig7_30bin_xsec_precision_comparison.png"
    fig.savefig(p7)
    plt.close(fig)
    figs.append(p7.name)

    return figs


# ---------------------------------------------------------------------------
# 8. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier1-dir", type=Path, default=Path("/tmp/xcheng_s223_cache"),
                        help="Directory containing merged s223_vault_tier1_{data,fluka,genie}.root")
    parser.add_argument("--tier2-file", type=Path, default=Path("/tmp/xcheng_s223_cache/s223_tier2_phys_pilot.root"),
                        help="Merged Tier-2 Raw-PHYS pilot ROOT file")
    parser.add_argument("--bs-tof-params", type=Path,
                        default=REPO_DIR / "workbook/stage223_study/backscatter_tof/optimal_bs_tof_params.json")
    parser.add_argument("--tof-maps", type=Path,
                        default=REPO_DIR / "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json")
    parser.add_argument("--mc-calib", type=Path,
                        default=REPO_DIR / "AnalysisZipFramework/config/timing_calib/mc_timing_calib.json")
    parser.add_argument("--manifest", type=Path,
                        default=REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
    parser.add_argument("--out-dir", type=Path,
                        default=REPO_DIR / "workbook/stage223_study/noredq_bdt")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--likelihood-backend", choices=["auto", "native", "cupy", "scipy"], default="auto")
    parser.add_argument("--optuna-trials", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--skip-abcdisco", action="store_true", default=False)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())

    xgb_device, has_cupy, has_torch_cuda = probe_compute_devices(args.device)
    lik_backend = args.likelihood_backend
    lik_device = "cuda" if (lik_backend == "cupy" and has_cupy) else "cpu"
    print(
        f"=== Stage 223 WP-BDT Part 2 (Gates 1-5) ===\n"
        f"[Env] OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}, NUMBA={os.environ['NUMBA_NUM_THREADS']}, "
        f"xgb_device={xgb_device}, cupy_cuda={has_cupy}, torch_cuda={has_torch_cuda}, lik_backend={lik_backend}",
        flush=True,
    )

    # ── Load Tier-1 & Tier-2 + Gate 1 Hard Blinding Firewall ──────────────────
    data_agg = load_tier1_sample(args.tier1_dir / "s223_vault_tier1_data.root", "data", manifest)
    fluka_agg = load_tier1_sample(args.tier1_dir / "s223_vault_tier1_fluka.root", "fluka", manifest)
    genie_agg = load_tier1_sample(args.tier1_dir / "s223_vault_tier1_genie.root", "genie", manifest)
    t2_raw = load_tier2_pilot(args.tier2_file)

    blinding_check = assert_tier1_data_unblinded(data_agg["events"], label="active_tier1_data")
    blinding_check["n_raw_data_rows_checked"] = int(data_agg.get("n_blind_checked", blinding_check["n_checked"]))

    t2_join_stats = {
        "data": join_tier2_onto_tier1(data_agg["events"], t2_raw, sample_id_val=0),
        "fluka": join_tier2_onto_tier1(fluka_agg["events"], t2_raw, sample_id_val=1),
        "genie": join_tier2_onto_tier1(genie_agg["events"], t2_raw, sample_id_val=2),
    }
    del t2_raw
    gc.collect()
    print(f"[Gate 1 Tier-2 Join] {json.dumps(t2_join_stats)}", flush=True)

    # Era-MIP charge normalization & WP-BS Dual-Hypothesis backscatter observables
    mip_scales = compute_era_mip_scales(data_agg["events"], fluka_agg["events"])
    tof_helper = VetoNuTofSurfaceHelper(args.tof_maps, args.mc_calib, args.bs_tof_params)
    for samp_agg, skind, is_d in [(data_agg, "data", True), (fluka_agg, "fluka", False), (genie_agg, "genie", False)]:
        tof_helper.attach_cone75_and_backscatter(samp_agg["events"], sample_kind=skind)
        attach_derived_noredq_features(samp_agg["events"], mip_scales, is_data=is_d)

    g4_wmaps, _ = t5.build_genie_run_weights(manifest, t5.RUN3_GEOM_LUMI_FB)
    nom_run_w: dict[int, float] = {}
    for geom in t5.GEOM_TRIPLETS:
        nom_run_w.update(g4_wmaps[(geom, "FTFP_BERT")])
    w_genie_nom = np.zeros(len(genie_agg["events"]["run"]), dtype=np.float64)
    for rn, wt in nom_run_w.items():
        m_r = genie_agg["events"]["run"] == rn
        if np.any(m_r):
            w_genie_nom[m_r] = wt

    # ── Mandatory Stage-222 Parity Gate FIRST (M1: asserted BEFORE Gate 4 / No-RedQ!) ──
    bkg_eng = NoRedQBackgroundEngine(data_agg, fluka_agg, genie_agg["events"], w_genie_nom, mip_scales)
    s222_parity_res = evaluate_full_30bin_suite(
        list(S222_FROZEN_WPS), data_agg, genie_agg, bkg_eng, manifest,
        lik_backend=lik_backend, lik_device=lik_device, use_cupy=has_cupy, seed=args.seed,
        assert_s222_parity=True,
    )

    # ── Gate 2: CR-LowPz Domain-Shift & R_trans Audit ─────────────────────────
    gate2 = run_gate2_domain_shift_audit(
        data_agg["events"], fluka_agg["events"], xgb_device=xgb_device, seed=args.seed
    )
    write_tsv(args.out_dir / "domain_shift_audit_cr_lowpz.tsv", gate2["audit_rows"])

    # ── Gate 3: Stratified Monotonic GPU XGBoost + Native TreeSHAP + Tier-2 ───
    gate3 = run_gate3_bdt_and_treeshap(
        data_agg["events"], fluka_agg["events"], genie_agg["events"], w_genie_nom,
        gate2, xgb_device=xgb_device, use_cupy=has_cupy, seed=args.seed,
    )
    write_tsv(args.out_dir / "bdt_cv_and_tier2_comparison.tsv", gate3["cv_rows"])
    write_tsv(args.out_dir / "treeshap_feature_importance.tsv", gate3["shap_rows"])
    write_tsv(args.out_dir / "treeshap_top_interactions.tsv", gate3["inter_rows"])

    # ── Gate 4: Surrogate Distillation, Optuna Pareto, & 5 Frozen No-RedQ WPs ─
    gate4 = run_gate4_distillation_and_optuna(
        genie_agg["events"], w_genie_nom, bkg_eng, gate3,
        n_trials=args.optuna_trials, lik_backend=lik_backend, lik_device=lik_device,
        seed=args.seed, run_abcdisco=(not args.skip_abcdisco), has_torch_cuda=has_torch_cuda,
    )

    distilled_yaml = {
        "schema_version": 1,
        "note": "Stage 223 distilled No-reduced_charge working points (non-frozen reference artifact; frozen cuts_timing*.yaml untouched).",
        "wp_bs_dual_hypothesis_params": {
            "loaded_from_file": tof_helper.bs_loaded,
            "source_path": str(args.bs_tof_params),
            "alpha_x": tof_helper.alpha_x,
            "alpha_y": tof_helper.alpha_y,
            "r_center_mm": [tof_helper.x0_mm, tof_helper.y0_mm],
            "sigma_spat0_ns": tof_helper.sigma_spat0,
            "sigma_spat1_ns": tof_helper.sigma_spat1,
            "rho_spat": tof_helper.rho_spat,
        },
        "era_mip_scales": mip_scales,
        "working_points": {lbl: wp for lbl, wp in gate4["noredq_wps"]},
    }
    (args.out_dir / "distilled_noredq_wps.yaml").write_text(yaml.safe_dump(sanitize_json(distilled_yaml), sort_keys=False))

    # ── Gate 5: Full B1..B5 + 30-Bin Cross-Section Unfolding for No-RedQ WPs ──
    noredq_30bin = evaluate_full_30bin_suite(
        list(gate4["noredq_wps"]), data_agg, genie_agg, bkg_eng, manifest,
        lik_backend=lik_backend, lik_device=lik_device, use_cupy=has_cupy, seed=args.seed,
        assert_s222_parity=False,
    )
    gate5 = {
        "master_rows": s222_parity_res["master_rows"] + noredq_30bin["master_rows"],
        "b5_crosscheck_rows": s222_parity_res["b5_crosscheck_rows"] + noredq_30bin["b5_crosscheck_rows"],
        "syst_breakdowns": {**s222_parity_res["syst_breakdowns"], **noredq_30bin["syst_breakdowns"]},
        "parity": {
            **s222_parity_res["parity"],
            "sr_1hit_parity_audit": bkg_eng.sr_1hit_parity_audit,
            "noredq_fast_vs_frozen_max_abs_diff": noredq_30bin["parity"]["fast_vs_frozen_max_abs_diff"],
        },
    }
    write_tsv(args.out_dir / "master_wp_apples_to_apples_30bin.tsv", gate5["master_rows"])
    write_tsv(args.out_dir / "b5_multibcid_crosscheck.tsv", gate5["b5_crosscheck_rows"])

    # ── Generate All 7 Publication PNGs ───────────────────────────────────────
    figs = generate_all_figures(
        args.out_dir, data_agg["events"], fluka_agg["events"], genie_agg["events"],
        w_genie_nom, gate2, gate3, gate4, gate5,
    )

    wall_tot = time.perf_counter() - t_start
    summary = {
        "stage": "stage223_wp_bdt_noredq",
        "blinding_leaked_data": 0,
        "gate1_blinding_check": blinding_check,
        "env": {
            "omp_num_threads": os.environ["OMP_NUM_THREADS"],
            "numba_num_threads": os.environ["NUMBA_NUM_THREADS"],
            "xgb_device": xgb_device,
            "cupy_cuda": has_cupy,
            "torch_cuda": has_torch_cuda,
            "likelihood_backend": lik_backend,
        },
        "inputs": {
            "tier1_dir": str(args.tier1_dir),
            "tier2_file": str(args.tier2_file),
            "bs_tof_params": str(args.bs_tof_params),
            "bs_tof_params_loaded": tof_helper.bs_loaded,
        },
        "tier2_join_stats": t2_join_stats,
        "era_mip_scales": mip_scales,
        "gate2_domain_shift": {
            "frac_w10_data": gate2["frac_w10_data"],
            "frac_w10_fluka": gate2["frac_w10_fluka"],
            "w10_mismatch_ratio": gate2["w10_mismatch_ratio"],
            "quarantined_tier1": gate2["quarantined_tier1"],
            "strict_clean_tier1": gate2["strict_clean_tier1"],
            "clean_tier2": gate2["clean_tier2"],
            "dropped_for_adv_auc": gate2["dropped_for_adv_auc"],
            "adv_auc_full_with_width": gate2["adv_auc_full_with_width"],
            "adv_auc_quarantined": gate2["adv_auc_quarantined"],
            "adv_auc_strict_clean": gate2["adv_auc_strict_clean"],
            "rtrans_cuts": gate2["rtrans_cuts"],
            "data_only_bcid_diag": gate2["data_only_bcid_diag"],
        },
        "gate3_bdt_treeshap": {
            "n_cv_runs": len(gate3["cv_rows"]),
            "clean_feats": gate3["clean_feats"],
            "abcd_safe_feats": gate3["abcd_safe_feats"],
            "tier2_verdict_rows": gate3["tier2_verdict_rows"],
            "vault_v2_verdict": gate3["vault_v2_verdict"],
        },
        "gate4_distillation": {
            "n_optuna_trials": len(gate4["pareto_trials"]),
            "surrogate_rules": gate4["surrogate_rules"],
            "abcdisco": gate4["abcdisco"],
            "noredq_wps": {lbl: wp for lbl, wp in gate4["noredq_wps"]},
        },
        "gate5_parity_and_30bin": {
            "parity": gate5["parity"],
            "master_rows": gate5["master_rows"],
            "syst_breakdowns": gate5["syst_breakdowns"],
            "b5_crosscheck": gate5["b5_crosscheck_rows"],
        },
        "figures": figs,
        "wall_seconds": round(wall_tot, 2),
    }
    (args.out_dir / "noredq_bdt_summary.json").write_text(json.dumps(sanitize_json(summary), indent=2) + "\n")
    print(f"=== WP-BDT Part 2 COMPLETE in {wall_tot:.2f}s -> {args.out_dir} (blinding_leaked_data=0) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
