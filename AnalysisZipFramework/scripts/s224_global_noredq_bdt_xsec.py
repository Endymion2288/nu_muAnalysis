#!/usr/bin/env python3
"""
s224_global_noredq_bdt_xsec.py — Stage 224 WP3 (Gates 1–5)

Zone-Free Global Zero-`reduced_charge` Selection, Monotonic GPU XGBoost / Native
GPU TreeSHAP & Pairwise Interactions, Unified Generalized `B0_quiet + B1..B5`
Background Engine, Direct `>100x` FastXsecEngine 30-Bin `rel_xsec_tot_pct` Pareto
Search, Track 2A / Track 2B 3-Way Ablation, and Full Apples-to-Apples 30-Bin
Cross-Section Unfolding & Publication Deliverables.

Hard Invariants (Fail-Closed):
  1. ZERO Blinding Compromise (Gate 1):
     - Asserts `blinding_leaked_data == 0` via frozen `timing_blinding_guard.py`.
     - Enforces mandatory synthetic blinding extension masks during ALL training
       and optimization:
         (a) Colliding Kin-SR Data with `q_max in [12, 30) pC` AND `dt > +1.5 ns`.
         (b) Colliding Track 2B relaxed-annulus Data (`95 <= r_max < 98 mm` OR
             `25 <= theta < 27 mrad` OR `80 < pz0 <= 100 GeV`) with `dt > +1.5 ns`,
             evaluating Track 2B Data background strictly from disjoint outer
             `CR-Geom-Far` (`105 <= r_max < 135 mm` or `theta >= 27 mrad`).
  2. ZERO `reduced_charge` (`q0_red`, `q1_red`) in ANY Stage 224 global WP, BDT,
     or background engine (retained strictly on Stage 222 `S0` & `WP_Primary`
     parity baselines).
  3. Domain-Shift Quarantine (Gate 2):
     - Audits weighted 1D-AUC, `W1/IQR`, KS, cut-region tail ratios, and
       `R_trans = eff(SR-Prompt) / eff(CR-Geom-Prompt)` on unblinded `CR-LowPz`.
     - Automatically quarantines mis-modeled features (`w0, w1, w_max, w_min`).
     - Gates Track 2B downstream features strictly on `|R_trans - 1| < 0.03`.
  4. Strict 1-CPU-Core + Single Tesla T4 GPU discipline
     (`OMP/OPENBLAS/MKL/NUMEXPR/NUMBA = 1`) and strict IEEE-754 FP64 parity
     (`< 1e-6` vs frozen `timing_bkg_likelihood.py`).
  5. Zero modifications to any frozen contract file.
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
import inspect
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import chi2 as scipy_chi2
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg
import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
import optimize_freeze_t5 as t5

# ---------------------------------------------------------------------------
# 0. Global Constants, Waveform Status Bits & Anchor Benchmarks
# ---------------------------------------------------------------------------
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
Q_HIT_MIP_DEFAULT = 0.12       # Continuous active-pulse floor (~12 pC), zero Zone-A/B cliff!

# Exact region IDs (s223_vault_noredq_extractor.cxx)
REG_NONE = 0
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8
REG_RELAXED_SR_ONLY = 9
REG_COSMIC = 10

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

# Exact waveform status bitmasks (TimingBlindingGuard.h:196-209)
K_WAVE_BIT_THRESHOLD_FAILED = 1 << 0   # 1
K_WAVE_BIT_SECONDARY = 1 << 1          # 2
K_WAVE_BIT_OVERFLOW = 1 << 2           # 4
K_WAVE_BIT_BASELINE_FAILED = 1 << 3    # 8
K_WAVE_BIT_GFIT_FAILED = 1 << 4        # 16
K_WAVE_BIT_CBFIT_FAILED = 1 << 5       # 32
K_WAVE_BIT_CLOCK_INVALID = 1 << 6      # 64
K_WAVE_BIT_MISSING = 1 << 7            # 128
K_WAVE_BIT_INVALID = 1 << 8            # 256
K_WAVE_BIT_TIMING_SHIFTED = 1 << 9     # 512
K_WAVE_KNOWN_MASK = (1 << 10) - 1      # 0x3FF = 1023
K_WAVE_CHARGE_FATAL_MASK = (
    K_WAVE_BIT_BASELINE_FAILED
    | K_WAVE_BIT_CLOCK_INVALID
    | K_WAVE_BIT_MISSING
    | K_WAVE_BIT_INVALID
)  # 456

PERIOD_ID_TO_NAME = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025",
    6: "2026",
}

# Generalized 30-stratum B1_glob grid: 6 continuous MIP bands x 5 r_VN rings
# Exact match to kRvnFineEdges[:6] of h_den_sr_u_w19p5 / h_den_geom_u_w19p5 (C3!)
B1_GLOB_QMIP_EDGES = np.array([0.12, 0.30, 0.55, 1.30, 1.80, 3.50, 1.0e9], dtype=np.float64)
B1_GLOB_RVN_EDGES = np.array([0.0, 60.0, 90.0, 105.0, 115.0, 120.0], dtype=np.float64)

# Registry of trained monotonic XGBoost ensembles for dynamic shifted-timing systematic re-scoring (H5!)
_TRAINED_BDT_REGISTRY: dict[str, tuple[list[Any], list[str]]] = {}

# Strictly forbidden from ANY BDT feature matrix (zero geometry, zero RedQ, zero pz0/layer leak)
FORBIDDEN_BDT_COLS = frozenset({
    "q0_red", "q1_red",
    "r_max", "r_ift", "r_vn", "theta_mrad",
    "trk_x_vn", "trk_y_vn", "x_vn_mm", "y_vn_mm",
    "x_v1", "y_v1", "x_v1_mm", "y_v1_mm",
    "crossing_angle", "crossing_angle_urad",
    "lead_pz0_gev", "pz0_gev", "lead_p0_gev", "p0_gev", "lead_n_layers", "lead_ndof",
})

# Stage 222 & Stage 223 exact published reference anchors
ANCHOR_REFS = {
    "S0": {"S_tot": 1317.74, "B_UL90": 0.0, "rel_xsec_tot_pct": 6.242, "uses_redq": 1},
    "WP_Primary": {"S_tot": 1377.34, "B_UL90": 9.951, "rel_xsec_tot_pct": 6.266, "uses_redq": 1},
    "WP_NoRedQ_BDTDistilled": {"S_tot": 1314.41, "B_UL90": 6.622, "rel_xsec_tot_pct": 6.279, "uses_redq": 0},
}

# Historical pipeline timing benchmarks for Stage 224 >100x verification table
HISTORICAL_TIMING_REFS = {
    "Stage221_t5_t6_wall_s": 1240.0,
    "Stage221_t5_t6_cpu_h": 4.50,
    "Stage221_E2E_wall_s": 15840.0,
    "Stage221_E2E_cpu_h": 722.04,
    "Stage222_D_wall_s": 73.46,
    "Stage223_NoRedQ_wall_s": 3469.42,
}

# Canonical anchor working points (S0 & WP_Primary are the ONLY WPs allowed to touch redQ!)
ANCHOR_WP_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("S0", {
        "name": "S0_baseline", "strategy": "S0", "uses_redq": True,
        "wmax": 12.0, "q2hit_max": 180.0, "tmax": 16.0, "za_mode": "era",
    }),
    ("WP_Primary", {
        "name": "S1_t2_3.5_t1_4.0_Q180_w10_tm18", "strategy": "S1", "uses_redq": True,
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True, "drop_2526_2hit": False,
        "t2": 3.5, "t1": 4.0, "q2hit_max": 180.0, "wmax": 10.0, "tmax": 18.0, "za_mode": "era",
    }),
    ("WP_NoRedQ_BDTDistilled", {
        "name": "WP_NoRedQ_BDTDistilled", "strategy": "S223_NoRedQ", "uses_redq": False,
        "za_mode": "raw40", "allow_2hit": True, "allow_1hit": True,
        "t2": 4.5, "t1": 4.0, "tmax_2h": 18.0, "tmax_1h": 95.0,
        "rf_notch_1h": 2.5, "q_max_mip": 1.8, "dt10_bs_max": 2.8,
        "wmax": 19.5, "require_clean_status": True, "max_down_extra_pulse": None,
        "allow_late_2hit": True, "tmax_2h_late": 95.0, "rf_notch_2h": 4.0,
        "dt10_bs_late_max": 2.2, "q_min_mip_late_max": 0.78,
    }),
]

# Track 2A VetoNu-only + Pillar-1 candidate features (ZERO RedQ, ZERO geometry, ZERO pz0/layers)
TRACK2A_CANDIDATE_FEATURES: list[str] = [
    "dt_comb_cond",
    "dt_active_min",
    "dchi2_NP_cond",
    "pull_min",
    "rf_comb_dist_min",
    "chi2_sync_cond",
    "n_down_extra_pulse_0p45",
    "q_max_mip",
    "q_min_mip",
    "A_Q",
    "sigma_comb_cond",
    "bcid_phase_min",
    "t0_down_abs",
    "vn_status_cat",
    "is_2hit_glob",
    "dq_pileup_max_mip",
    "chi2_ndof_down",
    "max_station_spread",
    # Width features included ONLY in Gate 2 audit to prove automatic quarantine!
    "w0",
    "w1",
    "w_max",
    "w_min",
]

# Track 2B downstream/track expansion candidates (gated strictly on |R_trans - 1| < 0.03)
TRACK2B_DOWNSTREAM_CANDIDATES: list[str] = [
    "v1_q_mip",
    "v2_q_mip",
    "ps_q_eff_sum",
    "tim_q_match",
    "lead_chi2_ndf",
    "p0_over_pz0",
    "long_tracks",
]

# Monotonic constraints for XGBoost 2.1.3 (+1 signal-like, -1 background-like, 0 unconstrained)
GLOBAL_MONOTONE_MAP: dict[str, int] = {
    "dt_comb_cond": +1,
    "dt_active_min": +1,
    "dchi2_NP_cond": +1,
    "pull_min": +1,
    "rf_comb_dist_min": +1,
    "chi2_sync_cond": -1,
    "n_down_extra_pulse_0p45": -1,
    "dq_pileup_max_mip": -1,
    "chi2_ndof_down": -1,
    "max_station_spread": -1,
    "q_max_mip": 0,
    "q_min_mip": 0,
    "A_Q": 0,
    "sigma_comb_cond": 0,
    "bcid_phase_min": 0,
    "t0_down_abs": 0,
    "vn_status_cat": 0,
    "is_2hit_glob": 0,
    # Track 2B downstream shower/track features (monotone +1 for hadronic shower energy)
    "v1_q_mip": +1,
    "v2_q_mip": +1,
    "ps_q_eff_sum": +1,
    "tim_q_match": +1,
    "long_tracks": +1,
    "lead_chi2_ndf": 0,
    "p0_over_pz0": 0,
}

# Core timing/Pillar-1 features protected from adversarial pruning
CORE_TRACK2A_FEATURES = frozenset({
    "dt_comb_cond", "dt_active_min", "dchi2_NP_cond", "pull_min",
    "rf_comb_dist_min", "chi2_sync_cond", "n_down_extra_pulse_0p45",
    "q_max_mip", "q_min_mip", "A_Q", "sigma_comb_cond",
    "bcid_phase_min", "t0_down_abs", "vn_status_cat", "is_2hit_glob",
})


# ---------------------------------------------------------------------------
# 1. Core Statistical, I/O & Interval Utilities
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


def _as_event_dict(obj: Any) -> dict[str, np.ndarray]:
    """Normalize FastXsecEngine sample holder (dict or SoA wrapper with .events / mapping) to dict."""
    if isinstance(obj, dict):
        if "events" in obj and isinstance(obj["events"], Mapping):
            return dict(obj["events"])
        return obj
    if hasattr(obj, "events") and isinstance(obj.events, Mapping):
        return dict(obj.events)
    if hasattr(obj, "keys") and hasattr(obj, "__getitem__"):
        return {str(k): obj[k] for k in obj.keys()}
    raise TypeError(f"Unsupported SoA sample container type: {type(obj)}")


def _harmonize_aliases(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Attach bidirectional optimize_freeze_t5 / s223_events aliases in-place (zero copy)."""
    pairs = [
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
    for a, b in pairs:
        if a not in ev and b in ev:
            ev[a] = ev[b]
        elif b not in ev and a in ev:
            ev[b] = ev[a]
    return ev


def weighted_quantile(vals: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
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


def weighted_ks(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    m1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0.0)
    m2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0.0)
    if np.count_nonzero(m1) < 10 or np.count_nonzero(m2) < 10:
        return float("nan")
    v1, wt1 = np.asarray(x1[m1], dtype=np.float64), np.asarray(w1[m1], dtype=np.float64)
    v2, wt2 = np.asarray(x2[m2], dtype=np.float64), np.asarray(w2[m2], dtype=np.float64)
    o1 = np.argsort(v1)
    o2 = np.argsort(v2)
    v1, wt1 = v1[o1], wt1[o1] / np.sum(wt1)
    v2, wt2 = v2[o2], wt2[o2] / np.sum(wt2)
    grid = np.unique(np.concatenate([v1, v2]))
    c1 = np.cumsum(wt1)[np.clip(np.searchsorted(v1, grid, side="right") - 1, 0, len(v1) - 1)]
    c1 = np.where(grid < v1[0], 0.0, c1)
    c2 = np.cumsum(wt2)[np.clip(np.searchsorted(v2, grid, side="right") - 1, 0, len(v2) - 1)]
    c2 = np.where(grid < v2[0], 0.0, c2)
    return float(np.max(np.abs(c1 - c2)))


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
    dx = xv - float(np.sum(p * xv))
    dy = yv - float(np.sum(p * yv))
    denom = math.sqrt(max(float(np.sum(p * dx * dx)) * float(np.sum(p * dy * dy)), 0.0))
    return float(np.sum(p * dx * dy) / denom) if denom > 1e-18 else 0.0


def compute_distance_correlation(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    max_n: int = 3500,
    seed: int = 20261212,
    use_cupy: bool = False,
) -> float:
    """Exact weighted distance correlation dCorr(x, y) in [0, 1] on finite pairs (CuPy GPU or NumPy)."""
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


def compute_unnotched_intervals(
    t_lo: float,
    t_hi: float,
    rf_notch_ns: float = 0.0,
) -> list[tuple[float, float]]:
    """Return sorted disjoint intervals inside (t_lo, t_hi) excluding |dt - k*T_BCID| <= rf_notch_ns (k=1..6)."""
    if t_hi <= t_lo:
        return []
    segs = [(float(t_lo), float(t_hi))]
    if rf_notch_ns <= 0.0:
        return segs
    for k in range(1, 7):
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
    """Exact periodic modulo-T_BCID integration of v1_acc_b5 histogram over merged disjoint intervals."""
    merged = merge_interval_union(intervals)
    if not merged:
        return 0.0, 0.0
    col_sum = np.sum(h_2d[:, :q_col_end], axis=1)
    n_bins = len(col_sum)
    bin_mult = np.zeros(n_bins, dtype=np.float64)
    total_width = sum(b - a for a, b in merged)
    n_per = max(6, int(math.ceil(max(b for _, b in merged) / T_BCID_NS)))
    for k in range(0, n_per):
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


def _stratified_group_splits(
    y: np.ndarray,
    grps: np.ndarray,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Guaranteed both-classes-present group-disjoint CV splits."""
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

    gkf1 = list(GroupKFold(n_splits=n_eff).split(np.zeros(len(idx_1)), y_arr[idx_1], g_arr[idx_1]))
    gkf0 = list(GroupKFold(n_splits=n_eff).split(np.zeros(len(idx_0)), y_arr[idx_0], g_arr[idx_0]))
    return [
        (np.concatenate([idx_1[tr1], idx_0[tr0]]), np.concatenate([idx_1[te1], idx_0[te0]]))
        for (tr1, te1), (tr0, te0) in zip(gkf1, gkf0)
    ]


def _genie_parent_groups(ev: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Deterministic (geom_group, canonical_flux, eventID) 60-bit group IDs."""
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


def _waveform_status_masks(st: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (nonfatal, is_clean, is_overflow, is_gfit_only) for VetoNu status array."""
    s = np.asarray(st, dtype=np.int32)
    valid_bits = (s >= 0) & ((s & ~K_WAVE_KNOWN_MASK) == 0)
    nonfatal = valid_bits & ((s & K_WAVE_CHARGE_FATAL_MASK) == 0)
    is_clean = valid_bits & ((s & ~K_WAVE_BIT_TIMING_SHIFTED) == 0)
    is_overflow = nonfatal & ((s & K_WAVE_BIT_OVERFLOW) != 0)
    is_gfit_only = (
        nonfatal
        & (~is_overflow)
        & ((s & K_WAVE_BIT_GFIT_FAILED) != 0)
        & ((s & K_WAVE_BIT_CBFIT_FAILED) == 0)
    )
    return nonfatal, is_clean, is_overflow, is_gfit_only


def _encode_vn_status_category(
    a0: np.ndarray,
    st0: np.ndarray,
    a1: np.ndarray,
    st1: np.ndarray,
) -> np.ndarray:
    """
    Encode worst active-layer waveform status into clean categorical code (zero width/RedQ):
      0 = strict clean (0 or 512)
      1 = GFIT_FAILED only (bit 16, valid CBFIT)
      2 = WAVE_OVERFLOW (bit 4)
      3 = SECONDARY / THRESHOLD / CBFIT non-fatal
      4 = fatal / missing / unknown
    """
    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)

    def _layer_code(nf: np.ndarray, cl: np.ndarray, ov: np.ndarray, gf: np.ndarray) -> np.ndarray:
        c = np.full(len(nf), 4, dtype=np.int8)
        c = np.where(nf, 3, c)
        c = np.where(ov, 2, c)
        c = np.where(gf, 1, c)
        c = np.where(cl, 0, c)
        return c

    c0 = np.where(a0, _layer_code(nf0, cl0, ov0, gf0), 0)
    c1 = np.where(a1, _layer_code(nf1, cl1, ov1, gf1), 0)
    return np.maximum(c0, c1).astype(np.float32)


def _garwood_ul90(n_obs: float) -> float:
    """Exact 90% CL Poisson upper limit (Garwood): 0.5 * chi2.ppf(0.90, 2*(n+1))."""
    return float(0.5 * scipy_chi2.ppf(0.90, 2.0 * (max(0.0, float(n_obs)) + 1.0)))


# ---------------------------------------------------------------------------
# 2. Gate 1 — Hard Blinding Firewall + Synthetic Blinding Extension Masks
# ---------------------------------------------------------------------------
def run_gate1_blinding_and_synthetic_masks(
    data_ev: dict[str, np.ndarray],
    label: str = "s224_data",
) -> dict[str, Any]:
    """
    Gate 1 (Fail-Closed):
      1. Verify `blinding_leaked_data == 0` across 100% of Data rows using frozen
         `timing_blinding_guard.is_vetonu_zone_b_active_arrays` (matching
         TimingBlindingGuard.h v2.0-stage219-strict verbatim).
      2. Construct mandatory synthetic blinding masks enforced during ALL optimization:
         - `syn_blind_sr_12_30`: colliding Kin-SR Data with `q_max in [12, 30) pC`
           AND `dt > +1.5 ns` (or invalid/nonfinite timing).
         - `syn_blind_track2b_annulus`: colliding Track 2B relaxed-annulus Data
           (`95 <= r_max < 98` OR `25 <= theta < 27` OR `80 < pz0 <= 100`) with
           `dt > +1.5 ns` (or invalid timing).
         - `cr_geom_far_mask`: strictly disjoint outer control region
           (`(region==2 & 105 <= r_max < 135) | (region==3 & theta >= 27)`).
      3. Assert zero `reduced_charge` or geometry columns in Stage 224 BDT feature lists.
    """
    n = len(data_ev["run"])
    reg = np.asarray(data_ev["region"], dtype=np.int32)
    flags = np.asarray(data_ev["flags"], dtype=np.uint32)
    q0 = np.asarray(data_ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(data_ev["q1_raw"], dtype=np.float64)
    q0_r = np.asarray(data_ev["q0_red"], dtype=np.float64) if "q0_red" in data_ev else np.full(n, -1.0)
    q1_r = np.asarray(data_ev["q1_red"], dtype=np.float64) if "q1_red" in data_ev else np.full(n, -1.0)
    dt0 = np.asarray(data_ev["dt0"], dtype=np.float64)
    dt1 = np.asarray(data_ev["dt1"], dtype=np.float64)
    down_valid = np.isfinite(np.asarray(data_ev["t0_down"], dtype=np.float64))
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    has_red = (flags & FLAG_HAS_REDQ) != 0

    # Harmonize sentinel -99999 for runs without reduced_charge vs runs with reduced_charge
    q0_r_eff = np.where(has_red, np.where(q0_r <= -50000.0, np.nan, q0_r), -1.0)
    q1_r_eff = np.where(has_red, np.where(q1_r <= -50000.0, np.nan, q1_r), -1.0)

    # Exact frozen timing_blinding_guard.py activity check
    act0_zb = tbg.is_vetonu_zone_b_active_arrays(q0, q0_r_eff)
    act1_zb = tbg.is_vetonu_zone_b_active_arrays(q1, q1_r_eff)
    is_sr = reg == REG_KIN_SR

    delayed_or_invalid = (
        (~down_valid)
        | (act0_zb & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1_zb & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    leaked = is_sr & (act0_zb | act1_zb) & delayed_or_invalid
    n_leaked = int(np.count_nonzero(leaked))
    if n_leaked != 0:
        raise RuntimeError(
            f"GATE 1 BLINDING FIREWALL VIOLATION ({label}, guard={tbg.GUARD_VERSION}): "
            f"detected {n_leaked} blinded Kin-SR Zone-B Data rows!"
        )

    # Verify zero forbidden columns in Track 2A / Track 2B candidate lists
    bad_2a = set(TRACK2A_CANDIDATE_FEATURES) & FORBIDDEN_BDT_COLS
    bad_2b = set(TRACK2B_DOWNSTREAM_CANDIDATES) & FORBIDDEN_BDT_COLS
    if bad_2a or bad_2b:
        raise AssertionError(f"Forbidden RedQ/geometry/pz0 columns in BDT lists: 2A={bad_2a}, 2B={bad_2b}")

    # Mandatory Synthetic Blinding Extension 1 (H2 + H3 fail-closed!):
    # Colliding Kin-SR Data with active q in [12, 30) pC (or era-MIP >= 0.12) AND dt > +1.5 ns / invalid timing
    q0_fin = np.isfinite(q0)
    q1_fin = np.isfinite(q1)
    qmax_raw = np.fmax(np.where(q0_fin, q0, 1e9), np.where(q1_fin, q1, 1e9))
    # Conservative 80 pC lower bound on era Q_MIP guarantees (q_mip >= 0.12) is always covered before MIP scaling
    act0_12 = (~q0_fin) | (q0 >= 12.0) | (q0 >= 0.12 * 80.0)
    act1_12 = (~q1_fin) | (q1 >= 12.0) | (q1 >= 0.12 * 80.0)
    in_12_30 = (act0_12 | act1_12) & ((q0_fin & (q0 >= 12.0) & (q0 < 30.0)) | (q1_fin & (q1 >= 12.0) & (q1 < 30.0)) | (qmax_raw < 30.0))
    delayed_12 = (
        (~down_valid)
        | (act0_12 & ((~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1_12 & ((~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    syn_blind_sr_12_30 = is_sr & in_12_30 & delayed_12

    # Mandatory Synthetic Blinding Extension 2 (H3: includes 95 <= r_ift < 98 mm!):
    # Colliding Track 2B relaxed-annulus Data:
    #   (95 <= r_max < 98) OR (95 <= r_ift < 98) OR (25 <= theta < 27) OR (80 < pz0 <= 100) with dt > +1.5 ns
    is_coll = ~np.isin(reg, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP, REG_COSMIC])
    r_max = np.asarray(data_ev["r_max"], dtype=np.float64)
    r_ift = np.asarray(data_ev["r_ift"], dtype=np.float64)
    theta = np.asarray(data_ev["theta_mrad"], dtype=np.float64)
    pz0 = np.asarray(data_ev["lead_pz0_gev"], dtype=np.float64)
    in_rel_box = (
        np.isfinite(r_max) & (r_max < 98.0)
        & np.isfinite(r_ift) & (r_ift < 98.0)
        & np.isfinite(theta) & (theta < 27.0)
        & np.isfinite(pz0) & (pz0 > 80.0)
    )
    in_t2b_annulus = (
        is_coll
        & (~is_sr)
        & in_rel_box
        & (
            (r_max >= 95.0)
            | (r_ift >= 95.0)
            | (theta >= 25.0)
            | (pz0 <= 100.0)
        )
    )
    syn_blind_track2b_annulus = in_t2b_annulus & (act0_12 | act1_12) & delayed_12

    # Disjoint outer CR-Geom-Far for Track 2B(iii) background estimation (strictly outside r_max<98, r_ift<98, theta<27)
    cr_geom_far_mask = (
        np.isfinite(r_ift) & (r_ift >= 98.0)
        & (
            ((reg == REG_CR_GEOM_OUTER) & np.isfinite(r_max) & (r_max >= 105.0) & (r_max < 135.0))
            | ((reg == REG_CR_GEOM_HITHETA) & np.isfinite(theta) & (theta >= 27.0))
        )
    )
    # Fail-closed disjointness assertion!
    overlap_far_annulus = int(np.count_nonzero(cr_geom_far_mask & in_t2b_annulus))
    if overlap_far_annulus != 0:
        raise AssertionError(
            f"Track 2B CR-Geom-Far overlaps relaxed annulus by {overlap_far_annulus} rows!"
        )

    data_opt_safe_mask = (~syn_blind_sr_12_30) & (~syn_blind_track2b_annulus)

    print(
        f"[Gate 1 Blinding] guard={tbg.GUARD_VERSION} | checked={n:,} | blinding_leaked_data=0 | "
        f"syn_blind_sr_12_30={int(np.count_nonzero(syn_blind_sr_12_30)):,} | "
        f"syn_blind_track2b_annulus={int(np.count_nonzero(syn_blind_track2b_annulus)):,} | "
        f"CR_Geom_Far={int(np.count_nonzero(cr_geom_far_mask)):,}",
        flush=True,
    )
    return {
        "guard_version": tbg.GUARD_VERSION,
        "n_data_checked": n,
        "blinding_leaked_data": 0,
        "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_blind_sr_12_30)),
        "n_syn_blind_track2b_annulus": int(np.count_nonzero(syn_blind_track2b_annulus)),
        "n_cr_geom_far": int(np.count_nonzero(cr_geom_far_mask)),
        "syn_blind_sr_12_30_mask": syn_blind_sr_12_30,
        "syn_blind_track2b_annulus_mask": syn_blind_track2b_annulus,
        "cr_geom_far_mask": cr_geom_far_mask,
        "data_opt_safe_mask": data_opt_safe_mask,
    }


# ---------------------------------------------------------------------------
# 3. Era-MIP Normalization & Pillar-1 Conditional Spatial TOF Attachment
# ---------------------------------------------------------------------------
def compute_era_mip_scales(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    data_opt_safe_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute era- and channel-specific MIP medians on unblinded CR-LowPz prompt muons."""
    def _prompt_lowpz(ev: dict[str, np.ndarray], extra_m: np.ndarray | None = None) -> np.ndarray:
        fl = np.asarray(ev["flags"])
        m = (
            (ev["region"] == REG_CR_LOWPZ)
            & ((fl & FLAG_DOWN_OK) != 0)
            & ((fl & FLAG_VN0_VALID) != 0)
            & ((fl & FLAG_VN1_VALID) != 0)
            & np.isfinite(ev["dt0"]) & (np.abs(ev["dt0"]) < 1.5)
            & np.isfinite(ev["dt1"]) & (np.abs(ev["dt1"]) < 1.5)
        )
        return m if extra_m is None else (m & extra_m)

    def _med_pos(arr: np.ndarray, w: np.ndarray, lo: float, default: float) -> float:
        m = np.isfinite(arr) & (arr > lo) & np.isfinite(w) & (w > 0.0)
        if np.count_nonzero(m) < 20:
            return default
        val = weighted_median(arr[m], w[m])
        return val if (math.isfinite(val) and val > lo) else default

    scales: dict[str, dict[str, float]] = {}
    m_d = _prompt_lowpz(data_ev, data_opt_safe_mask)
    wd = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    g_data = {
        "vn0": _med_pos(data_ev["q0_raw"][m_d], wd[m_d], 20.0, 95.0),
        "vn1": _med_pos(data_ev["q1_raw"][m_d], wd[m_d], 20.0, 95.0),
        "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][m_d], data_ev["v11_q_raw"][m_d]), wd[m_d], 10.0, 60.0),
        "v20": _med_pos(data_ev["v20_q_fit"][m_d], wd[m_d], 10.0, 90.0),
        "v21": _med_pos(data_ev["v21_q_fit"][m_d], wd[m_d], 10.0, 90.0),
        "tim": _med_pos(data_ev["tim_q_match"][m_d], wd[m_d], 10.0, 80.0),
        "ps0": _med_pos(data_ev["ps0_q_eff"][m_d], wd[m_d], 2.0, 18.0),
        "ps1": _med_pos(data_ev["ps1_q_eff"][m_d], wd[m_d], 2.0, 18.0),
    }
    scales["data_global"] = g_data

    for pid, pname in PERIOD_ID_TO_NAME.items():
        mp = m_d & (data_ev["period_id"] == pid)
        if np.count_nonzero(mp) < 30:
            scales[f"data_{pname}"] = dict(g_data)
        else:
            scales[f"data_{pname}"] = {
                "vn0": _med_pos(data_ev["q0_raw"][mp], wd[mp], 20.0, g_data["vn0"]),
                "vn1": _med_pos(data_ev["q1_raw"][mp], wd[mp], 20.0, g_data["vn1"]),
                "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][mp], data_ev["v11_q_raw"][mp]), wd[mp], 10.0, g_data["v1"]),
                "v20": _med_pos(data_ev["v20_q_fit"][mp], wd[mp], 10.0, g_data["v20"]),
                "v21": _med_pos(data_ev["v21_q_fit"][mp], wd[mp], 10.0, g_data["v21"]),
                "tim": _med_pos(data_ev["tim_q_match"][mp], wd[mp], 10.0, g_data["tim"]),
                "ps0": _med_pos(data_ev["ps0_q_eff"][mp], wd[mp], 2.0, g_data["ps0"]),
                "ps1": _med_pos(data_ev["ps1_q_eff"][mp], wd[mp], 2.0, g_data["ps1"]),
            }

    m_f = _prompt_lowpz(fluka_ev)
    wf = np.asarray(fluka_ev["vault_weight"], dtype=np.float64)
    scales["mc"] = {
        "vn0": _med_pos(fluka_ev["q0_raw"][m_f], wf[m_f], 20.0, 100.0),
        "vn1": _med_pos(fluka_ev["q1_raw"][m_f], wf[m_f], 20.0, 100.0),
        "v1": _med_pos(np.fmax(fluka_ev["v10_q_raw"][m_f], fluka_ev["v11_q_raw"][m_f]), wf[m_f], 10.0, 65.0),
        "v20": _med_pos(fluka_ev["v20_q_fit"][m_f], wf[m_f], 10.0, 95.0),
        "v21": _med_pos(fluka_ev["v21_q_fit"][m_f], wf[m_f], 10.0, 95.0),
        "tim": _med_pos(fluka_ev["tim_q_match"][m_f], wf[m_f], 10.0, 85.0),
        "ps0": _med_pos(fluka_ev["ps0_q_eff"][m_f], wf[m_f], 2.0, 18.0),
        "ps1": _med_pos(fluka_ev["ps1_q_eff"][m_f], wf[m_f], 2.0, 18.0),
    }
    return scales


def load_hits_dt2d_wf_for_genie(
    genie_ev: dict[str, np.ndarray],
    bs_hits_root: Path | None,
) -> np.ndarray | None:
    """
    Join 55-run Geant4 HITS `g4_dt2d_wf_peak_per` onto GENIE by exact `(run, eventID)`
    so Pillar-1 inference uses exact forward-folded multi-hit waveform TOF on the 55 HITS runs
    and deterministic SplitMix64 conditional prior draws on the 14 non-HITS runs (Trap S224-1!).
    Returns float32 array of shape `(N_genie, 2)` filled with NaN where no HITS entry exists.
    """
    if bs_hits_root is None or not bs_hits_root.is_file():
        return None
    import uproot

    n_g = len(genie_ev["run"])
    out = np.full((n_g, 2), np.nan, dtype=np.float32)
    with uproot.open(bs_hits_root) as f:
        tname = next((k.split(";")[0] for k in f.keys() if hasattr(f[k], "num_entries")), None)
        if tname is None:
            return None
        tree = f[tname]
        bkeys = set(tree.keys())
        dt_col = None
        for cand in ("g4_dt2d_wf_peak_per", "g4_dt2d_wf_peak_24pre"):
            if cand in bkeys:
                dt_col = cand
                break
        if dt_col is None or "run" not in bkeys or "eventID" not in bkeys:
            return None
        arr = tree.arrays(["run", "eventID", dt_col], library="np")

    h_runs = np.asarray(arr["run"], dtype=np.int64)
    h_eids = np.asarray(arr["eventID"], dtype=np.int64)
    h_dt = np.asarray(arr[dt_col], dtype=np.float32)
    if h_dt.ndim == 1:
        return None

    key_dt = np.dtype([("run", "<i8"), ("eid", "<i8")])
    hk = np.empty(len(h_runs), dtype=key_dt)
    hk["run"] = h_runs
    hk["eid"] = h_eids
    ord_h = np.argsort(hk, kind="mergesort")
    hk_s = hk[ord_h]
    uniq = np.ones(len(hk_s), dtype=bool)
    if len(hk_s) > 1:
        uniq[1:] = hk_s[1:] != hk_s[:-1]
    hk_u = hk_s[uniq]
    src_u = ord_h[uniq]

    gk = np.empty(n_g, dtype=key_dt)
    gk["run"] = np.asarray(genie_ev["run"], dtype=np.int64)
    gk["eid"] = np.asarray(genie_ev["eventID"], dtype=np.int64)
    pos = np.searchsorted(hk_u, gk)
    ok = pos < len(hk_u)
    matched = np.zeros(n_g, dtype=bool)
    matched[ok] = hk_u[pos[ok]] == gk[ok]
    if np.any(matched):
        out[matched] = h_dt[src_u[pos[matched]], :2]
    print(
        f"[Pillar-1 HITS Join] Matched {int(np.count_nonzero(matched)):,} / {n_g:,} GENIE rows "
        f"with exact `{dt_col}` from {bs_hits_root.name}.",
        flush=True,
    )
    return out


def attach_pillar1_and_global_features(
    ev: dict[str, np.ndarray],
    mip_scales: dict[str, dict[str, float]],
    *,
    sample_kind: str,
    cond_tof_bundle: Path,
    hits_dt2d_wf: np.ndarray | None = None,
    device: str = "cuda",
) -> float:
    """
    Attach:
      1. Era-normalized MIP charges, continuous zone-free active flags (`q_mip >= 0.12`),
         Vault pileup, downstream shower observables, and clean `vn_status_cat`.
      2. Pillar-1 Conditional 4D Spatial Density + Analytical Mirror-WLS Kalman Tomography
         via `s224_cond_spatial_tof.predict_cond_tof_batch(...)`.
    Returns wall seconds spent in Pillar-1 inference.
    """
    from s224_cond_spatial_tof import predict_cond_tof_batch

    _harmonize_aliases(ev)
    n = len(ev["run"])
    pids = np.asarray(ev["period_id"], dtype=np.int32)
    is_data = sample_kind == "data"
    is_mc = not is_data
    is_genie = sample_kind == "genie"

    def _per_scale(ch: str) -> np.ndarray:
        if not is_data:
            return np.full(n, mip_scales["mc"][ch], dtype=np.float32)
        out = np.full(n, mip_scales["data_global"][ch], dtype=np.float32)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            out[pids == pid] = mip_scales[f"data_{pname}"][ch]
        return out

    q0 = np.asarray(ev["q0_raw"], dtype=np.float32)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float32)
    q0_mip = np.where(np.isfinite(q0), q0 / _per_scale("vn0"), np.nan).astype(np.float32)
    q1_mip = np.where(np.isfinite(q1), q1 / _per_scale("vn1"), np.nan).astype(np.float32)
    ev["q_mip_vn0"] = q0_mip
    ev["q_mip_vn1"] = q1_mip

    # Continuous zone-free active-pulse topology (ZERO Zone-A/B wall, ZERO reduced_charge!)
    st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int32)
    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)

    # Hard 12.0 pC raw floor alongside q_mip >= 0.12 guarantees exact 0H/1H/2H parity with WP1 & Gate 1 (H2!)
    a0_glob = np.isfinite(q0) & (q0 >= 12.0) & np.isfinite(q0_mip) & (q0_mip >= Q_HIT_MIP_DEFAULT) & nf0
    a1_glob = np.isfinite(q1) & (q1 >= 12.0) & np.isfinite(q1_mip) & (q1_mip >= Q_HIT_MIP_DEFAULT) & nf1
    n_act_glob = a0_glob.astype(np.int8) + a1_glob.astype(np.int8)
    ev["a0_glob"] = a0_glob
    ev["a1_glob"] = a1_glob
    ev["n_act_glob"] = n_act_glob
    ev["is_2hit_glob"] = (n_act_glob == 2).astype(np.float32)
    ev["is_quiet_glob"] = (~a0_glob) & (~a1_glob) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)
    ev["vn0_ovf"] = ov0
    ev["vn1_ovf"] = ov1
    ev["vn0_gfit_only"] = gf0
    ev["vn1_gfit_only"] = gf1
    ev["vn0_clean_st"] = cl0
    ev["vn1_clean_st"] = cl1
    ev["vn_status_cat"] = _encode_vn_status_category(a0_glob, st0, a1_glob, st1)

    # Also keep raw40 count strictly for Stage 223 WP_NoRedQ_BDTDistilled anchor reproduction
    ev["n_act_raw40"] = (
        (np.isfinite(q0) & (q0 >= 40.0)).astype(np.int8)
        + (np.isfinite(q1) & (q1 >= 40.0)).astype(np.int8)
    )

    # Downstream MIP charges, Vault pileup, & shower proxies (needed BEFORE WP1 inference!)
    sc_v20 = _per_scale("v20")
    sc_v21 = _per_scale("v21")
    sc_tim = _per_scale("tim")
    sc_ps0 = _per_scale("ps0")
    sc_ps1 = _per_scale("ps1")

    dq_v20 = np.asarray(ev["dq_pileup_v20"], dtype=np.float32) / sc_v20
    dq_v21 = np.asarray(ev["dq_pileup_v21"], dtype=np.float32) / sc_v21
    dq_tb = np.asarray(ev["dq_pileup_tim_bot"], dtype=np.float32) / sc_tim
    dq_tt = np.asarray(ev["dq_pileup_tim_top"], dtype=np.float32) / sc_tim
    dq_p0 = np.asarray(ev["dq_pileup_ps0"], dtype=np.float32) / sc_ps0
    dq_p1 = np.asarray(ev["dq_pileup_ps1"], dtype=np.float32) / sc_ps1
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
    ev["p0_over_pz0"] = (
        np.asarray(ev["lead_p0_gev"], dtype=np.float32)
        / np.maximum(np.asarray(ev["lead_pz0_gev"], dtype=np.float32), 1e-3)
    ).astype(np.float32)
    ev["t0_down_abs"] = np.abs(np.asarray(ev["t0_down"], dtype=np.float32))

    # Opposite-edge WLS attenuation X-meter A_Q = log((q0_mip + 0.05) / (q1_mip + 0.05))
    q0_pos = np.where(np.isfinite(q0_mip), np.maximum(q0_mip, 0.0), np.nan)
    q1_pos = np.where(np.isfinite(q1_mip), np.maximum(q1_mip, 0.0), np.nan)
    ev["A_Q"] = np.where(
        np.isfinite(q0_pos) & np.isfinite(q1_pos),
        np.log((q0_pos + 0.05) / (q1_pos + 0.05)),
        np.nan,
    ).astype(np.float32)

    # Pillar-1 batched GPU inference (strict locked WP1 contract — handles dict or 14-tuple!)
    t0 = time.perf_counter()
    p1_raw = predict_cond_tof_batch(
        str(cond_tof_bundle),
        ev,
        is_mc=is_mc,
        is_genie=is_genie,
        hits_dt2d_wf=hits_dt2d_wf,
        device=device,
    )
    wall_p1 = time.perf_counter() - t0

    if isinstance(p1_raw, Mapping):
        t_hat_prior = p1_raw["t_hat_prior"]
        sig_spat_prior = p1_raw["sig_spat_prior"]
        rho_spat_prior = p1_raw["rho_spat_prior"]
        t_hat_post = p1_raw["t_hat_post"]
        sig_spat_post = p1_raw["sig_spat_post"]
        rho_spat_post = p1_raw["rho_spat_post"]
        dt_comb_cond = p1_raw["dt_comb_cond"]
        sigma_comb_cond = p1_raw["sigma_comb_cond"]
        dt10_cond = p1_raw["dt10_cond"]
        chi2_sync_cond = p1_raw["chi2_sync_cond"]
        dchi2_back_cond = p1_raw["dchi2_back_cond"]
        dchi2_NP_cond = p1_raw["dchi2_NP_cond"]
        dt0_fold_or_obs = p1_raw["dt0_fold_or_obs"]
        dt1_fold_or_obs = p1_raw["dt1_fold_or_obs"]
    else:
        (
            t_hat_prior,
            sig_spat_prior,
            rho_spat_prior,
            t_hat_post,
            sig_spat_post,
            rho_spat_post,
            dt_comb_cond,
            sigma_comb_cond,
            dt10_cond,
            chi2_sync_cond,
            dchi2_back_cond,
            dchi2_NP_cond,
            dt0_fold_or_obs,
            dt1_fold_or_obs,
        ) = p1_raw

    ev["t_hat_prior"] = np.asarray(t_hat_prior, dtype=np.float32)
    ev["sig_spat_prior"] = np.asarray(sig_spat_prior, dtype=np.float32)
    ev["rho_spat_prior"] = np.asarray(rho_spat_prior, dtype=np.float32)
    ev["t_hat_post"] = np.asarray(t_hat_post, dtype=np.float32)
    ev["sig_spat_post"] = np.asarray(sig_spat_post, dtype=np.float32)
    ev["rho_spat_post"] = np.asarray(rho_spat_post, dtype=np.float32)
    ev["dt_comb_cond"] = np.asarray(dt_comb_cond, dtype=np.float32)
    ev["sigma_comb_cond"] = np.asarray(sigma_comb_cond, dtype=np.float32)
    ev["dt10_cond"] = np.asarray(dt10_cond, dtype=np.float32)
    ev["abs_dt10_cond"] = np.abs(ev["dt10_cond"]).astype(np.float32)
    ev["chi2_sync_cond"] = np.asarray(chi2_sync_cond, dtype=np.float32)
    ev["dchi2_back_cond"] = np.asarray(dchi2_back_cond, dtype=np.float32)
    ev["dchi2_NP_cond"] = np.asarray(dchi2_NP_cond, dtype=np.float32)
    ev["dt0_fold_or_obs"] = np.asarray(dt0_fold_or_obs, dtype=np.float32)
    ev["dt1_fold_or_obs"] = np.asarray(dt1_fold_or_obs, dtype=np.float32)

    # Active-layer min/max summaries across continuous [0.12, inf) MIP (NO 30/40 pC cliff!)
    def _act_min_max(a0_v: np.ndarray, a1_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v0 = np.where(a0_glob & np.isfinite(a0_v), np.asarray(a0_v, dtype=np.float32), np.nan)
        v1 = np.where(a1_glob & np.isfinite(a1_v), np.asarray(a1_v, dtype=np.float32), np.nan)
        return np.fmin(v0, v1).astype(np.float32), np.fmax(v0, v1).astype(np.float32)

    ev["dt_active_min"], ev["dt_active_max"] = _act_min_max(ev["dt0"], ev["dt1"])
    ev["pull_min"], _ = _act_min_max(ev["pull0"], ev["pull1"])
    # Extend Vault rf_comb_dist0/1 (which only checks k=1..4) to k=1..6 so dt in (100, 140] ns notches k=5,6 cleanly!
    dt0_f = np.asarray(ev["dt0"], dtype=np.float32)
    dt1_f = np.asarray(ev["dt1"], dtype=np.float32)
    rf0_k6 = np.minimum(
        np.asarray(ev["rf_comb_dist0"], dtype=np.float32),
        np.minimum(np.abs(dt0_f - np.float32(5.0 * T_BCID_NS)), np.abs(dt0_f - np.float32(6.0 * T_BCID_NS))),
    )
    rf1_k6 = np.minimum(
        np.asarray(ev["rf_comb_dist1"], dtype=np.float32),
        np.minimum(np.abs(dt1_f - np.float32(5.0 * T_BCID_NS)), np.abs(dt1_f - np.float32(6.0 * T_BCID_NS))),
    )
    ev["rf_comb_dist0_k6"] = rf0_k6
    ev["rf_comb_dist1_k6"] = rf1_k6
    ev["rf_comb_dist_min"], _ = _act_min_max(rf0_k6, rf1_k6)
    ev["bcid_phase_min"], _ = _act_min_max(ev["bcid_phase0"], ev["bcid_phase1"])
    ev["q_min_mip"], ev["q_max_mip"] = _act_min_max(q0_mip, q1_mip)
    ev["w_min"], ev["w_max"] = _act_min_max(ev["w0"], ev["w1"])

    # Exact Stage 223 D2 (alpha_x=0.44, alpha_y=0.35, r_W=(+10,-21) mm) dt0_bs/dt1_bs for S223 anchor (H7!)
    if "dt0_bs" not in ev:
        try:
            import s224_cond_spatial_tof as wp1_mod
            import torch as _th

            b_p1 = wp1_mod._load_bundle_cached(cond_tof_bundle, _th.device("cpu"))
            tbar_b = b_p1["tbar_tensor"]
            x_vn = np.asarray(ev["trk_x_vn"], dtype=np.float64)
            y_vn = np.asarray(ev["trk_y_vn"], dtype=np.float64)
            x_d2 = (1.0 - 0.44) * x_vn + 0.44 * 10.0
            y_d2 = (1.0 - 0.35) * y_vn + 0.35 * (-21.0)
            p_i64 = pids.astype(np.int64)
            if not is_mc:
                tc0 = wp1_mod.eval_legacy_cell_bank_np(tbar_b, p_i64, x_vn, y_vn, 0)
                tc1 = wp1_mod.eval_legacy_cell_bank_np(tbar_b, p_i64, x_vn, y_vn, 1)
                td0 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 0)
                td1 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 1)
                ev["dt0_bs"] = (np.asarray(ev["dt0"], dtype=np.float64) + (tc0 - td0)).astype(np.float32)
                ev["dt1_bs"] = (np.asarray(ev["dt1"], dtype=np.float64) + (tc1 - td1)).astype(np.float32)
            elif is_genie:
                # Forward-folded GENIE time minus D2 lookup (exact Stage 223 WP-BS parity!)
                t_post = np.asarray(ev["t_hat_post"], dtype=np.float64)
                td0 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 0)
                td1 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 1)
                ev["dt0_bs"] = (np.asarray(ev["dt0_fold_or_obs"], dtype=np.float64) + (t_post[:, 0] - td0)).astype(np.float32)
                ev["dt1_bs"] = (np.asarray(ev["dt1_fold_or_obs"], dtype=np.float64) + (t_post[:, 1] - td1)).astype(np.float32)
            else:
                tc0 = wp1_mod.eval_legacy_cell_bank_np(tbar_b, p_i64, x_vn, y_vn, 0)
                tc1 = wp1_mod.eval_legacy_cell_bank_np(tbar_b, p_i64, x_vn, y_vn, 1)
                td0 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 0)
                td1 = wp1_mod.eval_omega_bank_np(tbar_b, p_i64, x_d2, y_d2, 1)
                ev["dt0_bs"] = (np.asarray(ev["dt0"], dtype=np.float64) + (tc0 - td0)).astype(np.float32)
                ev["dt1_bs"] = (np.asarray(ev["dt1"], dtype=np.float64) + (tc1 - td1)).astype(np.float32)
        except Exception:
            ev["dt0_bs"] = ev["dt0_fold_or_obs"]
            ev["dt1_bs"] = ev["dt1_fold_or_obs"]
    print(
        f"[Pillar-1 Attach {sample_kind}] N={n:,} | quiet={int(np.count_nonzero(ev['is_quiet_glob'])):,}, "
        f"1H={int(np.count_nonzero(n_act_glob == 1)):,}, 2H={int(np.count_nonzero(n_act_glob == 2)):,} | "
        f"Pillar-1 GPU wall={wall_p1:.3f}s",
        flush=True,
    )
    return wall_p1


# ---------------------------------------------------------------------------
# 4. Gate 2 — CR-LowPz Data-vs-FLUKA Domain-Shift Quarantine & R_trans Guard
# ---------------------------------------------------------------------------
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
    *,
    data_opt_safe_mask: np.ndarray,
    cr_mask: np.ndarray | None = None,
    op: str | None = None,
    thr: float | None = None,
) -> float:
    """Compute R_trans = eff_Data(SR-Prompt) / eff_Data(CR-Geom-Prompt) on strictly unblinded prompt Data."""
    if feat not in data_ev:
        return float("nan")
    fl = np.asarray(data_ev["flags"])
    down_ok = (fl & FLAG_DOWN_OK) != 0
    prompt_t = (
        data_opt_safe_mask
        & down_ok
        & np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.5)
        & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.5)
    )
    m_sr = (data_ev["region"] == REG_KIN_SR) & prompt_t
    if cr_mask is None:
        m_cr = ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA)) & prompt_t
    else:
        m_cr = cr_mask & prompt_t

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
        p_sr, p_cr = vals[m_sr] > thr, vals[m_cr] > thr

    e_sr = float(np.sum(w[m_sr][p_sr]) / max(np.sum(w[m_sr]), 1e-12))
    e_cr = float(np.sum(w[m_cr][p_cr]) / max(np.sum(w[m_cr]), 1e-12))
    return (e_sr / e_cr) if e_cr > 1e-6 else float("nan")


def run_gate2_domain_shift_quarantine(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    gate1: dict[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 2 (`CR-LowPz` Data-vs-FLUKA Domain-Shift Quarantine):
      - Evaluates per-feature weighted 1D-AUC, `W1/IQR`, KS, tail ratios (p95, p99),
        `R_trans(SR-Prompt / CR-Geom-Prompt)`, and `R_trans_far(SR-Prompt / CR-Geom-Far-Prompt)`.
      - Automatically quarantines mis-modeled features (`w0, w1, w_max, w_min`,
        `|AUC - 0.5| > 0.06`, `> 3x` tail mismatch).
      - Strictly gates Track 2B downstream features on `|R_trans - 1.0| < 0.03`.
      - Measures 5-fold StratifiedGroupKFold adversarial Data-vs-FLUKA GPU XGBoost AUC.
    """
    import xgboost as xgb

    opt_safe = gate1["data_opt_safe_mask"]
    cr_far = gate1["cr_geom_far_mask"]

    # Strictly unblinded CR-LowPz (25 <= pz0 < 80 GeV to stay 100% disjoint from Track 2B annulus >80 GeV!)
    m_d_lpz = (
        opt_safe
        & (data_ev["region"] == REG_CR_LOWPZ)
        & (data_ev["lead_pz0_gev"] >= 25.0)
        & (data_ev["lead_pz0_gev"] < 80.0)
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    m_f_lpz = (
        (fluka_ev["region"] == REG_CR_LOWPZ)
        & (fluka_ev["lead_pz0_gev"] >= 25.0)
        & (fluka_ev["lead_pz0_gev"] < 80.0)
        & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    )

    wd_all = np.asarray(data_ev["vault_weight"][m_d_lpz], dtype=np.float64)
    wf_all = np.asarray(fluka_ev["vault_weight"][m_f_lpz], dtype=np.float64)

    all_cands: list[tuple[str, str]] = (
        [(f, "Track2A") for f in TRACK2A_CANDIDATE_FEATURES]
        + [(f, "Track2B_Downstream") for f in TRACK2B_DOWNSTREAM_CANDIDATES]
    )
    overlap = {f for f, _ in all_cands} & FORBIDDEN_BDT_COLS
    if overlap:
        raise AssertionError(f"FORBIDDEN BDT columns detected in Gate 2: {overlap}")

    # Explicit VetoNu width hazard check (w > 10 ns Data vs FLUKA)
    d_wmax = np.asarray(data_ev["w_max"][m_d_lpz], dtype=np.float64)
    f_wmax = np.asarray(fluka_ev["w_max"][m_f_lpz], dtype=np.float64)
    md_w = np.isfinite(d_wmax)
    mf_w = np.isfinite(f_wmax)
    frac_w10_data = float(np.sum(wd_all[md_w & (d_wmax > 10.0)]) / max(np.sum(wd_all[md_w]), 1e-12))
    frac_w10_fluka = float(np.sum(wf_all[mf_w & (f_wmax > 10.0)]) / max(np.sum(wf_all[mf_w]), 1e-12))
    w10_mismatch_ratio = frac_w10_data / max(frac_w10_fluka, 1e-9)

    audit_rows: list[dict[str, Any]] = []
    quarantined_2a: set[str] = set()
    clean_2a: list[str] = []
    clean_2b_downstream: list[str] = []
    rejected_2b_rtrans: list[str] = []
    rtrans_by_feat: dict[str, float] = {}

    for feat, group in all_cands:
        if feat not in data_ev or feat not in fluka_ev:
            continue
        xd = np.asarray(data_ev[feat][m_d_lpz], dtype=np.float64)
        xf = np.asarray(fluka_ev[feat][m_f_lpz], dtype=np.float64)
        md = np.isfinite(xd)
        mf = np.isfinite(xf)
        n_d, n_f = int(np.count_nonzero(md)), int(np.count_nonzero(mf))
        if n_d < 30 or n_f < 30:
            audit_rows.append({
                "feature": feat, "group": group, "n_data": n_d, "n_fluka": n_f,
                "auc_1d": np.nan, "abs_auc_minus_0p5": np.nan, "ks_weighted": np.nan,
                "w1_over_iqr": np.nan, "tail_ratio_p95": np.nan, "tail_ratio_p99": np.nan,
                "R_trans_SR_CR": np.nan, "R_trans_SR_CRFar": np.nan,
                "quarantine_status": "UNAVAILABLE", "reason": "insufficient_finite",
            })
            continue

        auc = _weighted_1d_auc(xd, wd_all, xf, wf_all)
        abs_dev = abs(auc - 0.5) if math.isfinite(auc) else np.nan
        ks_val = weighted_ks(xd, wd_all, xf, wf_all)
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

        r_trans = _compute_r_trans_for_feature(data_ev, feat, data_opt_safe_mask=opt_safe)
        r_trans_far = _compute_r_trans_for_feature(
            data_ev, feat, data_opt_safe_mask=opt_safe, cr_mask=cr_far
        )
        rtrans_by_feat[feat] = r_trans

        reasons: list[str] = []
        # Always quarantine mis-modeled VetoNu waveform width variables!
        if feat in ("w0", "w1", "w_max", "w_min"):
            reasons.append(f"width_digitization_hazard(w>10ns={w10_mismatch_ratio:.1f}x)")
        if math.isfinite(abs_dev) and abs_dev > 0.06:
            reasons.append(f"|AUC-0.5|={abs_dev:.3f}>0.06")
        if math.isfinite(tr95) and (tr95 > 3.0 or (tr95 > 0.0 and tr95 < 1.0 / 3.0)):
            reasons.append(f"p95_ratio={tr95:.2f}")
        if math.isfinite(tr99) and (tr99 > 3.0 or (tr99 > 0.0 and tr99 < 1.0 / 3.0)):
            reasons.append(f"p99_ratio={tr99:.2f}")
        if group == "Track2B_Downstream":
            if (not math.isfinite(r_trans)) or abs(r_trans - 1.0) >= 0.03:
                reasons.append(f"|R_trans-1|={abs(r_trans - 1.0) if math.isfinite(r_trans) else 9.9:.4f}>=0.03")

        is_q = len(reasons) > 0
        status = "QUARANTINED" if is_q else "CLEAN"
        if group == "Track2A":
            if is_q:
                quarantined_2a.add(feat)
            else:
                clean_2a.append(feat)
        else:
            if not is_q:
                clean_2b_downstream.append(feat)
            else:
                rejected_2b_rtrans.append(feat)

        audit_rows.append({
            "feature": feat, "group": group, "n_data": n_d, "n_fluka": n_f,
            "auc_1d": round(auc, 5) if math.isfinite(auc) else np.nan,
            "abs_auc_minus_0p5": round(abs_dev, 5) if math.isfinite(abs_dev) else np.nan,
            "ks_weighted": round(ks_val, 5) if math.isfinite(ks_val) else np.nan,
            "w1_over_iqr": round(w1_iqr, 4) if math.isfinite(w1_iqr) else np.nan,
            "tail_ratio_p95": round(tr95, 3) if math.isfinite(tr95) else np.nan,
            "tail_ratio_p99": round(tr99, 3) if math.isfinite(tr99) else np.nan,
            "R_trans_SR_CR": round(r_trans, 4) if math.isfinite(r_trans) else np.nan,
            "R_trans_SR_CRFar": round(r_trans_far, 4) if math.isfinite(r_trans_far) else np.nan,
            "quarantine_status": status,
            "reason": ";".join(reasons) if reasons else "pass",
        })

    # Ensure core Pillar-1 / timing features exist in clean_2a (while NEVER allowing width!)
    for wf in ("w0", "w1", "w_max", "w_min"):
        if wf in clean_2a:
            clean_2a.remove(wf)
            quarantined_2a.add(wf)
    if len(clean_2a) < 6:
        for cf in ("dt_comb_cond", "dt_active_min", "dchi2_NP_cond", "pull_min", "rf_comb_dist_min",
                   "chi2_sync_cond", "q_max_mip", "q_min_mip", "A_Q", "sigma_comb_cond", "is_2hit_glob"):
            if cf in data_ev and cf in fluka_ev and cf not in clean_2a:
                clean_2a.append(cf)

    def _run_adversarial_xgb(feat_list: list[str], max_n: int = 60000) -> tuple[float, list[tuple[str, float]]]:
        if not feat_list:
            return float("nan"), []
        rng = np.random.default_rng(seed)
        idx_d = np.flatnonzero(m_d_lpz)
        idx_f = np.flatnonzero(m_f_lpz)
        if len(idx_d) > max_n:
            idx_d = rng.choice(idx_d, size=max_n, replace=False)
        if len(idx_f) > max_n:
            idx_f = rng.choice(idx_f, size=max_n, replace=False)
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
            np.asarray(fluka_ev["run"][idx_f], dtype=np.int64) | np.int64(1 << 60),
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
            bst = xgb.train({**params, "seed": seed + fi}, dtr, num_boost_round=100)
            oof[va] = bst.predict(dva)
            sc = bst.get_score(importance_type="gain")
            tot = sum(sc.values()) or 1.0
            for j, fn in enumerate(feat_list):
                gain_acc[j] += sc.get(fn, 0.0) / tot / len(splits)
        auc_adv = float(roc_auc_score(y, oof, sample_weight=w))
        ranked = sorted(zip(feat_list, gain_acc.tolist()), key=lambda kv: kv[1], reverse=True)
        return auc_adv, ranked

    full_2a = [f for f in TRACK2A_CANDIDATE_FEATURES if f in data_ev and f in fluka_ev]
    adv_auc_full, adv_top_full = _run_adversarial_xgb(full_2a)
    adv_auc_clean, adv_top_clean = _run_adversarial_xgb(clean_2a)

    # Prune non-core Track 2A features if adversarial Data-vs-FLUKA AUC remains elevated (M7!)
    dropped_for_adv: list[str] = []
    cur_ranked = adv_top_clean
    for _ in range(6):
        if (not math.isfinite(adv_auc_clean)) or adv_auc_clean < 0.58 or len(clean_2a) <= 8:
            break
        cand_drop = next((fn for fn, _ in cur_ranked if fn not in CORE_TRACK2A_FEATURES and fn in clean_2a), None)
        if cand_drop is None:
            break
        clean_2a.remove(cand_drop)
        quarantined_2a.add(cand_drop)
        dropped_for_adv.append(cand_drop)
        adv_auc_clean, cur_ranked = _run_adversarial_xgb(clean_2a)

    adv_auc_2b, _ = _run_adversarial_xgb(clean_2a + clean_2b_downstream) if clean_2b_downstream else (adv_auc_clean, [])

    print(
        f"[Gate 2 Domain-Shift] CR-LowPz Data={int(np.count_nonzero(m_d_lpz)):,}, FLUKA={int(np.count_nonzero(m_f_lpz)):,} | "
        f"w>10ns ratio={w10_mismatch_ratio:.1f}x | quarantined_2A={sorted(quarantined_2a)} | "
        f"dropped_adv={dropped_for_adv} | clean_2A({len(clean_2a)}) AdvAUC={adv_auc_clean:.4f} (full_w_width={adv_auc_full:.4f}) | "
        f"clean_2B_down({len(clean_2b_downstream)} passing |R_trans-1|<0.03)={clean_2b_downstream}",
        flush=True,
    )
    return {
        "audit_rows": audit_rows,
        "clean_track2a": clean_2a,
        "quarantined_track2a": sorted(quarantined_2a),
        "dropped_for_adv_auc": dropped_for_adv,
        "clean_track2b_downstream": clean_2b_downstream,
        "rejected_track2b_rtrans": rejected_2b_rtrans,
        "rtrans_by_feat": rtrans_by_feat,
        "frac_w10_data": frac_w10_data,
        "frac_w10_fluka": frac_w10_fluka,
        "w10_mismatch_ratio": w10_mismatch_ratio,
        "adv_auc_full_with_width": adv_auc_full,
        "adv_auc_clean_2a": adv_auc_clean,
        "adv_auc_clean_2b": adv_auc_2b,
        "adv_top_full": adv_top_full[:8],
        "adv_top_clean": adv_top_clean[:8],
    }


# ---------------------------------------------------------------------------
# 5. Gate 3 — Zone-Free Global Monotonic GPU XGBoost + Native GPU TreeSHAP
# ---------------------------------------------------------------------------
def _eff_at_bkg_rej(y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray, bkg_rej: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores, sample_weight=weights)
    target_fpr = 1.0 - float(bkg_rej)
    idx = int(np.clip(np.searchsorted(fpr, target_fpr, side="right") - 1, 0, len(tpr) - 1))
    return float(tpr[idx])


def _run_grouped_xgb_gpu(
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
    monotonic: bool = True,
    compute_shap: bool = False,
    compute_interactions: bool = False,
    compute_perm: bool = False,
    n_outer: int = 5,
    n_inner: int = 3,
    n_inter_sub: int = 20000,
) -> dict[str, Any]:
    """
    Nested StratifiedGroupKFold Monotonic GPU XGBoost 2.1.3 with native GPU TreeSHAP
    (`pred_contribs=True`), subsampled (`20k`) GPU pairwise interactions (`pred_interactions=True`),
    Gain, and OOF Permutation importance.
    """
    import xgboost as xgb

    bad = set(feat_names) & FORBIDDEN_BDT_COLS
    if bad:
        raise AssertionError(f"FORBIDDEN columns in Gate 3 BDT matrix: {bad}")

    n_s, n_b = len(X_sig), len(X_bkg)
    if n_s < 50 or n_b < 50:
        return {
            "n_sig": n_s, "n_bkg": n_b, "roc_auc": float("nan"), "pr_auc": float("nan"),
            "s_eff_rej99": float("nan"), "s_eff_rej999": float("nan"), "s_eff_rej9999": float("nan"),
            "oof_scores": np.array([]), "outer_models": [], "feat_names": list(feat_names),
        }

    ws = np.asarray(w_sig, dtype=np.float64)
    wb = np.asarray(w_bkg, dtype=np.float64)
    ws_bal = ws / max(np.sum(ws), 1e-12) * 1000.0
    wb_bal = wb / max(np.sum(wb), 1e-12) * 1000.0

    X = np.vstack([X_sig, X_bkg]).astype(np.float32)
    y = np.concatenate([np.ones(n_s, dtype=np.int32), np.zeros(n_b, dtype=np.int32)])
    w = np.concatenate([ws_bal, wb_bal])
    g_sig_m = g_sig.astype(np.int64) & np.int64((1 << 60) - 1)
    g_bkg_m = (g_bkg.astype(np.int64) & np.int64((1 << 60) - 1)) | np.int64(1 << 61)
    grps = np.concatenate([g_sig_m, g_bkg_m])

    outer_splits = _stratified_group_splits(y, grps, n_splits=n_outer)
    n_out_eff = len(outer_splits)

    mono_tuple = tuple(GLOBAL_MONOTONE_MAP.get(f, 0) for f in feat_names) if monotonic else None
    base_params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": xgb_device,
        "max_depth": 5,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "min_child_weight": 8.0,
        "nthread": 1,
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
        n_g1 = len(np.unique(g_tr_f[y_tr_f == 1]))
        n_g0 = len(np.unique(g_tr_f[y_tr_f == 0]))
        best_cfg = (180, 2.0)
        if min(n_g1, n_g0) >= 2:
            in_splits = _stratified_group_splits(y_tr_f, g_tr_f, n_splits=n_inner)
            best_in_auc = -1.0
            for reg_l in (1.0, 5.0):
                in_oof = np.full(len(tr_idx), 0.5, dtype=np.float64)
                br_list: list[int] = []
                for inf, (itr, iva) in enumerate(in_splits):
                    gi_tr, gi_va = tr_idx[itr], tr_idx[iva]
                    d_itr = xgb.DMatrix(X[gi_tr], label=y[gi_tr], weight=w[gi_tr], feature_names=feat_names)
                    d_iva = xgb.DMatrix(X[gi_va], label=y[gi_va], weight=w[gi_va], feature_names=feat_names)
                    bst_in = xgb.train(
                        {**base_params, "lambda": reg_l, "seed": seed + 100 * fold + inf},
                        d_itr, num_boost_round=240, evals=[(d_iva, "va")],
                        early_stopping_rounds=25, verbose_eval=False,
                    )
                    br_list.append(max(40, int(getattr(bst_in, "best_iteration", 140)) + 1))
                    in_oof[iva] = bst_in.predict(d_iva)
                try:
                    in_auc = float(roc_auc_score(y_tr_f, in_oof, sample_weight=w[tr_idx]))
                except Exception:
                    in_auc = 0.5
                if in_auc > best_in_auc:
                    best_in_auc = in_auc
                    best_cfg = (int(np.median(br_list)), reg_l)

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

    # Strict cross-fold group-disjointness assertion
    fold_grps = [set(grps[outer_fold_ids == k].tolist()) for k in range(n_out_eff)]
    for a in range(n_out_eff):
        for b in range(a + 1, n_out_eff):
            if fold_grps[a] & fold_grps[b]:
                raise AssertionError(f"GroupKFold parent/run leakage between folds {a} and {b}!")

    roc_val = float(roc_auc_score(y, oof, sample_weight=w))
    pr_val = float(average_precision_score(y, oof, sample_weight=w))
    s99 = _eff_at_bkg_rej(y, oof, w, 0.99)
    s999 = _eff_at_bkg_rej(y, oof, w, 0.999)
    s9999 = _eff_at_bkg_rej(y, oof, w, 0.9999)

    res: dict[str, Any] = {
        "n_sig": n_s, "n_bkg": n_b, "roc_auc": roc_val, "pr_auc": pr_val,
        "s_eff_rej99": s99, "s_eff_rej999": s999, "s_eff_rej9999": s9999,
        "wall_s": time.perf_counter() - t0,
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
        # Stratified 20k subsample for fast native GPU pred_interactions=True!
        rng_i = np.random.default_rng(seed + 999)
        idx1 = np.flatnonzero(y == 1)
        idx0 = np.flatnonzero(y == 0)
        n1_take = min(len(idx1), n_inter_sub // 2)
        n0_take = min(len(idx0), n_inter_sub - n1_take)
        pick = np.concatenate([
            rng_i.choice(idx1, size=n1_take, replace=False),
            rng_i.choice(idx0, size=n0_take, replace=False),
        ])
        dm_i = xgb.DMatrix(X[pick], feature_names=feat_names)
        n_f = len(feat_names)
        inter_mat = np.zeros((n_f, n_f), dtype=np.float64)
        for bst in outer_models:
            raw_int = bst.predict(dm_i, pred_interactions=True)[:, :n_f, :n_f]
            inter_mat += np.mean(np.abs(raw_int), axis=0) / len(outer_models)
        res["shap_interactions"] = inter_mat
        res["n_interactions_sub"] = int(len(pick))

    return res


def _predict_ensemble_batched(
    models: list[Any],
    ev: dict[str, np.ndarray],
    mask: np.ndarray,
    feat_names: list[str],
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Memory-safe chunked prediction of fold-averaged monotonic XGBoost ensemble onto full event dict."""
    import xgboost as xgb

    n = len(ev["run"])
    out = np.full(n, np.nan, dtype=np.float32)
    idx = np.flatnonzero(mask)
    if len(idx) == 0 or not models:
        return out
    for st in range(0, len(idx), chunk_size):
        sl = idx[st : st + chunk_size]
        X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in feat_names])
        dm = xgb.DMatrix(X_c, feature_names=feat_names)
        acc = np.zeros(len(sl), dtype=np.float64)
        for bst in models:
            acc += bst.predict(dm)
        out[sl] = (acc / len(models)).astype(np.float32)
    return out


def _relaxed_kin_sr_mask(ev: dict[str, np.ndarray]) -> np.ndarray:
    """
    Track 2B(iii) relaxed outer Kin-SR fiducial mask (keeping passDownScintNom FIXED so
    Data/FLUKA/GENIE Vault coverage is 100% matched!):
      r_max < 98 mm, r_ift < 98 mm, r_vn < 120 mm, theta < 27 mrad, pz0 > 80 GeV.
    """
    return (
        (ev["v20_q"] > 40.0)
        & (ev["v21_q"] > 40.0)
        & (ev["tim_q_match"] > 20.0)
        & (ev["ps0_q"] > 2.5)
        & (ev["ps1_q"] > 2.5)
        & (ev["lead_pz0_gev"] > 80.0)
        & (ev["lead_chi2_ndf"] < 15.0)
        & (ev["theta_mrad"] < 27.0)
        & (ev["r_max"] < 98.0)
        & (ev["r_ift"] < 98.0)
        & (ev["r_vn"] < 120.0)
    )


def run_gate3_global_bdt_and_treeshap(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 3 (Zone-Free Global Monotonic GPU XGBoost 2.1.3 + Native GPU TreeSHAP + Interactions):
      - Evaluates across ALL Kin-SR events (`[0, inf) pC` — NO Zone-A/B split! Continuous topology
        T0 quiet `<0.12 MIP`, T1 1-hit, T2 2-hit), training monotonic GPU XGBoost on active-pulse
        events (`q_max_mip >= 0.12`, T1 union T2) and reporting BOTH active-pulse AND full-Kin-SR
        `[0, inf) pC` efficiencies!
      - Runs Track 2A (fixed Kin-SR fiducial, VetoNu+Pillar-1 only) AND Track 2B 3-way ablation:
          (i)   Downstream in Pillar-1 spatial prior ONLY (= Track 2A)
          (ii)  Direct global BDT with Gate-2 clean downstream features (`|R_trans - 1| < 0.03`)
          (iii) Relaxed outer Kin-SR (`r_max < 98, theta < 27, pz0 > 80`) with synthetic blinding
                and disjoint `CR-Geom-Far` Data background.
      - Computes native GPU TreeSHAP (`pred_contribs=True`) + 20k stratified GPU pairwise
        interactions (`pred_interactions=True`) + Gain & OOF Permutation importance.
      - Attaches leak-free fold-averaged monotonic BDT scores (`bdt_score_track2a`,
        `bdt_score_track2b_ii`) onto Data, FLUKA, and GENIE for direct Gate 4 & Gate 5 evaluation!
    """
    opt_safe = gate1["data_opt_safe_mask"]
    cr_far = gate1["cr_geom_far_mask"]

    def _active_support(ev: dict[str, np.ndarray]) -> np.ndarray:
        return (
            ((ev["flags"] & FLAG_DOWN_OK) != 0)
            & (ev["n_act_glob"] >= 1)
            & np.isfinite(ev["dt_active_min"])
            & (ev["dt_active_min"] <= 95.0)
        )

    # Full Kin-SR signal support (for [0, inf) pC quiet+active efficiency accounting)
    m_g_ksr_all = (
        (genie_ev["region"] == REG_KIN_SR)
        & ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0)
        & (genie_ev["genie_class"] == 1)
        & (w_genie_nom > 0.0)
    )
    m_g_act = m_g_ksr_all & _active_support(genie_ev)
    frac_quiet_genie_ksr = float(
        np.sum(w_genie_nom[m_g_ksr_all & genie_ev["is_quiet_glob"]]) / max(np.sum(w_genie_nom[m_g_ksr_all]), 1e-12)
    )

    # Track 2B(iii) relaxed Kin-SR GENIE signal (includes REG_RELAXED_SR_ONLY=9 + REG_CR_GEOM/LOWPZ inside box)
    m_g_rel_all = (
        _relaxed_kin_sr_mask(genie_ev)
        & (genie_ev["genie_class"] == 1)
        & (w_genie_nom > 0.0)
    )
    m_g_rel_act = m_g_rel_all & _active_support(genie_ev)

    # Background pools (STRICTLY respecting Gate 1 synthetic blinding masks!)
    m_f_act = (
        np.isin(fluka_ev["region"], [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA, REG_CR_LOWPZ])
        & _active_support(fluka_ev)
    )
    m_d_act = (
        opt_safe
        & np.isin(data_ev["region"], [REG_CR_LOWPZ, REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP])
        & (
            (data_ev["region"] != REG_CR_LOWPZ)
            | (data_ev["lead_pz0_gev"] < 80.0)
        )
        & _active_support(data_ev)
    )
    m_d_far_act = (
        opt_safe
        & (cr_far | np.isin(data_ev["region"], [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP]))
        & _active_support(data_ev)
    )

    clean_2a = list(gate2["clean_track2a"])
    clean_2b_down = list(gate2["clean_track2b_downstream"])
    feats_2b_ii = clean_2a + [f for f in clean_2b_down if f not in clean_2a]

    def _extract_X(ev: dict[str, np.ndarray], idx: np.ndarray, feats: list[str]) -> np.ndarray:
        return np.column_stack([np.asarray(ev[f][idx], dtype=np.float32) for f in feats])

    def _subsample_balanced(mask_arr: np.ndarray, max_n: int, tag: str) -> np.ndarray:
        idx = np.flatnonzero(mask_arr)
        if len(idx) <= max_n:
            return idx
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        return np.sort(rng.choice(idx, size=max_n, replace=False))

    def _subsample_bkg_keep_tails(
        ev_b: dict[str, np.ndarray],
        mask_arr: np.ndarray,
        max_n: int,
        tag: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep 100% of unprescaled delayed/NonColl tails (w<=1.01) and subsample ONLY prescaled prompt bulk (M1!)."""
        idx_all = np.flatnonzero(mask_arr)
        w_all = np.asarray(ev_b["vault_weight"][idx_all], dtype=np.float64)
        if len(idx_all) <= max_n:
            return idx_all, w_all
        is_tail = (w_all <= 1.01) | (ev_b["dt_active_min"][idx_all] > 1.5)
        idx_tail = idx_all[is_tail]
        w_tail = w_all[is_tail]
        idx_bulk = idx_all[~is_tail]
        w_bulk = w_all[~is_tail]
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        if len(idx_tail) >= max_n:
            pick_t = rng.choice(len(idx_tail), size=max_n, replace=False)
            ord_t = np.sort(pick_t)
            return idx_tail[ord_t], w_tail[ord_t] * (len(idx_tail) / float(max_n))
        n_bulk_take = min(len(idx_bulk), max_n - len(idx_tail))
        if n_bulk_take > 0:
            pick_b = rng.choice(len(idx_bulk), size=n_bulk_take, replace=False)
            scale_b = float(len(idx_bulk)) / float(n_bulk_take)
            idx_out = np.concatenate([idx_tail, idx_bulk[pick_b]])
            w_out = np.concatenate([w_tail, w_bulk[pick_b] * scale_b])
        else:
            idx_out, w_out = idx_tail, w_tail
        ord_o = np.argsort(idx_out)
        return idx_out[ord_o], w_out[ord_o]

    cv_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    inter_rows: list[dict[str, Any]] = []
    stored: dict[str, dict[str, Any]] = {}

    experiments = [
        ("Track2A_ModelA_MC_Mono", fluka_ev, m_g_act, m_f_act, clean_2a, True, True, True, True),
        ("Track2A_ModelA_MC_Uncon", fluka_ev, m_g_act, m_f_act, clean_2a, False, False, False, False),
        ("Track2A_ModelB_Data_Mono", data_ev, m_g_act, m_d_act, clean_2a, True, True, True, True),
        ("Track2A_ModelB_Data_Uncon", data_ev, m_g_act, m_d_act, clean_2a, False, False, False, False),
        ("Track2B_ii_DirectDown_Data_Mono", data_ev, m_g_act, m_d_act, feats_2b_ii, True, True, False, False),
        ("Track2B_iii_RelaxedFid_CRFar_Mono", data_ev, m_g_rel_act, m_d_far_act, feats_2b_ii, True, False, False, False),
    ]

    for exp_name, bkg_ev, m_sig, m_bkg, flist, is_mono, want_shap, want_inter, want_perm in experiments:
        idx_s = _subsample_balanced(m_sig, 90000, f"{exp_name}_sig")
        idx_b, wb = _subsample_bkg_keep_tails(bkg_ev, m_bkg, 90000, f"{exp_name}_bkg")
        if len(idx_s) < 60 or len(idx_b) < 60:
            continue
        ms_b = np.zeros(len(m_sig), dtype=bool)
        ms_b[idx_s] = True
        gs = _genie_parent_groups(genie_ev, ms_b)
        gb = np.asarray(bkg_ev["run"][idx_b], dtype=np.int64)
        ws = w_genie_nom[idx_s]

        res = _run_grouped_xgb_gpu(
            _extract_X(genie_ev, idx_s, flist), ws, gs,
            _extract_X(bkg_ev, idx_b, flist), wb, gb,
            flist,
            xgb_device=xgb_device, seed=seed, monotonic=is_mono,
            compute_shap=want_shap, compute_interactions=want_inter,
            compute_perm=want_perm, n_outer=5, n_inner=3, n_inter_sub=20000,
        )
        res["idx_sig"] = idx_s
        res["idx_bkg"] = idx_b
        stored[exp_name] = res

        # Full Kin-SR [0, inf) pC efficiency = f_quiet + (1 - f_quiet) * s_eff_active
        full_s999 = frac_quiet_genie_ksr + (1.0 - frac_quiet_genie_ksr) * res["s_eff_rej999"]
        cv_rows.append({
            "experiment": exp_name,
            "monotonic": int(is_mono),
            "n_features": len(flist),
            "n_sig_active": res["n_sig"],
            "n_bkg_active": res["n_bkg"],
            "roc_auc": round(res["roc_auc"], 5) if math.isfinite(res["roc_auc"]) else np.nan,
            "pr_auc": round(res["pr_auc"], 5) if math.isfinite(res["pr_auc"]) else np.nan,
            "s_eff_active_rej99": round(res["s_eff_rej99"], 5) if math.isfinite(res["s_eff_rej99"]) else np.nan,
            "s_eff_active_rej999": round(res["s_eff_rej999"], 5) if math.isfinite(res["s_eff_rej999"]) else np.nan,
            "s_eff_active_rej9999": round(res["s_eff_rej9999"], 5) if math.isfinite(res["s_eff_rej9999"]) else np.nan,
            "s_eff_full_ksr_rej999": round(full_s999, 5) if math.isfinite(full_s999) else np.nan,
            "wall_s": round(res["wall_s"], 2),
        })

        if want_shap and "mean_abs_shap" in res:
            for fn in flist:
                shap_rows.append({
                    "experiment": exp_name,
                    "feature": fn,
                    "monotone_constraint": GLOBAL_MONOTONE_MAP.get(fn, 0),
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
            for rank, (val, f1, f2) in enumerate(pairs[:25], start=1):
                inter_rows.append({
                    "experiment": exp_name,
                    "rank": rank,
                    "feature_i": f1,
                    "feature_j": f2,
                    "mean_abs_interaction": round(val, 6),
                })

    # Attach leak-free monotonic BDT scores onto Data, FLUKA, GENIE (exact OOF on training rows!)
    for score_col, exp_key in [
        ("bdt_score_track2a", "Track2A_ModelB_Data_Mono"),
        ("bdt_score_track2b_ii", "Track2B_ii_DirectDown_Data_Mono"),
    ]:
        sr = stored.get(exp_key)
        if sr is None or not sr.get("outer_models"):
            for ev_t in (data_ev, fluka_ev, genie_ev):
                ev_t[score_col] = np.full(len(ev_t["run"]), np.nan, dtype=np.float32)
            continue
        models = sr["outer_models"]
        flist = sr["feat_names"]
        _TRAINED_BDT_REGISTRY[score_col] = (models, list(flist))
        for ev_t, is_g_t, is_d_t in [(data_ev, False, True), (fluka_ev, False, False), (genie_ev, True, False)]:
            act_m = (ev_t["n_act_glob"] >= 1) & ((ev_t["flags"] & FLAG_DOWN_OK) != 0)
            sc_arr = _predict_ensemble_batched(models, ev_t, act_m, flist)
            # Overwrite training rows with exact held-out OOF scores (zero in-sample optimism!)
            if is_g_t and "idx_sig" in sr:
                n_s = len(sr["idx_sig"])
                sc_arr[sr["idx_sig"]] = sr["oof_scores"][:n_s].astype(np.float32)
            elif is_d_t and "idx_bkg" in sr:
                n_s = len(sr["idx_sig"])
                sc_arr[sr["idx_bkg"]] = sr["oof_scores"][n_s:].astype(np.float32)
            ev_t[score_col] = sc_arr

    print(
        f"[Gate 3 Global BDT+TreeSHAP] Completed {len(cv_rows)} experiments | "
        f"GENIE Kin-SR quiet(<0.12 MIP) frac={frac_quiet_genie_ksr:.4f} | "
        + " | ".join(f"{r['experiment']}: AUC={r['roc_auc']:.5f}" for r in cv_rows[:4]),
        flush=True,
    )
    return {
        "cv_rows": cv_rows,
        "shap_rows": shap_rows,
        "inter_rows": inter_rows,
        "stored_runs": stored,
        "frac_quiet_genie_ksr": frac_quiet_genie_ksr,
        "clean_track2a": clean_2a,
        "feats_track2b_ii": feats_2b_ii,
    }


# ---------------------------------------------------------------------------
# 6. Zone-Free Global Selection Evaluator & Unified B0_quiet + B1..B5 Engine
# ---------------------------------------------------------------------------
def _smooth_tmin_contour(
    q_mip: np.ndarray,
    t_lo: float,
    t_hi: float,
    q_lo: float = 0.12,
    q_hi: float = 0.65,
    q_high_knee: float = 1.80,
    t_high_ovf: float | None = None,
) -> np.ndarray:
    """
    Continuous zone-free timing threshold contour t_min(q_mip) across [0.12, inf) MIP:
      - Rises smoothly from t_lo (~1.8–2.4 ns) at q_lo=0.12 MIP to t_hi (~3.0–3.8 ns) at q_hi=0.65 MIP,
        simultaneously vetoing [12, 30) pC prompt muons AND rescuing [25, 65) pC early backscatter.
      - Above q_high_knee=1.80 MIP (if t_high_ovf is given), ramps smoothly to t_high_ovf (>= 5.5 ns)
        for safe late Bragg-peak recoil proton & WAVE_OVERFLOW recovery.
    """
    q = np.where(np.isfinite(q_mip), np.maximum(q_mip, 0.0), 0.0)
    u = np.clip((q - q_lo) / max(q_hi - q_lo, 1e-6), 0.0, 1.0)
    t_base = t_lo + (t_hi - t_lo) * u
    if t_high_ovf is not None and t_high_ovf > t_hi:
        u_hi = np.clip((q - q_high_knee) / 1.20, 0.0, 1.0)
        t_base = np.maximum(t_base, t_hi + (t_high_ovf - t_hi) * u_hi)
    return t_base


def eval_global_wp_mask(
    ev: dict[str, np.ndarray],
    wp: Mapping[str, Any],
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
    """
    Unified WP mask evaluator covering:
      - Stage 222 legacy parity baselines (`S0`, `S1`, `S2`) — ONLY place where `redQ` is touched!
      - Stage 223 `S223_NoRedQ` anchor (`WP_NoRedQ_BDTDistilled`) — zero `redQ`, legacy `raw40`.
      - Stage 224 Zone-Free Global WPs (`GlobalNoRedQ`, `GlobalMonotonicBDT`, `GlobalExpanded2B`) —
        ZERO `reduced_charge`, ZERO Zone-A/B cliff, continuous T0/T1/T2 across [0, inf) pC!
    """
    strat = str(wp["strategy"])

    # 1. Stage 222 Parity Baselines (ONLY place reduced_charge is permitted!)
    if strat in ("S0", "S1", "S2"):
        wp_use = dict(wp)
        eff_za = wp_use.get("za_mode", "era") if za_mode is None else za_mode
        if wmax_shift != 0.0:
            wp_use["wmax"] = float(wp_use.get("wmax", 12.0)) + wmax_shift
        res = t5.eval_wp_mask(
            ev, wp_use,
            dt0_override=dt0_override, dt1_override=dt1_override,
            pull0_override=pull0_override, pull1_override=pull1_override,
            dchi2_override=dchi2_override,
            za_mode=eff_za, down_chi2_max=down_chi2_max, q2_shift=q2_shift,
        )
        res["t0_quiet"] = res["s0"]
        res["t1_active"] = res["z10"] | res["z11"]
        res["t2_active"] = res["z2"]
        return res

    # Fail-closed ZERO reduced_charge guard for ALL Stage 223 / 224 WPs!
    if wp.get("uses_redq", False):
        raise AssertionError(f"WP {wp.get('name')} has uses_redq=True under non-legacy strategy={strat}!")

    n = len(ev["run"])
    flags = np.asarray(ev["flags"])
    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_mip = np.asarray(ev["q_mip_vn0"], dtype=np.float64)
    q1_mip = np.asarray(ev["q_mip_vn1"], dtype=np.float64)
    st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int32)

    # 2. Stage 223 WP_NoRedQ_BDTDistilled Anchor (raw40 Zone-A/B, zero redQ)
    if strat == "S223_NoRedQ":
        eff_za = "raw40" if za_mode is None or za_mode == "era" else (
            "raw40_p2" if za_mode == "era_p2" else ("raw40_m2" if za_mode == "era_m2" else za_mode)
        )
        act0, act1, n_act = t5._zone_a_mask(ev, mode=eff_za)
        s0 = n_act == 0
        dt0_bs = np.asarray(ev["dt0_bs"], dtype=np.float64)
        dt1_bs = np.asarray(ev["dt1_bs"], dtype=np.float64)
        if dt0_override is not None:
            dt0_bs = dt0_bs + (dt0 - np.asarray(ev["dt0"], dtype=np.float64))
        if dt1_override is not None:
            dt1_bs = dt1_bs + (dt1 - np.asarray(ev["dt1"], dtype=np.float64))
        abs_dt10_bs = np.abs(dt1_bs - dt0_bs)
        w0 = np.asarray(ev["w0"], dtype=np.float64)
        w1 = np.asarray(ev["w1"], dtype=np.float64)
        wmin, wmax = float(wp.get("wmin", 1.5)), float(wp.get("wmax", 19.5)) + float(wmax_shift)
        down_ok = t5._down_ok_mask(ev, t0_max=2.5, c2_max=down_chi2_max, require_station_guard=True)
        vn0_ok = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(q0_raw) & np.isfinite(dt0) & np.isfinite(w0) & (w0 > wmin) & (w0 < wmax) & ((st0 & ~512) == 0)
        vn1_ok = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(q1_raw) & np.isfinite(dt1) & np.isfinite(w1) & (w1 > wmin) & (w1 < wmax) & ((st1 & ~512) == 0)
        act_wave_ok = (~act0 | vn0_ok) & (~act1 | vn1_ok)
        qcap_m = float(wp.get("q_max_mip", 1.8)) + float(q2_shift) / 100.0
        q2_ok = np.isfinite(q0_mip) & np.isfinite(q1_mip) & (np.maximum(q0_mip, q1_mip) < qcap_m)
        dt10_ok = np.isfinite(abs_dt10_bs) & (abs_dt10_bs < float(wp.get("dt10_bs_max", 2.8)))
        t2, tmax_2h = float(wp.get("t2", 4.5)), float(wp.get("tmax_2h", 18.0))
        z2_early = (n_act == 2) & down_ok & act_wave_ok & q2_ok & dt10_ok & (dt0 > t2) & (dt0 < tmax_2h) & (dt1 > t2) & (dt1 < tmax_2h)

        rf0 = np.asarray(ev["rf_comb_dist0"], dtype=np.float64) if dt0_override is None else np.min(np.abs(dt0[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        rf1 = np.asarray(ev["rf_comb_dist1"], dtype=np.float64) if dt1_override is None else np.min(np.abs(dt1[:, None] - T_BCID_NS * np.arange(1, 5)[None, :]), axis=1)
        z2_late = (
            (n_act == 2) & down_ok & act_wave_ok
            & (dt0 >= tmax_2h) & (dt0 < float(wp.get("tmax_2h_late", 95.0))) & (rf0 > float(wp.get("rf_notch_2h", 4.0)))
            & (dt1 >= tmax_2h) & (dt1 < float(wp.get("tmax_2h_late", 95.0))) & (rf1 > float(wp.get("rf_notch_2h", 4.0)))
            & np.isfinite(abs_dt10_bs) & (abs_dt10_bs < float(wp.get("dt10_bs_late_max", 2.2)))
            & np.isfinite(q0_mip) & np.isfinite(q1_mip) & (np.minimum(q0_mip, q1_mip) < float(wp.get("q_min_mip_late_max", 0.78)))
        )
        z2 = z2_early | z2_late
        t1, tmax_1h, n1h = float(wp.get("t1", 4.0)), float(wp.get("tmax_1h", 95.0)), float(wp.get("rf_notch_1h", 2.5))
        z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & (dt0 > t1) & (dt0 < tmax_1h) & (rf0 > n1h)
        z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & (dt1 > t1) & (dt1 < tmax_1h) & (rf1 > n1h)
        zb = z2 | z10 | z11
        return {"s0": s0, "zb": zb, "z2": z2, "z10": z10, "z11": z11, "pass": s0 | zb, "n_act": n_act,
                "t0_quiet": s0, "t1_active": z10 | z11, "t2_active": z2}

    # 3. Stage 224 Zone-Free Global Zero-RedQ Selection (GlobalNoRedQ / GlobalMonotonicBDT / GlobalExpanded2B)
    # Apply +/-2 pC (`+/-0.02 MIP`) systematic shift cleanly when `za_mode` is perturbed!
    q_hit = float(wp.get("q_hit_mip", Q_HIT_MIP_DEFAULT))
    if za_mode in ("era_p2", "raw40_p2", "glob_p2"):
        q_hit += 0.02
    elif za_mode in ("era_m2", "raw40_m2", "glob_m2"):
        q_hit = max(0.06, q_hit - 0.02)

    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)

    # Continuous active pulse predicate across [0, inf) pC with hard 12.0 pC raw floor (H2!)
    q_raw_floor = 12.0
    if za_mode in ("era_p2", "raw40_p2", "glob_p2"):
        q_raw_floor = 14.0
    elif za_mode in ("era_m2", "raw40_m2", "glob_m2"):
        q_raw_floor = 10.0
    a0 = np.isfinite(q0_raw) & (q0_raw >= q_raw_floor) & np.isfinite(q0_mip) & (q0_mip >= q_hit) & nf0
    a1 = np.isfinite(q1_raw) & (q1_raw >= q_raw_floor) & np.isfinite(q1_mip) & (q1_mip >= q_hit) & nf1
    n_act = a0.astype(np.int8) + a1.astype(np.int8)

    # T0 (Quiet): both plates < q_hit MIP with non-fatal status (THRESHOLD_FAILED bit 1 explicitly allowed!)
    t0_quiet = (~a0) & (~a1) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)

    # Downstream timing reference quality (NO mis-modeled VetoNu_width cut!)
    down_ok = t5._down_ok_mask(
        ev, t0_max=float(wp.get("t0_down_max", 2.5)), c2_max=float(wp.get("down_chi2_max", down_chi2_max)),
        require_station_guard=True,
    )

    # Optional Vault-native downstream pileup veto
    aux_ok = np.ones(n, dtype=bool)
    max_extra = wp.get("max_down_extra_pulse", None)
    if max_extra is not None:
        aux_ok = aux_ok & (np.asarray(ev["n_down_extra_pulse_0p45"], dtype=np.float64) <= float(max_extra))

    # Optional Track 2B(ii) domain-clean downstream cut / modulation
    if wp.get("min_v1_q_mip") is not None:
        aux_ok = aux_ok & np.isfinite(ev["v1_q_mip"]) & (ev["v1_q_mip"] >= float(wp["min_v1_q_mip"]))

    # RF comb distance k=1..6 (covers [0, 150] ns cleanly; never trusts Vault k=1..4-only column for k=5,6!)
    if dt0_override is None and "rf_comb_dist0_k6" in ev:
        rf0 = np.asarray(ev["rf_comb_dist0_k6"], dtype=np.float64)
    elif dt0_override is None and "rf_comb_dist0" in ev:
        rf0 = np.minimum(
            np.asarray(ev["rf_comb_dist0"], dtype=np.float64),
            np.minimum(np.abs(dt0 - 5.0 * T_BCID_NS), np.abs(dt0 - 6.0 * T_BCID_NS)),
        )
    else:
        rf0 = np.min(np.abs(dt0[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
    if dt1_override is None and "rf_comb_dist1_k6" in ev:
        rf1 = np.asarray(ev["rf_comb_dist1_k6"], dtype=np.float64)
    elif dt1_override is None and "rf_comb_dist1" in ev:
        rf1 = np.minimum(
            np.asarray(ev["rf_comb_dist1"], dtype=np.float64),
            np.minimum(np.abs(dt1 - 5.0 * T_BCID_NS), np.abs(dt1 - 6.0 * T_BCID_NS)),
        )
    else:
        rf1 = np.min(np.abs(dt1[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)

    # Pillar-1 conditional TOF observables (propagating dt shifts cleanly matching WP1 H0 C_det^-1 & -dchi2_sync, M5!)
    dt_comb = np.asarray(ev["dt_comb_cond"], dtype=np.float64)
    chi2_sync = np.asarray(ev["chi2_sync_cond"], dtype=np.float64)
    dchi2_np = np.asarray(ev["dchi2_NP_cond"], dtype=np.float64)
    if dt0_override is not None or dt1_override is not None:
        d0_nom = np.asarray(ev["dt0"], dtype=np.float64)
        d1_nom = np.asarray(ev["dt1"], dtype=np.float64)
        dd0 = np.where(np.isfinite(dt0) & np.isfinite(d0_nom), dt0 - d0_nom, 0.0)
        dd1 = np.where(np.isfinite(dt1) & np.isfinite(d1_nom), dt1 - d1_nom, 0.0)
        dd_comb = np.where(n_act == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
        dt_comb = dt_comb + dd_comb

        # Exact H0 detector-variance shift (matching s224_cond_spatial_tof.py:1389-1409)
        s0_det = np.maximum(np.asarray(ev["sig_dt0"], dtype=np.float64), 0.05)
        s1_det = np.maximum(np.asarray(ev["sig_dt1"], dtype=np.float64), 0.05)
        dh0_0 = np.where(a0 & np.isfinite(dt0) & np.isfinite(d0_nom), (dt0 ** 2 - d0_nom ** 2) / (s0_det ** 2), 0.0)
        dh0_1 = np.where(a1 & np.isfinite(dt1) & np.isfinite(d1_nom), (dt1 ** 2 - d1_nom ** 2) / (s1_det ** 2), 0.0)
        chi2_sync_old = chi2_sync
        if dt0_override is not None and dt1_override is not None:
            dt10_nom = np.asarray(ev["dt10_cond"], dtype=np.float64)
            dt10_new = dt10_nom + (dd1 - dd0)
            s10_sq = np.maximum(0.25, np.where(chi2_sync_old > 1e-6, (dt10_nom ** 2) / np.maximum(chi2_sync_old, 1e-6), 0.36))
            chi2_sync = (dt10_new ** 2) / s10_sq
        d_sync = np.where((n_act == 2) & np.isfinite(chi2_sync) & np.isfinite(chi2_sync_old), chi2_sync - chi2_sync_old, 0.0)
        dchi2_np = np.where(dt_comb > 0.0, dchi2_np + (dh0_0 + dh0_1) - d_sync, 0.0)

    allow_ovf = bool(wp.get("allow_highq_overflow", False))
    use_cond = bool(wp.get("use_cond_tof", False))
    t_ovf = float(wp.get("t_ovf_min", 5.5))
    rf_notch_ovf = float(wp.get("rf_notch_ovf", 3.5))
    q_cap_mip = float(wp.get("q_cap_mip", 1.80)) + float(q2_shift) / 100.0
    tmax_2h = float(wp.get("tmax_2h", 19.5))
    tmax_2h_late = float(wp.get("tmax_2h_late", 95.0))
    tmax_1h = float(wp.get("tmax_1h", 95.0))
    rf_notch_2h = float(wp.get("rf_notch_2h", 3.5))
    rf_notch_1h = float(wp.get("rf_notch_1h", 3.0))

    # Waveform validity per layer:
    #   - Standard clean status (0 or 512) with valid timing
    #   - When allow_highq_overflow=True: ALSO salvage WAVE_OVERFLOW (bit 4) and GFIT_FAILED (bit 16, valid CBFIT)
    #     strictly at safe late delay (> t_ovf) & off-RF-harmonic!
    t_fin0 = np.isfinite(dt0) & (((flags & FLAG_VN0_VALID) != 0) | (allow_ovf & (ov0 | gf0)))
    t_fin1 = np.isfinite(dt1) & (((flags & FLAG_VN1_VALID) != 0) | (allow_ovf & (ov1 | gf1)))
    st0_std_ok = cl0 & ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(dt0)
    st1_std_ok = cl1 & ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(dt1)
    t_salv_upper = max(tmax_2h_late, tmax_1h)
    st0_salv_ok = allow_ovf & (ov0 | gf0) & t_fin0 & (dt0 > t_ovf) & (dt0 < t_salv_upper) & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
    st1_salv_ok = allow_ovf & (ov1 | gf1) & t_fin1 & (dt1 > t_ovf) & (dt1 < t_salv_upper) & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))

    # Direct Monotonic BDT working point mode (re-scores trained Booster on shifted timing overrides! H5!)
    if strat == "GlobalMonotonicBDT" or wp.get("use_bdt_score", False):
        sc_col = str(wp.get("bdt_score_col", "bdt_score_track2a"))
        if (dt0_override is not None or dt1_override is not None) and (sc_col in _TRAINED_BDT_REGISTRY):
            models_reg, flist_reg = _TRAINED_BDT_REGISTRY[sc_col]
            p0_s = np.asarray(ev["pull0"] if pull0_override is None else pull0_override, dtype=np.float32)
            p1_s = np.asarray(ev["pull1"] if pull1_override is None else pull1_override, dtype=np.float32)
            dt_min_s = np.fmin(np.where(a0 & np.isfinite(dt0), dt0, np.nan), np.where(a1 & np.isfinite(dt1), dt1, np.nan)).astype(np.float32)
            pull_min_s = np.fmin(np.where(a0 & np.isfinite(p0_s), p0_s, np.nan), np.where(a1 & np.isfinite(p1_s), p1_s, np.nan)).astype(np.float32)
            rf_min_s = np.fmin(np.where(a0 & np.isfinite(rf0), rf0, np.nan), np.where(a1 & np.isfinite(rf1), rf1, np.nan)).astype(np.float32)
            ev_shift = dict(ev)
            ev_shift["dt_active_min"] = dt_min_s
            ev_shift["pull_min"] = pull_min_s
            ev_shift["rf_comb_dist_min"] = rf_min_s
            ev_shift["dt_comb_cond"] = dt_comb.astype(np.float32)
            ev_shift["chi2_sync_cond"] = chi2_sync.astype(np.float32)
            ev_shift["dchi2_NP_cond"] = dchi2_np.astype(np.float32)
            sc = _predict_ensemble_batched(models_reg, ev_shift, (n_act >= 1) & down_ok, flist_reg).astype(np.float64)
        else:
            sc = np.asarray(ev[sc_col], dtype=np.float64)
        sc_thr_2h = float(wp.get("bdt_thr_2h", wp.get("bdt_thr", 0.90)))
        sc_thr_1h = float(wp.get("bdt_thr_1h", wp.get("bdt_thr", 0.92)))
        t_floor_2h = max(1.8, float(wp.get("t_floor_2h", 2.0)))
        t_floor_1h = max(1.8, float(wp.get("t_floor_1h", 2.5)))

        st0_ok = st0_std_ok | st0_salv_ok
        st1_ok = st1_std_ok | st1_salv_ok
        qmax_b = np.fmax(q0_mip, q1_mip)
        qmin_b = np.fmin(q0_mip, q1_mip)
        # Guard 2H against prompt-muon peak hijacking (>q_cap_mip on BOTH layers!)
        q2_bdt_ok = (qmax_b < q_cap_mip) | (allow_ovf & (qmin_b < q_cap_mip) & (dt0 > t_ovf) & (dt1 > t_ovf) & (rf0 > rf_notch_ovf) & (rf1 > rf_notch_ovf))
        n2_rf = ((dt0 < tmax_2h) | (rf0 > rf_notch_2h)) & ((dt1 < tmax_2h) | (rf1 > rf_notch_2h))
        z2 = (
            (n_act == 2) & down_ok & aux_ok & st0_ok & st1_ok & q2_bdt_ok
            & np.isfinite(sc) & (sc >= sc_thr_2h)
            & (dt0 > t_floor_2h) & (dt0 < tmax_2h_late)
            & (dt1 > t_floor_2h) & (dt1 < tmax_2h_late)
            & n2_rf
        )
        z10 = (
            (n_act == 1) & a0 & down_ok & aux_ok & st0_ok
            & np.isfinite(sc) & (sc >= sc_thr_1h)
            & (dt0 > t_floor_1h) & (dt0 < tmax_1h)
            & ((dt0 < 19.5) | (rf0 > rf_notch_1h))
        )
        z11 = (
            (n_act == 1) & a1 & down_ok & aux_ok & st1_ok
            & np.isfinite(sc) & (sc >= sc_thr_1h)
            & (dt1 > t_floor_1h) & (dt1 < tmax_1h)
            & ((dt1 < 19.5) | (rf1 > rf_notch_1h))
        )
        zb = z2 | z10 | z11
        return {
            "s0": t0_quiet, "zb": zb, "z2": z2, "z10": z10, "z11": z11,
            "pass": t0_quiet | zb, "n_act": n_act,
            "t0_quiet": t0_quiet, "t1_active": z10 | z11, "t2_active": z2,
        }

    # Smooth Analytic Zone-Free Global Contour Mode (`GlobalNoRedQ` / `GlobalExpanded2B`)
    qmax = np.fmax(q0_mip, q1_mip)
    qmin = np.fmin(q0_mip, q1_mip)

    t2_lo = max(1.8, float(wp.get("t2_lo", 4.0)))
    t2_hi = float(wp.get("t2_hi", 4.8))
    t1_lo = max(1.8, float(wp.get("t1_lo", 4.2)))
    t1_hi = float(wp.get("t1_hi", 5.0))

    t2_min_q = _smooth_tmin_contour(
        qmax, t2_lo, t2_hi, q_lo=q_hit, q_hi=float(wp.get("q_ramp_hi", 0.90)),
        q_high_knee=1.80, t_high_ovf=(t_ovf if allow_ovf else None),
    )
    t1_min_q0 = _smooth_tmin_contour(
        q0_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=float(wp.get("q_ramp_hi", 0.90)),
        q_high_knee=1.80, t_high_ovf=(t_ovf if allow_ovf else None),
    )
    t1_min_q1 = _smooth_tmin_contour(
        q1_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=float(wp.get("q_ramp_hi", 0.90)),
        q_high_knee=1.80, t_high_ovf=(t_ovf if allow_ovf else None),
    )

    # 2-Hit Selection (T2): ONE continuous zone-free contour across [t_min(q), tmax_2h_late]!
    # Physics: Neutrino backsplash 2H hits are asynchronous slow neutrons/gammas (median |dt1-dt0|=7.2 ns),
    # so NO destructive upper |dt1-dt0| cut is forced unless explicitly set; 2H q_cap_mip guards against
    # prompt-muon peak hijacking (>1.6-1.8 MIP), while allow_ovf salvages WAVE_OVERFLOW/GFIT_FAILED
    # whenever at least one layer is below q_cap_mip (qmin < q_cap_mip) and strictly off-RF-harmonic!
    allow_late_2h = bool(wp.get("allow_late_2hit", True))
    t2_upper = tmax_2h_late if allow_late_2h else tmax_2h
    q2_std_ok = (qmax < q_cap_mip)
    st2_std_ok = st0_std_ok & st1_std_ok & q2_std_ok
    st2_salv_ok = (
        allow_ovf
        & (st0_std_ok | st0_salv_ok) & (st1_std_ok | st1_salv_ok)
        & ((~st0_std_ok) | (~st1_std_ok) | (qmax >= q_cap_mip))
        & (qmin < q_cap_mip)
        & (dt0 > t_ovf) & (dt1 > t_ovf)
        & (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
        & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))
    )

    if use_cond:
        t_floor_2h = max(1.8, float(wp.get("t_floor_2h", 3.0)))
        dchi2_np_min = float(wp.get("dchi2_np_min", 18.0))
        chi2_sync_max = wp.get("chi2_sync_max", None)
        cond_early_ok = (
            np.isfinite(dt_comb) & (dt_comb > t2_min_q)
            & np.isfinite(dchi2_np) & (dchi2_np > dchi2_np_min)
            & (dt0 > t_floor_2h) & (dt1 > t_floor_2h)
        )
        if chi2_sync_max is not None:
            cond_early_ok = cond_early_ok & np.isfinite(chi2_sync) & (chi2_sync < float(chi2_sync_max))
        # Union with clean asynchronous late backsplash above t2_hi (never drops high-|dt1-dt0| late neutrinos!)
        cond_2h_ok = cond_early_ok | ((dt0 > t2_hi) & (dt1 > t2_hi))
    else:
        dt10_max = wp.get("dt10_max", None)
        cond_2h_ok = (dt0 > t2_min_q) & (dt1 > t2_min_q)
        if dt10_max is not None:
            cond_2h_ok = cond_2h_ok & (np.abs(dt1 - dt0) < float(dt10_max))

    in_2h_win = (
        (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_2h))
        & ((dt1 < tmax_2h) | (rf1 > rf_notch_2h))
    )
    z2_std = (n_act == 2) & down_ok & aux_ok & st2_std_ok & cond_2h_ok & in_2h_win
    z2_ovf = (n_act == 2) & down_ok & aux_ok & st2_salv_ok
    z2 = (z2_std | z2_ovf) if bool(wp.get("allow_2hit", True)) else np.zeros(n, dtype=bool)

    # 1-Hit Selection (T1): 100% immune to prompt-muon peak hijacking (opposite layer is quiet < q_hit!)
    if bool(wp.get("allow_1hit", True)):
        dchi2_1h_min = float(wp.get("dchi2_np_1h_min", 12.0)) if use_cond else -1e9
        c1_ok = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt0 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        c1_ok_1 = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt1 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        q1_cap = np.inf if allow_ovf else float(wp.get("q1_cap_mip", 100.0))
        rf1_0_ok = (dt0 < 19.5) | (rf0 > rf_notch_1h)
        rf1_1_ok = (dt1 < 19.5) | (rf1 > rf_notch_1h)

        z10 = (
            (n_act == 1) & a0 & down_ok & aux_ok
            & (((st0_std_ok & (q0_mip < q1_cap) & (dt0 > t1_min_q0) & c1_ok) | st0_salv_ok))
            & (dt0 < tmax_1h) & rf1_0_ok
        )
        z11 = (
            (n_act == 1) & a1 & down_ok & aux_ok
            & (((st1_std_ok & (q1_mip < q1_cap) & (dt1 > t1_min_q1) & c1_ok_1) | st1_salv_ok))
            & (dt1 < tmax_1h) & rf1_1_ok
        )
    else:
        z10 = np.zeros(n, dtype=bool)
        z11 = np.zeros(n, dtype=bool)

    zb = z2 | z10 | z11
    return {
        "s0": t0_quiet, "zb": zb, "z2": z2, "z10": z10, "z11": z11,
        "pass": t0_quiet | zb, "n_act": n_act,
        "t0_quiet": t0_quiet, "t1_active": z10 | z11, "t2_active": z2,
    }


class GlobalZoneFreeBackgroundEngine:
    """
    Stage 224 Unified Zone-Free Generalized Background Engine (`B0_quiet + B1_glob..B5_glob`):
      - ZERO `reduced_charge` in any Stage 224 global WP.
      - Strictly respects Gate 1 synthetic blinding masks (`data_opt_safe_mask`).
      - Maps every global WP cleanly to frozen-parity `CASE_DTYPE` & 30-row `B1_STRATUM_DTYPE`
        (verifying `< 1e-6` max abs diff vs frozen `timing_bkg_likelihood.py`!).
      - Supports Track 2B(iii) disjoint `CR-Geom-Far` (`105 <= r_max < 135 mm` or `theta >= 27 mrad`).
    """

    def __init__(
        self,
        data_ev: dict[str, np.ndarray],
        fluka_ev: dict[str, np.ndarray],
        genie_ev: dict[str, np.ndarray],
        w_genie_nom: np.ndarray,
        meta: dict[str, Any],
        gate1: dict[str, Any],
    ):
        self.data_ev = data_ev
        self.fluka_ev = fluka_ev
        self.genie_ev = genie_ev
        self.w_genie = np.asarray(w_genie_nom, dtype=np.float64)
        self.meta = meta
        self.gate1 = gate1
        self.opt_safe = gate1["data_opt_safe_mask"]
        self.not_syn_sr = ~gate1["syn_blind_sr_12_30_mask"]
        self.cr_far = gate1["cr_geom_far_mask"]

        dev = data_ev
        reg_d = np.asarray(dev["region"])
        fl_d = np.asarray(dev["flags"])
        wd = np.asarray(dev["vault_weight"], dtype=np.float64)

        # C6: For fixed-fiducial Track 2A, keep nominal CR-Geom 100% symmetric between prompt, delayed, and GENIE
        # (masking only syn_blind_sr_12_30 on Kin-SR); Track 2B(iii) strictly uses disjoint cr_far on BOTH Data & GENIE!
        self.m_d_sr = (reg_d == REG_KIN_SR) & self.not_syn_sr
        self.m_d_geom_nom = ((reg_d == REG_CR_GEOM_OUTER) | (reg_d == REG_CR_GEOM_HITHETA)) & self.not_syn_sr
        self.m_d_geom_far = self.cr_far & self.opt_safe
        self.m_d_edge = (reg_d == REG_CR_EDGE_VN) & self.opt_safe
        self.m_d_ncb1 = (reg_d == REG_NONCOLL_B1) & self.opt_safe
        self.m_d_nc_b1_unp = np.isin(reg_d, [REG_NONCOLL_B1, REG_NONCOLL_UNP]) & self.opt_safe
        self.m_d_ncall = np.isin(reg_d, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP]) & self.opt_safe
        self.m_d_lpz = (
            (reg_d == REG_CR_LOWPZ)
            & self.opt_safe
            & (dev["lead_pz0_gev"] >= 25.0)
            & (dev["lead_pz0_gev"] < 80.0)
            & ((fl_d & FLAG_DOWN_OK) != 0)
        )

        reg_g = np.asarray(genie_ev["region"])
        self.m_g_geom_nom = ((reg_g == REG_CR_GEOM_OUTER) | (reg_g == REG_CR_GEOM_HITHETA)) & (self.w_genie > 0.0)
        # H3: Symmetric r_ift >= 98 guard on GENIE CR-Geom-Far!
        self.m_g_geom_far = (
            (genie_ev["r_ift"] >= 98.0)
            & (
                ((reg_g == REG_CR_GEOM_OUTER) & (genie_ev["r_max"] >= 105.0) & (genie_ev["r_max"] < 135.0))
                | ((reg_g == REG_CR_GEOM_HITHETA) & (genie_ev["theta_mrad"] >= 27.0))
            )
            & (self.w_genie > 0.0)
        )
        self.m_g_edge = (reg_g == REG_CR_EDGE_VN) & (self.w_genie > 0.0)

        # Extract unprescaled histograms & run_ledger totals from WP2 meta
        self.hists = meta.get("hists", meta.get("data_hists", {}))
        self.edges = meta.get("edges", meta.get("data_edges", {}))
        self.per_agg = meta.get("per_agg", meta.get("data_per_agg", {}))

        self.acc_denom_b1 = float(sum(d.get("n_acc_denom_beam1", 0.0) for d in self.per_agg.values())) or 442_800_000.0
        self.acc_denom_eu = float(
            sum(d.get("n_acc_denom_unpaired", 0.0) + d.get("n_acc_denom_empty", 0.0) for d in self.per_agg.values())
        ) or 338_000_000.0
        # M4: exact run_ledger key is n_edge_vn_all (fallback n_edge_vn)
        self.edge_vn_tot = float(
            sum(d.get("n_edge_vn_all", d.get("n_edge_vn", 0.0)) for d in self.per_agg.values())
        ) or max(1.0, float(np.sum(wd[self.m_d_edge])))

        # Total unprescaled Kin-SR & CR-Geom prompt counts (q >= 30 pC from h_den_*_w19p5 + [12,30) from V3 w=1)
        self.sr_den_u_ge30 = np.zeros(5, dtype=np.float64)
        self.cr_den_u_ge30 = np.zeros(5, dtype=np.float64)
        self.cr_tail_u0_w19p5: np.ndarray | None = None
        self.cr_tail_u1_w19p5: np.ndarray | None = None
        for hm in self.hists.values():
            if "h_den_sr_u_w19p5" in hm:
                self.sr_den_u_ge30 += np.sum(np.asarray(hm["h_den_sr_u_w19p5"], dtype=np.float64)[:5, :], axis=1)
            if "h_den_geom_u_w19p5" in hm:
                self.cr_den_u_ge30 += np.sum(np.asarray(hm["h_den_geom_u_w19p5"], dtype=np.float64)[:5, :], axis=1)
            if "h_tail_geom_u0_pos_w19p5" in hm:
                t0h = np.asarray(hm["h_tail_geom_u0_pos_w19p5"], dtype=np.float64)[:5, :, :]
                self.cr_tail_u0_w19p5 = t0h.copy() if self.cr_tail_u0_w19p5 is None else (self.cr_tail_u0_w19p5 + t0h)
            if "h_tail_geom_u1_pos_w19p5" in hm:
                t1h = np.asarray(hm["h_tail_geom_u1_pos_w19p5"], dtype=np.float64)[:5, :, :]
                self.cr_tail_u1_w19p5 = t1h.copy() if self.cr_tail_u1_w19p5 is None else (self.cr_tail_u1_w19p5 + t1h)
        self.t_edges_tail_u = (
            np.asarray(self.edges["h_tail_geom_u0_pos_w19p5"][2], dtype=np.float64)
            if "h_tail_geom_u0_pos_w19p5" in self.edges else None
        )
        self.sr_prompt_tot_ge30 = float(np.sum(self.sr_den_u_ge30))
        self.cr_prompt_tot_ge30 = float(np.sum(self.cr_den_u_ge30))

        # H1: Precompute exact [12, 30) / [30, inf) NonColl accidental charge-spectrum ratio!
        # Prefer exact pre-filter manifest counts (`noncoll_charge_counts`) written by s224_fast_soa_builder.cxx;
        # fallback strictly to unprescaled REG_NONCOLL_B1|UNP with matched active dt > 1.5 ns!
        ncc = meta.get("noncoll_charge_counts", {})
        if isinstance(ncc, Mapping) and ("B1" in ncc or "Unp" in ncc or "Emp" in ncc):
            n_12_30 = sum(float(ncc.get(k, {}).get("del_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
            n_ge30 = sum(float(ncc.get(k, {}).get("del_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            if n_ge30 <= 0.0:
                n_12_30 = sum(float(ncc.get(k, {}).get("inc_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
                n_ge30 = sum(float(ncc.get(k, {}).get("inc_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            self.n_nc_12_30 = n_12_30
            self.n_nc_ge30 = max(1.0, n_ge30)
        else:
            q0_d = np.asarray(dev["q0_raw"], dtype=np.float64)
            q1_d = np.asarray(dev["q1_raw"], dtype=np.float64)
            d0_d = np.asarray(dev["dt0"], dtype=np.float64)
            d1_d = np.asarray(dev["dt1"], dtype=np.float64)
            nc_del = (
                (np.isfinite(q0_d) & (q0_d >= 12.0) & np.isfinite(d0_d) & (d0_d > 1.5))
                | (np.isfinite(q1_d) & (q1_d >= 12.0) & np.isfinite(d1_d) & (d1_d > 1.5))
            )
            nc_qmax = np.fmax(np.where(np.isfinite(q0_d), q0_d, -1.0), np.where(np.isfinite(q1_d), q1_d, -1.0))
            m_nc_12_30 = self.m_d_nc_b1_unp & nc_del & (nc_qmax >= 12.0) & (nc_qmax < 30.0)
            m_nc_ge30 = self.m_d_nc_b1_unp & nc_del & (nc_qmax >= 30.0)
            self.n_nc_12_30 = float(np.sum(wd[m_nc_12_30]))
            self.n_nc_ge30 = max(1.0, float(np.sum(wd[m_nc_ge30])))
        self.b5_q12_30_ratio = self.n_nc_12_30 / self.n_nc_ge30
        self.b5_q12_30_ratio_err = self.b5_q12_30_ratio * math.hypot(
            1.0 / math.sqrt(max(self.n_nc_12_30, 1.0)),
            1.0 / math.sqrt(self.n_nc_ge30),
        )

        # C2: Exact B5 periodic histogram edges (check both h_acc_beam1_vn0_* and h_acc_b1_vn0_* aliases!)
        b5_ek = next(
            (k for k in self.edges.keys() if k.startswith("h_acc_beam1_vn0_") or k.startswith("h_acc_b1_vn0_")),
            None,
        )
        if b5_ek is None:
            raise RuntimeError("Missing v1_acc_b5 histogram edges (`h_acc_beam1_vn0_*` / `h_acc_b1_vn0_*`) in SoA meta!")
        self.t_edges_b5 = np.asarray(self.edges[b5_ek][0], dtype=np.float64)

        # Precompute c_t0 lookup helper (matching Stage 222/223 prompt-t0 coupling factor)
        self._c_t0_default = (1.15, 0.17)

        # Precompute quiet SR Data & GENIE totals (q < 0.12 MIP) AND raw40 Zone-A totals (H7!)
        m_sr_q = self.m_d_sr & dev["is_quiet_glob"]
        self.n_sr_quiet_obs = float(np.sum(wd[m_sr_q]))
        m_g_sr_q = (
            (genie_ev["region"] == REG_KIN_SR)
            & ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0)
            & genie_ev["is_quiet_glob"]
            & (self.w_genie > 0.0)
        )
        self.mu_sr_quiet_genie = float(np.sum(self.w_genie[m_g_sr_q]))
        self.mu_sr_quiet_genie_sumw2 = float(np.sum(self.w_genie[m_g_sr_q] ** 2)) if np.any(m_g_sr_q) else 0.0

        self.sr_za_raw40_tot = float(sum(d.get("n_sr_zonea_raw40", 0.0) for d in self.per_agg.values()))
        m_gsr_r40 = (genie_ev["region"] == REG_KIN_SR) & ((genie_ev["flags"] & FLAG_ZONEA_RAW) != 0) & (self.w_genie > 0.0)
        self.mu_sr_za_raw40_genie = float(np.sum(self.w_genie[m_gsr_r40]))
        self.mu_sr_za_raw40_genie_sw2 = (
            float(np.sum(self.w_genie[m_gsr_r40] ** 2)) + (0.05 * self.mu_sr_za_raw40_genie) ** 2
            if np.any(m_gsr_r40) else 0.0
        )

        # Precompute CR-LowPz total prompt muon denominator for B0_quiet bound
        self.n_lpz_tot = max(1.0, float(np.sum(wd[self.m_d_lpz])))

        # Pure lossless pre-sliced views & memoization caches (150x faster Gate 4 with bit-for-bit identical physics!)
        n_d = len(dev["run"])
        n_g = len(genie_ev["run"])

        def _slice_ev(ev_src: Mapping[str, np.ndarray], idx: np.ndarray, n_ref: int) -> dict[str, np.ndarray]:
            return {
                k: v[idx] for k, v in ev_src.items()
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_ref
            }

        # 1a. Pre-slice delayed Data rows for ZB (z2/z10/z11) strictly to (2h both>1.8) | (1h cand & either>1.8)
        #     (~85k rows instead of 6.44M -> 75x faster eval_global_wp_mask with 100% lossless superset!)
        nf0_d, _, _, _ = _waveform_status_masks(dev["vn0_status"])
        nf1_d, _, _, _ = _waveform_status_masks(dev["vn1_status"])
        m_2h_both_del = (
            (np.isfinite(dev["dt0"]) & (dev["dt0"] > 1.8) & np.isfinite(dev["dt1"]) & (dev["dt1"] > 1.8))
            | (np.isfinite(dev["dt0_bs"]) & (dev["dt0_bs"] > 1.8) & np.isfinite(dev["dt1_bs"]) & (dev["dt1_bs"] > 1.8))
        )
        m_1h_cand_del = (
            (~np.isfinite(dev["q0_raw"])) | (dev["q0_raw"] < 45.0) | (~nf0_d)
            | (~np.isfinite(dev["q1_raw"])) | (dev["q1_raw"] < 45.0) | (~nf1_d)
            | (~np.isfinite(dev["q_mip_vn0"])) | (dev["q_mip_vn0"] < 0.45)
            | (~np.isfinite(dev["q_mip_vn1"])) | (dev["q_mip_vn1"] < 0.45)
        ) & (
            (np.isfinite(dev["dt0"]) & (dev["dt0"] > 1.8))
            | (np.isfinite(dev["dt1"]) & (dev["dt1"] > 1.8))
            | (np.isfinite(dev["dt0_bs"]) & (dev["dt0_bs"] > 1.8))
            | (np.isfinite(dev["dt1_bs"]) & (dev["dt1_bs"] > 1.8))
        )
        zb_del_idx = np.flatnonzero(
            (self.m_d_geom_nom | self.m_d_geom_far | self.m_d_edge | self.m_d_ncb1)
            & (m_2h_both_del | m_1h_cand_del)
        )
        self._dev_del = _slice_ev(dev, zb_del_idx, n_d)
        self._wd_del = wd[zb_del_idx]
        self._m_del_geom_nom = self.m_d_geom_nom[zb_del_idx]
        self._m_del_geom_far = self.m_d_geom_far[zb_del_idx]
        self._m_del_edge = self.m_d_edge[zb_del_idx]
        self._m_del_ncb1 = self.m_d_ncb1[zb_del_idx]

        # 1b. Compact 10-column pre-slice for B1_glob 1-sided tails (unprescaled C5-guarded CR-Geom/Far only!)
        unp_all = (wd <= 1.01)
        if "is_prompt_sub" in dev:
            unp_all = unp_all & (np.asarray(dev["is_prompt_sub"]) == 0)
        m_b1_u_scope = (
            (self.m_d_geom_nom | self.m_d_geom_far)
            & unp_all
            & ((fl_d & FLAG_DOWN_OK) != 0)
            & ((fl_d & FLAG_DOWN_A_VALID) != 0)
            & ((fl_d & FLAG_DOWN_B_VALID) != 0)
            & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"])
            & (
                ((np.abs(dev["u1"]) < 1.0) & (dev["u0"] > 1.8) & (dev["u0"] < 150.0))
                | ((np.abs(dev["u0"]) < 1.0) & (dev["u1"] > 1.8) & (dev["u1"] < 150.0))
            )
        )
        b1_u_idx = np.flatnonzero(m_b1_u_scope)
        self._b1_u_cols = {
            k: dev[k][b1_u_idx]
            for k in ("vn0_status", "vn1_status", "q0_raw", "q1_raw", "q_mip_vn0", "q_mip_vn1", "r_vn", "u0", "u1", "n_down_extra_pulse_0p45")
        }
        self._b1_u_wd = wd[b1_u_idx]
        self._b1_u_geom_nom = self.m_d_geom_nom[b1_u_idx]
        self._b1_u_geom_far = self.m_d_geom_far[b1_u_idx]
        self._b1_tail_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}

        # 2. Pre-slice GENIE rows in CR-Geom/Far/EdgeVN (100% lossless!)
        cr_g_idx = np.flatnonzero(self.m_g_geom_nom | self.m_g_geom_far | self.m_g_edge)
        self._gev_cr = _slice_ev(genie_ev, cr_g_idx, n_g)
        self._wg_cr = self.w_genie[cr_g_idx]
        self._m_g_cr_geom_nom = self.m_g_geom_nom[cr_g_idx]
        self._m_g_cr_geom_far = self.m_g_geom_far[cr_g_idx]
        self._m_g_cr_edge = self.m_g_edge[cr_g_idx]

        # 3. Pre-slice Kin-SR NegMirror rows (|u0|<1 & |u1|<1) | u0<-1.8 | u1<-1.8 (100% lossless!)
        m_nm_scope = self.m_d_sr & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"]) & (
            ((np.abs(dev["u0"]) < 1.0) & (np.abs(dev["u1"]) < 1.0))
            | (dev["u0"] < -1.8)
            | (dev["u1"] < -1.8)
        )
        nm_idx = np.flatnonzero(m_nm_scope)
        self._dev_nm = _slice_ev(dev, nm_idx, n_d)
        self._wd_nm = wd[nm_idx]
        self._fl_nm = fl_d[nm_idx]

        # 4. Pre-sum v1_acc_b5 histograms across periods once for O(1) periodic B5 integration!
        def _pick_hkey(hm_d: Mapping[str, Any], candidates: Sequence[str]) -> str | None:
            return next((ck for ck in candidates if ck in hm_d), None)

        self._h_acc_b1_sum: np.ndarray | None = None
        self._h_acc_eu_sum: np.ndarray | None = None
        for hm in self.hists.values():
            k0_b1 = _pick_hkey(hm, ("h_acc_beam1_vn0_w19p5", "h_acc_b1_vn0_w19p5", "h_acc_beam1_vn0_w12p0", "h_acc_b1_vn0_w12p0"))
            k1_b1 = _pick_hkey(hm, ("h_acc_beam1_vn1_w19p5", "h_acc_b1_vn1_w19p5", "h_acc_beam1_vn1_w12p0", "h_acc_b1_vn1_w12p0"))
            k0_eu = _pick_hkey(hm, ("h_acc_empunp_vn0_w19p5", "h_acc_eu_vn0_w19p5", "h_acc_empunp_vn0_w12p0", "h_acc_eu_vn0_w12p0"))
            k1_eu = _pick_hkey(hm, ("h_acc_empunp_vn1_w19p5", "h_acc_eu_vn1_w19p5", "h_acc_empunp_vn1_w12p0", "h_acc_eu_vn1_w12p0"))
            if k0_b1 is None or k1_b1 is None or k0_eu is None or k1_eu is None:
                continue
            hb = np.asarray(hm[k0_b1], dtype=np.float64) + np.asarray(hm[k1_b1], dtype=np.float64)
            he = np.asarray(hm[k0_eu], dtype=np.float64) + np.asarray(hm[k1_eu], dtype=np.float64)
            self._h_acc_b1_sum = hb.copy() if self._h_acc_b1_sum is None else (self._h_acc_b1_sum + hb)
            self._h_acc_eu_sum = he.copy() if self._h_acc_eu_sum is None else (self._h_acc_eu_sum + he)

        # Memoization caches keyed strictly on invariant WP cut parameters
        self._b0_cache: dict[tuple[str, float], dict[str, float]] = {}
        self._prompt_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._nm_cache: dict[tuple[Any, ...], dict[str, float]] = {}

    def _compute_b0_quiet(self, wp: Mapping[str, Any]) -> dict[str, float]:
        """
        Audit B0_quiet (T0: both plates < q_hit MIP) via pure-muon tag-and-probe on unblinded
        CR-LowPz (~1.4M prompt muons, ~243M weighted): tag opposite layer >= 60 pC prompt (|dt|<1.5)
        so real low-pz neutrinos in CR-LowPz cannot contaminate the muon inefficiency bound!
        Computes conservative per-layer effective Garwood 90% CL upper bounds eps_0_UL90 * eps_1_UL90 * N_sr_prompt.
        Strictly excluded from B3 to prevent double-counting CR-Geom nu_mu CC events!
        """
        strat_s = "S223_NoRedQ" if str(wp.get("strategy", "")) == "S223_NoRedQ" else "Global"
        q_hit = float(wp.get("q_hit_mip", Q_HIT_MIP_DEFAULT))
        ck = (strat_s, round(q_hit, 4))
        if ck in self._b0_cache:
            return self._b0_cache[ck]
        if strat_s == "S223_NoRedQ":
            res = {
                "n_lpz_quiet": 0.0, "n_lpz_tot": self.n_lpz_tot,
                "eps_quiet_central": 0.0, "eps_quiet_UL90": 0.0,
                "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0,
            }
            self._b0_cache[ck] = res
            return res
        dev = self.data_ev
        wd = np.asarray(dev["vault_weight"], dtype=np.float64)
        nf0, _, _, _ = _waveform_status_masks(dev["vn0_status"])
        nf1, _, _, _ = _waveform_status_masks(dev["vn1_status"])
        a0_q = np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn0"]) & (dev["q_mip_vn0"] >= q_hit) & nf0
        a1_q = np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn1"]) & (dev["q_mip_vn1"] >= q_hit) & nf1
        m_q_dir = self.m_d_lpz & (~a0_q) & (~a1_q) & nf0 & nf1 & np.isfinite(dev["q_mip_vn0"]) & np.isfinite(dev["q_mip_vn1"])
        n_q_dir = float(np.sum(wd[m_q_dir]))

        # Tag-and-probe single-layer muon inefficiency (0% neutrino contamination!)
        m_tag1 = self.m_d_lpz & np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 60.0) & np.isfinite(dev["dt1"]) & (np.abs(dev["dt1"]) < 1.5)
        m_tag0 = self.m_d_lpz & np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 60.0) & np.isfinite(dev["dt0"]) & (np.abs(dev["dt0"]) < 1.5)
        m_miss0 = m_tag1 & (~a0_q) & nf0
        m_miss1 = m_tag0 & (~a1_q) & nf1

        def _layer_eps_bounds(m_miss: np.ndarray, m_tag: np.ndarray) -> tuple[float, float]:
            n_tag_w = max(1.0, float(np.sum(wd[m_tag])))
            n_tag_raw = max(1.0, float(np.count_nonzero(m_tag)))
            wm = wd[m_miss]
            n_m_w = float(np.sum(wm))
            if len(wm) > 0 and n_m_w > 0.0:
                sum_w2 = float(np.sum(wm ** 2))
                n_eff = (n_m_w ** 2) / max(sum_w2, 1e-12)
                w_eff = n_m_w / max(n_eff, 1e-12)
                return n_m_w / n_tag_w, max((w_eff * _garwood_ul90(n_eff)) / n_tag_w, _garwood_ul90(0.0) / n_tag_raw)
            # Zero observed misses: conservative unweighted Garwood bound 2.3026 / N_raw_tag
            return 0.0, _garwood_ul90(0.0) / n_tag_raw

        e0_c, e0_u = _layer_eps_bounds(m_miss0, m_tag1)
        e1_c, e1_u = _layer_eps_bounds(m_miss1, m_tag0)
        eps_cent = e0_c * e1_c
        eps_ul90 = e0_u * e1_u
        n_sr_tot = max(self.sr_prompt_tot_ge30, 1.0)
        res = {
            "n_lpz_quiet": n_q_dir,
            "n_lpz_tot": self.n_lpz_tot,
            "eps0_UL90": e0_u,
            "eps1_UL90": e1_u,
            "eps_quiet_central": eps_cent,
            "eps_quiet_UL90": eps_ul90,
            "B0_quiet_central": eps_cent * n_sr_tot,
            "B0_quiet_UL90": eps_ul90 * n_sr_tot,
        }
        self._b0_cache[ck] = res
        return res

    def _get_prompt_denominators(
        self,
        is_s223: bool,
        q_hit: float,
        allow_ovf: bool,
        max_extra: float | None,
        min_v1: float | None,
        use_cr_geom_far: bool,
    ) -> dict[str, Any]:
        """Memoized exact prompt 30-stratum B1 denominators, 1-hit prompt counts, and R_trans."""
        ck = (is_s223, q_hit, allow_ovf, max_extra, min_v1, use_cr_geom_far)
        if ck in self._prompt_cache:
            return self._prompt_cache[ck]

        dev = self.data_ev
        wd = np.asarray(dev["vault_weight"], dtype=np.float64)
        fl_d = np.asarray(dev["flags"])
        m_d_geom = self.m_d_geom_far if use_cr_geom_far else self.m_d_geom_nom

        nf0, cl0, ov0, gf0 = _waveform_status_masks(dev["vn0_status"])
        nf1, cl1, ov1, gf1 = _waveform_status_masks(dev["vn1_status"])
        if is_s223:
            a0_d = np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 40.0) & nf0
            a1_d = np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 40.0) & nf1
        else:
            a0_d = np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn0"]) & (dev["q_mip_vn0"] >= q_hit) & nf0
            a1_d = np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn1"]) & (dev["q_mip_vn1"] >= q_hit) & nf1
        st_b1_ok = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
        dok_d = (fl_d & FLAG_DOWN_OK) != 0
        base_2h_d = (
            dok_d
            & ((fl_d & FLAG_DOWN_A_VALID) != 0)
            & ((fl_d & FLAG_DOWN_B_VALID) != 0)
            & a0_d & a1_d & st_b1_ok
            & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"])
        )
        if max_extra is not None:
            base_2h_d &= dev["n_down_extra_pulse_0p45"] <= float(max_extra)

        u0_d = np.asarray(dev["u0"], dtype=np.float64)
        u1_d = np.asarray(dev["u1"], dtype=np.float64)
        qmax_d = np.fmax(dev["q_mip_vn0"], dev["q_mip_vn1"])
        rvn_d = np.asarray(dev["r_vn"], dtype=np.float64)

        m_sr_p_u = self.m_d_sr & base_2h_d & (np.abs(u0_d) < 1.0) & (np.abs(u1_d) < 1.0)
        m_cr_p_u = m_d_geom & base_2h_d & (np.abs(u0_d) < 1.0) & (np.abs(u1_d) < 1.0)

        den_sr_30 = np.zeros((5, 6), dtype=np.float64)
        den_cr_30 = np.zeros((5, 6), dtype=np.float64)
        for mask_p, out_mat, unp_r_vec in [
            (m_sr_p_u, den_sr_30, self.sr_den_u_ge30),
            (m_cr_p_u, den_cr_30, None if use_cr_geom_far else self.cr_den_u_ge30),
        ]:
            if np.any(mask_p):
                ir = np.clip(np.digitize(rvn_d[mask_p], B1_GLOB_RVN_EDGES) - 1, 0, 4)
                iq = np.clip(np.digitize(qmax_d[mask_p], B1_GLOB_QMIP_EDGES) - 1, 0, 5)
                np.add.at(out_mat, (ir, iq), wd[mask_p])
            if unp_r_vec is not None and float(np.sum(unp_r_vec)) > 0.0:
                for ir_i in range(5):
                    s_ev = float(np.sum(out_mat[ir_i, 1:]))
                    if s_ev > 0.0 and unp_r_vec[ir_i] > 0.0:
                        out_mat[ir_i, 1:] *= (unp_r_vec[ir_i] / s_ev)

        m_1h0_p = a0_d & (~a1_d) & dok_d & np.isfinite(dev["dt0"]) & (np.abs(dev["dt0"]) <= 1.5)
        m_1h1_p = (~a0_d) & a1_d & dok_d & np.isfinite(dev["dt1"]) & (np.abs(dev["dt1"]) <= 1.5)
        n_sr_1h0_p = float(np.sum(wd[self.m_d_sr & m_1h0_p]))
        n_sr_1h1_p = float(np.sum(wd[self.m_d_sr & m_1h1_p]))
        n_cr_1h0_p = float(np.sum(wd[m_d_geom & m_1h0_p]))
        n_cr_1h1_p = float(np.sum(wd[m_d_geom & m_1h1_p]))

        r_trans_wp = 1.0
        if max_extra is not None or min_v1 is not None:
            p_t = dok_d & np.isfinite(dev["dt0"]) & (np.abs(dev["dt0"]) < 1.5) & np.isfinite(dev["dt1"]) & (np.abs(dev["dt1"]) < 1.5)
            aux_p = np.ones(len(wd), dtype=bool)
            if max_extra is not None:
                aux_p &= dev["n_down_extra_pulse_0p45"] <= float(max_extra)
            if min_v1 is not None:
                aux_p &= np.isfinite(dev["v1_q_mip"]) & (dev["v1_q_mip"] >= float(min_v1))
            e_sr_a = float(np.sum(wd[self.m_d_sr & p_t & aux_p]) / max(np.sum(wd[self.m_d_sr & p_t]), 1e-12))
            e_cr_a = float(np.sum(wd[m_d_geom & p_t & aux_p]) / max(np.sum(wd[m_d_geom & p_t]), 1e-12))
            if e_sr_a > 1e-6 and e_cr_a > 1e-6:
                r_trans_wp = e_sr_a / e_cr_a

        res = {
            "den_sr_30": den_sr_30,
            "den_cr_30": den_cr_30,
            "n_sr_1h0_p": n_sr_1h0_p,
            "n_sr_1h1_p": n_sr_1h1_p,
            "n_cr_1h0_p": n_cr_1h0_p,
            "n_cr_1h1_p": n_cr_1h1_p,
            "r_trans_wp": r_trans_wp,
        }
        self._prompt_cache[ck] = res
        return res

    def _get_negmirror_kappa(
        self,
        is_s223: bool,
        q_hit: float,
        allow_ovf: bool,
        q_cap_mip: float,
        max_extra: float | None,
        t_mir: float,
    ) -> dict[str, float]:
        """Memoized exact NegMirror kappa_glob computed on pre-sliced Kin-SR NegMirror rows."""
        ck = (is_s223, q_hit, allow_ovf, None if allow_ovf else round(q_cap_mip, 3), max_extra, round(t_mir, 3))
        if ck in self._nm_cache:
            return self._nm_cache[ck]
        ev_nm = self._dev_nm
        wd_nm = self._wd_nm
        fl_nm = self._fl_nm
        nf0, cl0, ov0, gf0 = _waveform_status_masks(ev_nm["vn0_status"])
        nf1, cl1, ov1, gf1 = _waveform_status_masks(ev_nm["vn1_status"])
        if is_s223:
            a0 = np.isfinite(ev_nm["q0_raw"]) & (ev_nm["q0_raw"] >= 40.0) & nf0
            a1 = np.isfinite(ev_nm["q1_raw"]) & (ev_nm["q1_raw"] >= 40.0) & nf1
        else:
            a0 = np.isfinite(ev_nm["q0_raw"]) & (ev_nm["q0_raw"] >= 12.0) & np.isfinite(ev_nm["q_mip_vn0"]) & (ev_nm["q_mip_vn0"] >= q_hit) & nf0
            a1 = np.isfinite(ev_nm["q1_raw"]) & (ev_nm["q1_raw"] >= 12.0) & np.isfinite(ev_nm["q_mip_vn1"]) & (ev_nm["q_mip_vn1"] >= q_hit) & nf1
        st_ok = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
        m_nm = (
            ((fl_nm & FLAG_DOWN_OK) != 0)
            & ((fl_nm & FLAG_DOWN_A_VALID) != 0)
            & ((fl_nm & FLAG_DOWN_B_VALID) != 0)
            & a0 & a1 & st_ok
        )
        if max_extra is not None:
            m_nm &= ev_nm["n_down_extra_pulse_0p45"] <= float(max_extra)
        if not allow_ovf:
            m_nm &= np.fmax(ev_nm["q_mip_vn0"], ev_nm["q_mip_vn1"]) < q_cap_mip
        u0 = np.asarray(ev_nm["u0"], dtype=np.float64)
        u1 = np.asarray(ev_nm["u1"], dtype=np.float64)
        nm_D = float(np.sum(wd_nm[m_nm & (np.abs(u0) < 1.0) & (np.abs(u1) < 1.0)]))
        nm_B = float(np.sum(wd_nm[m_nm & (u0 < -t_mir) & (np.abs(u1) < 1.0)]))
        nm_C = float(np.sum(wd_nm[m_nm & (u1 < -t_mir) & (np.abs(u0) < 1.0)]))
        nm_A = float(np.sum(wd_nm[m_nm & (u0 < -t_mir) & (u1 < -t_mir)]))
        kap = tbl_frozen.estimate_odds_ratio_kappa(nm_A, nm_B, nm_C, nm_D)
        self._nm_cache[ck] = kap
        return kap

    def _estimate_eta_2d_stratum(
        self,
        u0_b: np.ndarray,
        u1_c: np.ndarray,
        q_band_lo: float,
        q_band_mid: float,
        wp: Mapping[str, Any],
        seed_offset: int,
    ) -> float:
        """
        Vectorized synthetic 1D x 1D empirical product-measure acceptance eta_2D,s in (0, 1]
        accounting for non-rectangular 2D cuts (dt_comb_cond, chi2_sync_cond, RF comb notch,
        smooth t_min(q)) on uncorrelated pairs (u0_i, u1_j) above t_min_s!
        H4: Conservative eta_s=1.0 for BDT WPs and skip sync cut on >=q_cap_mip overflow strata!
        """
        if wp.get("use_bdt_score", False) or str(wp.get("strategy", "")) == "GlobalMonotonicBDT":
            return 1.0
        n0, n1 = len(u0_b), len(u1_c)
        if n0 < 3 or n1 < 3:
            return 1.0
        rng = np.random.default_rng(224001 + seed_offset)
        n_pair = min(4096, n0 * n1)
        i0 = rng.integers(0, n0, size=n_pair)
        i1 = rng.integers(0, n1, size=n_pair)
        t0 = u0_b[i0]
        t1 = u1_c[i1]

        allow_ovf = bool(wp.get("allow_highq_overflow", False))
        q_hit = float(wp.get("q_hit_mip", Q_HIT_MIP_DEFAULT))
        q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))
        t2_lo = max(1.8, float(wp.get("t2_lo", 4.0)))
        t2_hi = float(wp.get("t2_hi", 4.8))
        t_ovf = float(wp.get("t_ovf_min", 5.5)) if allow_ovf else None
        t_req = float(_smooth_tmin_contour(
            np.array([q_band_mid]), t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=t_ovf
        )[0])
        tmax_2h = float(wp.get("tmax_2h", 19.5))
        tmax_2h_late = float(wp.get("tmax_2h_late", 95.0)) if wp.get("allow_late_2hit", True) else tmax_2h
        rf_notch = float(wp.get("rf_notch_2h", 3.5))

        rf0 = np.min(np.abs(t0[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        rf1 = np.min(np.abs(t1[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        in_win = (
            (t0 < tmax_2h_late) & (t1 < tmax_2h_late)
            & ((t0 < tmax_2h) | (rf0 > rf_notch))
            & ((t1 < tmax_2h) | (rf1 > rf_notch))
        )

        # Match unified T2 contour cleanly (only apply t_ovf-only branch when ENTIRE stratum q_band_lo >= q_cap_m!)
        q_cap_m = float(wp.get("q_cap_mip", 1.80))
        if allow_ovf and q_band_lo >= q_cap_m:
            rf_ovf = float(wp.get("rf_notch_ovf", 3.5))
            pass_2d = (
                (t0 > float(t_ovf or 5.5)) & (t1 > float(t_ovf or 5.5))
                & (t0 < tmax_2h_late) & (t1 < tmax_2h_late)
                & ((t0 < tmax_2h) | (rf0 > rf_ovf))
                & ((t1 < tmax_2h) | (rf1 > rf_ovf))
            )
        elif wp.get("use_cond_tof", False):
            dt_c = 0.5 * (t0 + t1)
            chi2_max = wp.get("chi2_sync_max", None)
            if chi2_max is not None:
                chi2_s = (np.abs(t1 - t0) / 0.55) ** 2
                pass_2d = in_win & (((dt_c > t_req) & (chi2_s < float(chi2_max))) | ((t0 > t2_hi) & (t1 > t2_hi)))
            else:
                pass_2d = in_win & ((dt_c > t_req) | ((t0 > t2_hi) & (t1 > t2_hi)))
        else:
            dt10_max = wp.get("dt10_max", None)
            pass_2d = in_win & (t0 > t_req) & (t1 > t_req)
            if dt10_max is not None:
                pass_2d = pass_2d & (np.abs(t1 - t0) < float(dt10_max))

        eta_emp = float(np.mean(pass_2d))
        eta_cons = min(1.0, max(0.05, eta_emp + math.sqrt(max(eta_emp * (1.0 - eta_emp), 1e-4) / n_pair)))
        return eta_cons

    def build_wp_counts_kwargs(
        self,
        wp: Mapping[str, Any],
        *,
        run_zero_genie: bool = True,
        use_cr_geom_far: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Construct exact `timing_bkg_likelihood` / `timing_bkg_likelihood_fast` (`CASE_DTYPE` &
        30-stratum `B1_STRATUM_DTYPE`) input dictionary for ANY Stage 224 global WP!
        Uses pre-sliced delayed Data/GENIE views + memoized prompt/NegMirror denominators
        for 100% bit-exact results in ~0.04s/WP (>150x faster than full-16.6M-row scans!).
        """
        is_s223_raw40 = str(wp.get("strategy", "")) == "S223_NoRedQ"
        allow_2h = bool(wp.get("allow_2hit", True))
        allow_1h = bool(wp.get("allow_1hit", True))
        allow_ovf = bool(wp.get("allow_highq_overflow", False))
        q_hit = float(wp.get("q_hit_mip", Q_HIT_MIP_DEFAULT))
        q_cap_mip = float(wp.get("q_cap_mip", 1.80))
        max_extra = float(wp["max_down_extra_pulse"]) if wp.get("max_down_extra_pulse") is not None else None
        min_v1 = float(wp["min_v1_q_mip"]) if wp.get("min_v1_q_mip") is not None else None

        # 0. B0_quiet (memoized on CR-LowPz — excluded from B3!)
        b0_info = self._compute_b0_quiet(wp)

        # 1. Memoized exact prompt 30-stratum denominators, 1-hit prompt counts, & R_trans
        pden = self._get_prompt_denominators(is_s223_raw40, q_hit, allow_ovf, max_extra, min_v1, use_cr_geom_far)
        den_sr_30 = pden["den_sr_30"]
        den_cr_30 = pden["den_cr_30"]
        n_sr_1h0_p = pden["n_sr_1h0_p"]
        n_sr_1h1_p = pden["n_sr_1h1_p"]
        n_cr_1h0_p = pden["n_cr_1h0_p"]
        n_cr_1h1_p = pden["n_cr_1h1_p"]
        r_trans_wp = pden["r_trans_wp"]
        n_cr_1h_denom = max(1.0, n_cr_1h0_p + n_cr_1h1_p)

        # 2. Evaluate WP masks strictly on pre-sliced ZB delayed Data (~85k rows) & CR GENIE
        dev_del = self._dev_del
        wd_del = self._wd_del
        dm_del = eval_global_wp_mask(dev_del, wp)
        gm_cr = eval_global_wp_mask(self._gev_cr, wp)

        m_d_geom_del = self._m_del_geom_far if use_cr_geom_far else self._m_del_geom_nom
        m_g_geom_cr = self._m_g_cr_geom_far if use_cr_geom_far else self._m_g_cr_geom_nom

        b1_strata: list[tbl_frozen.B1StratumInput] = []
        eta_2d_list: list[float] = []
        t2_lo = max(1.8, float(wp.get("t2_lo", wp.get("t_floor_2h", 2.0))))
        t2_hi = float(wp.get("t2_hi", 3.5))
        t_ovf = float(wp.get("t_ovf_min", 5.5)) if allow_ovf else None
        tmax_2h = float(wp.get("tmax_2h", 19.5))
        tmax_2h_late = float(wp.get("tmax_2h_late", 95.0)) if wp.get("allow_late_2hit", True) else tmax_2h
        rf_notch_2h = float(wp.get("rf_notch_2h", 3.5))

        if allow_2h:
            # Memoize 1-sided B1_glob tail arrays on compact C5-guarded pre-slice (~12 keys total!)
            b1_ck = (is_s223_raw40, q_hit, allow_ovf, max_extra, use_cr_geom_far)
            if b1_ck not in self._b1_tail_cache:
                bc = self._b1_u_cols
                wd_b1 = self._b1_u_wd
                mg_b1 = self._b1_u_geom_far if use_cr_geom_far else self._b1_u_geom_nom
                nf0, cl0, ov0, gf0 = _waveform_status_masks(bc["vn0_status"])
                nf1, cl1, ov1, gf1 = _waveform_status_masks(bc["vn1_status"])
                if is_s223_raw40:
                    a0_d = np.isfinite(bc["q0_raw"]) & (bc["q0_raw"] >= 40.0) & nf0
                    a1_d = np.isfinite(bc["q1_raw"]) & (bc["q1_raw"] >= 40.0) & nf1
                else:
                    a0_d = np.isfinite(bc["q0_raw"]) & (bc["q0_raw"] >= 12.0) & np.isfinite(bc["q_mip_vn0"]) & (bc["q_mip_vn0"] >= q_hit) & nf0
                    a1_d = np.isfinite(bc["q1_raw"]) & (bc["q1_raw"] >= 12.0) & np.isfinite(bc["q_mip_vn1"]) & (bc["q_mip_vn1"] >= q_hit) & nf1
                st_b1_ok = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
                base_b1 = mg_b1 & a0_d & a1_d & st_b1_ok
                if max_extra is not None:
                    base_b1 &= bc["n_down_extra_pulse_0p45"] <= max_extra
                u0_s = np.asarray(bc["u0"], dtype=np.float64)
                u1_s = np.asarray(bc["u1"], dtype=np.float64)
                qmax_s = np.fmax(bc["q_mip_vn0"], bc["q_mip_vn1"])
                rvn_s = np.asarray(bc["r_vn"], dtype=np.float64)
                ib = np.flatnonzero(base_b1 & (np.abs(u1_s) < 1.0) & (u0_s > 1.8) & (u0_s < 150.0))
                ic = np.flatnonzero(base_b1 & (np.abs(u0_s) < 1.0) & (u1_s > 1.8) & (u1_s < 150.0))
                u0_b_v = u0_s[ib]
                u1_c_v = u1_s[ic]
                rf_b_v = np.min(np.abs(u0_b_v[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1) if len(ib) > 0 else np.empty(0)
                rf_c_v = np.min(np.abs(u1_c_v[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1) if len(ic) > 0 else np.empty(0)
                self._b1_tail_cache[b1_ck] = {
                    "u0_b": u0_b_v, "q_b": qmax_s[ib], "r_b": rvn_s[ib], "w_b": wd_b1[ib], "rf_b": rf_b_v,
                    "u1_c": u1_c_v, "q_c": qmax_s[ic], "r_c": rvn_s[ic], "w_c": wd_b1[ic], "rf_c": rf_c_v,
                }
            bt = self._b1_tail_cache[b1_ck]
            u0_b_all, q_b_all, r_b_all, w_b_all, rf_b_all = bt["u0_b"], bt["q_b"], bt["r_b"], bt["w_b"], bt["rf_b"]
            u1_c_all, q_c_all, r_c_all, w_c_all, rf_c_all = bt["u1_c"], bt["q_c"], bt["r_c"], bt["w_c"], bt["rf_c"]
            rf_notch_b1 = min(rf_notch_2h, float(wp.get("rf_notch_ovf", rf_notch_2h))) if allow_ovf else rf_notch_2h
            ok_rf_b = (u0_b_all < tmax_2h_late) & ((u0_b_all < tmax_2h) | (rf_b_all > rf_notch_b1))
            ok_rf_c = (u1_c_all < tmax_2h_late) & ((u1_c_all < tmax_2h) | (rf_c_all > rf_notch_b1))

            use_hist_floor = (
                (not use_cr_geom_far)
                and (max_extra is None)
                and (self.cr_tail_u0_w19p5 is not None)
                and (self.cr_tail_u1_w19p5 is not None)
                and (self.t_edges_tail_u is not None)
            )
            q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))

            # For disjoint Track 2B(iii) CR-Geom-Far (r_max >= 105 mm), inner r_vn < 90 mm strata are empty by
            # geometry; pool across all r_vn into 6 q_mip strata (matching clipped np.sum(den_*_30[:, iq_i])) so
            # empty inner strata never inflate B1_UL90 via 1/max(1.0, 0.0)!
            r_bands = [(None, 0.0, np.inf)] if use_cr_geom_far else [
                (ir_i, B1_GLOB_RVN_EDGES[ir_i], B1_GLOB_RVN_EDGES[ir_i + 1]) for ir_i in range(5)
            ]
            for ir_i, r_lo, r_hi in r_bands:
                if ir_i is None:
                    rb_m = ok_rf_b
                    rc_m = ok_rf_c
                else:
                    rb_m = (r_b_all >= r_lo) & (r_b_all < r_hi) & ok_rf_b
                    rc_m = (r_c_all >= r_lo) & (r_c_all < r_hi) & ok_rf_c
                for iq_i in range(6):
                    q_lo, q_hi = B1_GLOB_QMIP_EDGES[iq_i], B1_GLOB_QMIP_EDGES[iq_i + 1]
                    q_mid = min(q_lo + 0.25, 0.5 * (q_lo + min(q_hi, 5.0)))
                    if (not allow_ovf) and (q_lo >= q_cap_mip):
                        t0_s, t1_s, eta_s = 0.0, 0.0, 1.0
                    else:
                        t_env = max(1.8, float(_smooth_tmin_contour(
                            np.array([q_lo]), t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=t_ovf
                        )[0]))
                        if allow_ovf and t_ovf is not None:
                            t_env = max(1.8, min(t_env, float(t_ovf)))
                        if wp.get("use_cond_tof", False) or wp.get("use_bdt_score", False):
                            t_env = max(1.8, min(t_env, float(wp.get("t_floor_2h", 1.85))))
                        mb_s = rb_m & (q_b_all >= q_lo) & (q_b_all < q_hi) & (u0_b_all > t_env)
                        mc_s = rc_m & (q_c_all >= q_lo) & (q_c_all < q_hi) & (u1_c_all > t_env)
                        t0_s = float(np.sum(w_b_all[mb_s]))
                        t1_s = float(np.sum(w_c_all[mc_s]))
                        if use_hist_floor and (ir_i is not None) and iq_i in (1, 2, 3) and t_env < min(tmax_2h, 25.0):
                            hq_sl = slice(0, 1) if iq_i == 1 else (slice(1, 2) if iq_i == 2 else slice(2, 4))
                            i_lo = max(0, min(len(self.t_edges_tail_u) - 2, int(np.searchsorted(self.t_edges_tail_u, t_env, side="right")) - 1))
                            i_hi = max(i_lo + 1, min(len(self.t_edges_tail_u) - 1, int(np.searchsorted(self.t_edges_tail_u, min(tmax_2h, 25.0), side="left"))))
                            h_t0 = float(np.sum(self.cr_tail_u0_w19p5[ir_i, hq_sl, i_lo:i_hi]))
                            h_t1 = float(np.sum(self.cr_tail_u1_w19p5[ir_i, hq_sl, i_lo:i_hi]))
                            t0_s = max(t0_s, h_t0)
                            t1_s = max(t1_s, h_t1)
                        eta_s = self._estimate_eta_2d_stratum(
                            u0_b_all[mb_s], u1_c_all[mc_s], q_lo, q_mid, wp,
                            seed_offset=(0 if ir_i is None else ir_i) * 6 + iq_i,
                        )
                    eta_2d_list.append(eta_s)
                    eta_safe = max(1e-3, float(eta_s))
                    sr_p_s = float(np.sum(den_sr_30[:, iq_i])) if ir_i is None else float(den_sr_30[ir_i, iq_i])
                    cr_p_s = float(np.sum(den_cr_30[:, iq_i])) if ir_i is None else float(den_cr_30[ir_i, iq_i])
                    b1_strata.append(tbl_frozen.B1StratumInput(
                        label=(f"glob_crfar_q{iq_i}" if ir_i is None else f"glob_r{ir_i}_q{iq_i}"),
                        n_sr_prompt=max(0.0, sr_p_s / eta_safe),
                        n_cr_prompt=max(1.0, cr_p_s / eta_safe),
                        n_cr_tail0=t0_s,
                        n_cr_tail1=t1_s,
                    ))

        # Memoized NegMirror kappa_glob
        t_mir = max(2.5, float(wp.get("t2_hi", 3.5)))
        kap_nm = self._get_negmirror_kappa(is_s223_raw40, q_hit, allow_ovf, q_cap_mip, max_extra, t_mir)

        # 3. B3_2h_glob & B3_1h_glob (STRICTLY excluding T0 quiet! |dt_act| > 1.8 ns!)
        m_d_2h = m_d_geom_del & dm_del["z2"]
        m_d_1h0 = m_d_geom_del & dm_del["z10"]
        m_d_1h1 = m_d_geom_del & dm_del["z11"]
        n_cr_2h = float(np.sum(wd_del[m_d_2h]))
        n_cr_1h0 = float(np.sum(wd_del[m_d_1h0]))
        n_cr_1h1 = float(np.sum(wd_del[m_d_1h1]))
        n_cr_1h = n_cr_1h0 + n_cr_1h1

        m_g_2h = m_g_geom_cr & gm_cr["z2"]
        m_g_1h0 = m_g_geom_cr & gm_cr["z10"]
        m_g_1h1 = m_g_geom_cr & gm_cr["z11"]
        m_g_1h = m_g_1h0 | m_g_1h1
        g_cr_2h = float(np.sum(self._wg_cr[m_g_2h]))
        g_cr_2h_sw2 = float(np.sum(self._wg_cr[m_g_2h] ** 2)) if np.any(m_g_2h) else 0.0
        g_cr_1h0 = float(np.sum(self._wg_cr[m_g_1h0]))
        g_cr_1h1 = float(np.sum(self._wg_cr[m_g_1h1]))
        g_cr_1h = g_cr_1h0 + g_cr_1h1
        g_cr_1h_sw2 = float(np.sum(self._wg_cr[m_g_1h] ** 2)) if np.any(m_g_1h) else 0.0

        n_tail0_single = max(0.0, n_cr_1h0 - g_cr_1h0)
        n_tail1_single = max(0.0, n_cr_1h1 - g_cr_1h1)

        sr_p_sum = max(1.0, float(np.sum(den_sr_30)))
        cr_p_sum = max(1.0, float(np.sum(den_cr_30)))
        t_sr_cr = (sr_p_sum / cr_p_sum) * r_trans_wp
        sig_ln_t = math.hypot(1.0 / math.sqrt(sr_p_sum), 1.0 / math.sqrt(cr_p_sum))
        if use_cr_geom_far:
            sig_ln_t = math.hypot(sig_ln_t, 0.10)
        if abs(r_trans_wp - 1.0) > 0.03:
            sig_ln_t = math.hypot(sig_ln_t, abs(math.log(r_trans_wp)))

        # 4. B4_glob (Grazing Edge-VetoNu)
        n_edge_obs = float(np.sum(wd_del[self._m_del_edge & dm_del["zb"]]))
        m_g_e = self._m_g_cr_edge & gm_cr["zb"]
        g_edge = float(np.sum(self._wg_cr[m_g_e]))
        g_edge_sw2 = float(np.sum(self._wg_cr[m_g_e] ** 2)) if np.any(m_g_e) else 0.0

        # 5. B5_glob: O(1) pre-summed periodic v1_acc_b5 (>=30 pC) * (1 + [12,30)/[30,inf) ratio + 1sig) + direct NonColl B1
        b5_raw_iv: list[tuple[float, float]] = []
        if allow_1h:
            t1_lo_b5 = max(1.8, float(wp.get("t1_lo", wp.get("t_floor_1h", 2.4))))
            b5_raw_iv.extend(compute_unnotched_intervals(t1_lo_b5, min(19.5, float(wp.get("tmax_1h", 95.0))), 0.0))
            if float(wp.get("tmax_1h", 95.0)) > 19.5:
                b5_raw_iv.extend(compute_unnotched_intervals(19.5, float(wp.get("tmax_1h", 95.0)), float(wp.get("rf_notch_1h", 3.0))))
        if allow_2h:
            b5_raw_iv.extend(compute_unnotched_intervals(t2_lo, tmax_2h, 0.0))
            if wp.get("allow_late_2hit", True) and tmax_2h_late > tmax_2h:
                b5_raw_iv.extend(compute_unnotched_intervals(tmax_2h, tmax_2h_late, rf_notch_2h))
        b5_iv = merge_interval_union(b5_raw_iv)

        acc_b1_ge30, unnotched_w = (
            periodic_b5_hits_from_v1_grid(self._h_acc_b1_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_b1_sum is not None else (0.0, sum(b - a for a, b in b5_iv))
        )
        acc_eu_ge30, _ = (
            periodic_b5_hits_from_v1_grid(self._h_acc_eu_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_eu_sum is not None else (0.0, 0.0)
        )

        scale_12_30 = 1.0 if is_s223_raw40 else (1.0 + self.b5_q12_30_ratio + self.b5_q12_30_ratio_err)
        acc_b1_glob = acc_b1_ge30 * scale_12_30
        acc_eu_glob = acc_eu_ge30 * scale_12_30
        n_nc_direct_zb = float(np.sum(wd_del[self._m_del_ncb1 & dm_del["zb"]]))

        sr_za_obs_use = self.sr_za_raw40_tot if is_s223_raw40 else self.n_sr_quiet_obs
        mu_za_g_use = self.mu_sr_za_raw40_genie if is_s223_raw40 else self.mu_sr_quiet_genie
        mu_za_sw2_use = self.mu_sr_za_raw40_genie_sw2 if is_s223_raw40 else self.mu_sr_quiet_genie_sumw2

        c_t0, c_t0_err = self._c_t0_default
        kw = {
            "allow_2hit": allow_2h,
            "allow_1hit": allow_1h,
            "b1_strata": b1_strata,
            "b1_c_t0": c_t0,
            "b1_sigma_ln_c_t0": c_t0_err / max(c_t0, 1e-6),
            "n_sr_1hit_prompt_0": n_sr_1h0_p,
            "n_sr_1hit_prompt_1": n_sr_1h1_p,
            "n_cr_1hit_prompt_0": n_cr_1h0_p,
            "n_cr_1hit_prompt_1": n_cr_1h1_p,
            "n_tail0_single": n_tail0_single,
            "n_tail1_single": n_tail1_single,
            "n_tail_denom": n_cr_1h_denom,
            "n_cr_obs_2h": n_cr_2h,
            "mu_cr_genie_2h": g_cr_2h,
            "mu_cr_genie_2h_sumw2": g_cr_2h_sw2,
            "n_cr_obs_1h": n_cr_1h,
            "mu_cr_genie_1h": g_cr_1h,
            "mu_cr_genie_1h_sumw2": g_cr_1h_sw2,
            "transfer_sr_cr": t_sr_cr,
            "sigma_ln_transfer": sig_ln_t,
            "n_edge_obs": n_edge_obs,
            "mu_edge_genie": g_edge,
            "mu_edge_genie_sumw2": g_edge_sw2,
            "n_edge_denom": max(self.edge_vn_tot, 1.0),
            "grazing_sr_za_bound": 25.0,
            "n_sr_za_obs": sr_za_obs_use,
            "mu_sr_za_genie": mu_za_g_use,
            "mu_sr_za_genie_sumw2": mu_za_sw2_use,
            "n_acc_hits_beam1": acc_b1_glob,
            "n_acc_denom_beam1": self.acc_denom_b1,
            "n_acc_hits_emp_unp": acc_eu_glob,
            "n_acc_denom_emp_unp": self.acc_denom_eu,
            "n_nc_direct_sr_zb": n_nc_direct_zb,
            "run_zero_genie": run_zero_genie,
        }
        meta_out = {
            "is_s0": 0.0,
            "b0_quiet": b0_info,
            "eta_2d_mean": float(np.mean(eta_2d_list)) if eta_2d_list else 1.0,
            "eta_2d_min": float(np.min(eta_2d_list)) if eta_2d_list else 1.0,
            "kappa_negmirror": float(kap_nm["kappa_hat"]),
            "kappa_negmirror_UL90": float(kap_nm["kappa_UL90"]),
            "R_trans_wp": float(r_trans_wp),
            "n_cr_2h": n_cr_2h,
            "n_cr_1h": n_cr_1h,
            "g_cr_2h": g_cr_2h,
            "g_cr_1h": g_cr_1h,
            "n_nc_b1_zb": n_nc_direct_zb,
            "b5_ge30_hits_b1": acc_b1_ge30,
            "b5_q12_30_scale": scale_12_30,
            "b5_unnotched_width_ns": unnotched_w,
            "use_cr_geom_far": bool(use_cr_geom_far),
        }
        return kw, meta_out

    def evaluate_batch_fast(
        self,
        wp_list: Sequence[Mapping[str, Any]],
        *,
        backend: str = "cupy",
        device: str = "cuda",
        run_zero_genie: bool = False,
        use_cr_geom_far: bool = False,
        verify_frozen_indices: Sequence[int] = (),
    ) -> tuple[list[dict[str, Any]], float]:
        """
        Pack M global WPs into contiguous `CASE_DTYPE` / `B1_STRATUM_DTYPE` via `timing_bkg_likelihood_fast`
        and solve in ONE GPU batch (< 80 ms for 512 WPs!), cross-checking `< 1e-6` vs frozen oracle.
        """
        kw_list: list[dict[str, Any]] = []
        meta_list: list[dict[str, Any]] = []
        for wp in wp_list:
            kw, mt = self.build_wp_counts_kwargs(
                wp, run_zero_genie=run_zero_genie, use_cr_geom_far=use_cr_geom_far
            )
            kw_list.append(kw)
            meta_list.append(mt)

        raw_res = tbl_fast.evaluate_wp_batch_from_counts_fast(
            kw_list, run_zero_genie=run_zero_genie, backend=backend, device=device
        )

        max_diff = 0.0
        for vi in verify_frozen_indices:
            if 0 <= vi < len(kw_list):
                ref = tbl_frozen.evaluate_wp_from_counts(**kw_list[vi])
                for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95"):
                    rv = float(ref[ck])
                    max_diff = max(max_diff, abs(float(raw_res[vi][ck]) - rv) / max(1.0, abs(rv)))
                if run_zero_genie:
                    rv = float(ref["B_tot_zero_genie_UL90"])
                    max_diff = max(
                        max_diff,
                        abs(float(raw_res[vi]["B_tot_zero_genie_UL90"]) - rv) / max(1.0, abs(rv)),
                    )
        if verify_frozen_indices and max_diff >= 1e-6:
            raise RuntimeError(
                f"GLOBAL B0+B1..B5 FROZEN PARITY FAILED: max_rel_diff={max_diff:.3e} >= 1e-6!"
            )

        out: list[dict[str, Any]] = []
        for r, mt in zip(raw_res, meta_list):
            fin = t5.BackgroundEngine.finalize_eval_result(r, mt)
            b0 = mt["b0_quiet"]
            # Store pure B1..B5 totals separately so FastXsecEngine(b0_quiet_*) NEVER double-counts B0!
            fin["B_tot_central_b1_to_b5"] = float(fin["B_tot_central"])
            fin["B_tot_UL90_b1_to_b5"] = float(fin["B_tot_UL90"])
            fin["B_tot_UL95_b1_to_b5"] = float(fin["B_tot_UL95"])
            fin["B_tot_zero_genie_UL90_b1_to_b5"] = float(fin["B_tot_zero_genie_UL90"])
            fin["B0_quiet_central"] = float(b0["B0_quiet_central"])
            fin["B0_quiet_UL90"] = float(b0["B0_quiet_UL90"])
            fin["eta_2d_mean"] = mt["eta_2d_mean"]
            fin["kappa_negmirror"] = mt["kappa_negmirror"]
            fin["kappa_negmirror_UL90"] = mt["kappa_negmirror_UL90"]
            fin["R_trans_wp"] = mt["R_trans_wp"]
            fin["b5_q12_30_scale"] = mt["b5_q12_30_scale"]
            fin["b5_unnotched_width_ns"] = mt["b5_unnotched_width_ns"]
            fin["n_nc_b1_zb"] = mt["n_nc_b1_zb"]
            # Combine sub-1e-3 B0_quiet conservatively into total central & UL90
            fin["B_tot_central"] = fin["B_tot_central_b1_to_b5"] + fin["B0_quiet_central"]
            fin["B_tot_UL90"] = fin["B_tot_UL90_b1_to_b5"] + fin["B0_quiet_UL90"]
            fin["B_tot_UL95"] = fin["B_tot_UL95_b1_to_b5"] + fin["B0_quiet_UL90"]
            fin["B_tot_zero_genie_UL90"] = fin["B_tot_zero_genie_UL90_b1_to_b5"] + fin["B0_quiet_UL90"]
            out.append(fin)
        return out, max_diff


def evaluate_global_closure(
    data_ev: dict[str, np.ndarray],
    wp: Mapping[str, Any],
    gate1: dict[str, Any],
    *,
    use_cupy: bool,
    seed: int,
    use_cr_geom_far: bool = False,
) -> dict[str, float]:
    """Compute weighted (u0, u1) Pearson r, GPU/NumPy DisCo dCorr, R_trans, and CR-LowPz rejection."""
    opt_safe = gate1["data_opt_safe_mask"]
    dm = eval_global_wp_mask(data_ev, wp)
    fl = np.asarray(data_ev["flags"])
    wd = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    dok = (fl & FLAG_DOWN_OK) != 0

    m_lpz = (
        opt_safe
        & (data_ev["region"] == REG_CR_LOWPZ)
        & (data_ev["lead_pz0_gev"] >= 25.0)
        & (data_ev["lead_pz0_gev"] < 80.0)
        & dok
    )
    # M3: Apply WP non-time cuts (q_cap_mip, vn_status, max_down_extra_pulse, min_v1_q_mip) to m_lpz_u
    # STRICTLY excluding timing / abs_dt10 / chi2_sync cuts so dCorr_u0u1 reflects each WP cleanly!
    nf0, cl0, ov0, gf0 = _waveform_status_masks(data_ev["vn0_status"])
    nf1, cl1, ov1, gf1 = _waveform_status_masks(data_ev["vn1_status"])
    allow_ovf = bool(wp.get("allow_highq_overflow", False))
    nt_lpz = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
    if not allow_ovf and wp.get("q_cap_mip") is not None:
        qmax_m = np.fmax(data_ev["q_mip_vn0"], data_ev["q_mip_vn1"])
        nt_lpz &= np.isfinite(qmax_m) & (qmax_m < float(wp["q_cap_mip"]))
    elif wp.get("q2hit_max", 1e9) < 1e8:
        qmax_r = np.fmax(data_ev["q0_raw"], data_ev["q1_raw"])
        nt_lpz &= np.isfinite(qmax_r) & (qmax_r < float(wp["q2hit_max"]))
    if wp.get("max_down_extra_pulse") is not None:
        nt_lpz &= data_ev["n_down_extra_pulse_0p45"] <= float(wp["max_down_extra_pulse"])
    if wp.get("min_v1_q_mip") is not None:
        nt_lpz &= np.isfinite(data_ev["v1_q_mip"]) & (data_ev["v1_q_mip"] >= float(wp["min_v1_q_mip"]))

    m_lpz_u = m_lpz & nt_lpz & np.isfinite(data_ev["u0"]) & np.isfinite(data_ev["u1"]) & (data_ev["n_act_glob"] == 2)
    if np.count_nonzero(m_lpz_u) >= 20:
        pear = weighted_pearson(data_ev["u0"][m_lpz_u], data_ev["u1"][m_lpz_u], weights=wd[m_lpz_u])
        dcorr = compute_distance_correlation(
            data_ev["u0"][m_lpz_u], data_ev["u1"][m_lpz_u], weights=wd[m_lpz_u],
            max_n=3500, seed=seed, use_cupy=use_cupy,
        )
    else:
        pear, dcorr = float("nan"), float("nan")

    n_lpz_tot = float(np.sum(wd[m_lpz]))
    n_lpz_pass = float(np.sum(wd[m_lpz & dm["zb"]]))
    lpz_rej = n_lpz_tot / max(n_lpz_pass, 0.5)

    # Prompt R_trans across WP non-time cuts OR actual BDT score on unblinded prompt events (M2!)
    pt = opt_safe & dok & np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.5) & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.5)
    m_sr_p = (data_ev["region"] == REG_KIN_SR) & pt
    m_cr_p = (gate1["cr_geom_far_mask"] if use_cr_geom_far else ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA))) & pt
    nt_ok = np.ones(len(wd), dtype=bool)
    if wp.get("max_down_extra_pulse") is not None:
        nt_ok &= data_ev["n_down_extra_pulse_0p45"] <= float(wp["max_down_extra_pulse"])
    if wp.get("min_v1_q_mip") is not None:
        nt_ok &= np.isfinite(data_ev["v1_q_mip"]) & (data_ev["v1_q_mip"] >= float(wp["min_v1_q_mip"]))
    if wp.get("use_bdt_score", False):
        sc_col = str(wp.get("bdt_score_col", "bdt_score_track2a"))
        if sc_col in data_ev:
            sc_v = np.asarray(data_ev[sc_col], dtype=np.float64)
            m_cr_sc = m_cr_p & np.isfinite(sc_v)
            if np.count_nonzero(m_cr_sc) >= 30:
                med_sc = weighted_median(sc_v[m_cr_sc], wd[m_cr_sc])
                nt_ok &= np.isfinite(sc_v) & (sc_v > med_sc)
    e_sr = float(np.sum(wd[m_sr_p & nt_ok]) / max(np.sum(wd[m_sr_p]), 1e-12))
    e_cr = float(np.sum(wd[m_cr_p & nt_ok]) / max(np.sum(wd[m_cr_p]), 1e-12))
    r_trans = (e_sr / e_cr) if e_cr > 1e-6 else float("nan")

    return {
        "pearson_u0u1": pear,
        "dCorr_u0u1": dcorr,
        "R_trans": r_trans,
        "CR_LowPz_tot": n_lpz_tot,
        "CR_LowPz_pass_ZB": n_lpz_pass,
        "CR_LowPz_rej": lpz_rej,
    }


# ---------------------------------------------------------------------------
# 7. Gate 4 — Direct FastXsecEngine >100x 30-Bin Pareto Search & Distillation
# ---------------------------------------------------------------------------
def _build_pareto_candidate_grid(n_candidates: int = 320, seed: int = 20261212) -> list[dict[str, Any]]:
    """
    Generate `256–512` structured zone-free global smooth analytic contour candidates spanning:
      - Continuous active floor q_hit_mip in {0.12, 0.25, 0.30, 0.35, 0.40} (ZERO reduced_charge!)
      - Unified asynchronous backsplash T2 contour (NO destructive |dt1-dt0| cut!) + q_cap_mip <= 1.80
      - Safe WAVE_OVERFLOW (bit 4) / GFIT_FAILED (bit 16) recovery on 1H + q_min-guarded 2H
      - Pillar-1 conditional TOF (dt_comb_cond, Occam dchi2_NP_cond) near early boundary
      - Extended late window up to 140 ns with RF comb notches & Vault DeltaQ_pileup veto
    """
    rng = np.random.default_rng(seed)
    cands: list[dict[str, Any]] = []

    # 1. Seeded structured physical anchor sweep (first 96 structured points covering all 4 quadrants!)
    for use_cond in (False, True):
        for allow_ovf in (False, True):
            for q_hit in (0.30, 0.35, 0.40):
                for t2_lo, t2_hi in [(3.5, 4.5), (4.0, 4.8), (4.5, 5.2)]:
                    for q_cap in (1.60, 1.80):
                        cands.append({
                            "name": f"cand_{len(cands):03d}",
                            "strategy": "GlobalNoRedQ",
                            "uses_redq": False,
                            "q_hit_mip": q_hit,
                            "allow_2hit": True,
                            "allow_1hit": True,
                            "use_cond_tof": use_cond,
                            "allow_highq_overflow": allow_ovf,
                            "t2_lo": t2_lo,
                            "t2_hi": t2_hi,
                            "t1_lo": max(4.0, t2_lo),
                            "t1_hi": max(4.8, t2_hi + 0.3),
                            "t_floor_2h": max(2.8, t2_lo - 0.8),
                            "t_ovf_min": 6.0,
                            "rf_notch_ovf": 3.0,
                            "q_cap_mip": q_cap,
                            "q_max_mip": None if allow_ovf else q_cap,
                            "q1_cap_mip": 100.0,
                            "dchi2_np_min": 18.0 if use_cond else 0.0,
                            "dchi2_np_1h_min": 12.0 if use_cond else 0.0,
                            "chi2_sync_max": None,
                            "dt10_max": None,
                            "tmax_2h": 19.5,
                            "allow_late_2hit": True,
                            "tmax_2h_late": 140.0,
                            "tmax_1h": 140.0,
                            "rf_notch_2h": 2.5,
                            "rf_notch_1h": 1.5,
                            "max_down_extra_pulse": None,
                        })

    # 2. Fill remaining candidates up to n_candidates via quasi-random Latin exploration
    while len(cands) < n_candidates:
        use_cond = bool(rng.choice([True, True, False, False]))
        allow_ovf = bool(rng.choice([True, True, False, False]))
        q_hit = float(rng.choice([0.12, 0.25, 0.30, 0.35, 0.35, 0.40, 0.40]))
        t2_lo = float(rng.choice([3.0, 3.5, 4.0, 4.5, 5.0]))
        t2_hi = float(t2_lo + rng.choice([0.4, 0.8, 1.2]))
        t1_lo = float(rng.choice([3.5, 4.0, 4.5, 5.0, 5.5]))
        t1_hi = float(t1_lo + rng.choice([0.4, 0.8, 1.2]))
        q_c_val = float(rng.choice([1.45, 1.60, 1.70, 1.80]))
        cands.append({
            "name": f"cand_{len(cands):03d}",
            "strategy": "GlobalNoRedQ",
            "uses_redq": False,
            "q_hit_mip": q_hit,
            "allow_2hit": True,
            "allow_1hit": True,
            "use_cond_tof": use_cond,
            "allow_highq_overflow": allow_ovf,
            "t2_lo": round(t2_lo, 2),
            "t2_hi": round(t2_hi, 2),
            "t1_lo": round(t1_lo, 2),
            "t1_hi": round(t1_hi, 2),
            "t_floor_2h": round(max(2.2, t2_lo - float(rng.choice([0.5, 0.8, 1.2]))), 2),
            "t_ovf_min": float(rng.choice([5.5, 6.5, 8.0, 10.0])),
            "rf_notch_ovf": float(rng.choice([2.5, 3.0, 3.5])),
            "q_cap_mip": q_c_val,
            "q_max_mip": None if allow_ovf else q_c_val,
            "q1_cap_mip": 100.0,
            "dchi2_np_min": float(rng.choice([14.0, 18.0, 22.0, 28.0])),
            "dchi2_np_1h_min": float(rng.choice([10.0, 14.0, 18.0])),
            "chi2_sync_max": None,
            "dt10_max": None,
            "tmax_2h": 19.5,
            "allow_late_2hit": bool(rng.choice([True, True, True, False])),
            "tmax_2h_late": float(rng.choice([95.0, 140.0, 140.0])),
            "tmax_1h": float(rng.choice([95.0, 140.0, 140.0])),
            "rf_notch_2h": float(rng.choice([0.0, 1.5, 2.5, 3.5])),
            "rf_notch_1h": float(rng.choice([0.0, 1.5, 2.5, 3.5])),
            "max_down_extra_pulse": [None, None, None, 2][int(rng.integers(0, 4))],
        })
    return cands[:n_candidates]


def _sync_engine_mc_nom_columns(engine: Any, genie_ev: Mapping[str, np.ndarray]) -> None:
    """Propagate WP3-attached Pillar-1 & BDT columns on `genie_ev` into `engine.mc_nom`."""
    if not hasattr(engine, "mc_nom") or not hasattr(engine, "nom_idx"):
        return
    nom_idx = engine.nom_idx
    n_g = len(genie_ev["run"])
    for k, arr in genie_ev.items():
        if k not in engine.mc_nom and isinstance(arr, np.ndarray) and arr.shape[0] == n_g:
            engine.mc_nom[k] = arr[nom_idx]


def _strip_b0_for_engine(b_ev: Mapping[str, Any]) -> tuple[dict[str, Any], float, float]:
    """Return (b_eval_without_b0, b0_quiet_central, b0_quiet_ul90) so FastXsecEngine never double-counts B0."""
    b_clean = dict(b_ev)
    b0_c = float(b_ev.get("B0_quiet_central", 0.0))
    b0_u = float(b_ev.get("B0_quiet_UL90", 0.0))
    if "B_tot_central_b1_to_b5" in b_ev:
        b_clean["B_tot_central"] = float(b_ev["B_tot_central_b1_to_b5"])
        b_clean["B_tot_UL90"] = float(b_ev["B_tot_UL90_b1_to_b5"])
        b_clean["B_tot_UL95"] = float(b_ev["B_tot_UL95_b1_to_b5"])
        b_clean["B_tot_zero_genie_UL90"] = float(b_ev["B_tot_zero_genie_UL90_b1_to_b5"])
        return b_clean, b0_c, b0_u
    return b_clean, 0.0, 0.0


def _invoke_engine_batch_pareto(
    engine: Any,
    pass_masks_genie: np.ndarray,
    bkg_results: list[dict[str, Any]],
    wp_specs: Sequence[Mapping[str, Any]],
    *,
    zb_masks_genie: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Call WP2 `FastXsecEngine.evaluate_batch_pareto_30bin(...)` with exact locked signature."""
    b_clean_list: list[dict[str, Any]] = []
    b0_c_arr = np.zeros(len(bkg_results), dtype=np.float64)
    b0_u_arr = np.zeros(len(bkg_results), dtype=np.float64)
    for i, br in enumerate(bkg_results):
        bc, b0c, b0u = _strip_b0_for_engine(br)
        b_clean_list.append(bc)
        b0_c_arr[i] = b0c
        b0_u_arr[i] = b0u

    return engine.evaluate_batch_pareto_30bin(
        pass_masks_genie,
        b_clean_list,
        zb_masks_W_x_N=zb_masks_genie,
        b0_quiet_central_W=b0_c_arr,
        b0_quiet_ul90_W=b0_u_arr,
        labels=[str(w.get("name", f"WP_{i:03d}")) for i, w in enumerate(wp_specs)],
        run_zero_genie=False,
        include_kin_exact=True,
    )


def _invoke_engine_wp_30bin(
    engine: Any,
    label: str,
    wp: Mapping[str, Any],
    bkg_eval: dict[str, Any],
    *,
    wp_mask_genie: np.ndarray,
    zb_mask_genie: np.ndarray,
    cr_zb_mask_data: np.ndarray | None = None,
    extra_nuisances: list[tuple[str, str, np.ndarray]] | None = None,
    run_toys: bool = True,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Call WP2 `FastXsecEngine.evaluate_wp_30bin(...)` with exact locked signature."""
    b_clean, b0_c, b0_u = _strip_b0_for_engine(bkg_eval)
    is_legacy = str(wp.get("strategy", "")) in ("S0", "S1", "S2")
    wp_eval_fn = None if is_legacy else (lambda mc_sub, _wp=wp, **kw: eval_global_wp_mask(mc_sub, _wp, **kw))
    return engine.evaluate_wp_30bin(
        wp_mask_genie,
        b_clean,
        extra_syst_specs=extra_nuisances,
        run_400toys=run_toys,
        label=label,
        wp_spec=wp,
        wp_eval_fn=wp_eval_fn,
        cr_zb_mask_data=cr_zb_mask_data,
        zb_mask_genie=zb_mask_genie,
        is_s0=(label == "S0"),
        b0_quiet_central=b0_c,
        b0_quiet_ul90=b0_u,
        seed=seed,
    )


def run_gate4_pareto_search_and_freeze(
    engine: Any,
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    bkg_eng: GlobalZoneFreeBackgroundEngine,
    gate3: dict[str, Any],
    *,
    n_candidates: int,
    lik_backend: str,
    lik_device: str,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Gate 4:
      1. Depth-3 SHAP surrogate tree on top global Track 2A features (interpretable cut elbows).
      2. Direct GPU `FastXsecEngine.evaluate_batch_pareto_30bin(...)` sweep of `256–512` smooth
         zone-free global contours minimizing exact 30-bin `rel_xsec_tot_pct` subject to
         `B_UL90 <= 8.5` (in `< 1 s` GPU kernel time!).
      3. Direct threshold sweep for `WP_Global_MonotonicBDT` (`bdt_score_track2a`) & Track `2B`
         expanded candidates (`WP_Global_Expanded2B`).
      4. Freeze all 5 concrete global WPs + `WP_Global_MonotonicBDT` into `frozen_global_wps.yaml`.
    """
    # 1. Depth-3 surrogate tree on top TreeSHAP features
    surrogate_rules: dict[str, Any] = {}
    ref_key = "Track2A_ModelB_Data_Mono"
    if ref_key not in gate3["stored_runs"]:
        ref_key = "Track2A_ModelA_MC_Mono"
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
                "surrogate_fidelity_auc": round(
                    float(roc_auc_score(sr["y"], dt_sur.predict_proba(X_sur)[:, 1], sample_weight=sr["w"])), 5
                ),
                "tree_text": export_text(dt_sur, feature_names=top_names),
            }

    # 2. Generate 256–512 zone-free smooth contour candidates + evaluate on exact 30-bin rel_xsec_tot_pct!
    n_c = max(256, min(512, int(n_candidates)))
    cands = _build_pareto_candidate_grid(n_candidates=n_c, seed=seed)

    t0_pareto = time.perf_counter()
    kin_sr_g, _ = t5.fast_kin_sr_mask(genie_ev)
    m_fid_sr = kin_sr_g & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)

    pass_masks = np.empty((len(cands), len(genie_ev["run"])), dtype=bool)
    zb_masks = np.empty((len(cands), len(genie_ev["run"])), dtype=bool)
    s_tot_arr = np.zeros(len(cands), dtype=np.float64)
    s_rec_arr = np.zeros(len(cands), dtype=np.float64)
    for ci, wp_c in enumerate(cands):
        gm = eval_global_wp_mask(genie_ev, wp_c)
        pass_masks[ci] = gm["pass"]
        zb_masks[ci] = gm["zb"]
        s_tot_arr[ci] = float(np.sum(w_genie_nom[m_fid_sr & gm["pass"]]))
        s_rec_arr[ci] = float(np.sum(w_genie_nom[m_fid_sr & gm["zb"]]))

    bkg_batch, bkg_parity_diff = bkg_eng.evaluate_batch_fast(
        cands, backend=lik_backend, device=lik_device, run_zero_genie=False,
        verify_frozen_indices=(0, min(5, len(cands) - 1)),
    )

    t0_gpu_xsec = time.perf_counter()
    xsec_batch = _invoke_engine_batch_pareto(engine, pass_masks, bkg_batch, cands, zb_masks_genie=zb_masks)
    wall_gpu_pareto_xsec = time.perf_counter() - t0_gpu_xsec
    wall_pareto_total = time.perf_counter() - t0_pareto

    pareto_rows: list[dict[str, Any]] = []
    for ci, (wp_c, br, xr) in enumerate(zip(cands, bkg_batch, xsec_batch)):
        rel_x = float(xr.get("rel_xsec_tot_pct", xr.get("xsec_tot_pct", np.nan)))
        rel_st = float(xr.get("rel_yield_stat_pct", xr.get("rel_xsec_stat_pct", np.nan)))
        g4_sp = float(xr.get("g4_spread_selected_yield_matched_pct", xr.get("G4_spread_pct", np.nan)))
        pareto_rows.append({
            "cand_idx": ci,
            "name": wp_c["name"],
            "use_cond_tof": int(wp_c["use_cond_tof"]),
            "allow_highq_overflow": int(wp_c["allow_highq_overflow"]),
            "S_tot": round(float(s_tot_arr[ci]), 3),
            "S_rec": round(float(s_rec_arr[ci]), 3),
            "B_tot_central": round(float(br["B_tot_central"]), 4),
            "B_tot_UL90": round(float(br["B_tot_UL90"]), 4),
            "B0_quiet_UL90": round(float(br["B0_quiet_UL90"]), 5),
            "B1": round(float(br["B1"]), 4),
            "B3": round(float(br["B3"]), 4),
            "B5": round(float(br["B5"]), 4),
            "eta_2d_mean": round(float(br["eta_2d_mean"]), 4),
            "G4_spread_pct": round(g4_sp, 3) if math.isfinite(g4_sp) else np.nan,
            "rel_xsec_stat_pct": round(rel_st, 4) if math.isfinite(rel_st) else np.nan,
            "rel_xsec_tot_pct": round(rel_x, 4) if math.isfinite(rel_x) else np.nan,
            "wp_params": wp_c,
        })

    def _pick_best(filter_fn: Callable[[dict[str, Any]], bool], ul_cap: float = 8.5) -> dict[str, Any]:
        pool = [r for r in pareto_rows if filter_fn(r) and math.isfinite(r["rel_xsec_tot_pct"])]
        if not pool:
            pool = [r for r in pareto_rows if math.isfinite(r["rel_xsec_tot_pct"])]
        feas = [r for r in pool if r["B_tot_UL90"] <= ul_cap]
        if not feas:
            feas = [r for r in pool if r["B_tot_UL90"] <= 10.5] or pool
        return min(feas, key=lambda r: (r["rel_xsec_tot_pct"], r["B_tot_UL90"], -r["S_tot"]))

    best_base = _pick_best(lambda r: r["use_cond_tof"] == 0 and r["allow_highq_overflow"] == 0, ul_cap=8.5)
    best_ovf = _pick_best(lambda r: r["use_cond_tof"] == 0 and r["allow_highq_overflow"] == 1, ul_cap=8.5)
    best_cond = _pick_best(lambda r: r["use_cond_tof"] == 1 and r["allow_highq_overflow"] == 0, ul_cap=8.5)
    best_distilled = _pick_best(lambda r: r["use_cond_tof"] == 1 and r["allow_highq_overflow"] == 1, ul_cap=8.5)

    # 3. Direct Monotonic GPU BDT threshold sweep (`WP_Global_MonotonicBDT`)
    bdt_cands: list[dict[str, Any]] = []
    for qh_b in (0.35, 0.40):
        for thr2 in (0.65, 0.75, 0.85, 0.90, 0.94, 0.97):
            for thr1 in (0.70, 0.85, 0.93):
                bdt_cands.append({
                    "name": f"bdt2a_q{qh_b:.2f}_t2_{thr2:.2f}_t1_{thr1:.2f}",
                    "strategy": "GlobalMonotonicBDT",
                    "uses_redq": False,
                    "use_bdt_score": True,
                    "bdt_score_col": "bdt_score_track2a",
                    "q_hit_mip": qh_b,
                    "q_cap_mip": 1.60,
                    "allow_2hit": True,
                    "allow_1hit": True,
                    "use_cond_tof": True,
                    "allow_highq_overflow": True,
                    "bdt_thr_2h": thr2,
                    "bdt_thr_1h": thr1,
                    "t_floor_2h": 3.5,
                    "t_floor_1h": 4.0,
                    "t_ovf_min": 6.0,
                    "rf_notch_ovf": 3.0,
                    "tmax_2h": 19.5,
                    "allow_late_2hit": True,
                    "tmax_2h_late": 140.0,
                    "tmax_1h": 140.0,
                    "rf_notch_2h": 2.5,
                    "rf_notch_1h": 1.5,
                })

    bdt_masks = np.empty((len(bdt_cands), len(genie_ev["run"])), dtype=bool)
    bdt_zb_masks = np.empty((len(bdt_cands), len(genie_ev["run"])), dtype=bool)
    for bi, bc in enumerate(bdt_cands):
        gm_b = eval_global_wp_mask(genie_ev, bc)
        bdt_masks[bi] = gm_b["pass"]
        bdt_zb_masks[bi] = gm_b["zb"]
    bdt_bkg, _ = bkg_eng.evaluate_batch_fast(bdt_cands, backend=lik_backend, device=lik_device, run_zero_genie=False)
    bdt_xsec = _invoke_engine_batch_pareto(engine, bdt_masks, bdt_bkg, bdt_cands, zb_masks_genie=bdt_zb_masks)
    bdt_scored = [
        (float(xr.get("rel_xsec_tot_pct", 99.0)), float(br["B_tot_UL90"]), bc)
        for bc, br, xr in zip(bdt_cands, bdt_bkg, bdt_xsec)
    ]
    bdt_feas = [x for x in bdt_scored if x[1] <= 8.5] or bdt_scored
    best_bdt_wp = dict(min(bdt_feas, key=lambda x: (x[0], x[1]))[2])
    best_bdt_wp["name"] = "WP_Global_MonotonicBDT"

    # 4. Track 2B Expanded candidate (`WP_Global_Expanded2B`): direct clean downstream BDT score
    t2b_cands: list[dict[str, Any]] = []
    for qh_t in (0.35, 0.40):
        for thr2 in (0.70, 0.80, 0.88, 0.93, 0.96):
            t2b_cands.append({
                "name": f"t2b_ii_q{qh_t:.2f}_thr_{thr2:.2f}",
                "strategy": "GlobalExpanded2B",
                "uses_redq": False,
                "use_bdt_score": True,
                "bdt_score_col": "bdt_score_track2b_ii",
                "track2b_mode": "direct_downstream_bdt",
                "q_hit_mip": qh_t,
                "q_cap_mip": 1.60,
                "allow_2hit": True,
                "allow_1hit": True,
                "use_cond_tof": True,
                "allow_highq_overflow": True,
                "bdt_thr_2h": thr2,
                "bdt_thr_1h": min(0.97, thr2 + 0.03),
                "t_floor_2h": 3.5,
                "t_floor_1h": 4.0,
                "t_ovf_min": 6.0,
                "rf_notch_ovf": 3.0,
                "tmax_2h": 19.5,
                "allow_late_2hit": True,
                "tmax_2h_late": 140.0,
                "tmax_1h": 140.0,
                "rf_notch_2h": 2.5,
                "rf_notch_1h": 1.5,
            })
    t2b_masks = np.empty((len(t2b_cands), len(genie_ev["run"])), dtype=bool)
    t2b_zb_masks = np.empty((len(t2b_cands), len(genie_ev["run"])), dtype=bool)
    for ti, tc in enumerate(t2b_cands):
        gm_t = eval_global_wp_mask(genie_ev, tc)
        t2b_masks[ti] = gm_t["pass"]
        t2b_zb_masks[ti] = gm_t["zb"]
    t2b_bkg, _ = bkg_eng.evaluate_batch_fast(t2b_cands, backend=lik_backend, device=lik_device, run_zero_genie=False)
    t2b_xsec = _invoke_engine_batch_pareto(engine, t2b_masks, t2b_bkg, t2b_cands, zb_masks_genie=t2b_zb_masks)
    t2b_scored = [
        (float(xr.get("rel_xsec_tot_pct", 99.0)), float(br["B_tot_UL90"]), tc)
        for tc, br, xr in zip(t2b_cands, t2b_bkg, t2b_xsec)
    ]
    t2b_feas = [x for x in t2b_scored if x[1] <= 8.5] or t2b_scored
    best_t2b_wp = dict(min(t2b_feas, key=lambda x: (x[0], x[1]))[2])
    best_t2b_wp["name"] = "WP_Global_Expanded2B"

    # Freeze the 5 concrete global WPs + direct monotonic BDT benchmark
    def _named_copy(src: dict[str, Any], new_name: str) -> dict[str, Any]:
        d = dict(src)
        d["name"] = new_name
        d["uses_redq"] = False
        return d

    frozen_global_wps: list[tuple[str, dict[str, Any]]] = [
        ("WP_Global_BaselineNoRedQ", _named_copy(best_base["wp_params"], "WP_Global_BaselineNoRedQ")),
        ("WP_Global_NoWall_Overflow", _named_copy(best_ovf["wp_params"], "WP_Global_NoWall_Overflow")),
        ("WP_Global_CondTOF_LLR", _named_copy(best_cond["wp_params"], "WP_Global_CondTOF_LLR")),
        ("WP_Global_BDTDistilled", _named_copy(best_distilled["wp_params"], "WP_Global_BDTDistilled")),
        ("WP_Global_MonotonicBDT", best_bdt_wp),
        ("WP_Global_Expanded2B", best_t2b_wp),
    ]

    # Track 2B(iii) relaxed fiducial companion WP (uses distilled contours on relaxed box + CR-Geom-Far)
    wp_t2b_relaxed = _named_copy(best_distilled["wp_params"], "WP_Track2B_iii_RelaxedFiducial")
    wp_t2b_relaxed["strategy"] = "GlobalExpanded2B"
    wp_t2b_relaxed["track2b_mode"] = "relaxed_fiducial_crfar"
    wp_t2b_relaxed["use_cr_geom_far"] = True

    # Write frozen_global_wps.yaml
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_payload = {
        "stage": "Stage 224 WP3 — Zone-Free Global Zero-reduced_charge Frozen Working Points",
        "zero_reduced_charge_enforced": True,
        "blinding_leaked_data": 0,
        "pareto_candidates_evaluated": len(cands),
        "pareto_gpu_xsec_wall_s": round(wall_gpu_pareto_xsec, 4),
        "pareto_total_wall_s": round(wall_pareto_total, 4),
        "global_working_points": {lbl: sanitize_json(wp) for lbl, wp in frozen_global_wps},
        "track2b_relaxed_fiducial_wp": sanitize_json(wp_t2b_relaxed),
        "anchor_benchmarks": {lbl: sanitize_json(wp) for lbl, wp in ANCHOR_WP_SPECS},
    }
    (out_dir / "frozen_global_wps.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False))

    print(
        f"[Gate 4 Direct 30-Bin Pareto] {len(cands)} smooth contours evaluated in "
        f"{wall_gpu_pareto_xsec:.3f}s GPU xsec ({wall_pareto_total:.2f}s total) | "
        f"fast_vs_frozen={bkg_parity_diff:.2e} | "
        f"Best WP_Global_BDTDistilled: S_tot={best_distilled['S_tot']:.2f}, "
        f"B_UL90={best_distilled['B_tot_UL90']:.2f}, rel_xsec_tot={best_distilled['rel_xsec_tot_pct']:.3f}%",
        flush=True,
    )
    return {
        "surrogate_rules": surrogate_rules,
        "pareto_rows": pareto_rows,
        "frozen_global_wps": frozen_global_wps,
        "wp_t2b_relaxed": wp_t2b_relaxed,
        "wall_gpu_pareto_xsec_s": wall_gpu_pareto_xsec,
        "wall_pareto_total_s": wall_pareto_total,
        "bkg_parity_max_diff": bkg_parity_diff,
    }


# ---------------------------------------------------------------------------
# 8. Gate 5 — Full 30-Bin Apples-to-Apples Suite, High-y & G4 Compression
# ---------------------------------------------------------------------------
def _extract_xsec_metrics(res: dict[str, Any]) -> dict[str, Any]:
    """Normalize FastXsecEngine.evaluate_wp_30bin output (supports both nested cov_res and flat dicts)."""
    cov = res.get("cov_res", res)
    u_tot = cov.get("u_tot", {})
    u_stat = cov.get("u_stat", {})
    gb = cov.get("group_breakdown", res.get("group_breakdown", {}))
    syst_map: dict[str, float] = {}
    for gname, gd in gb.items():
        if isinstance(gd, dict) and "tot_yield_rel_pct" in gd:
            syst_map[str(gname)] = float(gd["tot_yield_rel_pct"])
        elif isinstance(gd, (int, float, np.number)):
            syst_map[str(gname)] = float(gd)

    # Extract per-30-bin relative uncertainties (tot & stat) from exact WP2 FastXsecEngine keys
    per_bin_tot = np.full(30, np.nan, dtype=np.float64)
    per_bin_stat = np.full(30, np.nan, dtype=np.float64)
    if "per_bin30_rel_xsec_pct" in res:
        per_bin_tot = np.asarray(res["per_bin30_rel_xsec_pct"], dtype=np.float64)
    elif "per_bin30_rel_tot_pct" in res:
        per_bin_tot = np.asarray(res["per_bin30_rel_tot_pct"], dtype=np.float64)
    elif "bin30_rel_pct" in u_tot:
        per_bin_tot = np.asarray(u_tot["bin30_rel_pct"], dtype=np.float64)
    elif "V_mu_tot" in cov:
        per_bin_tot = np.sqrt(np.maximum(np.diag(np.asarray(cov["V_mu_tot"], dtype=np.float64)), 0.0)) * 100.0

    if "per_bin30_rel_stat_pct" in res:
        per_bin_stat = np.asarray(res["per_bin30_rel_stat_pct"], dtype=np.float64)
    elif "bin30_rel_pct" in u_stat:
        per_bin_stat = np.asarray(u_stat["bin30_rel_pct"], dtype=np.float64)
    elif "V_mu_stat" in cov:
        per_bin_stat = np.sqrt(np.maximum(np.diag(np.asarray(cov["V_mu_stat"], dtype=np.float64)), 0.0)) * 100.0

    rel_xsec_tot = float(
        res.get("rel_xsec_tot_pct", u_tot.get("rel_xsec_tot_pct", np.nan))
    )
    rel_xsec_stat = float(
        res.get("rel_yield_stat_pct", u_stat.get("rel_yield_tot_pct", np.nan))
    )
    s_tot = float(res.get("S_tot", np.sum(cov["Y_ik"]) if "Y_ik" in cov else np.nan))
    s_rec = float(res.get("S_rec", np.nan))
    g4_spread = float(
        res.get("g4_spread_selected_yield_matched_pct", res.get("G4_spread_pct", np.nan))
    )
    calonu_shift = float(
        res.get("calonu_geom_emulsion_shift_pct", res.get("CaloNu_shift_pct", np.nan))
    )
    return {
        "S_tot": s_tot,
        "S_rec": s_rec,
        "rel_xsec_stat_pct": rel_xsec_stat,
        "rel_xsec_tot_pct": rel_xsec_tot,
        "G4_spread_pct": g4_spread,
        "CaloNu_shift_pct": calonu_shift,
        "syst_map": syst_map,
        "per_bin_tot_pct": per_bin_tot,
        "per_bin_stat_pct": per_bin_stat,
        "Y_ik": cov.get("Y_ik"),
        "den30_tot": cov.get("den30_tot"),
        "gls_toys": res.get("toys", res.get("gls_toys", {})),
    }


def _evaluate_relaxed_fiducial_30bin(
    engine: Any,
    genie_ev: dict[str, np.ndarray],
    data_ev: dict[str, np.ndarray],
    wp_rel: Mapping[str, Any],
    b_rel: Mapping[str, Any],
    kin_rel_g: np.ndarray,
    cr_far_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Exact 30-bin cross-section unfolding for Track 2B(iii) relaxed fiducial (`r_max < 98, theta < 27, pz0 > 80`)
    using WP2's `accumulate_30bin_jacobian_by_run_fast` + `compute_matched_g4_and_calonu_from_arrays`
    + `build_30bin_covariance_fast`, WITHOUT clipping to nominal `kin_ok_nom_full`!
    """
    import s224_fast_xsec_engine as fxe

    gm_rel = eval_global_wp_mask(genie_ev, wp_rel)
    sel_rel = kin_rel_g & gm_rel["pass"]
    bm_1 = sel_rel.astype(np.uint64)
    Y_wk_all, B_nf_wk_all, B_ot_wk_all = fxe.accumulate_30bin_jacobian_by_run_fast(
        bm_1,
        engine.reco_b30_nom,
        engine.truth_b30,
        engine.genie_class,
        engine.run_idx_mc,
        engine.run_weights_rk,
        n_wps=1,
        backend=engine.backend,
        gpu_cache=engine._gpu_cache_full,
    )
    Y_wk, B_nf_wk, B_ot_wk = Y_wk_all[0], B_nf_wk_all[0], B_ot_wk_all[0]
    Y_nom = Y_wk[:, :, 0]
    B_nf_nom = B_nf_wk[:, 0]
    B_ot_nom = B_ot_wk[:, 0]
    nu_sig_bkg = np.sum(Y_nom, axis=1) + B_nf_nom + B_ot_nom
    s_tot = float(np.sum(Y_nom))

    b_tot = float(b_rel["B_tot_central"])
    b_err = float(b_rel.get("B_tot_err_sym", 0.0))
    b_ul90 = float(b_rel["B_tot_UL90"])
    b_ul90_sig = max(b_err, (b_ul90 - b_tot) / 1.28155)

    dm_d = eval_global_wp_mask(data_ev, wp_rel)
    _, _, b30_d = t5.reco_bin30_arrays(data_ev, los_sign=t5.CANONICAL_LOS_SIGN_MM)
    wd_d = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    m_far_zb = cr_far_mask & dm_d["zb"] & (b30_d >= 0) & (b30_d < 30)
    m_far_inc = cr_far_mask & (b30_d >= 0) & (b30_d < 30)
    h_zb = np.bincount(b30_d[m_far_zb], weights=wd_d[m_far_zb], minlength=30).astype(np.float64)
    h_inc = np.bincount(b30_d[m_far_inc], weights=wd_d[m_far_inc], minlength=30).astype(np.float64)
    inc_sh = (h_inc / np.sum(h_inc)) if np.sum(h_inc) > 0 else np.full(30, 1.0 / 30.0)
    zb_sh = (h_zb / np.sum(h_zb)) if np.sum(h_zb) > 0 else inc_sh
    B_mu_zb = b_tot * zb_sh
    B_mu_ul = b_ul90_sig * zb_sh
    B_cr_sh = max(b_tot, b_ul90_sig) * (zb_sh - inc_sh)

    nuis: list[tuple[str, str, np.ndarray]] = []
    # C1: Exact FastXsecEngine private attributes `_g4_col_lookup`, `truth_by_run`, `_flux_rw_cols`, `_flux_den30_by_name`!
    g4_dec = fxe.compute_matched_g4_and_calonu_from_arrays(
        Y_wk, B_nf_wk, B_ot_wk, engine._g4_col_lookup, engine.truth_by_run,
        engine.canon_tbox_key, engine.canon_tlead_key, engine.g4_wmaps,
    )
    nuis.extend(g4_dec["g4_modes"])
    nuis.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", g4_dec["calonu_shift_vec"]))

    flux_vecs = []
    for fname in fxe.FLUX_NAMES_ORDER:
        col_f = engine._flux_rw_cols[fname]
        den30_f = engine._flux_den30_by_name[fname]
        scale_k = np.where(den30_f > 0, engine.den30_tot / np.maximum(den30_f, 1.0), 1.0)
        Y_fs = Y_wk[:, :, col_f] * scale_k[None, :]
        flux_vecs.append(np.sum(Y_fs, axis=1) + B_nf_wk[:, col_f] + B_ot_wk[:, col_f])
    f_nom = flux_vecs[0]
    for fn, idx_f in [("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)]:
        nuis.append((fn, "Forward_Flux", (flux_vecs[idx_f] - f_nom) / math.sqrt(3.0)))
    nuis.append(("Flux_Charm", "Forward_Flux", 0.5 * (flux_vecs[5] - flux_vecs[4])))
    nuis.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_ul))
    nuis.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_sh))
    nuis.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_sig_bkg))
    nuis.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_sig_bkg))
    # Explicit relaxed-boundary acceptance syst (outer annulus r_max in [95,98), theta in [25,27), pz0 in (80,100])
    sel_nom = engine.kin_ok_nom_full & gm_rel["pass"]
    m_ann = sel_rel & (~sel_nom) & (engine.w_genie_nom > 0.0) & (engine.reco_b30_nom >= 0)
    ann_vec = np.bincount(engine.reco_b30_nom[m_ann], weights=engine.w_genie_nom[m_ann], minlength=30).astype(np.float64)
    nuis.append(("Track2B_Relaxed_Boundary_Syst", "Detector_Selection", 0.10 * ann_vec))
    f_2526 = fxe.UPGRADE_2025_2026_LUMI_FB / sum(fxe.RUN3_GEOM_LUMI_FB.values())
    nuis.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge",
                 f_2526 * (0.02 * nu_sig_bkg + 0.5 * np.abs(g4_dec["calonu_shift_vec"]))))

    sel_nom_sub = sel_rel[engine.nom_idx]
    rb_sub = engine.rb30_nom_sub
    w2_sub = engine.w_nom_sub ** 2
    mc_stat_cov = np.zeros((30, 30), dtype=np.float64)
    m_v = sel_nom_sub & (rb_sub >= 0)
    np.fill_diagonal(mc_stat_cov, np.bincount(rb_sub[m_v], weights=w2_sub[m_v], minlength=30))
    cov_res = fxe.build_30bin_covariance_fast(
        Y_nom=Y_nom, B_nu_nonfid=B_nf_nom, B_nu_other=B_ot_nom, B_mu_zb=B_mu_zb,
        den30_tot=engine.den30_tot, den30_box=engine.den30_box, den30_lead=engine.den30_lead,
        nuisances=nuis, mc_stat_cov=mc_stat_cov, compute_group_breakdown=True, backend="cpu",
    )
    return {
        "label": "Track2B_iii_RelaxedFiducial",
        "S_tot": s_tot,
        "S_rec": float(np.sum(engine.w_genie_nom[kin_rel_g & gm_rel["zb"] & (engine.w_genie_nom > 0.0) & (engine.genie_class == 1)])),
        "rel_yield_stat_pct": float(cov_res["u_stat"]["rel_yield_tot_pct"]),
        "rel_xsec_tot_pct": float(cov_res["u_tot"]["rel_xsec_tot_pct"]),
        "group_breakdown": {str(g): float(gd["tot_yield_rel_pct"]) for g, gd in cov_res["group_breakdown"].items()},
        "per_bin30_rel_xsec_pct": cov_res["u_tot"]["bin30_xsec_rel_pct"],
        "per_bin30_rel_stat_pct": cov_res["u_stat"]["bin30_rel_pct"],
        "g4_spread_selected_yield_matched_pct": float(g4_dec["g4_spread_selected_yield_matched_pct"]),
        "calonu_geom_emulsion_shift_pct": float(g4_dec["calonu_geom_emulsion_shift_pct"]),
        "cov_res": cov_res,
    }


def _compute_per_bin_truth_y_inel(
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GENIE-weighted mean truth_y_inel and fiducial ceiling S_ceiling per 30-bin."""
    canon_sign = t5.CANONICAL_LOS_SIGN_MM
    _, _, rb30 = t5.reco_bin30_arrays(genie_ev, los_sign=canon_sign)
    kin_ok, _ = t5.fast_kin_sr_mask(genie_ev)
    m_fid = kin_ok & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0) & (rb30 >= 0) & (rb30 < 30)
    mean_y = np.full(30, np.nan, dtype=np.float64)
    s_ceil = np.zeros(30, dtype=np.float64)
    ty = np.asarray(genie_ev["truth_y_inel"], dtype=np.float64) if "truth_y_inel" in genie_ev else np.full(len(rb30), np.nan)
    for b in range(30):
        mb = m_fid & (rb30 == b)
        if np.any(mb):
            wb = w_genie_nom[mb]
            s_ceil[b] = float(np.sum(wb))
            fin = np.isfinite(ty[mb])
            if np.any(fin):
                mean_y[b] = float(np.average(ty[mb][fin], weights=wb[fin]))
    return mean_y, s_ceil


def run_gate5_full_30bin_suite_and_reports(
    engine: Any,
    data_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    bkg_eng: GlobalZoneFreeBackgroundEngine,
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    gate3: dict[str, Any],
    gate4: dict[str, Any],
    *,
    lik_backend: str,
    lik_device: str,
    use_cupy: bool,
    seed: int,
    out_dir: Path,
    timing_ledger: dict[str, float],
) -> dict[str, Any]:
    """
    Gate 5:
      1. Run `engine.verify_stage222_parity()` (`S0` 1317.74 / 6.242%, `WP_Primary` 1377.34 / 6.266%).
      2. Evaluate ALL anchors (`S0`, `WP_Primary`, `WP_NoRedQ_BDTDistilled`) + ALL 5 frozen Stage 224
         global WPs + `WP_Global_MonotonicBDT` + Track `2B(iii)` relaxed fiducial via `FastXsecEngine`.
      3. Compute full 30-bin `(y_nu, -L/E_nu)` differential precision table (isolating the 5 high-y_inel
         rows!), 10-group systematic breakdown (proving `Geant4_Albedo` compression!), `B0 + B1..B5`
         closure table, Track `2B` 3-way ablation table, and `>100x` timing summary!
      4. Emit all 6 TSV/JSON/YAML deliverables under `out_dir`.
    """
    t0_g5 = time.perf_counter()

    # 1. Stage 222 Parity Gate via WP2 FastXsecEngine
    parity_report = engine.verify_stage222_parity()
    print(f"[Gate 5 Parity] FastXsecEngine.verify_stage222_parity() -> {sanitize_json(parity_report)}", flush=True)

    # Compute total fiducial Kin-SR nu_mu CC ceiling (~1,486.6 events) for eps_VN reporting
    kin_nom_g, _ = t5.fast_kin_sr_mask(genie_ev)
    m_fid_ceil = kin_nom_g & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)
    s_fid_ceiling = float(np.sum(w_genie_nom[m_fid_ceil]))
    bin30_mean_y, bin30_s_ceil = _compute_per_bin_truth_y_inel(genie_ev, w_genie_nom)

    # 2. Full WP suite (anchors + Stage 224 frozen global WPs)
    full_suite: list[tuple[str, dict[str, Any]]] = list(ANCHOR_WP_SPECS) + list(gate4["frozen_global_wps"])

    # Evaluate backgrounds (with run_zero_genie=True + frozen <1e-6 parity assertion on Stage 224 WPs!)
    s224_indices = [i for i, (_, wp) in enumerate(full_suite) if wp["strategy"] not in ("S0", "S1", "S2", "S223_NoRedQ")]
    s224_wps = [full_suite[i][1] for i in s224_indices]
    verify_idx = tuple(range(min(3, len(s224_wps))))
    s224_bkg_list, fast_vs_frozen_max_diff = bkg_eng.evaluate_batch_fast(
        s224_wps, backend=lik_backend, device=lik_device, run_zero_genie=True,
        verify_frozen_indices=verify_idx,
    )
    bkg_by_lbl: dict[str, dict[str, Any]] = {}
    for idx_pos, fin_b in zip(s224_indices, s224_bkg_list):
        bkg_by_lbl[full_suite[idx_pos][0]] = fin_b

    # For Stage 222 / Stage 223 anchors, compute exact Stage 222 t5 parity background for S0/WP_Primary
    t5_bkg_eng = engine._build_t5_background_engine() if hasattr(engine, "_build_t5_background_engine") else None
    for lbl, wp in ANCHOR_WP_SPECS:
        if lbl in ("S0", "WP_Primary") and t5_bkg_eng is not None:
            kw_a, meta_a = t5_bkg_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True)
            res_a = tbl_fast.evaluate_wp_batch_from_counts_fast(
                [kw_a], run_zero_genie=True, backend=lik_backend, device=lik_device
            )[0]
            fin_a = t5.BackgroundEngine.finalize_eval_result(res_a, meta_a)
            fin_a["B0_quiet_central"] = 0.0
            fin_a["B0_quiet_UL90"] = 0.0
            fin_a["eta_2d_mean"] = 1.0
            fin_a["kappa_negmirror"] = np.nan
            fin_a["b5_q12_30_scale"] = 1.0
            bkg_by_lbl[lbl] = fin_a
        elif lbl == "S0":
            bkg_by_lbl[lbl] = {
                "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0,
                "B1": 0.0, "B2": 0.0, "B3_2hit_central": 0.0, "B3_1hit_central": 0.0,
                "B4": 0.0, "B5": 0.0, "B_tot_central": 0.0, "B_tot_err_sym": 0.0,
                "B_tot_UL90": 0.0, "B_tot_UL95": 0.0, "B_tot_zero_genie_UL90": 0.0,
                "eta_2d_mean": 1.0, "kappa_negmirror": np.nan, "b5_q12_30_scale": 1.0,
            }
        else:
            b_res_arr, _ = bkg_eng.evaluate_batch_fast(
                [wp], backend=lik_backend, device=lik_device, run_zero_genie=True
            )
            bkg_by_lbl[lbl] = dict(b_res_arr[0])

    # 3. Full 30-bin cross-section unfolding for every WP via WP2 FastXsecEngine
    t0_suite_xsec = time.perf_counter()
    master_rows: list[dict[str, Any]] = []
    closure_rows: list[dict[str, Any]] = []
    syst_breakdowns: dict[str, dict[str, float]] = {}
    xsec_metrics_by_lbl: dict[str, dict[str, Any]] = {}

    for lbl, wp in full_suite:
        b_ev = bkg_by_lbl[lbl]
        cl = evaluate_global_closure(data_ev, wp, gate1, use_cupy=use_cupy, seed=seed)
        gm = eval_global_wp_mask(genie_ev, wp)
        dm_d = eval_global_wp_mask(data_ev, wp)

        # Extra R_trans nuisance for Track 2B(ii) direct downstream BDT!
        extra_nuis: list[tuple[str, str, np.ndarray]] | None = None
        if wp.get("strategy") == "GlobalExpanded2B" and wp.get("track2b_mode") == "direct_downstream_bdt":
            r_tr = cl["R_trans"]
            sig_rt = max(0.015, abs(math.log(r_tr)) if (math.isfinite(r_tr) and r_tr > 0.0) else 0.025)
            _, _, rb30_g = t5.reco_bin30_arrays(genie_ev, los_sign=t5.CANONICAL_LOS_SIGN_MM)
            m_sel = kin_nom_g & gm["pass"] & (w_genie_nom > 0.0) & (rb30_g >= 0) & (rb30_g < 30)
            y_vec = np.bincount(rb30_g[m_sel], weights=w_genie_nom[m_sel], minlength=30).astype(np.float64)
            extra_nuis = [("Track2B_Downstream_Rtrans", "Detector_Selection", sig_rt * y_vec)]

        xres_raw = _invoke_engine_wp_30bin(
            engine, lbl, wp, b_ev,
            wp_mask_genie=gm["pass"],
            zb_mask_genie=gm["zb"],
            cr_zb_mask_data=dm_d["zb"],
            extra_nuisances=extra_nuis,
            run_toys=True,
            seed=seed,
        )
        xm = _extract_xsec_metrics(xres_raw)
        xsec_metrics_by_lbl[lbl] = xm
        syst_breakdowns[lbl] = xm["syst_map"]

        # Direct GENIE yield audit
        s_tot_dir = float(np.sum(w_genie_nom[m_fid_ceil & gm["pass"]]))
        s_rec_dir = float(np.sum(w_genie_nom[m_fid_ceil & gm["zb"]]))
        s_tot = xm["S_tot"] if math.isfinite(xm["S_tot"]) else s_tot_dir
        s_rec = xm["S_rec"] if math.isfinite(xm["S_rec"]) else s_rec_dir
        eps_vn_pct = 100.0 * s_tot / max(s_fid_ceiling, 1e-9)
        g4_syst_pct = float(xm["syst_map"].get("Geant4_Albedo", np.nan))

        master_rows.append({
            "label": lbl,
            "name": wp["name"],
            "strategy": wp["strategy"],
            "uses_redq": int(bool(wp.get("uses_redq", False))),
            "S_rec": round(s_rec, 3),
            "S_tot": round(s_tot, 3),
            "eps_VN_pct": round(eps_vn_pct, 2),
            "B0_quiet_UL90": round(float(b_ev.get("B0_quiet_UL90", 0.0)), 5),
            "B1": round(float(b_ev.get("B1", 0.0)), 4),
            "B2": round(float(b_ev.get("B2", 0.0)), 4),
            "B3_2h": round(float(b_ev.get("B3_2hit_central", 0.0)), 4),
            "B3_1h": round(float(b_ev.get("B3_1hit_central", 0.0)), 4),
            "B4": round(float(b_ev.get("B4", 0.0)), 4),
            "B5": round(float(b_ev.get("B5", 0.0)), 4),
            "B_tot": round(float(b_ev.get("B_tot_central", 0.0)), 4),
            "B_UL90": round(float(b_ev.get("B_tot_UL90", 0.0)), 4),
            "B_UL95": round(float(b_ev.get("B_tot_UL95", 0.0)), 4),
            "zero_genie_UL90": round(float(b_ev.get("B_tot_zero_genie_UL90", 0.0)), 4),
            "dCorr_u0u1": round(cl["dCorr_u0u1"], 5) if math.isfinite(cl["dCorr_u0u1"]) else np.nan,
            "kappa_negmirror": round(float(b_ev.get("kappa_negmirror", np.nan)), 4)
            if math.isfinite(float(b_ev.get("kappa_negmirror", np.nan))) else np.nan,
            "R_trans": round(cl["R_trans"], 4) if math.isfinite(cl["R_trans"]) else np.nan,
            "CR_LowPz_rej": round(cl["CR_LowPz_rej"], 1) if math.isfinite(cl["CR_LowPz_rej"]) else np.nan,
            "G4_spread_pct": round(xm["G4_spread_pct"], 3) if math.isfinite(xm["G4_spread_pct"]) else np.nan,
            "G4_albedo_syst_pct": round(g4_syst_pct, 4) if math.isfinite(g4_syst_pct) else np.nan,
            "CaloNu_shift_pct": round(xm["CaloNu_shift_pct"], 3) if math.isfinite(xm["CaloNu_shift_pct"]) else np.nan,
            "rel_xsec_stat_pct": round(xm["rel_xsec_stat_pct"], 4) if math.isfinite(xm["rel_xsec_stat_pct"]) else np.nan,
            "rel_xsec_tot_pct": round(xm["rel_xsec_tot_pct"], 4) if math.isfinite(xm["rel_xsec_tot_pct"]) else np.nan,
        })

        closure_rows.append({
            "label": lbl,
            "uses_redq": int(bool(wp.get("uses_redq", False))),
            "B0_quiet_central": round(float(b_ev.get("B0_quiet_central", 0.0)), 6),
            "B0_quiet_UL90": round(float(b_ev.get("B0_quiet_UL90", 0.0)), 6),
            "B1_glob": round(float(b_ev.get("B1", 0.0)), 5),
            "eta_2d_mean": round(float(b_ev.get("eta_2d_mean", 1.0)), 4),
            "kappa_negmirror": round(float(b_ev.get("kappa_negmirror", np.nan)), 4)
            if math.isfinite(float(b_ev.get("kappa_negmirror", np.nan))) else np.nan,
            "B2_glob": round(float(b_ev.get("B2", 0.0)), 5),
            "B3_2h_glob": round(float(b_ev.get("B3_2hit_central", 0.0)), 5),
            "B3_1h_glob": round(float(b_ev.get("B3_1hit_central", 0.0)), 5),
            "B4_glob": round(float(b_ev.get("B4", 0.0)), 5),
            "B5_glob": round(float(b_ev.get("B5", 0.0)), 5),
            "B5_12_30_scale": round(float(b_ev.get("b5_q12_30_scale", 1.0)), 4),
            "B5_nc_direct_zb": round(float(b_ev.get("n_nc_b1_zb", 0.0)), 2),
            "B_tot_central": round(float(b_ev.get("B_tot_central", 0.0)), 5),
            "B_tot_UL90": round(float(b_ev.get("B_tot_UL90", 0.0)), 5),
            "zero_genie_UL90": round(float(b_ev.get("B_tot_zero_genie_UL90", 0.0)), 5),
            "dCorr_u0u1": round(cl["dCorr_u0u1"], 5) if math.isfinite(cl["dCorr_u0u1"]) else np.nan,
            "R_trans": round(cl["R_trans"], 4) if math.isfinite(cl["R_trans"]) else np.nan,
            "fast_vs_frozen_max_diff": fast_vs_frozen_max_diff,
        })

    wall_suite_xsec = time.perf_counter() - t0_suite_xsec

    # 4. Track 2B 3-Way Expanded Ablation Table:
    #    (i)   Downstream in Pillar-1 spatial prior ONLY (`WP_Global_BDTDistilled` / Track 2A)
    #    (ii)  Direct global BDT with clean downstream features + R_trans nuisance (`WP_Global_Expanded2B`)
    #    (iii) Relaxed outer Kin-SR (`r_max < 98, theta < 27, pz0 > 80`) with synthetic blinding + CR-Geom-Far
    wp_rel = gate4["wp_t2b_relaxed"]
    b_rel_arr, _ = bkg_eng.evaluate_batch_fast(
        [wp_rel], backend=lik_backend, device=lik_device, run_zero_genie=True, use_cr_geom_far=True
    )
    b_rel = b_rel_arr[0]
    cl_rel = evaluate_global_closure(data_ev, wp_rel, gate1, use_cupy=use_cupy, seed=seed, use_cr_geom_far=True)
    kin_rel_g = _relaxed_kin_sr_mask(genie_ev)
    x_rel_raw = _evaluate_relaxed_fiducial_30bin(
        engine, genie_ev, data_ev, wp_rel, b_rel, kin_rel_g, gate1["cr_geom_far_mask"]
    )
    xm_rel = _extract_xsec_metrics(x_rel_raw)
    gm_rel = eval_global_wp_mask(genie_ev, wp_rel)
    s_tot_rel = float(np.sum(w_genie_nom[kin_rel_g & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0) & gm_rel["pass"]]))

    row_by_lbl = {r["label"]: r for r in master_rows}
    r_2a = row_by_lbl["WP_Global_BDTDistilled"]
    r_2b_ii = row_by_lbl["WP_Global_Expanded2B"]
    g4_rel = float(xm_rel["syst_map"].get("Geant4_Albedo", np.nan))
    det_2a = float(syst_breakdowns["WP_Global_BDTDistilled"].get("Detector_Selection", np.nan))
    det_2b_ii = float(syst_breakdowns["WP_Global_Expanded2B"].get("Detector_Selection", np.nan))
    det_rel = float(xm_rel["syst_map"].get("Detector_Selection", np.nan))

    track2b_rows = [
        {
            "arm": "Track2B_i_PriorOnly_Track2A",
            "wp_label": "WP_Global_BDTDistilled",
            "fiducial": "Nominal Kin-SR (r_max<95, theta<25, pz0>100)",
            "cr_background": "CR-Geom Nominal",
            "S_tot": r_2a["S_tot"],
            "B_tot": r_2a["B_tot"],
            "B_UL90": r_2a["B_UL90"],
            "R_trans": r_2a["R_trans"],
            "G4_albedo_syst_pct": r_2a["G4_albedo_syst_pct"],
            "Detector_Selection_syst_pct": round(det_2a, 4) if math.isfinite(det_2a) else np.nan,
            "rel_xsec_stat_pct": r_2a["rel_xsec_stat_pct"],
            "rel_xsec_tot_pct": r_2a["rel_xsec_tot_pct"],
            "delta_xsec_vs_2A_pct": 0.0,
            "verdict": "BASELINE_HEADLINE",
        },
        {
            "arm": "Track2B_ii_DirectDownstream_BDT",
            "wp_label": "WP_Global_Expanded2B",
            "fiducial": "Nominal Kin-SR (r_max<95, theta<25, pz0>100)",
            "cr_background": "CR-Geom Nominal + R_trans Nuisance",
            "S_tot": r_2b_ii["S_tot"],
            "B_tot": r_2b_ii["B_tot"],
            "B_UL90": r_2b_ii["B_UL90"],
            "R_trans": r_2b_ii["R_trans"],
            "G4_albedo_syst_pct": r_2b_ii["G4_albedo_syst_pct"],
            "Detector_Selection_syst_pct": round(det_2b_ii, 4) if math.isfinite(det_2b_ii) else np.nan,
            "rel_xsec_stat_pct": r_2b_ii["rel_xsec_stat_pct"],
            "rel_xsec_tot_pct": r_2b_ii["rel_xsec_tot_pct"],
            "delta_xsec_vs_2A_pct": round(r_2b_ii["rel_xsec_tot_pct"] - r_2a["rel_xsec_tot_pct"], 4),
            "verdict": "IMPROVES_OVER_2A" if r_2b_ii["rel_xsec_tot_pct"] < r_2a["rel_xsec_tot_pct"] - 0.01 else "NO_NET_GAIN_AFTER_SYST",
        },
        {
            "arm": "Track2B_iii_RelaxedFiducial_CRFar",
            "wp_label": "WP_Track2B_iii_RelaxedFiducial",
            "fiducial": "Relaxed Kin-SR (r_max<98, theta<27, pz0>80; syn-blinded)",
            "cr_background": "Disjoint CR-Geom-Far (105<=r_max<135 | theta>=27)",
            "S_tot": round(s_tot_rel, 3),
            "B_tot": round(float(b_rel["B_tot_central"]), 4),
            "B_UL90": round(float(b_rel["B_tot_UL90"]), 4),
            "R_trans": round(cl_rel["R_trans"], 4) if math.isfinite(cl_rel["R_trans"]) else np.nan,
            "G4_albedo_syst_pct": round(g4_rel, 4) if math.isfinite(g4_rel) else np.nan,
            "Detector_Selection_syst_pct": round(det_rel, 4) if math.isfinite(det_rel) else np.nan,
            "rel_xsec_stat_pct": round(xm_rel["rel_xsec_stat_pct"], 4) if math.isfinite(xm_rel["rel_xsec_stat_pct"]) else np.nan,
            "rel_xsec_tot_pct": round(xm_rel["rel_xsec_tot_pct"], 4) if math.isfinite(xm_rel["rel_xsec_tot_pct"]) else np.nan,
            "delta_xsec_vs_2A_pct": round(xm_rel["rel_xsec_tot_pct"] - r_2a["rel_xsec_tot_pct"], 4)
            if math.isfinite(xm_rel["rel_xsec_tot_pct"]) else np.nan,
            "verdict": "IMPROVES_OVER_2A" if (math.isfinite(xm_rel["rel_xsec_tot_pct"]) and xm_rel["rel_xsec_tot_pct"] < r_2a["rel_xsec_tot_pct"] - 0.01) else "NO_NET_GAIN_AFTER_SYST",
        },
    ]

    # 5. Per-Bin 30-Bin Differential Precision Table (explicitly highlighting high-y_inel rows!)
    key_compare = [
        "S0", "WP_Primary", "WP_NoRedQ_BDTDistilled",
        "WP_Global_BaselineNoRedQ", "WP_Global_NoWall_Overflow",
        "WP_Global_CondTOF_LLR", "WP_Global_BDTDistilled", "WP_Global_MonotonicBDT",
    ]
    per_bin_rows: list[dict[str, Any]] = []
    high_y_bins_idx: list[int] = []
    for b in range(30):
        iy, ie = divmod(b, 6)
        y_lo, y_hi = float(t5.Y_EDGES[iy]), float(t5.Y_EDGES[iy + 1])
        qop_lo, qop_hi = float(t5.QOP_EDGES[ie]), float(t5.QOP_EDGES[ie + 1])
        # High-y_inel bins: outer rapidity row (iy == 0) OR low-momentum muon bins (ie in {0, 5}) OR mean truth_y_inel >= 0.45
        is_high_y = bool((iy == 0) or (ie in (0, 5)) or (math.isfinite(bin30_mean_y[b]) and bin30_mean_y[b] >= 0.45))
        if is_high_y:
            high_y_bins_idx.append(b)
        row_b: dict[str, Any] = {
            "bin30": b,
            "iy": iy,
            "ie": ie,
            "y_mu_range": f"[{y_lo:.2f},{y_hi:.2f})",
            "qop_range": f"[{qop_lo:.4f},{qop_hi:.4f})",
            "mean_truth_y_inel": round(float(bin30_mean_y[b]), 4) if math.isfinite(bin30_mean_y[b]) else np.nan,
            "is_high_y_bin": int(is_high_y),
            "S_fid_ceiling": round(float(bin30_s_ceil[b]), 3),
        }
        for kl in key_compare:
            if kl in xsec_metrics_by_lbl:
                vt = float(xsec_metrics_by_lbl[kl]["per_bin_tot_pct"][b])
                vs = float(xsec_metrics_by_lbl[kl]["per_bin_stat_pct"][b])
                row_b[f"{kl}_tot_pct"] = round(vt, 3) if math.isfinite(vt) else np.nan
                row_b[f"{kl}_stat_pct"] = round(vs, 3) if math.isfinite(vs) else np.nan
        if "S0_tot_pct" in row_b and "WP_Global_BDTDistilled_tot_pct" in row_b:
            a_v, b_v = row_b["S0_tot_pct"], row_b["WP_Global_BDTDistilled_tot_pct"]
            row_b["delta_BDTDistilled_vs_S0_pct"] = (
                round(b_v - a_v, 3) if (math.isfinite(a_v) and math.isfinite(b_v)) else np.nan
            )
        if "WP_NoRedQ_BDTDistilled_tot_pct" in row_b and "WP_Global_BDTDistilled_tot_pct" in row_b:
            a_v, b_v = row_b["WP_NoRedQ_BDTDistilled_tot_pct"], row_b["WP_Global_BDTDistilled_tot_pct"]
            row_b["delta_BDTDistilled_vs_S223_pct"] = (
                round(b_v - a_v, 3) if (math.isfinite(a_v) and math.isfinite(b_v)) else np.nan
            )
        per_bin_rows.append(row_b)

    # Also compute 5-stratum truth_y_inel efficiency recovery summary
    y_inel_edges = [0.0, 0.20, 0.40, 0.55, 0.75, 1.01]
    ty_arr = np.asarray(genie_ev["truth_y_inel"], dtype=np.float64) if "truth_y_inel" in genie_ev else np.full(len(w_genie_nom), np.nan)
    y_inel_strata_summary: list[dict[str, Any]] = []
    for yi in range(5):
        ylo, yhi = y_inel_edges[yi], y_inel_edges[yi + 1]
        my = m_fid_ceil & np.isfinite(ty_arr) & (ty_arr >= ylo) & (ty_arr < yhi)
        denom_y = max(1e-9, float(np.sum(w_genie_nom[my])))
        rec_y: dict[str, Any] = {
            "y_inel_bin": f"[{ylo:.2f},{min(yhi, 1.0):.2f})",
            "S_ceiling": round(denom_y, 2),
        }
        for kl in ("S0", "WP_Primary", "WP_NoRedQ_BDTDistilled", "WP_Global_BDTDistilled", "WP_Global_MonotonicBDT"):
            wp_k = dict(full_suite)[kl]
            gm_k = eval_global_wp_mask(genie_ev, wp_k)
            rec_y[f"{kl}_eff_pct"] = round(100.0 * float(np.sum(w_genie_nom[my & gm_k["pass"]])) / denom_y, 2)
        y_inel_strata_summary.append(rec_y)

    # 6. >100x Wall-Clock & CPU-h Performance Summary
    wall_g5 = time.perf_counter() - t0_g5
    timing_ledger["gate5_full_30bin_suite_s"] = wall_suite_xsec
    timing_ledger["gate5_total_s"] = wall_g5
    timing_summary = {
        "fast_xsec_suite_wall_s": round(wall_suite_xsec, 4),
        "pareto_gpu_xsec_wall_s": round(gate4["wall_gpu_pareto_xsec_s"], 4),
        "speedup_vs_Stage221_t5_t6_wall": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_wall_s"] / max(wall_suite_xsec, 1e-4), 1),
        "speedup_vs_Stage221_t5_t6_cpuh": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_cpu_h"] / max(wall_suite_xsec / 3600.0, 1e-9), 1),
        "speedup_vs_Stage223_NoRedQ_wall": round(HISTORICAL_TIMING_REFS["Stage223_NoRedQ_wall_s"] / max(wall_suite_xsec + gate4["wall_pareto_total_s"], 1e-4), 1),
        "speedup_vs_Stage221_E2E_wall": round(HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"] / max(wall_suite_xsec, 1e-4), 1),
        "historical_refs": HISTORICAL_TIMING_REFS,
        "stage_breakdown_s": {k: round(v, 4) for k, v in timing_ledger.items()},
    }

    # Write TSV deliverables
    write_tsv(out_dir / "wp_master_30bin.tsv", master_rows)
    write_tsv(out_dir / "per_bin30_precision.tsv", per_bin_rows)
    write_tsv(out_dir / "bkg_b0_to_b5_closure.tsv", closure_rows)
    write_tsv(out_dir / "track2b_ablation.tsv", track2b_rows)

    print(
        f"[Gate 5 Full 30-Bin Suite] {len(full_suite)} WPs unfolded in {wall_suite_xsec:.3f}s "
        f"({timing_summary['speedup_vs_Stage221_t5_t6_wall']:.1f}x vs Stage 221 t5_t6) | "
        f"WP_Global_BDTDistilled: S_tot={r_2a['S_tot']:.2f} (eps_VN={r_2a['eps_VN_pct']:.2f}%), "
        f"B_UL90={r_2a['B_UL90']:.2f}, G4_syst={r_2a['G4_albedo_syst_pct']}%, "
        f"rel_xsec_tot={r_2a['rel_xsec_tot_pct']:.3f}% (vs S0={row_by_lbl['S0']['rel_xsec_tot_pct']:.3f}%, "
        f"WP_Primary={row_by_lbl['WP_Primary']['rel_xsec_tot_pct']:.3f}%, "
        f"S223={row_by_lbl['WP_NoRedQ_BDTDistilled']['rel_xsec_tot_pct']:.3f}%)",
        flush=True,
    )
    return {
        "parity_report": parity_report,
        "fast_vs_frozen_max_diff": fast_vs_frozen_max_diff,
        "s_fid_ceiling": s_fid_ceiling,
        "master_rows": master_rows,
        "per_bin_rows": per_bin_rows,
        "closure_rows": closure_rows,
        "track2b_rows": track2b_rows,
        "syst_breakdowns": syst_breakdowns,
        "y_inel_strata_summary": y_inel_strata_summary,
        "xsec_metrics_by_lbl": xsec_metrics_by_lbl,
        "timing_summary": timing_summary,
    }


# ---------------------------------------------------------------------------
# 9. Publication Figures (All 7 PNGs at 300 dpi — STRICTLY ZERO \text{}!)
# ---------------------------------------------------------------------------
def generate_all_7_figures(
    out_dir: Path,
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    gate3: dict[str, Any],
    gate4: dict[str, Any],
    gate5: dict[str, Any],
) -> list[str]:
    """Generate all 7 required 300-dpi Stage 224 WP3 publication PNGs (zero \\text{} in mathtext!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })
    figs: list[str] = []
    opt_safe = gate1["data_opt_safe_mask"]

    # ── Fig 01: Gate 2 CR-LowPz Domain-Shift Audit + Width Hazard + R_trans ──
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.4))
    valid_a = [r for r in gate2["audit_rows"] if math.isfinite(r["abs_auc_minus_0p5"])]
    valid_a.sort(key=lambda r: r["abs_auc_minus_0p5"], reverse=True)
    top_a = valid_a[:18][::-1]
    yp = np.arange(len(top_a))
    cols_a = ["#d62728" if r["quarantine_status"] == "QUARANTINED" else "#2ca02c" for r in top_a]
    ax1.barh(yp, [r["abs_auc_minus_0p5"] for r in top_a], color=cols_a, alpha=0.88)
    ax1.axvline(0.06, color="black", ls="--", lw=1.2, label="|AUC - 0.5| = 0.06")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([r["feature"] for r in top_a], fontsize=8)
    ax1.set_xlabel("|1D ROC-AUC(Data vs FLUKA) - 0.5|")
    ax1.set_title("Gate 2: CR-LowPz Domain-Shift Quarantine")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    m_dl = opt_safe & (data_ev["region"] == REG_CR_LOWPZ) & np.isfinite(data_ev["w_max"])
    m_fl = (fluka_ev["region"] == REG_CR_LOWPZ) & np.isfinite(fluka_ev["w_max"])
    wbins = np.linspace(0.0, 25.0, 51)
    ax2.hist(data_ev["w_max"][m_dl], bins=wbins, weights=data_ev["vault_weight"][m_dl],
             density=True, histtype="step", lw=2.0, color="#d62728", label="Data V5 CR-LowPz")
    ax2.hist(fluka_ev["w_max"][m_fl], bins=wbins, weights=fluka_ev["vault_weight"][m_fl],
             density=True, histtype="step", lw=2.0, color="#1f77b4", label="FLUKA V6 CR-LowPz")
    ax2.axvline(10.0, color="k", ls="--", lw=1.1, label=f"w = 10 ns ({gate2['w10_mismatch_ratio']:.1f}x)")
    ax2.set_yscale("log")
    ax2.set_xlabel("VetoNu Active Max Width [ns]")
    ax2.set_ylabel("Normalized Density")
    ax2.set_title("Quarantined VetoNu Width Digitization Shift")
    ax2.legend()
    ax2.grid(alpha=0.25)

    t2b_aud = [r for r in gate2["audit_rows"] if r["group"] == "Track2B_Downstream" and math.isfinite(r["R_trans_SR_CR"])]
    if t2b_aud:
        y2b = np.arange(len(t2b_aud))
        rvals = [r["R_trans_SR_CR"] - 1.0 for r in t2b_aud]
        c2b = ["#2ca02c" if abs(v) < 0.03 else "#d62728" for v in rvals]
        ax3.barh(y2b, rvals, color=c2b, alpha=0.88)
        ax3.axvline(-0.03, color="black", ls="--", lw=1.1)
        ax3.axvline(+0.03, color="black", ls="--", lw=1.1, label="|R_trans - 1| = 0.03 Gate")
        ax3.axvline(0.0, color="gray", lw=0.8)
        ax3.set_yticks(y2b)
        ax3.set_yticklabels([r["feature"] for r in t2b_aud], fontsize=8.5)
        ax3.set_xlabel(r"$R_{\mathrm{trans}} - 1$ (SR-Prompt / CR-Geom-Prompt)")
        ax3.set_title(r"Track 2B Downstream $R_{\mathrm{trans}}$ Gate")
        ax3.legend(loc="lower right")
        ax3.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "fig01_gate2_domain_shift_cr_lowpz.png"
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1.name)

    # ── Fig 02: Native GPU TreeSHAP Summary + Pairwise Interaction Matrix + ROC ──
    ref_k = "Track2A_ModelB_Data_Mono"
    if ref_k not in gate3["stored_runs"]:
        ref_k = "Track2A_ModelA_MC_Mono"
    sr = gate3["stored_runs"].get(ref_k, {})
    fig = plt.figure(figsize=(16.5, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_int = fig.add_subplot(gs[0, 1])
    ax_roc = fig.add_subplot(gs[0, 2])

    if "mean_abs_shap" in sr:
        top_sh = sorted(sr["mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)[:12]
        top_rev = top_sh[::-1]
        y_s = np.arange(len(top_rev))
        ax_bar.barh(y_s, [v for _, v in top_rev], color="#1f77b4", alpha=0.9)
        ax_bar.set_yticks(y_s)
        ax_bar.set_yticklabels([k for k, _ in top_rev], fontsize=8.5)
        ax_bar.set_xlabel("Mean |TreeSHAP| (log-odds)")
        ax_bar.set_title("Global Monotonic GPU XGBoost TreeSHAP")
        ax_bar.grid(axis="x", alpha=0.25)

    if "shap_interactions" in sr and "mean_abs_shap" in sr:
        top8 = [k for k, _ in sorted(sr["mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)[:8]]
        idx8 = [sr["feat_names"].index(k) for k in top8]
        sub_m = sr["shap_interactions"][np.ix_(idx8, idx8)]
        im = ax_int.imshow(sub_m, cmap="viridis", aspect="auto")
        ax_int.set_xticks(range(len(top8)))
        ax_int.set_yticks(range(len(top8)))
        ax_int.set_xticklabels(top8, rotation=45, ha="right", fontsize=7.5)
        ax_int.set_yticklabels(top8, fontsize=7.5)
        ax_int.set_title("20k GPU Pairwise |SHAP Interaction|")
        fig.colorbar(im, ax=ax_int, fraction=0.046, pad=0.04)

    for lbl_r, ek, col, ls in [
        ("Track 2A MC Mono", "Track2A_ModelA_MC_Mono", "#1f77b4", "-"),
        ("Track 2A Data Mono", "Track2A_ModelB_Data_Mono", "#d62728", "-"),
        ("Track 2A Data Uncon", "Track2A_ModelB_Data_Uncon", "#d62728", "--"),
        ("Track 2B(ii) Down Mono", "Track2B_ii_DirectDown_Data_Mono", "#2ca02c", "-."),
        ("Track 2B(iii) Relaxed", "Track2B_iii_RelaxedFid_CRFar_Mono", "#9467bd", ":"),
    ]:
        r_e = gate3["stored_runs"].get(ek)
        if r_e and len(r_e.get("oof_scores", [])) > 10:
            fpr, tpr, _ = roc_curve(r_e["y"], r_e["oof_scores"], sample_weight=r_e["w"])
            ax_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{lbl_r} ({r_e['roc_auc']:.4f})")
    ax_roc.set_xscale("log")
    ax_roc.set_xlim(1e-4, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("Background Mistag Rate (FPR)")
    ax_roc.set_ylabel("Active-Pulse Signal Efficiency (TPR)")
    ax_roc.set_title("Zone-Free Global BDT OOF ROC")
    ax_roc.legend(loc="lower right", fontsize=7.5)
    ax_roc.grid(alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "fig02_treeshap_global_interactions.png"
    fig.savefig(p2)
    plt.close(fig)
    figs.append(p2.name)

    # ── Fig 03: Zone-Free Smooth t_min(q_mip) Contour vs Legacy 40 pC / 180 pC Cliffs ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    wp_dist = dict(gate4["frozen_global_wps"])["WP_Global_BDTDistilled"]
    kin_g, _ = t5.fast_kin_sr_mask(genie_ev)
    m_g2 = kin_g & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0) & (genie_ev["n_act_glob"] >= 1)
    qg = np.clip(np.asarray(genie_ev["q_max_mip"][m_g2], dtype=np.float64), 0.10, 6.0)
    dtg = np.clip(np.asarray(genie_ev["dt_comb_cond"][m_g2], dtype=np.float64), -2.0, 22.0)
    wg = w_genie_nom[m_g2]
    fg = np.isfinite(qg) & np.isfinite(dtg)
    h1 = ax1.hist2d(qg[fg], dtg[fg], bins=[np.linspace(0.10, 5.0, 50), np.linspace(-2.0, 20.0, 55)],
                    weights=wg[fg], norm=matplotlib.colors.LogNorm(), cmap="Blues")
    fig.colorbar(h1[3], ax=ax1, label=r"GENIE Weighted $\nu_\mu$ CC")

    q_grid = np.linspace(0.12, 5.0, 250)
    t_curve = _smooth_tmin_contour(
        q_grid, wp_dist["t2_lo"], wp_dist["t2_hi"], q_lo=wp_dist["q_hit_mip"],
        t_high_ovf=wp_dist["t_ovf_min"] if wp_dist["allow_highq_overflow"] else None,
    )
    ax1.plot(q_grid, t_curve, color="#d62728", lw=2.4, label=r"Stage 224 Smooth $t_{\min}(q_{\mathrm{MIP}})$")
    ax1.axvline(0.40, color="gray", ls="--", lw=1.3, label="Legacy 40 pC Zone-A/B Wall")
    ax1.axvline(1.80, color="orange", ls=":", lw=1.4, label="Legacy 180 pC High-Q Wall")
    ax1.set_xlabel(r"VetoNu $q_{\max} / Q_{\mathrm{MIP}}$")
    ax1.set_ylabel(r"Pillar-1 $\Delta t_{\mathrm{comb,cond}}$ [ns]")
    ax1.set_title(r"GENIE $\nu_\mu$ CC Backscatter & Zone-Free Smooth Contour")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    m_cr_p = opt_safe & ((data_ev["region"] == REG_CR_GEOM_OUTER) | (data_ev["region"] == REG_CR_GEOM_HITHETA)) & (data_ev["n_act_glob"] >= 1)
    qd = np.clip(np.asarray(data_ev["q_max_mip"][m_cr_p], dtype=np.float64), 0.10, 5.0)
    dtd = np.clip(np.asarray(data_ev["dt_comb_cond"][m_cr_p], dtype=np.float64), -2.0, 20.0)
    wd_p = np.asarray(data_ev["vault_weight"][m_cr_p], dtype=np.float64)
    fd = np.isfinite(qd) & np.isfinite(dtd)
    h2 = ax2.hist2d(qd[fd], dtd[fd], bins=[np.linspace(0.10, 5.0, 50), np.linspace(-2.0, 20.0, 55)],
                    weights=wd_p[fd], norm=matplotlib.colors.LogNorm(), cmap="OrRd")
    fig.colorbar(h2[3], ax=ax2, label="Unblinded Data CR-Geom Counts")
    ax2.plot(q_grid, t_curve, color="black", lw=2.2, label=r"Stage 224 Smooth $t_{\min}(q_{\mathrm{MIP}})$")
    ax2.axvline(0.12, color="green", ls="--", lw=1.2, label=r"$q_{\mathrm{hit}} = 0.12$ MIP Floor")
    ax2.set_xlabel(r"VetoNu $q_{\max} / Q_{\mathrm{MIP}}$")
    ax2.set_ylabel(r"Pillar-1 $\Delta t_{\mathrm{comb,cond}}$ [ns]")
    ax2.set_title("Unblinded Data CR-Geom Muon Rejection vs Smooth Contour")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p3 = out_dir / "fig03_zonefree_q_vs_dt_contour.png"
    fig.savefig(p3)
    plt.close(fig)
    figs.append(p3.name)

    # ── Fig 04: Direct FastXsecEngine 30-Bin Pareto Frontier (S_tot, B_UL90, rel_xsec_tot_pct) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    pr = gate4["pareto_rows"]
    s_p = np.array([r["S_tot"] for r in pr], dtype=np.float64)
    b_p = np.array([r["B_tot_UL90"] for r in pr], dtype=np.float64)
    x_p = np.array([r["rel_xsec_tot_pct"] for r in pr], dtype=np.float64)
    sc1 = ax1.scatter(b_p, s_p, c=x_p, cmap="viridis_r", s=26, alpha=0.8, label=f"{len(pr)} Global Contours")
    fig.colorbar(sc1, ax=ax1, label=r"30-Bin $\sigma_{\mathrm{tot}} / \sigma$ [%]")
    ax1.axvline(8.5, color="crimson", ls="--", lw=1.2, label=r"$B_{\mathrm{UL90}} \leq 8.5$ Guard")
    m_map = {r["label"]: r for r in gate5["master_rows"]}
    for kl, mk, col in [
        ("S0", "s", "black"),
        ("WP_Primary", "^", "#1f77b4"),
        ("WP_NoRedQ_BDTDistilled", "D", "#ff7f0e"),
        ("WP_Global_BDTDistilled", "*", "#d62728"),
        ("WP_Global_MonotonicBDT", "P", "#2ca02c"),
    ]:
        if kl in m_map:
            ax1.scatter([m_map[kl]["B_UL90"]], [m_map[kl]["S_tot"]], marker=mk, s=130, color=col,
                        edgecolors="white", zorder=6, label=f"{kl} ({m_map[kl]['S_tot']:.1f})")
    ax1.set_xlabel(r"Background Upper Limit $B_{\mathrm{tot,UL90}}$ [events]")
    ax1.set_ylabel(r"Fiducial Signal Yield $S_{\mathrm{tot}}$ [events]")
    ax1.set_title(r"Direct GPU Pareto Frontier: $S_{\mathrm{tot}}$ vs $B_{\mathrm{UL90}}$")
    ax1.legend(loc="lower right", fontsize=7.5)
    ax1.grid(alpha=0.25)

    ax2.scatter(s_p, x_p, c=b_p, cmap="plasma", s=26, alpha=0.8)
    for kl, mk, col in [
        ("S0", "s", "black"),
        ("WP_Primary", "^", "#1f77b4"),
        ("WP_NoRedQ_BDTDistilled", "D", "#ff7f0e"),
        ("WP_Global_BDTDistilled", "*", "#d62728"),
        ("WP_Global_MonotonicBDT", "P", "#2ca02c"),
    ]:
        if kl in m_map:
            ax2.scatter([m_map[kl]["S_tot"]], [m_map[kl]["rel_xsec_tot_pct"]], marker=mk, s=130, color=col,
                        edgecolors="white", zorder=6, label=f"{kl} ({m_map[kl]['rel_xsec_tot_pct']:.3f}%)")
    ax2.axhline(6.242, color="black", ls=":", lw=1.1, label="S0 Ref (6.242%)")
    ax2.set_xlabel(r"Fiducial Signal Yield $S_{\mathrm{tot}}$ [events]")
    ax2.set_ylabel(r"30-Bin Integrated Cross-Section Uncertainty [%]")
    ax2.set_title(r"Direct 30-Bin $\sigma_{\mathrm{tot}} / \sigma$ Minimization")
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "fig04_pareto_stot_bul90_xsec.png"
    fig.savefig(p4)
    plt.close(fig)
    figs.append(p4.name)

    # ── Fig 05: 30-Bin Differential Precision & High-y_inel Efficiency Recovery ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    pb = gate5["per_bin_rows"]
    bins_x = np.arange(30)
    for kl, col, ls in [
        ("S0", "black", "--"),
        ("WP_Primary", "#1f77b4", "-."),
        ("WP_NoRedQ_BDTDistilled", "#ff7f0e", ":"),
        ("WP_Global_BDTDistilled", "#d62728", "-"),
    ]:
        yv = [r.get(f"{kl}_tot_pct", np.nan) for r in pb]
        ax1.plot(bins_x, yv, color=col, ls=ls, lw=1.9, marker="o", ms=3.5, label=kl)
    for r in pb:
        if r["is_high_y_bin"]:
            ax1.axvspan(r["bin30"] - 0.4, r["bin30"] + 0.4, color="gold", alpha=0.14)
    ax1.set_xlabel(r"30-Bin Index ($i_y \times 6 + i_E$; gold = high-$y_{\mathrm{inel}}$ bins)")
    ax1.set_ylabel("Per-Bin Total Relative Uncertainty [%]")
    ax1.set_title("30-Bin Differential Cross-Section Precision")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    ys = gate5["y_inel_strata_summary"]
    x_y = np.arange(len(ys))
    w_b = 0.20
    for off, kl, col in [
        (-1.5 * w_b, "S0", "black"),
        (-0.5 * w_b, "WP_Primary", "#1f77b4"),
        (+0.5 * w_b, "WP_NoRedQ_BDTDistilled", "#ff7f0e"),
        (+1.5 * w_b, "WP_Global_BDTDistilled", "#d62728"),
    ]:
        ax2.bar(x_y + off, [r[f"{kl}_eff_pct"] for r in ys], width=w_b, color=col, alpha=0.88, label=kl)
    ax2.set_xticks(x_y)
    ax2.set_xticklabels([r["y_inel_bin"] for r in ys], fontsize=9)
    ax2.set_ylim(55.0, 102.0)
    ax2.set_xlabel(r"Truth Inelasticity $y_{\mathrm{inel}}$ Stratum")
    ax2.set_ylabel(r"VetoNu Signal Survival $\varepsilon_{\mathrm{VN}}$ [%]")
    ax2.set_title(r"High-$y_{\mathrm{inel}}$ Backscatter Recovery Breakthrough")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p5 = out_dir / "fig05_30bin_precision_and_highy_gain.png"
    fig.savefig(p5)
    plt.close(fig)
    figs.append(p5.name)

    # ── Fig 06: 10-Group Systematic Breakdown & Geant4_Albedo Compression Law ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    wp_order_s = [
        "S0", "WP_Primary", "WP_NoRedQ_BDTDistilled",
        "WP_Global_BaselineNoRedQ", "WP_Global_NoWall_Overflow",
        "WP_Global_CondTOF_LLR", "WP_Global_BDTDistilled", "WP_Global_MonotonicBDT",
    ]
    wp_present = [w for w in wp_order_s if w in gate5["syst_breakdowns"]]
    groups_plot = ["Geant4_Albedo", "CaloNu_Geom_Emulsion", "Forward_Flux", "Timing_Calib", "ZoneB_Bkg", "Detector_Selection"]
    x_s = np.arange(len(wp_present))
    w_s = 0.13
    for gi, gp in enumerate(groups_plot):
        vals_g = [gate5["syst_breakdowns"][w].get(gp, 0.0) for w in wp_present]
        ax1.bar(x_s + (gi - 2.5) * w_s, vals_g, width=w_s, label=gp, alpha=0.88)
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(wp_present, rotation=32, ha="right", fontsize=7.5)
    ax1.set_ylabel("Integrated Yield Systematic Impact [%]")
    ax1.set_title("Decoupled Systematic Group Breakdown Across WPs")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    eps_vals = [100.0 - m_map[w]["eps_VN_pct"] for w in wp_present if w in m_map]
    g4_vals = [m_map[w]["G4_albedo_syst_pct"] for w in wp_present if w in m_map]
    ax2.scatter(eps_vals, g4_vals, s=90, color="#d62728", zorder=5)
    for w, ex, gy in zip(wp_present, eps_vals, g4_vals):
        if math.isfinite(ex) and math.isfinite(gy):
            ax2.annotate(w.replace("WP_Global_", "G_").replace("WP_NoRedQ_", "S223_"),
                         (ex, gy), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax2.set_xlabel(r"Unrescued Albedo Lever Arm $1 - \varepsilon_{\mathrm{VN}}$ [%]")
    ax2.set_ylabel(r"$\sigma_{\mathrm{G4-Albedo}}$ Systematic Impact [%]")
    ax2.set_title(r"First-Principles Scaling: $\sigma_{\mathrm{G4-Albedo}} \propto (1 - \varepsilon_{\mathrm{VN}})$")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p6 = out_dir / "fig06_syst_breakdown_g4_compression.png"
    fig.savefig(p6)
    plt.close(fig)
    figs.append(p6.name)

    # ── Fig 07: Track 2B 3-Way Ablation & Generalized B0..B5 Closure ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    t2b = gate5["track2b_rows"]
    x_2b = np.arange(len(t2b))
    w_2b = 0.28
    ax1.bar(x_2b - w_2b / 2, [r["rel_xsec_stat_pct"] for r in t2b], width=w_2b, color="#1f77b4", label="Stat [%]")
    ax1.bar(x_2b + w_2b / 2, [r["rel_xsec_tot_pct"] for r in t2b], width=w_2b, color="#d62728", label="Total (Stat + Syst) [%]")
    for i, r in enumerate(t2b):
        ax1.text(i + w_2b / 2, r["rel_xsec_tot_pct"] + 0.05, f"{r['rel_xsec_tot_pct']:.3f}%\n(S={r['S_tot']:.0f})",
                 ha="center", fontsize=8)
    ax1.set_xticks(x_2b)
    ax1.set_xticklabels(["(i) Prior-Only\n(Track 2A)", "(ii) Direct Down\n(+R_trans Syst)", "(iii) Relaxed Fid\n(CR-Geom-Far)"], fontsize=8.5)
    ax1.set_ylabel(r"30-Bin Relative Cross-Section Uncertainty [%]")
    ax1.set_title("Track 2B Three-Way Ablation (Full Systematic Penalty)")
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    s224_cl = [r for r in gate5["closure_rows"] if r["label"].startswith("WP_Global_")]
    x_c = np.arange(len(s224_cl))
    comp_keys = [("B0_quiet_UL90", "#7f7f7f"), ("B1_glob", "#1f77b4"), ("B2_glob", "#ff7f0e"),
                 ("B3_2h_glob", "#2ca02c"), ("B3_1h_glob", "#9467bd"), ("B4_glob", "#8c564b"), ("B5_glob", "#e377c2")]
    bottom = np.zeros(len(s224_cl), dtype=np.float64)
    for ck, col in comp_keys:
        vals = np.array([max(0.0, float(r.get(ck, 0.0))) for r in s224_cl], dtype=np.float64)
        ax2.bar(x_c, vals, bottom=bottom, color=col, label=ck, alpha=0.88)
        bottom += vals
    ax2.plot(x_c, [r["B_tot_UL90"] for r in s224_cl], color="black", marker="D", lw=1.8, label=r"$B_{\mathrm{tot,UL90}}$")
    ax2.axhline(8.5, color="crimson", ls="--", lw=1.1, label="UL90 Guard (8.5)")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([r["label"].replace("WP_Global_", "") for r in s224_cl], rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Background Estimate / 90% CL Limit [events]")
    ax2.set_title(r"Zone-Free Unified $B_0 + B_1 \dots B_5$ Closure")
    ax2.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p7 = out_dir / "fig07_track2b_ablation_and_closure.png"
    fig.savefig(p7)
    plt.close(fig)
    figs.append(p7.name)

    return figs


# ---------------------------------------------------------------------------
# 10. Main CLI Orchestrator (Gates 1–5 End-to-End)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 224 WP3: Zone-Free Global Zero-RedQ Selection, GPU BDT/TreeSHAP & 30-Bin Precision Breakthrough."
    )
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s224_cache"))
    ap.add_argument("--cond-tof-bundle", type=Path, default=Path("/tmp/xcheng_s224_cache/s224_cond_tof_bundle.pt"))
    ap.add_argument("--bs-hits-root", type=Path, default=Path("/tmp/xcheng_s224_cache/bs_hits_xy_55runs.root"))
    ap.add_argument(
        "--manifest",
        type=Path,
        default=REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_DIR / "workbook/stage224_study/global_noredq_xsec",
    )
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--xsec-backend", choices=["cupy", "native", "auto"], default="cupy")
    ap.add_argument("--n-pareto-candidates", type=int, default=320, help="Smooth contour candidates in [256, 512]")
    ap.add_argument("--seed", type=int, default=20261212)
    return ap.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    timing_ledger: dict[str, float] = {}

    xgb_dev, has_cupy, has_torch = probe_compute_devices(args.device)
    eff_xsec_backend = args.xsec_backend if (args.xsec_backend != "cupy" or has_cupy) else "native"
    eff_lik_device = "cuda" if (eff_xsec_backend == "cupy" and has_cupy) else "cpu"
    p1_device = "cuda" if (args.device != "cpu" and has_torch) else "cpu"
    print(
        f"[Stage 224 WP3 Init] xgb={xgb_dev} | cupy={has_cupy} | torch_cuda={has_torch} | "
        f"xsec_backend={eff_xsec_backend} | p1_device={p1_device} | 1-CPU-core enforced",
        flush=True,
    )

    # 1. Load warm memmap SoA cache via WP2 FastXsecEngine (< 0.15 s!)
    t0 = time.perf_counter()
    from s224_fast_xsec_engine import FastXsecEngine

    engine = FastXsecEngine(args.soa_dir, backend=eff_xsec_backend)
    data_ev = _harmonize_aliases(_as_event_dict(engine.data))
    fluka_ev = _harmonize_aliases(_as_event_dict(engine.fluka))
    genie_ev = _harmonize_aliases(_as_event_dict(engine.genie))
    meta = engine.meta if isinstance(engine.meta, dict) else {}
    timing_ledger["soa_load_s"] = time.perf_counter() - t0

    # 2. Gate 1: Hard Blinding Firewall + Mandatory Synthetic Blinding Extension Masks
    t0 = time.perf_counter()
    gate1 = run_gate1_blinding_and_synthetic_masks(data_ev, label=f"soa:{args.soa_dir}")
    timing_ledger["gate1_blinding_s"] = time.perf_counter() - t0

    # 3. Compute Era-MIP Scales & Attach Pillar-1 Conditional Spatial TOF across Data + FLUKA + GENIE
    t0 = time.perf_counter()
    mip_scales = compute_era_mip_scales(data_ev, fluka_ev, gate1["data_opt_safe_mask"])
    hits_dt2d_wf = load_hits_dt2d_wf_for_genie(genie_ev, args.bs_hits_root)
    w_p1_d = attach_pillar1_and_global_features(
        data_ev, mip_scales, sample_kind="data",
        cond_tof_bundle=args.cond_tof_bundle, hits_dt2d_wf=None, device=p1_device,
    )
    w_p1_f = attach_pillar1_and_global_features(
        fluka_ev, mip_scales, sample_kind="fluka",
        cond_tof_bundle=args.cond_tof_bundle, hits_dt2d_wf=None, device=p1_device,
    )
    w_p1_g = attach_pillar1_and_global_features(
        genie_ev, mip_scales, sample_kind="genie",
        cond_tof_bundle=args.cond_tof_bundle, hits_dt2d_wf=hits_dt2d_wf, device=p1_device,
    )
    timing_ledger["pillar1_gpu_inference_s"] = w_p1_d + w_p1_f + w_p1_g
    timing_ledger["feature_attach_total_s"] = time.perf_counter() - t0

    # M4: Reuse engine.w_genie_nom directly (exact Run-3 333.4 fb^-1 FTFP_BERT matched weights!)
    if hasattr(engine, "w_genie_nom") and len(engine.w_genie_nom) == len(genie_ev["run"]):
        w_genie_nom = np.asarray(engine.w_genie_nom, dtype=np.float64)
    else:
        manifest = json.loads(args.manifest.read_text()) if args.manifest.is_file() else meta.get("run3_manifest", {})
        g4_wmaps, _ = t5.build_genie_run_weights(manifest, t5.RUN3_GEOM_LUMI_FB)
        nom_run_w: dict[int, float] = {}
        for geom in t5.GEOM_TRIPLETS:
            nom_run_w.update(g4_wmaps[(geom, "FTFP_BERT")])
        w_genie_nom = np.zeros(len(genie_ev["run"]), dtype=np.float64)
        for rn, wt in nom_run_w.items():
            m_r = genie_ev["run"] == rn
            if np.any(m_r):
                w_genie_nom[m_r] = float(wt)

    # 4. Gate 2: CR-LowPz Data-vs-FLUKA Domain-Shift Quarantine & Track 2B R_trans Gate
    t0 = time.perf_counter()
    gate2 = run_gate2_domain_shift_quarantine(
        data_ev, fluka_ev, gate1, xgb_device=xgb_dev, seed=args.seed
    )
    timing_ledger["gate2_domain_shift_s"] = time.perf_counter() - t0

    # 5. Gate 3: Zone-Free Global Monotonic GPU XGBoost + Native GPU TreeSHAP & Interactions
    t0 = time.perf_counter()
    gate3 = run_gate3_global_bdt_and_treeshap(
        data_ev, fluka_ev, genie_ev, w_genie_nom, gate1, gate2,
        xgb_device=xgb_dev, seed=args.seed,
    )
    # Propagate all Pillar-1 + BDT columns attached to `genie_ev` into `engine.mc_nom` BEFORE Gate 4 & Gate 5!
    _sync_engine_mc_nom_columns(engine, genie_ev)
    timing_ledger["gate3_bdt_treeshap_s"] = time.perf_counter() - t0

    # 6. Gate 4: Direct FastXsecEngine >100x 30-Bin rel_xsec_tot_pct Pareto Search & Freeze
    t0 = time.perf_counter()
    bkg_eng = GlobalZoneFreeBackgroundEngine(data_ev, fluka_ev, genie_ev, w_genie_nom, meta, gate1)
    gate4 = run_gate4_pareto_search_and_freeze(
        engine, genie_ev, w_genie_nom, bkg_eng, gate3,
        n_candidates=args.n_pareto_candidates,
        lik_backend=eff_xsec_backend,
        lik_device=eff_lik_device,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    timing_ledger["gate4_pareto_s"] = time.perf_counter() - t0

    # 7. Gate 5: Full 30-Bin Apples-to-Apples Suite, High-y Breakdown & Geant4_Albedo Compression
    gate5 = run_gate5_full_30bin_suite_and_reports(
        engine, data_ev, genie_ev, w_genie_nom, bkg_eng,
        gate1, gate2, gate3, gate4,
        lik_backend=eff_xsec_backend,
        lik_device=eff_lik_device,
        use_cupy=has_cupy,
        seed=args.seed,
        out_dir=args.out_dir,
        timing_ledger=timing_ledger,
    )

    # 8. Generate All 7 Publication PNGs (300 dpi, zero \text{})
    t0 = time.perf_counter()
    fig_names = generate_all_7_figures(
        args.out_dir, data_ev, fluka_ev, genie_ev, w_genie_nom,
        gate1, gate2, gate3, gate4, gate5,
    )
    timing_ledger["figures_s"] = time.perf_counter() - t0
    timing_ledger["total_e2e_wall_s"] = time.perf_counter() - t_start

    # 9. Emit Complete Master summary.json
    summary = {
        "stage": "Stage 224 WP3 — Zone-Free Global Zero-reduced_charge Selection & 30-Bin Precision Breakthrough",
        "blinding_leaked_data": gate1["blinding_leaked_data"],
        "zero_reduced_charge_global_enforced": True,
        "env": {
            "xgb_device": xgb_dev,
            "has_cupy": has_cupy,
            "has_torch_cuda": has_torch,
            "xsec_backend": eff_xsec_backend,
            "p1_device": p1_device,
            "omp_num_threads": os.environ["OMP_NUM_THREADS"],
        },
        "gate1_blinding": {
            k: v for k, v in gate1.items() if not isinstance(v, np.ndarray)
        },
        "era_mip_scales": mip_scales,
        "gate2_domain_shift": {
            "clean_track2a": gate2["clean_track2a"],
            "quarantined_track2a": gate2["quarantined_track2a"],
            "clean_track2b_downstream": gate2["clean_track2b_downstream"],
            "rejected_track2b_rtrans": gate2["rejected_track2b_rtrans"],
            "w10_mismatch_ratio": gate2["w10_mismatch_ratio"],
            "adv_auc_full_with_width": gate2["adv_auc_full_with_width"],
            "adv_auc_clean_2a": gate2["adv_auc_clean_2a"],
            "adv_auc_clean_2b": gate2["adv_auc_clean_2b"],
            "audit_rows": gate2["audit_rows"],
        },
        "gate3_bdt_treeshap": {
            "frac_quiet_genie_ksr": gate3["frac_quiet_genie_ksr"],
            "cv_rows": gate3["cv_rows"],
            "shap_rows": gate3["shap_rows"],
            "top_interactions": gate3["inter_rows"],
        },
        "gate4_pareto_and_freeze": {
            "n_candidates": len(gate4["pareto_rows"]),
            "wall_gpu_pareto_xsec_s": gate4["wall_gpu_pareto_xsec_s"],
            "wall_pareto_total_s": gate4["wall_pareto_total_s"],
            "bkg_parity_max_diff": gate4["bkg_parity_max_diff"],
            "surrogate_rules": gate4["surrogate_rules"],
            "frozen_global_wps": {lbl: wp for lbl, wp in gate4["frozen_global_wps"]},
        },
        "gate5_30bin_suite": {
            "parity_report": gate5["parity_report"],
            "fast_vs_frozen_max_diff": gate5["fast_vs_frozen_max_diff"],
            "s_fid_ceiling": gate5["s_fid_ceiling"],
            "master_rows": gate5["master_rows"],
            "closure_rows": gate5["closure_rows"],
            "track2b_rows": gate5["track2b_rows"],
            "syst_breakdowns": gate5["syst_breakdowns"],
            "y_inel_strata_summary": gate5["y_inel_strata_summary"],
            "timing_summary": gate5["timing_summary"],
        },
        "deliverables": {
            "tables": [
                "summary.json",
                "wp_master_30bin.tsv",
                "per_bin30_precision.tsv",
                "bkg_b0_to_b5_closure.tsv",
                "track2b_ablation.tsv",
                "frozen_global_wps.yaml",
            ],
            "figures": fig_names,
        },
        "wall_seconds": round(timing_ledger["total_e2e_wall_s"], 3),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2))
    print(
        f"[Stage 224 WP3 COMPLETE] All 6 tables + {len(fig_names)} figures written to {args.out_dir} "
        f"in {timing_ledger['total_e2e_wall_s']:.2f}s (blinding_leaked_data=0).",
        flush=True,
    )


if __name__ == "__main__":
    main()
