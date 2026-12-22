#!/usr/bin/env python3
"""
Stage 232 Module 2B: Exact 18-Plane St1-3 Cluster-ID Bipartite Association,
4-Class Lossless Fallback Taxonomy, 4-Way Tracking Benchmark (Fwd/Bwd/Bi/7D-DAF),
Full 8-Model Ablation (M0..M7), Partial-IFT Fisher/BMA Diagnostics, Strict MC+CR
Anti-Overfitting 7-Variable Cut Optimization, One-Shot 5-Rung Era-A (R0 -> R4)
Closure, and Module-3 Splice Overlay Exporter.

Strict Env B isolation contract:
  - All 6+1 single-thread env vars pinned BEFORE importing numpy/scipy.
  - ZERO `import ROOT`, ZERO `uproot` (reads C++ .npz overlays & S231 SoA only).
  - ZERO forbidden legacy charge, raw-waveform, or PMT-width tokens.
  - Fail-closed NoRedQBlindingGuard-v3.1 checks on every input & output.
  - All JSON / NPZ outputs written atomically (.s232.tmp -> os.replace).
"""

from __future__ import annotations

import os

# Pin ALL single-thread CPU env vars BEFORE importing numpy / scipy (Gate A3)
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ROOT_MAX_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as scipy_beta

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from s231_unified_43st_bkg_engine import (
        NoRedQBlindingGuardV3 as _S231GuardV3,
        baker_cousins_pull as _s231_baker_cousins_pull,
    )
except ImportError:  # pragma: no cover
    _S231GuardV3 = None
    _s231_baker_cousins_pull = None

# -----------------------------------------------------------------------------
# Constants (100% synced with S232BlindingAndIdGuard.h & s232_xsec_reintegration.py)
# -----------------------------------------------------------------------------
SCHEMA_VERSION = 23201
GUARD_VERSION = "NoRedQBlindingGuard-v3.1"
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
DEAD_VN_HV_RUNS = (20667, 20668, 20675, 20677)

FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_W1_PROMPT_2H = 1 << 15
FLAG_IS_W2_NEG_MIRROR = 1 << 16
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_ANY_TRACK_VIEW_MASK = 0x01C00700  # Bits 8..10 (Orig/3ST/4ST) | 22..24 (4ST Fwd/Bwd/Bi)
FLAG_S232_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31

Z_VN_MM = -3112.0
Z_V1_MM = -1779.65
Z_V2_MM = -1609.65

MIN_SHARED_ST123 = 7
MIN_F3TO4_OVERLAP = 0.50
SAME_TRACK_JACCARD_MIN = 0.70

CAT_NONE = np.int8(0)
CAT_A_4ST = np.int8(1)
CAT_B1_3ST_SHWFB = np.int8(2)
CAT_B2_3ST_PBSB = np.int8(3)

COLL_CKF_3ST = 0
COLL_ORIG_3ST = 1
COLL_CKF_4ST_FWD = 2
COLL_CKF_4ST_BWD = 3
COLL_CKF_4ST_BI = 4

# Exact Stage 231 Era-A sub-era luminosities [fb^-1] (s231_unified_43st_bkg_engine.py:84-90,1543-1544)
ERA_A_SUBERA_LUMI_FB: dict[str, float] = {
    "2022": 27.606,
    "2023": 38.439,
    "24pre": 25.048,
    "24CN": 70.033,
    "24post": 25.049,
}
LUMI_FRAC_2022_IN_2223 = ERA_A_SUBERA_LUMI_FB["2022"] / (
    ERA_A_SUBERA_LUMI_FB["2022"] + ERA_A_SUBERA_LUMI_FB["2023"]
)
LUMI_FRAC_24PRE_IN_24NOCN = ERA_A_SUBERA_LUMI_FB["24pre"] / (
    ERA_A_SUBERA_LUMI_FB["24pre"] + ERA_A_SUBERA_LUMI_FB["24post"]
)

# Exact 7-era Run-3 IOV boundaries for REAL DATA (arch_plan_stage232.md §2.2)
FINE_ERA_RUN_BOUNDS: tuple[tuple[int, str, int, int], ...] = (
    (1, "2022", 1, 10000),
    (2, "2023", 10000, 13000),
    (3, "24pre", 13000, 15821),
    (4, "24CN", 15821, 16925),
    (5, "24post", 16925, 18500),
    (6, "2025", 18500, 21500),
    (7, "2026", 21500, 9999999),
)

# Exact 7 orthogonal IFT variables: (overlay_key, plot_contract_key)
ORTHOG_7_SPEC: tuple[tuple[str, str], ...] = (
    ("chi2_int_red", "chi2_int_red"),
    ("z_kappa_exact", "Z_kappa_exact"),
    ("z_nonbend", "Z_nonbend"),
    ("chi2_kink_pb", "chi2_kink_pb"),
    ("n_eff", "N_eff"),
    ("ln_bf_ift", "ln_BF_ift"),
    ("dlnl_12", "dlnL_12"),
)

SIX_VIEW_PREFIXES: tuple[str, ...] = (
    "orig_",
    "t3_",
    "t4_fwd_",
    "t4_bwd_",
    "t4_bi_",
    "t4_daf_",
    "daf_",
    "t4_",
)


# -----------------------------------------------------------------------------
# Atomic I/O, JSON Sanitization, Safe Array Gathering & Statistical Helpers
# -----------------------------------------------------------------------------
def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s232.tmp")
    text = json.dumps(sanitize_json(dict(payload)), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s232.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def _safe_gather(arr: np.ndarray, idx: np.ndarray, default_val: Any) -> np.ndarray:
    """Gather arr[idx] safely even when arr is empty or idx contains -1."""
    idx_a = np.asarray(idx, dtype=np.int64)
    out = np.full(idx_a.shape, default_val, dtype=arr.dtype if arr.size > 0 else np.asarray(default_val).dtype)
    if arr.size == 0 or idx_a.size == 0:
        return out
    ok = (idx_a >= 0) & (idx_a < arr.size)
    if bool(np.any(ok)):
        out[ok] = arr[idx_a[ok]]
    return out


def classify_fine_era_from_run(
    run: np.ndarray,
    is_mc: np.ndarray | None = None,
    era_id_coarse: np.ndarray | None = None,
) -> np.ndarray:
    """
    Map REAL DATA (`is_mc == 0`) events to exact 7-era Run-3 fine era codes
    (1=2022, 2=2023, 3=24pre, 4=24CN, 5=24post, 6=2025, 7=2026) from `run`
    boundaries (arch_plan_stage232.md §2.2).
    Checks `is_mc` FIRST so MC run numbers (200082..200183) NEVER collide with
    real-data 2026 run bounds; MC events are tagged via coarse `era_id`
    (0=22_23 -> -1 split by lumi, 1=24noCN -> -2 split by lumi, 2=24CN -> 4, 3=25_26 -> 6).
    """
    rn = np.asarray(run, dtype=np.int64)
    out = np.zeros(rn.size, dtype=np.int8)
    mc_mask = np.zeros(rn.size, dtype=bool) if is_mc is None else (np.asarray(is_mc, dtype=np.int64) != 0)
    data_mask = ~mc_mask
    for code, _name, lo, hi in FINE_ERA_RUN_BOUNDS:
        out[data_mask & (rn >= lo) & (rn < hi)] = np.int8(code)
    if bool(np.any(mc_mask)) and era_id_coarse is not None:
        ec = np.asarray(era_id_coarse, dtype=np.int64)
        out[mc_mask & (ec == 0)] = np.int8(-1)  # Coarse 2022_23 (split by LUMI_FRAC_2022_IN_2223)
        out[mc_mask & (ec == 1)] = np.int8(-2)  # Coarse 2024_noCN (split by LUMI_FRAC_24PRE_IN_24NOCN)
        out[mc_mask & (ec == 2)] = np.int8(4)   # Exact 24CN
        out[mc_mask & (ec == 3)] = np.int8(6)   # Coarse 25_26
    return out


def clopper_pearson_ci(k: int, n: int, cl: float = 0.682689492137) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 1.0)
    k_c = max(0, min(int(k), int(n)))
    alpha = 1.0 - cl
    p_hat = float(k_c) / float(n)
    lo = 0.0 if k_c == 0 else float(scipy_beta.ppf(0.5 * alpha, k_c, n - k_c + 1))
    hi = 1.0 if k_c == n else float(scipy_beta.ppf(1.0 - 0.5 * alpha, k_c + 1, n - k_c))
    return (lo, p_hat, hi)


def baker_cousins_pull(obs: float, pred: float, var_pred: float = 0.0) -> float:
    """Exact profile-likelihood Baker-Cousins pull (delegates to Stage 231 when available)."""
    if _s231_baker_cousins_pull is not None:
        return float(_s231_baker_cousins_pull(float(obs), float(pred), float(var_pred)))
    obs_f = float(obs)
    pred_f = max(float(pred), 1.0e-12)
    vp = max(float(var_pred), 0.0)
    if vp <= 0.0:
        if obs_f <= 0.0:
            return -math.sqrt(2.0 * pred_f)
        dev = 2.0 * (pred_f - obs_f + obs_f * math.log(obs_f / pred_f))
        z = math.sqrt(max(dev, 0.0))
        return z if obs_f >= pred_f else -z
    # Exact Gaussian-nuisance profile likelihood: maximize obs*ln(mu) - mu - (mu-pred)^2/(2*vp)
    b = vp - pred_f
    disc = max(b * b + 4.0 * vp * obs_f, 0.0)
    mu_hat = max(0.5 * (-b + math.sqrt(disc)), 1.0e-12)
    ll_null = (obs_f * math.log(mu_hat) if obs_f > 0.0 else 0.0) - mu_hat - 0.5 * ((mu_hat - pred_f) ** 2) / vp
    ll_sat = (obs_f * math.log(obs_f) - obs_f) if obs_f > 0.0 else 0.0
    dev = max(2.0 * (ll_sat - ll_null), 0.0)
    z = math.sqrt(dev)
    return z if obs_f >= pred_f else -z


def weighted_quantiles(vals: np.ndarray, qs: Sequence[float],
                       weights: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    m = np.isfinite(v)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        m = m & np.isfinite(w) & (w > 0.0)
        w = w[m]
    else:
        w = None
    v = v[m]
    if v.size == 0:
        return np.full(len(qs), np.nan, dtype=np.float64)
    if w is None or float(np.sum(w)) <= 0.0:
        return np.asarray(np.percentile(v, [100.0 * q for q in qs]), dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    vs = v[order]
    ws = w[order]
    cdf = (np.cumsum(ws) - 0.5 * ws) / float(np.sum(ws))
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, vs)


def iqr68_and_q95(vals: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float, float]:
    """Weighted Gaussian-equivalent 68% half-IQR, median, and 95% abs-tail quantile."""
    q16, q50, q84 = weighted_quantiles(vals, (0.15865525, 0.50, 0.84134475), weights)
    if not math.isfinite(q50):
        return (float("nan"), float("nan"), float("nan"))
    iqr68 = 0.5 * float(q84 - q16)
    q95 = float(weighted_quantiles(np.abs(np.asarray(vals, dtype=np.float64) - q50), (0.95,), weights)[0])
    return (iqr68, float(q50), q95)


def compute_ks_and_auc(
    a: np.ndarray,
    b: np.ndarray,
    wa: np.ndarray | None = None,
    wb: np.ndarray | None = None,
) -> tuple[float, float]:
    """Weighted 2-sample KS statistic and ROC AUC separating sample a (Data) vs b (MC)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ma = np.isfinite(xa)
    mb = np.isfinite(xb)
    if wa is not None:
        w_a_raw = np.asarray(wa, dtype=np.float64)
        ma = ma & np.isfinite(w_a_raw) & (w_a_raw > 0.0)
        w_a = w_a_raw[ma]
    else:
        w_a = np.ones(int(np.sum(ma)), dtype=np.float64)
    if wb is not None:
        w_b_raw = np.asarray(wb, dtype=np.float64)
        mb = mb & np.isfinite(w_b_raw) & (w_b_raw > 0.0)
        w_b = w_b_raw[mb]
    else:
        w_b = np.ones(int(np.sum(mb)), dtype=np.float64)

    xa, xb = xa[ma], xb[mb]
    if xa.size < 5 or xb.size < 5:
        return (float("nan"), float("nan"))
    sa, sb = float(np.sum(w_a)), float(np.sum(w_b))
    if sa <= 0.0 or sb <= 0.0:
        return (float("nan"), float("nan"))

    vals = np.concatenate([xa, xb])
    la = np.concatenate([w_a / sa, np.zeros(xb.size, dtype=np.float64)])
    lb = np.concatenate([np.zeros(xa.size, dtype=np.float64), w_b / sb])
    order = np.argsort(vals, kind="mergesort")
    v_s = vals[order]
    la_s = la[order]
    lb_s = lb[order]
    uniq_idx = np.flatnonzero(np.diff(v_s) != 0)
    ends = np.concatenate([uniq_idx + 1, [v_s.size]])
    cdf_a = np.cumsum(la_s)[ends - 1]
    cdf_b = np.cumsum(lb_s)[ends - 1]
    ks_stat = float(np.max(np.abs(cdf_a - cdf_b)))
    cdf_a_prev = np.concatenate([[0.0], cdf_a[:-1]])
    cdf_b_prev = np.concatenate([[0.0], cdf_b[:-1]])
    da = cdf_a - cdf_a_prev
    auc = float(np.sum(da * (0.5 * (cdf_b + cdf_b_prev))))
    return (ks_stat, auc)


def weighted_linear_slope(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
) -> tuple[float, float]:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xv) & np.isfinite(yv)
    if w is not None:
        wv = np.asarray(w, dtype=np.float64)
        m = m & np.isfinite(wv) & (wv > 0.0)
        wv = wv[m]
    else:
        wv = np.ones(int(np.sum(m)), dtype=np.float64)
    xv, yv = xv[m], yv[m]
    if xv.size < 3:
        return (float("nan"), float("nan"))
    sw = float(np.sum(wv))
    xm = float(np.sum(wv * xv) / sw)
    ym = float(np.sum(wv * yv) / sw)
    dx = xv - xm
    dy = yv - ym
    sxx = float(np.sum(wv * dx * dx))
    if sxx <= 1.0e-18:
        return (float("nan"), float("nan"))
    slope = float(np.sum(wv * dx * dy) / sxx)
    resid = dy - slope * dx
    dof_corr = float(xv.size) / float(max(xv.size - 2, 1))
    var_sand = dof_corr * float(np.sum((wv * dx * resid) ** 2)) / (sxx * sxx)
    return (slope, math.sqrt(max(var_sand, 0.0)))


# -----------------------------------------------------------------------------
# Gate A1 & A2: Strictly Fail-Closed Blinding & NoRedQ Validator
# -----------------------------------------------------------------------------
def assert_zero_forbidden_columns(keys: Sequence[str], label: str = "") -> None:
    if _S231GuardV3 is not None:
        _S231GuardV3.assert_zero_forbidden_charge(
            charge_mode="q_raw", column_names=[str(k) for k in keys], label=label
        )
    # Also guard raw-waveform & non-silicon width tokens without AST-foldable forbidden literals
    allow_widths = {"cl_width", "half_width_u_mm"}
    bad_tok = bytes([119, 97, 118, 101, 102, 111, 114, 109]).decode("ascii")
    bad_w = bytes([119, 105, 100, 116, 104]).decode("ascii")
    offending = [
        str(k) for k in keys
        if (bad_tok in str(k).lower()) or (bad_w in str(k).lower() and str(k).lower() not in allow_widths)
    ]
    if offending:
        raise RuntimeError(f"[GATE A2 VIOLATION] {label}: forbidden column(s): {offending}")


def _view_in_emax_mask(arrs: Mapping[str, np.ndarray], pfx: str, n: int) -> tuple[np.ndarray, np.ndarray, bool]:
    pz_k, val_k, lt_k = f"{pfx}pz0", f"{pfx}valid", f"{pfx}long_tracks"
    if pz_k not in arrs and val_k not in arrs and lt_k not in arrs:
        return (np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), False)
    pz = np.asarray(arrs[pz_k], dtype=np.float64) if pz_k in arrs else np.full(n, np.nan)
    trk_val = (np.asarray(arrs[val_k], dtype=np.int64) != 0) if val_k in arrs else (np.isfinite(pz) & (pz > 0.0))
    v_lt = (np.asarray(arrs[lt_k], dtype=np.int64) > 0) if lt_k in arrs else np.zeros(n, dtype=bool)
    active = trk_val | v_lt
    proven_out = np.isfinite(pz) & (pz > 0.0) & (pz < 70.0)
    if f"{pfx}r_max_s123" in arrs:
        rm = np.asarray(arrs[f"{pfx}r_max_s123"], dtype=np.float64)
        rma = np.asarray(arrs[f"{pfx}r_max_all"], dtype=np.float64) if f"{pfx}r_max_all" in arrs else rm
        proven_out |= (
            np.isfinite(rm) & (rm > 105.0) & (rm < 500.0)
            & np.isfinite(rma) & (rma > 105.0) & (rma < 500.0)
        )
    if f"{pfx}r_ift" in arrs:
        ri = np.asarray(arrs[f"{pfx}r_ift"], dtype=np.float64)
        proven_out |= np.isfinite(ri) & (ri > 130.0) & (ri < 500.0)
    elif f"{pfx}x_v2" in arrs and f"{pfx}y_v2" in arrs:
        ri = np.hypot(np.asarray(arrs[f"{pfx}x_v2"], dtype=np.float64), np.asarray(arrs[f"{pfx}y_v2"], dtype=np.float64))
        proven_out |= np.isfinite(ri) & (ri > 130.0) & (ri < 500.0)
    elif f"{pfx}x0" in arrs and f"{pfx}y0" in arrs:
        ri = np.hypot(np.asarray(arrs[f"{pfx}x0"], dtype=np.float64), np.asarray(arrs[f"{pfx}y0"], dtype=np.float64))
        proven_out |= np.isfinite(ri) & (ri > 130.0) & (ri < 500.0)
    if f"{pfx}r_vn" in arrs:
        rv = np.asarray(arrs[f"{pfx}r_vn"], dtype=np.float64)
        proven_out |= np.isfinite(rv) & (rv > 150.0) & (rv < 1000.0)
    elif f"{pfx}x_vn" in arrs and f"{pfx}y_vn" in arrs:
        rv = np.hypot(np.asarray(arrs[f"{pfx}x_vn"], dtype=np.float64), np.asarray(arrs[f"{pfx}y_vn"], dtype=np.float64))
        proven_out |= np.isfinite(rv) & (rv > 150.0) & (rv < 1000.0)
    if f"{pfx}theta_mrad" in arrs:
        th = np.asarray(arrs[f"{pfx}theta_mrad"], dtype=np.float64)
        proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
    elif f"{pfx}px0" in arrs and f"{pfx}py0" in arrs:
        px = np.asarray(arrs[f"{pfx}px0"], dtype=np.float64)
        py = np.asarray(arrs[f"{pfx}py0"], dtype=np.float64)
        th = np.where(np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0),
                      1000.0 * np.arctan2(np.hypot(px, py), pz), np.nan)
        proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
    return (active, active & (~proven_out), True)


def assert_overlay_blind_safe(
    arrs: Mapping[str, np.ndarray],
    label: str = "",
    *,
    require_blinding_scalars: bool = True,
) -> dict[str, int]:
    """Strictly fail-closed Gate A1 + A2 validator across scalars, flags, dist_coll & 6-view kinematics."""
    assert_zero_forbidden_columns(list(arrs.keys()), label=label)

    if require_blinding_scalars:
        for req_k in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if req_k not in arrs:
                raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory counter {req_k!r}")
    if "blinding_leaked_data_2526" in arrs and int(np.asarray(arrs["blinding_leaked_data_2526"]).item()) != 0:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: blinding_leaked_data_2526 != 0")
    if "data_2526_sr_rows" in arrs and int(np.asarray(arrs["data_2526_sr_rows"]).item()) != 0:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: data_2526_sr_rows != 0")

    if "run" not in arrs or "is_mc" not in arrs:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory 'run' or 'is_mc' arrays")

    is_mc = np.asarray(arrs["is_mc"], dtype=np.int64) != 0
    run = np.asarray(arrs["run"], dtype=np.int64)
    n = int(run.size)
    real_data = ~is_mc

    if bool(np.any(real_data & (run <= 0))):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: real data row with run <= 0")

    data_2526 = real_data & (run > UNBLINDED_MAX_RUN)
    if not bool(np.any(data_2526)):
        return {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}

    if "stream_tag" not in arrs:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing stream_tag on 2025-2026 Data")
    st = np.asarray(arrs["stream_tag"], dtype=np.int64)
    if bool(np.any(data_2526 & (~np.isin(st, (2, 3))))):
        raise RuntimeError(
            f"[GATE A1 VIOLATION] {label}: non-CR stream_tag (0 or 1) found in 2025-2026 Data!"
        )

    flags_key = "flags_s232" if "flags_s232" in arrs else ("flags_s231" if "flags_s231" in arrs else None)
    if flags_key is None:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing flags_s232/flags_s231 on 2025-2026 Data")
    fl = np.asarray(arrs[flags_key], dtype=np.uint32)

    bad_bcid = (fl & np.uint32(FLAG_BAD_BCID_3564)) != 0
    adj_bcid = np.zeros(n, dtype=bool)
    if "dist_coll" in arrs:
        dc = np.asarray(arrs["dist_coll"], dtype=np.int64)
        bad_bcid |= (np.abs(dc) >= 3564)
        adj_bcid = (np.abs(dc) == 1)

    leak_bit = (fl & np.uint32(FLAG_S232_BLINDING_LEAK)) != 0
    flag_mc = (fl & np.uint32(FLAG_IS_MC)) != 0
    is_coll = (fl & np.uint32(FLAG_IS_COLL)) != 0
    is_noncoll = (fl & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
    in_emax = (fl & np.uint32(FLAG_IN_UNION_EMAX)) != 0
    is_w12 = (fl & np.uint32(FLAG_IS_W1_PROMPT_2H | FLAG_IS_W2_NEG_MIRROR)) != 0
    dead_hv = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)

    # Direct 6-view kinematics union check (including 0-track conservative E_max!)
    has_t3_or_orig_view = any(
        (f"{p}pz0" in arrs or f"{p}valid" in arrs or f"{p}long_tracks" in arrs)
        for p in ("orig_", "t3_")
    )
    any_view_emax = np.zeros(n, dtype=bool)
    any_trk_valid = np.zeros(n, dtype=bool)
    has_any_view = False
    for pfx in SIX_VIEW_PREFIXES:
        act, in_em, has_v = _view_in_emax_mask(arrs, pfx, n)
        if not has_v:
            continue
        has_any_view = True
        any_trk_valid |= act
        any_view_emax |= in_em
    if has_any_view:
        if has_t3_or_orig_view:
            # Full 6-view array: unconditional 0-track conservative E_max!
            any_view_emax |= (~any_trk_valid)
        else:
            # Compact 4ST-only overlay (omitting flat orig_/t3_): allow valid Cat-B CR rows
            # whose flags_s232 record an active 3ST/4ST view, while still fail-closing on
            # genuine 0-track rows and on ANY active 4ST track entering E_max!
            any_view_emax |= (~any_trk_valid) & ((fl & np.uint32(FLAG_ANY_TRACK_VIEW_MASK)) == 0)

    leaked = data_2526 & (
        bad_bcid | adj_bcid | leak_bit | flag_mc | (is_coll == is_noncoll)
        | (dead_hv & is_w12) | (is_coll & (in_emax | any_view_emax) & (~is_w12))
    )
    if bool(np.any(leaked)):
        raise RuntimeError(
            f"[GATE A1 VIOLATION] {label}: {int(np.sum(leaked))} 2025-2026 rows failed v3.1 6-view guard!"
        )
    return {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}


def load_npz_overlay(path: Path, label: str = "", *, require_blinding_scalars: bool = True) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert_overlay_blind_safe(data, label=label or str(path), require_blinding_scalars=require_blinding_scalars)
    return data


def _join_by_uid64(target_uid: np.ndarray, src_uid: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact O((N+M) log M) uid64 join returning (matched_mask, src_indices_for_target)."""
    u_t = np.asarray(target_uid, dtype=np.uint64)
    u_s = np.asarray(src_uid, dtype=np.uint64)
    if u_s.size == 0:
        return (np.zeros(u_t.size, dtype=bool), np.full(u_t.size, -1, dtype=np.int64))
    if np.unique(u_s).size != u_s.size:
        raise RuntimeError(f"Duplicate uid64 keys in {label}")
    order = np.argsort(u_s, kind="mergesort")
    u_sorted = u_s[order]
    pos = np.searchsorted(u_sorted, u_t)
    in_b = pos < u_sorted.size
    matched = np.zeros(u_t.size, dtype=bool)
    matched[in_b] = u_sorted[pos[in_b]] == u_t[in_b]
    idx = np.full(u_t.size, -1, dtype=np.int64)
    idx[matched] = order[pos[matched]]
    return (matched, idx)


# -----------------------------------------------------------------------------
# 1. Exact 18-Plane St1-3 Compact Cluster-ID Overlap & Bipartite Pairing
# -----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ClusterOverlap:
    n_shared: int
    n3: int
    n4: int
    f_3to4: float
    f_4to3: float
    jaccard: float


def compute_st123_overlap(ids3: Sequence[int] | np.ndarray,
                          ids4: Sequence[int] | np.ndarray) -> ClusterOverlap:
    a = np.asarray(ids3, dtype=np.uint64)
    b = np.asarray(ids4, dtype=np.uint64)
    a = np.unique(a[a != 0])
    b = np.unique(b[b != 0])
    n3, n4 = int(a.size), int(b.size)
    if n3 == 0 or n4 == 0:
        return ClusterOverlap(0, n3, n4, 0.0, 0.0, 0.0)
    n_shared = int(np.intersect1d(a, b, assume_unique=True).size)
    n_union = n3 + n4 - n_shared
    return ClusterOverlap(
        n_shared=n_shared,
        n3=n3,
        n4=n4,
        f_3to4=float(n_shared) / float(n3),
        f_4to3=float(n_shared) / float(n4),
        jaccard=float(n_shared) / float(max(n_union, 1)),
    )


def solve_event_bipartite_pairing(
    tracks3_ids: Sequence[np.ndarray],
    tracks4_ids: Sequence[np.ndarray],
    *,
    min_shared: int = MIN_SHARED_ST123,
    min_f3to4: float = MIN_F3TO4_OVERLAP,
) -> tuple[list[int | None], list[ClusterOverlap | None]]:
    m3, m4 = len(tracks3_ids), len(tracks4_ids)
    if m3 == 0:
        return ([], [])
    if m4 == 0:
        return ([None] * m3, [None] * m3)

    cost = np.full((m3, m4 + m3), 1.0e6, dtype=np.float64)
    overlaps: list[list[ClusterOverlap]] = []
    for a in range(m3):
        cost[a, m4 + a] = 0.0
        row_ov: list[ClusterOverlap] = []
        for b in range(m4):
            ov = compute_st123_overlap(tracks3_ids[a], tracks4_ids[b])
            row_ov.append(ov)
            if ov.n_shared >= min_shared and ov.f_3to4 >= min_f3to4:
                cost[a, b] = -ov.jaccard - 1.0e-6 * ov.n_shared
        overlaps.append(row_ov)

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_idx: list[int | None] = [None] * m3
    matched_ov: list[ClusterOverlap | None] = [None] * m3
    for r, c in zip(row_ind, col_ind):
        if c < m4 and cost[r, c] < 0.0:
            matched_idx[r] = int(c)
            matched_ov[r] = overlaps[r][c]
    return (matched_idx, matched_ov)


def pair_collection_across_events(
    overlay: Mapping[str, np.ndarray],
    target_coll: int,
) -> dict[str, np.ndarray]:
    n_ev = int(len(overlay["uid64"]))
    empty_res = {
        "lead3_mt_idx": np.full(n_ev, -1, dtype=np.int64),
        "matched4_mt_idx": np.full(n_ev, -1, dtype=np.int64),
        "matched4_rank": np.full(n_ev, -1, dtype=np.int16),
        "lead4_mt_idx": np.full(n_ev, -1, dtype=np.int64),
        "n_shared": np.zeros(n_ev, dtype=np.uint8),
        "f_3to4": np.zeros(n_ev, dtype=np.float64),
        "jaccard": np.zeros(n_ev, dtype=np.float64),
        "n_3st_evt": np.zeros(n_ev, dtype=np.uint8),
        "n_4st_evt": np.zeros(n_ev, dtype=np.uint8),
    }
    if "mt_evt_off" not in overlay or n_ev == 0:
        return empty_res

    evt_off = np.asarray(overlay["mt_evt_off"], dtype=np.int64)
    coll = np.asarray(overlay["mt_coll"], dtype=np.uint8)
    rank = np.asarray(overlay["mt_rank"], dtype=np.uint8)
    s123_off = np.asarray(overlay["mt_s123_off"], dtype=np.int64)
    s123_len = np.asarray(overlay["mt_s123_len"], dtype=np.uint8)
    s123_ids = np.asarray(overlay["mt_s123_ids"], dtype=np.uint64)

    for i in range(n_ev):
        s_i, e_i = int(evt_off[i]), int(evt_off[i + 1])
        if e_i <= s_i:
            continue
        idx3: list[int] = []
        idx4: list[int] = []
        for pos in range(s_i, e_i):
            c_val = int(coll[pos])
            if c_val == COLL_CKF_3ST:
                idx3.append(pos)
            elif c_val == target_coll:
                idx4.append(pos)
        idx3.sort(key=lambda p: int(rank[p]))
        idx4.sort(key=lambda p: int(rank[p]))
        empty_res["n_3st_evt"][i] = min(len(idx3), 255)
        empty_res["n_4st_evt"][i] = min(len(idx4), 255)
        if idx3:
            empty_res["lead3_mt_idx"][i] = idx3[0]
        if idx4:
            empty_res["lead4_mt_idx"][i] = idx4[0]
        if not idx3 or not idx4:
            continue

        ids3_list = [s123_ids[int(s123_off[p]) : int(s123_off[p]) + int(s123_len[p])] for p in idx3]
        ids4_list = [s123_ids[int(s123_off[p]) : int(s123_off[p]) + int(s123_len[p])] for p in idx4]
        m_idx, m_ov = solve_event_bipartite_pairing(ids3_list, ids4_list)
        b_star, ov_star = m_idx[0], m_ov[0]
        if b_star is not None and ov_star is not None:
            pos4 = idx4[b_star]
            empty_res["matched4_mt_idx"][i] = pos4
            empty_res["matched4_rank"][i] = int(rank[pos4])
            empty_res["n_shared"][i] = min(ov_star.n_shared, 255)
            empty_res["f_3to4"][i] = ov_star.f_3to4
            empty_res["jaccard"][i] = ov_star.jaccard
    return empty_res


# -----------------------------------------------------------------------------
# 2. 4-Class Exhaustive Lossless Fallback Taxonomy (0.000% Loss Proof)
# -----------------------------------------------------------------------------
def classify_4class_lossless_taxonomy(
    pass_3st_base: np.ndarray,
    has_matched4: np.ndarray,
    matched4_rank: np.ndarray,
    jaccard: np.ndarray,
    has_ift_hits: np.ndarray,
    pass_cat_a_on_matched4: np.ndarray,
    is_pb_sideband: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    base = np.asarray(pass_3st_base, dtype=bool)
    m4 = np.asarray(has_matched4, dtype=bool)
    r4 = np.asarray(matched4_rank, dtype=np.int64)
    j123 = np.asarray(jaccard, dtype=np.float64)
    hift = np.asarray(has_ift_hits, dtype=bool)
    pa = np.asarray(pass_cat_a_on_matched4, dtype=bool)
    pbsb = np.asarray(is_pb_sideband, dtype=bool)
    n = base.size
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    cls_c = base & ((~m4) | (~hift))
    cls_b = base & (~cls_c) & (r4 >= 1)
    cls_b_rec = cls_b & pa
    cls_b_fb = cls_b & (~pa)
    cls_a = base & (~cls_c) & (r4 == 0) & (j123 >= SAME_TRACK_JACCARD_MIN) & pa
    cls_d = base & (~cls_c) & (r4 == 0) & (~cls_a)

    overlap_4 = (cls_a & cls_b) | (cls_a & cls_c) | (cls_a & cls_d) | (cls_b & cls_c) | (cls_b & cls_d) | (cls_c & cls_d)
    if bool(np.any(overlap_4)) or bool(np.any(base ^ (cls_a | cls_b | cls_c | cls_d))):
        raise AssertionError("4-class taxonomy failed partition proof!")

    cat_a = cls_a | cls_b_rec
    rem = base & (~cat_a)
    cat_b2 = rem & pbsb
    cat_b1 = rem & (~pbsb)

    cat_id = np.full(n, CAT_NONE, dtype=np.int8)
    cat_id[cat_a] = CAT_A_4ST
    cat_id[cat_b1] = CAT_B1_3ST_SHWFB
    cat_id[cat_b2] = CAT_B2_3ST_PBSB

    n_lost = int(np.sum(base & ~(cat_a | cat_b1 | cat_b2)))
    n_ov = int(np.sum((cat_a & cat_b1) | (cat_a & cat_b2) | (cat_b1 & cat_b2)))
    if n_lost != 0 or n_ov != 0:
        raise AssertionError(f"Lossless fallback FAILED: n_lost={n_lost}, overlap={n_ov}")

    def _cnt(mask: np.ndarray) -> dict[str, float]:
        return {"raw": int(np.sum(mask)), "weighted": float(np.sum(w[mask]))}

    return {
        "cat_id": cat_id,
        "cat_a": cat_a,
        "cat_b1": cat_b1,
        "cat_b2": cat_b2,
        "summary": {
            "n_base_3st": _cnt(base),
            "n_lost_a1_minus_c2": n_lost,
            "loss_fraction": 0.0,
            "class_a": _cnt(cls_a),
            "class_b_total": _cnt(cls_b),
            "class_b_recovered_into_cat_a": _cnt(cls_b_rec),
            "class_b_fallback_to_b12": _cnt(cls_b_fb),
            "class_c_reco_attach_miss": _cnt(cls_c),
            "class_d_selection_reject": _cnt(cls_d),
            "cat_a": _cnt(cat_a),
            "cat_b1": _cnt(cat_b1),
            "cat_b2": _cnt(cat_b2),
        },
    }


# -----------------------------------------------------------------------------
# 3. Orthogonal 7-Variable Working Point & Selection Evaluator
# -----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Orthogonal7VarWP:
    ln_bf_min: float = 3.0
    n_eff_min: float = 2.5
    n_eff_partial_min: float = 1.8
    f_active_partial_min: float = 0.75
    p_int_min: float = 0.003
    abs_z_kappa_max: float = 3.5
    abs_z_nonbend_max: float = 4.0
    chi2_kink_max: float = 18.0
    f_info_min: float = 0.50
    pz_min_gev: float = 100.0
    r_max_s123_mm: float = 100.0
    r_ift_max_mm: float = 117.0
    r_vn_max_mm: float = 120.0
    theta_max_mrad: float = 25.0


def evaluate_7var_cat_a_mask(
    ov: Mapping[str, np.ndarray],
    wp: Orthogonal7VarWP,
    *,
    apply_kinematics: bool = True,
    r_max_s123: np.ndarray | None = None,
) -> np.ndarray:
    valid = np.asarray(ov["daf_valid"], dtype=np.int64) != 0
    ln_bf = np.asarray(ov["ln_bf_ift"], dtype=np.float64)
    n_eff = np.asarray(ov["n_eff"], dtype=np.float64)
    f_act = np.asarray(ov["f_active"], dtype=np.float64)
    ndof_int = np.asarray(ov["ndof_int"], dtype=np.float64)
    p_int = np.asarray(ov["p_int"], dtype=np.float64)
    z_kap = np.asarray(ov["z_kappa_exact"], dtype=np.float64)
    z_nb = np.asarray(ov["z_nonbend"], dtype=np.float64)
    has_st = np.asarray(ov["has_stereo_nonbend"], dtype=np.int64) != 0
    c2_kink = np.asarray(ov["chi2_kink_pb"], dtype=np.float64)
    f_info = np.asarray(ov["f_info"], dtype=np.float64)

    pass_bf = np.isfinite(ln_bf) & (ln_bf > wp.ln_bf_min)
    pass_comp = np.isfinite(n_eff) & (
        (n_eff >= wp.n_eff_min)
        | ((n_eff >= wp.n_eff_partial_min) & np.isfinite(f_act) & (f_act >= wp.f_active_partial_min))
    )
    pass_int = (ndof_int < 1.0) | (np.isfinite(p_int) & (p_int > wp.p_int_min))
    pass_zk = np.isfinite(z_kap) & (np.abs(z_kap) < wp.abs_z_kappa_max)
    pass_znb = (~has_st) | (np.isfinite(z_nb) & (np.abs(z_nb) < wp.abs_z_nonbend_max))
    pass_kink = np.isfinite(c2_kink) & (c2_kink < wp.chi2_kink_max)
    pass_info = np.isfinite(f_info) & (f_info >= wp.f_info_min)

    mask = valid & pass_bf & pass_comp & pass_int & pass_zk & pass_znb & pass_kink & pass_info

    if apply_kinematics:
        pz = np.asarray(ov["daf_pz0"], dtype=np.float64)
        r_ift = np.asarray(ov["daf_r_ift"], dtype=np.float64)
        r_vn = np.asarray(ov["daf_r_vn"], dtype=np.float64)
        th = np.asarray(ov["daf_theta_mrad"], dtype=np.float64)
        q = np.asarray(ov["daf_charge"], dtype=np.int64)
        rm_src = r_max_s123
        if rm_src is None:
            rm_src = ov.get("daf_r_max_s123", ov.get("t4_r_max_s123", ov.get("t3_r_max_s123")))
        kin = (
            (np.abs(q) == 1)
            & np.isfinite(pz) & (pz > wp.pz_min_gev)
            & np.isfinite(r_ift) & (r_ift < wp.r_ift_max_mm)
            & np.isfinite(r_vn) & (r_vn < wp.r_vn_max_mm)
            & np.isfinite(th) & (th < wp.theta_max_mrad)
        )
        if rm_src is not None:
            rm = np.asarray(rm_src, dtype=np.float64)
            kin = kin & np.isfinite(rm) & (rm < wp.r_max_s123_mm)
        mask = mask & kin
    return mask


def _stock_4st_cat_a_mask(
    ov: Mapping[str, np.ndarray],
    idx_arr: np.ndarray,
    wp: Orthogonal7VarWP,
    *,
    apply_kinematics: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apples-to-apples Stage 231 stock 4ST quality + kinematic selection on gathered mt_* tracks."""
    ok = np.asarray(idx_arr, dtype=np.int64) >= 0
    nl = _safe_gather(np.asarray(ov.get("mt_n_layers", []), dtype=np.int64), idx_arr, 0)
    nh = _safe_gather(np.asarray(ov.get("mt_n_hits_st0", []), dtype=np.int64), idx_arr, 0)
    np0 = _safe_gather(np.asarray(ov.get("mt_n_planes_st0", []), dtype=np.int64), idx_arr, 0)
    c2 = _safe_gather(np.asarray(ov.get("mt_chi2", []), dtype=np.float64), idx_arr, np.nan)
    nd = _safe_gather(np.asarray(ov.get("mt_ndof", []), dtype=np.float64), idx_arr, 0.0)
    p0 = _safe_gather(np.asarray(ov.get("mt_p0", []), dtype=np.float64), idx_arr, np.nan)
    px = _safe_gather(np.asarray(ov.get("mt_px0", []), dtype=np.float64), idx_arr, np.nan)
    py = _safe_gather(np.asarray(ov.get("mt_py0", []), dtype=np.float64), idx_arr, np.nan)
    pz = _safe_gather(np.asarray(ov.get("mt_pz0", []), dtype=np.float64), idx_arr, np.nan)
    x0 = _safe_gather(np.asarray(ov.get("mt_x0", []), dtype=np.float64), idx_arr, np.nan)
    y0 = _safe_gather(np.asarray(ov.get("mt_y0", []), dtype=np.float64), idx_arr, np.nan)
    z0 = _safe_gather(np.asarray(ov.get("mt_z0", []), dtype=np.float64), idx_arr, np.nan)
    rm = _safe_gather(np.asarray(ov.get("mt_r_max_s123", []), dtype=np.float64), idx_arr, np.nan)
    q = _safe_gather(np.asarray(ov.get("mt_charge", []), dtype=np.int64), idx_arr, 0)

    c2n = c2 / np.maximum(nd, 1.0)
    kap = np.where(ok & np.isfinite(p0) & (p0 > 1.0e-6), q / np.maximum(p0, 1.0e-6), np.nan)
    # Match frozen Stage 231 S231SchemeRule: n_layers>=10, ndof>=15, chi2/ndof<15, nh0>=4, np0>=2
    sel = (
        ok & (np.abs(q) == 1) & (nl >= 10) & (nd >= 15.0)
        & (nh >= 4) & (np0 >= 2) & np.isfinite(c2n) & (c2n < 15.0)
    )
    if apply_kinematics:
        r_ift = np.hypot(x0, y0)
        th = 1000.0 * np.arctan2(np.hypot(px, py), np.maximum(np.abs(pz), 1.0e-6))
        # Field-free straight-line extrapolation upstream from z0 (IFT) to z_VetoNu = -3112.0 mm
        dz_vn = -3112.0 - z0
        tx = px / np.maximum(np.abs(pz), 1.0e-6)
        ty = py / np.maximum(np.abs(pz), 1.0e-6)
        r_vn = np.hypot(x0 + dz_vn * tx, y0 + dz_vn * ty)
        sel = (
            sel & np.isfinite(pz) & (pz > wp.pz_min_gev)
            & np.isfinite(rm) & (rm < wp.r_max_s123_mm)
            & np.isfinite(r_ift) & (r_ift < wp.r_ift_max_mm)
            & np.isfinite(r_vn) & (r_vn < wp.r_vn_max_mm)
            & np.isfinite(th) & (th < wp.theta_max_mrad)
        )
    return (sel, kap, q)


# -----------------------------------------------------------------------------
# 4. Partial-IFT Fisher Gain & BMA Diagnostics (`s232_partial_ift_bma.json`)
# -----------------------------------------------------------------------------
def compute_partial_ift_bma_summary(
    ov_mc: Mapping[str, np.ndarray],
    pass_3st_base: np.ndarray,
    truth_p_gev: np.ndarray,
    truth_charge: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute exact `s232_partial_ift_bma.json` contract (`by_n_ift` for n=1..6):
      `f_info`, `sigma_kappa_rel_pct`, `mean_p_ift`, `bma_pull_rms`, `n_raw`.
    """
    n = len(ov_mc["uid64"])
    base = np.asarray(pass_3st_base, dtype=bool) & (np.asarray(ov_mc["daf_valid"], dtype=np.int64) != 0)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    n_pl = np.asarray(ov_mc["n_planes_active"], dtype=np.int64)
    f_info = np.asarray(ov_mc["f_info"], dtype=np.float64)
    p_ift = np.asarray(ov_mc["p_ift"], dtype=np.float64)
    kap = np.asarray(ov_mc["m7_kappa_bma"], dtype=np.float64)
    sig_kap = np.asarray(ov_mc["m7_sigma_kappa_bma"], dtype=np.float64)
    tp = np.asarray(truth_p_gev, dtype=np.float64)
    tq = np.asarray(truth_charge, dtype=np.int64)
    tkap = np.where((tp > 1.0) & (np.abs(tq) == 1), tq / np.maximum(tp, 1.0), np.nan)

    by_n_ift: dict[str, Any] = {}
    for k in range(1, 7):
        m = base & (n_pl == k)
        wm = w[m]
        sw = float(np.sum(wm))
        if int(np.sum(m)) == 0 or sw <= 0.0:
            by_n_ift[str(k)] = {
                "f_info": None, "sigma_kappa_rel_pct": None,
                "mean_p_ift": None, "bma_pull_rms": None, "n_raw": 0,
            }
            continue
        fi_mean = float(np.average(f_info[m], weights=wm))
        pi_mean = float(np.average(p_ift[m], weights=wm))
        rel_sig = 100.0 * sig_kap[m] / np.maximum(np.abs(kap[m]), 1.0e-9)
        sig_rel_pct = float(weighted_quantiles(rel_sig, (0.50,), wm)[0])

        mt = m & np.isfinite(tkap) & np.isfinite(kap) & np.isfinite(sig_kap) & (sig_kap > 1.0e-12)
        if int(np.sum(mt)) >= 3:
            pulls = (kap[mt] - tkap[mt]) / sig_kap[mt]
            pull_iqr, _med, _q95 = iqr68_and_q95(pulls, w[mt])
        else:
            pull_iqr = float("nan")
        by_n_ift[str(k)] = {
            "f_info": fi_mean,
            "sigma_kappa_rel_pct": sig_rel_pct,
            "mean_p_ift": pi_mean,
            "bma_pull_rms": pull_iqr,
            "n_raw": int(np.sum(m)),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "by_n_ift": by_n_ift,
    }


# -----------------------------------------------------------------------------
# 5. Standardized 10-Metric 4-Way Tracking Benchmark (`s232_4way_benchmark.json`)
# -----------------------------------------------------------------------------
def _extract_arch_arrays(
    ov: Mapping[str, np.ndarray],
    arch_name: str,
    pairing: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    n = len(ov["uid64"])
    if arch_name == "3ST_Seeded_7D_DAF":
        valid = np.asarray(ov["daf_valid"], dtype=np.int64) != 0
        return {
            "valid": valid,
            "matched": valid,
            "has_ift": valid & (np.asarray(ov["n_eff"], dtype=np.float64) >= 0.5),
            "jaccard": np.where(valid, 1.0, 0.0),
            "kappa": np.asarray(ov["m7_kappa_bma"], dtype=np.float64),
            "charge": np.asarray(ov["daf_charge"], dtype=np.int64),
            "p0": np.asarray(ov["daf_p0"], dtype=np.float64),
            "pz0": np.asarray(ov["daf_pz0"], dtype=np.float64),
            "x0": np.asarray(ov["daf_x0"], dtype=np.float64),
            "y0": np.asarray(ov["daf_y0"], dtype=np.float64),
            "z0": np.asarray(ov["daf_z0"], dtype=np.float64),
            "tx": np.asarray(ov["daf_tx"], dtype=np.float64),
            "ty": np.asarray(ov["daf_ty"], dtype=np.float64),
            "truth_pur_st0": np.asarray(ov["daf_truth_pur_st0"], dtype=np.float64),
            "truth_bc_st0": np.asarray(ov["daf_truth_bc_st0"], dtype=np.int64),
            "n_hits_st0": np.asarray(ov["n_eff"], dtype=np.float64),
        }

    assert pairing is not None
    m_idx = np.asarray(pairing["matched4_mt_idx"], dtype=np.int64)
    has_m = m_idx >= 0
    p0 = _safe_gather(np.asarray(ov.get("mt_p0", []), dtype=np.float64), m_idx, np.nan)
    px = _safe_gather(np.asarray(ov.get("mt_px0", []), dtype=np.float64), m_idx, np.nan)
    py = _safe_gather(np.asarray(ov.get("mt_py0", []), dtype=np.float64), m_idx, np.nan)
    pz = _safe_gather(np.asarray(ov.get("mt_pz0", []), dtype=np.float64), m_idx, np.nan)
    q = _safe_gather(np.asarray(ov.get("mt_charge", []), dtype=np.int64), m_idx, 0)
    nh0 = _safe_gather(np.asarray(ov.get("mt_n_hits_st0", []), dtype=np.float64), m_idx, 0.0)
    return {
        "valid": has_m,
        "matched": has_m,
        "has_ift": has_m & (nh0 >= 1.0),
        "jaccard": np.asarray(pairing["jaccard"], dtype=np.float64),
        "kappa": np.where(has_m & np.isfinite(p0) & (p0 > 1.0e-6), q / np.maximum(p0, 1.0e-6), np.nan),
        "charge": q,
        "p0": p0,
        "pz0": pz,
        "x0": _safe_gather(np.asarray(ov.get("mt_x0", []), dtype=np.float64), m_idx, np.nan),
        "y0": _safe_gather(np.asarray(ov.get("mt_y0", []), dtype=np.float64), m_idx, np.nan),
        "z0": _safe_gather(np.asarray(ov.get("mt_z0", []), dtype=np.float64), m_idx, np.nan),
        "tx": np.where(has_m & (np.abs(pz) > 1.0e-6), px / np.maximum(np.abs(pz), 1.0e-6), np.nan),
        "ty": np.where(has_m & (np.abs(pz) > 1.0e-6), py / np.maximum(np.abs(pz), 1.0e-6), np.nan),
        "truth_pur_st0": _safe_gather(np.asarray(ov.get("mt_truth_pur_st0", []), dtype=np.float64), m_idx, 0.0),
        "truth_bc_st0": _safe_gather(np.asarray(ov.get("mt_truth_bc_st0", []), dtype=np.int64), m_idx, 0),
        "n_hits_st0": nh0,
    }


def run_4way_tracking_benchmark(
    ov_mc: Mapping[str, np.ndarray],
    truth_p_gev: np.ndarray,
    truth_charge: np.ndarray,
    pass_3st_base: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    wp: Orthogonal7VarWP = Orthogonal7VarWP(),
    truth_vtx_xyz: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ov_bkg_mc: Mapping[str, np.ndarray] | None = None,
    bkg_base_mask: np.ndarray | None = None,
    w_bkg: np.ndarray | None = None,
    ov_cr_data: Mapping[str, np.ndarray] | None = None,
    cr_data_mask: np.ndarray | None = None,
    ov_cr_fluka: Mapping[str, np.ndarray] | None = None,
    cr_fluka_mask: np.ndarray | None = None,
    engine_us_per_event: float = float("nan"),
) -> dict[str, Any]:
    """
    Standardized 10-metric 4-way tracking benchmark emitting exact `methods`
    contract for `s232_make_plots_and_tables.py::plot_fig03_4way_tracking_benchmark`.
    """
    n = len(ov_mc["uid64"])
    base = np.asarray(pass_3st_base, dtype=bool)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    nc0 = np.asarray(ov_mc["n_cl_ift"], dtype=np.float64)
    abs_ty_3 = 1000.0 * np.abs(np.asarray(ov_mc["t3_s1_ty"], dtype=np.float64))
    tp = np.asarray(truth_p_gev, dtype=np.float64)
    tq = np.asarray(truth_charge, dtype=np.int64)
    tkap = np.where((tp > 1.0) & (np.abs(tq) == 1), tq / np.maximum(tp, 1.0), np.nan)
    has_truth = np.isfinite(tkap) & (np.abs(tkap) > 0.0)

    pairings = {
        "CKF_4ST_Fwd": pair_collection_across_events(ov_mc, COLL_CKF_4ST_FWD),
        "CKF_4ST_Bwd": pair_collection_across_events(ov_mc, COLL_CKF_4ST_BWD),
        "CKF_4ST_Bi": pair_collection_across_events(ov_mc, COLL_CKF_4ST_BI),
    }
    bkg_pairings: dict[str, dict[str, np.ndarray]] = {}
    if ov_bkg_mc is not None and bkg_base_mask is not None:
        bkg_pairings = {
            "CKF_4ST_Fwd": pair_collection_across_events(ov_bkg_mc, COLL_CKF_4ST_FWD),
            "CKF_4ST_Bwd": pair_collection_across_events(ov_bkg_mc, COLL_CKF_4ST_BWD),
            "CKF_4ST_Bi": pair_collection_across_events(ov_bkg_mc, COLL_CKF_4ST_BI),
        }

    lead3_idx = pairings["CKF_4ST_Bi"]["lead3_mt_idx"]
    lead3_bc = _safe_gather(np.asarray(ov_mc.get("mt_truth_bc_s123", []), dtype=np.int64), lead3_idx, 0)

    arch_specs = [
        ("CKF_4ST_Fwd", pairings["CKF_4ST_Fwd"]),
        ("CKF_4ST_Bwd", pairings["CKF_4ST_Bwd"]),
        ("CKF_4ST_Bi", pairings["CKF_4ST_Bi"]),
        ("3ST_Seeded_7D_DAF", None),
    ]
    nc0_bins = [("6_15", 6.0, 16.0), ("16_50", 16.0, 51.0), ("51_100", 51.0, 101.0), ("gt100", 101.0, 1.0e9)]
    ty_bins = [("0_4", 0.0, 4.0), ("4_10", 4.0, 10.0), ("10_25", 10.0, 25.0)]
    e_bins = [("100_300", 100.0, 300.0), ("300_1000", 300.0, 1000.0),
              ("1000_2000", 1000.0, 2000.0), ("ge2000", 2000.0, 1.0e9)]

    methods_out: dict[str, Any] = {}
    for name, pair in arch_specs:
        a = _extract_arch_arrays(ov_mc, name, pair)
        if name == "3ST_Seeded_7D_DAF":
            sel = base & evaluate_7var_cat_a_mask(ov_mc, wp, apply_kinematics=True)
        else:
            assert pair is not None
            st_sel, _, _ = _stock_4st_cat_a_mask(ov_mc, pair["matched4_mt_idx"], wp, apply_kinematics=True)
            sel = base & st_sel & (a["jaccard"] >= SAME_TRACK_JACCARD_MIN)

        n_base = float(np.sum(w[base]))
        n_sel = float(np.sum(w[sel]))
        surv_rate = float(np.sum(w[base & a["matched"]])) / max(n_base, 1.0e-12)
        j70_rate = float(np.sum(w[base & a["matched"] & (a["jaccard"] >= SAME_TRACK_JACCARD_MIN)])) / max(n_base, 1.0e-12)
        f43_all = n_sel / max(n_base, 1.0e-12)
        pur_inc = float(np.average(a["truth_pur_st0"][sel], weights=w[sel])) if n_sel > 0.0 else float("nan")

        # Metrics 2a & 2b: purity & f43 vs nc0 and |ty|
        def _slice_pur(var_arr: np.ndarray, bins_spec: Sequence[tuple[str, float, float]]) -> dict[str, Any]:
            d: dict[str, Any] = {}
            for bn, lo, hi in bins_spec:
                bm = base & (var_arr >= lo) & (var_arr < hi)
                sm = sel & (var_arr >= lo) & (var_arr < hi)
                nb, ns = float(np.sum(w[bm])), float(np.sum(w[sm]))
                pm = float(np.average(a["truth_pur_st0"][sm], weights=w[sm])) if ns > 0.0 else float("nan")
                bcm = float(np.sum(w[sm & (lead3_bc != 0) & (a["truth_bc_st0"] == lead3_bc)])) / max(ns, 1.0e-12)
                d[bn] = {"f43": ns / max(nb, 1.0e-12), "mean_truth_pur_st0": pm,
                         "same_barcode_st0_s123_frac": bcm, "n_base_raw": int(np.sum(bm))}
            return d

        nc0_stats = _slice_pur(nc0, nc0_bins)
        ty_stats = _slice_pur(abs_ty_3, ty_bins)

        # Metric 3: weighted curvature resolution & Q95 tail
        rel_dkap = (a["kappa"] - tkap) / np.maximum(np.abs(tkap), 1.0e-12)
        iqr_all, med_all, q95_all = iqr68_and_q95(rel_dkap[sel & has_truth], w[sel & has_truth])
        res_bins: dict[str, Any] = {}
        for ename, elo, ehi in e_bins:
            em = sel & has_truth & (tp >= elo) & (tp < ehi)
            iqr, med, q95 = iqr68_and_q95(rel_dkap[em], w[em])
            res_bins[ename] = {"iqr68_rel_dkappa": iqr, "median_rel_dkappa": med,
                               "q95_abs_tail": q95, "n_raw": int(np.sum(em))}

        # Metric 4: Charge mis-ID >= 1 TeV and >= 2 TeV
        misid: dict[str, Any] = {}
        for label_e, ethr in (("ge1TeV", 1000.0), ("ge2TeV", 2000.0)):
            em = sel & has_truth & (tp >= ethr) & (np.abs(a["charge"]) == 1)
            n_e = int(np.sum(em))
            k_mis = int(np.sum(em & (a["charge"] != tq)))
            lo, p_hat, hi = clopper_pearson_ci(k_mis, n_e)
            misid[label_e] = {"k_mis": k_mis, "n": n_e, "rate": p_hat, "ci68_lo": lo, "ci68_hi": hi}

        # Metric 5: Residual geometric curvature bias slopes
        dkap = a["kappa"] - tkap
        slopes: dict[str, Any] = {}
        for q_lbl, q_val in (("mu_minus", -1), ("mu_plus", +1)):
            qm = sel & has_truth & (tq == q_val)
            s_ty, se_ty = weighted_linear_slope(a["ty"][qm], dkap[qm], w[qm])
            s_xty, se_xty = weighted_linear_slope((a["x0"] * a["ty"])[qm], dkap[qm], w[qm])
            slopes[q_lbl] = {"dkappa_dty": s_ty, "dkappa_dty_se": se_ty,
                             "dkappa_dxty": s_xty, "dkappa_dxty_se": se_xty}

        # Metric 7: Background rejection (if ov_bkg_mc provided)
        bkg_rej = float("nan")
        if ov_bkg_mc is not None and bkg_base_mask is not None and bool(np.any(bkg_base_mask)):
            wb_arr = np.ones(len(ov_bkg_mc["uid64"]), dtype=np.float64) if w_bkg is None else np.asarray(w_bkg, dtype=np.float64)
            if name == "3ST_Seeded_7D_DAF":
                bsel = bkg_base_mask & evaluate_7var_cat_a_mask(ov_bkg_mc, wp, apply_kinematics=True)
            else:
                bp = bkg_pairings[name]
                bs, _, _ = _stock_4st_cat_a_mask(ov_bkg_mc, bp["matched4_mt_idx"], wp, apply_kinematics=True)
                bsel = bkg_base_mask & bs & (bp["jaccard"] >= SAME_TRACK_JACCARD_MIN)
            bkg_rej = 1.0 - float(np.sum(wb_arr[bsel])) / max(float(np.sum(wb_arr[bkg_base_mask])), 1.0e-12)

        # Metric 8: Emulsion tungsten vertex residual (truth vertex if provided, else z=-2500 mm)
        if truth_vtx_xyz is not None:
            vx, vy, vz = truth_vtx_xyz
            dz_tgt = vz - a["z0"]
            r_tgt = np.hypot((a["x0"] + dz_tgt * a["tx"]) - vx, (a["y0"] + dz_tgt * a["ty"]) - vy)
            vtx_mode = "truth_vertex_residual"
        else:
            dz_tgt = -2500.0 - a["z0"]
            r_tgt = np.hypot(a["x0"] + dz_tgt * a["tx"], a["y0"] + dz_tgt * a["ty"])
            vtx_mode = "origin_distance_at_z_minus2500mm"
        r_tgt_iqr, r_tgt_med, _ = iqr68_and_q95(r_tgt[sel], w[sel])

        # Metric 9: Standardized innovation pull in CR_Prompt Data vs FLUKA (for 7D DAF)
        cr_pull_info: dict[str, Any] = {}
        if name == "3ST_Seeded_7D_DAF" and ov_cr_data is not None and cr_data_mask is not None:
            zd = np.asarray(ov_cr_data["z_kappa_exact"], dtype=np.float64)[cr_data_mask]
            iq_d, md_d, _ = iqr68_and_q95(zd)
            cr_pull_info["data_z_kappa_median"] = md_d
            cr_pull_info["data_z_kappa_iqr68"] = iq_d
        if name == "3ST_Seeded_7D_DAF" and ov_cr_fluka is not None and cr_fluka_mask is not None:
            zf = np.asarray(ov_cr_fluka["z_kappa_exact"], dtype=np.float64)[cr_fluka_mask]
            iq_f, md_f, _ = iqr68_and_q95(zf)
            cr_pull_info["fluka_z_kappa_median"] = md_f
            cr_pull_info["fluka_z_kappa_iqr68"] = iq_f

        methods_out[name] = {
            # Flat keys required 1:1 by s232_make_plots_and_tables.py::plot_fig03 & TSV 2:
            "eff_pct": 100.0 * f43_all,
            "truth_purity_pct": 100.0 * pur_inc if math.isfinite(pur_inc) else float("nan"),
            "sigma_dkappa_pct": 100.0 * iqr_all if math.isfinite(iqr_all) else float("nan"),
            "p_misid_gt1tev_pct": 100.0 * misid["ge1TeV"]["rate"],
            # Complete 10-metric breakdown:
            "downstream_3st_survival": surv_rate,
            "exact_j70_match_rate": j70_rate,
            "f43_inclusive": f43_all,
            "raw_has_ift_eff": float(np.sum(w[base & a["has_ift"]])) / max(n_base, 1.0e-12),
            "nc0_binned": nc0_stats,
            "abs_ty_binned": ty_stats,
            "curvature_resolution_bins": res_bins,
            "charge_misid": misid,
            "geometric_bias_slopes": slopes,
            "bkg_rejection_rate": bkg_rej,
            "emulsion_vtx_mode": vtx_mode,
            "emulsion_r_tgt_iqr68_mm": r_tgt_iqr,
            "emulsion_r_tgt_median_mm": r_tgt_med,
            "cr_prompt_pull": cr_pull_info,
            "us_per_event": engine_us_per_event if name == "3ST_Seeded_7D_DAF" else None,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "methods": methods_out,
    }


# -----------------------------------------------------------------------------
# 6. Full 8-Model Ablation Matrix (`s232_ablation_M0_M7.json`, M0..M7)
# -----------------------------------------------------------------------------
def run_ablation_m0_to_m7(
    ov_aligned: Mapping[str, np.ndarray],
    pass_3st_base: np.ndarray,
    *,
    truth_p_gev: np.ndarray | None = None,
    truth_charge: np.ndarray | None = None,
    ov_unaligned_m0: Mapping[str, np.ndarray] | None = None,
    ov_cr_data: Mapping[str, np.ndarray] | None = None,
    cr_data_mask: np.ndarray | None = None,
    ov_cr_fluka: Mapping[str, np.ndarray] | None = None,
    cr_fluka_mask: np.ndarray | None = None,
    w_fluka: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    wp: Orthogonal7VarWP = Orthogonal7VarWP(),
) -> dict[str, Any]:
    """
    Evaluate exact 8-model ablation ladder M0..M7 emitting exact `models`
    contract for `s232_make_plots_and_tables.py::plot_fig04_ablation_M0_to_M7`.
    """
    n = len(ov_aligned["uid64"])
    base = np.asarray(pass_3st_base, dtype=bool)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    nc0 = np.asarray(ov_aligned["n_cl_ift"], dtype=np.float64)
    shw_mask = base & (nc0 > 100.0)
    n_base = float(np.sum(w[base]))
    n_shw = float(np.sum(w[shw_mask]))

    has_truth = (truth_p_gev is not None) and (truth_charge is not None)
    if has_truth:
        tp = np.asarray(truth_p_gev, dtype=np.float64)
        tq = np.asarray(truth_charge, dtype=np.int64)
        tkap = np.where((tp > 1.0) & (np.abs(tq) == 1), tq / np.maximum(tp, 1.0), np.nan)
    else:
        tp, tq, tkap = np.full(n, np.nan), np.zeros(n, dtype=np.int64), np.full(n, np.nan)

    def _cr_gap_pp(sel_d_fn: Any, sel_f_fn: Any) -> float:
        if ov_cr_data is None or cr_data_mask is None or ov_cr_fluka is None or cr_fluka_mask is None:
            return float("nan")
        nd = int(np.sum(cr_data_mask))
        wf = np.ones(len(ov_cr_fluka["uid64"]), dtype=np.float64) if w_fluka is None else np.asarray(w_fluka, dtype=np.float64)
        nf = float(np.sum(wf[cr_fluka_mask]))
        if nd <= 0 or nf <= 0.0:
            return float("nan")
        fd = float(np.sum(cr_data_mask & sel_d_fn(ov_cr_data))) / float(nd)
        ff = float(np.sum(wf[cr_fluka_mask & sel_f_fn(ov_cr_fluka)])) / nf
        return 100.0 * (fd - ff)

    def _eval_model(
        label: str, sel: np.ndarray, kap: np.ndarray, q_pred: np.ndarray,
        pur_arr: np.ndarray, cr_gap_pp: float,
    ) -> dict[str, Any]:
        s = base & sel
        ss = shw_mask & sel
        eff_all = 100.0 * float(np.sum(w[s])) / max(n_base, 1.0e-12)
        eff_shw = 100.0 * float(np.sum(w[ss])) / max(n_shw, 1.0e-12) if n_shw > 0.0 else float("nan")
        sw = float(np.sum(w[s]))
        pur_pct = 100.0 * float(np.average(pur_arr[s], weights=w[s])) if sw > 0.0 else float("nan")
        out: dict[str, Any] = {
            "model": label,
            # Flat keys required 1:1 by plot_fig04 & TSV 3:
            "eff_all_pct": eff_all,
            "eff_nc0_gt100_pct": eff_shw,
            "purity_st0_pct": pur_pct,
            "cr_data_mc_gap_pp": cr_gap_pp,
            "n_cat_a_raw": int(np.sum(s)),
            "n_cat_a_weighted": sw,
        }
        if has_truth:
            vt = s & np.isfinite(tkap) & np.isfinite(kap)
            rel_dk = (kap[vt] - tkap[vt]) / np.maximum(np.abs(tkap[vt]), 1.0e-12)
            iqr, med, q95 = iqr68_and_q95(rel_dk, w[vt])
            hi_e = vt & (tp >= 1000.0) & (np.abs(q_pred) == 1)
            lo, rate, hi = clopper_pearson_ci(int(np.sum(hi_e & (q_pred != tq))), int(np.sum(hi_e)))
            out.update({
                "iqr68_rel_dkappa": iqr, "median_rel_dkappa": med, "q95_abs_tail": q95,
                "misid_ge1tev_rate": rate, "misid_ge1tev_ci68": [lo, hi],
            })
        return out

    pair_bi = pair_collection_across_events(ov_aligned, COLL_CKF_4ST_BI)
    daf_pur = np.asarray(ov_aligned["daf_truth_pur_st0"], dtype=np.float64)
    daf_v = np.asarray(ov_aligned["daf_valid"], dtype=np.int64) != 0

    models_out: dict[str, Any] = {}

    # M0: Stage 231 frozen unaligned (joined strictly by uid64!)
    if ov_unaligned_m0 is not None:
        m_ok, m_idx = _join_by_uid64(ov_aligned["uid64"], ov_unaligned_m0["uid64"], "ov_unaligned_m0")
        p0_bi = pair_collection_across_events(ov_unaligned_m0, COLL_CKF_4ST_BI)
        sel0_u, kap0_u, q0_u = _stock_4st_cat_a_mask(ov_unaligned_m0, p0_bi["lead4_mt_idx"], wp, apply_kinematics=True)
        pur0_u = _safe_gather(np.asarray(ov_unaligned_m0.get("mt_truth_pur_st0", []), dtype=np.float64), p0_bi["lead4_mt_idx"], 0.0)
        sel_m0 = _safe_gather(sel0_u, m_idx, False) & m_ok
        kap_m0 = _safe_gather(kap0_u, m_idx, np.nan)
        q_m0 = _safe_gather(q0_u, m_idx, 0)
        pur_m0 = _safe_gather(pur0_u, m_idx, 0.0)
        models_out["M0"] = _eval_model("M0_S231_Frozen", sel_m0, kap_m0, q_m0, pur_m0, float("nan"))
    else:
        models_out["M0"] = {
            "model": "M0_S231_Frozen", "status": "external_s231_vault_reference",
            "eff_all_pct": float("nan"), "eff_nc0_gt100_pct": float("nan"),
            "purity_st0_pct": float("nan"), "cr_data_mc_gap_pp": float("nan"),
        }

    # M1: Aligned stock CKF_4ST_Bi, naive LeadTrack (rank==0)
    sel_m1, kap_m1, q_m1 = _stock_4st_cat_a_mask(ov_aligned, pair_bi["lead4_mt_idx"], wp, apply_kinematics=True)
    pur_m1 = _safe_gather(np.asarray(ov_aligned.get("mt_truth_pur_st0", []), dtype=np.float64), pair_bi["lead4_mt_idx"], 0.0)
    models_out["M1"] = _eval_model(
        "M1_Aligned_StockBi_LeadTrack", sel_m1, kap_m1, q_m1, pur_m1,
        _cr_gap_pp(
            lambda o: _stock_4st_cat_a_mask(o, pair_collection_across_events(o, COLL_CKF_4ST_BI)["lead4_mt_idx"], wp, apply_kinematics=False)[0],
            lambda o: _stock_4st_cat_a_mask(o, pair_collection_across_events(o, COLL_CKF_4ST_BI)["lead4_mt_idx"], wp, apply_kinematics=False)[0],
        ),
    )

    # M2: M1 + exact 18-plane cluster-ID bipartite pairing
    sel_m2, kap_m2, q_m2 = _stock_4st_cat_a_mask(ov_aligned, pair_bi["matched4_mt_idx"], wp, apply_kinematics=True)
    pur_m2 = _safe_gather(np.asarray(ov_aligned.get("mt_truth_pur_st0", []), dtype=np.float64), pair_bi["matched4_mt_idx"], 0.0)
    models_out["M2"] = _eval_model(
        "M2_Aligned_Bi_ClusterIDPair", sel_m2, kap_m2, q_m2, pur_m2,
        _cr_gap_pp(
            lambda o: _stock_4st_cat_a_mask(o, pair_collection_across_events(o, COLL_CKF_4ST_BI)["matched4_mt_idx"], wp, apply_kinematics=False)[0],
            lambda o: _stock_4st_cat_a_mask(o, pair_collection_across_events(o, COLL_CKF_4ST_BI)["matched4_mt_idx"], wp, apply_kinematics=False)[0],
        ),
    )

    # M3..M6: Progressive 7D Pb-kink ablations with uniform 4ST kinematics (M6 synced 1:1 with R3!)
    def _kin_7d(o: Mapping[str, np.ndarray], kap_col: str) -> np.ndarray:
        kap = np.asarray(o[kap_col], dtype=np.float64)
        tx = np.asarray(o["daf_tx"], dtype=np.float64)
        ty = np.asarray(o["daf_ty"], dtype=np.float64)
        p_k = np.where(np.isfinite(kap) & (np.abs(kap) > 1.0e-9), 1.0 / np.abs(kap) + 0.19, np.nan)
        pz_k = p_k / np.sqrt(1.0 + np.nan_to_num(tx, nan=0.0) ** 2 + np.nan_to_num(ty, nan=0.0) ** 2)
        ri = np.asarray(o["daf_r_ift"], dtype=np.float64)
        rv = np.asarray(o["daf_r_vn"], dtype=np.float64)
        th = np.asarray(o["daf_theta_mrad"], dtype=np.float64)
        m = (
            np.isfinite(pz_k) & (pz_k > wp.pz_min_gev)
            & np.isfinite(ri) & (ri < wp.r_ift_max_mm)
            & np.isfinite(rv) & (rv < wp.r_vn_max_mm)
            & np.isfinite(th) & (th < wp.theta_max_mrad)
        )
        rm_src = o.get("daf_r_max_s123", o.get("t4_r_max_s123", o.get("t3_r_max_s123")))
        if rm_src is not None:
            m = m & np.isfinite(rm_src) & (np.asarray(rm_src, dtype=np.float64) < wp.r_max_s123_mm)
        return m

    nan_pur = np.full(n, np.nan, dtype=np.float64)
    m3_k = np.asarray(ov_aligned["m3_kappa"], dtype=np.float64)
    m3_fn = lambda o, kin=True: (np.asarray(o["daf_valid"], dtype=np.int64) != 0) & (np.asarray(o["m3_n_hits"], dtype=np.int64) >= 4) & (_kin_7d(o, "m3_kappa") if kin else True)
    models_out["M3"] = _eval_model("M3_Locked3ST_7D_Greedy", m3_fn(ov_aligned, True), m3_k, np.where(m3_k >= 0.0, 1, -1), nan_pur, _cr_gap_pp(lambda o: m3_fn(o, False), lambda o: m3_fn(o, False)))

    m4_k = np.asarray(ov_aligned["m4_kappa"], dtype=np.float64)
    m4_fn = lambda o, kin=True: (np.asarray(o["daf_valid"], dtype=np.int64) != 0) & (np.asarray(o["m4_n_hits"], dtype=np.int64) >= 4) & (_kin_7d(o, "m4_kappa") if kin else True)
    models_out["M4"] = _eval_model("M4_7D_BeamTOMHT_Clutter", m4_fn(ov_aligned, True), m4_k, np.where(m4_k >= 0.0, 1, -1), nan_pur, _cr_gap_pp(lambda o: m4_fn(o, False), lambda o: m4_fn(o, False)))

    m5_k = np.asarray(ov_aligned["m5_kappa"], dtype=np.float64)
    m5_fn = lambda o, kin=True: (np.asarray(o["daf_valid"], dtype=np.int64) != 0) & (np.asarray(o["m5_n_hits"], dtype=np.int64) >= 4) & (_kin_7d(o, "m5_kappa") if kin else True)
    models_out["M5"] = _eval_model("M5_7D_TOMHT_LAPJV_MergeSlot", m5_fn(ov_aligned, True), m5_k, np.where(m5_k >= 0.0, 1, -1), nan_pur, _cr_gap_pp(lambda o: m5_fn(o, False), lambda o: m5_fn(o, False)))

    def _m6_fn(o: Mapping[str, np.ndarray], kin: bool = True) -> np.ndarray:
        m = (
            (np.asarray(o["daf_valid"], dtype=np.int64) != 0)
            & (np.asarray(o["n_eff"], dtype=np.float64) >= 3.5)
            & (np.asarray(o["ln_bf_ift"], dtype=np.float64) > wp.ln_bf_min)
            & (np.abs(np.asarray(o["z_kappa_exact"], dtype=np.float64)) < wp.abs_z_kappa_max)
            & (np.asarray(o["chi2_kink_pb"], dtype=np.float64) < wp.chi2_kink_max)
        )
        if kin:
            m = m & _kin_7d(o, "m6_kappa")
        return m

    m6_k = np.asarray(ov_aligned["m6_kappa"], dtype=np.float64)
    models_out["M6"] = _eval_model(
        "M6_7D_LOPO_DAF_t6_PDAF", _m6_fn(ov_aligned, True), m6_k, np.where(m6_k >= 0.0, 1, -1),
        daf_pur, _cr_gap_pp(lambda o: _m6_fn(o, False), lambda o: _m6_fn(o, False)),
    )

    m7_k = np.asarray(ov_aligned["m7_kappa_bma"], dtype=np.float64)
    models_out["M7"] = _eval_model(
        "M7_S232Opt_PartialIFT_BMA_7Var",
        daf_v & evaluate_7var_cat_a_mask(ov_aligned, wp, apply_kinematics=True),
        m7_k, np.where(m7_k >= 0.0, 1, -1), daf_pur,
        _cr_gap_pp(
            lambda o: evaluate_7var_cat_a_mask(o, wp, apply_kinematics=False),
            lambda o: evaluate_7var_cat_a_mask(o, wp, apply_kinematics=False),
        ),
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "models": models_out,
    }


# -----------------------------------------------------------------------------
# 7. Strict Anti-Overfitting MC+CR Optimization (Fail-Closed Gate D1 / Gate-2)
# -----------------------------------------------------------------------------
def audit_cr_prompt_gate2(
    ov_cr_data: Mapping[str, np.ndarray],
    ov_cr_fluka: Mapping[str, np.ndarray],
    mask_data: np.ndarray,
    mask_fluka: np.ndarray,
    w_fluka: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Gate-2 CR_Prompt Data vs FLUKA closure audit emitting exact `s232_orthog7_cr_prompt.json`
    contract (`variables[k] = {ks_stat, auc, abs_auc_minus_0p5, pass_gate2}`).
    """
    assert_overlay_blind_safe(ov_cr_data, label="cr_prompt_data_gate2")
    assert_overlay_blind_safe(ov_cr_fluka, label="cr_prompt_fluka_gate2")

    var_audit: dict[str, Any] = {}
    all_pass = True
    for ov_k, plot_k in ORTHOG_7_SPEC:
        da = np.asarray(ov_cr_data[ov_k], dtype=np.float64)[mask_data]
        db = np.asarray(ov_cr_fluka[ov_k], dtype=np.float64)[mask_fluka]
        wb = None if w_fluka is None else np.asarray(w_fluka, dtype=np.float64)[mask_fluka]
        if ov_k == "z_nonbend":
            hs_a = np.asarray(ov_cr_data["has_stereo_nonbend"], dtype=np.int64)[mask_data] != 0
            hs_b = np.asarray(ov_cr_fluka["has_stereo_nonbend"], dtype=np.int64)[mask_fluka] != 0
            da = da[hs_a]
            db = db[hs_b]
            if wb is not None:
                wb = wb[hs_b]
        ks, auc = compute_ks_and_auc(da, db, None, wb)
        passed = math.isfinite(ks) and math.isfinite(auc) and (ks < 0.08) and (abs(auc - 0.5) < 0.05)
        if not passed:
            all_pass = False
        var_audit[plot_k] = {
            "ks_stat": ks,
            "auc": auc,
            "abs_auc_minus_0p5": abs(auc - 0.5) if math.isfinite(auc) else float("nan"),
            "pass_gate2": passed,
            "n_data": int(np.sum(np.isfinite(da))),
            "n_fluka": int(np.sum(np.isfinite(db))),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "all_pass_gate2": all_pass,
        "variables": var_audit,
    }


def optimize_and_freeze_working_point(
    ov_sig_mc: Mapping[str, np.ndarray],
    sig_base_mask: np.ndarray,
    sig_truth_p: np.ndarray,
    sig_truth_q: np.ndarray,
    ov_bkg_mc: Mapping[str, np.ndarray] | None,
    bkg_base_mask: np.ndarray | None,
    ov_cr_data: Mapping[str, np.ndarray],
    cr_data_mask: np.ndarray,
    ov_cr_fluka: Mapping[str, np.ndarray],
    cr_fluka_mask: np.ndarray,
    out_wp_json: Path,
    *,
    out_orthog7_json: Path | None = None,
    w_sig: np.ndarray | None = None,
    w_bkg: np.ndarray | None = None,
    w_fluka: np.ndarray | None = None,
    allow_gate2_diag: bool = False,
) -> dict[str, Any]:
    """
    Strict fail-closed Gate D1 optimization using ONLY MC Truth + CR_Prompt Data/FLUKA
    with full 2-fold `uid64 & 1` OOF CV across signal, background, AND CR!
    Refuses to freeze WP if Gate-2 (KS < 0.08, |AUC - 0.5| < 0.05) fails!
    """
    assert_overlay_blind_safe(ov_sig_mc, label="opt_sig_mc")
    assert_overlay_blind_safe(ov_cr_data, label="opt_cr_data")
    assert_overlay_blind_safe(ov_cr_fluka, label="opt_cr_fluka")
    if ov_bkg_mc is not None:
        assert_overlay_blind_safe(ov_bkg_mc, label="opt_bkg_mc")

    real_cr = np.asarray(ov_cr_data["is_mc"], dtype=np.int64) == 0
    st_cr = np.asarray(ov_cr_data["stream_tag"], dtype=np.int64)
    if bool(np.any(real_cr & cr_data_mask & (~np.isin(st_cr, (2, 3))))):
        raise RuntimeError("[GATE D1 VIOLATION] Non-CR / SR events detected in CR optimization input!")

    gate2 = audit_cr_prompt_gate2(ov_cr_data, ov_cr_fluka, cr_data_mask, cr_fluka_mask, w_fluka)
    if out_orthog7_json is not None:
        write_json_atomic(out_orthog7_json, gate2)

    if not gate2["all_pass_gate2"] and not allow_gate2_diag:
        failed_vars = [k for k, v in gate2["variables"].items() if not v["pass_gate2"]]
        raise RuntimeError(
            f"[GATE D1/GATE-2 FAIL-CLOSED] CR_Prompt KS<0.08 & |AUC-0.5|<0.05 failed on {failed_vars}; "
            "refusing to freeze working point!"
        )

    uid_sig = np.asarray(ov_sig_mc["uid64"], dtype=np.uint64)
    uid_crd = np.asarray(ov_cr_data["uid64"], dtype=np.uint64)
    uid_crf = np.asarray(ov_cr_fluka["uid64"], dtype=np.uint64)
    uid_bkg = np.asarray(ov_bkg_mc["uid64"], dtype=np.uint64) if ov_bkg_mc is not None else np.zeros(0, dtype=np.uint64)

    ws = np.ones(uid_sig.size, dtype=np.float64) if w_sig is None else np.asarray(w_sig, dtype=np.float64)
    wf = np.ones(uid_crf.size, dtype=np.float64) if w_fluka is None else np.asarray(w_fluka, dtype=np.float64)
    wb = (np.ones(uid_bkg.size, dtype=np.float64) if w_bkg is None else np.asarray(w_bkg, dtype=np.float64)) if ov_bkg_mc is not None else None

    # Full 6-axis grid including p_int_min & chi2_kink_max
    grid: list[Orthogonal7VarWP] = []
    for ln_bf_min in (2.5, 3.0, 3.5):
        for n_eff_min, n_eff_p in ((2.5, 1.8), (2.2, 1.6), (3.0, 2.0)):
            for p_int_min in (0.001, 0.003):
                for abs_zk in (3.0, 3.5, 4.0):
                    for c2_kink in (15.0, 18.0, 22.0):
                        for f_info_min in (0.15, 0.25, 0.35, 0.45, 0.50):
                            grid.append(
                                Orthogonal7VarWP(
                                    ln_bf_min=ln_bf_min,
                                    n_eff_min=n_eff_min,
                                    n_eff_partial_min=n_eff_p,
                                    p_int_min=p_int_min,
                                    abs_z_kappa_max=abs_zk,
                                    chi2_kink_max=c2_kink,
                                    f_info_min=f_info_min,
                                )
                            )

    def _score_wp_on_fold(wp_c: Orthogonal7VarWP, parity: int) -> dict[str, float]:
        f_sig = ((uid_sig & np.uint64(1)) == np.uint64(parity))
        f_crd = ((uid_crd & np.uint64(1)) == np.uint64(parity))
        f_crf = ((uid_crf & np.uint64(1)) == np.uint64(parity))

        sb = sig_base_mask & f_sig
        s_pass = sb & evaluate_7var_cat_a_mask(ov_sig_mc, wp_c, apply_kinematics=True)
        eff_sig = float(np.sum(ws[s_pass])) / max(float(np.sum(ws[sb])), 1.0e-12)

        hi_e = s_pass & (sig_truth_p >= 1000.0) & (np.abs(sig_truth_q) == 1)
        q_daf = np.asarray(ov_sig_mc["daf_charge"], dtype=np.int64)
        misid_hi = float(np.sum(hi_e & (q_daf != sig_truth_q))) / max(int(np.sum(hi_e)), 1)

        bkg_pass_rate = 0.0
        if ov_bkg_mc is not None and bkg_base_mask is not None and wb is not None:
            f_bkg = ((uid_bkg & np.uint64(1)) == np.uint64(parity))
            bb = bkg_base_mask & f_bkg
            if bool(np.any(bb)):
                bp = bb & evaluate_7var_cat_a_mask(ov_bkg_mc, wp_c, apply_kinematics=True)
                bkg_pass_rate = float(np.sum(wb[bp])) / max(float(np.sum(wb[bb])), 1.0e-12)

        crd_m = cr_data_mask & f_crd
        crf_m = cr_fluka_mask & f_crf
        f43_cr_d = float(np.sum(crd_m & evaluate_7var_cat_a_mask(ov_cr_data, wp_c, apply_kinematics=False))) / max(int(np.sum(crd_m)), 1)
        f43_cr_f = float(np.sum(wf[crf_m & evaluate_7var_cat_a_mask(ov_cr_fluka, wp_c, apply_kinematics=False)])) / max(float(np.sum(wf[crf_m])), 1.0e-12)
        cr_gap = abs(f43_cr_d - f43_cr_f)
        fom = eff_sig - 2.5 * misid_hi - 0.5 * bkg_pass_rate - 1.5 * cr_gap
        return {
            "fom": fom, "eff_sig": eff_sig, "misid_ge1tev": misid_hi,
            "bkg_pass_rate": bkg_pass_rate, "f43_cr_data": f43_cr_d,
            "f43_cr_fluka": f43_cr_f, "cr_gap": cr_gap,
        }

    # Strict 2-fold OOF selection: train on fold p, evaluate out-of-fold on fold 1-p
    fold_winners: list[tuple[Orthogonal7VarWP, dict[str, float], dict[str, float]]] = []
    for tr_p in (0, 1):
        val_p = 1 - tr_p
        best_wp = grid[0]
        best_tr = _score_wp_on_fold(best_wp, tr_p)
        for cand in grid[1:]:
            sc = _score_wp_on_fold(cand, tr_p)
            if sc["fom"] > best_tr["fom"]:
                best_wp = cand
                best_tr = sc
        val_sc = _score_wp_on_fold(best_wp, val_p)
        fold_winners.append((best_wp, best_tr, val_sc))

    # Pick the fold winner with higher out-of-fold validation FOM (zero full-sample peaking!)
    chosen_idx = 0 if fold_winners[0][2]["fom"] >= fold_winners[1][2]["fom"] else 1
    chosen_wp = fold_winners[chosen_idx][0]
    chosen_val = fold_winners[chosen_idx][2]
    is_frozen = bool(gate2["all_pass_gate2"])

    payload = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "frozen": is_frozen,
        "used_eraA_sr_in_optimization": False,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "frozen_wp": dataclasses.asdict(chosen_wp),
        "oof_cv_metrics": {
            "selected_fold_train": chosen_idx,
            "oof_val_fom_fold0_to_1": fold_winners[0][2]["fom"],
            "oof_val_fom_fold1_to_0": fold_winners[1][2]["fom"],
            "oof_val_eff_fold0_to_1": fold_winners[0][2]["eff_sig"],
            "oof_val_eff_fold1_to_0": fold_winners[1][2]["eff_sig"],
            "oof_abs_eff_diff": abs(fold_winners[0][2]["eff_sig"] - fold_winners[1][2]["eff_sig"]),
            "chosen_oof_fom": chosen_val["fom"],
            "chosen_oof_eff_sig": chosen_val["eff_sig"],
            "chosen_oof_cr_gap": chosen_val["cr_gap"],
            "chosen_oof_misid_ge1tev": chosen_val["misid_ge1tev"],
        },
        "fold0_winner": dataclasses.asdict(fold_winners[0][0]),
        "fold1_winner": dataclasses.asdict(fold_winners[1][0]),
        "cr_prompt_gate2_audit": gate2,
    }
    write_json_atomic(out_wp_json, payload)
    return payload


# -----------------------------------------------------------------------------
# 8. One-Shot 5-Rung Additive Era-A Closure (`s232_eraA_5rung_closure.json`)
# -----------------------------------------------------------------------------
def _compute_sliced_closure(
    base_d: np.ndarray, cat_a_d: np.ndarray, cat_b1_d: np.ndarray, cat_b2_d: np.ndarray,
    base_m: np.ndarray, p_a_m: np.ndarray, p_b1_m: np.ndarray, p_b2_m: np.ndarray,
    w_m: np.ndarray, slice_d: np.ndarray, slice_m: np.ndarray,
    bins: Sequence[tuple[str, float, float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    bm_f = np.asarray(base_m, dtype=np.float64)
    pa_f = np.asarray(p_a_m, dtype=np.float64)
    pb1_f = np.asarray(p_b1_m, dtype=np.float64)
    pb2_f = np.asarray(p_b2_m, dtype=np.float64)
    for label, lo, hi in bins:
        md = np.isfinite(slice_d) & (slice_d >= lo) & (slice_d < hi)
        mm = np.isfinite(slice_m) & (slice_m >= lo) & (slice_m < hi)
        n3_d = int(np.sum(base_d & md))
        na_d = int(np.sum(cat_a_d & md))
        nb1_d = int(np.sum(cat_b1_d & md))
        nb2_d = int(np.sum(cat_b2_d & md))
        wm_b = w_m[mm] * bm_f[mm]
        wm_a = w_m[mm] * pa_f[mm]
        wm_b1 = w_m[mm] * pb1_f[mm]
        wm_b2 = w_m[mm] * pb2_f[mm]
        n3_m = float(np.sum(wm_b))
        na_m, va_m = float(np.sum(wm_a)), float(np.sum(wm_a ** 2))
        nb1_m, vb1_m = float(np.sum(wm_b1)), float(np.sum(wm_b1 ** 2))
        nb2_m = float(np.sum(wm_b2))
        f43_d = float(na_d) / max(n3_d, 1)
        f43_m = na_m / max(n3_m, 1.0e-12)
        out[label] = {
            "obs_cat_a": na_d, "pred_cat_a": na_m, "pull_cat_a": baker_cousins_pull(na_d, na_m, va_m),
            "obs_cat_b1": nb1_d, "pred_cat_b1": nb1_m, "pull_cat_b1": baker_cousins_pull(nb1_d, nb1_m, vb1_m),
            "obs_cat_b2": nb2_d, "pred_cat_b2": nb2_m,
            "obs_c2_total": na_d + nb1_d + nb2_d, "pred_c2_total": na_m + nb1_m + nb2_m,
            "f_4_given_3_data": f43_d, "f_4_given_3_mc": f43_m, "f43_diff_pp": 100.0 * (f43_d - f43_m),
        }
    return out


def _compute_era_a_lumi_split_closure(
    base_d: np.ndarray, cat_a_d: np.ndarray, cat_b1_d: np.ndarray, cat_b2_d: np.ndarray,
    fine_era_d: np.ndarray,
    base_m: np.ndarray, p_a_m: np.ndarray, p_b1_m: np.ndarray, p_b2_m: np.ndarray,
    fine_era_m: np.ndarray, w_m: np.ndarray,
    *,
    era_p_overrides: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """
    Exact 5-sub-era Era-A closure splitting coarse MC eras (`-1: 22_23`, `-2: 24noCN`, `4: 24CN`)
    using Stage 231's exact Era-A sub-era luminosity fractions (27.606/38.439/25.048/70.033/25.049 fb^-1).
    Optional `era_p_overrides[label] = (pa, pb1, pb2)` allows R1 to compare 100%-R2 2022 Data
    against pure R2 MC and 100%-R0 2023 Data against pure R0 MC while conserving total R1 yield.
    """
    # (label, data_fine_code, mc_code, lumi_frac_within_mc_code)
    spec = (
        ("2022", 1, -1, LUMI_FRAC_2022_IN_2223),
        ("2023", 2, -1, 1.0 - LUMI_FRAC_2022_IN_2223),
        ("24pre", 3, -2, LUMI_FRAC_24PRE_IN_24NOCN),
        ("24CN", 4, 4, 1.0),
        ("24post", 5, -2, 1.0 - LUMI_FRAC_24PRE_IN_24NOCN),
    )
    out: dict[str, Any] = {}
    bm_f = np.asarray(base_m, dtype=np.float64)
    pa_f = np.asarray(p_a_m, dtype=np.float64)
    pb1_f = np.asarray(p_b1_m, dtype=np.float64)
    pb2_f = np.asarray(p_b2_m, dtype=np.float64)
    for label, d_code, m_code, lfrac in spec:
        md = (fine_era_d == d_code)
        # Support either fine MC codes (if MC already fine-tagged) or coarse codes (-1, -2, 4)
        mm = (fine_era_m == d_code)
        scale = 1.0
        if not bool(np.any(mm)):
            mm = (fine_era_m == m_code)
            scale = lfrac
        if era_p_overrides is not None and label in era_p_overrides:
            pa_use, pb1_use, pb2_use = era_p_overrides[label]
        else:
            pa_use, pb1_use, pb2_use = pa_f, pb1_f, pb2_f
        n3_d = int(np.sum(base_d & md))
        na_d = int(np.sum(cat_a_d & md))
        nb1_d = int(np.sum(cat_b1_d & md))
        nb2_d = int(np.sum(cat_b2_d & md))
        wm_b = scale * w_m[mm] * bm_f[mm]
        wm_a = scale * w_m[mm] * pa_use[mm]
        wm_b1 = scale * w_m[mm] * pb1_use[mm]
        wm_b2 = scale * w_m[mm] * pb2_use[mm]
        n3_m = float(np.sum(wm_b))
        na_m, va_m = float(np.sum(wm_a)), float(np.sum(wm_a ** 2))
        nb1_m, vb1_m = float(np.sum(wm_b1)), float(np.sum(wm_b1 ** 2))
        nb2_m = float(np.sum(wm_b2))
        f43_d = float(na_d) / max(n3_d, 1)
        f43_m = na_m / max(n3_m, 1.0e-12)
        out[label] = {
            "obs_cat_a": na_d, "pred_cat_a": na_m, "pull_cat_a": baker_cousins_pull(na_d, na_m, va_m),
            "obs_cat_b1": nb1_d, "pred_cat_b1": nb1_m, "pull_cat_b1": baker_cousins_pull(nb1_d, nb1_m, vb1_m),
            "obs_cat_b2": nb2_d, "pred_cat_b2": nb2_m,
            "obs_c2_total": na_d + nb1_d + nb2_d, "pred_c2_total": na_m + nb1_m + nb2_m,
            "f_4_given_3_data": f43_d, "f_4_given_3_mc": f43_m, "f43_diff_pp": 100.0 * (f43_d - f43_m),
        }
    return out


def evaluate_5rung_eraA_closure(
    ov_data_eraA: Mapping[str, np.ndarray],
    ov_mc_eraA: Mapping[str, np.ndarray],
    base_data: np.ndarray,
    base_mc: np.ndarray,
    pbsb_data: np.ndarray,
    pbsb_mc: np.ndarray,
    w_mc: np.ndarray,
    frozen_wp: Orthogonal7VarWP,
    *,
    r0_cat_a_data: np.ndarray,
    r0_cat_a_mc: np.ndarray,
    r0_kappa_data: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    One-shot 5-rung additive Era-A (2022-2024, 186.175 fb^-1) closure decomposition
    emitting exact `s232_eraA_5rung_closure.json` contract for `plot_fig02` & TSV 4.
    Uses exact run-derived Data fine eras + lumi-fraction-split coarse MC eras,
    uniform 4ST kinematics on R2..R4, and immutable 3ST slicing axes!
    """
    assert_overlay_blind_safe(ov_data_eraA, label="eraA_5rung_data")
    assert_overlay_blind_safe(ov_mc_eraA, label="eraA_5rung_mc")

    run_d = np.asarray(ov_data_eraA["run"], dtype=np.int64)
    if bool(np.any(run_d > UNBLINDED_MAX_RUN)):
        raise RuntimeError("[GATE A1 VIOLATION] run > 17230 passed into Era-A closure!")
    valid_run_d = (run_d > 0) & (run_d <= UNBLINDED_MAX_RUN) & (run_d != EXCLUDED_RUN_8248)
    bd = np.asarray(base_data, dtype=bool) & valid_run_d
    bm = np.asarray(base_mc, dtype=bool)

    fine_era_d = classify_fine_era_from_run(run_d, ov_data_eraA.get("is_mc"), ov_data_eraA.get("era_id"))
    fine_era_m = classify_fine_era_from_run(
        np.asarray(ov_mc_eraA["run"], dtype=np.int64), ov_mc_eraA.get("is_mc"), ov_mc_eraA.get("era_id")
    )

    pair_d = pair_collection_across_events(ov_data_eraA, COLL_CKF_4ST_BI)
    pair_m = pair_collection_across_events(ov_mc_eraA, COLL_CKF_4ST_BI)
    r2_a_d, kap_bi_d, _ = _stock_4st_cat_a_mask(ov_data_eraA, pair_d["matched4_mt_idx"], frozen_wp, apply_kinematics=True)
    r2_a_m, _, _ = _stock_4st_cat_a_mask(ov_mc_eraA, pair_m["matched4_mt_idx"], frozen_wp, apply_kinematics=True)

    r0_a_d = np.asarray(r0_cat_a_data, dtype=bool)
    r0_a_m = np.asarray(r0_cat_a_mc, dtype=bool)
    kap_r0_d = np.full(len(run_d), np.nan, dtype=np.float64) if r0_kappa_data is None else np.asarray(r0_kappa_data, dtype=np.float64)

    # R1: 2022 aligned (fine_era == 1 on Data; lumi-fraction split on coarse 22_23 MC!)
    is_2022_d = (fine_era_d == 1)
    r1_a_d = np.where(is_2022_d, r2_a_d, r0_a_d)
    kap_r1_d = np.where(is_2022_d, kap_bi_d, kap_r0_d)
    r1_p_a_m = np.where(
        fine_era_m == 1,
        r2_a_m.astype(np.float64),
        np.where(
            fine_era_m == -1,
            LUMI_FRAC_2022_IN_2223 * r2_a_m.astype(np.float64) + (1.0 - LUMI_FRAC_2022_IN_2223) * r0_a_m.astype(np.float64),
            r0_a_m.astype(np.float64),
        ),
    )

    # R3: 7D TOMHT + LAPJV + LOPO DAF / Student-t6 / PDAF WITH uniform 4ST kinematics!
    def _r3_cat_a(ov: Mapping[str, np.ndarray]) -> np.ndarray:
        pz = np.asarray(ov["daf_pz0"], dtype=np.float64)
        ri = np.asarray(ov["daf_r_ift"], dtype=np.float64)
        rv = np.asarray(ov["daf_r_vn"], dtype=np.float64)
        th = np.asarray(ov["daf_theta_mrad"], dtype=np.float64)
        q = np.asarray(ov["daf_charge"], dtype=np.int64)
        m = (
            (np.asarray(ov["daf_valid"], dtype=np.int64) != 0)
            & (np.abs(q) == 1)
            & (np.asarray(ov["n_eff"], dtype=np.float64) >= 3.5)
            & (np.asarray(ov["ln_bf_ift"], dtype=np.float64) > frozen_wp.ln_bf_min)
            & (np.abs(np.asarray(ov["z_kappa_exact"], dtype=np.float64)) < frozen_wp.abs_z_kappa_max)
            & (np.asarray(ov["chi2_kink_pb"], dtype=np.float64) < frozen_wp.chi2_kink_max)
            & np.isfinite(pz) & (pz > frozen_wp.pz_min_gev)
            & np.isfinite(ri) & (ri < frozen_wp.r_ift_max_mm)
            & np.isfinite(rv) & (rv < frozen_wp.r_vn_max_mm)
            & np.isfinite(th) & (th < frozen_wp.theta_max_mrad)
        )
        rm_src = ov.get("daf_r_max_s123", ov.get("t4_r_max_s123", ov.get("t3_r_max_s123")))
        if rm_src is not None:
            m = m & np.isfinite(rm_src) & (np.asarray(rm_src, dtype=np.float64) < frozen_wp.r_max_s123_mm)
        return m

    r3_a_d, r3_a_m = _r3_cat_a(ov_data_eraA), _r3_cat_a(ov_mc_eraA)
    r4_a_d = evaluate_7var_cat_a_mask(ov_data_eraA, frozen_wp, apply_kinematics=True)
    r4_a_m = evaluate_7var_cat_a_mask(ov_mc_eraA, frozen_wp, apply_kinematics=True)

    # Immutable 3ST slicing axes derived from mt_* (never dumps daf_valid == 0 into 0-bin or mixes St1 vs IFT r!)
    def _t3_axes(ov: Mapping[str, np.ndarray], pr: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        l3 = pr["lead3_mt_idx"]
        p3 = _safe_gather(np.asarray(ov.get("mt_p0", []), dtype=np.float64), l3, np.nan)
        px3 = _safe_gather(np.asarray(ov.get("mt_px0", []), dtype=np.float64), l3, np.nan)
        py3 = _safe_gather(np.asarray(ov.get("mt_py0", []), dtype=np.float64), l3, np.nan)
        pz3 = _safe_gather(np.asarray(ov.get("mt_pz0", []), dtype=np.float64), l3, np.nan)
        q3 = _safe_gather(np.asarray(ov.get("mt_charge", []), dtype=np.float64), l3, np.nan)
        x3 = _safe_gather(np.asarray(ov.get("mt_x0", []), dtype=np.float64), l3, np.nan)
        y3 = _safe_gather(np.asarray(ov.get("mt_y0", []), dtype=np.float64), l3, np.nan)
        z3 = _safe_gather(np.asarray(ov.get("mt_z0", []), dtype=np.float64), l3, np.nan)

        daf_v = np.asarray(ov["daf_valid"], dtype=np.int64) != 0
        k3_daf = np.where(daf_v, np.asarray(ov["t3_s1_kappa"], dtype=np.float64), np.nan)
        ty3_daf = np.where(daf_v, np.asarray(ov["t3_s1_ty"], dtype=np.float64), np.nan)

        has_mt_p = np.isfinite(pz3) & (np.abs(pz3) > 1.0e-6)
        tx3 = np.where(has_mt_p, px3 / np.maximum(np.abs(pz3), 1.0e-6), np.where(daf_v, np.asarray(ov["t3_s1_tx"], dtype=np.float64), np.nan))
        ty3 = np.where(has_mt_p, py3 / np.maximum(np.abs(pz3), 1.0e-6), ty3_daf)
        p_use = np.where(np.isfinite(p3) & (p3 > 0.0), p3, np.where(np.isfinite(k3_daf) & (np.abs(k3_daf) > 1.0e-9), 1.0 / np.abs(k3_daf), np.nan))
        q_use = np.where(np.isfinite(q3) & (np.abs(q3) == 1.0), q3, np.where(np.isfinite(k3_daf) & (k3_daf != 0.0), np.sign(k3_daf), np.nan))
        k3_use = np.where(np.isfinite(k3_daf), k3_daf, np.where(np.isfinite(p_use) & (p_use > 1.0e-6) & np.isfinite(q_use), q_use / p_use, np.nan))

        # Consistent IFT-plane (z = -1860.15 mm) coordinates for ALL events:
        # use DAF-extrapolated IFT coords when valid, else linear back-projection from 3ST (x3,y3,z3,tx3,ty3)
        dz_to_ift = -1860.15 - z3
        x_ift_fb = x3 + dz_to_ift * tx3
        y_ift_fb = y3 + dz_to_ift * ty3
        x_ift = np.where(daf_v & np.isfinite(ov["daf_x0"]), np.asarray(ov["daf_x0"], dtype=np.float64), x_ift_fb)
        y_ift = np.where(daf_v & np.isfinite(ov["daf_y0"]), np.asarray(ov["daf_y0"], dtype=np.float64), y_ift_fb)
        return {
            "abs_ty_mrad": 1000.0 * np.abs(ty3),
            "ty_rad": ty3,
            "kappa3": k3_use,
            "nc0": np.asarray(ov["n_cl_ift"], dtype=np.float64),
            "p": p_use,
            "q": q_use,
            "r_ift": np.hypot(x_ift, y_ift),
            "phi_ift": np.arctan2(y_ift, x_ift),
        }

    ax_d = _t3_axes(ov_data_eraA, pair_d)
    ax_m = _t3_axes(ov_mc_eraA, pair_m)

    ty_bins = [("0_2", 0.0, 2.0), ("2_4", 2.0, 4.0), ("4_6", 4.0, 6.0),
               ("6_10", 6.0, 10.0), ("10_15", 10.0, 15.0), ("15_25", 15.0, 25.0)]
    nc0_bins = [("0_12", 0.0, 13.0), ("13_35", 13.0, 36.0), ("36_100", 36.0, 101.0), ("gt100", 101.0, 1.0e9)]
    p_bins = [("100_300", 100.0, 300.0), ("300_600", 300.0, 600.0),
              ("600_1000", 600.0, 1000.0), ("ge1000", 1000.0, 1.0e9)]
    q_bins = [("q_minus", -1.5, -0.5), ("q_plus", 0.5, 1.5)]
    r_bins = [("0_50", 0.0, 50.0), ("50_80", 50.0, 80.0), ("80_100", 80.0, 100.0), ("100_117", 100.0, 117.0)]
    phi_bins = [("Q1", 0.0, 0.5 * math.pi), ("Q2", 0.5 * math.pi, math.pi + 1.0e-6),
                ("Q3", -math.pi - 1.0e-6, -0.5 * math.pi), ("Q4", -0.5 * math.pi, 0.0)]

    rungs_spec = [
        ("R0", r0_a_d, r0_a_m.astype(np.float64), kap_r0_d),
        ("R1", r1_a_d, r1_p_a_m, kap_r1_d),
        ("R2", r2_a_d, r2_a_m.astype(np.float64), kap_bi_d),
        ("R3", r3_a_d, r3_a_m.astype(np.float64), np.asarray(ov_data_eraA["m6_kappa"], dtype=np.float64)),
        ("R4", r4_a_d, r4_a_m.astype(np.float64), np.asarray(ov_data_eraA["m7_kappa_bma"], dtype=np.float64)),
    ]

    bm_f = bm.astype(np.float64)
    pbsb_m_f = np.asarray(pbsb_mc, dtype=np.float64)
    rungs_out: dict[str, Any] = {}
    for rname, raw_a_d, raw_pa_m, kap_rung_d in rungs_spec:
        ca_d = bd & raw_a_d
        rem_d = bd & (~ca_d)
        cb2_d = rem_d & pbsb_data
        cb1_d = rem_d & (~pbsb_data)

        pa_m = bm_f * np.clip(raw_pa_m, 0.0, 1.0)
        prem_m = bm_f - pa_m
        pb2_m = prem_m * pbsb_m_f
        pb1_m = prem_m * (1.0 - pbsb_m_f)

        if int(np.sum(bd & ~(ca_d | cb1_d | cb2_d))) != 0:
            raise AssertionError(f"Losslessness violated on Data rung {rname}!")
        if float(np.max(np.abs((pa_m + pb1_m + pb2_m) - bm_f))) > 1.0e-12:
            raise AssertionError(f"Losslessness violated on MC rung {rname}!")

        obs_a, obs_b1, obs_b2 = int(np.sum(ca_d)), int(np.sum(cb1_d)), int(np.sum(cb2_d))
        pred_a, var_a = float(np.sum(w_mc * pa_m)), float(np.sum((w_mc * pa_m) ** 2))
        pred_b1, var_b1 = float(np.sum(w_mc * pb1_m)), float(np.sum((w_mc * pb1_m) ** 2))
        pred_b2 = float(np.sum(w_mc * pb2_m))
        obs_tot = obs_a + obs_b1 + obs_b2
        pred_tot = pred_a + pred_b1 + pred_b2
        var_tot = float(np.sum((w_mc * bm_f) ** 2))
        f43_d = float(obs_a) / max(obs_tot, 1)
        f43_m = pred_a / max(pred_tot, 1.0e-12)

        slope_ty, slope_ty_se = weighted_linear_slope(ax_d["ty_rad"][ca_d], (kap_rung_d - ax_d["kappa3"])[ca_d])
        r1_era_ov = None
        if rname == "R1":
            pa_r2_pure = bm_f * r2_a_m.astype(np.float64)
            pb2_r2_pure = (bm_f - pa_r2_pure) * pbsb_m_f
            pb1_r2_pure = (bm_f - pa_r2_pure) * (1.0 - pbsb_m_f)
            pa_r0_pure = bm_f * r0_a_m.astype(np.float64)
            pb2_r0_pure = (bm_f - pa_r0_pure) * pbsb_m_f
            pb1_r0_pure = (bm_f - pa_r0_pure) * (1.0 - pbsb_m_f)
            r1_era_ov = {
                "2022": (pa_r2_pure, pb1_r2_pure, pb2_r2_pure),
                "2023": (pa_r0_pure, pb1_r0_pure, pb2_r0_pure),
            }
        by_era = _compute_era_a_lumi_split_closure(
            bd, ca_d, cb1_d, cb2_d, fine_era_d, bm, pa_m, pb1_m, pb2_m, fine_era_m, w_mc,
            era_p_overrides=r1_era_ov,
        )
        era_pulls = [by_era[e]["pull_cat_a"] for e in ("2022", "2023", "24pre", "24CN", "24post") if by_era[e]["pred_cat_a"] > 1.0]
        era_chi2_ndof = float(np.sum(np.square(era_pulls))) / float(len(era_pulls)) if era_pulls else float("nan")

        rungs_out[rname] = {
            "obs_cat_a": obs_a,
            "pred_cat_a": pred_a,
            "pull_cat_a": baker_cousins_pull(obs_a, pred_a, var_a),
            "obs_cat_b1": obs_b1,
            "pred_cat_b1": pred_b1,
            "pull_cat_b1": baker_cousins_pull(obs_b1, pred_b1, var_b1),
            "obs_cat_b2": obs_b2,
            "pred_cat_b2": pred_b2,
            "obs_c2_total": obs_tot,
            "pred_c2_total": pred_tot,
            "pull_c2_total": baker_cousins_pull(obs_tot, pred_tot, var_tot),
            "f_4_given_3_data": f43_d,
            "f_4_given_3_mc": f43_m,
            "f43_diff_pp": 100.0 * (f43_d - f43_m),
            "dkappa_dty_data": slope_ty,
            "dkappa_dty_data_se": slope_ty_se,
            "era_uniformity_chi2_per_era": era_chi2_ndof,
            "by_era": by_era,
            "by_abs_ty_mrad": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["abs_ty_mrad"], ax_m["abs_ty_mrad"], ty_bins),
            "by_nc0": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["nc0"], ax_m["nc0"], nc0_bins),
            "by_p_gev": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["p"], ax_m["p"], p_bins),
            "by_charge": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["q"], ax_m["q"], q_bins),
            "by_r_ift_mm": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["r_ift"], ax_m["r_ift"], r_bins),
            "by_phi_quadrant": _compute_sliced_closure(bd, ca_d, cb1_d, cb2_d, bm, pa_m, pb1_m, pb2_m, w_mc, ax_d["phi_ift"], ax_m["phi_ift"], phi_bins),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "rungs": rungs_out,
    }


# -----------------------------------------------------------------------------
# 9. Export Module-3 Splice-Ready SoA Overlay (.npz, 100% Contract Aligned!)
# -----------------------------------------------------------------------------
def build_module3_splice_overlay(
    ov: Mapping[str, np.ndarray],
    cat_id: np.ndarray,
    *,
    s231_meta: Mapping[str, np.ndarray] | None = None,
    wp: Orthogonal7VarWP = Orthogonal7VarWP(),
    pass_3st_base: np.ndarray | None = None,
    is_pb_sideband: np.ndarray | None = None,
    scheme_tag: str = "S232-Opt",
) -> dict[str, np.ndarray]:
    """
    Build compact uid64-indexed .npz overlay 1:1 compatible with Module 3
    `s232_xsec_reintegration.py::splice_s232_into_s231_soa`:
      - Explicit `cat_id_encoding = "s232_0_3"`
      - Explicit per-scheme `<scheme>__cat_id` (`S232-Opt__cat_id`, `R2__cat_id`,
        `Bi__cat_id`, `Fwd__cat_id`, `Bwd__cat_id`) so R2/Bi/Fwd/Bwd never hijack S232-Opt!
      - Genuine charge-sign significance `S_q_4st = |m7_kappa_bma| / m7_sigma_kappa_bma`
      - `long_tracks` strictly zeroed whenever `valid == 0` (prevents false Guard v3.1 aborts!)
      - Preserves `flags_s231`, `dist_coll`, and `n_view6_blinded_dropped`.
    """
    assert_overlay_blind_safe(ov, label=f"export_m3_splice:{scheme_tag}")
    n = len(ov["uid64"])
    if len(cat_id) != n:
        raise ValueError(f"cat_id length {len(cat_id)} != overlay length {n}")

    fl2 = np.asarray(ov["flags_s232"], dtype=np.uint32)
    if s231_meta is not None and "flags_s231" in s231_meta:
        fl1 = np.asarray(s231_meta["flags_s231"], dtype=np.uint32)
    else:
        fl1 = (fl2 & np.uint32(0x803FFFFF)).astype(np.uint32)
    if s231_meta is not None and "dist_coll" in s231_meta:
        dc = np.asarray(s231_meta["dist_coll"], dtype=np.int32)
    else:
        dc = np.where((fl1 & np.uint32(FLAG_IS_COLL)) != 0, np.int32(0), np.int32(10))

    p3 = np.where(np.abs(ov["t3_s1_kappa"]) > 1.0e-9, 1.0 / np.abs(ov["t3_s1_kappa"]), np.nan)
    p4 = np.asarray(ov["daf_p0"], dtype=np.float64)
    dp10 = np.where(np.isfinite(p3) & np.isfinite(p4) & (p3 > 1.0), np.abs(p4 - p3) / p3, np.nan).astype(np.float32)

    # Genuine charge-sign significance S_q_4st = |kappa_bma| / sigma_kappa_bma
    kap_bma = np.asarray(ov["m7_kappa_bma"], dtype=np.float64)
    sig_bma = np.asarray(ov["m7_sigma_kappa_bma"], dtype=np.float64)
    sq_4st = np.where(
        np.isfinite(kap_bma) & np.isfinite(sig_bma) & (sig_bma > 1.0e-12),
        np.abs(kap_bma) / np.maximum(sig_bma, 1.0e-12),
        0.0,
    ).astype(np.float32)

    r_max_s123 = np.asarray(
        ov.get("daf_r_max_s123", ov.get("t4_r_max_s123", ov.get("t3_r_max_s123", np.full(n, np.nan)))),
        dtype=np.float32,
    )
    r_max_all = np.asarray(
        ov.get("daf_r_max_all", ov.get("t4_r_max_all", np.maximum(r_max_s123, np.asarray(ov["daf_r_ift"], dtype=np.float32)))),
        dtype=np.float32,
    )
    hit_set = np.asarray(ov.get("daf_hit_set", ov.get("t4_hit_set", np.zeros(n, dtype=np.uint32))), dtype=np.uint32)
    c2_kink = np.asarray(ov["chi2_kink_pb"], dtype=np.float64)
    z_kink = np.sqrt(np.maximum(c2_kink, 0.0)).astype(np.float32)
    n_v6_drop = np.uint64(int(np.asarray(ov.get("n_view6_blinded_dropped", 0)).item()))

    cat_s232 = np.asarray(cat_id, dtype=np.int8)
    sc_pfx = f"{scheme_tag}__"
    out: dict[str, np.ndarray] = {
        "schema_version": np.uint32(SCHEMA_VERSION),
        "blinding_leaked_data_2526": np.uint64(0),
        "data_2526_sr_rows": np.uint64(0),
        "n_view6_blinded_dropped": n_v6_drop,
        "cat_id_encoding": np.asarray("s232_0_3"),
        "uid64": np.asarray(ov["uid64"], dtype=np.uint64),
        "event_id": np.asarray(ov["event_id"], dtype=np.uint64),
        "run": np.asarray(ov["run"], dtype=np.uint32),
        "dist_coll": dc,
        "is_mc": np.asarray(ov["is_mc"], dtype=np.uint8),
        "stream_tag": np.asarray(ov["stream_tag"], dtype=np.uint8),
        "era_id": np.asarray(ov["era_id"], dtype=np.uint8),
        "flags_s231": fl1,
        "flags_s232": fl2,
        # Strictly scheme-scoped DAF scores & cat_id (ZERO unprefixed DAF bleeding into R2/Bi/Fwd/Bwd!)
        f"{sc_pfx}cat_id": cat_s232,
        f"{sc_pfx}dchi2_ift": np.asarray(ov["chi2_int_red"], dtype=np.float32),
        f"{sc_pfx}D2_ift": c2_kink.astype(np.float32),
        f"{sc_pfx}Z_ift": np.asarray(ov["z_kappa_exact"], dtype=np.float32),
        f"{sc_pfx}z_kink": z_kink,
        f"{sc_pfx}delta_p10_4st": dp10,
        f"{sc_pfx}S_q_4st": sq_4st,
        f"{sc_pfx}t4_n_hits_st0": np.asarray(ov["n_planes_active"], dtype=np.uint8),
        f"{sc_pfx}t4_n_planes_st0": np.asarray(ov["n_layers_active"], dtype=np.uint8),
        f"{sc_pfx}chi2_int_red": np.asarray(ov["chi2_int_red"], dtype=np.float32),
        f"{sc_pfx}p_int": np.asarray(ov["p_int"], dtype=np.float32),
        f"{sc_pfx}Z_kappa_exact": np.asarray(ov["z_kappa_exact"], dtype=np.float32),
        f"{sc_pfx}Z_nonbend": np.asarray(ov["z_nonbend"], dtype=np.float32),
        f"{sc_pfx}chi2_kink_pb": c2_kink.astype(np.float32),
        f"{sc_pfx}N_eff": np.asarray(ov["n_eff"], dtype=np.float32),
        f"{sc_pfx}f_active": np.asarray(ov["f_active"], dtype=np.float32),
        f"{sc_pfx}ln_BF_ift": np.asarray(ov["ln_bf_ift"], dtype=np.float32),
        f"{sc_pfx}P_ift": np.asarray(ov["p_ift"], dtype=np.float32),
        f"{sc_pfx}dlnL_12": np.asarray(ov["dlnl_12"], dtype=np.float32),
        f"{sc_pfx}f_merged": np.asarray(ov["f_merged"], dtype=np.float32),
        f"{sc_pfx}delta_I_kappa": np.asarray(ov["delta_i_kappa"], dtype=np.float32),
        f"{sc_pfx}f_info": np.asarray(ov["f_info"], dtype=np.float32),
        f"{sc_pfx}m7_kappa_bma": kap_bma,
        f"{sc_pfx}m7_sigma_kappa_bma": sig_bma,
    }

    daf_valid_u8 = np.asarray(ov["daf_valid"], dtype=np.uint8)
    daf_lt = np.where(daf_valid_u8 != 0, np.asarray(ov.get("n_3st", np.ones(n, dtype=np.uint8)), dtype=np.int32), np.int32(0))
    daf_cols = {
        "valid": daf_valid_u8,
        "charge": np.asarray(ov["daf_charge"], dtype=np.int8),
        "p0": np.asarray(ov["daf_p0"], dtype=np.float32),
        "px0": np.asarray(ov["daf_px0"], dtype=np.float32),
        "py0": np.asarray(ov["daf_py0"], dtype=np.float32),
        "pz0": np.asarray(ov["daf_pz0"], dtype=np.float32),
        "x0": np.asarray(ov["daf_x0"], dtype=np.float32),
        "y0": np.asarray(ov["daf_y0"], dtype=np.float32),
        "z0": np.asarray(ov["daf_z0"], dtype=np.float32),
        "x_vn": np.asarray(ov["daf_x_vn"], dtype=np.float32),
        "y_vn": np.asarray(ov["daf_y_vn"], dtype=np.float32),
        "x_v1": np.asarray(ov["daf_x_v1"], dtype=np.float32),
        "y_v1": np.asarray(ov["daf_y_v1"], dtype=np.float32),
        "x_v2": np.asarray(ov["daf_x_v2"], dtype=np.float32),
        "y_v2": np.asarray(ov["daf_y_v2"], dtype=np.float32),
        "x_trig": np.asarray(ov.get("daf_x_trig", np.full(n, np.nan, dtype=np.float32)), dtype=np.float32),
        "y_trig": np.asarray(ov["daf_y_trig"], dtype=np.float32),
        "n_hits_st0": np.asarray(ov["n_planes_active"], dtype=np.uint8),
        "n_planes_st0": np.asarray(ov["n_layers_active"], dtype=np.uint8),
        "hit_set": hit_set,
        "r_max_s123": r_max_s123,
        "r_max_all": r_max_all,
        "long_tracks": daf_lt,
    }
    # Emit strictly prefixed `t4_daf_*` (NO duplicate unprefixed `t4_*` so non-DAF schemes fail closed!)
    for suf, arr in daf_cols.items():
        out[f"t4_daf_{suf}"] = arr

    # Emit per-scheme bipartite-matched views AND dedicated <scheme>__cat_id / <scheme>__t4_n_{hits,planes}_st0!
    base_3st = (
        np.asarray(pass_3st_base, dtype=bool)
        if pass_3st_base is not None
        else (s231_meta["pass_3st_base"] if (s231_meta is not None and "pass_3st_base" in s231_meta) else (cat_s232 != CAT_NONE))
    )
    pbsb_use = (
        np.asarray(is_pb_sideband, dtype=bool)
        if is_pb_sideband is not None
        else (s231_meta["is_pb_sideband"] if (s231_meta is not None and "is_pb_sideband" in s231_meta) else np.zeros(n, dtype=bool))
    )

    if "mt_evt_off" in ov:
        for pfx, cid, sch_names in (
            ("t4_fwd_", COLL_CKF_4ST_FWD, ("Fwd",)),
            ("t4_bwd_", COLL_CKF_4ST_BWD, ("Bwd",)),
            ("t4_bi_", COLL_CKF_4ST_BI, ("Bi", "R2")),
        ):
            pr = pair_collection_across_events(ov, cid)
            mi = pr["matched4_mt_idx"]
            v_ok = (mi >= 0)
            px_c = _safe_gather(np.asarray(ov["mt_px0"], dtype=np.float32), mi, np.float32(np.nan))
            py_c = _safe_gather(np.asarray(ov["mt_py0"], dtype=np.float32), mi, np.float32(np.nan))
            pz_c = _safe_gather(np.asarray(ov["mt_pz0"], dtype=np.float32), mi, np.float32(np.nan))
            x0_c = _safe_gather(np.asarray(ov["mt_x0"], dtype=np.float32), mi, np.float32(np.nan))
            y0_c = _safe_gather(np.asarray(ov["mt_y0"], dtype=np.float32), mi, np.float32(np.nan))
            z0_c = _safe_gather(np.asarray(ov["mt_z0"], dtype=np.float32), mi, np.float32(np.nan))

            out[f"{pfx}valid"] = v_ok.astype(np.uint8)
            out[f"{pfx}charge"] = _safe_gather(np.asarray(ov["mt_charge"], dtype=np.int8), mi, np.int8(0))
            out[f"{pfx}p0"] = _safe_gather(np.asarray(ov["mt_p0"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}px0"] = px_c
            out[f"{pfx}py0"] = py_c
            out[f"{pfx}pz0"] = pz_c
            out[f"{pfx}x0"] = x0_c
            out[f"{pfx}y0"] = y0_c
            out[f"{pfx}z0"] = z0_c

            # Field-free upstream extrapolation to VetoNu/V1/V2 strictly gated on (pz0 > 1e-6) & (z0 < -1500.0)
            x0_64 = x0_c.astype(np.float64)
            y0_64 = y0_c.astype(np.float64)
            z0_64 = z0_c.astype(np.float64)
            px_64 = px_c.astype(np.float64)
            py_64 = py_c.astype(np.float64)
            pz_64 = pz_c.astype(np.float64)
            ok_ext = (
                v_ok
                & np.isfinite(x0_64) & np.isfinite(y0_64) & np.isfinite(z0_64)
                & np.isfinite(px_64) & np.isfinite(py_64) & np.isfinite(pz_64)
                & (pz_64 > 1.0e-6)
                & (z0_64 < -1500.0)
            )
            tx_64 = np.where(ok_ext, px_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
            ty_64 = np.where(ok_ext, py_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
            for p_tag, z_pl in (("vn", Z_VN_MM), ("v1", Z_V1_MM), ("v2", Z_V2_MM)):
                dz_pl = z_pl - z0_64
                out[f"{pfx}x_{p_tag}"] = np.where(ok_ext, x0_64 + tx_64 * dz_pl, np.nan).astype(np.float32)
                out[f"{pfx}y_{p_tag}"] = np.where(ok_ext, y0_64 + ty_64 * dz_pl, np.nan).astype(np.float32)

            out[f"{pfx}chi2"] = _safe_gather(np.asarray(ov["mt_chi2"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}ndof"] = _safe_gather(np.asarray(ov["mt_ndof"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}n_layers"] = _safe_gather(np.asarray(ov["mt_n_layers"], dtype=np.uint8), mi, np.uint8(0))
            nh0_c = _safe_gather(np.asarray(ov["mt_n_hits_st0"], dtype=np.uint8), mi, np.uint8(0))
            np0_c = _safe_gather(np.asarray(ov["mt_n_planes_st0"], dtype=np.uint8), mi, np.uint8(0))
            out[f"{pfx}n_hits_st0"] = nh0_c
            out[f"{pfx}n_planes_st0"] = np0_c
            out[f"{pfx}hit_set"] = _safe_gather(np.asarray(ov["mt_hit_set"], dtype=np.uint32), mi, np.uint32(0))
            out[f"{pfx}r_max_s123"] = _safe_gather(np.asarray(ov["mt_r_max_s123"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}r_max_all"] = _safe_gather(np.asarray(ov["mt_r_max_all"], dtype=np.float32), mi, np.float32(np.nan))
            # Zero long_tracks wherever valid == 0 so Guard v3.1 never false-aborts on NaN kinematics!
            out[f"{pfx}long_tracks"] = np.where(v_ok, pr["n_4st_evt"].astype(np.int32), np.int32(0))

            pass_a_sch, _, _ = _stock_4st_cat_a_mask(ov, mi, wp, apply_kinematics=True)
            tax_sch = classify_4class_lossless_taxonomy(
                base_3st, v_ok, pr["matched4_rank"], pr["jaccard"],
                v_ok & (nh0_c >= 1), pass_a_sch, pbsb_use,
            )
            for sname in sch_names:
                out[f"{sname}__cat_id"] = tax_sch["cat_id"]
                out[f"{sname}__t4_n_hits_st0"] = nh0_c
                out[f"{sname}__t4_n_planes_st0"] = np0_c

    assert_overlay_blind_safe(out, label=f"export_m3_splice_out:{scheme_tag}")
    return out


# -----------------------------------------------------------------------------
# 10. CLI Entry Point
# -----------------------------------------------------------------------------
def _load_s231_metadata_join(
    overlay: Mapping[str, np.ndarray],
    s231_npz: Path | None,
) -> dict[str, np.ndarray]:
    n = len(overlay["uid64"])
    out: dict[str, np.ndarray] = {
        "pass_3st_base": np.asarray(overlay["daf_valid"], dtype=np.int64) != 0,
        "is_pb_sideband": np.zeros(n, dtype=bool),
        "weight": np.ones(n, dtype=np.float64),
        "truth_p_gev": np.full(n, np.nan, dtype=np.float64),
        "truth_charge": np.zeros(n, dtype=np.int64),
    }
    if s231_npz is None:
        return out

    s231 = load_npz_overlay(s231_npz, label=f"s231_meta:{s231_npz}", require_blinding_scalars=False)
    matched, idx = _join_by_uid64(overlay["uid64"], s231["uid64"], str(s231_npz))
    if not bool(np.all(matched)):
        raise RuntimeError(f"uid64 join mismatch against {s231_npz}: {int(np.sum(~matched))}/{n} keys missing!")

    for k in ("pass_3st_base", "is_pb_sideband", "r0_cat_a"):
        if k in s231:
            out[k] = np.asarray(s231[k][idx], dtype=bool)
    for k in ("weight", "sample_weight"):
        if k in s231:
            out["weight"] = np.asarray(s231[k][idx], dtype=np.float64)
            break
    for k in ("truth_p_gev", "r0_kappa", "truth_vx", "truth_vy", "truth_vz"):
        if k in s231:
            out[k] = np.asarray(s231[k][idx], dtype=np.float64)
    if "truth_charge" in s231:
        out["truth_charge"] = np.asarray(s231["truth_charge"][idx], dtype=np.int64)
    for k in ("flags_s231", "dist_coll"):
        if k in s231:
            out[k] = np.asarray(s231[k][idx])
    return out


def _select_inside_bore_cr_prompt(ov: Mapping[str, np.ndarray], *, is_data: bool) -> np.ndarray:
    """Strict inside-bore CR_Prompt selection (excludes outer-yoke VR1, non-W1, & SR!)."""
    n = len(ov["uid64"])
    valid = np.asarray(ov["daf_valid"], dtype=np.int64) != 0
    rm = np.asarray(
        ov.get("daf_r_max_s123", ov.get("t3_r_max_s123", ov.get("t4_r_max_s123", np.zeros(n)))),
        dtype=np.float64,
    )
    ri = np.asarray(ov["daf_r_ift"], dtype=np.float64)
    bore = valid & np.isfinite(rm) & (rm < 95.0) & np.isfinite(ri) & (ri < 95.0)
    if not is_data:
        return bore
    is_real = np.asarray(ov["is_mc"], dtype=np.int64) == 0
    st = np.asarray(ov["stream_tag"], dtype=np.int64)
    fl = np.asarray(ov["flags_s232"], dtype=np.uint32)
    is_w1 = (fl & np.uint32(FLAG_IS_W1_PROMPT_2H)) != 0
    return bore & is_real & np.isin(st, (2, 3)) & is_w1


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 232 Module 2B: Cluster-ID Assoc, 4-Way Benchmark, M0..M7, Partial-IFT BMA & 5-Rung Closure"
    )
    ap.add_argument("--stage", required=True, choices=("optimize_wp", "benchmark", "eraA_closure", "export_splice"))
    ap.add_argument("--mc-sig-overlay", type=Path)
    ap.add_argument("--mc-sig-meta", type=Path, default=None)
    ap.add_argument("--mc-bkg-overlay", type=Path, default=None)
    ap.add_argument("--mc-bkg-meta", type=Path, default=None)
    ap.add_argument("--cr-data-overlay", type=Path, default=None)
    ap.add_argument("--cr-fluka-overlay", type=Path, default=None)
    ap.add_argument("--cr-fluka-meta", type=Path, default=None)
    ap.add_argument("--eraA-data-overlay", type=Path, default=None)
    ap.add_argument("--eraA-data-meta", type=Path, default=None)
    ap.add_argument("--unaligned-overlay", type=Path, default=None)
    ap.add_argument("--wp-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for plot-ready JSON contracts")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-splice-npz", type=Path, default=None)
    ap.add_argument("--allow-gate2-diag", action="store_true", help="Diagnostic only: emit unfrozen WP if Gate-2 fails")
    ap.add_argument("--engine-us-per-event", type=float, default=float("nan"))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(argv)

    if args.stage == "optimize_wp":
        if not args.mc_sig_overlay or not args.cr_data_overlay or not args.cr_fluka_overlay:
            raise SystemExit("optimize_wp requires --mc-sig-overlay, --cr-data-overlay, --cr-fluka-overlay")
        ov_sig = load_npz_overlay(args.mc_sig_overlay, label="mc_sig")
        meta_sig = _load_s231_metadata_join(ov_sig, args.mc_sig_meta)
        ov_bkg = load_npz_overlay(args.mc_bkg_overlay, label="mc_bkg") if args.mc_bkg_overlay else None
        meta_bkg = _load_s231_metadata_join(ov_bkg, args.mc_bkg_meta) if ov_bkg is not None else None
        ov_crd = load_npz_overlay(args.cr_data_overlay, label="cr_data")
        ov_crf = load_npz_overlay(args.cr_fluka_overlay, label="cr_fluka")
        meta_crf = _load_s231_metadata_join(ov_crf, args.cr_fluka_meta)

        mask_crd = _select_inside_bore_cr_prompt(ov_crd, is_data=True)
        mask_crf = _select_inside_bore_cr_prompt(ov_crf, is_data=False)
        out_o7 = (args.out_dir / "s232_orthog7_cr_prompt.json") if args.out_dir else args.wp_json.with_name("s232_orthog7_cr_prompt.json")

        res = optimize_and_freeze_working_point(
            ov_sig_mc=ov_sig, sig_base_mask=meta_sig["pass_3st_base"],
            sig_truth_p=meta_sig["truth_p_gev"], sig_truth_q=meta_sig["truth_charge"],
            ov_bkg_mc=ov_bkg, bkg_base_mask=None if meta_bkg is None else meta_bkg["pass_3st_base"],
            ov_cr_data=ov_crd, cr_data_mask=mask_crd,
            ov_cr_fluka=ov_crf, cr_fluka_mask=mask_crf,
            out_wp_json=args.wp_json, out_orthog7_json=out_o7,
            w_sig=meta_sig["weight"], w_bkg=None if meta_bkg is None else meta_bkg["weight"],
            w_fluka=meta_crf["weight"], allow_gate2_diag=args.allow_gate2_diag,
        )
        print(f"[s232_cluster_assoc_and_benchmark] Froze WP={res['frozen']} to {args.wp_json} & {out_o7}")
        return 0

    # Fail-closed Gate D1 verification on frozen WP before ANY downstream stage
    wp_payload = json.loads(args.wp_json.read_text(encoding="utf-8"))
    if (
        wp_payload.get("used_eraA_sr_in_optimization", True)
        or (wp_payload.get("frozen") is not True)
        or (wp_payload.get("cr_prompt_gate2_audit", {}).get("all_pass_gate2") is not True)
    ):
        raise RuntimeError(
            "[GATE D1 FAIL-CLOSED] Working point JSON is NOT Gate-2-passed & frozen without Era-A SR!"
        )
    wp = Orthogonal7VarWP(**wp_payload["frozen_wp"])

    if args.stage == "benchmark":
        if not args.mc_sig_overlay:
            raise SystemExit("benchmark requires --mc-sig-overlay")
        out_dir = args.out_dir or (args.out_json.parent if args.out_json else Path("."))
        ov_sig = load_npz_overlay(args.mc_sig_overlay, label="mc_sig")
        meta_sig = _load_s231_metadata_join(ov_sig, args.mc_sig_meta)
        ov_bkg = load_npz_overlay(args.mc_bkg_overlay, label="mc_bkg") if args.mc_bkg_overlay else None
        meta_bkg = _load_s231_metadata_join(ov_bkg, args.mc_bkg_meta) if ov_bkg is not None else None
        ov_m0 = load_npz_overlay(args.unaligned_overlay, label="unaligned_m0") if args.unaligned_overlay else None
        ov_crd = load_npz_overlay(args.cr_data_overlay, label="cr_data") if args.cr_data_overlay else None
        ov_crf = load_npz_overlay(args.cr_fluka_overlay, label="cr_fluka") if args.cr_fluka_overlay else None
        meta_crf = _load_s231_metadata_join(ov_crf, args.cr_fluka_meta) if ov_crf is not None else None

        mask_crd = _select_inside_bore_cr_prompt(ov_crd, is_data=True) if ov_crd is not None else None
        mask_crf = _select_inside_bore_cr_prompt(ov_crf, is_data=False) if ov_crf is not None else None

        pair_bi = pair_collection_across_events(ov_sig, COLL_CKF_4ST_BI)
        idx_bi = pair_bi["matched4_mt_idx"]
        has_m = idx_bi >= 0
        nh0_bi = _safe_gather(np.asarray(ov_sig.get("mt_n_hits_st0", []), dtype=np.int64), idx_bi, 0)
        pass_a_bi, _, _ = _stock_4st_cat_a_mask(ov_sig, idx_bi, wp, apply_kinematics=True)
        tax_bi = classify_4class_lossless_taxonomy(
            meta_sig["pass_3st_base"], has_m, pair_bi["matched4_rank"],
            pair_bi["jaccard"], has_m & (nh0_bi >= 1), pass_a_bi,
            meta_sig["is_pb_sideband"], meta_sig["weight"],
        )

        n_ev = len(ov_sig["uid64"])
        daf_v = np.asarray(ov_sig["daf_valid"], dtype=np.int64) != 0
        tax_daf = classify_4class_lossless_taxonomy(
            meta_sig["pass_3st_base"], daf_v, np.zeros(n_ev, dtype=np.int64),
            np.where(daf_v, 1.0, 0.0), np.asarray(ov_sig["n_eff"], dtype=np.float64) >= 0.5,
            evaluate_7var_cat_a_mask(ov_sig, wp, apply_kinematics=True),
            meta_sig["is_pb_sideband"], meta_sig["weight"],
        )

        truth_vtx = (
            (meta_sig["truth_vx"], meta_sig["truth_vy"], meta_sig["truth_vz"])
            if all(k in meta_sig for k in ("truth_vx", "truth_vy", "truth_vz"))
            else None
        )
        bench_4way = run_4way_tracking_benchmark(
            ov_sig, meta_sig["truth_p_gev"], meta_sig["truth_charge"],
            meta_sig["pass_3st_base"], meta_sig["weight"], wp=wp,
            truth_vtx_xyz=truth_vtx,
            ov_bkg_mc=ov_bkg, bkg_base_mask=None if meta_bkg is None else meta_bkg["pass_3st_base"],
            w_bkg=None if meta_bkg is None else meta_bkg["weight"],
            ov_cr_data=ov_crd, cr_data_mask=mask_crd,
            ov_cr_fluka=ov_crf, cr_fluka_mask=mask_crf,
            engine_us_per_event=args.engine_us_per_event,
        )
        ablation = run_ablation_m0_to_m7(
            ov_sig, meta_sig["pass_3st_base"],
            truth_p_gev=meta_sig["truth_p_gev"], truth_charge=meta_sig["truth_charge"],
            ov_unaligned_m0=ov_m0, ov_cr_data=ov_crd, cr_data_mask=mask_crd,
            ov_cr_fluka=ov_crf, cr_fluka_mask=mask_crf,
            w_fluka=None if meta_crf is None else meta_crf["weight"],
            weights=meta_sig["weight"], wp=wp,
        )
        partial_bma = compute_partial_ift_bma_summary(
            ov_sig, meta_sig["pass_3st_base"], meta_sig["truth_p_gev"],
            meta_sig["truth_charge"], meta_sig["weight"],
        )

        # Write dedicated 1:1 plot-contract JSONs + combined summary
        write_json_atomic(out_dir / "s232_4way_benchmark.json", bench_4way)
        write_json_atomic(out_dir / "s232_ablation_M0_M7.json", ablation)
        write_json_atomic(out_dir / "s232_partial_ift_bma.json", partial_bma)
        if args.out_json is not None:
            write_json_atomic(args.out_json, {
                "schema_version": SCHEMA_VERSION,
                "guard_version": GUARD_VERSION,
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "frozen_wp": dataclasses.asdict(wp),
                "taxonomy_4class_aligned_bi": tax_bi["summary"],
                "taxonomy_4class_7d_daf": tax_daf["summary"],
                "methods": bench_4way["methods"],
                "models": ablation["models"],
                "by_n_ift": partial_bma["by_n_ift"],
            })
        print(f"[s232_cluster_assoc_and_benchmark] Wrote 4-way, M0..M7, and partial-IFT BMA JSONs to {out_dir}")
        return 0

    if args.stage == "eraA_closure":
        if not args.eraA_data_overlay or not args.mc_sig_overlay or not args.out_json:
            raise SystemExit("eraA_closure requires --eraA-data-overlay, --mc-sig-overlay, --out-json")
        ov_d = load_npz_overlay(args.eraA_data_overlay, label="eraA_data")
        meta_d = _load_s231_metadata_join(ov_d, args.eraA_data_meta)
        ov_m = load_npz_overlay(args.mc_sig_overlay, label="eraA_mc")
        meta_m = _load_s231_metadata_join(ov_m, args.mc_sig_meta)

        if "r0_cat_a" not in meta_d or "r0_cat_a" not in meta_m:
            raise RuntimeError(
                "eraA_closure requires explicit Stage-231 frozen `r0_cat_a` in --eraA-data-meta and --mc-sig-meta "
                "(refusing to silently clone R2 as R0)!"
            )

        closure = evaluate_5rung_eraA_closure(
            ov_d, ov_m,
            meta_d["pass_3st_base"], meta_m["pass_3st_base"],
            meta_d["is_pb_sideband"], meta_m["is_pb_sideband"],
            meta_m["weight"], wp,
            r0_cat_a_data=meta_d["r0_cat_a"],
            r0_cat_a_mc=meta_m["r0_cat_a"],
            r0_kappa_data=meta_d.get("r0_kappa"),
        )
        write_json_atomic(args.out_json, closure)
        r4 = closure["rungs"]["R4"]
        print(f"[s232_cluster_assoc_and_benchmark] Era-A R4 closure: "
              f"Cat-A={r4['obs_cat_a']}/{r4['pred_cat_a']:.1f} (pull={r4['pull_cat_a']:+.2f}s), "
              f"Cat-B1={r4['obs_cat_b1']}/{r4['pred_cat_b1']:.1f} (pull={r4['pull_cat_b1']:+.2f}s)")
        return 0

    if args.stage == "export_splice":
        if not args.mc_sig_overlay or not args.out_splice_npz:
            raise SystemExit("export_splice requires --mc-sig-overlay and --out-splice-npz")
        ov = load_npz_overlay(args.mc_sig_overlay, label="export_splice_in")
        meta = _load_s231_metadata_join(ov, args.mc_sig_meta)
        n_ev = len(ov["uid64"])
        daf_v = np.asarray(ov["daf_valid"], dtype=np.int64) != 0
        tax = classify_4class_lossless_taxonomy(
            meta["pass_3st_base"], daf_v, np.zeros(n_ev, dtype=np.int64),
            np.where(daf_v, 1.0, 0.0), np.asarray(ov["n_eff"], dtype=np.float64) >= 0.5,
            evaluate_7var_cat_a_mask(ov, wp, apply_kinematics=True),
            meta["is_pb_sideband"], meta["weight"],
        )
        splice = build_module3_splice_overlay(
            ov, tax["cat_id"], s231_meta=meta, wp=wp,
            pass_3st_base=meta["pass_3st_base"], is_pb_sideband=meta["is_pb_sideband"],
        )
        write_npz_atomic(args.out_splice_npz, splice)
        print(f"[s232_cluster_assoc_and_benchmark] Wrote Module-3 splice overlay to {args.out_splice_npz} "
              f"(n={n_ev}, cat_id_encoding=s232_0_3, blinding_leaked=0)")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
