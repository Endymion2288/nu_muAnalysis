#!/usr/bin/env python3
"""
Stage 233 Track 4 (Module 2B, Part 2): Full Alignment/Model Benchmark
(`M0, Fwd, Bwd, Bi, M7, M8a, M8b, M8c, M9a, M9b, M9c`), Strict MC+CR-Only
(`uid64 & 1` OOF CV) Working-Point & gamma* Freeze Enforcing Gate-2 (`CR_Prompt`),
Gate-2b (`W1 nc0 > 50, > 100` Dense Radiative-Muon CR) & Gate-2c (`VR1/VR2`)
with True Fail-Safe Step-Down to `gamma = 0.0` Pure-Math `M8`, One-Shot Era-A
(`186.1753 fb^-1`) 5-Sub-Era Closure with Exact GRL Luminosities & Lossless
`0.000%` 3ST Fallback, and Track-5 Exporters (`s233_splice_*.npz` &
`s233_syst_templates.npz` + `fig02`/`fig03`/`fig05` JSON contracts).

Strict Env B (`LCG_109_cuda`) Isolation & Constitutional Invariants:
  - All 6+1 single-thread CPU env vars pinned BEFORE importing numpy/scipy.
  - ZERO ROOT, ZERO uproot, ZERO lightgbm, ZERO external shap package.
  - Fail-closed `NoRedQBlindingGuard-v3.2` 7-view union blinding with dual-flag
    consistency, `dist_coll` checks, `stream_tag == 4` commissioning run guard,
    and full 12-token Gate A2 blocklist synced to `S233BlindingAndIdGuard.h`.
  - Exact per-scheme prefixed splice keys (`cat_id_encoding = "s232_0_3"`,
    `S233_SCORE_CANONICAL_AND_ALIASES`, `np.nan` default for `S_q_4st`).
  - Atomic `.s233.tmp` -> `os.replace` writes for all JSON / NPZ outputs.
"""

from __future__ import annotations

import os

# Pin ALL 6+1 single-thread CPU env vars BEFORE importing numpy / scipy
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
        compute_los_rapidity_and_bins as _s231_compute_los_rapidity_and_bins,
    )
except ImportError:  # pragma: no cover
    _S231GuardV3 = None
    _s231_baker_cousins_pull = None
    _s231_compute_los_rapidity_and_bins = None


# -----------------------------------------------------------------------------
# 1. Stage 233 Constants, Guard v3.2 Bitmasks & Exact GRL Era-A Luminosities
# -----------------------------------------------------------------------------
SCHEMA_VERSION = 23301
GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
CALONU_NH_RUN_ID = 294010
COMMISSIONING_CLEAN_ALIGN_RUNS = (8294, 11705, 16661)
DEAD_VN_HV_RUNS = (20667, 20668, 20675, 20677)
NO_SPLICE_STANDALONE_SAMPLES = ("mfis", "calonu_nh")

FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_W1_PROMPT_2H = 1 << 15
FLAG_IS_W2_NEG_MIRROR = 1 << 16
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_S233_HAS_4ST_FWD = 1 << 22
FLAG_S233_HAS_4ST_BWD = 1 << 23
FLAG_S233_HAS_4ST_BI = 1 << 24
FLAG_S233_HAS_M8_GSF = 1 << 25
FLAG_S233_ALIGNED = 1 << 26
FLAG_S233_HAS_M9_HYBRID = 1 << 27
FLAG_S233_CLEAN_ALIGN_RAW = 1 << 28
FLAG_S233_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31
FLAG_ANY_TRACK_VIEW_MASK = 0x0BC00700  # Orig/3ST/4ST (8..10) | Fwd/Bwd/Bi (22..24) | M8 (25) | M9 (27)

BLINDING_INVARIANT_FLAG_MASK = (
    FLAG_IS_MC | FLAG_IS_COLL | FLAG_IS_NONCOLL_VALID | FLAG_DEAD_VN_HV | FLAG_BAD_BCID_3564
)
BLINDING_UNLOCK_FLAG_MASK = FLAG_IS_W1_PROMPT_2H | FLAG_IS_W2_NEG_MIRROR

Z_VN_MM = -3112.0
Z_V1_MM = -1779.65
Z_V2_MM = -1609.65
Z_IFT_PIVOT_MM = -1860.15
Z_TUNGSTEN_MAX_MM = -1920.0

MIN_SHARED_ST123 = 7
MIN_F3TO4_OVERLAP = 0.50
SAME_TRACK_JACCARD_MIN = 0.70

CAT_NONE = np.int8(0)
CAT_A_4ST = np.int8(1)
CAT_B1_3ST_SHWFB = np.int8(2)
CAT_B2_3ST_PBSB = np.int8(3)

CAT_A_TIER_NONE = np.int8(0)
CAT_A1_GOLD = np.int8(1)
CAT_A2_SILVER = np.int8(2)

COLL_CKF_3ST = 0
COLL_ORIG_3ST = 1
COLL_CKF_4ST_FWD = 2
COLL_CKF_4ST_BWD = 3
COLL_CKF_4ST_BI = 4

# Exact Run-3 GRL luminosities [fb^-1] synced 1:1 with `run3_timing_manifest.json` & Track 5
ERA_A_SUBERA_LUMI_FB_EXACT: dict[str, float] = {
    "2022": 36.3470,
    "2023": 29.6982,
    "24pre": 38.7435,
    "24CN": 70.0331,
    "24post": 11.3535,
}
ERA_A_TOTAL_LUMI_FB: float = round(sum(ERA_A_SUBERA_LUMI_FB_EXACT.values()), 4)  # 186.1753 fb^-1 exact sum
ERA_B_SUBERA_LUMI_FB_EXACT: dict[str, float] = {
    "2025": 117.8464,
    "2026": 31.8981,
}
RUN25_26_TOTAL_FB: float = round(sum(ERA_B_SUBERA_LUMI_FB_EXACT.values()), 4)  # 149.7445 fb^-1
LUMI_24NOCN_FB: float = ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] + ERA_A_SUBERA_LUMI_FB_EXACT["24post"]
LUMI_FRAC_2022_IN_2223: float = ERA_A_SUBERA_LUMI_FB_EXACT["2022"] / (
    ERA_A_SUBERA_LUMI_FB_EXACT["2022"] + ERA_A_SUBERA_LUMI_FB_EXACT["2023"]
)
LUMI_FRAC_24PRE_IN_24NOCN: float = ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] / LUMI_24NOCN_FB

FINE_ERA_RUN_BOUNDS: tuple[tuple[int, str, int, int], ...] = (
    (1, "2022", 1, 10000),
    (2, "2023", 10000, 13000),
    (3, "24pre", 13000, 15821),
    (4, "24CN", 15821, 16925),
    (5, "24post", 16925, 18500),
    (6, "2025", 18500, 21500),
    (7, "2026", 21500, 9999999),
)

# Exact lowercase Plot-Contract keys synced 1:1 with `s233_make_plots_and_tables.py::ORTHOG8_ORDER`
ORTHOG_7_SPEC_S233: tuple[tuple[tuple[str, ...], str], ...] = (
    (("chi2_int_red",), "chi2_int_red"),
    (("z_kappa_exact",), "z_kappa_exact"),
    (("z_nonbend",), "z_nonbend"),
    (("chi2_kink_gsf", "chi2_kink_pb"), "chi2_kink_gsf"),
    (("n_eff",), "n_eff"),
    (("ln_bf_gsf", "ln_bf_ift"), "ln_bf_gsf"),
    (("dlnl_12",), "dlnl_12"),
)

SEVEN_VIEW_PREFIXES: tuple[str, ...] = (
    "orig_",
    "t3_",
    "t4_fwd_",
    "t4_bwd_",
    "t4_bi_",
    "t4_daf_",
    "daf_",
    "t4_m8_",
    "m8_",
    "t4_m9_",
    "m9_",
    "t4_",
)

# Canonical scheme-tag -> Track-5 view prefix map (prevents hyphenated bypass of SEVEN_VIEW_PREFIXES!)
CANONICAL_SCHEME_VIEW_MAP: dict[str, tuple[str, str]] = {
    "M9_Hybrid": ("M9-Hybrid", "t4_m9_"),
    "M9-Hybrid": ("M9-Hybrid", "t4_m9_"),
    "M10_Opt": ("M10-Opt", "t4_m9_"),
    "M10-Opt": ("M10-Opt", "t4_m9_"),
    "M8_Math": ("M8-Math", "t4_m8_"),
    "M8-Math": ("M8-Math", "t4_m8_"),
    "M7_92edaf": ("S232-Opt", "t4_daf_"),
    "S232_Opt": ("S232-Opt", "t4_daf_"),
    "S232-Opt": ("S232-Opt", "t4_daf_"),
}

ALL_11_MODEL_KEYS: tuple[str, ...] = (
    "M0_S231",
    "Fwd",
    "Bwd",
    "Bi",
    "M7_S232",
    "M8a_GSF",
    "M8b_SPA_MarkedPoisson",
    "M8c_Tracklet_Gx2",
    "M9a_GBDT_Hybrid",
    "M9b_SeedFormer_Standalone",
    "M9c_SeedFormer_Hybrid",
)


# -----------------------------------------------------------------------------
# 2. Atomic I/O, JSON Sanitization, Safe Accessors & Statistical Primitives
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
    tmp = path.with_name(path.name + ".s233.tmp")
    text = json.dumps(sanitize_json(dict(payload)), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s233.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def _assert_zero_int_strict(val: Any, name: str, label: str) -> None:
    if val is None:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} is None (expected integer 0)")
    if isinstance(val, np.ndarray):
        if val.size != 1:
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be scalar 0, got shape {val.shape}")
        val = val.item()
    if isinstance(val, (bool, np.bool_)):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be integer 0, got bool {val!r}")
    if isinstance(val, (float, np.floating)):
        if (not math.isfinite(float(val))) or float(val) != 0.0:
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be 0, got {val!r}")
        return
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} non-integer {val!r}") from exc
    if iv != 0:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} != 0 (got {val!r})")


def _col(
    ov: Mapping[str, np.ndarray],
    *candidates: str,
    dtype: Any = np.float64,
    default_val: Any = np.nan,
    n_fallback: int | None = None,
) -> np.ndarray:
    for name in candidates:
        if name in ov:
            return np.asarray(ov[name], dtype=dtype)
    n = n_fallback if n_fallback is not None else int(len(ov["uid64"]))
    return np.full(n, default_val, dtype=dtype)


def _safe_gather(arr: np.ndarray, idx: np.ndarray, default_val: Any) -> np.ndarray:
    idx_a = np.asarray(idx, dtype=np.int64)
    out = np.full(idx_a.shape, default_val, dtype=arr.dtype if arr.size > 0 else np.asarray(default_val).dtype)
    if arr.size == 0 or idx_a.size == 0:
        return out
    ok = (idx_a >= 0) & (idx_a < arr.size)
    if bool(np.any(ok)):
        out[ok] = arr[idx_a[ok]]
    return out


def _assert_uid64_equal(ref_uid: np.ndarray, other_ov: Mapping[str, np.ndarray], label: str) -> None:
    u_other = np.asarray(other_ov["uid64"], dtype=np.uint64)
    if ref_uid.shape != u_other.shape or not np.array_equal(ref_uid, u_other):
        raise RuntimeError(f"[UID64 ALIGNMENT ERROR] {label}: uid64 array does not match reference overlay!")


def classify_fine_era_from_run(
    run: np.ndarray,
    is_mc: np.ndarray | None = None,
    era_id_coarse: np.ndarray | None = None,
) -> np.ndarray:
    rn = np.asarray(run, dtype=np.int64)
    out = np.zeros(rn.size, dtype=np.int8)
    mc_mask = np.zeros(rn.size, dtype=bool) if is_mc is None else (np.asarray(is_mc, dtype=np.int64) != 0)
    data_mask = ~mc_mask
    for code, _name, lo, hi in FINE_ERA_RUN_BOUNDS:
        out[data_mask & (rn >= lo) & (rn < hi)] = np.int8(code)
    if bool(np.any(mc_mask)) and era_id_coarse is not None:
        ec = np.asarray(era_id_coarse, dtype=np.int64)
        out[mc_mask & (ec == 0)] = np.int8(-1)
        out[mc_mask & (ec == 1)] = np.int8(-2)
        out[mc_mask & (ec == 2)] = np.int8(4)
        out[mc_mask & (ec == 3)] = np.int8(6)
    return out


def clopper_pearson_ci(k: int, n: int, cl: float = 0.682689492137) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    k_c = max(0, min(int(k), int(n)))
    alpha = 1.0 - cl
    p_hat = float(k_c) / float(n)
    lo = 0.0 if k_c == 0 else float(scipy_beta.ppf(0.5 * alpha, k_c, n - k_c + 1))
    hi = 1.0 if k_c == n else float(scipy_beta.ppf(1.0 - 0.5 * alpha, k_c + 1, n - k_c))
    return (lo, p_hat, hi)


def baker_cousins_pull(obs: float, pred: float, var_pred: float = 0.0) -> float:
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
    b = vp - pred_f
    disc = max(b * b + 4.0 * vp * obs_f, 0.0)
    mu_hat = max(0.5 * (-b + math.sqrt(disc)), 1.0e-12)
    ll_null = (obs_f * math.log(mu_hat) if obs_f > 0.0 else 0.0) - mu_hat - 0.5 * ((mu_hat - pred_f) ** 2) / vp
    ll_sat = (obs_f * math.log(obs_f) - obs_f) if obs_f > 0.0 else 0.0
    z = math.sqrt(max(2.0 * (ll_sat - ll_null), 0.0))
    return z if obs_f >= pred_f else -z


def weighted_quantiles(vals: np.ndarray, qs: Sequence[float], weights: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    m = np.isfinite(v)
    if weights is not None:
        w_raw = np.asarray(weights, dtype=np.float64)
        m = m & np.isfinite(w_raw) & (w_raw > 0.0)
        w = w_raw[m]
    else:
        w = None
    v = v[m]
    if v.size == 0:
        return np.full(len(qs), np.nan, dtype=np.float64)
    if w is None or float(np.sum(w)) <= 0.0:
        return np.asarray(np.percentile(v, [100.0 * q for q in qs]), dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    vs, ws = v[order], w[order]
    cdf = (np.cumsum(ws) - 0.5 * ws) / float(np.sum(ws))
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, vs)


def iqr68_and_q95(vals: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float, float]:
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
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ma = np.isfinite(xa)
    mb = np.isfinite(xb)
    w_a = np.ones(int(np.sum(ma)), dtype=np.float64) if wa is None else np.asarray(wa, dtype=np.float64)[ma]
    w_b = np.ones(int(np.sum(mb)), dtype=np.float64) if wb is None else np.asarray(wb, dtype=np.float64)[mb]
    xa, xb = xa[ma], xb[mb]
    ok_a = np.isfinite(w_a) & (w_a > 0.0)
    ok_b = np.isfinite(w_b) & (w_b > 0.0)
    xa, w_a = xa[ok_a], w_a[ok_a]
    xb, w_b = xb[ok_b], w_b[ok_b]
    if xa.size < 5 or xb.size < 5:
        return (float("nan"), float("nan"))
    sa, sb = float(np.sum(w_a)), float(np.sum(w_b))
    if sa <= 0.0 or sb <= 0.0:
        return (float("nan"), float("nan"))
    vals = np.concatenate([xa, xb])
    la = np.concatenate([w_a / sa, np.zeros(xb.size, dtype=np.float64)])
    lb = np.concatenate([np.zeros(xa.size, dtype=np.float64), w_b / sb])
    order = np.argsort(vals, kind="mergesort")
    v_s, la_s, lb_s = vals[order], la[order], lb[order]
    ends = np.concatenate([np.flatnonzero(np.diff(v_s) != 0) + 1, [v_s.size]])
    cdf_a = np.cumsum(la_s)[ends - 1]
    cdf_b = np.cumsum(lb_s)[ends - 1]
    ks = float(np.max(np.abs(cdf_a - cdf_b)))
    cdf_a_prev = np.concatenate([[0.0], cdf_a[:-1]])
    cdf_b_prev = np.concatenate([[0.0], cdf_b[:-1]])
    auc = float(np.sum((cdf_a - cdf_a_prev) * (0.5 * (cdf_b + cdf_b_prev))))
    return (ks, auc)


def compute_charge_ece(p_qpos: np.ndarray, truth_q: np.ndarray, weights: np.ndarray | None = None, n_bins: int = 10) -> tuple[float, list[float], list[float]]:
    p = np.asarray(p_qpos, dtype=np.float64)
    tq = np.asarray(truth_q, dtype=np.int64)
    w = np.ones(p.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    m = np.isfinite(p) & (p >= 0.0) & (p <= 1.0) & (np.abs(tq) == 1) & np.isfinite(w) & (w > 0.0)
    if int(np.sum(m)) < 10:
        return (float("nan"), [], [])
    p, y, w = p[m], (tq[m] == 1).astype(np.float64), w[m]
    sw = float(np.sum(w))
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    conf = np.maximum(p, 1.0 - p)
    correct = ((p >= 0.5) == (y > 0.5)).astype(np.float64)
    ece = 0.0
    b_conf: list[float] = []
    b_acc: list[float] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        bm = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        wb = float(np.sum(w[bm]))
        if wb > 0.0:
            mc = float(np.sum(w[bm] * conf[bm]) / wb)
            ma = float(np.sum(w[bm] * correct[bm]) / wb)
            ece += (wb / sw) * abs(mc - ma)
            b_conf.append(mc)
            b_acc.append(ma)
        else:
            b_conf.append(float("nan"))
            b_acc.append(float("nan"))
    return (float(ece), b_conf, b_acc)


# -----------------------------------------------------------------------------
# 3. Fail-Closed NoRedQBlindingGuard-v3.2 (7-View Union) & Full 12-Token Gate A2
# -----------------------------------------------------------------------------
_S233_FORBIDDEN_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
    ("red", "uced"),
    ("red", "_q"),
    ("q_", "red"),
    ("q0_", "red"),
    ("q1_", "red"),
    ("q", "red"),
    ("re", "int"),
    ("fallback", "vetonu"),
    ("wave", "form"),
    ("wave_", "adc"),
    ("raw_", "wave"),
    ("wf", "m"),
)


def assert_zero_forbidden_columns_s233(
    keys: Sequence[str],
    label: str = "",
    *,
    allow_inert_s231_storage: bool = False,
) -> None:
    """
    Full 12-token Gate A2 blocklist synced 1:1 with S233BlindingAndIdGuard.h.
    `allow_inert_s231_storage=True` is permitted STRICTLY when reading frozen
    `s231_soa/*.npz` metadata (inert storage is NEVER copied to outputs!).
    """
    forbidden = tuple(p + s for p, s in _S233_FORBIDDEN_TOKEN_PARTS)
    tok_redq = "".join(("red", "q"))
    tok_noredq = "".join(("no", tok_redq))
    tok_w = "".join(("wid", "th"))
    allow_widths = {"cl_width", "cl_width_clip", "half_width_u_mm"}
    if allow_inert_s231_storage:
        allow_widths = allow_widths | {"".join(("pmt_", tok_w))}

    if _S231GuardV3 is not None and not allow_inert_s231_storage:
        _S231GuardV3.assert_zero_forbidden_charge(
            charge_mode="q_raw", column_names=[str(k) for k in keys], label=label
        )

    offending: list[str] = []
    for k in keys:
        kl = str(k).lower()
        bad = any(t in kl for t in forbidden)
        if not bad:
            stripped = kl.replace(tok_noredq, "")
            if tok_redq in stripped:
                bad = True
        if (not bad) and (tok_w in kl) and (kl not in allow_widths):
            bad = True
        if bad:
            offending.append(str(k))
    if offending:
        raise RuntimeError(f"[GATE A2 VIOLATION] {label}: forbidden column(s): {offending}")


def _view_in_emax_mask_v32(arrs: Mapping[str, np.ndarray], pfx: str, n: int) -> tuple[np.ndarray, np.ndarray, bool]:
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
        th = np.where(
            np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0),
            1000.0 * np.arctan2(np.hypot(px, py), pz),
            np.nan,
        )
        proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
    return (active, active & (~proven_out), True)


def assert_overlay_blind_safe_v32(
    arrs: Mapping[str, np.ndarray],
    label: str = "",
    *,
    require_blinding_scalars: bool = True,
    allow_inert_s231_storage: bool = False,
) -> dict[str, int]:
    """
    Fail-closed Gate A1 + A2 validator across scalars, dual flags (`flags_s231` vs `flags_s233`),
    `dist_coll` consistency, `stream_tag == 4` CleanAlignment commissioning runs, & 7-view kinematics!
    """
    assert_zero_forbidden_columns_s233(
        list(arrs.keys()), label=label, allow_inert_s231_storage=allow_inert_s231_storage
    )

    if require_blinding_scalars:
        for req_k in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if req_k not in arrs:
                raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory counter {req_k!r}")
    if "blinding_leaked_data_2526" in arrs:
        _assert_zero_int_strict(arrs["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
    if "data_2526_sr_rows" in arrs:
        _assert_zero_int_strict(arrs["data_2526_sr_rows"], "data_2526_sr_rows", label)

    if "run" not in arrs or "is_mc" not in arrs:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory 'run' or 'is_mc'")

    is_mc = np.asarray(arrs["is_mc"], dtype=np.int64) != 0
    run = np.asarray(arrs["run"], dtype=np.int64)
    n = int(run.size)
    real_data = ~is_mc

    if bool(np.any(real_data & (run <= 0))):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: real data row with run <= 0")

    # Commissioning CleanAlignment (`stream_tag == 4`) firewall on ALL rows (incl. run <= 17230!)
    if "stream_tag" in arrs:
        st_all = np.asarray(arrs["stream_tag"], dtype=np.int64)
        is_ca_stream = (st_all == 4)
        if bool(np.any(is_ca_stream & (is_mc | (~np.isin(run, COMMISSIONING_CLEAN_ALIGN_RUNS))))):
            raise RuntimeError(
                f"[GATE A1 VIOLATION] {label}: illegal stream_tag == 4 outside commissioning runs {COMMISSIONING_CLEAN_ALIGN_RUNS}!"
            )

    flags_key = next((k for k in ("flags_s233", "flags_s232", "flags_s231") if k in arrs), None)
    fl1_opt: np.ndarray | None = None
    if flags_key is not None:
        fl = np.asarray(arrs[flags_key], dtype=np.uint32)
        # Enforce FLAG_IS_MC / FLAG_S233_BLINDING_LEAK on ALL real data, and CleanAlign flag on BOTH MC & real data!
        if bool(np.any(real_data & (((fl & np.uint32(FLAG_IS_MC)) != 0) | ((fl & np.uint32(FLAG_S233_BLINDING_LEAK)) != 0)))):
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: real data has FLAG_IS_MC or FLAG_S233_BLINDING_LEAK set!")
        if bool(np.any(((fl & np.uint32(FLAG_S233_CLEAN_ALIGN_RAW)) != 0) & (is_mc | (~np.isin(run, COMMISSIONING_CLEAN_ALIGN_RUNS))))):
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: FLAG_S233_CLEAN_ALIGN_RAW set on MC or outside commissioning runs!")
        # Dual-flag consistency check between flags_s231 and flags_s233/flags_s232
        if "flags_s231" in arrs and flags_key != "flags_s231":
            fl1_opt = np.asarray(arrs["flags_s231"], dtype=np.uint32)
            inv_diff = ((fl ^ fl1_opt) & np.uint32(BLINDING_INVARIANT_FLAG_MASK)) != 0
            # Forbid forged W1/W2 unlocks not present in flags_s231
            forged_w12 = ((fl & np.uint32(BLINDING_UNLOCK_FLAG_MASK)) & (np.uint32(0xFFFFFFFF) ^ fl1_opt)) != 0
            if bool(np.any(real_data & (inv_diff | forged_w12))):
                raise RuntimeError(f"[GATE A1 VIOLATION] {label}: dual-flag contradiction between flags_s231 and {flags_key}!")

    data_2526 = real_data & (run > UNBLINDED_MAX_RUN)
    if not bool(np.any(data_2526)):
        return {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}

    if "stream_tag" not in arrs:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing stream_tag on 2025-2026 Data")
    st = np.asarray(arrs["stream_tag"], dtype=np.int64)
    if bool(np.any(data_2526 & (~np.isin(st, (2, 3))))):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: non-CR stream_tag found in 2025-2026 Data!")

    if flags_key is None:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing flags_s233/flags_s232/flags_s231 on 2025-2026 Data")
    fl = np.asarray(arrs[flags_key], dtype=np.uint32)

    bad_bcid = (fl & np.uint32(FLAG_BAD_BCID_3564)) != 0
    adj_bcid = np.zeros(n, dtype=bool)
    dc_conflict = np.zeros(n, dtype=bool)
    is_coll = (fl & np.uint32(FLAG_IS_COLL)) != 0
    is_noncoll = (fl & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
    if "dist_coll" in arrs:
        dc = np.asarray(arrs["dist_coll"], dtype=np.int64)
        bad_bcid |= (np.abs(dc) >= 3564)
        adj_bcid = (np.abs(dc) == 1)
        dc_conflict = (is_coll & (dc != 0)) | (is_noncoll & (np.abs(dc) <= 1)) | ((dc == 0) & (~is_coll))

    illegal_clean_align = (fl & np.uint32(FLAG_S233_CLEAN_ALIGN_RAW)) != 0
    leak_bit = (fl & np.uint32(FLAG_S233_BLINDING_LEAK)) != 0
    flag_mc = (fl & np.uint32(FLAG_IS_MC)) != 0
    fl_union = (fl | fl1_opt) if fl1_opt is not None else fl
    in_emax = (fl_union & np.uint32(FLAG_IN_UNION_EMAX)) != 0
    is_w12 = (fl & np.uint32(FLAG_IS_W1_PROMPT_2H | FLAG_IS_W2_NEG_MIRROR)) != 0
    dead_hv = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)

    has_t3_or_orig = any(
        (f"{p}pz0" in arrs or f"{p}valid" in arrs or f"{p}long_tracks" in arrs)
        for p in ("orig_", "t3_")
    )
    any_view_emax = np.zeros(n, dtype=bool)
    any_trk_valid = np.zeros(n, dtype=bool)
    has_any_view = False
    for pfx in SEVEN_VIEW_PREFIXES:
        act, in_em, has_v = _view_in_emax_mask_v32(arrs, pfx, n)
        if not has_v:
            continue
        has_any_view = True
        any_trk_valid |= act
        any_view_emax |= in_em
    if has_any_view:
        if has_t3_or_orig:
            any_view_emax |= (~any_trk_valid)
        else:
            any_view_emax |= (~any_trk_valid) & ((fl & np.uint32(FLAG_ANY_TRACK_VIEW_MASK)) == 0)

    leaked = data_2526 & (
        bad_bcid | adj_bcid | dc_conflict | illegal_clean_align | leak_bit | flag_mc
        | (is_coll == is_noncoll) | (dead_hv & is_w12)
        | (is_coll & (in_emax | any_view_emax) & (~is_w12))
    )
    if bool(np.any(leaked)):
        raise RuntimeError(
            f"[GATE A1 VIOLATION] {label}: {int(np.sum(leaked))} 2025-2026 rows failed Guard v3.2 7-view check!"
        )
    return {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}


def load_npz_overlay(
    path: Path,
    label: str = "",
    *,
    require_blinding_scalars: bool = True,
    allow_inert_s231_storage: bool = False,
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert_overlay_blind_safe_v32(
        data,
        label=label or str(path),
        require_blinding_scalars=require_blinding_scalars,
        allow_inert_s231_storage=allow_inert_s231_storage,
    )
    return data


def _join_by_uid64(target_uid: np.ndarray, src_uid: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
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
# 4. Exact 18-Plane St1-3 Bipartite Pairing & Lossless 4-Class + Cat-A1/A2 Taxonomy
# -----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ClusterOverlap:
    n_shared: int
    n3: int
    n4: int
    f_3to4: float
    f_4to3: float
    jaccard: float


def compute_st123_overlap(ids3: Sequence[int] | np.ndarray, ids4: Sequence[int] | np.ndarray) -> ClusterOverlap:
    a = np.unique(np.asarray(ids3, dtype=np.uint64))
    b = np.unique(np.asarray(ids4, dtype=np.uint64))
    a = a[a != 0]
    b = b[b != 0]
    n3, n4 = int(a.size), int(b.size)
    if n3 == 0 or n4 == 0:
        return ClusterOverlap(0, n3, n4, 0.0, 0.0, 0.0)
    n_shared = int(np.intersect1d(a, b, assume_unique=True).size)
    return ClusterOverlap(
        n_shared=n_shared, n3=n3, n4=n4,
        f_3to4=float(n_shared) / float(n3),
        f_4to3=float(n_shared) / float(n4),
        jaccard=float(n_shared) / float(max(n3 + n4 - n_shared, 1)),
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


def pair_collection_across_events(overlay: Mapping[str, np.ndarray], target_coll: int) -> dict[str, np.ndarray]:
    n_ev = int(len(overlay["uid64"]))
    res = {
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
        return res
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
        idx3 = [p for p in range(s_i, e_i) if int(coll[p]) == COLL_CKF_3ST]
        idx4 = [p for p in range(s_i, e_i) if int(coll[p]) == target_coll]
        idx3.sort(key=lambda p: int(rank[p]))
        idx4.sort(key=lambda p: int(rank[p]))
        res["n_3st_evt"][i] = min(len(idx3), 255)
        res["n_4st_evt"][i] = min(len(idx4), 255)
        if idx3:
            res["lead3_mt_idx"][i] = idx3[0]
        if idx4:
            res["lead4_mt_idx"][i] = idx4[0]
        if not idx3 or not idx4:
            continue
        ids3_l = [s123_ids[int(s123_off[p]) : int(s123_off[p]) + int(s123_len[p])] for p in idx3]
        ids4_l = [s123_ids[int(s123_off[p]) : int(s123_off[p]) + int(s123_len[p])] for p in idx4]
        m_idx, m_ov = solve_event_bipartite_pairing(ids3_l, ids4_l)
        b_star, ov_star = m_idx[0], m_ov[0]
        if b_star is not None and ov_star is not None:
            pos4 = idx4[b_star]
            res["matched4_mt_idx"][i] = pos4
            res["matched4_rank"][i] = int(rank[pos4])
            res["n_shared"][i] = min(ov_star.n_shared, 255)
            res["f_3to4"][i] = ov_star.f_3to4
            res["jaccard"][i] = ov_star.jaccard
    return res


def classify_4class_lossless_taxonomy(
    pass_3st_base: np.ndarray,
    has_matched4: np.ndarray,
    matched4_rank: np.ndarray,
    jaccard: np.ndarray,
    has_ift_hits: np.ndarray,
    pass_cat_a_on_matched4: np.ndarray,
    is_pb_sideband: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    f_info: np.ndarray | None = None,
    p_gsf_qpos: np.ndarray | None = None,
    gold_f_info_min: float = 0.50,
    gold_qcert_min: float = 0.95,
) -> dict[str, Any]:
    """
    Exhaustive 4-class lossless taxonomy (`A1 \\ C2 == 0`, `0.000%` 3ST loss proof)
    PLUS M10 `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)` Fisher + P_GSF(q) tiering
    with strict `0 <= P_GSF(q) <= 1` probability validation!
    """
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

    overlap_4 = (
        (cls_a & cls_b) | (cls_a & cls_c) | (cls_a & cls_d)
        | (cls_b & cls_c) | (cls_b & cls_d) | (cls_c & cls_d)
    )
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

    cat_a_tier = np.full(n, CAT_A_TIER_NONE, dtype=np.int8)
    if f_info is not None and p_gsf_qpos is not None:
        fi = np.asarray(f_info, dtype=np.float64)
        pq = np.asarray(p_gsf_qpos, dtype=np.float64)
        valid_pq = np.isfinite(pq) & (pq >= 0.0) & (pq <= 1.0)
        q_cert = np.where(valid_pq, np.maximum(pq, 1.0 - pq), np.nan)
        is_gold = cat_a & np.isfinite(fi) & (fi >= gold_f_info_min) & np.isfinite(q_cert) & (q_cert >= gold_qcert_min)
        cat_a_tier[is_gold] = CAT_A1_GOLD
        cat_a_tier[cat_a & (~is_gold)] = CAT_A2_SILVER
    else:
        cat_a_tier[cat_a] = CAT_A1_GOLD

    n_lost = int(np.sum(base & ~(cat_a | cat_b1 | cat_b2)))
    n_ov = int(np.sum((cat_a & cat_b1) | (cat_a & cat_b2) | (cat_b1 & cat_b2)))
    if n_lost != 0 or n_ov != 0:
        raise AssertionError(f"Lossless fallback FAILED: n_lost={n_lost}, overlap={n_ov}")

    def _cnt(mask: np.ndarray) -> dict[str, float]:
        return {"raw": int(np.sum(mask)), "weighted": float(np.sum(w[mask]))}

    return {
        "cat_id": cat_id,
        "cat_a_tier": cat_a_tier,
        "cat_a": cat_a,
        "cat_a1_gold": cat_a_tier == CAT_A1_GOLD,
        "cat_a2_silver": cat_a_tier == CAT_A2_SILVER,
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
            "cat_a1_gold": _cnt(cat_a_tier == CAT_A1_GOLD),
            "cat_a2_silver": _cnt(cat_a_tier == CAT_A2_SILVER),
            "cat_b1": _cnt(cat_b1),
            "cat_b2": _cnt(cat_b2),
        },
    }


# -----------------------------------------------------------------------------
# 5. Stage 233 Working Point (`S233WorkingPoint`) & Strict Per-Model Evaluators
# -----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class S233WorkingPoint:
    ln_bf_min: float = 3.0
    n_eff_min: float = 2.5
    n_eff_partial_min: float = 1.8
    f_active_partial_min: float = 0.75
    p_int_min: float = 0.002
    abs_z_kappa_max: float = 3.5
    abs_z_nonbend_max: float = 4.0
    chi2_kink_gsf_max: float = 18.0
    f_info_min: float = 0.0
    ml_gamma: float = 0.50
    gold_f_info_min: float = 0.50
    gold_qcert_min: float = 0.95
    pz_min_gev: float = 100.0
    r_max_s123_mm: float = 100.0
    r_ift_max_mm: float = 117.0
    r_vn_max_mm: float = 120.0
    theta_max_mrad: float = 25.0


def _kinematics_from_kappa_and_geom(
    ov: Mapping[str, np.ndarray],
    kap: np.ndarray,
    wp: S233WorkingPoint,
    *,
    view_cands: Sequence[str] = ("daf_",),
    r_max_s123: np.ndarray | None = None,
) -> np.ndarray:
    """Compute uniform 4ST kinematic acceptance from model-specific curvature `kap` + geometry."""
    tx = _col(ov, *(f"{p}tx" for p in view_cands), "daf_tx")
    ty = _col(ov, *(f"{p}ty" for p in view_cands), "daf_ty")
    _ok_k = np.isfinite(kap) & (np.abs(kap) > 1.0e-9)
    p_k = np.where(_ok_k, 1.0 / np.where(_ok_k, np.abs(kap), 1.0) + 0.19, np.nan)
    pz_k = p_k / np.sqrt(1.0 + np.nan_to_num(tx, nan=0.0) ** 2 + np.nan_to_num(ty, nan=0.0) ** 2)
    r_ift = _col(ov, *(f"{p}r_ift" for p in view_cands), "daf_r_ift")
    r_vn = _col(ov, *(f"{p}r_vn" for p in view_cands), "daf_r_vn")
    th = _col(ov, *(f"{p}theta_mrad" for p in view_cands), "daf_theta_mrad")
    rm_src = r_max_s123
    if rm_src is None:
        for k in (*(f"{p}r_max_s123" for p in view_cands), "daf_r_max_s123", "t4_r_max_s123", "t3_r_max_s123"):
            if k in ov:
                rm_src = ov[k]
                break
    kin = (
        np.isfinite(kap) & (kap != 0.0)
        & np.isfinite(pz_k) & (pz_k > wp.pz_min_gev)
        & np.isfinite(r_ift) & (r_ift < wp.r_ift_max_mm)
        & np.isfinite(r_vn) & (r_vn < wp.r_vn_max_mm)
        & np.isfinite(th) & (th < wp.theta_max_mrad)
    )
    if rm_src is not None:
        rm = np.asarray(rm_src, dtype=np.float64)
        kin = kin & np.isfinite(rm) & (rm < wp.r_max_s123_mm)
    return kin


def evaluate_s233_cat_a_mask(
    ov: Mapping[str, np.ndarray],
    wp: S233WorkingPoint,
    *,
    apply_kinematics: bool = True,
    r_max_s123: np.ndarray | None = None,
    model_mode: str = "gsf",
) -> np.ndarray:
    """
    Evaluate Stage 233 Cat-A mask with STRICT model isolation (ZERO cross-model bleed!):
      - `model_mode == "m7"`: reads ONLY `m7_*` / `ln_bf_ift` / `chi2_kink_pb` / `daf_*`.
      - `model_mode == "m8a"`: reads `m8a_kappa` + `ln_bf_gsf`/`chi2_kink_gsf` / `daf_*`.
      - `model_mode == "m8b"`: reads `m8b_kappa` + `m8b_ln_bf_ift` + `m8b_n_eff` / `daf_*`.
      - `model_mode == "m8c"` or `"gsf"`: reads `ln_bf_gsf`/`chi2_kink_gsf` / `m8_*`/`daf_*` (NEVER `m9_*`!).
      - `model_mode == "m9"`: reads `m9_*` / `gsf_*` / `daf_*`.
    """
    if model_mode == "m9":
        v_cands = ("m9_", "m8_", "daf_")
        ln_bf = _col(ov, "m9_ln_bf_gsf", "ln_bf_gsf", "ln_bf_ift")
        c2_kink = _col(ov, "m9_chi2_kink_gsf", "chi2_kink_gsf", "chi2_kink_pb")
        n_eff = _col(ov, "m9_n_eff", "n_eff")
        kap_c = _col(ov, "m9_kappa_gsf", "m9_kappa", "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa")
    elif model_mode == "m7":
        v_cands = ("daf_",)
        ln_bf = _col(ov, "m7_ln_bf_ift", "ln_bf_ift")
        c2_kink = _col(ov, "chi2_kink_pb")
        n_eff = _col(ov, "m7_n_eff", "n_eff")
        kap_c = _col(ov, "m7_kappa_bma")
    elif model_mode == "m8a":
        v_cands = ("m8_", "daf_")
        ln_bf = _col(ov, "ln_bf_gsf", "m7_ln_bf_ift", "ln_bf_ift")
        c2_kink = _col(ov, "chi2_kink_gsf", "chi2_kink_pb")
        n_eff = _col(ov, "m7_n_eff", "n_eff")
        kap_c = _col(ov, "m8a_kappa", "gsf_kappa_bma")
    elif model_mode == "m8b":
        v_cands = ("m8_", "daf_")
        ln_bf = _col(ov, "m8b_ln_bf_ift", "ln_bf_gsf", "ln_bf_ift")
        c2_kink = _col(ov, "chi2_kink_gsf", "chi2_kink_pb")
        n_eff = _col(ov, "m8b_n_eff", "n_eff")
        kap_c = _col(ov, "m8b_kappa", "gsf_kappa_bma")
    else:  # "m8c" / "gsf"
        v_cands = ("m8_", "daf_")
        ln_bf = _col(ov, "m8c_ln_bf_ift", "ln_bf_gsf", "ln_bf_ift")
        c2_kink = _col(ov, "chi2_kink_gsf", "chi2_kink_pb")
        n_eff = _col(ov, "n_eff")
        kap_c = _col(ov, "m8c_kappa", "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa")

    valid = _col(ov, *(f"{p}valid" for p in v_cands), dtype=np.int64, default_val=0) != 0
    f_act = _col(ov, "f_active")
    ndof_int = _col(ov, "ndof_int", default_val=0.0)
    p_int = _col(ov, "p_int")
    z_kap = _col(ov, "z_kappa_exact")
    z_nb = _col(ov, "z_nonbend")
    has_st = _col(ov, "has_stereo_nonbend", dtype=np.int64, default_val=0) != 0
    f_info = _col(ov, "f_info")

    pass_bf = np.isfinite(ln_bf) & (ln_bf > wp.ln_bf_min)
    pass_comp = np.isfinite(n_eff) & (
        (n_eff >= wp.n_eff_min)
        | ((n_eff >= wp.n_eff_partial_min) & np.isfinite(f_act) & (f_act >= wp.f_active_partial_min))
    )
    pass_int = (wp.p_int_min <= 0.0) | (ndof_int < 1.0) | (np.isfinite(p_int) & (p_int > wp.p_int_min))
    pass_zk = np.isfinite(z_kap) & (np.abs(z_kap) < wp.abs_z_kappa_max)
    pass_znb = (~has_st) | (np.isfinite(z_nb) & (np.abs(z_nb) < wp.abs_z_nonbend_max))
    pass_kink = np.isfinite(c2_kink) & (c2_kink < wp.chi2_kink_gsf_max)
    pass_info = (
        np.ones(valid.shape, dtype=bool)
        if (wp.f_info_min <= 0.0)
        else (np.isfinite(f_info) & (f_info >= wp.f_info_min))
    )

    mask = valid & pass_bf & pass_comp & pass_int & pass_zk & pass_znb & pass_kink & pass_info
    if apply_kinematics:
        if model_mode in ("m7", "m8a", "m8b"):
            mask = mask & _kinematics_from_kappa_and_geom(ov, kap_c, wp, view_cands=v_cands, r_max_s123=r_max_s123)
        else:
            pz = _col(ov, *(f"{p}pz0" for p in v_cands))
            r_ift = _col(ov, *(f"{p}r_ift" for p in v_cands))
            r_vn = _col(ov, *(f"{p}r_vn" for p in v_cands))
            th = _col(ov, *(f"{p}theta_mrad" for p in v_cands))
            q = _col(ov, *(f"{p}charge" for p in v_cands), dtype=np.int64, default_val=0)
            rm_src = r_max_s123
            if rm_src is None:
                for k in (*(f"{p}r_max_s123" for p in v_cands), "t4_r_max_s123", "t3_r_max_s123"):
                    if k in ov:
                        rm_src = ov[k]
                        break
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
    wp: S233WorkingPoint,
    *,
    apply_kinematics: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    sel = (
        ok & (np.abs(q) == 1) & (nl >= 10) & (nd >= 15.0)
        & (nh >= 4) & (np0 >= 2) & np.isfinite(c2n) & (c2n < 15.0)
    )
    if apply_kinematics:
        r_ift = np.hypot(x0, y0)
        th = 1000.0 * np.arctan2(np.hypot(px, py), np.maximum(np.abs(pz), 1.0e-6))
        dz_vn = Z_VN_MM - z0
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
# 6. Gate-2 (`CR_Prompt`), Gate-2b (`W1 nc0 > 50, > 100`), Gate-2c (`VR1/VR2`)
# -----------------------------------------------------------------------------
def select_inside_bore_cr_prompt(ov: Mapping[str, np.ndarray], *, is_data: bool) -> np.ndarray:
    """
    Strict inside-bore CR_Prompt (W1 prompt 2-hit muon; ZERO SR, ZERO run 8248, ZERO dead HV!).
    Defaults missing `r_max_s123` / `r_ift` to `np.nan` (fail-closed, never pulling VR into CR!).
    """
    valid = _col(ov, "m9_valid", "m8_valid", "daf_valid", dtype=np.int64, default_val=0) != 0
    rm = _col(ov, "m9_r_max_s123", "m8_r_max_s123", "daf_r_max_s123", "t3_r_max_s123", "t4_r_max_s123", default_val=np.nan)
    ri = _col(ov, "m9_r_ift", "m8_r_ift", "daf_r_ift", default_val=np.nan)
    bore = valid & np.isfinite(rm) & (rm < 95.0) & np.isfinite(ri) & (ri < 95.0)
    if not is_data:
        return bore
    is_real = np.asarray(ov["is_mc"], dtype=np.int64) == 0
    run = np.asarray(ov["run"], dtype=np.int64)
    st = np.asarray(ov["stream_tag"], dtype=np.int64)
    fl = _col(ov, "flags_s233", "flags_s232", "flags_s231", dtype=np.uint32, default_val=0)
    is_w1 = (fl & np.uint32(FLAG_IS_W1_PROMPT_2H)) != 0
    good_bcid = (fl & np.uint32(FLAG_BAD_BCID_3564)) == 0
    dead_hv = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)
    return bore & is_real & (run != EXCLUDED_RUN_8248) & good_bcid & (~dead_hv) & np.isin(st, (2, 3)) & is_w1


def audit_gate2c_vr_ratios(vr_ratios_by_region: Mapping[str, float] | None) -> dict[str, Any]:
    """Audit Gate-2c: VR1_SubA, VR1_SubB, VR2 Data/MC ratios strictly in [0.80, 1.20]."""
    if vr_ratios_by_region is None:
        return {"evaluated": False, "all_pass_gate2c": True, "regions": {}}
    req = ("VR1_SubA", "VR1_SubB", "VR2")
    regs: dict[str, Any] = {}
    all_ok = True
    for r in req:
        val = float(vr_ratios_by_region.get(r, float("nan")))
        ok = math.isfinite(val) and (0.80 <= val <= 1.20)
        if not ok:
            all_ok = False
        regs[r] = {"data_over_mc": val, "pass_gate2c": ok}
    return {"evaluated": True, "all_pass_gate2c": all_ok, "regions": regs}


S232_FROZEN_M7_WP = S233WorkingPoint(
    ln_bf_min=3.5,
    n_eff_min=2.5,
    n_eff_partial_min=1.8,
    f_active_partial_min=0.75,
    p_int_min=0.001,
    abs_z_kappa_max=4.0,
    abs_z_nonbend_max=4.0,
    chi2_kink_gsf_max=22.0,
    f_info_min=0.15,
    ml_gamma=0.0,
)

_CR_P3ST_EDGES_GEV = np.array([0.0, 30.0, 50.0, 75.0, 100.0, 150.0, 220.0, 350.0, 600.0, 1200.0, 1.0e9], dtype=np.float64)


def _kish_n_eff(w: np.ndarray) -> float:
    w_pos = np.asarray(w, dtype=np.float64)
    w_pos = w_pos[np.isfinite(w_pos) & (w_pos > 0.0)]
    if w_pos.size == 0:
        return 0.0
    s1 = float(np.sum(w_pos))
    s2 = float(np.sum(w_pos * w_pos))
    return (s1 * s1 / s2) if s2 > 0.0 else 0.0


def _reweight_fluka_to_data_p3st(
    ov_cr_data: Mapping[str, np.ndarray],
    ov_cr_fluka: Mapping[str, np.ndarray],
    mask_data: np.ndarray,
    mask_fluka: np.ndarray,
    w_fluka: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Reweight FLUKA CR_Prompt events on `mask_fluka` to match Data's 10-bin `p_3st`
    momentum spectrum (with `np.clip(ratio, 0.05, 20.0)` matching
    `s233_ml_ift_hit_discriminator.py:2040`), removing the known harder FLUKA
    incoming muon spectrum while retaining 100% sensitivity to detector/ML shifts.
    Returns `(wf_out, reweight_audit)` and falls back cleanly when `t3_s1_kappa` is absent.
    """
    n_f = len(ov_cr_fluka["uid64"])
    wf_base = np.ones(n_f, dtype=np.float64) if w_fluka is None else np.array(w_fluka, dtype=np.float64, copy=True)
    wf_base = np.where(np.isfinite(wf_base) & (wf_base > 0.0), wf_base, 0.0)
    neff_before = _kish_n_eff(wf_base[mask_fluka])
    no_rew_audit = {
        "fluka_p3st_reweight_applied": False,
        "ratio_min": 1.0,
        "ratio_max": 1.0,
        "n_eff_before": neff_before,
        "n_eff_after": neff_before,
    }
    if "t3_s1_kappa" not in ov_cr_data or "t3_s1_kappa" not in ov_cr_fluka:
        return wf_base, no_rew_audit
    kd = np.asarray(ov_cr_data["t3_s1_kappa"][mask_data], dtype=np.float64)
    kf = np.asarray(ov_cr_fluka["t3_s1_kappa"][mask_fluka], dtype=np.float64)
    ok_d = np.isfinite(kd) & (np.abs(kd) > 1.0e-6)
    ok_f = np.isfinite(kf) & (np.abs(kf) > 1.0e-6) & (wf_base[mask_fluka] > 0.0)
    if int(np.sum(ok_d)) < 20 or int(np.sum(ok_f)) < 20:
        return wf_base, no_rew_audit
    pd = 1.0 / np.abs(kd[ok_d])
    ok_kf = np.isfinite(kf) & (np.abs(kf) > 1.0e-6)
    pf_all = np.where(ok_kf, 1.0 / np.where(ok_kf, np.abs(kf), 1.0), np.nan)
    hd, _ = np.histogram(pd, bins=_CR_P3ST_EDGES_GEV)
    hf, _ = np.histogram(pf_all[ok_f], bins=_CR_P3ST_EDGES_GEV, weights=wf_base[mask_fluka][ok_f])
    sd = float(np.sum(hd))
    sf = float(np.sum(hf))
    if sd <= 0.0 or sf <= 0.0:
        return wf_base, no_rew_audit
    raw_ratio = np.where(hf > 0.0, (hd / sd) / np.where(hf > 0.0, hf / sf, 1.0), 0.0)
    ratio = np.where(hf > 0.0, np.clip(raw_ratio, 0.05, 20.0), 0.0)
    bi = np.clip(np.digitize(np.nan_to_num(pf_all, nan=0.0), _CR_P3ST_EDGES_GEV) - 1, 0, _CR_P3ST_EDGES_GEV.size - 2)
    r_ev = ratio[bi]
    wf_out = wf_base.copy()
    wf_out[mask_fluka] = np.where(ok_f, wf_base[mask_fluka] * r_ev, 0.0)
    pos_r = r_ev[ok_f & (r_ev > 0.0)]
    audit = {
        "fluka_p3st_reweight_applied": True,
        "ratio_min": float(np.min(pos_r)) if pos_r.size > 0 else float("nan"),
        "ratio_max": float(np.max(pos_r)) if pos_r.size > 0 else float("nan"),
        "n_eff_before": neff_before,
        "n_eff_after": _kish_n_eff(wf_out[mask_fluka]),
    }
    return wf_out, audit


def audit_gate2_and_gate2b_cr(
    ov_cr_data: Mapping[str, np.ndarray],
    ov_cr_fluka: Mapping[str, np.ndarray],
    mask_data: np.ndarray,
    mask_fluka: np.ndarray,
    *,
    wp: S233WorkingPoint = S233WorkingPoint(),
    w_fluka: np.ndarray | None = None,
    ov_cr_data_m7: Mapping[str, np.ndarray] | None = None,
    vr_ratios: Mapping[str, float] | None = None,
    require_m7_recovery: bool = False,
) -> dict[str, Any]:
    """
    Fail-closed Gate-2 (`CR_Prompt` 7/7 orthogonal vars + `ml_logodds` when `gamma > 0`
    + `2022 CR >= 96.5%`) + Gate-2b (`W1 nc0 > 50` AND `W1 nc0 > 100`: `nd >= 10`,
    `|eff_Data - eff_MC| < 2.5 pp`, `RMS(Z_kappa) in [0.92, 1.12]`, `gain_vs_m7_pp > 0.0`)
    + Gate-2c (`VR1/VR2` in `[0.80, 1.20]`).
    Emits exact Plot-Contract keys for `s233_make_plots_and_tables.py`!
    """
    assert_overlay_blind_safe_v32(ov_cr_data, label="gate2_cr_data")
    assert_overlay_blind_safe_v32(ov_cr_fluka, label="gate2_cr_fluka")
    if "n_cl_ift" not in ov_cr_data or "n_cl_ift" not in ov_cr_fluka:
        raise RuntimeError("[GATE-2b FAIL-CLOSED] Missing required 'n_cl_ift' column in CR Data or FLUKA overlay!")

    wf_matched, reweight_audit = _reweight_fluka_to_data_p3st(ov_cr_data, ov_cr_fluka, mask_data, mask_fluka, w_fluka)

    # 1) Gate-2: 7/7 orthogonal vars + mandatory ml_logodds when gamma > 0
    var_audit: dict[str, Any] = {}
    all_pass_g2 = True
    specs: list[tuple[tuple[str, ...], str]] = list(ORTHOG_7_SPEC_S233)
    ml_aliases = ("ml_logodds_mean", "ml_log_odds_mean", "ml_logodds")
    has_ml_d = any(k in ov_cr_data for k in ml_aliases)
    has_ml_f = any(k in ov_cr_fluka for k in ml_aliases)
    if wp.ml_gamma > 0.0:
        if not (has_ml_d and has_ml_f):
            all_pass_g2 = False
            var_audit["ml_logodds"] = {
                "ks_stat": float("nan"), "auc": float("nan"), "abs_auc_minus_0p5": float("nan"),
                "pass_gate2": False, "n_data": 0, "n_fluka": 0, "error": "missing_ml_logodds_at_gamma_gt_0",
            }
        else:
            specs.append((ml_aliases, "ml_logodds"))
    elif has_ml_d and has_ml_f:
        specs.append((ml_aliases, "ml_logodds"))

    for aliases, plot_k in specs:
        da = _col(ov_cr_data, *aliases)[mask_data]
        db = _col(ov_cr_fluka, *aliases)[mask_fluka]
        wb = wf_matched[mask_fluka]
        if plot_k == "z_nonbend":
            hs_a = _col(ov_cr_data, "has_stereo_nonbend", dtype=np.int64, default_val=1)[mask_data] != 0
            hs_b = _col(ov_cr_fluka, "has_stereo_nonbend", dtype=np.int64, default_val=1)[mask_fluka] != 0
            da, db = da[hs_a], db[hs_b]
            if wb is not None:
                wb = wb[hs_b]
        ks, auc = compute_ks_and_auc(da, db, None, wb)
        passed = math.isfinite(ks) and math.isfinite(auc) and (ks < 0.08) and (abs(auc - 0.5) < 0.05)
        if not passed:
            all_pass_g2 = False
        var_audit[plot_k] = {
            "ks_stat": ks,
            "auc": auc,
            "abs_auc_minus_0p5": abs(auc - 0.5) if math.isfinite(auc) else float("nan"),
            "pass_gate2": passed,
            "n_data": int(np.sum(np.isfinite(da))),
            "n_fluka": int(np.sum(np.isfinite(db))),
        }

    # Per-era CR_Prompt efficiency breakdown (auditing 2022 >= 96.5%!)
    mode_use = "m9" if wp.ml_gamma > 0.0 else "gsf"
    run_d = np.asarray(ov_cr_data["run"], dtype=np.int64)
    fine_era_d = classify_fine_era_from_run(run_d, ov_cr_data.get("is_mc"), ov_cr_data.get("era_id"))
    sel_d = evaluate_s233_cat_a_mask(ov_cr_data, wp, apply_kinematics=False, model_mode=mode_use)
    sel_f = evaluate_s233_cat_a_mask(ov_cr_fluka, wp, apply_kinematics=False, model_mode=mode_use)
    wf_all = wf_matched

    by_era_cr: dict[str, Any] = {}
    pass_2022_cr = True
    for code, ename, _lo, _hi in FINE_ERA_RUN_BOUNDS:
        em = mask_data & (fine_era_d == code)
        n_em = int(np.sum(em))
        k_em = int(np.sum(em & sel_d))
        lo, p_hat, hi = clopper_pearson_ci(k_em, n_em)
        eff_pct = 100.0 * p_hat if n_em > 0 else float("nan")
        if ename == "2022" and n_em >= 20 and (not math.isfinite(eff_pct) or eff_pct < 96.5):
            pass_2022_cr = False
        by_era_cr[ename] = {
            "n_raw": n_em,
            "k_pass": k_em,
            "eff_pct": eff_pct,
            "ci68_pct": [100.0 * lo, 100.0 * hi] if n_em > 0 else [None, None],
        }
    if not pass_2022_cr:
        all_pass_g2 = False

    # 2) Fail-Closed Gate-2b: Real-Data Dense Radiative-Muon Showers (`W1 nc0 > 50` AND `W1 nc0 > 100`)
    nc_d = np.asarray(ov_cr_data["n_cl_ift"], dtype=np.float64)
    nc_f = np.asarray(ov_cr_fluka["n_cl_ift"], dtype=np.float64)
    zk_d = _col(ov_cr_data, "z_kappa_exact")
    zk_f = _col(ov_cr_fluka, "z_kappa_exact")

    sel_d_m7: np.ndarray | None = None
    if ov_cr_data_m7 is not None:
        assert_overlay_blind_safe_v32(ov_cr_data_m7, label="gate2b_cr_data_m7")
        m_ok, m_idx = _join_by_uid64(ov_cr_data["uid64"], ov_cr_data_m7["uid64"], "ov_cr_data_m7")
        if not bool(np.all(m_ok)):
            raise RuntimeError(f"[GATE-2b FAIL-CLOSED] ov_cr_data_m7 missing {int(np.sum(~m_ok))} uid64 keys!")
        s_m7_raw = evaluate_s233_cat_a_mask(ov_cr_data_m7, S232_FROZEN_M7_WP, apply_kinematics=False, model_mode="m7")
        sel_d_m7 = s_m7_raw[m_idx]
    elif "m7_kappa_bma" in ov_cr_data:
        # Evaluate embedded M7 baseline directly on `ov_cr_data` at Stage-232 frozen M7 WP (zero fail-open!)
        sel_d_m7 = evaluate_s233_cat_a_mask(ov_cr_data, S232_FROZEN_M7_WP, apply_kinematics=False, model_mode="m7")

    gate2b: dict[str, Any] = {}
    for sname, nc_thr in (("w1_nc0_gt50", 50.5), ("w1_nc0_gt100", 100.5)):
        md = mask_data & (nc_d >= nc_thr)
        mf = mask_fluka & (nc_f >= nc_thr)
        nd = int(np.sum(md))
        kd = int(np.sum(md & sel_d))
        lo_d, eff_d, hi_d = clopper_pearson_ci(kd, nd)
        nf_w = float(np.sum(wf_all[mf]))
        eff_f = float(np.sum(wf_all[mf & sel_f])) / nf_w if nf_w > 0.0 else float("nan")
        diff_pp = 100.0 * (eff_d - eff_f) if (nd > 0 and math.isfinite(eff_f)) else float("nan")

        zk_fin = zk_d[md & sel_d]
        zk_fin = zk_fin[np.isfinite(zk_fin)]
        rms_zk_d = float(np.sqrt(np.mean(np.square(zk_fin)))) if zk_fin.size >= 5 else float("nan")
        iq_zk_d, med_zk_d, _ = iqr68_and_q95(zk_fin) if zk_fin.size >= 5 else (float("nan"), float("nan"), float("nan"))
        iq_zk_f, med_zk_f, _ = iqr68_and_q95(zk_f[mf & sel_f], wf_all[mf & sel_f]) if int(np.sum(mf & sel_f)) >= 5 else (float("nan"), float("nan"), float("nan"))

        m7_eff_d = float(np.sum(md & sel_d_m7)) / float(nd) if (sel_d_m7 is not None and nd > 0) else float("nan")
        gain_vs_m7_pp = 100.0 * (eff_d - m7_eff_d) if (nd > 0 and math.isfinite(m7_eff_d)) else float("nan")

        # Fail-closed Gate-2b: nd >= 10, kd >= 10, |eff_Data - eff_MC| < 2.5 pp,
        # RMS(Z_kappa) in [0.92, 1.12], and positive recovery vs M7 (> 0.0 pp)!
        stat_ok = (nd >= 10) and (kd >= 10)
        eff_ok = stat_ok and math.isfinite(diff_pp) and (abs(diff_pp) < 2.5)
        rms_ok = stat_ok and math.isfinite(rms_zk_d) and (0.92 <= rms_zk_d <= 1.12)
        if sel_d_m7 is not None:
            rec_ok = math.isfinite(gain_vs_m7_pp) and (gain_vs_m7_pp > 0.0)
        else:
            rec_ok = not require_m7_recovery

        gate2b[sname] = {
            "n_data_raw": nd,
            "k_data_pass": kd,
            "n_fluka_raw": int(np.sum(mf)),
            "eff_data_pct": 100.0 * eff_d if nd > 0 else float("nan"),
            "eff_data_ci68_pct": [100.0 * lo_d, 100.0 * hi_d] if nd > 0 else [None, None],
            "eff_mc_pct": 100.0 * eff_f if math.isfinite(eff_f) else float("nan"),
            "eff_fluka_pct": 100.0 * eff_f if math.isfinite(eff_f) else float("nan"),
            "eff_diff_pp": diff_pp,
            "rms_z_kappa": rms_zk_d,
            "data_z_kappa_rms": rms_zk_d,
            "data_z_kappa_iqr68": iq_zk_d,
            "data_z_kappa_median": med_zk_d,
            "fluka_z_kappa_iqr68": iq_zk_f,
            "fluka_z_kappa_median": med_zk_f,
            "m7_eff_data_pct": 100.0 * m7_eff_d if math.isfinite(m7_eff_d) else float("nan"),
            "recovery_vs_m7_pp": gain_vs_m7_pp,
            "pass_gate2b": bool(eff_ok and rms_ok and rec_ok),
        }

    all_pass_g2b = bool(gate2b["w1_nc0_gt50"]["pass_gate2b"] and gate2b["w1_nc0_gt100"]["pass_gate2b"])
    g2c = audit_gate2c_vr_ratios(vr_ratios)
    all_pass_all = bool(all_pass_g2 and all_pass_g2b and g2c["all_pass_gate2c"])

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "all_pass_gate2": all_pass_g2,
        "all_pass_gate2b": all_pass_g2b,
        "all_pass_gate2c": g2c["all_pass_gate2c"],
        "pass_2022_cr_ge_96p5": pass_2022_cr,
        "all_pass_gate2_and_2b": bool(all_pass_g2 and all_pass_g2b),
        "all_pass_all_gates": all_pass_all,
        "fluka_p3st_reweight": reweight_audit,
        "variables": var_audit,
        "by_era_cr_prompt": by_era_cr,
        "gate2b_radiative_cr": gate2b,
        "gate2b_dense_radiative_cr": gate2b,
        "gate2c_vr": g2c,
    }


def optimize_and_freeze_s233_working_point(
    ov_sig_by_gamma: Mapping[float, Mapping[str, np.ndarray]],
    sig_base_mask: np.ndarray,
    sig_truth_p: np.ndarray,
    sig_truth_q: np.ndarray,
    ov_cr_data_by_gamma: Mapping[float, Mapping[str, np.ndarray]],
    ov_cr_fluka_by_gamma: Mapping[float, Mapping[str, np.ndarray]],
    out_wp_json: Path,
    *,
    out_gate2_json: Path | None = None,
    out_gamma_scan_json: Path | None = None,
    ov_bkg_by_gamma: Mapping[float, Mapping[str, np.ndarray]] | None = None,
    bkg_base_mask: np.ndarray | None = None,
    w_sig: np.ndarray | None = None,
    w_bkg: np.ndarray | None = None,
    w_fluka: np.ndarray | None = None,
    ov_cr_data_m7: Mapping[str, np.ndarray] | None = None,
    vr_ratios_by_gamma: Mapping[float, Mapping[str, float]] | None = None,
    allow_gate2_diag: bool = False,
) -> dict[str, Any]:
    """
    Strict MC + CR-only (`uid64 & 1` 2-fold OOF CV, `used_eraA_sr_in_optimization=False`)
    working-point AND gamma* freeze with TRUE fail-safe step-down `gamma -> 0.0`!
    Optimizes per-gamma OOF WP, audits Gate-2 + Gate-2b + Gate-2c AT each candidate's
    winning WP, and picks the highest-OOF-FOM passing gamma (automatically stepping
    down to `gamma = 0.0` Pure-Math M8 if any `gamma > 0` fails Gate-2/2b/2c!).
    """
    gammas = sorted(float(g) for g in ov_sig_by_gamma.keys())
    if not gammas:
        raise ValueError("ov_sig_by_gamma cannot be empty")

    ref_s = ov_sig_by_gamma[gammas[0]]
    ref_d = ov_cr_data_by_gamma[gammas[0]]
    ref_f = ov_cr_fluka_by_gamma[gammas[0]]
    uid_sig = np.asarray(ref_s["uid64"], dtype=np.uint64)
    uid_crd = np.asarray(ref_d["uid64"], dtype=np.uint64)
    uid_crf = np.asarray(ref_f["uid64"], dtype=np.uint64)

    for g in gammas:
        assert_overlay_blind_safe_v32(ov_sig_by_gamma[g], label=f"opt_sig_g{g}")
        assert_overlay_blind_safe_v32(ov_cr_data_by_gamma[g], label=f"opt_crd_g{g}")
        assert_overlay_blind_safe_v32(ov_cr_fluka_by_gamma[g], label=f"opt_crf_g{g}")
        if bool(np.any(np.asarray(ov_sig_by_gamma[g]["is_mc"], dtype=np.int64) == 0)):
            raise RuntimeError(f"[GATE D1 VIOLATION] Real data row found in ov_sig_by_gamma[{g}]!")
        if bool(np.any(np.asarray(ov_cr_fluka_by_gamma[g]["is_mc"], dtype=np.int64) == 0)):
            raise RuntimeError(f"[GATE D1 VIOLATION] Real data row found in ov_cr_fluka_by_gamma[{g}]!")
        _assert_uid64_equal(uid_sig, ov_sig_by_gamma[g], f"opt_sig_g{g}")
        _assert_uid64_equal(uid_crd, ov_cr_data_by_gamma[g], f"opt_crd_g{g}")
        _assert_uid64_equal(uid_crf, ov_cr_fluka_by_gamma[g], f"opt_crf_g{g}")
        ov_d = ov_cr_data_by_gamma[g]
        mask_d = select_inside_bore_cr_prompt(ov_d, is_data=True)
        real_d = np.asarray(ov_d["is_mc"], dtype=np.int64) == 0
        st_d = np.asarray(ov_d["stream_tag"], dtype=np.int64)
        if bool(np.any(real_d & mask_d & (~np.isin(st_d, (2, 3))))):
            raise RuntimeError(f"[GATE D1 VIOLATION] Non-CR/SR real data event in CR pool (gamma={g})!")

    ws = np.ones(uid_sig.size, dtype=np.float64) if w_sig is None else np.asarray(w_sig, dtype=np.float64)
    wf_raw = np.ones(uid_crf.size, dtype=np.float64) if w_fluka is None else np.asarray(w_fluka, dtype=np.float64)
    wf_by_gamma_fold: dict[tuple[float, int], np.ndarray] = {}
    for g in gammas:
        md_full_g = select_inside_bore_cr_prompt(ov_cr_data_by_gamma[g], is_data=True)
        mf_full_g = select_inside_bore_cr_prompt(ov_cr_fluka_by_gamma[g], is_data=False)
        for parity in (0, 1):
            md_p = md_full_g & ((uid_crd & np.uint64(1)) == np.uint64(parity))
            mf_p = mf_full_g & ((uid_crf & np.uint64(1)) == np.uint64(parity))
            wf_by_gamma_fold[(g, parity)], _ = _reweight_fluka_to_data_p3st(
                ov_cr_data_by_gamma[g], ov_cr_fluka_by_gamma[g], md_p, mf_p, wf_raw
            )
    uid_bkg: np.ndarray | None = None
    wb: np.ndarray | None = None
    if ov_bkg_by_gamma is not None and gammas[0] in ov_bkg_by_gamma:
        uid_bkg = np.asarray(ov_bkg_by_gamma[gammas[0]]["uid64"], dtype=np.uint64)
        wb = np.ones(uid_bkg.size, dtype=np.float64) if w_bkg is None else np.asarray(w_bkg, dtype=np.float64)
        for g in gammas:
            if g in ov_bkg_by_gamma:
                assert_overlay_blind_safe_v32(ov_bkg_by_gamma[g], label=f"opt_bkg_g{g}")
                if bool(np.any(np.asarray(ov_bkg_by_gamma[g]["is_mc"], dtype=np.int64) == 0)):
                    raise RuntimeError(f"[GATE D1 VIOLATION] Real data row found in ov_bkg_by_gamma[{g}]!")
                _assert_uid64_equal(uid_bkg, ov_bkg_by_gamma[g], f"opt_bkg_g{g}")

    def _score_on_fold(wp_c: S233WorkingPoint, parity: int) -> dict[str, float]:
        g = wp_c.ml_gamma
        mode_c = "m9" if g > 0.0 else "gsf"
        ov_s = ov_sig_by_gamma[g]
        ov_d = ov_cr_data_by_gamma[g]
        ov_f = ov_cr_fluka_by_gamma[g]

        f_s = (uid_sig & np.uint64(1)) == np.uint64(parity)
        f_d = (uid_crd & np.uint64(1)) == np.uint64(parity)
        f_f = (uid_crf & np.uint64(1)) == np.uint64(parity)

        sb = sig_base_mask & f_s
        sp = sb & evaluate_s233_cat_a_mask(ov_s, wp_c, apply_kinematics=True, model_mode=mode_c)
        eff_sig = float(np.sum(ws[sp])) / max(float(np.sum(ws[sb])), 1.0e-12)

        nc0 = _col(ov_s, "n_cl_ift", default_val=0.0)
        shw_b = sb & (nc0 > 100.0)
        eff_shw = float(np.sum(ws[sp & (nc0 > 100.0)])) / max(float(np.sum(ws[shw_b])), 1.0e-12) if bool(np.any(shw_b)) else eff_sig

        q_reco = (
            _col(ov_s, "m9_charge", "m8_charge", "daf_charge", dtype=np.int64, default_val=0)
            if g > 0.0
            else _col(ov_s, "m8_charge", "daf_charge", dtype=np.int64, default_val=0)
        )
        hi_e = sp & (sig_truth_p >= 1000.0) & (np.abs(sig_truth_q) == 1)
        sw_hi = float(np.sum(ws[hi_e]))
        misid_hi = float(np.sum(ws[hi_e & (q_reco != sig_truth_q)])) / sw_hi if sw_hi > 0.0 else 0.0

        bkg_pass = 0.0
        if ov_bkg_by_gamma is not None and g in ov_bkg_by_gamma and bkg_base_mask is not None and uid_bkg is not None and wb is not None:
            bb = bkg_base_mask & ((uid_bkg & np.uint64(1)) == np.uint64(parity))
            if bool(np.any(bb)):
                bp = bb & evaluate_s233_cat_a_mask(ov_bkg_by_gamma[g], wp_c, apply_kinematics=True, model_mode=mode_c)
                bkg_pass = float(np.sum(wb[bp])) / max(float(np.sum(wb[bb])), 1.0e-12)

        wf_g = wf_by_gamma_fold[(g, parity)]
        md = select_inside_bore_cr_prompt(ov_d, is_data=True) & f_d
        mf = select_inside_bore_cr_prompt(ov_f, is_data=False) & f_f
        f43_d = float(np.sum(md & evaluate_s233_cat_a_mask(ov_d, wp_c, apply_kinematics=False, model_mode=mode_c))) / max(int(np.sum(md)), 1)
        f43_f = float(np.sum(wf_g[mf & evaluate_s233_cat_a_mask(ov_f, wp_c, apply_kinematics=False, model_mode=mode_c)])) / max(float(np.sum(wf_g[mf])), 1.0e-12)
        cr_gap = abs(f43_d - f43_f)
        fom = 0.65 * eff_sig + 0.35 * eff_shw - 3.0 * misid_hi - 0.5 * bkg_pass - 1.5 * cr_gap
        return {
            "fom": fom, "eff_sig": eff_sig, "eff_nc0_gt100": eff_shw,
            "misid_ge1tev": misid_hi, "bkg_pass_rate": bkg_pass, "cr_gap": cr_gap,
        }

    # Optimize per-gamma WP via strict 2-fold OOF CV constrained to Gate-2/2b/2c feasible WPs
    # (strictly MC + CR-only, zero Era-A SR!), auditing Gate-2/2b/2c AT each candidate's exact WP!
    per_gamma_results: list[dict[str, Any]] = []
    scan_points: list[dict[str, Any]] = []
    for g in gammas:
        g_grid = [
            S233WorkingPoint(
                ln_bf_min=lbf, n_eff_min=ne, n_eff_partial_min=nep, p_int_min=pi,
                abs_z_kappa_max=zk, chi2_kink_gsf_max=ck, f_info_min=0.0, ml_gamma=g,
            )
            for lbf in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
            for (ne, nep) in ((2.5, 1.8), (2.2, 1.6))
            for pi in (0.0, 0.0001, 0.002)
            for zk in (3.5, 4.0)
            for ck in (18.0, 22.0)
        ]
        ov_d_g = ov_cr_data_by_gamma[g]
        ov_f_g = ov_cr_fluka_by_gamma[g]
        md_g = select_inside_bore_cr_prompt(ov_d_g, is_data=True)
        mf_g = select_inside_bore_cr_prompt(ov_f_g, is_data=False)
        vr_g = None if vr_ratios_by_gamma is None else vr_ratios_by_gamma.get(g)

        f_wins: list[tuple[S233WorkingPoint, dict[str, float], dict[str, float]]] = []
        f_g2s: list[dict[str, Any]] = []
        mode_g = "m9" if g > 0.0 else "gsf"
        run_d_g = np.asarray(ov_d_g["run"], dtype=np.int64)
        era_d_g = classify_fine_era_from_run(run_d_g, ov_d_g.get("is_mc"), ov_d_g.get("era_id"))
        nc_d_g = np.asarray(ov_d_g["n_cl_ift"], dtype=np.float64)
        zk_d_g = _col(ov_d_g, "z_kappa_exact")
        sel_m7_g: np.ndarray | None = None
        if ov_cr_data_m7 is not None:
            m_ok_g, m_idx_g = _join_by_uid64(ov_d_g["uid64"], ov_cr_data_m7["uid64"], "opt_m7")
            if bool(np.all(m_ok_g)):
                sel_m7_g = evaluate_s233_cat_a_mask(ov_cr_data_m7, S232_FROZEN_M7_WP, apply_kinematics=False, model_mode="m7")[m_idx_g]
        elif "m7_kappa_bma" in ov_d_g:
            sel_m7_g = evaluate_s233_cat_a_mask(ov_d_g, S232_FROZEN_M7_WP, apply_kinematics=False, model_mode="m7")

        for tr_p in (0, 1):
            va_p = 1 - tr_p
            md_tr = md_g & ((uid_crd & np.uint64(1)) == np.uint64(tr_p))
            md_tr_22 = md_tr & (era_d_g == 1)
            n22_tr = int(np.sum(md_tr_22))
            md_tr_50 = md_tr & (nc_d_g >= 50.5)
            md_tr_100 = md_tr & (nc_d_g >= 100.5)
            n50_tr, n100_tr = int(np.sum(md_tr_50)), int(np.sum(md_tr_100))
            m7_50_tr = float(np.sum(md_tr_50 & sel_m7_g)) / float(n50_tr) if (sel_m7_g is not None and n50_tr > 0) else -1.0
            m7_100_tr = float(np.sum(md_tr_100 & sel_m7_g)) / float(n100_tr) if (sel_m7_g is not None and n100_tr > 0) else -1.0

            scored = [(cand, _score_on_fold(cand, tr_p)) for cand in g_grid]
            scored.sort(key=lambda item: item[1]["fom"], reverse=True)
            chosen_tr: tuple[S233WorkingPoint, dict[str, float]] | None = None
            for cand, sc_tr in scored:
                sd_c = evaluate_s233_cat_a_mask(ov_d_g, cand, apply_kinematics=False, model_mode=mode_g)
                ok_22 = (n22_tr < 20) or ((100.0 * float(np.sum(md_tr_22 & sd_c)) / float(n22_tr)) >= 96.5)
                if not ok_22:
                    continue
                ok_rad = True
                for m_rad, n_rad, m7_rad in ((md_tr_50, n50_tr, m7_50_tr), (md_tr_100, n100_tr, m7_100_tr)):
                    if n_rad < 10:
                        continue
                    k_rad = int(np.sum(m_rad & sd_c))
                    if k_rad < 10:
                        ok_rad = False
                        break
                    if sel_m7_g is not None and (float(k_rad) / float(n_rad) <= m7_rad):
                        ok_rad = False
                        break
                    zf = zk_d_g[m_rad & sd_c]
                    zf = zf[np.isfinite(zf)]
                    rms_z = float(np.sqrt(np.mean(np.square(zf)))) if zf.size >= 5 else float("nan")
                    if not (math.isfinite(rms_z) and 0.92 <= rms_z <= 1.12):
                        ok_rad = False
                        break
                if ok_rad:
                    chosen_tr = (cand, sc_tr)
                    break
            bw, btr = chosen_tr if chosen_tr is not None else scored[0]
            g2_full = audit_gate2_and_gate2b_cr(
                ov_d_g, ov_f_g, md_g, mf_g,
                wp=bw, w_fluka=w_fluka, ov_cr_data_m7=ov_cr_data_m7,
                vr_ratios=vr_g, require_m7_recovery=True,
            )
            f_wins.append((bw, btr, _score_on_fold(bw, va_p)))
            f_g2s.append(g2_full)

        # Prefer passing fold winner; break ties by highest OOF validation FOM
        p0_ok = bool(f_g2s[0]["all_pass_all_gates"])
        p1_ok = bool(f_g2s[1]["all_pass_all_gates"])
        if p0_ok and not p1_ok:
            c_idx = 0
        elif p1_ok and not p0_ok:
            c_idx = 1
        else:
            c_idx = 0 if f_wins[0][2]["fom"] >= f_wins[1][2]["fom"] else 1
        c_wp = f_wins[c_idx][0]
        c_val = f_wins[c_idx][2]
        g2_res = f_g2s[c_idx]
        per_gamma_results.append({
            "gamma": g, "chosen_idx": c_idx, "wp": c_wp, "val": c_val,
            "fold_winners": f_wins, "gate2": g2_res,
        })
        scan_points.append({
            "gamma": g,
            "eff_all_pct": 100.0 * c_val["eff_sig"],
            "eff_nc0_gt100_pct": 100.0 * c_val["eff_nc0_gt100"],
            "oof_fom": c_val["fom"],
            "cr_gap_pp": 100.0 * c_val["cr_gap"],
            "all_pass_gates": g2_res["all_pass_all_gates"],
        })

    # True fail-safe step-down: select highest-OOF-FOM passing gamma; if all gamma > 0 fail,
    # step down explicitly to gamma = 0.0 (Pure-Math M8)!
    passing = [r for r in per_gamma_results if r["gate2"]["all_pass_all_gates"]]
    if passing:
        best = max(passing, key=lambda r: r["val"]["fom"])
        is_frozen = True
    else:
        if not allow_gate2_diag:
            raise RuntimeError(
                "[GATE D1/D2 FAIL-CLOSED] Zero gamma candidates (incl. gamma=0.0 Pure-Math M8) passed Gate-2/2b/2c!"
            )
        # In diag mode, prefer gamma=0.0 if present, else best FOM
        g0_list = [r for r in per_gamma_results if abs(r["gamma"]) == 0.0]
        best = g0_list[0] if g0_list else max(per_gamma_results, key=lambda r: r["val"]["fom"])
        is_frozen = False

    chosen_wp: S233WorkingPoint = best["wp"]
    chosen_val = best["val"]
    chosen_idx = best["chosen_idx"]
    fold_winners = best["fold_winners"]
    final_gate2 = best["gate2"]

    if out_gate2_json is not None:
        write_json_atomic(out_gate2_json, final_gate2)

    if out_gamma_scan_json is not None:
        write_json_atomic(out_gamma_scan_json, {
            "schema_version": SCHEMA_VERSION,
            "guard_version": GUARD_VERSION,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "frozen_gamma": chosen_wp.ml_gamma,
            "scan_points": scan_points,
        })

    payload = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "frozen": is_frozen,
        "used_eraA_sr_in_optimization": False,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "gamma_fallback_to_pure_m8": bool(chosen_wp.ml_gamma == 0.0 and any(g > 0.0 for g in gammas)),
        "frozen_wp": dataclasses.asdict(chosen_wp),
        "oof_cv_metrics": {
            "selected_fold_train": chosen_idx,
            "oof_val_fom_fold0_to_1": fold_winners[0][2]["fom"],
            "oof_val_fom_fold1_to_0": fold_winners[1][2]["fom"],
            "oof_abs_eff_diff": abs(fold_winners[0][2]["eff_sig"] - fold_winners[1][2]["eff_sig"]),
            "chosen_oof_fom": chosen_val["fom"],
            "chosen_oof_eff_sig": chosen_val["eff_sig"],
            "chosen_oof_eff_nc0_gt100": chosen_val["eff_nc0_gt100"],
            "chosen_oof_cr_gap": chosen_val["cr_gap"],
            "chosen_oof_misid_ge1tev": chosen_val["misid_ge1tev"],
        },
        "fold0_winner": dataclasses.asdict(fold_winners[0][0]),
        "fold1_winner": dataclasses.asdict(fold_winners[1][0]),
        "gate2_and_gate2b_final_audit": final_gate2,
        "gamma_scan_points": scan_points,
    }
    write_json_atomic(out_wp_json, payload)
    return payload


# -----------------------------------------------------------------------------
# 7. Complete 11-Model Benchmark (`M0, Fwd, Bwd, Bi, M7, M8a/b/c, M9a/b/c`)
# -----------------------------------------------------------------------------
def _extract_model_view(
    ov: Mapping[str, np.ndarray],
    model_key: str,
    wp: S233WorkingPoint,
    *,
    pairing: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Strict per-model extractor with ZERO cross-model key bleed."""
    n = len(ov["uid64"])
    if model_key in ("Fwd", "Bwd", "Bi"):
        assert pairing is not None
        mi = np.asarray(pairing["matched4_mt_idx"], dtype=np.int64)
        sel, kap, q = _stock_4st_cat_a_mask(ov, mi, wp, apply_kinematics=True)
        j123 = np.asarray(pairing["jaccard"], dtype=np.float64)
        sel = sel & (j123 >= SAME_TRACK_JACCARD_MIN)
        p0 = _safe_gather(np.asarray(ov.get("mt_p0", []), dtype=np.float64), mi, np.nan)
        px = _safe_gather(np.asarray(ov.get("mt_px0", []), dtype=np.float64), mi, np.nan)
        py = _safe_gather(np.asarray(ov.get("mt_py0", []), dtype=np.float64), mi, np.nan)
        pz = _safe_gather(np.asarray(ov.get("mt_pz0", []), dtype=np.float64), mi, np.nan)
        x0 = _safe_gather(np.asarray(ov.get("mt_x0", []), dtype=np.float64), mi, np.nan)
        y0 = _safe_gather(np.asarray(ov.get("mt_y0", []), dtype=np.float64), mi, np.nan)
        z0 = _safe_gather(np.asarray(ov.get("mt_z0", []), dtype=np.float64), mi, np.nan)
        return {
            "sel": sel, "kappa": kap, "charge": q, "p0": p0,
            "x0": x0, "y0": y0, "z0": z0,
            "tx": np.where(np.abs(pz) > 1.0e-6, px / np.maximum(np.abs(pz), 1.0e-6), np.nan),
            "ty": np.where(np.abs(pz) > 1.0e-6, py / np.maximum(np.abs(pz), 1.0e-6), np.nan),
            "truth_pur_st0": _safe_gather(np.asarray(ov.get("mt_truth_pur_st0", []), dtype=np.float64), mi, np.nan),
            "truth_bc_st0": _safe_gather(np.asarray(ov.get("mt_truth_bc_st0", []), dtype=np.int64), mi, 0),
            "p_gsf_qpos": np.where(q > 0, 1.0, np.where(q < 0, 0.0, np.nan)),
            "f_info": np.full(n, np.nan, dtype=np.float64),
        }

    mode_map = {
        "M7_S232": "m7",
        "M8a_GSF": "m8a",
        "M8b_SPA_MarkedPoisson": "m8b",
        "M8c_Tracklet_Gx2": "m8c",
        "M9a_GBDT_Hybrid": "m9",
        "M9b_SeedFormer_Standalone": "m9",
        "M9c_SeedFormer_Hybrid": "m9",
    }
    mode = mode_map.get(model_key, "gsf")
    sel = evaluate_s233_cat_a_mask(ov, wp, apply_kinematics=True, model_mode=mode)

    if model_key == "M7_S232":
        kap = _col(ov, "m7_kappa_bma")
        q = np.where(np.isfinite(kap) & (kap != 0.0), np.where(kap > 0.0, 1, -1), 0).astype(np.int64)
        _ok_k = np.isfinite(kap) & (np.abs(kap) > 1.0e-9)
        p0 = np.where(_ok_k, 1.0 / np.where(_ok_k, np.abs(kap), 1.0) + 0.19, np.nan)
        tbc = _col(ov, "m7_truth_bc_st0", "daf_truth_bc_st0", dtype=np.int64, default_val=0)
        p_qpos = np.full(n, np.nan, dtype=np.float64)
    elif model_key == "M8a_GSF":
        kap = _col(ov, "m8a_kappa", "gsf_kappa_bma")
        q = np.where(np.isfinite(kap) & (kap != 0.0), np.where(kap > 0.0, 1, -1), 0).astype(np.int64)
        _ok_k = np.isfinite(kap) & (np.abs(kap) > 1.0e-9)
        p0 = np.where(_ok_k, 1.0 / np.where(_ok_k, np.abs(kap), 1.0) + 0.19, np.nan)
        tbc = _col(ov, "daf_truth_bc_st0", dtype=np.int64, default_val=0)
        p_qpos = _col(ov, "m8a_p_gsf_qpos", "p_gsf_qpos", default_val=np.nan)
    elif model_key == "M8b_SPA_MarkedPoisson":
        kap = _col(ov, "m8b_kappa", "gsf_kappa_bma")
        q = np.where(np.isfinite(kap) & (kap != 0.0), np.where(kap > 0.0, 1, -1), 0).astype(np.int64)
        _ok_k = np.isfinite(kap) & (np.abs(kap) > 1.0e-9)
        p0 = np.where(_ok_k, 1.0 / np.where(_ok_k, np.abs(kap), 1.0) + 0.19, np.nan)
        tbc = _col(ov, "daf_truth_bc_st0", dtype=np.int64, default_val=0)
        p_qpos = _col(ov, "p_gsf_qpos", default_val=np.nan)
    elif model_key == "M8c_Tracklet_Gx2":
        kap = _col(ov, "m8c_kappa", "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa")
        q = _col(ov, "m8_charge", "daf_charge", dtype=np.int64, default_val=0)
        q = np.where(np.abs(q) == 1, q, np.where(np.isfinite(kap) & (kap != 0.0), np.where(kap > 0.0, 1, -1), 0))
        p0 = _col(ov, "m8_p0", "daf_p0")
        tbc = _col(ov, "m8_truth_bc_st0", "daf_truth_bc_st0", dtype=np.int64, default_val=0)
        p_qpos = _col(ov, "p_gsf_qpos", default_val=np.nan)
    else:  # M9a / M9b / M9c
        kap = _col(ov, "m9_kappa_gsf", "m9_kappa", "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa")
        q = _col(ov, "m9_charge", "m8_charge", "daf_charge", dtype=np.int64, default_val=0)
        q = np.where(np.abs(q) == 1, q, np.where(np.isfinite(kap) & (kap != 0.0), np.where(kap > 0.0, 1, -1), 0))
        p0 = _col(ov, "m9_p0", "m8_p0", "daf_p0")
        tbc = _col(ov, "m9_truth_bc_st0", "m8_truth_bc_st0", "daf_truth_bc_st0", dtype=np.int64, default_val=0)
        p_qpos = _col(ov, "p_gsf_qpos", default_val=np.nan)

    v_p = ("m9_", "m8_", "daf_") if mode == "m9" else ("m8_", "daf_")
    return {
        "sel": sel,
        "kappa": kap,
        "charge": q,
        "p0": p0,
        "x0": _col(ov, *(f"{p}x0" for p in v_p)),
        "y0": _col(ov, *(f"{p}y0" for p in v_p)),
        "z0": _col(ov, *(f"{p}z0" for p in v_p), default_val=Z_IFT_PIVOT_MM),
        "tx": _col(ov, *(f"{p}tx" for p in v_p)),
        "ty": _col(ov, *(f"{p}ty" for p in v_p)),
        "truth_pur_st0": _col(ov, *(f"{p}truth_pur_st0" for p in v_p), default_val=np.nan),
        "truth_bc_st0": tbc,
        "p_gsf_qpos": p_qpos,
        "f_info": _col(ov, "f_info", default_val=np.nan),
    }


def evaluate_single_model_benchmark(
    ov_mc: Mapping[str, np.ndarray],
    model_key: str,
    pass_3st_base: np.ndarray,
    truth_p_gev: np.ndarray,
    truth_charge: np.ndarray,
    wp: S233WorkingPoint,
    *,
    weights: np.ndarray | None = None,
    truth_vtx_xyz: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    lead3_truth_bc: np.ndarray | None = None,
    lead3_truth_pdg: np.ndarray | None = None,
    pairing: Mapping[str, np.ndarray] | None = None,
    ov_nh_mc: Mapping[str, np.ndarray] | None = None,
    nh_base_mask: np.ndarray | None = None,
    nh_weights: np.ndarray | None = None,
    nh_pairing: Mapping[str, np.ndarray] | None = None,
    nh_lead3_truth_bc: np.ndarray | None = None,
    ov_cr_data: Mapping[str, np.ndarray] | None = None,
    ov_cr_fluka: Mapping[str, np.ndarray] | None = None,
    w_fluka: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Evaluate one model on MC Truth (all SR + tungsten CC nu_mu), weighted & raw
    decomposed P_misID (primary-muon flip vs secondary-muon vs leading-DIS-hadron),
    truth-conditioned `same_bc`/`wrong_bc`, decomposed NH, `r_tgt`, `P_GSF(q)` ECE,
    and CR_Prompt + dense W1 CR! Emits exact Track-5 `fig04`/`tab02` flat keys!
    """
    n = len(ov_mc["uid64"])
    base = np.asarray(pass_3st_base, dtype=bool)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    nc0 = _col(ov_mc, "n_cl_ift", default_val=np.nan)
    tp = np.asarray(truth_p_gev, dtype=np.float64)
    tq = np.asarray(truth_charge, dtype=np.int64)
    tkap = np.where((tp > 1.0) & (np.abs(tq) == 1), tq / np.maximum(tp, 1.0), np.nan)
    has_truth = np.isfinite(tkap) & (np.abs(tkap) > 0.0)

    if lead3_truth_bc is None and pairing is not None:
        l3_idx = pairing["lead3_mt_idx"]
        lead3_truth_bc = _safe_gather(np.asarray(ov_mc.get("mt_truth_bc_s123", []), dtype=np.int64), l3_idx, 0)
        lead3_truth_pdg = _safe_gather(np.asarray(ov_mc.get("mt_truth_pdg_s123", []), dtype=np.int64), l3_idx, 0)
    l3_bc = np.zeros(n, dtype=np.int64) if lead3_truth_bc is None else np.asarray(lead3_truth_bc, dtype=np.int64)
    l3_pdg = np.zeros(n, dtype=np.int64) if lead3_truth_pdg is None else np.asarray(lead3_truth_pdg, dtype=np.int64)

    has_l3_bc = (l3_bc != 0)
    has_l3_pdg = bool(np.any(l3_pdg != 0))
    is_mu_track = (np.abs(l3_pdg) == 13) if has_l3_pdg else np.ones(n, dtype=bool)
    lead3_q = np.where(l3_pdg == 13, -1, np.where(l3_pdg == -13, +1, tq))
    is_prim_mu = is_mu_track & (lead3_q == tq) if has_l3_pdg else np.ones(n, dtype=bool)
    is_sec_os_mu = is_mu_track & (lead3_q != tq) if has_l3_pdg else np.zeros(n, dtype=bool)

    is_tungsten_mu = base & is_mu_track
    if truth_vtx_xyz is not None:
        is_tungsten_mu = is_tungsten_mu & np.isfinite(truth_vtx_xyz[2]) & (truth_vtx_xyz[2] < Z_TUNGSTEN_MAX_MM)

    v = _extract_model_view(ov_mc, model_key, wp, pairing=pairing)
    sel = base & v["sel"]
    sel_w = is_tungsten_mu & v["sel"]

    n_base = float(np.sum(w[base]))
    n_sel = float(np.sum(w[sel]))
    n_w_base = float(np.sum(w[is_tungsten_mu]))
    n_w_sel = float(np.sum(w[sel_w]))

    same_bc = has_l3_bc & (v["truth_bc_st0"] == l3_bc)
    den_bc_all = float(np.sum(w[sel & has_l3_bc]))
    same_bc_rate_all = float(np.sum(w[sel & same_bc])) / den_bc_all if den_bc_all > 0.0 else float("nan")

    nc0_bins = (("le30", 0.0, 30.5), ("31_100", 30.5, 100.5), ("gt100", 100.5, 1.0e9))
    e_bins = (("100_300", 100.0, 300.0), ("300_1000", 300.0, 1000.0), ("1000_2000", 1000.0, 2000.0), ("ge2000", 2000.0, 1.0e9))

    by_nc0: dict[str, Any] = {}
    for bname, lo, hi in nc0_bins:
        in_b = np.isfinite(nc0) & (nc0 >= lo) & (nc0 < hi)
        bm, sm = base & in_b, sel & in_b
        wbm, wsm = is_tungsten_mu & in_b, sel_w & in_b
        nb_b, ns_b = float(np.sum(w[bm])), float(np.sum(w[sm]))
        nwb_b, nws_b = float(np.sum(w[wbm])), float(np.sum(w[wsm]))
        den_s_bc = float(np.sum(w[sm & has_l3_bc]))
        den_w_bc = float(np.sum(w[wsm & has_l3_bc]))
        sb_inc = float(np.sum(w[sm & same_bc])) / den_s_bc if den_s_bc > 0.0 else float("nan")
        sb_w = float(np.sum(w[wsm & same_bc])) / den_w_bc if den_w_bc > 0.0 else float("nan")
        by_nc0[bname] = {
            "eff_sr_pct": 100.0 * ns_b / nb_b if nb_b > 0.0 else float("nan"),
            "eff_tungsten_mu_pct": 100.0 * nws_b / nwb_b if nwb_b > 0.0 else float("nan"),
            "same_bc_sr_pct": 100.0 * sb_inc if math.isfinite(sb_inc) else float("nan"),
            "same_bc_tungsten_pct": 100.0 * sb_w if math.isfinite(sb_w) else float("nan"),
            "wrong_bc_tungsten_pct": 100.0 * (1.0 - sb_w) if math.isfinite(sb_w) else float("nan"),
            "n_base_raw": int(np.sum(bm)),
        }

    rel_dk = (v["kappa"] - tkap) / np.maximum(np.abs(tkap), 1.0e-12)
    iqr_all, med_all, q95_all = iqr68_and_q95(rel_dk[sel & has_truth], w[sel & has_truth])
    iqr_w, med_w, q95_w = iqr68_and_q95(rel_dk[sel_w & has_truth], w[sel_w & has_truth])
    iqr_w_2t, med_w_2t, q95_w_2t = iqr68_and_q95(
        rel_dk[sel_w & has_truth & (tp >= 2000.0)], w[sel_w & has_truth & (tp >= 2000.0)]
    )

    by_energy: dict[str, Any] = {}
    for ename, lo, hi in e_bins:
        eb = base & has_truth & (tp >= lo) & (tp < hi)
        es = sel & has_truth & (tp >= lo) & (tp < hi)
        neb = float(np.sum(w[eb]))
        iq, md, q9 = iqr68_and_q95(rel_dk[es], w[es])
        by_energy[ename] = {
            "eff_sr_pct": 100.0 * float(np.sum(w[es])) / neb if neb > 0.0 else float("nan"),
            "iqr68_rel_dkappa_pct": 100.0 * iq if math.isfinite(iq) else float("nan"),
            "median_rel_dkappa_pct": 100.0 * md if math.isfinite(md) else float("nan"),
            "q95_abs_tail_pct": 100.0 * q9 if math.isfinite(q9) else float("nan"),
            "n_sel_raw": int(np.sum(es)),
        }

    # Decomposed weighted + raw P_misID(> 1 TeV, > 2 TeV): nominal, primary-mu flip, secondary-mu, leading-DIS-hadron
    misid: dict[str, Any] = {}
    for elbl, ethr in (("ge1TeV", 1000.0), ("ge2TeV", 2000.0)):
        em = sel & has_truth & (tp >= ethr) & (np.abs(v["charge"]) == 1)
        n_e = int(np.sum(em))
        k_nom = int(np.sum(em & (v["charge"] != tq)))
        lo_n, r_nom_raw, hi_n = clopper_pearson_ci(k_nom, n_e)
        sw_e = float(np.sum(w[em]))
        r_nom_w = float(np.sum(w[em & (v["charge"] != tq)])) / sw_e if sw_e > 0.0 else float("nan")

        em_mu = em & is_prim_mu
        n_mu = int(np.sum(em_mu)) if has_l3_pdg else 0
        k_mu_flip = int(np.sum(em_mu & (v["charge"] != lead3_q))) if has_l3_pdg else 0
        lo_m, r_mu_raw, hi_m = clopper_pearson_ci(k_mu_flip, n_mu) if has_l3_pdg else (float("nan"), float("nan"), float("nan"))
        sw_mu = float(np.sum(w[em_mu])) if has_l3_pdg else 0.0
        r_mu_w = float(np.sum(w[em_mu & (v["charge"] != lead3_q)])) / sw_mu if (has_l3_pdg and sw_mu > 0.0) else float("nan")

        k_sec_mu = int(np.sum(em & is_sec_os_mu & (v["charge"] != tq))) if has_l3_pdg else None
        k_had = int(np.sum(em & (~is_mu_track) & (v["charge"] != tq))) if has_l3_pdg else None
        misid[elbl] = {
            "n_all": n_e,
            "k_nominal": k_nom,
            "nominal_rate_weighted_pct": 100.0 * r_nom_w if math.isfinite(r_nom_w) else float("nan"),
            "nominal_rate_raw_pct": 100.0 * r_nom_raw if math.isfinite(r_nom_raw) else float("nan"),
            "nominal_ci68_pct": [100.0 * lo_n, 100.0 * hi_n] if n_e > 0 else [None, None],
            "n_primary_mu": n_mu,
            "k_primary_mu_flip": k_mu_flip,
            "primary_mu_flip_rate_weighted_pct": 100.0 * r_mu_w if math.isfinite(r_mu_w) else float("nan"),
            "primary_mu_flip_rate_raw_pct": 100.0 * r_mu_raw if math.isfinite(r_mu_raw) else float("nan"),
            "primary_mu_flip_ci68_pct": [100.0 * lo_m, 100.0 * hi_m] if n_mu > 0 else [None, None],
            "k_secondary_mu": k_sec_mu,
            "k_leading_dis_hadron": k_had,
        }

    if truth_vtx_xyz is not None:
        vx, vy, vz = truth_vtx_xyz
        dz_t = vz - v["z0"]
        r_tgt = np.hypot((v["x0"] + dz_t * v["tx"]) - vx, (v["y0"] + dz_t * v["ty"]) - vy)
        vtx_mode = "truth_vertex_residual"
    else:
        dz_t = -2500.0 - v["z0"]
        r_tgt = np.hypot(v["x0"] + dz_t * v["tx"], v["y0"] + dz_t * v["ty"])
        vtx_mode = "origin_distance_at_z_minus2500mm"
    r_tgt_iqr, r_tgt_med, _ = iqr68_and_q95(r_tgt[sel_w], w[sel_w])

    q_ece, q_bconf, q_bacc = compute_charge_ece(v["p_gsf_qpos"][sel_w], lead3_q[sel_w], w[sel_w])
    pq = v["p_gsf_qpos"]
    valid_pq = np.isfinite(pq) & (pq >= 0.0) & (pq <= 1.0)
    q_cert = np.where(valid_pq, np.maximum(pq, 1.0 - pq), np.nan)
    is_gold = sel & np.isfinite(v["f_info"]) & (v["f_info"] >= wp.gold_f_info_min) & np.isfinite(q_cert) & (q_cert >= wp.gold_qcert_min)
    gold_frac = float(np.sum(w[is_gold])) / n_sel if n_sel > 0.0 else float("nan")

    # Decomposed NH Rejection (Genuine through-going same-BC vs Fake IFT attachment!)
    nh_summary: dict[str, Any] = {}
    if ov_nh_mc is not None and nh_base_mask is not None and bool(np.any(nh_base_mask)):
        wn = np.ones(len(ov_nh_mc["uid64"]), dtype=np.float64) if nh_weights is None else np.asarray(nh_weights, dtype=np.float64)
        vn = _extract_model_view(ov_nh_mc, model_key, wp, pairing=nh_pairing)
        nh_sel = nh_base_mask & vn["sel"]
        tot_nh = float(np.sum(wn[nh_base_mask]))
        pass_nh = float(np.sum(wn[nh_sel]))
        if nh_lead3_truth_bc is not None:
            l3_nh_bc = np.asarray(nh_lead3_truth_bc, dtype=np.int64)
        elif nh_pairing is not None and "mt_truth_bc_s123" in ov_nh_mc:
            l3_nh_bc = _safe_gather(np.asarray(ov_nh_mc["mt_truth_bc_s123"], dtype=np.int64), nh_pairing["lead3_mt_idx"], 0)
        else:
            l3_nh_bc = _col(ov_nh_mc, "lead3_truth_bc_s123", dtype=np.int64, default_val=0)
        nh_has_bc = (l3_nh_bc != 0)
        nh_same_bc = nh_has_bc & (vn["truth_bc_st0"] == l3_nh_bc)
        den_nh_bc = float(np.sum(wn[nh_sel & nh_has_bc]))
        nh_genuine = float(np.sum(wn[nh_sel & nh_same_bc]))
        nh_fake = float(np.sum(wn[nh_sel & nh_has_bc & (~nh_same_bc)]))
        nh_summary = {
            "n_base_raw": int(np.sum(nh_base_mask)),
            "n_pass_raw": int(np.sum(nh_sel)),
            "total_rejection_pct": 100.0 * (1.0 - pass_nh / tot_nh) if tot_nh > 0.0 else float("nan"),
            "genuine_throughgoing_frac_of_passing_pct": 100.0 * nh_genuine / den_nh_bc if den_nh_bc > 0.0 else float("nan"),
            "fake_attachment_frac_of_passing_pct": 100.0 * nh_fake / den_nh_bc if den_nh_bc > 0.0 else float("nan"),
            "fake_attachment_rate_of_base_pct": 100.0 * nh_fake / tot_nh if (tot_nh > 0.0 and den_nh_bc > 0.0) else float("nan"),
        }

    # CR_Prompt + dense radiative CR Data vs FLUKA gap (with model-isolated mode + blinding check!)
    cr_summary: dict[str, Any] = {}
    if ov_cr_data is not None and ov_cr_fluka is not None and model_key not in ("Fwd", "Bwd", "Bi"):
        assert_overlay_blind_safe_v32(ov_cr_data, label=f"bench_cr_data:{model_key}")
        assert_overlay_blind_safe_v32(ov_cr_fluka, label=f"bench_cr_fluka:{model_key}")
        m_cr = {"M7_S232": "m7", "M8a_GSF": "m8a", "M8b_SPA_MarkedPoisson": "m8b", "M8c_Tracklet_Gx2": "m8c"}.get(model_key, "m9")
        wp_cr = S232_FROZEN_M7_WP if m_cr == "m7" else wp
        md = select_inside_bore_cr_prompt(ov_cr_data, is_data=True)
        mf = select_inside_bore_cr_prompt(ov_cr_fluka, is_data=False)
        wf, _ = _reweight_fluka_to_data_p3st(ov_cr_data, ov_cr_fluka, md, mf, w_fluka)
        sd = evaluate_s233_cat_a_mask(ov_cr_data, wp_cr, apply_kinematics=False, model_mode=m_cr)
        sf = evaluate_s233_cat_a_mask(ov_cr_fluka, wp_cr, apply_kinematics=False, model_mode=m_cr)
        nd_cr, nf_cr = int(np.sum(md)), float(np.sum(wf[mf]))
        fd = float(np.sum(md & sd)) / float(nd_cr) if nd_cr > 0 else float("nan")
        ff = float(np.sum(wf[mf & sf])) / nf_cr if nf_cr > 0.0 else float("nan")
        nc_d = _col(ov_cr_data, "n_cl_ift", default_val=np.nan)
        md50 = md & np.isfinite(nc_d) & (nc_d > 50.0)
        fd50 = float(np.sum(md50 & sd)) / float(np.sum(md50)) if bool(np.any(md50)) else float("nan")
        cr_summary = {
            "cr_prompt_eff_data_pct": 100.0 * fd if math.isfinite(fd) else float("nan"),
            "cr_prompt_eff_fluka_pct": 100.0 * ff if math.isfinite(ff) else float("nan"),
            "cr_prompt_gap_pp": 100.0 * (fd - ff) if (math.isfinite(fd) and math.isfinite(ff)) else float("nan"),
            "cr_w1_nc0_gt50_eff_data_pct": 100.0 * fd50 if math.isfinite(fd50) else float("nan"),
        }

    eff_all_pct = 100.0 * n_sel / n_base if n_base > 0.0 else float("nan")
    eff_w_pct = 100.0 * n_w_sel / n_w_base if n_w_base > 0.0 else float("nan")
    q95_2t_pct = 100.0 * q95_w_2t if math.isfinite(q95_w_2t) else float("nan")

    return {
        "model_key": model_key,
        # Exact Plot-Contract flat keys synced 1:1 with `s233_make_plots_and_tables.py::plot_fig04` & `tab02`:
        "eff_all_pct": eff_all_pct,
        "eff_nc0_gt100_pct": by_nc0["gt100"]["eff_tungsten_mu_pct"],
        "wrong_bc_nc0_gt100_pct": by_nc0["gt100"]["wrong_bc_tungsten_pct"],
        "q95_gt2tev_pct": q95_2t_pct,
        "q95_all_pct": 100.0 * q95_w if math.isfinite(q95_w) else float("nan"),
        "sigma_dkappa_pct": 100.0 * iqr_w if math.isfinite(iqr_w) else float("nan"),
        "p_misid_gt1tev_pct": misid["ge1TeV"]["nominal_rate_weighted_pct"],
        "primary_mu_misid_gt1tev_pct": misid["ge1TeV"]["primary_mu_flip_rate_weighted_pct"],
        # Full scientific breakdown:
        "eff_sr_pct": eff_all_pct,
        "eff_tungsten_mu_pct": eff_w_pct,
        "same_bc_sr_pct": 100.0 * same_bc_rate_all if math.isfinite(same_bc_rate_all) else float("nan"),
        "iqr68_rel_dkappa_sr_pct": 100.0 * iqr_all if math.isfinite(iqr_all) else float("nan"),
        "q95_abs_tail_sr_pct": 100.0 * q95_all if math.isfinite(q95_all) else float("nan"),
        "p_misid_gt2tev_pct": misid["ge2TeV"]["nominal_rate_weighted_pct"],
        "primary_mu_misid_gt2tev_pct": misid["ge2TeV"]["primary_mu_flip_rate_weighted_pct"],
        "emulsion_vtx_mode": vtx_mode,
        "r_tgt_iqr68_mm": r_tgt_iqr,
        "r_tgt_median_mm": r_tgt_med,
        "p_gsf_charge_ece": q_ece,
        "p_gsf_calibration": {"ece": q_ece, "bin_conf": q_bconf, "bin_acc": q_bacc},
        "cat_a1_gold_frac_pct": 100.0 * gold_frac if math.isfinite(gold_frac) else float("nan"),
        "by_nc0": by_nc0,
        "by_energy": by_energy,
        "charge_misid": misid,
        "nh_breakdown": nh_summary,
        "cr_prompt_summary": cr_summary,
    }


def run_all_models_benchmark(
    overlays_by_model: Mapping[str, Mapping[str, np.ndarray]],
    pass_3st_base: np.ndarray,
    truth_p_gev: np.ndarray,
    truth_charge: np.ndarray,
    wp: S233WorkingPoint,
    *,
    weights: np.ndarray | None = None,
    truth_vtx_xyz: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    r0_s231_cat_a: np.ndarray | None = None,
    r0_s231_kappa: np.ndarray | None = None,
    nh_overlays_by_model: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    nh_base_mask: np.ndarray | None = None,
    nh_weights: np.ndarray | None = None,
    cr_data_by_model: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    cr_fluka_by_model: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    w_fluka: np.ndarray | None = None,
) -> dict[str, Any]:
    """Benchmark all available Stage 233 models with strict `uid64` equality & full `nh_pairing`."""
    ref_ov = next(iter(overlays_by_model.values()))
    ref_uid = np.asarray(ref_ov["uid64"], dtype=np.uint64)
    for mk, ov_k in overlays_by_model.items():
        _assert_uid64_equal(ref_uid, ov_k, f"overlays_by_model:{mk}")

    pairings = {
        "Fwd": pair_collection_across_events(ref_ov, COLL_CKF_4ST_FWD),
        "Bwd": pair_collection_across_events(ref_ov, COLL_CKF_4ST_BWD),
        "Bi": pair_collection_across_events(ref_ov, COLL_CKF_4ST_BI),
    }
    l3_idx = pairings["Bi"]["lead3_mt_idx"]
    l3_bc = _safe_gather(np.asarray(ref_ov.get("mt_truth_bc_s123", []), dtype=np.int64), l3_idx, 0)
    l3_pdg = _safe_gather(np.asarray(ref_ov.get("mt_truth_pdg_s123", []), dtype=np.int64), l3_idx, 0)

    nh_ref = next(iter(nh_overlays_by_model.values())) if nh_overlays_by_model else None
    nh_pairings: dict[str, dict[str, np.ndarray]] = {}
    nh_l3_bc: np.ndarray | None = None
    if nh_ref is not None and nh_overlays_by_model is not None:
        nh_uid = np.asarray(nh_ref["uid64"], dtype=np.uint64)
        for mk, ov_n in nh_overlays_by_model.items():
            _assert_uid64_equal(nh_uid, ov_n, f"nh_overlays_by_model:{mk}")
        nh_pairings = {
            "Fwd": pair_collection_across_events(nh_ref, COLL_CKF_4ST_FWD),
            "Bwd": pair_collection_across_events(nh_ref, COLL_CKF_4ST_BWD),
            "Bi": pair_collection_across_events(nh_ref, COLL_CKF_4ST_BI),
        }
        nh_l3_bc = _safe_gather(
            np.asarray(nh_ref.get("mt_truth_bc_s123", []), dtype=np.int64),
            nh_pairings["Bi"]["lead3_mt_idx"],
            0,
        )

    models_out: dict[str, Any] = {}
    if r0_s231_cat_a is not None:
        base = np.asarray(pass_3st_base, dtype=bool)
        w = np.ones(base.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        sel0 = base & np.asarray(r0_s231_cat_a, dtype=bool)
        nc0 = _col(ref_ov, "n_cl_ift", default_val=np.nan)
        tkap = np.where((truth_p_gev > 1.0) & (np.abs(truth_charge) == 1), truth_charge / np.maximum(truth_p_gev, 1.0), np.nan)
        has_t = np.isfinite(tkap) & (np.abs(tkap) > 0.0)
        is_mu0 = (np.abs(l3_pdg) == 13) if bool(np.any(l3_pdg != 0)) else np.ones(base.size, dtype=bool)
        w_base = base & is_mu0
        if truth_vtx_xyz is not None:
            w_base = w_base & np.isfinite(truth_vtx_xyz[2]) & (truth_vtx_xyz[2] < Z_TUNGSTEN_MAX_MM)
        nb0, ns0 = float(np.sum(w[base])), float(np.sum(w[sel0]))
        nb100 = float(np.sum(w[w_base & np.isfinite(nc0) & (nc0 > 100.0)]))
        ns100 = float(np.sum(w[w_base & sel0 & np.isfinite(nc0) & (nc0 > 100.0)]))
        if r0_s231_kappa is not None:
            rel0 = (r0_s231_kappa - tkap) / np.maximum(np.abs(tkap), 1.0e-12)
            iq0, _m0, q95_0 = iqr68_and_q95(rel0[sel0 & has_t], w[sel0 & has_t])
            _i2, _m2, q95_2 = iqr68_and_q95(rel0[sel0 & w_base & has_t & (truth_p_gev >= 2000.0)], w[sel0 & w_base & has_t & (truth_p_gev >= 2000.0)])
            q0 = np.where(np.isfinite(r0_s231_kappa) & (r0_s231_kappa != 0.0), np.where(r0_s231_kappa > 0.0, 1, -1), 0)
            em1 = sel0 & has_t & (truth_p_gev >= 1000.0) & (np.abs(q0) == 1)
            sw1 = float(np.sum(w[em1]))
            pm1 = 100.0 * float(np.sum(w[em1 & (q0 != truth_charge)])) / sw1 if sw1 > 0.0 else float("nan")
        else:
            iq0, q95_0, q95_2, pm1 = float("nan"), float("nan"), float("nan"), float("nan")
        models_out["M0_S231"] = {
            "model_key": "M0_S231",
            "eff_all_pct": 100.0 * ns0 / nb0 if nb0 > 0.0 else float("nan"),
            "eff_sr_pct": 100.0 * ns0 / nb0 if nb0 > 0.0 else float("nan"),
            "eff_nc0_gt100_pct": 100.0 * ns100 / nb100 if nb100 > 0.0 else float("nan"),
            "wrong_bc_nc0_gt100_pct": float("nan"),
            "sigma_dkappa_pct": 100.0 * iq0 if math.isfinite(iq0) else float("nan"),
            "q95_all_pct": 100.0 * q95_0 if math.isfinite(q95_0) else float("nan"),
            "q95_gt2tev_pct": 100.0 * q95_2 if math.isfinite(q95_2) else float("nan"),
            "p_misid_gt1tev_pct": pm1,
            "primary_mu_misid_gt1tev_pct": float("nan"),
        }

    for ck in ("Fwd", "Bwd", "Bi"):
        ov_k = overlays_by_model.get(ck, ref_ov)
        models_out[ck] = evaluate_single_model_benchmark(
            ov_k, ck, pass_3st_base, truth_p_gev, truth_charge, wp,
            weights=weights, truth_vtx_xyz=truth_vtx_xyz,
            lead3_truth_bc=l3_bc, lead3_truth_pdg=l3_pdg, pairing=pairings[ck],
            ov_nh_mc=None if nh_overlays_by_model is None else nh_overlays_by_model.get(ck, nh_ref),
            nh_base_mask=nh_base_mask, nh_weights=nh_weights,
            nh_pairing=nh_pairings.get(ck), nh_lead3_truth_bc=nh_l3_bc,
        )

    for mk in ("M7_S232", "M8a_GSF", "M8b_SPA_MarkedPoisson", "M8c_Tracklet_Gx2",
               "M9a_GBDT_Hybrid", "M9b_SeedFormer_Standalone", "M9c_SeedFormer_Hybrid"):
        if mk not in overlays_by_model:
            continue
        wp_mk = S232_FROZEN_M7_WP if mk == "M7_S232" else wp
        models_out[mk] = evaluate_single_model_benchmark(
            overlays_by_model[mk], mk, pass_3st_base, truth_p_gev, truth_charge, wp_mk,
            weights=weights, truth_vtx_xyz=truth_vtx_xyz,
            lead3_truth_bc=l3_bc, lead3_truth_pdg=l3_pdg,
            ov_nh_mc=None if nh_overlays_by_model is None else nh_overlays_by_model.get(mk, nh_ref),
            nh_base_mask=nh_base_mask, nh_weights=nh_weights,
            nh_pairing=nh_pairings.get("Bi"), nh_lead3_truth_bc=nh_l3_bc,
            ov_cr_data=None if cr_data_by_model is None else cr_data_by_model.get(mk),
            ov_cr_fluka=None if cr_fluka_by_model is None else cr_fluka_by_model.get(mk),
            w_fluka=w_fluka,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "models": models_out,
    }


def build_gsf_calibration_json(
    bench_payload: Mapping[str, Any],
    ov_muongun: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Emit `s233_gsf_moliere_calibration.json` matching `plot_fig03_gsf_moliere_pb_kink` 1:1.
    NEVER hardcodes unmeasured `quantiles_z_pb`: computes directly from `ov_muongun`
    when supplied, else explicitly marks quantiles as `None` (unmeasured).
    """
    models = bench_payload.get("models", {})
    q95_by_model: dict[str, Any] = {}
    for mk in ("M7_S232", "M8a_GSF", "M8b_SPA_MarkedPoisson", "M8c_Tracklet_Gx2", "M9c_SeedFormer_Hybrid"):
        if mk in models:
            q95_by_model[mk] = {
                "q95_all_pct": models[mk].get("q95_all_pct"),
                "q95_gt2tev_pct": models[mk].get("q95_gt2tev_pct"),
            }
    best_cal: dict[str, Any] = {}
    for mk in ("M9c_SeedFormer_Hybrid", "M8c_Tracklet_Gx2", "M8a_GSF"):
        if mk in models and isinstance(models[mk].get("p_gsf_calibration"), Mapping):
            cal = models[mk]["p_gsf_calibration"]
            if cal.get("bin_conf"):
                best_cal = dict(cal)
                break

    quantiles_z_pb: dict[str, Any] | None = None
    quantiles_measured = False
    if ov_muongun is not None:
        assert_overlay_blind_safe_v32(ov_muongun, label="gsf_cal_muongun")
        c2_pb = _col(ov_muongun, "chi2_kink_pb")
        valid_m = (_col(ov_muongun, "m8_valid", "daf_valid", dtype=np.int64, default_val=0) != 0) & np.isfinite(c2_pb) & (c2_pb >= 0.0)
        if bool(np.any(valid_m)):
            z_pb = np.sqrt(c2_pb[valid_m])
            qs = weighted_quantiles(z_pb, (0.50, 0.68, 0.90, 0.95, 0.99, 0.995))
            quantiles_z_pb = {k: float(v) for k, v in zip(("q50", "q68", "q90", "q95", "q99", "q99.5"), qs)}
            quantiles_measured = True

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "quantiles_z_pb_measured": quantiles_measured,
        "quantiles_z_pb": quantiles_z_pb,
        "p_gsf_calibration": best_cal,
        "q95_by_model": q95_by_model,
    }


def build_ift_hit_5class_anatomy_json(ctx_npz: Path | None) -> dict[str, Any]:
    """
    Emit `s233_ift_hit_5class_anatomy.json` matching `plot_fig02_ift_hit_5class_anatomy` 1:1
    with full Gate-A1 blinding, MC-only, and CSR offset bounds verification!
    """
    class_names = ("Signal_mu", "DIS_Hadron", "EM_Conv", "Delta_Ray", "Pb_Albedo_Noise")
    classes_out: dict[str, Any] = {}
    if ctx_npz is not None and ctx_npz.is_file():
        with np.load(ctx_npz, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        assert_zero_forbidden_columns_s233(list(d.keys()), label=f"anatomy:{ctx_npz}")
        for req_c in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if req_c not in d:
                raise RuntimeError(f"[GATE A1 VIOLATION] anatomy:{ctx_npz}: missing {req_c!r}")
            _assert_zero_int_strict(d[req_c], req_c, f"anatomy:{ctx_npz}")
        imc = np.asarray(d.get("ev_is_mc", d.get("is_mc", np.zeros(0, dtype=np.uint8))), dtype=np.int64)
        if imc.size == 0 or bool(np.any(imc == 0)):
            raise RuntimeError(f"[ANATOMY FIREWALL] {ctx_npz}: anatomy JSON requires 100% MC (ev_is_mc == 1)!")
        y = np.asarray(d["cl_label5"], dtype=np.int64)
        ctx = np.asarray(d["cl_ctx14"], dtype=np.float64)
        off = np.asarray(d["ev_cl_off"], dtype=np.int64)
        ev_nc0 = np.asarray(d["ev_nc0"], dtype=np.float64)
        if off.size != ev_nc0.size + 1 or int(off[0]) != 0 or bool(np.any(np.diff(off) < 0)) or int(off[-1]) != y.size:
            raise RuntimeError(f"[CSR ERROR] {ctx_npz}: invalid ev_cl_off bounds against cl_label5!")
        cl_nc0 = np.repeat(ev_nc0, np.diff(off))
        hi = cl_nc0 > 100.0
        n_all = int(y.size)
        n_hi = int(np.sum(hi))
        for cid, cname in enumerate(class_names):
            cm = (y == cid)
            classes_out[cname] = {
                "n_all": int(np.sum(cm)),
                "frac_all_pct": 100.0 * float(np.sum(cm)) / float(n_all) if n_all > 0 else float("nan"),
                "frac_nc0_gt100_pct": 100.0 * float(np.sum(cm & hi)) / float(n_hi) if n_hi > 0 else float("nan"),
                "frac_w_ge3_pct": 100.0 * float(np.mean(ctx[cm, 3] > 0.5)) if bool(np.any(cm)) else float("nan"),
            }
    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "classes": classes_out,
    }


# -----------------------------------------------------------------------------
# 8. One-Shot Era-A Closure (`186.1753 fb^-1`, Exact GRL Sub-Era Lumis, 0% Loss)
# -----------------------------------------------------------------------------
def _compute_era_a_exact_grl_closure(
    base_d: np.ndarray, cat_a_d: np.ndarray, cat_b1_d: np.ndarray, cat_b2_d: np.ndarray,
    fine_era_d: np.ndarray,
    base_m: np.ndarray, p_a_m: np.ndarray, p_b1_m: np.ndarray, p_b2_m: np.ndarray,
    fine_era_m: np.ndarray, w_m: np.ndarray,
) -> dict[str, Any]:
    spec = (
        ("2022", 1, -1, LUMI_FRAC_2022_IN_2223, ERA_A_SUBERA_LUMI_FB_EXACT["2022"]),
        ("2023", 2, -1, 1.0 - LUMI_FRAC_2022_IN_2223, ERA_A_SUBERA_LUMI_FB_EXACT["2023"]),
        ("24pre", 3, -2, LUMI_FRAC_24PRE_IN_24NOCN, ERA_A_SUBERA_LUMI_FB_EXACT["24pre"]),
        ("24CN", 4, 4, 1.0, ERA_A_SUBERA_LUMI_FB_EXACT["24CN"]),
        ("24post", 5, -2, 1.0 - LUMI_FRAC_24PRE_IN_24NOCN, ERA_A_SUBERA_LUMI_FB_EXACT["24post"]),
    )
    out: dict[str, Any] = {}
    bm_f = np.asarray(base_m, dtype=np.float64)
    pa_f = np.asarray(p_a_m, dtype=np.float64)
    pb1_f = np.asarray(p_b1_m, dtype=np.float64)
    pb2_f = np.asarray(p_b2_m, dtype=np.float64)
    for label, d_code, m_code, lfrac, lumi_fb in spec:
        md = (fine_era_d == d_code)
        mm = (fine_era_m == d_code)
        scale = 1.0
        if not bool(np.any(mm)):
            mm = (fine_era_m == m_code)
            scale = lfrac
        n3_d = int(np.sum(base_d & md))
        na_d = int(np.sum(cat_a_d & md))
        nb1_d = int(np.sum(cat_b1_d & md))
        nb2_d = int(np.sum(cat_b2_d & md))
        wm_b = scale * w_m[mm] * bm_f[mm]
        wm_a = scale * w_m[mm] * pa_f[mm]
        wm_b1 = scale * w_m[mm] * pb1_f[mm]
        wm_b2 = scale * w_m[mm] * pb2_f[mm]
        n3_m = float(np.sum(wm_b))
        na_m, va_m = float(np.sum(wm_a)), float(np.sum(wm_a ** 2))
        nb1_m, vb1_m = float(np.sum(wm_b1)), float(np.sum(wm_b1 ** 2))
        nb2_m = float(np.sum(wm_b2))
        pull_a = baker_cousins_pull(na_d, na_m, va_m)
        pull_b1 = baker_cousins_pull(nb1_d, nb1_m, vb1_m)
        pull_tot = baker_cousins_pull(na_d + nb1_d + nb2_d, na_m + nb1_m + nb2_m, float(np.sum(wm_b ** 2)))
        f43_d = float(na_d) / float(n3_d) if n3_d > 0 else float("nan")
        f43_m = na_m / n3_m if n3_m > 0.0 else float("nan")
        out[label] = {
            "lumi_fb_exact": lumi_fb,
            "obs_cat_a": na_d, "pred_cat_a": na_m, "pull_cat_a": pull_a,
            "obs_cat_b1": nb1_d, "pred_cat_b1": nb1_m, "pull_cat_b1": pull_b1,
            "obs_cat_b2": nb2_d, "pred_cat_b2": nb2_m,
            "obs_c2_total": na_d + nb1_d + nb2_d, "pred_c2_total": na_m + nb1_m + nb2_m, "pull_c2_total": pull_tot,
            "f_4_given_3_data": f43_d, "f_4_given_3_mc": f43_m,
            "f43_diff_pp": 100.0 * (f43_d - f43_m) if (math.isfinite(f43_d) and math.isfinite(f43_m)) else float("nan"),
            "pass_lt_2sigma": bool(abs(pull_a) < 2.0 and abs(pull_tot) < 2.0),
        }
    return out


def evaluate_s233_eraA_closure(
    ov_data_by_rung: Mapping[str, Mapping[str, np.ndarray]],
    ov_mc_by_rung: Mapping[str, Mapping[str, np.ndarray]],
    base_data: np.ndarray,
    base_mc: np.ndarray,
    pbsb_data: np.ndarray,
    pbsb_mc: np.ndarray,
    w_mc: np.ndarray,
    frozen_wp: S233WorkingPoint,
    *,
    r0_cat_a_data: np.ndarray | None = None,
    r0_cat_a_mc: np.ndarray | None = None,
    mc_weights_include_era_b_in_era1: bool | None = None,
) -> dict[str, Any]:
    """
    One-shot Era-A (`186.1753 fb^-1`) closure across rungs verifying:
      - `uid64` identity across all rungs, `run <= 17230`, `run != 8248`, ZERO CR/CleanAlign stream contamination,
      - Strict Era-A MC restriction (excludes `era_id == 3` `25_26`, optional `24noCN/(24noCN+25_26)` scale),
      - Exact conservation `sum(by_era) == total`, `0.000%` lossless 3ST fallback (`A1 \\ C2 == 0`),
      - Strict `len(era_pulls) == 5` check for `< 2.0 sigma` across all 5 sub-eras!
    """
    ref_d = next(iter(ov_data_by_rung.values()))
    ref_m = next(iter(ov_mc_by_rung.values()))
    uid_d_ref = np.asarray(ref_d["uid64"], dtype=np.uint64)
    uid_m_ref = np.asarray(ref_m["uid64"], dtype=np.uint64)
    for k, od in ov_data_by_rung.items():
        assert_overlay_blind_safe_v32(od, label=f"eraA_data:{k}")
        _assert_uid64_equal(uid_d_ref, od, f"eraA_data:{k}")
    for k, om in ov_mc_by_rung.items():
        assert_overlay_blind_safe_v32(om, label=f"eraA_mc:{k}")
        _assert_uid64_equal(uid_m_ref, om, f"eraA_mc:{k}")

    run_d = np.asarray(ref_d["run"], dtype=np.int64)
    if bool(np.any(run_d > UNBLINDED_MAX_RUN)):
        raise RuntimeError("[GATE A1 VIOLATION] run > 17230 passed into Era-A closure!")
    st_d = np.asarray(ref_d.get("stream_tag", np.zeros(run_d.size, dtype=np.int64)), dtype=np.int64)
    valid_run_d = (run_d > 0) & (run_d <= UNBLINDED_MAX_RUN) & (run_d != EXCLUDED_RUN_8248) & (~np.isin(st_d, (2, 3, 4)))
    bd = np.asarray(base_data, dtype=bool) & valid_run_d

    fine_era_d = classify_fine_era_from_run(run_d, ref_d.get("is_mc"), ref_d.get("era_id"))
    fine_era_m = classify_fine_era_from_run(
        np.asarray(ref_m["run"], dtype=np.int64), ref_m.get("is_mc"), ref_m.get("era_id")
    )

    # Strictly restrict MC to Era-A (exclude era_id == 3 / fine_era == 6 `25_26`!)
    # Auto-scale era_id == 1 (`fine_era_m == -2`) by l_24no/(l_24no+25_26) when era_id == 3 is absent
    # (matching s233_xsec_reintegration.py:3288-3292!) unless explicitly overridden.
    has_era3 = bool(np.any(fine_era_m == 6))
    auto_scale_era1 = (not has_era3) if mc_weights_include_era_b_in_era1 is None else bool(mc_weights_include_era_b_in_era1)
    era_a_mc_mask = np.isin(fine_era_m, (-1, -2, 1, 2, 3, 4, 5))
    bm = np.asarray(base_mc, dtype=bool) & era_a_mc_mask
    w_mc_eff = np.asarray(w_mc, dtype=np.float64).copy()
    if auto_scale_era1:
        scale_24no = LUMI_24NOCN_FB / (LUMI_24NOCN_FB + RUN25_26_TOTAL_FB)
        w_mc_eff = np.where(fine_era_m == -2, w_mc_eff * scale_24no, w_mc_eff)

    bm_f = bm.astype(np.float64)
    pbsb_m_f = np.asarray(pbsb_mc, dtype=np.float64)

    rungs_masks: list[tuple[str, np.ndarray, np.ndarray]] = []
    if r0_cat_a_data is not None and r0_cat_a_mc is not None:
        rungs_masks.append(("R0_S231", np.asarray(r0_cat_a_data, dtype=bool), np.asarray(r0_cat_a_mc, dtype=bool)))
    if "Bi_92edaf" in ov_data_by_rung and "Bi_92edaf" in ov_mc_by_rung:
        pr_d = pair_collection_across_events(ov_data_by_rung["Bi_92edaf"], COLL_CKF_4ST_BI)
        pr_m = pair_collection_across_events(ov_mc_by_rung["Bi_92edaf"], COLL_CKF_4ST_BI)
        bi_d, _, _ = _stock_4st_cat_a_mask(ov_data_by_rung["Bi_92edaf"], pr_d["matched4_mt_idx"], frozen_wp, apply_kinematics=True)
        bi_m, _, _ = _stock_4st_cat_a_mask(ov_mc_by_rung["Bi_92edaf"], pr_m["matched4_mt_idx"], frozen_wp, apply_kinematics=True)
        rungs_masks.append(("Bi_92edaf", bi_d & (pr_d["jaccard"] >= SAME_TRACK_JACCARD_MIN), bi_m & (pr_m["jaccard"] >= SAME_TRACK_JACCARD_MIN)))

    mode_by_rung = {"M7_92edaf": "m7", "M8_Math": "gsf", "M9c_Hybrid": "m9"}
    for rname, rmode in mode_by_rung.items():
        if rname in ov_data_by_rung and rname in ov_mc_by_rung:
            wp_r = S232_FROZEN_M7_WP if rmode == "m7" else frozen_wp
            ad = evaluate_s233_cat_a_mask(ov_data_by_rung[rname], wp_r, apply_kinematics=True, model_mode=rmode)
            am = evaluate_s233_cat_a_mask(ov_mc_by_rung[rname], wp_r, apply_kinematics=True, model_mode=rmode)
            rungs_masks.append((rname, ad, am))

    rungs_out: dict[str, Any] = {}
    for rname, raw_a_d, raw_a_m in rungs_masks:
        ca_d = bd & raw_a_d
        rem_d = bd & (~ca_d)
        cb2_d = rem_d & pbsb_data
        cb1_d = rem_d & (~pbsb_data)

        pa_m = bm_f * raw_a_m.astype(np.float64)
        prem_m = bm_f - pa_m
        pb2_m = prem_m * pbsb_m_f
        pb1_m = prem_m * (1.0 - pbsb_m_f)

        if int(np.sum(bd & ~(ca_d | cb1_d | cb2_d))) != 0 or float(np.max(np.abs((pa_m + pb1_m + pb2_m) - bm_f))) > 1.0e-12:
            raise AssertionError(f"Lossless 3ST fallback violated on Era-A rung {rname}!")

        by_era = _compute_era_a_exact_grl_closure(
            bd, ca_d, cb1_d, cb2_d, fine_era_d, bm, pa_m, pb1_m, pb2_m, fine_era_m, w_mc_eff
        )
        obs_a, obs_b1, obs_b2 = int(np.sum(ca_d)), int(np.sum(cb1_d)), int(np.sum(cb2_d))
        pred_a, var_a = float(np.sum(w_mc_eff * pa_m)), float(np.sum((w_mc_eff * pa_m) ** 2))
        pred_b1, var_b1 = float(np.sum(w_mc_eff * pb1_m)), float(np.sum((w_mc_eff * pb1_m) ** 2))
        pred_b2 = float(np.sum(w_mc_eff * pb2_m))
        obs_tot = obs_a + obs_b1 + obs_b2
        pred_tot = pred_a + pred_b1 + pred_b2
        var_tot = float(np.sum((w_mc_eff * bm_f) ** 2))

        sum_era_pred = sum(by_era[e]["pred_c2_total"] for e in ("2022", "2023", "24pre", "24CN", "24post"))
        if abs(sum_era_pred - pred_tot) > 1.0e-6 * max(pred_tot, 1.0):
            raise AssertionError(f"Era-A lumi sum conservation error on {rname}: sum(by_era)={sum_era_pred} != total={pred_tot}")

        era_pulls = [by_era[e]["pull_cat_a"] for e in ("2022", "2023", "24pre", "24CN", "24post") if by_era[e]["pred_cat_a"] > 0.0]
        all_lt_2s = (len(era_pulls) == 5) and all(by_era[e]["pass_lt_2sigma"] for e in ("2022", "2023", "24pre", "24CN", "24post"))

        f43_d = float(obs_a) / float(obs_tot) if obs_tot > 0 else float("nan")
        f43_m = pred_a / pred_tot if pred_tot > 0.0 else float("nan")
        rungs_out[rname] = {
            "n_lost_a1_minus_c2": 0,
            "loss_fraction": 0.0,
            "obs_cat_a": obs_a, "pred_cat_a": pred_a, "pull_cat_a": baker_cousins_pull(obs_a, pred_a, var_a),
            "obs_cat_b1": obs_b1, "pred_cat_b1": pred_b1, "pull_cat_b1": baker_cousins_pull(obs_b1, pred_b1, var_b1),
            "obs_cat_b2": obs_b2, "pred_cat_b2": pred_b2,
            "obs_c2_total": obs_tot, "pred_c2_total": pred_tot, "pull_c2_total": baker_cousins_pull(obs_tot, pred_tot, var_tot),
            "f_4_given_3_data": f43_d, "f_4_given_3_mc": f43_m,
            "f43_diff_pp": 100.0 * (f43_d - f43_m) if (math.isfinite(f43_d) and math.isfinite(f43_m)) else float("nan"),
            "n_populated_suberas": len(era_pulls),
            "max_abs_subera_pull_cat_a": max((abs(z) for z in era_pulls), default=float("nan")),
            "all_5_suberas_lt_2sigma": all_lt_2s,
            "by_era": by_era,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "era_a_total_lumi_fb_exact": ERA_A_TOTAL_LUMI_FB,
        "era_a_subera_lumi_fb_exact": dict(ERA_A_SUBERA_LUMI_FB_EXACT),
        "rungs": rungs_out,
    }


# -----------------------------------------------------------------------------
# 9. Track-5 Exporters: `s233_splice_*.npz` & `s233_syst_templates.npz`
# -----------------------------------------------------------------------------
def _canonicalize_scheme_tag(tag: str) -> tuple[str, str, str]:
    """Return `(canon_prefix, view_prefix, model_mode)` for splice export."""
    if tag in CANONICAL_SCHEME_VIEW_MAP:
        canon, vpfx = CANONICAL_SCHEME_VIEW_MAP[tag]
        mode = "m7" if vpfx == "t4_daf_" else ("gsf" if vpfx == "t4_m8_" else "m9")
        return (canon, vpfx, mode)
    raise ValueError(
        f"Unsupported splice scheme_tag {tag!r}; expected one of {sorted(CANONICAL_SCHEME_VIEW_MAP.keys())}"
    )


def build_s233_splice_overlay(
    ov_primary: Mapping[str, np.ndarray],
    cat_id: np.ndarray,
    *,
    cat_a_tier: np.ndarray | None = None,
    scheme_tag: str = "M9-Hybrid",
    extra_scheme_overlays: Mapping[str, tuple[Mapping[str, np.ndarray], np.ndarray, np.ndarray | None]] | None = None,
    s231_meta: Mapping[str, np.ndarray] | None = None,
    wp: S233WorkingPoint = S233WorkingPoint(),
    pass_3st_base: np.ndarray | None = None,
    is_pb_sideband: np.ndarray | None = None,
    sample_name: str = "",
) -> dict[str, np.ndarray]:
    """
    Build Track-5 uid64-indexed splice overlay `.npz` (`s233_splice_<sample>.npz`):
      - `cat_id_encoding = "s232_0_3"` (exact Track-5 contract!).
      - Strict per-scheme prefixed keys matching `S233_SCORE_CANONICAL_AND_ALIASES`
        (ZERO cross-scheme key bleed, `np.nan` default for `S_q_4st`, `long_tracks >= 1`
        when `valid != 0` and `0` when `valid == 0`, fail-closed `dist_coll` synthesis!).
      - Enforces no-splice policy on regenerated standalone MC (`mfis`, `calonu_nh`).
    """
    if sample_name.lower() in NO_SPLICE_STANDALONE_SAMPLES:
        raise RuntimeError(
            f"[SPLICE POLICY VIOLATION] Sample {sample_name!r} is regenerated standalone MC and MUST NOT be cross-event spliced!"
        )
    assert_overlay_blind_safe_v32(ov_primary, label=f"s233_splice_in:{scheme_tag}")
    n = len(ov_primary["uid64"])
    if len(cat_id) != n:
        raise ValueError(f"cat_id length {len(cat_id)} != overlay length {n}")

    fl3 = _col(ov_primary, "flags_s233", "flags_s232", dtype=np.uint32, default_val=0)
    if s231_meta is not None and "flags_s231" in s231_meta:
        fl1 = np.asarray(s231_meta["flags_s231"], dtype=np.uint32)
    else:
        fl1 = (fl3 & np.uint32(0x803FFFFF)).astype(np.uint32)
    if s231_meta is not None and "dist_coll" in s231_meta:
        dc = np.asarray(s231_meta["dist_coll"], dtype=np.int32)
    elif "dist_coll" in ov_primary:
        dc = np.asarray(ov_primary["dist_coll"], dtype=np.int32)
    else:
        # Fail-closed dist_coll synthesis: 0 if IS_COLL, 10 ONLY if IS_NONCOLL_VALID, else -3564!
        dc = np.where(
            (fl1 & np.uint32(FLAG_IS_COLL)) != 0,
            np.int32(0),
            np.where((fl1 & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0, np.int32(10), np.int32(-3564)),
        )

    n_v7_drop = np.uint64(
        int(np.asarray(ov_primary.get("n_view67_blinded_dropped", ov_primary.get("n_view7_blinded_dropped", ov_primary.get("n_view6_blinded_dropped", 0)))).item())
    )

    out: dict[str, np.ndarray] = {
        "schema_version": np.uint32(SCHEMA_VERSION),
        "blinding_leaked_data_2526": np.uint64(0),
        "data_2526_sr_rows": np.uint64(0),
        "n_view7_blinded_dropped": n_v7_drop,
        "cat_id_encoding": np.asarray("s232_0_3"),
        "uid64": np.asarray(ov_primary["uid64"], dtype=np.uint64),
        "event_id": np.asarray(ov_primary["event_id"], dtype=np.uint64),
        "run": np.asarray(ov_primary["run"], dtype=np.uint32),
        "dist_coll": dc,
        "is_mc": np.asarray(ov_primary["is_mc"], dtype=np.uint8),
        "stream_tag": np.asarray(ov_primary["stream_tag"], dtype=np.uint8),
        "era_id": np.asarray(ov_primary["era_id"], dtype=np.uint8),
        "flags_s231": fl1,
        "flags_s232": fl3,
        "flags_s233": fl3,
    }

    def _emit_gsf_scheme(raw_tag: str, ov_s: Mapping[str, np.ndarray], cid_s: np.ndarray, tier_s: np.ndarray | None) -> None:
        canon_tag, view_pfx, mode = _canonicalize_scheme_tag(raw_tag)
        assert_overlay_blind_safe_v32(ov_s, label=f"s233_splice_scheme:{canon_tag}")
        _assert_uid64_equal(out["uid64"], ov_s, f"s233_splice_scheme:{canon_tag}")

        # Strict per-scheme column resolution (ZERO M9->M8/M7 bleed!)
        if mode == "m7":
            v_cands = ("daf_",)
            kap = _col(ov_s, "m7_kappa_bma")
            sig = _col(ov_s, "m7_sigma_kappa_bma")
            ln_bf = _col(ov_s, "m7_ln_bf_ift", "ln_bf_ift")
            c2_k = _col(ov_s, "chi2_kink_pb")
            neff = _col(ov_s, "m7_n_eff", "n_eff")
            pift = _col(ov_s, "m7_p_ift", "p_ift")
        elif mode == "gsf":
            v_cands = ("m8_", "daf_")
            kap = _col(ov_s, "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa", "m8c_kappa")
            sig = _col(ov_s, "gsf_sigma_kappa_bma", "m8_sigma_kappa_gsf", "m8_sigma_kappa", "m8c_sigma_kappa")
            ln_bf = _col(ov_s, "ln_bf_gsf", "ln_bf_ift")
            c2_k = _col(ov_s, "chi2_kink_gsf", "chi2_kink_pb")
            neff = _col(ov_s, "n_eff")
            pift = _col(ov_s, "p_ift_gsf", "p_ift")
        else:
            v_cands = ("m9_", "m8_", "daf_")
            kap = _col(ov_s, "m9_kappa_gsf", "m9_kappa", "gsf_kappa_bma", "m8_kappa_gsf")
            sig = _col(ov_s, "m9_sigma_kappa_gsf", "m9_sigma_kappa", "gsf_sigma_kappa_bma", "m8_sigma_kappa_gsf")
            ln_bf = _col(ov_s, "ln_bf_gsf", "ln_bf_ift")
            c2_k = _col(ov_s, "chi2_kink_gsf", "chi2_kink_pb")
            neff = _col(ov_s, "n_eff")
            pift = _col(ov_s, "p_ift_gsf", "p_ift")

        p3_k = _col(ov_s, "t3_s1_kappa")
        _ok_p3k = np.isfinite(p3_k) & (np.abs(p3_k) > 1.0e-9)
        p3 = np.where(_ok_p3k, 1.0 / np.where(_ok_p3k, np.abs(p3_k), 1.0), np.nan)
        p4 = _col(ov_s, *(f"{p}p0" for p in v_cands))
        dp10 = np.where(np.isfinite(p3) & np.isfinite(p4) & (p3 > 1.0), np.abs(p4 - p3) / p3, np.nan).astype(np.float32)

        # Missing S_q_4st MUST default to np.nan (NEVER 0.0!)
        sq_4st = np.where(
            np.isfinite(kap) & np.isfinite(sig) & (sig > 1.0e-12),
            np.abs(kap) / np.maximum(sig, 1.0e-12),
            np.nan,
        ).astype(np.float32)
        p_qpos = _col(ov_s, "p_gsf_qpos", default_val=np.nan)
        tail_p = _col(ov_s, "gsf_tail_prob", default_val=np.nan)
        core_p = _col(ov_s, "gsf_core_prob", default_val=np.nan)
        n_had_t = _col(ov_s, "vtx_n_hadron_trklts", dtype=np.uint8, default_val=0)
        vtx_pull = _col(ov_s, "trklt_vtx_pull", "vtx_chi2_red", dtype=np.float32, default_val=np.nan)
        ml_lo_m = _col(ov_s, "ml_logodds_mean", "ml_log_odds_mean", dtype=np.float32, default_val=np.nan)
        mg_arr = np.asarray(ov_s.get("ml_gamma", wp.ml_gamma if mode == "m9" else 0.0), dtype=np.float64)
        ml_gam = float(mg_arr.item() if mg_arr.ndim == 0 else (mg_arr.flat[0] if mg_arr.size > 0 else 0.0))

        sc_pfx = f"{canon_tag}__"
        out[f"{sc_pfx}cat_id"] = np.asarray(cid_s, dtype=np.int8)
        out[f"{sc_pfx}cat_a_tier"] = (
            np.asarray(tier_s, dtype=np.int8)
            if tier_s is not None
            else np.where(np.asarray(cid_s, dtype=np.int8) == CAT_A_4ST, CAT_A1_GOLD, CAT_A_TIER_NONE).astype(np.int8)
        )
        # Emit full Track-5 `S233_SCORE_CANONICAL_AND_ALIASES` contract:
        out[f"{sc_pfx}dchi2_ift"] = _col(ov_s, "chi2_int_red", dtype=np.float32)
        out[f"{sc_pfx}D2_ift"] = c2_k.astype(np.float32)
        out[f"{sc_pfx}Z_ift"] = _col(ov_s, "z_kappa_exact", dtype=np.float32)
        out[f"{sc_pfx}z_kink"] = np.sqrt(np.maximum(c2_k, 0.0)).astype(np.float32)
        out[f"{sc_pfx}delta_p10_4st"] = dp10
        out[f"{sc_pfx}S_q_4st"] = sq_4st
        out[f"{sc_pfx}t4_n_hits_st0"] = _col(ov_s, "n_planes_active", dtype=np.uint8, default_val=0)
        out[f"{sc_pfx}t4_n_planes_st0"] = _col(ov_s, "n_layers_active", dtype=np.uint8, default_val=0)
        out[f"{sc_pfx}chi2_int_red"] = _col(ov_s, "chi2_int_red", dtype=np.float32)
        out[f"{sc_pfx}p_int"] = _col(ov_s, "p_int", dtype=np.float32)
        out[f"{sc_pfx}z_kappa_exact"] = _col(ov_s, "z_kappa_exact", dtype=np.float32)
        out[f"{sc_pfx}z_nonbend"] = _col(ov_s, "z_nonbend", dtype=np.float32)
        out[f"{sc_pfx}chi2_kink_pb"] = _col(ov_s, "chi2_kink_pb", "chi2_kink_gsf", dtype=np.float32)
        out[f"{sc_pfx}chi2_kink_gsf"] = c2_k.astype(np.float32)
        out[f"{sc_pfx}n_eff"] = neff.astype(np.float32)
        out[f"{sc_pfx}f_active"] = _col(ov_s, "f_active", dtype=np.float32)
        out[f"{sc_pfx}ln_bf_ift"] = (ln_bf if mode == "m7" else _col(ov_s, "ln_bf_ift", "ln_bf_gsf")).astype(np.float32)
        out[f"{sc_pfx}ln_bf_gsf"] = ln_bf.astype(np.float32)
        out[f"{sc_pfx}p_ift"] = pift.astype(np.float32)
        out[f"{sc_pfx}dlnl_12"] = _col(ov_s, "dlnl_12", dtype=np.float32)
        out[f"{sc_pfx}f_merged"] = _col(ov_s, "f_merged", dtype=np.float32)
        out[f"{sc_pfx}delta_i_kappa"] = _col(ov_s, "delta_i_kappa", dtype=np.float32)
        out[f"{sc_pfx}f_info"] = _col(ov_s, "f_info", dtype=np.float32)
        out[f"{sc_pfx}p_gsf_qpos"] = p_qpos.astype(np.float32)
        out[f"{sc_pfx}gsf_tail_prob"] = tail_p.astype(np.float32)
        out[f"{sc_pfx}gsf_core_prob"] = core_p.astype(np.float32)
        out[f"{sc_pfx}vtx_n_hadron_trklts"] = n_had_t
        out[f"{sc_pfx}trklt_vtx_pull"] = vtx_pull
        out[f"{sc_pfx}ml_logodds_mean"] = ml_lo_m
        out[f"{sc_pfx}ml_gamma"] = np.full(n, ml_gam, dtype=np.float32)
        if mode == "m7":
            out[f"{sc_pfx}m7_kappa_bma"] = kap
            out[f"{sc_pfx}m7_sigma_kappa_bma"] = sig
        elif mode == "gsf":
            out[f"{sc_pfx}m8_kappa_gsf"] = kap
            out[f"{sc_pfx}m8_sigma_kappa_gsf"] = sig
        else:
            out[f"{sc_pfx}m9_kappa_gsf"] = kap
            out[f"{sc_pfx}m9_sigma_kappa_gsf"] = sig

        v_u8 = (_col(ov_s, *(f"{p}valid" for p in v_cands), dtype=np.int64, default_val=0) != 0).astype(np.uint8)
        n3_arr = np.maximum(_col(ov_s, "n_3st", dtype=np.int32, default_val=1), np.int32(1))
        lt = np.where(v_u8 != 0, n3_arr, np.int32(0))
        rm_s123 = _col(ov_s, *(f"{p}r_max_s123" for p in v_cands), "t4_r_max_s123", "t3_r_max_s123", dtype=np.float32)
        r_ift_f = _col(ov_s, *(f"{p}r_ift" for p in v_cands), dtype=np.float32)
        rm_all = _col(ov_s, *(f"{p}r_max_all" for p in v_cands), "t4_r_max_all", dtype=np.float32)
        rm_all = np.where(np.isfinite(rm_all), rm_all, np.maximum(rm_s123, r_ift_f)).astype(np.float32)

        view_cols = {
            "valid": v_u8,
            "charge": _col(ov_s, *(f"{p}charge" for p in v_cands), dtype=np.int8, default_val=0),
            "p0": p4.astype(np.float32),
            "px0": _col(ov_s, *(f"{p}px0" for p in v_cands), dtype=np.float32),
            "py0": _col(ov_s, *(f"{p}py0" for p in v_cands), dtype=np.float32),
            "pz0": _col(ov_s, *(f"{p}pz0" for p in v_cands), dtype=np.float32),
            "x0": _col(ov_s, *(f"{p}x0" for p in v_cands), dtype=np.float32),
            "y0": _col(ov_s, *(f"{p}y0" for p in v_cands), dtype=np.float32),
            "z0": _col(ov_s, *(f"{p}z0" for p in v_cands), dtype=np.float32),
            "x_vn": _col(ov_s, *(f"{p}x_vn" for p in v_cands), dtype=np.float32),
            "y_vn": _col(ov_s, *(f"{p}y_vn" for p in v_cands), dtype=np.float32),
            "x_v1": _col(ov_s, *(f"{p}x_v1" for p in v_cands), dtype=np.float32),
            "y_v1": _col(ov_s, *(f"{p}y_v1" for p in v_cands), dtype=np.float32),
            "x_v2": _col(ov_s, *(f"{p}x_v2" for p in v_cands), dtype=np.float32),
            "y_v2": _col(ov_s, *(f"{p}y_v2" for p in v_cands), dtype=np.float32),
            "x_trig": _col(ov_s, *(f"{p}x_trig" for p in v_cands), dtype=np.float32),
            "y_trig": _col(ov_s, *(f"{p}y_trig" for p in v_cands), dtype=np.float32),
            "n_hits_st0": _col(ov_s, "n_planes_active", dtype=np.uint8, default_val=0),
            "n_planes_st0": _col(ov_s, "n_layers_active", dtype=np.uint8, default_val=0),
            "hit_set": _col(ov_s, *(f"{p}hit_set" for p in v_cands), "t4_hit_set", dtype=np.uint32, default_val=0),
            "r_max_s123": rm_s123,
            "r_max_all": rm_all,
            "long_tracks": lt,
        }
        for suf, arr in view_cols.items():
            out[f"{view_pfx}{suf}"] = arr

    _emit_gsf_scheme(scheme_tag, ov_primary, cat_id, cat_a_tier)
    if extra_scheme_overlays:
        for stag, (ov_e, cid_e, tier_e) in extra_scheme_overlays.items():
            _emit_gsf_scheme(stag, ov_e, cid_e, tier_e)

    # Emit bipartite-matched stock 92edaf0d 4ST views (`Fwd`, `Bwd`, `92edaf0d-Bi`)
    base_3st = (
        np.asarray(pass_3st_base, dtype=bool)
        if pass_3st_base is not None
        else (s231_meta["pass_3st_base"] if (s231_meta is not None and "pass_3st_base" in s231_meta) else (np.asarray(cat_id, dtype=np.int8) != CAT_NONE))
    )
    pbsb_use = (
        np.asarray(is_pb_sideband, dtype=bool)
        if is_pb_sideband is not None
        else (s231_meta["is_pb_sideband"] if (s231_meta is not None and "is_pb_sideband" in s231_meta) else np.zeros(n, dtype=bool))
    )
    if "mt_evt_off" in ov_primary:
        for pfx, cid_coll, sch_names in (
            ("t4_fwd_", COLL_CKF_4ST_FWD, ("Fwd",)),
            ("t4_bwd_", COLL_CKF_4ST_BWD, ("Bwd",)),
            ("t4_bi_", COLL_CKF_4ST_BI, ("92edaf0d-Bi", "Bi")),
        ):
            pr = pair_collection_across_events(ov_primary, cid_coll)
            mi = pr["matched4_mt_idx"]
            v_ok = (mi >= 0)
            px_c = _safe_gather(np.asarray(ov_primary["mt_px0"], dtype=np.float32), mi, np.float32(np.nan))
            py_c = _safe_gather(np.asarray(ov_primary["mt_py0"], dtype=np.float32), mi, np.float32(np.nan))
            pz_c = _safe_gather(np.asarray(ov_primary["mt_pz0"], dtype=np.float32), mi, np.float32(np.nan))
            x0_c = _safe_gather(np.asarray(ov_primary["mt_x0"], dtype=np.float32), mi, np.float32(np.nan))
            y0_c = _safe_gather(np.asarray(ov_primary["mt_y0"], dtype=np.float32), mi, np.float32(np.nan))
            z0_c = _safe_gather(np.asarray(ov_primary["mt_z0"], dtype=np.float32), mi, np.float32(np.nan))

            out[f"{pfx}valid"] = v_ok.astype(np.uint8)
            out[f"{pfx}charge"] = _safe_gather(np.asarray(ov_primary["mt_charge"], dtype=np.int8), mi, np.int8(0))
            out[f"{pfx}p0"] = _safe_gather(np.asarray(ov_primary["mt_p0"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}px0"], out[f"{pfx}py0"], out[f"{pfx}pz0"] = px_c, py_c, pz_c
            out[f"{pfx}x0"], out[f"{pfx}y0"], out[f"{pfx}z0"] = x0_c, y0_c, z0_c

            x0_64, y0_64, z0_64 = x0_c.astype(np.float64), y0_c.astype(np.float64), z0_c.astype(np.float64)
            px_64, py_64, pz_64 = px_c.astype(np.float64), py_c.astype(np.float64), pz_c.astype(np.float64)
            ok_ext = (
                v_ok & np.isfinite(x0_64) & np.isfinite(y0_64) & np.isfinite(z0_64)
                & np.isfinite(px_64) & np.isfinite(py_64) & np.isfinite(pz_64)
                & (pz_64 > 1.0e-6) & (z0_64 < -1500.0)
            )
            tx_64 = np.where(ok_ext, px_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
            ty_64 = np.where(ok_ext, py_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
            for p_tag, z_pl in (("vn", Z_VN_MM), ("v1", Z_V1_MM), ("v2", Z_V2_MM)):
                dz_pl = z_pl - z0_64
                out[f"{pfx}x_{p_tag}"] = np.where(ok_ext, x0_64 + tx_64 * dz_pl, np.nan).astype(np.float32)
                out[f"{pfx}y_{p_tag}"] = np.where(ok_ext, y0_64 + ty_64 * dz_pl, np.nan).astype(np.float32)

            out[f"{pfx}chi2"] = _safe_gather(np.asarray(ov_primary["mt_chi2"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}ndof"] = _safe_gather(np.asarray(ov_primary["mt_ndof"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}n_layers"] = _safe_gather(np.asarray(ov_primary["mt_n_layers"], dtype=np.uint8), mi, np.uint8(0))
            nh0_c = _safe_gather(np.asarray(ov_primary["mt_n_hits_st0"], dtype=np.uint8), mi, np.uint8(0))
            np0_c = _safe_gather(np.asarray(ov_primary["mt_n_planes_st0"], dtype=np.uint8), mi, np.uint8(0))
            out[f"{pfx}n_hits_st0"], out[f"{pfx}n_planes_st0"] = nh0_c, np0_c
            out[f"{pfx}hit_set"] = _safe_gather(np.asarray(ov_primary["mt_hit_set"], dtype=np.uint32), mi, np.uint32(0))
            out[f"{pfx}r_max_s123"] = _safe_gather(np.asarray(ov_primary["mt_r_max_s123"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}r_max_all"] = _safe_gather(np.asarray(ov_primary["mt_r_max_all"], dtype=np.float32), mi, np.float32(np.nan))
            out[f"{pfx}long_tracks"] = np.where(v_ok, np.maximum(pr["n_4st_evt"].astype(np.int32), np.int32(1)), np.int32(0))

            pass_a_sch, _, _ = _stock_4st_cat_a_mask(ov_primary, mi, wp, apply_kinematics=True)
            tax_sch = classify_4class_lossless_taxonomy(
                base_3st, v_ok, pr["matched4_rank"], pr["jaccard"],
                v_ok & (nh0_c >= 1), pass_a_sch, pbsb_use,
            )
            for sname in sch_names:
                out[f"{sname}__cat_id"] = tax_sch["cat_id"]
                out[f"{sname}__t4_n_hits_st0"] = nh0_c
                out[f"{sname}__t4_n_planes_st0"] = np0_c

    assert_overlay_blind_safe_v32(out, label=f"s233_splice_out:{scheme_tag}")
    return out


# Exact Stage-231 30-bin (5 y x 6 q/E) and 35-bin (5 y x 7 q/E) binning edges
_S231_Y_EDGES = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
_S231_QOP_EDGES_6 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)
_S231_QOP_EDGES_7 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, 0.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)


def _compute_reco_bins_s233(
    x_vn: np.ndarray,
    y_vn: np.ndarray,
    x_v1: np.ndarray,
    y_v1: np.ndarray,
    p0_gev: np.ndarray,
    charge: np.ndarray,
    runs: np.ndarray,
    crossing_angle: np.ndarray,
    n_tr: int,
    *,
    s_q: np.ndarray | None = None,
    sq_unsigned_thresh: float = 2.0,
    is_3st_fallback: np.ndarray | None = None,
    los_sign: float = -12.0,
) -> np.ndarray:
    """
    Exact Stage-231 / Track-5 LOS pseudorapidity `y_mu` and `q / (p0 / 0.8)` binning:
      - Delegates directly to `_s231_compute_los_rapidity_and_bins` with exact 8 positional
        + keyword arguments `(x_vn, y_vn, x_v1, y_v1, p0_gev, charge, runs, crossing_angle,
        n_truth_bins=n_tr, s_q=..., sq_unsigned_thresh=..., is_3st_fallback=...)`.
      - Self-contained fallback matches `s231_unified_43st_bkg_engine.py:1748-1816` 1:1!
    """
    if _s231_compute_los_rapidity_and_bins is not None:
        _y_mu, _qop, bins = _s231_compute_los_rapidity_and_bins(
            x_vn, y_vn, x_v1, y_v1, p0_gev, charge, runs, crossing_angle,
            n_truth_bins=n_tr,
            s_q=s_q,
            sq_unsigned_thresh=sq_unsigned_thresh,
            is_3st_fallback=is_3st_fallback,
            los_sign=los_sign,
        )
        return np.asarray(bins, dtype=np.int64)

    x_avg = 0.5 * (np.asarray(x_vn, dtype=np.float64) + np.asarray(x_v1, dtype=np.float64))
    y_avg = 0.5 * (np.asarray(y_vn, dtype=np.float64) + np.asarray(y_v1, dtype=np.float64))
    ca_in = np.asarray(crossing_angle, dtype=np.float64)
    runs_i = np.asarray(runs, dtype=np.int64)
    is_neg_ca = (
        (runs_i < 14000)
        | ((runs_i >= 200080) & (runs_i <= 200090))
        | ((runs_i >= 200104) & (runs_i <= 200115))
        | ((runs_i >= 200131) & (runs_i <= 200136))
        | ((runs_i >= 200205) & (runs_i <= 200212))
    )
    ca = np.where(np.isfinite(ca_in) & (np.abs(ca_in) > 1.0), ca_in, np.where(is_neg_ca, -160.0, 150.0))
    y_los = 480000.0 * np.tan(ca * 1.0e-6) + float(los_sign)
    r_rel = np.hypot(x_avg, y_avg - y_los)
    theta = np.arctan2(np.maximum(r_rel, 1.0e-6), 480000.0)
    y_mu = -np.log(np.tan(0.5 * theta))

    p0 = np.asarray(p0_gev, dtype=np.float64)
    q_f = np.asarray(charge, dtype=np.float64)
    e_est = p0 / 0.8
    _ok_e = (np.abs(q_f) == 1.0) & np.isfinite(e_est) & (e_est > 0.0)
    qop_est = np.where(_ok_e, q_f / np.where(_ok_e, e_est, 1.0), np.nan)

    iy = np.digitize(y_mu, _S231_Y_EDGES) - 1
    ok_y = (iy >= 0) & (iy < 5) & np.isfinite(y_mu)
    if n_tr == 30:
        ie = np.digitize(qop_est, _S231_QOP_EDGES_6) - 1
        ok = ok_y & (ie >= 0) & (ie < 6) & np.isfinite(qop_est)
        return np.where(ok, iy * 6 + ie, -1).astype(np.int64)
    if n_tr != 35:
        raise ValueError(f"Unsupported n_tr={n_tr}; expected 30 or 35")

    ie = np.digitize(qop_est, _S231_QOP_EDGES_7) - 1
    ok = ok_y & (ie >= 0) & (ie < 7) & np.isfinite(qop_est)
    hi_e = np.isfinite(e_est) & (e_est >= 1000.0)
    if is_3st_fallback is not None:
        ie = np.where(hi_e & np.asarray(is_3st_fallback, dtype=bool), 3, ie)
    if s_q is not None and sq_unsigned_thresh > 0.0:
        sq_a = np.asarray(s_q, dtype=np.float64)
        ie = np.where(hi_e & ((~np.isfinite(sq_a)) | (sq_a < float(sq_unsigned_thresh))), 3, ie)
    return np.where(ok, iy * 7 + ie, -1).astype(np.int64)


def _reco_category_yield_vector(
    ov: Mapping[str, np.ndarray],
    cat_id: np.ndarray,
    weights: np.ndarray,
    n_tr: int,
    *,
    t3_los_meta: Mapping[str, np.ndarray] | None = None,
    mode: str = "m9",
) -> np.ndarray:
    """
    Build exact reconstructed-space 3*n_tr yield vector `[Cat-A(n_tr), Cat-B1(n_tr), Cat-B2(n_tr)]`
    using shifted 4ST `(x_vn, y_vn, x_v1, y_v1, p0, charge, S_q)` for `Cat-A` and immutable 3ST
    `t3_*` LOS kinematics (`+0.19 GeV` Pb dE/dx, `is_3st_fallback=True`) for `Cat-B1`/`Cat-B2`!
    """
    cid = np.asarray(cat_id, dtype=np.int8)
    w = np.asarray(weights, dtype=np.float64)
    n = cid.size
    runs = np.asarray(ov["run"], dtype=np.int64)
    ca = (
        np.asarray(t3_los_meta["crossing_angle"], dtype=np.float64)
        if (t3_los_meta is not None and "crossing_angle" in t3_los_meta)
        else _col(ov, "crossing_angle", default_val=np.nan)
    )

    v_cands = ("m9_", "m8_", "daf_") if mode == "m9" else (("daf_",) if mode == "m7" else ("m8_", "daf_"))
    x_vn4 = _col(ov, *(f"{p}x_vn" for p in v_cands))
    y_vn4 = _col(ov, *(f"{p}y_vn" for p in v_cands))
    x_v14 = _col(ov, *(f"{p}x_v1" for p in v_cands))
    y_v14 = _col(ov, *(f"{p}y_v1" for p in v_cands))
    p04 = _col(ov, *(f"{p}p0" for p in v_cands))
    q4 = _col(ov, *(f"{p}charge" for p in v_cands), dtype=np.int64, default_val=0)
    kap4 = _col(ov, "m9_kappa_gsf", "m9_kappa", "gsf_kappa_bma", "m8_kappa_gsf", "m7_kappa_bma") if mode == "m9" else (
        _col(ov, "m7_kappa_bma") if mode == "m7" else _col(ov, "gsf_kappa_bma", "m8_kappa_gsf", "m8_kappa")
    )
    sig4 = _col(ov, "m9_sigma_kappa_gsf", "m9_sigma_kappa", "gsf_sigma_kappa_bma", "m8_sigma_kappa_gsf", "m7_sigma_kappa_bma") if mode == "m9" else (
        _col(ov, "m7_sigma_kappa_bma") if mode == "m7" else _col(ov, "gsf_sigma_kappa_bma", "m8_sigma_kappa_gsf", "m8_sigma_kappa")
    )
    sq4 = np.where(np.isfinite(kap4) & np.isfinite(sig4) & (sig4 > 1.0e-12), np.abs(kap4) / np.maximum(sig4, 1.0e-12), np.nan)
    b4 = _compute_reco_bins_s233(
        x_vn4, y_vn4, x_v14, y_v14, p04, q4, runs, ca, n_tr,
        s_q=sq4, sq_unsigned_thresh=2.0, is_3st_fallback=np.zeros(n, dtype=bool),
    )

    if t3_los_meta is not None and all(k in t3_los_meta for k in ("t3_x_vn", "t3_y_vn", "t3_x_v1", "t3_y_v1", "t3_p0", "t3_charge")):
        b3 = _compute_reco_bins_s233(
            t3_los_meta["t3_x_vn"], t3_los_meta["t3_y_vn"],
            t3_los_meta["t3_x_v1"], t3_los_meta["t3_y_v1"],
            np.asarray(t3_los_meta["t3_p0"], dtype=np.float64) + 0.19,
            t3_los_meta["t3_charge"], runs, ca, n_tr,
            s_q=None, is_3st_fallback=np.ones(n, dtype=bool),
        )
    else:
        k3 = _col(ov, "t3_s1_kappa")
        _ok_k3 = np.isfinite(k3) & (np.abs(k3) > 1.0e-9)
        p3 = np.where(_ok_k3, 1.0 / np.where(_ok_k3, np.abs(k3), 1.0) + 0.19, np.nan)
        q3 = np.where(np.isfinite(k3) & (k3 != 0.0), np.where(k3 > 0.0, 1, -1), 0)
        b3 = _compute_reco_bins_s233(
            x_vn4, y_vn4, x_v14, y_v14, p3, q3, runs, ca, n_tr,
            s_q=None, is_3st_fallback=np.ones(n, dtype=bool),
        )

    vec = np.zeros(3 * n_tr, dtype=np.float64)
    w_ok = np.isfinite(w) & (w > 0.0)
    m_a = w_ok & (cid == CAT_A_4ST) & (b4 >= 0) & (b4 < n_tr)
    if bool(np.any(m_a)):
        vec[0:n_tr] = np.bincount(b4[m_a], weights=w[m_a], minlength=n_tr)
    m_b1 = w_ok & (cid == CAT_B1_3ST_SHWFB) & (b3 >= 0) & (b3 < n_tr)
    if bool(np.any(m_b1)):
        vec[n_tr : 2 * n_tr] = np.bincount(b3[m_b1], weights=w[m_b1], minlength=n_tr)
    m_b2 = w_ok & (cid == CAT_B2_3ST_PBSB) & (b3 >= 0) & (b3 < n_tr)
    if bool(np.any(m_b2)):
        vec[2 * n_tr : 3 * n_tr] = np.bincount(b3[m_b2], weights=w[m_b2], minlength=n_tr)
    return vec


def build_s233_syst_templates_npz(
    ov_nominal: Mapping[str, np.ndarray],
    shifted_overlays_by_syst: Mapping[str, Mapping[str, np.ndarray]],
    *,
    pass_3st_base: np.ndarray,
    is_pb_sideband: np.ndarray,
    weights: np.ndarray,
    wp: S233WorkingPoint,
    out_npz_path: Path,
    t3_los_meta: Mapping[str, np.ndarray] | None = None,
    clean_align_eigen_overlays: Sequence[Mapping[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """
    Export Level-B reconstructed-bin shifted systematic template vectors `s233_syst_templates.npz`
    matching Track-5's exact `<ntr>__<SystName>` contract for BOTH `ntr = 35` and `ntr = 30`:
      - `35__CleanAlign_S233` shape `(105, 6)` & `30__CleanAlign_S233` shape `(90, 6)` when 6 eigenmodes
        are supplied (either via `clean_align_eigen_overlays` or `CleanAlign_S233_e0..e5` keys!),
      - `35__GSF_Moliere_Shape` & `30__GSF_Moliere_Shape`,
      - `35__ML_Domain_Shift` & `30__ML_Domain_Shift`,
      - Plus any carried-forward Stage-232 templates (`Align_S123_RotY`, `Pb_MS_Tail`, `DAF_Clutter_Sens`, `IFT_LayerEff_DM`)!
    """
    assert_overlay_blind_safe_v32(ov_nominal, label="syst_nominal")
    ref_uid = np.asarray(ov_nominal["uid64"], dtype=np.uint64)
    n_ev = ref_uid.size
    base = np.asarray(pass_3st_base, dtype=bool)
    pbsb = np.asarray(is_pb_sideband, dtype=bool)
    w = np.asarray(weights, dtype=np.float64)
    nom_mode = "m9" if wp.ml_gamma > 0.0 else "gsf"

    def _cat_and_vecs(ov: Mapping[str, np.ndarray], mode: str) -> tuple[np.ndarray, np.ndarray]:
        v_cands = ("m9_", "m8_", "daf_") if mode == "m9" else (("daf_",) if mode == "m7" else ("m8_", "daf_"))
        v = _col(ov, *(f"{p}valid" for p in v_cands), dtype=np.int64, default_val=0) != 0
        ne_arr = _col(ov, "m7_n_eff", "n_eff", default_val=0.0) if mode == "m7" else _col(ov, "n_eff", default_val=0.0)
        tax = classify_4class_lossless_taxonomy(
            base, v, np.zeros(n_ev, dtype=np.int64), np.where(v, 1.0, 0.0),
            ne_arr >= 0.5,
            evaluate_s233_cat_a_mask(ov, wp, apply_kinematics=True, model_mode=mode),
            pbsb, w,
        )
        y35 = _reco_category_yield_vector(ov, tax["cat_id"], w, 35, t3_los_meta=t3_los_meta, mode=mode)
        y30 = _reco_category_yield_vector(ov, tax["cat_id"], w, 30, t3_los_meta=t3_los_meta, mode=mode)
        return (y35, y30)

    y_nom_35, y_nom_30 = _cat_and_vecs(ov_nominal, nom_mode)
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.uint32(SCHEMA_VERSION),
        "blinding_leaked_data_2526": np.uint64(0),
        "data_2526_sr_rows": np.uint64(0),
        "35__Nominal": y_nom_35,
        "30__Nominal": y_nom_30,
    }
    summary: dict[str, Any] = {}

    # Detect and pack 6 CleanAlign_S233 eigenmodes into 2D `(3*n_tr, 6)`!
    eig_list: list[Mapping[str, np.ndarray]] = list(clean_align_eigen_overlays) if clean_align_eigen_overlays else []
    consumed_keys: set[str] = set()
    if not eig_list:
        e_keys = [f"CleanAlign_S233_e{i}" for i in range(6)]
        if all(ek in shifted_overlays_by_syst for ek in e_keys):
            eig_list = [shifted_overlays_by_syst[ek] for ek in e_keys]
            consumed_keys.update(e_keys)

    if eig_list:
        mat35 = np.zeros((105, len(eig_list)), dtype=np.float64)
        mat30 = np.zeros((90, len(eig_list)), dtype=np.float64)
        for ei, ov_e in enumerate(eig_list):
            assert_overlay_blind_safe_v32(ov_e, label=f"syst_clean_align_e{ei}")
            _assert_uid64_equal(ref_uid, ov_e, f"syst_clean_align_e{ei}")
            ye35, ye30 = _cat_and_vecs(ov_e, nom_mode)
            mat35[:, ei] = ye35 - y_nom_35
            mat30[:, ei] = ye30 - y_nom_30
        arrays["35__CleanAlign_S233"] = mat35
        arrays["30__CleanAlign_S233"] = mat30
        summary["CleanAlign_S233"] = {
            "shape_35": list(mat35.shape),
            "shape_30": list(mat30.shape),
            "frobenius_norm_35": float(np.linalg.norm(mat35)),
            "frobenius_norm_30": float(np.linalg.norm(mat30)),
        }

    for syst_name, ov_sh in shifted_overlays_by_syst.items():
        if syst_name in consumed_keys:
            continue
        assert_overlay_blind_safe_v32(ov_sh, label=f"syst_shift:{syst_name}")
        _assert_uid64_equal(ref_uid, ov_sh, f"syst_shift:{syst_name}")
        sh_mode = "gsf" if syst_name == "ML_Domain_Shift" else nom_mode
        ys35, ys30 = _cat_and_vecs(ov_sh, sh_mode)
        d35 = ys35 - y_nom_35
        d30 = ys30 - y_nom_30
        arrays[f"35__{syst_name}"] = d35
        arrays[f"30__{syst_name}"] = d30
        summary[syst_name] = {
            "l2_norm_35": float(np.linalg.norm(d35)),
            "l2_norm_30": float(np.linalg.norm(d30)),
            "delta_cat_a_total_35": float(np.sum(d35[:35])),
            "delta_total_35": float(np.sum(d35)),
        }

    write_npz_atomic(out_npz_path, arrays)
    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "out_npz": str(out_npz_path),
        "templates": summary,
    }


# -----------------------------------------------------------------------------
# 10. Metadata Join Helper (with Inert S231 Storage & 294010 Policy) & CLI
# -----------------------------------------------------------------------------
def _load_s231_metadata_join(
    overlay: Mapping[str, np.ndarray],
    s231_npz: Path | None,
    *,
    sample_name: str = "",
) -> dict[str, np.ndarray]:
    if sample_name.lower() in NO_SPLICE_STANDALONE_SAMPLES:
        raise RuntimeError(f"Sample {sample_name!r} is regenerated standalone MC and must not join frozen S231 SoA!")
    n = len(overlay["uid64"])
    out: dict[str, np.ndarray] = {
        "pass_3st_base": _col(overlay, "m9_valid", "m8_valid", "daf_valid", dtype=np.int64, default_val=0) != 0,
        "is_pb_sideband": np.zeros(n, dtype=bool),
        "weight": np.ones(n, dtype=np.float64),
        "truth_p_gev": np.full(n, np.nan, dtype=np.float64),
        "truth_charge": np.zeros(n, dtype=np.int64),
    }
    if s231_npz is None:
        return out
    # Allow inert `pmt_width` strictly while reading frozen S231 metadata (NEVER copied to `out`!)
    s231 = load_npz_overlay(
        s231_npz, label=f"s231_meta:{s231_npz}", require_blinding_scalars=False, allow_inert_s231_storage=True
    )
    # Exclude CaloNu NH run 294010 inside frozen S231 `nh` metadata!
    if "run" in s231 and (sample_name.lower() == "nh" or "nh" in s231_npz.name.lower()):
        keep_294 = np.asarray(s231["run"], dtype=np.int64) != CALONU_NH_RUN_ID
        if not bool(np.all(keep_294)):
            s231 = {
                k: (v[keep_294] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == keep_294.size else v)
                for k, v in s231.items()
            }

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
    for k in (
        "truth_p_gev", "r0_kappa", "truth_vx", "truth_vy", "truth_vz",
        "t3_px0", "t3_py0", "t3_pz0", "t3_p0",
        "t3_x_vn", "t3_y_vn", "t3_x_v1", "t3_y_v1", "crossing_angle",
    ):
        if k in s231:
            out[k] = np.asarray(s231[k][idx], dtype=np.float64)
    for k in ("truth_charge", "t3_charge"):
        if k in s231:
            out[k] = np.asarray(s231[k][idx], dtype=np.int64)
    for k in ("flags_s231", "dist_coll"):
        if k in s231:
            out[k] = np.asarray(s231[k][idx])
    return out


def _parse_kv_paths(items: Sequence[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not items:
        return out
    for it in items:
        if "=" not in it:
            raise SystemExit(f"Expected <key>=<path>, got {it!r}")
        k, p = it.split("=", 1)
        out[k.strip()] = Path(p.strip())
    return out


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 233 Track 4 (Module 2B): Working-Point Freeze, 11-Model Benchmark, Exact-GRL Era-A Closure & Track-5 Splice/Syst Exporters"
    )
    ap.add_argument("--stage", required=True, choices=("optimize_wp", "benchmark", "eraA_closure", "export_splice", "export_syst"))
    ap.add_argument("--wp-json", type=Path, required=True)
    ap.add_argument("--mc-sig-overlay", type=Path, default=None)
    ap.add_argument("--mc-sig-meta", type=Path, default=None)
    ap.add_argument("--mc-sig-by-gamma", type=str, nargs="*", default=None)
    ap.add_argument("--mc-bkg-by-gamma", type=str, nargs="*", default=None)
    ap.add_argument("--mc-bkg-meta", type=Path, default=None)
    ap.add_argument("--cr-data-by-gamma", type=str, nargs="*", default=None)
    ap.add_argument("--cr-fluka-by-gamma", type=str, nargs="*", default=None)
    ap.add_argument("--cr-fluka-meta", type=Path, default=None)
    ap.add_argument("--cr-data-m7-overlay", type=Path, default=None)
    ap.add_argument("--vr-ratios-json", type=Path, default=None)
    ap.add_argument("--model-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--nh-model-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--nh-meta", type=Path, default=None)
    ap.add_argument("--cr-data-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--cr-fluka-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--mc-ctx-npz", type=Path, default=None, help="Optional ML ctx .npz for s233_ift_hit_5class_anatomy.json")
    ap.add_argument("--muongun-overlay", type=Path, default=None, help="Optional MuonGun overlay for measured quantiles_z_pb")
    ap.add_argument("--eraA-data-rungs", type=str, nargs="*", default=None)
    ap.add_argument("--eraA-mc-rungs", type=str, nargs="*", default=None)
    ap.add_argument("--eraA-data-meta", type=Path, default=None)
    ap.add_argument("--mc-weights-include-era-b-in-era1", action="store_true", default=None)
    ap.add_argument("--extra-scheme-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--syst-overlays", type=str, nargs="*", default=None)
    ap.add_argument("--scheme-tag", type=str, default="M9-Hybrid")
    ap.add_argument("--sample-name", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=Path("workbook/stage233_study/bench"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-npz", type=Path, default=None)
    ap.add_argument("--allow-gate2-diag", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(argv)

    if args.stage == "optimize_wp":
        sig_map = {float(k): load_npz_overlay(p, label=f"sig_g{k}") for k, p in _parse_kv_paths(args.mc_sig_by_gamma).items()}
        crd_map = {float(k): load_npz_overlay(p, label=f"crd_g{k}") for k, p in _parse_kv_paths(args.cr_data_by_gamma).items()}
        crf_map = {float(k): load_npz_overlay(p, label=f"crf_g{k}") for k, p in _parse_kv_paths(args.cr_fluka_by_gamma).items()}
        if not sig_map or not crd_map or not crf_map:
            raise SystemExit("optimize_wp requires --mc-sig-by-gamma, --cr-data-by-gamma, --cr-fluka-by-gamma")
        bkg_map = {float(k): load_npz_overlay(p, label=f"bkg_g{k}") for k, p in _parse_kv_paths(args.mc_bkg_by_gamma).items()} or None
        meta_sig = _load_s231_metadata_join(next(iter(sig_map.values())), args.mc_sig_meta)
        meta_bkg = _load_s231_metadata_join(next(iter(bkg_map.values())), args.mc_bkg_meta, sample_name="nh") if bkg_map else None
        meta_crf = _load_s231_metadata_join(next(iter(crf_map.values())), args.cr_fluka_meta)
        ov_m7 = load_npz_overlay(args.cr_data_m7_overlay, label="cr_m7") if args.cr_data_m7_overlay else None
        vr_map = None
        if args.vr_ratios_json is not None:
            raw_vr = json.loads(args.vr_ratios_json.read_text(encoding="utf-8"))
            vr_map = {float(k): v for k, v in raw_vr.items()}

        res = optimize_and_freeze_s233_working_point(
            sig_map, meta_sig["pass_3st_base"], meta_sig["truth_p_gev"], meta_sig["truth_charge"],
            crd_map, crf_map, args.wp_json,
            out_gate2_json=args.out_dir / "s233_gate2_and_rad_cr.json",
            out_gamma_scan_json=args.out_dir / "s233_gamma_homotopy_scan.json",
            ov_bkg_by_gamma=bkg_map,
            bkg_base_mask=None if meta_bkg is None else meta_bkg["pass_3st_base"],
            w_sig=meta_sig["weight"],
            w_bkg=None if meta_bkg is None else meta_bkg["weight"],
            w_fluka=meta_crf["weight"],
            ov_cr_data_m7=ov_m7,
            vr_ratios_by_gamma=vr_map,
            allow_gate2_diag=args.allow_gate2_diag,
        )
        print(f"[s233_benchmark_and_closure] Froze WP={res['frozen']} (gamma*={res['frozen_wp']['ml_gamma']}) -> {args.wp_json}")
        return 0

    wp_payload = json.loads(args.wp_json.read_text(encoding="utf-8"))
    g2_fin = wp_payload.get("gate2_and_gate2b_final_audit", {})
    if (
        wp_payload.get("used_eraA_sr_in_optimization", True)
        or (wp_payload.get("frozen") is not True)
        or (g2_fin.get("all_pass_all_gates", g2_fin.get("all_pass_gate2_and_2b")) is not True)
    ):
        raise RuntimeError("[GATE D1/D2 FAIL-CLOSED] Working point JSON is NOT Gate-2/2b/2c-passed & frozen without Era-A SR!")
    wp = S233WorkingPoint(**wp_payload["frozen_wp"])

    if args.stage == "benchmark":
        ov_map = {k: load_npz_overlay(p, label=f"bench:{k}") for k, p in _parse_kv_paths(args.model_overlays).items()}
        if not ov_map and args.mc_sig_overlay is not None:
            ov_map = {"M9c_SeedFormer_Hybrid": load_npz_overlay(args.mc_sig_overlay, label="bench:M9c")}
        if not ov_map:
            raise SystemExit("benchmark requires --model-overlays or --mc-sig-overlay")
        ref_ov = next(iter(ov_map.values()))
        meta_sig = _load_s231_metadata_join(ref_ov, args.mc_sig_meta)
        nh_map = {k: load_npz_overlay(p, label=f"nh:{k}") for k, p in _parse_kv_paths(args.nh_model_overlays).items()} or None
        meta_nh = _load_s231_metadata_join(next(iter(nh_map.values())), args.nh_meta, sample_name="nh") if nh_map else None
        crd_map = {k: load_npz_overlay(p, label=f"crd:{k}") for k, p in _parse_kv_paths(args.cr_data_overlays).items()} or None
        crf_map = {k: load_npz_overlay(p, label=f"crf:{k}") for k, p in _parse_kv_paths(args.cr_fluka_overlays).items()} or None
        meta_crf = None
        if crf_map:
            crf_ref_uid = np.asarray(next(iter(crf_map.values()))["uid64"], dtype=np.uint64)
            for ck_f, ov_cf in crf_map.items():
                _assert_uid64_equal(crf_ref_uid, ov_cf, f"crf_map:{ck_f}")
            meta_crf = _load_s231_metadata_join(next(iter(crf_map.values())), args.cr_fluka_meta)
        tvtx = (
            (meta_sig["truth_vx"], meta_sig["truth_vy"], meta_sig["truth_vz"])
            if all(k in meta_sig for k in ("truth_vx", "truth_vy", "truth_vz"))
            else None
        )
        res = run_all_models_benchmark(
            ov_map, meta_sig["pass_3st_base"], meta_sig["truth_p_gev"], meta_sig["truth_charge"], wp,
            weights=meta_sig["weight"], truth_vtx_xyz=tvtx,
            r0_s231_cat_a=meta_sig.get("r0_cat_a"), r0_s231_kappa=meta_sig.get("r0_kappa"),
            nh_overlays_by_model=nh_map,
            nh_base_mask=None if meta_nh is None else meta_nh["pass_3st_base"],
            nh_weights=None if meta_nh is None else meta_nh["weight"],
            cr_data_by_model=crd_map, cr_fluka_by_model=crf_map,
            w_fluka=None if meta_crf is None else meta_crf["weight"],
        )
        ov_mg = load_npz_overlay(args.muongun_overlay, label="bench_muongun") if args.muongun_overlay else None
        out_p = args.out_json or (args.out_dir / "s233_ablation_10method.json")
        write_json_atomic(out_p, res)
        write_json_atomic(args.out_dir / "s233_gsf_moliere_calibration.json", build_gsf_calibration_json(res, ov_muongun=ov_mg))
        if args.mc_ctx_npz is not None:
            write_json_atomic(args.out_dir / "s233_ift_hit_5class_anatomy.json", build_ift_hit_5class_anatomy_json(args.mc_ctx_npz))
        print(f"[s233_benchmark_and_closure] Wrote {len(res['models'])}-model benchmark & calibration JSONs -> {args.out_dir}")
        return 0

    if args.stage == "eraA_closure":
        d_rungs = {k: load_npz_overlay(p, label=f"eraA_d:{k}") for k, p in _parse_kv_paths(args.eraA_data_rungs).items()}
        m_rungs = {k: load_npz_overlay(p, label=f"eraA_m:{k}") for k, p in _parse_kv_paths(args.eraA_mc_rungs).items()}
        if not d_rungs or not m_rungs:
            raise SystemExit("eraA_closure requires --eraA-data-rungs and --eraA-mc-rungs")
        meta_d = _load_s231_metadata_join(next(iter(d_rungs.values())), args.eraA_data_meta)
        meta_m = _load_s231_metadata_join(next(iter(m_rungs.values())), args.mc_sig_meta)
        res = evaluate_s233_eraA_closure(
            d_rungs, m_rungs,
            meta_d["pass_3st_base"], meta_m["pass_3st_base"],
            meta_d["is_pb_sideband"], meta_m["is_pb_sideband"],
            meta_m["weight"], wp,
            r0_cat_a_data=meta_d.get("r0_cat_a"), r0_cat_a_mc=meta_m.get("r0_cat_a"),
            mc_weights_include_era_b_in_era1=args.mc_weights_include_era_b_in_era1,
        )
        out_p = args.out_json or (args.out_dir / "s233_eraA_closure.json")
        write_json_atomic(out_p, res)
        print(f"[s233_benchmark_and_closure] Wrote exact-GRL Era-A closure -> {out_p}")
        return 0

    if args.stage == "export_splice":
        if not args.mc_sig_overlay or not args.out_npz:
            raise SystemExit("export_splice requires --mc-sig-overlay and --out-npz")
        ov = load_npz_overlay(args.mc_sig_overlay, label="splice_primary")
        ref_uid = np.asarray(ov["uid64"], dtype=np.uint64)
        meta = _load_s231_metadata_join(ov, args.mc_sig_meta, sample_name=args.sample_name)
        n_ev = ref_uid.size
        _canon, _vpfx, pmode = _canonicalize_scheme_tag(args.scheme_tag)
        p_vcands = ("m9_", "m8_", "daf_") if pmode == "m9" else (("daf_",) if pmode == "m7" else ("m8_", "daf_"))
        v = _col(ov, *(f"{p}valid" for p in p_vcands), dtype=np.int64, default_val=0) != 0
        p_neff = _col(ov, "m7_n_eff", "n_eff", default_val=0.0) if pmode == "m7" else _col(ov, "n_eff", default_val=0.0)
        p_wp = S232_FROZEN_M7_WP if pmode == "m7" else wp
        tax = classify_4class_lossless_taxonomy(
            meta["pass_3st_base"], v, np.zeros(n_ev, dtype=np.int64), np.where(v, 1.0, 0.0),
            p_neff >= 0.5,
            evaluate_s233_cat_a_mask(ov, p_wp, apply_kinematics=True, model_mode=pmode),
            meta["is_pb_sideband"], meta["weight"],
            f_info=_col(ov, "f_info"), p_gsf_qpos=_col(ov, "p_gsf_qpos"),
            gold_f_info_min=p_wp.gold_f_info_min, gold_qcert_min=p_wp.gold_qcert_min,
        )
        extras: dict[str, tuple[Mapping[str, np.ndarray], np.ndarray, np.ndarray | None]] = {}
        for stag, pth in _parse_kv_paths(args.extra_scheme_overlays).items():
            ov_e = load_npz_overlay(pth, label=f"splice_extra:{stag}")
            _assert_uid64_equal(ref_uid, ov_e, f"splice_extra:{stag}")
            _ce, _ve, emode = _canonicalize_scheme_tag(stag)
            e_vcands = ("m9_", "m8_", "daf_") if emode == "m9" else (("daf_",) if emode == "m7" else ("m8_", "daf_"))
            ve = _col(ov_e, *(f"{p}valid" for p in e_vcands), dtype=np.int64, default_val=0) != 0
            e_neff = _col(ov_e, "m7_n_eff", "n_eff", default_val=0.0) if emode == "m7" else _col(ov_e, "n_eff", default_val=0.0)
            e_wp = S232_FROZEN_M7_WP if emode == "m7" else wp
            te = classify_4class_lossless_taxonomy(
                meta["pass_3st_base"], ve, np.zeros(n_ev, dtype=np.int64), np.where(ve, 1.0, 0.0),
                e_neff >= 0.5,
                evaluate_s233_cat_a_mask(ov_e, e_wp, apply_kinematics=True, model_mode=emode),
                meta["is_pb_sideband"], meta["weight"],
                f_info=_col(ov_e, "f_info"), p_gsf_qpos=_col(ov_e, "p_gsf_qpos"),
                gold_f_info_min=e_wp.gold_f_info_min, gold_qcert_min=e_wp.gold_qcert_min,
            )
            extras[stag] = (ov_e, te["cat_id"], te["cat_a_tier"])
        splice = build_s233_splice_overlay(
            ov, tax["cat_id"], cat_a_tier=tax["cat_a_tier"],
            scheme_tag=args.scheme_tag, extra_scheme_overlays=extras or None,
            s231_meta=meta, wp=wp,
            pass_3st_base=meta["pass_3st_base"], is_pb_sideband=meta["is_pb_sideband"],
            sample_name=args.sample_name,
        )
        write_npz_atomic(args.out_npz, splice)
        print(f"[s233_benchmark_and_closure] Wrote Track-5 splice overlay -> {args.out_npz} (n={n_ev}, blinding_leaked=0)")
        return 0

    if args.stage == "export_syst":
        if not args.mc_sig_overlay or not args.out_npz:
            raise SystemExit("export_syst requires --mc-sig-overlay and --out-npz")
        ov_nom = load_npz_overlay(args.mc_sig_overlay, label="syst_nom")
        meta = _load_s231_metadata_join(ov_nom, args.mc_sig_meta)
        sh_map = {k: load_npz_overlay(p, label=f"syst:{k}") for k, p in _parse_kv_paths(args.syst_overlays).items()}
        res = build_s233_syst_templates_npz(
            ov_nom, sh_map,
            pass_3st_base=meta["pass_3st_base"], is_pb_sideband=meta["is_pb_sideband"],
            weights=meta["weight"], wp=wp, out_npz_path=args.out_npz,
            t3_los_meta=meta,
        )
        if args.out_json is not None:
            write_json_atomic(args.out_json, res)
        print(f"[s233_benchmark_and_closure] Wrote Track-5 reco-binned syst templates ({len(sh_map)}) -> {args.out_npz}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
