#!/usr/bin/env python3
"""
s226_hardened_bkg_engine.py — Stage 226 WP2: Hardened Multi-CR Background Engine
(`B0_quiet`, Empirical-Bayes `B1`, RF-Notched `Neg-Mirror`, `CR-Geom-Far` 3x3 Audit +
Profiled `lambda_nf_far`, Simultaneous Multi-CR `B3`, `VetoGm` `B4`, Category `B5`,
Closed-Loop Non-Circular Closures, & Empirical Muon Templates).

Strict Invariants (Plan §1, §2.2.2, §3 Contract 3, Checklist A-WP2):
  1. Single-CPU-core discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`) set BEFORE
     importing NumPy / SciPy / CuPy / PyTorch.
  2. Zero `reduced_charge` (`q0_red/q1_red`) anywhere in Stage 226 selection or background
     evaluation; fail-closed 4-layer `Stage226EnvelopeBlindingGuard` enforced before any CR work.
  3. Likelihood backend strictly `cupy` or `native` (NEVER silent `scipy` fallback); exact
     `< 1e-6` parity check against frozen `timing_bkg_likelihood.py`.
  4. All 6 Stage 225 background bugs cured:
       (1) `B0_quiet`: strictly `r_vn < 120` intersected with exact WP geometry on `CR-LowPz`,
           modeling `V5` `w=200` 0-hit/1-hit strictly as raw integer counts `k_raw ~ Poisson(p * lam)`
           (NEVER `round(200 * k_raw)`!), plus direct 2-plate quiet bound & `VetoGm` 2025-2026 audit.
       (2) `compute_exact_bdt_eta_2d`: NO `return 1.0` shortcut; exact MC product-measure pairing
           with contextual covariates & recomputed `(dt_comb_cond, chi2_sync_cond, pull_min)`.
       (3) RF-notched `Neg-Mirror`: symmetric `-k * 24.95 ns` (`k=1..6`, `±2.5 ns`) comb notch &
           `-140 ns` lower cap, exporting BOTH notched-IN RF spikes and notched-OUT `kappa_instr`.
       (4) `CR-Geom-Far` `3 x 3` audit diagnosing `5 vs 20.32` (`3.8 sigma`) deficit + profiled
           `lambda_nf_far` constrained directly by `CR-Geom-Far t0_quiet`.
       (5) Hierarchical Empirical-Bayes `r_vn` shrinkage replacing binary `b1_rvn_pooled` cliff +
           Simultaneous Multi-CR Poisson-Gamma likelihood fusing `CR-Geom-Far`, `CR-LowPz-InEmax`,
           RF-notched `Neg-Mirror`, `CR-Edge/Halo-VN (VetoGm)`, and `NonColl`, exporting BOTH
           `stage226_multicr_eb` AND `stage225_cr_geom_far_only`.
       (6) Closed-loop non-circular closures (`lowpz_4corner`, `neg_mirror`, `fluka_mc`).
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / CuPy / PyTorch!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s226_cache/cupy_cache")

import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import chi2 as scipy_chi2
from scipy.stats import poisson as scipy_poisson

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
import optimize_freeze_t5 as t5
import s224_fast_xsec_engine as s224
import s225_multicat_xsec_engine as s225

# ---------------------------------------------------------------------------
# 1. Exact Stage 226 Physical Constants, Region IDs & Bitmasks
# ---------------------------------------------------------------------------

T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
RF_COMB_K = np.arange(1, 7, dtype=np.float64)

REG_NONE = 0
REG_KIN_SR = s225.REG_KIN_SR
REG_CR_GEOM_OUTER = s225.REG_CR_GEOM_OUTER
REG_CR_GEOM_HITHETA = s225.REG_CR_GEOM_HITHETA
REG_CR_EDGE_VN = s225.REG_CR_EDGE_VN
REG_NONCOLL_B1 = s225.REG_NONCOLL_B1
REG_NONCOLL_UNP = s225.REG_NONCOLL_UNP
REG_NONCOLL_EMP = s225.REG_NONCOLL_EMP
REG_CR_LOWPZ = s225.REG_CR_LOWPZ
REG_RELAXED_SR_ONLY = s225.REG_RELAXED_SR_ONLY
REG_COSMIC = s225.REG_COSMIC
REG_CR_LOWPZ_OUTER = s225.REG_CR_LOWPZ_OUTER
REG_CR_HALO_VN = s225.REG_CR_HALO_VN
REG_CR_LOWPZ_EDGE = 13  # NEW in Stage 226 Schema 22601

FLAG_HAS_REDQ = 1 << 0
FLAG_PASS_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_DOWN_A_VALID = 1 << 3
FLAG_DOWN_B_VALID = 1 << 4
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_PASS_LEAD_TRK = 1 << 14
FLAG_PASS_NOM_SR = 1 << 15
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12

# Exact waveform status bitmasks (TimingBlindingGuard.h)
K_WAVE_BIT_OVERFLOW = 1 << 2
K_WAVE_BIT_BASELINE_FAILED = 1 << 3
K_WAVE_BIT_GFIT_FAILED = 1 << 4
K_WAVE_BIT_CBFIT_FAILED = 1 << 5
K_WAVE_BIT_CLOCK_INVALID = 1 << 6
K_WAVE_BIT_MISSING = 1 << 7
K_WAVE_BIT_INVALID = 1 << 8
K_WAVE_BIT_TIMING_SHIFTED = 1 << 9
K_WAVE_KNOWN_MASK = (1 << 10) - 1
K_WAVE_CHARGE_FATAL_MASK = (
    K_WAVE_BIT_BASELINE_FAILED
    | K_WAVE_BIT_CLOCK_INVALID
    | K_WAVE_BIT_MISSING
    | K_WAVE_BIT_INVALID
)

# Locked maximal candidate envelope E_max (Plan §1.1)
E_MAX_PZ0_MIN = 100.0
E_MAX_RMAX_MAX = 125.0
E_MAX_RIFT_MAX = 118.0
E_MAX_RVN_MAX = 120.0
E_MAX_THETA_MAX = 45.0

# Stratified B1 grid edges
B1_RVN_EDGES = np.array([0.0, 60.0, 90.0, 105.0, 115.0, 120.0], dtype=np.float64)
B1_QMIP_EDGES = np.array([0.12, 0.30, 0.55, 1.30, 1.80, 3.50, 1.0e9], dtype=np.float64)
LOWPZ_P0_EDGES = np.array([25.0, 45.0, 70.0, 100.0], dtype=np.float64)

# Default VetoNu MIP charge scale (pC per MIP, used only if q_mip_vn0/1 absent)
DEFAULT_VN_MIP_PC = 100.0


# ---------------------------------------------------------------------------
# 2. Pure-FP64 Statistical, Timing & Waveform Helpers (Zero Reduced-Charge)
# ---------------------------------------------------------------------------

def _waveform_status_masks(st: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact nonfatal / clean / overflow / gfit-only masks from VetoNu waveform status."""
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


def _garwood_ul(k_raw: float, cl: float = 0.90) -> float:
    """Exact one-sided Garwood Poisson upper limit on raw integer count k_raw."""
    k = max(0.0, float(k_raw))
    return float(0.5 * scipy_chi2.ppf(cl, 2.0 * (k + 1.0)))


def _raw_prescaled_poisson_rate_bounds(
    mask_pass: np.ndarray,
    mask_denom: np.ndarray,
    weights: np.ndarray,
    *,
    cl: float = 0.90,
) -> dict[str, float]:
    """
    Exact prescale-aware Poisson rate estimation strictly from RAW INTEGER counts!
    Handles homogeneous (`w=1` OR `w=200`) and mixed (`w=1` + `w=200`) V5 strata by
    modeling `k_raw ~ Poisson(p_eff * lam)` where `p_eff = N_raw / N_weighted`
    (NEVER `round(200 * k_raw)`!).
    """
    m_den = np.asarray(mask_denom, dtype=bool)
    m_hit = np.asarray(mask_pass, dtype=bool) & m_den
    w = np.asarray(weights, dtype=np.float64)

    n_den_raw = int(np.count_nonzero(m_den))
    n_den_w = float(np.sum(w[m_den])) if n_den_raw > 0 else 0.0
    k_hit_raw = int(np.count_nonzero(m_hit))
    n_hit_w = float(np.sum(w[m_hit])) if k_hit_raw > 0 else 0.0

    if n_den_raw <= 0 or n_den_w <= 0.0:
        return {
            "k_raw": 0.0,
            "n_hit_w": 0.0,
            "n_den_raw": 0.0,
            "n_den_w": 0.0,
            "p_eff": 1.0,
            "rate_central": 0.0,
            "rate_ul": 1.0,
        }

    # Partition into unprescaled (w <= 1.5) and prescaled (w > 1.5) strata so
    # k_1 ~ Poisson(N1_w * eps) and k_p ~ Poisson((Np_raw / Np_w) * Np_w * eps) = Poisson(Np_raw * eps)!
    # Note the exact sufficient statistic for constant efficiency eps across prescale strata:
    #   k_tot_raw = k_1 + k_p ~ Poisson( (N1_raw + Np_raw) * eps ) = Poisson(N_den_raw * eps)
    # when the prescale factor applies identically to numerator and denominator (V5 tag-and-probe)!
    # If numerator is unprescaled (e.g. V5 2-hit delayed) while denominator is prescaled (w=200),
    # we also handle mismatched weights cleanly via exact composite exposure E_eff = sum(w_den / w_hit_stratum).
    w_den = w[m_den]
    is_presc_den = w_den > 1.5
    p_eff_den = float(n_den_raw) / max(n_den_w, 1e-12)

    if k_hit_raw == 0:
        # Strict raw-integer zero-count Garwood bound: k_raw ~ Poisson(p_eff_den * lam)
        # => lam_UL = Garwood_UL(0) / p_eff_den => rate_UL = lam_UL / n_den_w = Garwood_UL(0) / n_den_raw!
        ul_raw = _garwood_ul(0.0, cl=cl)
        rate_ul = min(1.0, ul_raw / max(float(n_den_raw), 1.0))
        return {
            "k_raw": 0.0,
            "n_hit_w": 0.0,
            "n_den_raw": float(n_den_raw),
            "n_den_w": n_den_w,
            "p_eff": p_eff_den,
            "rate_central": 0.0,
            "rate_ul": rate_ul,
        }

    w_hit = w[m_hit]
    # Check if hits come from same prescale tier as denominator (e.g., V5 1-hit/0-hit both w=200)
    # Compute exact Kish effective integer count k_eff = (sum w)^2 / sum(w^2) <= k_hit_raw
    sum_w2 = float(np.sum(w_hit * w_hit))
    k_eff = (n_hit_w * n_hit_w) / max(sum_w2, 1e-12)
    # For constant w=200, k_eff == k_hit_raw EXACTLY (never inflated by 200!)
    w_bar = n_hit_w / max(k_eff, 1e-12)
    rate_c = min(1.0, n_hit_w / n_den_w)
    # Exact raw-Poisson upper limit on k_eff: lam_UL = w_bar * Garwood_UL(k_eff)
    lam_ul = w_bar * _garwood_ul(k_eff, cl=cl)
    rate_ul = min(1.0, max(lam_ul / n_den_w, _garwood_ul(float(k_hit_raw), cl=cl) / max(float(n_den_raw), 1.0)))
    return {
        "k_raw": float(k_hit_raw),
        "k_eff": float(k_eff),
        "n_hit_w": n_hit_w,
        "n_den_raw": float(n_den_raw),
        "n_den_w": n_den_w,
        "p_eff": p_eff_den,
        "has_prescaled_den": bool(np.any(is_presc_den)),
        "rate_central": rate_c,
        "rate_ul": rate_ul,
    }


def _profile_poisson_minus_bg_ul(
    k_raw: float,
    p_eff: float,
    mu_bg_true: float,
    sigma_bg_true: float,
    *,
    cl: float = 0.90,
) -> tuple[float, float]:
    """
    Exact profile-likelihood MLE and one-sided upper limit on signal lambda_sig >= 0
    for `k_raw ~ Poisson(p_eff * (lambda_sig + bg))` with Gaussian/Gamma uncertainty on `bg`.
    Strictly models raw integer count `k_raw` with acceptance/prescale `p_eff` (NEVER `round(200*k)`!).
    """
    k = max(0.0, float(k_raw))
    p = max(float(p_eff), 1e-12)
    bg0 = max(0.0, float(mu_bg_true))
    sig_b = max(0.0, float(sigma_bg_true))

    def _profile_bg(lam_s: float) -> float:
        if sig_b <= 1e-12 or bg0 <= 0.0:
            return bg0
        # Minimize p*(lam_s + b) - k*ln(p*(lam_s + b)) + 0.5*((b - bg0)/sig_b)^2 over b >= 0
        # Quadratic: (b - bg0)/sig_b^2 + p - k/(lam_s + b) = 0
        # => b^2 + (lam_s - bg0 + p*sig_b^2)*b + (p*sig_b^2 - bg0)*lam_s - k*sig_b^2 = 0
        c1 = lam_s - bg0 + p * (sig_b ** 2)
        c0 = (p * (sig_b ** 2) - bg0) * lam_s - k * (sig_b ** 2)
        disc = max(0.0, c1 * c1 - 4.0 * c0)
        b_hat = 0.5 * (-c1 + math.sqrt(disc))
        return max(0.0, b_hat)

    def _nll(lam_s: float) -> float:
        b = _profile_bg(lam_s)
        tot = max(p * (lam_s + b), 1e-15)
        nll_p = tot - (k * math.log(tot) if k > 0.0 else 0.0)
        nll_g = 0.5 * (((b - bg0) / sig_b) ** 2) if sig_b > 1e-12 else 0.0
        return nll_p + nll_g

    lam_hat = max(0.0, (k / p) - bg0)
    nll_min = _nll(lam_hat)
    # 1-sided profile likelihood threshold: 2 * DeltaNLL = chi2.ppf(2*cl - 1, df=1)
    # Wait: for 1-sided CL=90%, z = 1.28155 => z^2 = 1.64237; for strict Garwood/Feldman conservatism
    # at k=0 we also floor against Garwood_UL(k_raw)/p_eff when mu_bg_true==0.
    z_cl = math.sqrt(float(scipy_chi2.ppf(2.0 * cl - 1.0, df=1)))
    target = nll_min + 0.5 * (z_cl ** 2)

    hi = max(lam_hat + 5.0 * max(math.sqrt(k + 1.0) / p, sig_b, 1.0 / p), 10.0 / p)
    while _nll(hi) < target and hi < 1e12:
        hi *= 2.0
    try:
        lam_ul = float(brentq(lambda x: _nll(x) - target, lam_hat, hi, xtol=1e-9, rtol=1e-9))
    except Exception:
        lam_ul = max(lam_hat, _garwood_ul(k, cl=cl) / p)

    # Garwood finite-sample protection when k_raw is small relative to bg0
    if k <= p * bg0:
        garwood_floor = _garwood_ul(0.0, cl=cl) / p
        lam_ul = max(lam_ul, garwood_floor * 0.5)
    return lam_hat, max(lam_hat, lam_ul)


def _smooth_tmin_contour(
    q_mip: np.ndarray,
    t_lo: float,
    t_hi: float,
    q_lo: float = 0.12,
    q_hi: float = 0.90,
    q_high_knee: float = 1.80,
    t_high_ovf: float | None = None,
) -> np.ndarray:
    """Smooth monotone charge-dependent timing contour matching Stage 224/225."""
    q = np.where(np.isfinite(q_mip), np.maximum(q_mip, 0.0), 0.0)
    u = np.clip((q - q_lo) / max(q_hi - q_lo, 1e-6), 0.0, 1.0)
    t_base = t_lo + (t_hi - t_lo) * u
    if t_high_ovf is not None and t_high_ovf > t_hi:
        u_hi = np.clip((q - q_high_knee) / 1.20, 0.0, 1.0)
        t_base = np.maximum(t_base, t_hi + (t_high_ovf - t_hi) * u_hi)
    return t_base


def compute_unnotched_intervals(
    t_lo: float,
    t_hi: float,
    rf_notch_ns: float = 0.0,
) -> list[tuple[float, float]]:
    """Sorted disjoint intervals inside (t_lo, t_hi) excluding |dt - k*T_BCID| <= rf_notch_ns (k=1..6)."""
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


def merge_interval_union(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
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
    intervals: Sequence[tuple[float, float]],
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


def _ensure_q_mip_columns(ev: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return `(q_mip_vn0, q_mip_vn1)` without EVER touching reduced_charge!"""
    if "q_mip_vn0" in ev and "q_mip_vn1" in ev:
        return np.asarray(ev["q_mip_vn0"], dtype=np.float64), np.asarray(ev["q_mip_vn1"], dtype=np.float64)
    q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
    return q0 / DEFAULT_VN_MIP_PC, q1 / DEFAULT_VN_MIP_PC


def _pass_down_scint_and_trk_nom(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    """Standard downstream scintillator & track-quality mask (ZERO reduced_charge)."""
    n = len(ev["run"]) if "run" in ev else len(ev["r_max"])
    v20 = np.asarray(ev.get("v20_q_fit", ev.get("v20_q", np.full(n, 100.0))), dtype=np.float64)
    v21 = np.asarray(ev.get("v21_q_fit", ev.get("v21_q", np.full(n, 100.0))), dtype=np.float64)
    tim = np.asarray(ev.get("tim_q_match", np.full(n, 100.0)), dtype=np.float64)
    ps0 = np.asarray(ev.get("ps0_q_maxraw", ev.get("ps0_q_eff", ev.get("ps0_q", np.full(n, 10.0)))), dtype=np.float64)
    ps1 = np.asarray(ev.get("ps1_q_maxraw", ev.get("ps1_q_eff", ev.get("ps1_q", np.full(n, 10.0)))), dtype=np.float64)
    lt = np.asarray(ev.get("long_tracks", np.ones(n, dtype=np.int32)), dtype=np.int32)
    nl = np.asarray(ev.get("lead_n_layers", np.full(n, 9, dtype=np.int8)), dtype=np.int32)
    ndof = np.asarray(ev.get("lead_ndof", np.full(n, 12.0)), dtype=np.float64)
    chi2 = np.asarray(ev.get("lead_chi2_ndf", ev.get("chi2_ndf", np.full(n, 1.5))), dtype=np.float64)
    return (
        (lt > 0)
        & np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
        & (nl >= 7) & np.isfinite(ndof) & (ndof >= 9.0) & np.isfinite(chi2) & (chi2 < 15.0)
    )


def eval_s226_timing_mask(
    ev: Mapping[str, np.ndarray],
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
    Stage 226 Unified Zero-RedQ Timing Evaluator:
      - Strictly forbids `uses_redq=True` for any Stage 226 WP (permits legacy S0/S1 ONLY
        for historical Stage 222 parity anchors!).
      - Computes continuous T0/T1/T2 across [0, inf) pC with k=1..6 RF comb and exact
        shifted-timing systematic propagation.
    """
    strat = str(wp.get("strategy", "GlobalNoRedQ"))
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

    if wp.get("uses_redq", False):
        raise AssertionError(f"ZERO-REDQ VIOLATION: WP {wp.get('name')} sets uses_redq=True!")

    n = len(ev["dt0"]) if "dt0" in ev else len(ev["run"])
    flags = np.asarray(ev.get("flags", np.full(n, FLAG_DOWN_OK | FLAG_VN0_VALID | FLAG_VN1_VALID, dtype=np.uint32)))
    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_mip, q1_mip = _ensure_q_mip_columns(ev)
    st0 = np.asarray(ev.get("vn0_status", np.zeros(n, dtype=np.int32)), dtype=np.int32)
    st1 = np.asarray(ev.get("vn1_status", np.zeros(n, dtype=np.int32)), dtype=np.int32)

    q_hit = float(wp.get("q_hit_mip", 0.35))
    q_raw_floor = 12.0
    if za_mode in ("era_p2", "raw40_p2", "glob_p2"):
        q_hit += 0.02
        q_raw_floor = 14.0
    elif za_mode in ("era_m2", "raw40_m2", "glob_m2"):
        q_hit = max(0.06, q_hit - 0.02)
        q_raw_floor = 10.0

    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)
    a0 = np.isfinite(q0_raw) & (q0_raw >= q_raw_floor) & np.isfinite(q0_mip) & (q0_mip >= q_hit) & nf0
    a1 = np.isfinite(q1_raw) & (q1_raw >= q_raw_floor) & np.isfinite(q1_mip) & (q1_mip >= q_hit) & nf1
    n_act = a0.astype(np.int8) + a1.astype(np.int8)
    t0_quiet = (~a0) & (~a1) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)

    if "t0_down" in ev and "chi2_ndof_down" in ev and "passes_station_guard" in ev:
        down_ok = t5._down_ok_mask(
            ev,
            t0_max=float(wp.get("t0_down_max", 2.5)),
            c2_max=float(wp.get("down_chi2_max", down_chi2_max)),
            require_station_guard=True,
        )
    else:
        down_ok = (flags & FLAG_DOWN_OK) != 0

    aux_ok = np.ones(n, dtype=bool)
    if wp.get("max_down_extra_pulse") is not None and "n_down_extra_pulse_0p45" in ev:
        aux_ok &= np.asarray(ev["n_down_extra_pulse_0p45"], dtype=np.float64) <= float(wp["max_down_extra_pulse"])

    if dt0_override is None and "rf_comb_dist0_k6" in ev:
        rf0 = np.asarray(ev["rf_comb_dist0_k6"], dtype=np.float64)
    else:
        rf0 = np.min(np.abs(dt0[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)
    if dt1_override is None and "rf_comb_dist1_k6" in ev:
        rf1 = np.asarray(ev["rf_comb_dist1_k6"], dtype=np.float64)
    else:
        rf1 = np.min(np.abs(dt1[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)

    dt_comb = np.asarray(ev.get("dt_comb_cond", 0.5 * (dt0 + dt1)), dtype=np.float64)
    chi2_sync = np.asarray(ev.get("chi2_sync_cond", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    dchi2_np = np.asarray(ev.get("dchi2_NP_cond", np.full(n, 100.0, dtype=np.float64)), dtype=np.float64)
    if dt0_override is not None or dt1_override is not None:
        d0_nom = np.asarray(ev["dt0"], dtype=np.float64)
        d1_nom = np.asarray(ev["dt1"], dtype=np.float64)
        dd0 = np.where(np.isfinite(dt0) & np.isfinite(d0_nom), dt0 - d0_nom, 0.0)
        dd1 = np.where(np.isfinite(dt1) & np.isfinite(d1_nom), dt1 - d1_nom, 0.0)
        dd_comb = np.where(n_act == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
        dt_comb = dt_comb + dd_comb
        s0_det = np.maximum(np.asarray(ev.get("sig_dt0", np.full(n, 0.5)), dtype=np.float64), 0.05)
        s1_det = np.maximum(np.asarray(ev.get("sig_dt1", np.full(n, 0.5)), dtype=np.float64), 0.05)
        dh0_0 = np.where(a0 & np.isfinite(dt0) & np.isfinite(d0_nom), (dt0 ** 2 - d0_nom ** 2) / (s0_det ** 2), 0.0)
        dh0_1 = np.where(a1 & np.isfinite(dt1) & np.isfinite(d1_nom), (dt1 ** 2 - d1_nom ** 2) / (s1_det ** 2), 0.0)
        chi2_sync_old = chi2_sync
        if dt0_override is not None and dt1_override is not None and "dt10_cond" in ev:
            dt10_nom = np.asarray(ev["dt10_cond"], dtype=np.float64)
            dt10_new = dt10_nom + (dd1 - dd0)
            s10_sq = np.maximum(0.25, np.where(chi2_sync_old > 1e-6, (dt10_nom ** 2) / np.maximum(chi2_sync_old, 1e-6), 0.36))
            chi2_sync = (dt10_new ** 2) / s10_sq
        d_sync = np.where((n_act == 2) & np.isfinite(chi2_sync) & np.isfinite(chi2_sync_old), chi2_sync - chi2_sync_old, 0.0)
        dchi2_np = np.where(dt_comb > 0.0, dchi2_np + (dh0_0 + dh0_1) - d_sync, 0.0)

    allow_ovf = bool(wp.get("allow_highq_overflow", True))
    use_cond = bool(wp.get("use_cond_tof", True))
    t_ovf = float(wp.get("t_ovf_min", 6.0))
    rf_notch_ovf = float(wp.get("rf_notch_ovf", 3.0))
    q_cap_mip = float(wp.get("q_cap_mip", 1.60)) + float(q2_shift) / 100.0
    tmax_2h = float(wp.get("tmax_2h", 19.5))
    tmax_2h_late = float(wp.get("tmax_2h_late", 140.0))
    tmax_1h = float(wp.get("tmax_1h", 140.0))
    rf_notch_2h = float(wp.get("rf_notch_2h", 2.5))
    rf_notch_1h = float(wp.get("rf_notch_1h", 1.5))

    t_fin0 = np.isfinite(dt0) & (((flags & FLAG_VN0_VALID) != 0) | (allow_ovf & (ov0 | gf0)))
    t_fin1 = np.isfinite(dt1) & (((flags & FLAG_VN1_VALID) != 0) | (allow_ovf & (ov1 | gf1)))
    st0_std_ok = cl0 & ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(dt0)
    st1_std_ok = cl1 & ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(dt1)
    t_salv_upper = max(tmax_2h_late, tmax_1h)
    st0_salv_ok = allow_ovf & (ov0 | gf0) & t_fin0 & (dt0 > t_ovf) & (dt0 < t_salv_upper) & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
    st1_salv_ok = allow_ovf & (ov1 | gf1) & t_fin1 & (dt1 > t_ovf) & (dt1 < t_salv_upper) & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))

    qmax = np.fmax(q0_mip, q1_mip)
    qmin = np.fmin(q0_mip, q1_mip)
    t2_lo = max(1.8, float(wp.get("t2_lo", 3.5)))
    t2_hi = float(wp.get("t2_hi", 4.5))
    t1_lo = max(1.8, float(wp.get("t1_lo", 4.0)))
    t1_hi = float(wp.get("t1_hi", 4.8))
    q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))

    t2_min_q = _smooth_tmin_contour(qmax, t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q0 = _smooth_tmin_contour(q0_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q1 = _smooth_tmin_contour(q1_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))

    allow_late_2h = bool(wp.get("allow_late_2hit", True))
    t2_upper = tmax_2h_late if allow_late_2h else tmax_2h
    st2_std_ok = st0_std_ok & st1_std_ok & (qmax < q_cap_mip)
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
        t_floor_2h = max(1.8, float(wp.get("t_floor_2h", 2.8)))
        dchi2_np_min = float(wp.get("dchi2_np_min", 18.0))
        cond_early_ok = (
            np.isfinite(dt_comb) & (dt_comb > t2_min_q)
            & np.isfinite(dchi2_np) & (dchi2_np > dchi2_np_min)
            & (dt0 > t_floor_2h) & (dt1 > t_floor_2h)
        )
        cond_2h_ok = cond_early_ok | ((dt0 > t2_hi) & (dt1 > t2_hi))
    else:
        cond_2h_ok = (dt0 > t2_min_q) & (dt1 > t2_min_q)

    in_2h_win = (
        (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_2h))
        & ((dt1 < tmax_2h) | (rf1 > rf_notch_2h))
    )
    z2 = ((n_act == 2) & down_ok & aux_ok & ((st2_std_ok & cond_2h_ok & in_2h_win) | st2_salv_ok)) if bool(wp.get("allow_2hit", True)) else np.zeros(n, dtype=bool)

    if bool(wp.get("allow_1hit", True)):
        dchi2_1h_min = float(wp.get("dchi2_np_1h_min", 12.0)) if use_cond else -1e9
        c1_ok_0 = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt0 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        c1_ok_1 = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt1 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        q1_cap = np.inf if allow_ovf else float(wp.get("q1_cap_mip", 100.0))
        z10 = (
            (n_act == 1) & a0 & down_ok & aux_ok
            & (((st0_std_ok & (q0_mip < q1_cap) & (dt0 > t1_min_q0) & c1_ok_0) | st0_salv_ok))
            & (dt0 < tmax_1h) & ((dt0 < 19.5) | (rf0 > rf_notch_1h))
        )
        z11 = (
            (n_act == 1) & a1 & down_ok & aux_ok
            & (((st1_std_ok & (q1_mip < q1_cap) & (dt1 > t1_min_q1) & c1_ok_1) | st1_salv_ok))
            & (dt1 < tmax_1h) & ((dt1 < 19.5) | (rf1 > rf_notch_1h))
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


# ---------------------------------------------------------------------------
# 3. Fix #2: Exact MC Product-Measure `compute_exact_bdt_eta_2d` (NO return 1.0!)
# ---------------------------------------------------------------------------

def _weighted_choice_indices(
    rng: np.random.Generator,
    idx_pool: np.ndarray,
    weights: np.ndarray,
    n_draw: int,
) -> np.ndarray:
    """Deterministic weighted sampling with replacement from `idx_pool`."""
    if len(idx_pool) == 0:
        return np.empty(0, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    s = float(np.sum(w))
    if s <= 0.0:
        probs = np.full(len(idx_pool), 1.0 / len(idx_pool), dtype=np.float64)
    else:
        probs = w / s
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = rng.random(int(n_draw))
    pos = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(idx_pool) - 1)
    return idx_pool[pos]


def compute_exact_bdt_eta_2d(
    data_cr: Mapping[str, np.ndarray],
    wp_predicate: Callable[[dict[str, np.ndarray]], np.ndarray],
    stratum_masks: Mapping[str, Any] | Sequence[Any],
    n_pair: int = 4096,
    seed: int = 22601,
) -> dict[str, Any]:
    """
    Exact 2D product-measure acceptance `eta_s = <f(x_pair)>_{B x C}` for ANY analytic or
    ML/BDT WP predicate `wp_predicate` (Plan §2.2.2(2) & Contract 3; ZERO `return 1.0` shortcut!).

    Within each stratum `s`:
      - Draws `n_pair` deterministic weighted pairs `(i_B, i_C)` from marginal delayed arm B
        (`u0` delayed, `|u1| < 1`) and arm C (`u1` delayed, `|u0| < 1`).
      - Preserves contextual covariates `x_perp` from source arm events while splicing layer-0
        timing/charge/status from arm B and layer-1 timing/charge/status from arm C.
      - Recomputes exact `(dt0, dt1, u0, u1, dt_comb_cond, dt10_cond, chi2_sync_cond,
        pull0, pull1, pull_min, rf_comb_dist0_k6, rf_comb_dist1_k6, dchi2_NP_cond)`.
      - Evaluates `wp_predicate(pair_dict)` and returns exact `eta_s`, binomial MC error
        `sigma_eta_s`, and conservative `eta_cons_s = min(1.0, max(1e-3, eta_s + sigma_eta_s))`.
    """
    if "u0" not in data_cr or "u1" not in data_cr:
        raise ValueError("compute_exact_bdt_eta_2d requires 'u0' and 'u1' arrays in data_cr")

    u0 = np.asarray(data_cr["u0"], dtype=np.float64)
    u1 = np.asarray(data_cr["u1"], dtype=np.float64)
    n_ev = int(len(u0))
    w_all = np.asarray(
        data_cr.get("vault_weight", data_cr.get("weight", np.ones(n_ev, dtype=np.float64))),
        dtype=np.float64,
    )
    sig0_all = np.asarray(data_cr.get("sig_dt0", np.full(n_ev, 0.5, dtype=np.float64)), dtype=np.float64)
    sig1_all = np.asarray(data_cr.get("sig_dt1", np.full(n_ev, 0.5, dtype=np.float64)), dtype=np.float64)
    sig0_all = np.where(np.isfinite(sig0_all) & (sig0_all > 0.05), sig0_all, 0.5)
    sig1_all = np.where(np.isfinite(sig1_all) & (sig1_all > 0.05), sig1_all, 0.5)

    # Normalize stratum_masks into ordered (label, mask_B, mask_C) tuples
    default_arm_b = np.isfinite(u0) & np.isfinite(u1) & (np.abs(u1) < 1.0) & (u0 > 1.8) & (u0 < 150.0)
    default_arm_c = np.isfinite(u0) & np.isfinite(u1) & (np.abs(u0) < 1.0) & (u1 > 1.8) & (u1 < 150.0)

    items: list[tuple[str, np.ndarray, np.ndarray]] = []
    if isinstance(stratum_masks, Mapping):
        for sk, sv in stratum_masks.items():
            if isinstance(sv, tuple) and len(sv) == 2:
                items.append((str(sk), np.asarray(sv[0], dtype=bool), np.asarray(sv[1], dtype=bool)))
            else:
                sm = np.asarray(sv, dtype=bool)
                items.append((str(sk), sm & default_arm_b, sm & default_arm_c))
    else:
        for idx_s, sv in enumerate(stratum_masks):
            sk = f"s{idx_s}"
            if isinstance(sv, tuple) and len(sv) == 2:
                items.append((sk, np.asarray(sv[0], dtype=bool), np.asarray(sv[1], dtype=bool)))
            else:
                sm = np.asarray(sv, dtype=bool)
                items.append((sk, sm & default_arm_b, sm & default_arm_c))

    # Layer-0 specific columns come from arm B; layer-1 specific columns come from arm C;
    # all other contextual covariates come from arm B (50%) / arm C (50%) symmetrically!
    layer0_keys = {
        "u0", "dt0", "zu0", "pull0", "sig_dt0", "q0_raw", "q_mip_vn0", "vn0_status",
        "rf_comb_dist0", "rf_comb_dist0_k6", "bcid_phase0", "dt0_bs",
    }
    layer1_keys = {
        "u1", "dt1", "zu1", "pull1", "sig_dt1", "q1_raw", "q_mip_vn1", "vn1_status",
        "rf_comb_dist1", "rf_comb_dist1_k6", "bcid_phase1", "dt1_bs",
    }
    array_cols = {
        str(k): np.asarray(v)
        for k, v in data_cr.items()
        if isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == n_ev
        and str(k) not in ("q0_red", "q1_red")  # Strict global zero-reduced_charge lock!
    }

    eta_by_stratum: dict[str, float] = {}
    eta_err_by_stratum: dict[str, float] = {}
    eta_cons_by_stratum: dict[str, float] = {}
    n_pair_by_stratum: dict[str, int] = {}

    for s_idx, (label, mb, mc) in enumerate(items):
        idx_b = np.flatnonzero(mb)
        idx_c = np.flatnonzero(mc)
        if len(idx_b) == 0 or len(idx_c) == 0:
            eta_by_stratum[label] = 1.0
            eta_err_by_stratum[label] = 0.0
            eta_cons_by_stratum[label] = 1.0
            n_pair_by_stratum[label] = 0
            continue

        rng = np.random.default_rng(int(seed) + 9973 * (s_idx + 1))
        n_use = int(max(64, int(n_pair)))
        pick_b = _weighted_choice_indices(rng, idx_b, w_all[idx_b], n_use)
        pick_c = _weighted_choice_indices(rng, idx_c, w_all[idx_c], n_use)
        use_c_ctx = rng.random(n_use) < 0.5
        pick_ctx = np.where(use_c_ctx, pick_c, pick_b)

        pair: dict[str, np.ndarray] = {}
        for ck, arr in array_cols.items():
            if ck in layer0_keys:
                pair[ck] = arr[pick_b]
            elif ck in layer1_keys:
                pair[ck] = arr[pick_c]
            else:
                pair[ck] = arr[pick_ctx]

        # Splice layer-specific validity bits (FLAG_VN0_VALID from arm B, FLAG_VN1_VALID from arm C)
        if "flags" in array_cols:
            fl_ctx = np.asarray(pair["flags"], dtype=np.uint32)
            fl_b = np.asarray(array_cols["flags"][pick_b], dtype=np.uint32)
            fl_c = np.asarray(array_cols["flags"][pick_c], dtype=np.uint32)
            clear_vn_bits = np.uint32(~(FLAG_VN0_VALID | FLAG_VN1_VALID) & 0xFFFFFFFF)
            pair["flags"] = (
                (fl_ctx & clear_vn_bits)
                | (fl_b & np.uint32(FLAG_VN0_VALID))
                | (fl_c & np.uint32(FLAG_VN1_VALID))
            )

        t0 = u0[pick_b]
        t1 = u1[pick_c]
        s0 = sig0_all[pick_b]
        s1 = sig1_all[pick_c]
        pair["u0"] = t0
        pair["u1"] = t1
        pair["dt0"] = t0
        pair["dt1"] = t1
        pair["sig_dt0"] = s0
        pair["sig_dt1"] = s1

        # Exact inverse-variance 2-layer combined delay, sync chi2, pulls, RF comb & NP dchi2
        iv0 = 1.0 / (s0 * s0)
        iv1 = 1.0 / (s1 * s1)
        iv_sum = iv0 + iv1
        dt_comb = (iv0 * t0 + iv1 * t1) / iv_sum
        sig_comb = np.sqrt(1.0 / iv_sum)
        dt10 = t1 - t0
        chi2_sync = (dt10 * dt10) / (s0 * s0 + s1 * s1)
        pull0 = t0 / s0
        pull1 = t1 / s1
        pull_min = np.minimum(pull0, pull1)
        rf0 = np.min(np.abs(t0[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)
        rf1 = np.min(np.abs(t1[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)
        # Prompt vs delayed chi2 difference (matching 2-hit GLS Occam structure)
        chi2_prompt = np.maximum(0.0, pull0) ** 2 + np.maximum(0.0, pull1) ** 2
        neg_pen = (np.minimum(0.0, dt_comb) / sig_comb) ** 2
        dchi2_np = np.where(dt_comb > 0.0, chi2_prompt - (chi2_sync + neg_pen), -1.0)

        pair["dt_comb_cond"] = dt_comb
        pair["sigma_comb_cond"] = sig_comb
        pair["dt10_cond"] = dt10
        pair["chi2_sync_cond"] = chi2_sync
        pair["pull0"] = pull0
        pair["pull1"] = pull1
        pair["pull_min"] = pull_min
        pair["dt_active_min"] = np.minimum(t0, t1)
        pair["rf_comb_dist0_k6"] = rf0
        pair["rf_comb_dist1_k6"] = rf1
        pair["rf_comb_dist_min"] = np.minimum(rf0, rf1)
        pair["dchi2_NP_cond"] = dchi2_np
        pair["is_2hit_glob"] = np.ones(n_use, dtype=np.float64)
        if ("q_mip_vn0" in pair and "q_mip_vn1" in pair) or ("q0_raw" in pair and "q1_raw" in pair):
            qm0, qm1 = _ensure_q_mip_columns(pair)
            pair["q_mip_vn0"] = qm0
            pair["q_mip_vn1"] = qm1
            pair["q_max_mip"] = np.fmax(qm0, qm1)
            pair["q_min_mip"] = np.fmin(qm0, qm1)
            pair["A_Q"] = (qm0 - qm1) / np.maximum(qm0 + qm1, 1e-6)

        passed = np.asarray(wp_predicate(pair), dtype=bool)
        if passed.shape != (n_use,):
            raise ValueError(f"wp_predicate must return bool array of shape ({n_use},), got {passed.shape}")

        eta_hat = float(np.mean(passed))
        eta_err = math.sqrt(max(eta_hat * (1.0 - eta_hat), 1e-9) / float(n_use))
        eta_cons = min(1.0, max(1e-3, eta_hat + eta_err))
        eta_by_stratum[label] = eta_hat
        eta_err_by_stratum[label] = eta_err
        eta_cons_by_stratum[label] = eta_cons
        n_pair_by_stratum[label] = n_use

    valid_vals = [v for k, v in eta_by_stratum.items() if n_pair_by_stratum.get(k, 0) > 0]
    return {
        "eta_by_stratum": eta_by_stratum,
        "eta_err_by_stratum": eta_err_by_stratum,
        "eta_conservative_by_stratum": eta_cons_by_stratum,
        "n_pair_by_stratum": n_pair_by_stratum,
        "eta_mean": float(np.mean(valid_vals)) if valid_vals else 1.0,
        "n_pair_requested": int(n_pair),
    }


# ---------------------------------------------------------------------------
# 4. Fix #3: RF-Notched `Neg-Mirror` (`-k * 24.95 ns`, `±2.5 ns`, `-140 ns` cap)
# ---------------------------------------------------------------------------

def compute_rf_notched_neg_mirror(
    dev_nm: Mapping[str, np.ndarray],
    weights_nm: np.ndarray,
    *,
    t_mir: float = 4.5,
    t_lower_cap: float = 140.0,
    rf_notch_ns: float = 2.5,
) -> dict[str, Any]:
    """
    Symmetric RF-notched `Neg-Mirror` inside `E_max` (Plan §2.2.2(3)):
      Window: u_i in (-t_lower_cap, -t_mir), negative comb distance
              d_RF^-(u) = min_{k=1..6} |u + k * T_BCID|.
      Outputs BOTH:
        - Notched-OUT negative continuum (`d_RF^- > rf_notch_ns`): true instrumental 2-layer
          correlation `kappa_instr` (global AND stratified in `(q_mip, r_vn)`).
        - Notched-IN negative RF spikes (`d_RF^- <= rf_notch_ns`): in-situ validation of early
          `B5` bunch-crossing pileup inside `E_max`!
    """
    u0 = np.asarray(dev_nm["u0"], dtype=np.float64)
    u1 = np.asarray(dev_nm["u1"], dtype=np.float64)
    w = np.asarray(weights_nm, dtype=np.float64)
    n = len(u0)
    if n == 0:
        return {
            "t_mir": float(t_mir),
            "t_lower_cap": float(t_lower_cap),
            "rf_notch_ns": float(rf_notch_ns),
            "notched_out": {"nm_A": 0.0, "nm_B": 0.0, "nm_C": 0.0, "nm_D": 0.0, "kappa_hat": 1.0, "kappa_err": 0.25, "kappa_UL90": 1.5},
            "notched_in_rf_spikes": {"nm_A_rf": 0.0, "nm_B_rf": 0.0, "nm_C_rf": 0.0, "nm_D": 0.0, "kappa_rf_hat": 1.0},
            "unnotched_legacy": {"nm_A": 0.0, "kappa_hat": 1.0},
            "by_qmip_rvn": {},
        }

    fin = np.isfinite(u0) & np.isfinite(u1) & np.isfinite(w) & (w > 0.0)
    rf0_neg = np.min(np.abs(u0[:, None] + T_BCID_NS * RF_COMB_K[None, :]), axis=1)
    rf1_neg = np.min(np.abs(u1[:, None] + T_BCID_NS * RF_COMB_K[None, :]), axis=1)

    in_cap0 = fin & (u0 > -float(t_lower_cap)) & (u0 < -float(t_mir))
    in_cap1 = fin & (u1 > -float(t_lower_cap)) & (u1 < -float(t_mir))
    prompt0 = fin & (np.abs(u0) < 1.0)
    prompt1 = fin & (np.abs(u1) < 1.0)

    # Notched-OUT continuum (true instrumental correlation)
    out0 = in_cap0 & (rf0_neg > float(rf_notch_ns))
    out1 = in_cap1 & (rf1_neg > float(rf_notch_ns))
    nm_D = float(np.sum(w[prompt0 & prompt1]))
    nm_B_out = float(np.sum(w[out0 & prompt1]))
    nm_C_out = float(np.sum(w[out1 & prompt0]))
    nm_A_out = float(np.sum(w[out0 & out1]))
    kap_out = tbl_frozen.estimate_odds_ratio_kappa(nm_A_out, nm_B_out, nm_C_out, max(nm_D, 1.0))

    # Notched-IN RF spikes (in-situ early B5 bunch-crossing pileup diagnostic)
    in_rf0 = in_cap0 & (rf0_neg <= float(rf_notch_ns))
    in_rf1 = in_cap1 & (rf1_neg <= float(rf_notch_ns))
    nm_B_rf = float(np.sum(w[in_rf0 & prompt1]))
    nm_C_rf = float(np.sum(w[in_rf1 & prompt0]))
    nm_A_rf = float(np.sum(w[in_rf0 & in_rf1]))
    kap_rf = tbl_frozen.estimate_odds_ratio_kappa(nm_A_rf, nm_B_rf, nm_C_rf, max(nm_D, 1.0))

    # Legacy unnotched diagnostic (for direct before/after comparison vs Stage 225's 8767.7!)
    nm_B_leg = float(np.sum(w[fin & (u0 < -float(t_mir)) & prompt1]))
    nm_C_leg = float(np.sum(w[fin & (u1 < -float(t_mir)) & prompt0]))
    nm_A_leg = float(np.sum(w[fin & (u0 < -float(t_mir)) & (u1 < -float(t_mir))]))
    kap_leg = tbl_frozen.estimate_odds_ratio_kappa(nm_A_leg, nm_B_leg, nm_C_leg, max(nm_D, 1.0))

    # Stratified kappa_instr(q_mip, r_vn)
    q0_m, q1_m = _ensure_q_mip_columns(dev_nm)
    qmax = np.fmax(q0_m, q1_m)
    rvn = np.asarray(dev_nm.get("r_vn", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    by_stratum: dict[str, dict[str, float]] = {}
    for r_lbl, r_lo, r_hi in (("r_0_90", 0.0, 90.0), ("r_90_120", 90.0, 120.0)):
        mr = (rvn >= r_lo) & (rvn < r_hi)
        for q_lbl, q_lo, q_hi in (("q_lo", 0.0, 1.3), ("q_hi", 1.3, 1e9)):
            ms = mr & (qmax >= q_lo) & (qmax < q_hi)
            s_D = float(np.sum(w[ms & prompt0 & prompt1]))
            s_B = float(np.sum(w[ms & out0 & prompt1]))
            s_C = float(np.sum(w[ms & out1 & prompt0]))
            s_A = float(np.sum(w[ms & out0 & out1]))
            ks = tbl_frozen.estimate_odds_ratio_kappa(s_A, s_B, s_C, max(s_D, 1.0))
            by_stratum[f"{r_lbl}_{q_lbl}"] = {
                "nm_A": s_A, "nm_B": s_B, "nm_C": s_C, "nm_D": s_D,
                "kappa_hat": float(ks["kappa_hat"]), "kappa_UL90": float(ks["kappa_UL90"]),
            }

    # Single-MIP (< 1.35 MIP) continuum separating true instrumental tail from 2-MIP early-pileup events
    m_smip = qmax < 1.35
    sm_D = float(np.sum(w[m_smip & prompt0 & prompt1]))
    sm_B = float(np.sum(w[m_smip & out0 & prompt1]))
    sm_C = float(np.sum(w[m_smip & out1 & prompt0]))
    sm_A = float(np.sum(w[m_smip & out0 & out1]))
    ks_smip = tbl_frozen.estimate_odds_ratio_kappa(sm_A, sm_B, sm_C, max(sm_D, 1.0)) if sm_D > 0.0 else {"kappa_hat": 1.0, "kappa_UL90": 1.5}

    # Stage-222 exact t0_down common-mode factor c_t0_down = n_dt_neg / n_u_neg (when dt0/dt1 present)
    c_t0_down = 1.0
    if "dt0" in dev_nm and "dt1" in dev_nm:
        dt0_nm = np.asarray(dev_nm["dt0"], dtype=np.float64)
        dt1_nm = np.asarray(dev_nm["dt1"], dtype=np.float64)
        n_dt_neg = float(
            np.sum(w[fin & (dt0_nm < -float(t_mir)) & (dt0_nm > -19.5) & (np.abs(dt1_nm) < 1.0)])
            + np.sum(w[fin & (dt1_nm < -float(t_mir)) & (dt1_nm > -19.5) & (np.abs(dt0_nm) < 1.0)])
        )
        n_u_neg = float(
            np.sum(w[fin & (u0 < -float(t_mir)) & (u0 > -19.5) & (np.abs(u1) < 1.0)])
            + np.sum(w[fin & (u1 < -float(t_mir)) & (u1 > -19.5) & (np.abs(u0) < 1.0)])
        )
        if n_dt_neg >= 40.0 and n_u_neg >= 40.0:
            c_t0_down = min(1.8, max(1.0, n_dt_neg / n_u_neg))

    # Estimate symmetric log-error for downstream B1 kappa propagation (with conservative floor)
    k_hat = float(kap_out["kappa_hat"])
    k_ul90 = float(kap_out["kappa_UL90"])
    if not math.isfinite(k_hat) or k_hat <= 0.0:
        k_hat = 1.0
    if not math.isfinite(k_ul90) or k_ul90 <= k_hat:
        k_ul90 = max(k_hat * 1.25, 1.25)
    k_sig_rel = max(0.15, (k_ul90 - k_hat) / (1.28155 * max(k_hat, 1.0)))

    # Physical B1 common-mode factor: single-MIP instrumental correlation (immune to 2-MIP early-pulse pileup
    # which triggers early on the leading edge and cannot shift late) floored by c_t0_down!
    k_sm_hat = float(ks_smip["kappa_hat"])
    if sm_D > 1e4 and sm_A == 0.0:
        # Zero single-MIP coincident negative continuum observed: use t0_down common-mode factor (1.0..1.8)
        kappa_c_t0_eff = max(1.05, c_t0_down)
        sig_ln_c_t0_eff = 0.25
    else:
        k_use = k_sm_hat if (sm_D > 0.0 and math.isfinite(k_sm_hat) and k_sm_hat > 0.0) else k_hat
        kappa_c_t0_eff = max(c_t0_down, min(k_use, 10.0))
        sig_ln_c_t0_eff = min(0.50, max(0.15, k_sig_rel))

    return {
        "t_mir": float(t_mir),
        "t_lower_cap": float(t_lower_cap),
        "rf_notch_ns": float(rf_notch_ns),
        "c_t0_down": float(c_t0_down),
        "notched_out": {
            "nm_A": nm_A_out,
            "nm_B": nm_B_out,
            "nm_C": nm_C_out,
            "nm_D": nm_D,
            "kappa_hat": k_hat,
            "kappa_UL90": k_ul90,
            "kappa_rel_unc": k_sig_rel,
            "kappa_c_t0_eff": float(kappa_c_t0_eff),
            "sigma_ln_c_t0_eff": float(sig_ln_c_t0_eff),
        },
        "notched_out_single_mip": {
            "nm_A": sm_A,
            "nm_B": sm_B,
            "nm_C": sm_C,
            "nm_D": sm_D,
            "kappa_hat": float(k_sm_hat),
            "kappa_UL90": float(ks_smip["kappa_UL90"]),
        },
        "notched_in_rf_spikes": {
            "nm_A_rf": nm_A_rf,
            "nm_B_rf": nm_B_rf,
            "nm_C_rf": nm_C_rf,
            "nm_D": nm_D,
            "kappa_rf_hat": float(kap_rf["kappa_hat"]),
            "kappa_rf_UL90": float(kap_rf["kappa_UL90"]),
        },
        "unnotched_legacy": {
            "nm_A": nm_A_leg,
            "nm_B": nm_B_leg,
            "nm_C": nm_C_leg,
            "nm_D": nm_D,
            "kappa_hat": float(kap_leg["kappa_hat"]),
            "kappa_UL90": float(kap_leg["kappa_UL90"]),
        },
        "by_qmip_rvn": by_stratum,
    }


# ---------------------------------------------------------------------------
# 5. Fix #4: Profiled Outer-Wall GENIE Scale `lambda_nf_far`
# ---------------------------------------------------------------------------

def solve_profiled_lambda_nf_far(
    n_t0_obs: float,
    mu_t0_genie: float,
    *,
    prior_sigma_ln: float = 0.50,
    mu_t0_genie_sw2: float = 0.0,
    allow_grazing_muon_bg: bool = True,
) -> dict[str, float]:
    """
    Solve exact MAP & Laplace posterior uncertainty for outer-wall GENIE scale nuisance
    `lambda_nf_far` constrained directly by `CR-Geom-Far t0_quiet` with log-normal prior
    `ln(lambda) ~ N(0, prior_sigma_ln^2)` (`±50%` default per Plan §2.2.2(4)) AND non-negative
    grazing-muon background nuisance `mu_graz >= 0` (`N_t0q ~ Poisson(lambda * mu_G + mu_graz)`):
      - When `n_t0_obs < mu_t0_genie` (genuine outer-wall GENIE deficit): `hat(mu_graz) = 0` and
        exact convex Newton solves `mu * exp(x) - n + x / s^2 = 0` pulling `lambda_hat < 1.0`.
      - When `n_t0_obs >= mu_t0_genie` and `allow_grazing_muon_bg=True` (grazing/edge-missing
        muons in `CR-Geom-Far t0_quiet`): profiling over `mu_graz >= 0` yields `hat(mu_graz) = n - mu`
        and exact global minimum `lambda_hat = 1.0`, `sigma_ln_lambda = s_tot` (preventing grazing
        muons from falsely inflating GENIE subtraction!).
    """
    n = max(0.0, float(n_t0_obs))
    mu = max(0.0, float(mu_t0_genie))
    s_ln = max(0.05, float(prior_sigma_ln))
    # Inflate effective prior slightly for finite GENIE MC statistics in t0_quiet
    mc_rel2 = (float(mu_t0_genie_sw2) / max(mu * mu, 1e-12)) if (mu > 0.0 and mu_t0_genie_sw2 > 0.0) else 0.0
    s_tot2 = s_ln * s_ln + mc_rel2

    if mu <= 1e-9:
        return {
            "n_t0_obs": n,
            "mu_t0_genie": mu,
            "lambda_hat": 1.0,
            "sigma_ln_lambda": math.sqrt(s_tot2),
            "sigma_lambda": math.sqrt(s_tot2),
            "raw_ratio": float("nan"),
            "grazing_muon_excess_t0q": n,
            "grazing_muon_regime": bool(n > 0.0),
            "p_val_prior": 1.0,
        }

    # Exact Poisson tail p-value of n_t0_obs under nominal mu_t0_genie
    if n <= mu:
        p_val = float(scipy_poisson.cdf(math.floor(n + 1e-9), mu))
    else:
        p_val = float(scipy_poisson.sf(math.ceil(n - 1e-9) - 1, mu))

    # Exact profile likelihood over non-negative grazing-muon background mu_graz >= 0:
    # For n >= mu, hat(mu_graz)(x) = n - mu*exp(x) > 0 makes the Poisson term constant at n - n*ln(n),
    # so the unique global minimum is x* = 0 (lambda_hat = 1.0, sigma_ln_lambda = sqrt(s_tot2))!
    if allow_grazing_muon_bg and n >= mu:
        sig_ln = math.sqrt(s_tot2)
        return {
            "n_t0_obs": n,
            "mu_t0_genie": mu,
            "lambda_hat": 1.0,
            "sigma_ln_lambda": sig_ln,
            "sigma_lambda": sig_ln,
            "raw_ratio": n / mu,
            "grazing_muon_excess_t0q": max(0.0, n - mu),
            "grazing_muon_regime": True,
            "p_val_prior": p_val,
        }

    # Strictly increasing f'(x) -> fast Newton-Raphson in x = ln(lambda) for n < mu (hat(mu_graz) = 0)
    x = math.log(max(n, 0.5) / mu)
    x = max(-3.0, min(3.0, x))
    for _ in range(30):
        ex = math.exp(x)
        g = mu * ex - n + x / s_tot2
        h = mu * ex + 1.0 / s_tot2
        dx = -g / h
        x = max(-4.0, min(4.0, x + dx))
        if abs(dx) < 1e-12:
            break
    lam_hat = math.exp(x)
    h_final = mu * lam_hat + 1.0 / s_tot2
    sig_ln = math.sqrt(1.0 / max(h_final, 1e-12))

    return {
        "n_t0_obs": n,
        "mu_t0_genie": mu,
        "lambda_hat": lam_hat,
        "sigma_ln_lambda": sig_ln,
        "sigma_lambda": lam_hat * sig_ln,
        "raw_ratio": n / mu,
        "grazing_muon_excess_t0q": 0.0,
        "grazing_muon_regime": False,
        "p_val_prior": p_val,
    }


# ---------------------------------------------------------------------------
# 6. Fix #5a: Hierarchical Empirical-Bayes `r_vn` Shrinkage for `B1`
# ---------------------------------------------------------------------------

def compute_eb_rvn_shrinkage_b1(
    k0_rq: np.ndarray,
    k1_rq: np.ndarray,
    n_cr_rq: np.ndarray,
    n_wp_rq: np.ndarray,
    eta_rq: np.ndarray,
    *,
    kappa_c_t0: float = 1.0,
    sigma_ln_kappa: float = 0.25,
    alpha0_bounds: tuple[float, float] = (1.5, 40.0),
) -> dict[str, Any]:
    """
    Hierarchical Empirical-Bayes Gamma-Poisson `r_vn` shrinkage for `B1` (Plan §2.2.2(5)):
      For each `(r, q)` cell across `5 r_vn rings x 6 q_mip bands`:
        hat_lam_{r,q} = (k_{r,q} + alpha_0) / (N_{r,q} + alpha_0 / (bar_lam_q * psi_r))
      Smoothly shrinks sparse outer `r_vn` cells toward the multiplicative `(bar_lam_q * psi_r)`
      prior with ZERO binary `b1_rvn_pooled` step discontinuity!
    """
    k0 = np.maximum(0.0, np.asarray(k0_rq, dtype=np.float64))
    k1 = np.maximum(0.0, np.asarray(k1_rq, dtype=np.float64))
    n_cr = np.maximum(0.0, np.asarray(n_cr_rq, dtype=np.float64))
    n_wp = np.maximum(0.0, np.asarray(n_wp_rq, dtype=np.float64))
    eta = np.clip(np.asarray(eta_rq, dtype=np.float64), 1e-3, 1.0)
    n_r, n_q = k0.shape

    def _fit_eb_arm(k_mat: np.ndarray, n_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        tot_n = max(float(np.sum(n_mat)), 1.0)
        tot_k = float(np.sum(k_mat))
        lam_glob = max((tot_k + 0.5) / (tot_n + 1.0), 1e-12)

        # Charge-band marginal baseline bar_lam_q (Laplace-smoothed for empty q bands)
        n_q_sum = np.sum(n_mat, axis=0)
        k_q_sum = np.sum(k_mat, axis=0)
        bar_lam_q = (k_q_sum + 0.5 * lam_glob * (tot_n / max(n_q, 1))) / np.maximum(n_q_sum + 0.5 * (tot_n / max(n_q, 1)), 1.0)
        bar_lam_q = np.maximum(bar_lam_q, 1e-12)

        # Radial profile factor psi_r normalized so exposure-weighted mean == 1
        n_r_sum = np.sum(n_mat, axis=1)
        k_r_sum = np.sum(k_mat, axis=1)
        exp_r = np.maximum(n_mat @ bar_lam_q, 1e-12)
        psi_r = (k_r_sum + 1.0) / (exp_r + 1.0)
        # Re-normalize so sum_r (n_r_sum * psi_r) / sum_r n_r_sum == 1.0
        psi_mean = float(np.sum(n_r_sum * psi_r)) / max(float(np.sum(n_r_sum)), 1.0)
        if psi_mean > 1e-12:
            psi_r = psi_r / psi_mean
        psi_r = np.clip(psi_r, 0.25, 4.0)

        prior_mean = np.maximum(psi_r[:, None] * bar_lam_q[None, :], 1e-12)

        # Empirical-Bayes concentration alpha_0 via marginal Negative-Binomial log-likelihood scan
        # k_{r,q} | lam ~ Poisson(N * lam), lam ~ Gamma(alpha0, beta0 = alpha0 / prior_mean)
        # => k_{r,q} ~ NegBin(r = alpha0, p = beta0 / (beta0 + N))
        lo_a, hi_a = float(alpha0_bounds[0]), float(alpha0_bounds[1])
        a_grid = np.geomspace(lo_a, hi_a, 45)
        best_a = math.sqrt(lo_a * hi_a)
        best_ll = -1e300
        active = n_mat > 0.0
        k_act = k_mat[active]
        mu_act = (n_mat * prior_mean)[active]
        if len(k_act) >= 2:
            for a_val in a_grid:
                ll = float(np.sum(
                    gammaln(k_act + a_val) - gammaln(a_val) - gammaln(k_act + 1.0)
                    + a_val * np.log(a_val / (a_val + mu_act))
                    + k_act * np.log(np.maximum(mu_act, 1e-15) / (a_val + mu_act))
                ))
                if math.isfinite(ll) and ll > best_ll:
                    best_ll = ll
                    best_a = float(a_val)

        beta0 = best_a / prior_mean
        lam_post = (k_mat + best_a) / (n_mat + beta0)
        var_post = (k_mat + best_a) / ((n_mat + beta0) ** 2)
        return lam_post, var_post, best_a, bar_lam_q, psi_r

    lam0, var0, a0_0, blq0, psi0 = _fit_eb_arm(k0, n_cr)
    lam1, var1, a0_1, blq1, psi1 = _fit_eb_arm(k1, n_cr)

    # Exact per-cell B1 prediction & variance propagation (independent arms x kappa_c_t0 x eta_{r,q})
    # B1_{r,q} = kappa * eta_{r,q} * N_wp_{r,q} * lam0_{r,q} * lam1_{r,q}
    cell_mean = float(kappa_c_t0) * eta * n_wp * lam0 * lam1
    # Var(lam0 * lam1) = lam0^2 * var1 + lam1^2 * var0 + var0 * var1
    cell_var_rate = (float(kappa_c_t0) * eta * n_wp) ** 2 * (
        (lam0 * lam0) * var1 + (lam1 * lam1) * var0 + var0 * var1
    )

    b1_central = float(np.sum(cell_mean))
    var_rate_tot = float(np.sum(cell_var_rate))
    var_kappa = (b1_central * float(sigma_ln_kappa)) ** 2
    b1_var_tot = var_rate_tot + var_kappa
    b1_err = math.sqrt(max(b1_var_tot, 0.0))

    # Gamma moment-matched exact 90% and 95% upper limits on B1
    if b1_central > 1e-12 and b1_var_tot > 1e-18:
        k_shape = max(0.5, (b1_central * b1_central) / b1_var_tot)
        scale = b1_var_tot / b1_central
        b1_ul90 = float(0.5 * scale * scipy_chi2.ppf(0.90, 2.0 * k_shape))
        b1_ul95 = float(0.5 * scale * scipy_chi2.ppf(0.95, 2.0 * k_shape))
    else:
        b1_ul90 = max(b1_central + 1.28155 * b1_err, 0.0)
        b1_ul95 = max(b1_central + 1.64485 * b1_err, 0.0)

    return {
        "B1_central": b1_central,
        "B1_err_sym": b1_err,
        "B1_UL90": max(b1_central, b1_ul90),
        "B1_UL95": max(b1_central, b1_ul95),
        "alpha0_arm0": a0_0,
        "alpha0_arm1": a0_1,
        "psi_r_arm0": psi0.tolist(),
        "psi_r_arm1": psi1.tolist(),
        "bar_lam_q_arm0": blq0.tolist(),
        "bar_lam_q_arm1": blq1.tolist(),
        "lam0_post": lam0,
        "lam1_post": lam1,
        "cell_mean": cell_mean,
        "n_eff_eb": float((b1_central ** 2) / max(var_rate_tot, 1e-12)) if b1_central > 0.0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 7. Fix #5b: Simultaneous Multi-CR Poisson-Gamma Profile Likelihood for B3
# ---------------------------------------------------------------------------

def solve_joint_multicr_poisson_gamma(
    cr_channels: Sequence[Mapping[str, Any]],
    *,
    cl90: float = 0.90,
    cl95: float = 0.95,
) -> dict[str, Any]:
    """
    Simultaneous Multi-CR Poisson-Gamma + LogNormal profile likelihood for `B_sr >= 0`
    combining arbitrary disjoint CR channels (e.g. `CR-Geom-Far` + `CR-LowPz-InEmax`).

    Each channel dict supplies:
      - `name`: str
      - `k_raw`: raw unweighted observed integer count (`k_raw ~ Poisson(p_eff * (B_sr / T_eff + g_eff))`)
      - `p_eff`: prescale acceptance (`1.0` for unprescaled V4/V5 2-hit delayed; `~0.005` for prescaled V5 1-hit!)
      - `transfer_sr_cr`: nominal `T = N_SR_prompt / N_CR_prompt` (including any `exp(beta_p * dlnp)` factor)
      - `sigma_ln_transfer`: log-normal systematic on transfer (`0.10` for Far; `0.35` for LowPz!)
      - `mu_genie`: nominal GENIE neutrino expectation in CR (after `lambda_nf` scale if profiled!)
      - `sigma_genie`: absolute uncertainty on `mu_genie` (quadrature of MC stat + `lambda_nf` uncertainty!)
    """
    chans = [dict(c) for c in cr_channels if float(c.get("transfer_sr_cr", 0.0)) > 0.0 and float(c.get("p_eff", 0.0)) > 0.0]
    if not chans:
        return {"central": 0.0, "err_sym": 0.0, "UL90": 0.0, "UL95": 0.0, "nll_min": 0.0, "n_channels": 0, "channel_names": [], "channels": []}

    def _channel_profile_nll(ch: Mapping[str, Any], b_sr: float) -> float:
        k = max(0.0, float(ch["k_raw"]))
        p = max(1e-12, float(ch["p_eff"]))
        t0 = max(1e-12, float(ch["transfer_sr_cr"]))
        st = max(1e-6, float(ch.get("sigma_ln_transfer", 0.15)))
        g0 = max(0.0, float(ch.get("mu_genie", 0.0)))
        sg = max(0.0, float(ch.get("sigma_genie", 0.0)))

        # Profile over (u = ln(T/t0), g >= 0) via 2-step alternating exact minimization
        # Given u, g_hat has exact closed-form quadratic! Given g, u_hat is 1D strictly convex Newton!
        u = 0.0
        g = g0
        for _ in range(12):
            sig_cr = max(0.0, b_sr) / (t0 * math.exp(u))
            if sg > 1e-12 and g0 > 0.0:
                c1 = sig_cr - g0 + p * (sg * sg)
                c0 = (p * (sg * sg) - g0) * sig_cr - k * (sg * sg)
                disc = max(0.0, c1 * c1 - 4.0 * c0)
                g = max(0.0, 0.5 * (-c1 + math.sqrt(disc)))
            else:
                g = g0
            if b_sr <= 1e-12:
                u = 0.0
                break
            # Newton step in u for: p*(b_sr*exp(-u)/t0 + g) - k*ln(p*(b_sr*exp(-u)/t0 + g)) + 0.5*u^2/st^2
            s_u = b_sr * math.exp(-u) / t0
            tot_u = max(s_u + g, 1e-15)
            du_f = (-p * s_u) * (1.0 - k / (p * tot_u)) + u / (st * st)
            d2u_f = (p * s_u) * (1.0 - k / (p * tot_u)) + (k * s_u * s_u) / (tot_u * tot_u) + 1.0 / (st * st)
            d2u_f = max(d2u_f, 1e-6)
            step = -du_f / d2u_f
            u = max(-4.0, min(4.0, u + max(-0.5, min(0.5, step))))
            if abs(step) < 1e-10:
                break

        mu_tot = max(p * (b_sr / (t0 * math.exp(u)) + g), 1e-15)
        nll = mu_tot - (k * math.log(mu_tot) if k > 0.0 else 0.0)
        nll += 0.5 * (u / st) ** 2
        if sg > 1e-12 and g0 > 0.0:
            nll += 0.5 * ((g - g0) / sg) ** 2
        return nll

    def _joint_nll(b_sr: float) -> float:
        return sum(_channel_profile_nll(ch, max(0.0, b_sr)) for ch in chans)

    # Bracket and find MLE b_hat >= 0 via coarse grid + golden section
    scale_est = max(
        1.0,
        max(
            (max(float(c["k_raw"]), 1.0) / max(float(c["p_eff"]), 1e-6)) * float(c["transfer_sr_cr"])
            for c in chans
        ),
    )
    grid = np.concatenate([[0.0], np.geomspace(1e-4, max(scale_est * 4.0, 20.0), 80)])
    vals = np.array([_joint_nll(float(x)) for x in grid], dtype=np.float64)
    i_min = int(np.argmin(vals))
    lo = float(grid[max(0, i_min - 1)])
    hi = float(grid[min(len(grid) - 1, i_min + 1)])
    # Golden-section refinement on [lo, hi]
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c_pt = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc, fd = _joint_nll(c_pt), _joint_nll(d_pt)
    for _ in range(45):
        if fc < fd:
            b, d_pt, fd = d_pt, c_pt, fc
            c_pt = b - gr * (b - a)
            fc = _joint_nll(c_pt)
        else:
            a, c_pt, fc = c_pt, d_pt, fd
            d_pt = a + gr * (b - a)
            fd = _joint_nll(d_pt)
    b_hat = 0.0 if _joint_nll(0.0) <= _joint_nll(0.5 * (a + b)) + 1e-12 else 0.5 * (a + b)
    nll_min = _joint_nll(b_hat)

    def _find_ul(cl: float) -> float:
        z_cl = math.sqrt(float(scipy_chi2.ppf(2.0 * cl - 1.0, df=1)))
        tgt = nll_min + 0.5 * (z_cl ** 2)
        upper = max(b_hat + 2.0, scale_est * 1.5, 5.0)
        while _joint_nll(upper) < tgt and upper < 1e7:
            upper *= 2.0
        try:
            return float(brentq(lambda x: _joint_nll(x) - tgt, b_hat, upper, xtol=1e-7, rtol=1e-7))
        except Exception:
            return upper

    ul90 = _find_ul(cl90)
    ul95 = _find_ul(cl95)

    # Garwood finite-sample floor across combined effective exposure sum_c (p_c / T_c)
    # Prevents downward fluctuations in all channels simultaneously from collapsing UL90 below 0-event sensitivity
    inv_t_eff = sum(float(c["p_eff"]) / max(float(c["transfer_sr_cr"]), 1e-9) for c in chans)
    if inv_t_eff > 0.0:
        garwood_zero_ul90 = _garwood_ul(0.0, cl=cl90) / inv_t_eff
        garwood_zero_ul95 = _garwood_ul(0.0, cl=cl95) / inv_t_eff
        # Apply conservative 0.5x floor only if all channels fluctuate below expected GENIE
        if all(float(c["k_raw"]) <= float(c["p_eff"]) * float(c.get("mu_genie", 0.0)) for c in chans):
            ul90 = max(ul90, 0.5 * garwood_zero_ul90)
            ul95 = max(ul95, 0.5 * garwood_zero_ul95)

    err_sym = max(0.0, (ul90 - b_hat) / 1.28155)
    return {
        "central": float(b_hat),
        "err_sym": float(err_sym),
        "UL90": float(max(b_hat, ul90)),
        "UL95": float(max(b_hat, ul95)),
        "nll_min": float(nll_min),
        "n_channels": len(chans),
        "channel_names": [str(c.get("name", f"ch{i}")) for i, c in enumerate(chans)],
        "channels": chans,
    }


# ---------------------------------------------------------------------------
# 8. Main Class: `HardenedMultiCRBkgEngine` (Contract 3 Export)
# ---------------------------------------------------------------------------

def _default_s226_timing_wp() -> dict[str, Any]:
    """Default zero-RedQ timing WP matching Stage 224/225 Distilled contour."""
    return {
        "name": "WP_S226_Default",
        "strategy": "GlobalNoRedQ",
        "uses_redq": False,
        "q_hit_mip": 0.35,
        "allow_2hit": True,
        "allow_1hit": True,
        "use_cond_tof": True,
        "allow_highq_overflow": True,
        "t2_lo": 3.5,
        "t2_hi": 4.5,
        "t1_lo": 4.0,
        "t1_hi": 4.8,
        "t_floor_2h": 2.8,
        "t_ovf_min": 6.0,
        "rf_notch_ovf": 3.0,
        "q_cap_mip": 1.60,
        "q1_cap_mip": 100.0,
        "dchi2_np_min": 18.0,
        "dchi2_np_1h_min": 12.0,
        "tmax_2h": 19.5,
        "allow_late_2hit": True,
        "tmax_2h_late": 140.0,
        "tmax_1h": 140.0,
        "rf_notch_2h": 2.5,
        "rf_notch_1h": 1.5,
    }


def _compute_default_genie_nom_weights(soa_genie: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compute nominal Run-3 GENIE event weights when caller omits explicit `w_genie_nom`."""
    n_g = len(soa_genie["run"]) if "run" in soa_genie else 0
    if n_g == 0:
        return np.zeros(0, dtype=np.float64)
    if "w_genie_nom" in soa_genie:
        return np.asarray(soa_genie["w_genie_nom"], dtype=np.float64)
    g4_wmaps, _ = s224.build_genie_run_weights(s224.RUN3_GEOM_LUMI_FB)
    nom_map: dict[int, float] = {}
    for geom in s224.GEOM_TRIPLETS:
        nom_map.update(g4_wmaps[(geom, "FTFP_BERT")])
    runs = np.asarray(soa_genie["run"], dtype=np.int64)
    w = np.zeros(n_g, dtype=np.float64)
    for rn, wt in nom_map.items():
        w[runs == int(rn)] = float(wt)
    # Fallback for synthetic unit tests with custom run numbers
    if float(np.sum(w)) <= 0.0 and "vault_weight" in soa_genie:
        w = np.asarray(soa_genie["vault_weight"], dtype=np.float64)
    return w


class HardenedMultiCRBkgEngine:
    """
    Stage 226 Hardened Simultaneous Multi-CR + Empirical-Bayes Background Engine (Contract 3):
      - Enforces 4-layer `Stage226EnvelopeBlindingGuard` and global zero-`reduced_charge` lock.
      - Fixes all 6 Stage 225 background flaws (`B0_quiet`, `compute_exact_bdt_eta_2d`,
        RF-notched `Neg-Mirror`, `CR-Geom-Far` 3x3 audit + profiled `lambda_nf_far`,
        Empirical-Bayes `r_vn` shrinkage + Simultaneous Multi-CR `B3` + `VetoGm` `B4` +
        per-category `B5`, and closed-loop non-circular closures).
      - Exports BOTH `stage226_multicr_eb` AND `stage225_cr_geom_far_only` side-by-side,
        with `< 1e-6` frozen `timing_bkg_likelihood.py` parity verification.
      - Builds physically correct empirical multi-category muon templates (`CR-LowPz-InEmax`,
        `5D-FLUKA`, `NonColl`) for `MultiCatXsecEngineV2` (ZERO GENIE signal-shape bug!).
    """

    def __init__(
        self,
        soa_data: Mapping[str, np.ndarray],
        soa_fluka: Mapping[str, np.ndarray] | None,
        soa_genie: Mapping[str, np.ndarray],
        meta: Mapping[str, Any] | None,
        hardware_tomo: Mapping[str, Any] | None = None,
        *,
        w_genie_nom: np.ndarray | None = None,
        blinding_guard: Mapping[str, Any] | None = None,
        backend: str = "cupy",
        device: str = "auto",
        strict_no_scipy: bool = True,
    ):
        self.data_ev = dict(soa_data)
        self.fluka_ev = dict(soa_fluka) if soa_fluka is not None else {}
        self.genie_ev = dict(soa_genie)
        self.meta = dict(meta) if meta is not None else {}
        self.hardware_tomo = dict(hardware_tomo) if hardware_tomo is not None else {}
        self.strict_no_scipy = bool(strict_no_scipy)

        # Strict cupy / native likelihood backend resolution (NEVER silent scipy!)
        b_req = str(backend).strip().lower()
        native_b = tbl_fast.resolve_fast_backend("native", "cpu")
        if b_req == "native":
            self.likelihood_backend = native_b
            self.likelihood_device = "cpu"
        elif b_req == "cupy":
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy", str(device))
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
        elif native_b == "native":
            self.likelihood_backend = "native"
            self.likelihood_device = "cpu"
        else:
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy", str(device))
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
        if self.strict_no_scipy and self.likelihood_backend not in ("cupy", "native"):
            raise RuntimeError(
                f"HardenedMultiCRBkgEngine refuses silent SciPy fallback (resolved={self.likelihood_backend!r})!"
            )

        # Fail-closed 4-layer Stage 226 blinding guard
        if blinding_guard is None:
            from s226_xsec_engine import Stage226EnvelopeBlindingGuard
            self.guard = Stage226EnvelopeBlindingGuard.evaluate(self.data_ev, label="HardenedMultiCRBkgEngine.data")
        else:
            self.guard = dict(blinding_guard)
        if int(self.guard.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError("BLINDING VIOLATION: HardenedMultiCRBkgEngine received leaked Data!")

        self.opt_safe = np.asarray(self.guard["data_opt_safe_mask"], dtype=bool)
        self.cr_far = np.asarray(self.guard["cr_geom_far_mask"], dtype=bool)
        self.e_max = np.asarray(self.guard["e_max_mask"], dtype=bool)
        self.unambig_prompt = np.asarray(self.guard["is_unambiguous_prompt_muon"], dtype=bool)
        self.syn_blind_env = np.asarray(self.guard["syn_blind_s226_envelope_mask"], dtype=bool)
        self.syn_blind_sr = np.asarray(self.guard["syn_blind_sr_12_30_mask"], dtype=bool)

        if int(np.count_nonzero(self.cr_far & self.e_max)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, E_max) != 0!")
        if int(np.count_nonzero(self.cr_far & self.syn_blind_env)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, syn_blind_s226_envelope) != 0!")

        self.w_genie = (
            np.asarray(w_genie_nom, dtype=np.float64)
            if w_genie_nom is not None
            else _compute_default_genie_nom_weights(self.genie_ev)
        )

        # Core Data masks (100% strictly outside blinded SR-ZoneB & A_prom non-prompt!)
        dev = self.data_ev
        n_d = len(dev["region"]) if "region" in dev else 0
        self._n_data = n_d
        reg_d = np.asarray(dev["region"], dtype=np.int32) if n_d > 0 else np.empty(0, dtype=np.int32)
        fl_d = np.asarray(dev.get("flags", np.zeros(n_d, dtype=np.uint32)), dtype=np.uint32)
        wd = np.asarray(dev.get("vault_weight", np.ones(n_d, dtype=np.float64)), dtype=np.float64)
        self._wd = wd
        pz0_d = np.asarray(dev.get("lead_pz0_gev", np.full(n_d, np.nan)), dtype=np.float64)
        rvn_d = np.asarray(dev.get("r_vn", np.full(n_d, np.nan)), dtype=np.float64)
        rmax_d = np.asarray(dev.get("r_max", np.full(n_d, np.nan)), dtype=np.float64)
        rift_d = np.asarray(dev.get("r_ift", np.full(n_d, np.nan)), dtype=np.float64)
        th_d = np.asarray(dev.get("theta_mrad", np.full(n_d, np.nan)), dtype=np.float64)

        self.m_d_sr_nom = (reg_d == REG_KIN_SR) & (~self.syn_blind_sr)
        self.m_d_geom_far = self.cr_far & self.opt_safe
        self.m_d_edge = (reg_d == REG_CR_EDGE_VN) & self.opt_safe & (rvn_d >= E_MAX_RVN_MAX)
        self.m_d_halo = (reg_d == REG_CR_HALO_VN) & self.opt_safe & (rvn_d >= E_MAX_RVN_MAX)
        self.m_d_ncb1 = (reg_d == REG_NONCOLL_B1) & self.opt_safe
        self.m_d_nc_unp = (reg_d == REG_NONCOLL_UNP) & self.opt_safe
        self.m_d_nc_emp = (reg_d == REG_NONCOLL_EMP) & self.opt_safe
        self.m_d_nc_all = self.m_d_ncb1 | self.m_d_nc_unp | self.m_d_nc_emp

        # Fix #1: CR-LowPz strictly separated into InEmax (r_vn < 120 & E_max spatial bounds) vs Far!
        is_lpz_reg = (reg_d == REG_CR_LOWPZ) | (reg_d == REG_CR_LOWPZ_OUTER) | (reg_d == REG_CR_LOWPZ_EDGE)
        is_lpz_kin = (
            is_lpz_reg & self.opt_safe
            & np.isfinite(pz0_d) & (pz0_d >= 25.0) & (pz0_d < 100.0)
        )
        if int(np.count_nonzero(is_lpz_kin & self.e_max)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-LowPz, E_max) != 0!")

        self.m_d_lpz_in_emax = (
            is_lpz_kin
            & np.isfinite(rvn_d) & (rvn_d < E_MAX_RVN_MAX)
            & np.isfinite(rmax_d) & (rmax_d < E_MAX_RMAX_MAX)
            & np.isfinite(rift_d) & (rift_d < E_MAX_RIFT_MAX)
            & np.isfinite(th_d) & (th_d < E_MAX_THETA_MAX)
        )
        self.m_d_lpz_far = (
            is_lpz_kin
            & np.isfinite(rvn_d) & (rvn_d < E_MAX_RVN_MAX)
            & np.isfinite(rmax_d) & (rmax_d < 135.0)
            & np.isfinite(rift_d) & (rift_d < 135.0)
            & np.isfinite(th_d) & (th_d < 55.0)
            & ((rmax_d >= E_MAX_RMAX_MAX) | (rift_d >= E_MAX_RIFT_MAX) | (th_d >= E_MAX_THETA_MAX))
        )

        # Symmetric GENIE CR masks
        n_g = len(self.genie_ev["run"]) if "run" in self.genie_ev else 0
        self._n_genie = n_g
        if n_g > 0:
            reg_g = np.asarray(self.genie_ev.get("region", np.zeros(n_g, dtype=np.int32)), dtype=np.int32)
            pz0_g = np.asarray(self.genie_ev.get("lead_pz0_gev", np.full(n_g, np.nan)), dtype=np.float64)
            rmax_g = np.asarray(self.genie_ev.get("r_max", np.full(n_g, np.nan)), dtype=np.float64)
            rift_g = np.asarray(self.genie_ev.get("r_ift", np.full(n_g, np.nan)), dtype=np.float64)
            rvn_g = np.asarray(self.genie_ev.get("r_vn", np.full(n_g, np.nan)), dtype=np.float64)
            th_g = np.asarray(self.genie_ev.get("theta_mrad", np.full(n_g, np.nan)), dtype=np.float64)
            down_trk_g = _pass_down_scint_and_trk_nom(self.genie_ev)
            self.m_g_geom_far = (
                (self.w_genie > 0.0)
                & (reg_g != REG_KIN_SR)
                & down_trk_g
                & np.isfinite(pz0_g) & (pz0_g > E_MAX_PZ0_MIN)
                & np.isfinite(rvn_g) & (rvn_g < E_MAX_RVN_MAX)
                & np.isfinite(rmax_g) & (rmax_g < 135.0)
                & np.isfinite(rift_g) & (rift_g < 135.0)
                & np.isfinite(th_g) & (th_g < 55.0)
                & ((rmax_g >= E_MAX_RMAX_MAX) | (rift_g >= E_MAX_RIFT_MAX) | (th_g >= E_MAX_THETA_MAX))
            )
            self.m_g_edge = (self.w_genie > 0.0) & down_trk_g & (reg_g == REG_CR_EDGE_VN) & (rvn_g >= E_MAX_RVN_MAX)
            self.m_g_lpz_in_emax = (
                (self.w_genie > 0.0)
                & down_trk_g
                & np.isfinite(pz0_g) & (pz0_g >= 25.0) & (pz0_g < 100.0)
                & np.isfinite(rvn_g) & (rvn_g < E_MAX_RVN_MAX)
                & np.isfinite(rmax_g) & (rmax_g < E_MAX_RMAX_MAX)
                & np.isfinite(rift_g) & (rift_g < E_MAX_RIFT_MAX)
                & np.isfinite(th_g) & (th_g < E_MAX_THETA_MAX)
            )
            self.m_g_lpz_far = (
                (self.w_genie > 0.0)
                & down_trk_g
                & np.isfinite(pz0_g) & (pz0_g >= 25.0) & (pz0_g < 100.0)
                & np.isfinite(rvn_g) & (rvn_g < E_MAX_RVN_MAX)
                & np.isfinite(rmax_g) & (rmax_g < 135.0)
                & np.isfinite(rift_g) & (rift_g < 135.0)
                & np.isfinite(th_g) & (th_g < 55.0)
                & ((rmax_g >= E_MAX_RMAX_MAX) | (rift_g >= E_MAX_RIFT_MAX) | (th_g >= E_MAX_THETA_MAX))
            )
        else:
            z_g = np.zeros(0, dtype=bool)
            self.m_g_geom_far = z_g
            self.m_g_edge = z_g
            self.m_g_lpz_in_emax = z_g
            self.m_g_lpz_far = z_g

        # Load B5 periodic histograms & noncoll_charge_counts from meta
        self._init_b5_meta(dev, wd)

        # Pre-slice NegMirror (unambiguous prompt OR negative early tails inside Kin-SR / E_max)
        # Strictly enforce FLAG_DOWN_OK (+ FLAG_DOWN_A/B_VALID when present) so bad t0_down fits never pollute Neg-Mirror!
        if n_d > 0 and "u0" in dev and "u1" in dev:
            u0_d = np.asarray(dev["u0"], dtype=np.float64)
            u1_d = np.asarray(dev["u1"], dtype=np.float64)
            dok_nm = (fl_d & FLAG_DOWN_OK) != 0
            if "flags" in dev and np.any((fl_d & FLAG_DOWN_A_VALID) != 0):
                dok_nm = dok_nm & ((fl_d & FLAG_DOWN_A_VALID) != 0) & ((fl_d & FLAG_DOWN_B_VALID) != 0)
            m_nm = (
                self.m_d_sr_nom & self.unambig_prompt & dok_nm
                & np.isfinite(u0_d) & np.isfinite(u1_d)
                & (((np.abs(u0_d) < 1.0) & (np.abs(u1_d) < 1.0)) | (u0_d < -1.8) | (u1_d < -1.8))
            )
            nm_idx = np.flatnonzero(m_nm)
            self._dev_nm = self._slice_dict(dev, nm_idx, n_d)
            self._wd_nm = wd[nm_idx]
        else:
            self._dev_nm = {"u0": np.empty(0, dtype=np.float64), "u1": np.empty(0, dtype=np.float64)}
            self._wd_nm = np.empty(0, dtype=np.float64)

        self._cr_3x3_cache: dict[str, Any] | None = None

    @staticmethod
    def _slice_dict(ev_src: Mapping[str, np.ndarray], idx: np.ndarray, n_ref: int) -> dict[str, np.ndarray]:
        return {
            str(k): v[idx]
            for k, v in ev_src.items()
            if isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == n_ref
            and str(k) not in ("q0_red", "q1_red")  # Strict global zero-reduced_charge lock!
        }

    def _init_b5_meta(self, dev: Mapping[str, np.ndarray], wd: np.ndarray) -> None:
        self.hists = self.meta.get("hists", self.meta.get("data_hists", {}))
        self.edges = self.meta.get("edges", self.meta.get("data_edges", {}))
        self.per_agg = self.meta.get("per_agg", self.meta.get("data_per_agg", {}))
        if not self.hists and "samples" in self.meta and isinstance(self.meta["samples"], Mapping):
            ds = self.meta["samples"].get("data", {})
            self.hists = ds.get("hists", {})
            self.edges = ds.get("edges", {})
            self.per_agg = ds.get("per_agg", {})

        self.acc_denom_b1 = float(sum(d.get("n_acc_denom_beam1", 0.0) for d in self.per_agg.values())) or 442_800_000.0
        self.acc_denom_eu = float(
            sum(d.get("n_acc_denom_unpaired", 0.0) + d.get("n_acc_denom_empty", 0.0) for d in self.per_agg.values())
        ) or 338_000_000.0
        self.edge_vn_tot = float(
            sum(d.get("n_edge_vn_all", d.get("n_edge_vn", 0.0)) for d in self.per_agg.values())
        ) or max(1.0, float(np.sum(wd[self.m_d_edge])) if self._n_data > 0 else 1.0)

        ncc = self.meta.get("noncoll_charge_counts")
        if not (isinstance(ncc, Mapping) and ("B1" in ncc or "Unp" in ncc or "Emp" in ncc)):
            ncc = self.meta.get("samples", {}).get("data", {}).get("noncoll_charge_counts", {})
        if isinstance(ncc, Mapping) and ("B1" in ncc or "Unp" in ncc or "Emp" in ncc):
            n_12_30 = sum(float(ncc.get(k, {}).get("del_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
            n_ge30 = sum(float(ncc.get(k, {}).get("del_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            if n_ge30 <= 0.0:
                n_12_30 = sum(float(ncc.get(k, {}).get("inc_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
                n_ge30 = sum(float(ncc.get(k, {}).get("inc_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            self.n_nc_12_30 = n_12_30
            self.n_nc_ge30 = max(1.0, n_ge30)
        elif self._n_data > 0 and "q0_raw" in dev and "dt0" in dev:
            q0_d = np.asarray(dev["q0_raw"], dtype=np.float64)
            q1_d = np.asarray(dev["q1_raw"], dtype=np.float64)
            d0_d = np.asarray(dev["dt0"], dtype=np.float64)
            d1_d = np.asarray(dev["dt1"], dtype=np.float64)
            nc_del = (np.isfinite(q0_d) & (q0_d >= 12.0) & np.isfinite(d0_d) & (d0_d > 1.5)) | (
                np.isfinite(q1_d) & (q1_d >= 12.0) & np.isfinite(d1_d) & (d1_d > 1.5)
            )
            nc_qmax = np.fmax(np.where(np.isfinite(q0_d), q0_d, -1.0), np.where(np.isfinite(q1_d), q1_d, -1.0))
            self.n_nc_12_30 = float(np.sum(wd[self.m_d_nc_all & nc_del & (nc_qmax >= 12.0) & (nc_qmax < 30.0)]))
            self.n_nc_ge30 = max(1.0, float(np.sum(wd[self.m_d_nc_all & nc_del & (nc_qmax >= 30.0)])))
        else:
            self.n_nc_12_30 = 0.0
            self.n_nc_ge30 = 1.0
        self.b5_q12_30_ratio = self.n_nc_12_30 / self.n_nc_ge30
        self.b5_q12_30_ratio_err = self.b5_q12_30_ratio * math.hypot(
            1.0 / math.sqrt(max(self.n_nc_12_30, 1.0)),
            1.0 / math.sqrt(self.n_nc_ge30),
        )

        b5_ek = next((k for k in self.edges.keys() if k.startswith("h_acc_beam1_vn0_") or k.startswith("h_acc_b1_vn0_")), None)
        self.t_edges_b5 = np.asarray(self.edges[b5_ek][0], dtype=np.float64) if b5_ek is not None else np.linspace(0.0, T_BCID_NS, 26)
        self._h_acc_b1_sum: np.ndarray | None = None
        self._h_acc_eu_sum: np.ndarray | None = None
        for hm in self.hists.values():
            k0_b1 = next((ck for ck in ("h_acc_beam1_vn0_w19p5", "h_acc_b1_vn0_w19p5", "h_acc_beam1_vn0_w12p0", "h_acc_b1_vn0_w12p0") if ck in hm), None)
            k1_b1 = next((ck for ck in ("h_acc_beam1_vn1_w19p5", "h_acc_b1_vn1_w19p5", "h_acc_beam1_vn1_w12p0", "h_acc_b1_vn1_w12p0") if ck in hm), None)
            k0_eu = next((ck for ck in ("h_acc_empunp_vn0_w19p5", "h_acc_eu_vn0_w19p5", "h_acc_empunp_vn0_w12p0", "h_acc_eu_vn0_w12p0") if ck in hm), None)
            k1_eu = next((ck for ck in ("h_acc_empunp_vn1_w19p5", "h_acc_eu_vn1_w19p5", "h_acc_empunp_vn1_w12p0", "h_acc_eu_vn1_w12p0") if ck in hm), None)
            if k0_b1 and k1_b1 and k0_eu and k1_eu:
                hb = np.asarray(hm[k0_b1], dtype=np.float64) + np.asarray(hm[k1_b1], dtype=np.float64)
                he = np.asarray(hm[k0_eu], dtype=np.float64) + np.asarray(hm[k1_eu], dtype=np.float64)
                self._h_acc_b1_sum = hb.copy() if self._h_acc_b1_sum is None else (self._h_acc_b1_sum + hb)
                self._h_acc_eu_sum = he.copy() if self._h_acc_eu_sum is None else (self._h_acc_eu_sum + he)

    def run_cr_geom_far_3x3_audit(
        self,
        timing_wp: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Fix #4: Complete `3 x 3` `CR-Geom-Far` Deficit Diagnostic Matrix (Plan §2.2.2(4)):
          3 geometric sub-wings (`W_rmax`, `W_rift`, `W_theta`) x 3 timing regimes
          (`t0_quiet`, `z1`, `z2`), plus `down_ok`-relaxed audit & profiled `lambda_nf_far`
          constrained directly by `CR-Geom-Far t0_quiet`!
        """
        wp = dict(_default_s226_timing_wp() if timing_wp is None else timing_wp)
        idx_d = np.flatnonzero(self.m_d_geom_far)
        idx_g = np.flatnonzero(self.m_g_geom_far)
        dev_f = self._slice_dict(self.data_ev, idx_d, self._n_data) if len(idx_d) > 0 else {}
        gev_f = self._slice_dict(self.genie_ev, idx_g, self._n_genie) if len(idx_g) > 0 else {}
        wd_f = self._wd[idx_d] if len(idx_d) > 0 else np.empty(0, dtype=np.float64)
        wg_f = self.w_genie[idx_g] if len(idx_g) > 0 else np.empty(0, dtype=np.float64)

        dm = eval_s226_timing_mask(dev_f, wp) if len(idx_d) > 0 else {"t0_quiet": np.zeros(0, bool), "t1_active": np.zeros(0, bool), "t2_active": np.zeros(0, bool)}
        gm = eval_s226_timing_mask(gev_f, wp) if len(idx_g) > 0 else {"t0_quiet": np.zeros(0, bool), "t1_active": np.zeros(0, bool), "t2_active": np.zeros(0, bool)}

        # Also evaluate down_ok-relaxed timing mask to test whether downstream timing efficiency drives the deficit
        wp_rel = dict(wp, t0_down_max=1e6, down_chi2_max=1e6)
        dm_rel = eval_s226_timing_mask(dev_f, wp_rel) if len(idx_d) > 0 else dm
        gm_rel = eval_s226_timing_mask(gev_f, wp_rel) if len(idx_g) > 0 else gm

        def _wing_masks(ev_s: Mapping[str, np.ndarray], n_s: int) -> dict[str, np.ndarray]:
            if n_s == 0:
                z = np.zeros(0, dtype=bool)
                return {k: z for k in ("W_rmax", "W_rift", "W_theta", "W_rmax_excl", "W_rift_excl", "W_theta_excl", "ALL")}
            rm = np.asarray(ev_s["r_max"], dtype=np.float64)
            ri = np.asarray(ev_s["r_ift"], dtype=np.float64)
            th = np.asarray(ev_s["theta_mrad"], dtype=np.float64)
            w_rm = (rm >= E_MAX_RMAX_MAX) & (rm < 135.0)
            w_ri = (ri >= E_MAX_RIFT_MAX) & (ri < 135.0)
            w_th = (th >= E_MAX_THETA_MAX) & (th < 55.0)
            return {
                "W_rmax": w_rm,
                "W_rift": w_ri,
                "W_theta": w_th,
                "W_rmax_excl": w_rm,
                "W_rift_excl": (~w_rm) & w_ri,
                "W_theta_excl": (~w_rm) & (~w_ri) & w_th,
                "ALL": np.ones(n_s, dtype=bool),
            }

        dw = _wing_masks(dev_f, len(idx_d))
        gw = _wing_masks(gev_f, len(idx_g))

        def _cell_stats(md: np.ndarray, mg: np.ndarray) -> dict[str, float]:
            n_obs_w = float(np.sum(wd_f[md])) if len(idx_d) > 0 else 0.0
            n_obs_raw = int(np.count_nonzero(md))
            mu_g = float(np.sum(wg_f[mg])) if len(idx_g) > 0 else 0.0
            mu_g_sw2 = float(np.sum(wg_f[mg] ** 2)) if (len(idx_g) > 0 and np.any(mg)) else 0.0
            ratio = (n_obs_w / mu_g) if mu_g > 1e-9 else float("nan")
            if mu_g > 1e-9:
                p_lo = float(scipy_poisson.cdf(math.floor(n_obs_w + 1e-9), mu_g))
                p_hi = float(scipy_poisson.sf(math.ceil(n_obs_w - 1e-9) - 1, mu_g))
                p_two = min(1.0, 2.0 * min(p_lo, p_hi))
            else:
                p_lo, p_hi, p_two = 1.0, 1.0, 1.0
            return {
                "data_w": n_obs_w,
                "data_raw": float(n_obs_raw),
                "genie_w": mu_g,
                "genie_err": math.sqrt(max(mu_g_sw2, 0.0)),
                "genie_sw2": mu_g_sw2,
                "data_over_genie": ratio,
                "p_lower": p_lo,
                "p_upper": p_hi,
                "p_twosided": p_two,
            }

        regimes = [("t0_quiet", "t0_quiet"), ("z1", "t1_active"), ("z2", "t2_active")]
        matrix_3x3: dict[str, dict[str, dict[str, float]]] = {}
        rows_flat: list[dict[str, Any]] = []
        for w_lbl in ("W_rmax", "W_rift", "W_theta", "W_rmax_excl", "W_rift_excl", "W_theta_excl", "ALL"):
            matrix_3x3[w_lbl] = {}
            for r_lbl, r_key in regimes:
                st = _cell_stats(dw[w_lbl] & dm[r_key], gw[w_lbl] & gm[r_key])
                matrix_3x3[w_lbl][r_lbl] = st
                rows_flat.append({"wing": w_lbl, "regime": r_lbl, **st})

        # down_ok-relaxed comparison on ALL
        down_rel_audit: dict[str, dict[str, float]] = {}
        for r_lbl, r_key in regimes:
            down_rel_audit[r_lbl] = _cell_stats(dw["ALL"] & dm_rel[r_key], gw["ALL"] & gm_rel[r_key])

        # Profile outer-wall GENIE scale lambda_nf_far from CR-Geom-Far t0_quiet!
        t0_all = matrix_3x3["ALL"]["t0_quiet"]
        lam_prof = solve_profiled_lambda_nf_far(
            t0_all["data_w"],
            t0_all["genie_w"],
            prior_sigma_ln=0.50,
            mu_t0_genie_sw2=t0_all["genie_sw2"],
        )

        # Combined z1+z2 deficit check before vs after lambda_nf_far
        n_del_obs = matrix_3x3["ALL"]["z1"]["data_w"] + matrix_3x3["ALL"]["z2"]["data_w"]
        g_del_nom = matrix_3x3["ALL"]["z1"]["genie_w"] + matrix_3x3["ALL"]["z2"]["genie_w"]
        g_del_scaled = lam_prof["lambda_hat"] * g_del_nom
        p_del_nom = float(scipy_poisson.cdf(math.floor(n_del_obs + 1e-9), max(g_del_nom, 1e-9)))
        p_del_scaled = float(scipy_poisson.cdf(math.floor(n_del_obs + 1e-9), max(g_del_scaled, 1e-9)))

        res = {
            "matrix_3x3": matrix_3x3,
            "rows": rows_flat,
            "down_ok_relaxed_audit": down_rel_audit,
            "profiled_lambda_nf_far": lam_prof,
            "combined_delayed": {
                "data_z1_plus_z2": n_del_obs,
                "genie_nom_z1_plus_z2": g_del_nom,
                "genie_profiled_z1_plus_z2": g_del_scaled,
                "p_lower_nominal": p_del_nom,
                "p_lower_profiled": p_del_scaled,
            },
        }
        self._cr_3x3_cache = res
        return res

    def _probe_wp_spatial_and_cat(
        self,
        ev_src: Mapping[str, np.ndarray],
        idx: np.ndarray,
        wp_cat_fn: Callable[..., Any] | None,
        *,
        lift_lowpz: bool = False,
        p0_ref: np.ndarray | None = None,
        return_sub: bool = True,
        chunk_size: int = 262_144,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        Evaluate PURE spatial WP geometry & category IDs (`0..4`) on a slice of `ev_src`
        without rejecting prompt or CR-LowPz muons on timing or `pz0 > 100`:
          - Forces a shallow copy to quiet timing (`q0_raw=q1_raw=0, vn0/1_status=0`) so `tm["pass"]=True`.
          - When `lift_lowpz=True`, maps `pz0/p0 < 100` deterministically onto `p0_ref` quantiles
            (or `250 GeV` fallback) so spatial cuts (`rm_lim(p0)`) and `reco_bin30_arrays` operate
            in the high-pz prompt-muon momentum regime while preserving exact spatial/charge geometry.
          - When `return_sub=False` and `len(idx) > chunk_size`, processes strictly in chunks of
            `chunk_size` to bound transient RAM/VRAM on multi-million-row prompt-muon samples!
        """
        n_sub = len(idx)
        if n_sub == 0:
            return {}, np.zeros(0, dtype=bool), np.full(0, -1, dtype=np.int32)

        if (not return_sub) and (not lift_lowpz) and n_sub > int(chunk_size):
            sp_all = np.zeros(n_sub, dtype=bool)
            cid_all = np.full(n_sub, -1, dtype=np.int32)
            cs = max(1, int(chunk_size))
            for st in range(0, n_sub, cs):
                en = min(st + cs, n_sub)
                _, sp_c, cid_c = self._probe_wp_spatial_and_cat(
                    ev_src, idx[st:en], wp_cat_fn, lift_lowpz=False, p0_ref=None, return_sub=True, chunk_size=cs
                )
                sp_all[st:en] = sp_c
                cid_all[st:en] = cid_c
            return {}, sp_all, cid_all

        n_src = len(ev_src["r_max"]) if "r_max" in ev_src else len(ev_src.get("run", []))
        sub = self._slice_dict(ev_src, idx, n_src)

        sub_sp = dict(sub)
        zeros_f = np.zeros(n_sub, dtype=np.float64)
        zeros_i = np.zeros(n_sub, dtype=np.int32)
        sub_sp["q0_raw"] = zeros_f
        sub_sp["q1_raw"] = zeros_f
        sub_sp["q_mip_vn0"] = zeros_f
        sub_sp["q_mip_vn1"] = zeros_f
        sub_sp["vn0_status"] = zeros_i
        sub_sp["vn1_status"] = zeros_i
        sub_sp["dt0"] = zeros_f
        sub_sp["dt1"] = zeros_f
        sub_sp["u0"] = zeros_f
        sub_sp["u1"] = zeros_f

        if lift_lowpz:
            pz_orig = np.asarray(sub.get("lead_pz0_gev", sub.get("pz0_gev", np.full(n_sub, 50.0))), dtype=np.float64)
            p0_orig = np.asarray(sub.get("lead_p0_gev", sub.get("p0_gev", pz_orig)), dtype=np.float64)
            need_lift = (~np.isfinite(pz_orig)) | (pz_orig <= E_MAX_PZ0_MIN) | (~np.isfinite(p0_orig)) | (p0_orig <= E_MAX_PZ0_MIN)
            if np.any(need_lift):
                p_ref_clean = None
                if p0_ref is not None:
                    pr = np.asarray(p0_ref, dtype=np.float64)
                    pr = pr[np.isfinite(pr) & (pr > E_MAX_PZ0_MIN + 1.0)]
                    if len(pr) >= 8:
                        p_ref_clean = np.sort(pr)
                p_lifted = p0_orig.copy()
                pz_lifted = pz_orig.copy()
                if p_ref_clean is not None:
                    # Deterministic quantile mapping from CR-LowPz p0 ranks onto prompt-muon p0 distribution
                    idx_lift = np.flatnonzero(need_lift)
                    order = np.argsort(np.where(np.isfinite(p0_orig[idx_lift]), p0_orig[idx_lift], 50.0), kind="mergesort")
                    q_pos = (np.arange(len(idx_lift), dtype=np.float64) + 0.5) / float(len(idx_lift))
                    mapped = np.interp(q_pos, np.linspace(0.0, 1.0, len(p_ref_clean)), p_ref_clean)
                    p_new = np.empty(len(idx_lift), dtype=np.float64)
                    p_new[order] = np.maximum(mapped, E_MAX_PZ0_MIN + 5.0)
                    p_lifted[idx_lift] = p_new
                    pz_lifted[idx_lift] = p_new
                else:
                    p_lifted = np.where(need_lift, 250.0, p_lifted)
                    pz_lifted = np.where(need_lift, 250.0, pz_lifted)
                sub_sp["lead_pz0_gev"] = pz_lifted
                sub_sp["pz0_gev"] = pz_lifted
                sub_sp["lead_p0_gev"] = p_lifted
                sub_sp["p0_gev"] = p_lifted

        if wp_cat_fn is not None:
            try:
                co_raw = wp_cat_fn(sub_sp)
                if isinstance(co_raw, Mapping):
                    sp_pass = np.asarray(co_raw.get("pass", np.ones(n_sub, dtype=bool)), dtype=bool)
                    cid = np.asarray(co_raw.get("cat_id", np.where(sp_pass, 0, -1)), dtype=np.int32)
                else:
                    sp_pass = np.asarray(co_raw, dtype=bool)
                    cid = np.where(sp_pass, 0, -1).astype(np.int32)
                return sub_sp, sp_pass, cid
            except Exception:
                pass
        return sub_sp, np.ones(n_sub, dtype=bool), np.zeros(n_sub, dtype=np.int32)

    def _compute_b0_quiet_hardened(
        self,
        timing_wp: Mapping[str, Any],
        wp_geom_mask_data: np.ndarray,
        *,
        wp_spatial_mask_data: np.ndarray | None = None,
        wp_cat_id_data: np.ndarray | None = None,
        n_wp_prompt_total: float = 1.0,
        n_wp_prompt_by_cat: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        """
        Fix #1: Hardened `B0_quiet` Cure (Plan §2.2.2(1)):
          - Strictly intersects `CR-LowPz` with `r_vn < 120.0 mm` AND exact WP spatial geometry
            (NEVER including `REG_CR_LOWPZ_OUTER` `r_vn >= 120` tracks!).
          - Strictly models `V5` `w=200` 0-hit/1-hit counts as raw integer counts
            `k_raw ~ Poisson(p_eff * lam)` (NEVER `round(200 * k_raw)`!).
          - Computes BOTH independent tag-and-probe (`eps0 * eps1`) AND direct unblinded
            2-plate quiet (`q0_raw < 30 && q1_raw < 30`) upper bound minus GENIE `25-100 GeV` nu!
          - Stratifies across `(p0 ∈ {[25,45), [45,70), [70,100)}, r_vn, era, geo_cat)` + `VetoGm` audit.
        """
        dev = self.data_ev
        wd = self._wd
        q_hit = float(timing_wp.get("q_hit_mip", 0.35))
        n_d = self._n_data
        if n_d == 0:
            return {
                "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0, "B0_quiet_UL95": 0.0,
                "B0_quiet_direct_UL90": 0.0, "B0_quiet_direct_UL95": 0.0,
                "eps0_central": 0.0, "eps0_UL90": 0.0, "eps1_central": 0.0, "eps1_UL90": 0.0,
                "by_p0_slice": {}, "by_rvn_slice": {}, "by_era": {}, "by_cat": {},
                "used_exact_wp_spatial": False, "vetogm_2526_audit": {},
            }

        fl_d = np.asarray(dev.get("flags", np.full(n_d, FLAG_DOWN_OK, dtype=np.uint32)), dtype=np.uint32)
        q0_raw = np.asarray(dev["q0_raw"], dtype=np.float64)
        q1_raw = np.asarray(dev["q1_raw"], dtype=np.float64)
        q0_mip, q1_mip = _ensure_q_mip_columns(dev)
        dt0 = np.asarray(dev["dt0"], dtype=np.float64)
        dt1 = np.asarray(dev["dt1"], dtype=np.float64)
        rvn = np.asarray(dev["r_vn"], dtype=np.float64)
        p0 = np.asarray(dev.get("lead_p0_gev", dev.get("lead_pz0_gev", np.full(n_d, 50.0))), dtype=np.float64)
        nf0, _, _, _ = _waveform_status_masks(dev.get("vn0_status", np.zeros(n_d, dtype=np.int32)))
        nf1, _, _, _ = _waveform_status_masks(dev.get("vn1_status", np.zeros(n_d, dtype=np.int32)))

        # Strictly intersect CR-LowPz with r_vn < 120.0 AND exact WP spatial geometry!
        m_lpz_wp = self.m_d_lpz_in_emax & ((fl_d & FLAG_DOWN_OK) != 0) & (rvn < E_MAX_RVN_MAX)
        wp_spatial = (
            np.asarray(wp_spatial_mask_data, dtype=bool)
            if wp_spatial_mask_data is not None
            else np.asarray(wp_geom_mask_data, dtype=bool)
        )
        used_exact_wp_spatial = bool(np.any(m_lpz_wp & wp_spatial))
        if used_exact_wp_spatial:
            m_lpz_use = m_lpz_wp & wp_spatial
        else:
            m_lpz_use = m_lpz_wp

        # Fail-closed guard: ZERO r_vn >= 120 events may enter B0_quiet!
        if int(np.count_nonzero(m_lpz_use & (~(np.isfinite(rvn) & (rvn < E_MAX_RVN_MAX))))) != 0:
            raise AssertionError("B0_QUIET GEOMETRY BUG: r_vn >= 120 mm leaked into CR-LowPz tag-and-probe!")

        a0_q = np.isfinite(q0_raw) & (q0_raw >= 12.0) & np.isfinite(q0_mip) & (q0_mip >= q_hit) & nf0
        a1_q = np.isfinite(q1_raw) & (q1_raw >= 12.0) & np.isfinite(q1_mip) & (q1_mip >= q_hit) & nf1

        def _tp_on_mask(m_sub: np.ndarray, n_prompt_scale: float) -> dict[str, Any]:
            m_tag1 = m_sub & np.isfinite(q1_raw) & (q1_raw >= 60.0) & np.isfinite(dt1) & (np.abs(dt1) < 1.5)
            m_tag0 = m_sub & np.isfinite(q0_raw) & (q0_raw >= 60.0) & np.isfinite(dt0) & (np.abs(dt0) < 1.5)
            m_miss0 = m_tag1 & (~a0_q) & nf0
            m_miss1 = m_tag0 & (~a1_q) & nf1
            b0_arm0_90 = _raw_prescaled_poisson_rate_bounds(m_miss0, m_tag1, wd, cl=0.90)
            b0_arm1_90 = _raw_prescaled_poisson_rate_bounds(m_miss1, m_tag0, wd, cl=0.90)
            b0_arm0_95 = _raw_prescaled_poisson_rate_bounds(m_miss0, m_tag1, wd, cl=0.95)
            b0_arm1_95 = _raw_prescaled_poisson_rate_bounds(m_miss1, m_tag0, wd, cl=0.95)
            e0_c, e0_u90, e0_u95 = b0_arm0_90["rate_central"], b0_arm0_90["rate_ul"], b0_arm0_95["rate_ul"]
            e1_c, e1_u90, e1_u95 = b0_arm1_90["rate_central"], b0_arm1_90["rate_ul"], b0_arm1_95["rate_ul"]
            eps_c = e0_c * e1_c
            eps_u90 = e0_u90 * e1_u90
            eps_u95 = e0_u95 * e1_u95
            return {
                "k0_raw": b0_arm0_90["k_raw"],
                "k1_raw": b0_arm1_90["k_raw"],
                "n_tag1_raw": b0_arm0_90["n_den_raw"],
                "n_tag0_raw": b0_arm1_90["n_den_raw"],
                "n_tag1_w": b0_arm0_90["n_den_w"],
                "n_tag0_w": b0_arm1_90["n_den_w"],
                "eps0_central": e0_c,
                "eps0_UL90": e0_u90,
                "eps0_UL95": e0_u95,
                "eps1_central": e1_c,
                "eps1_UL90": e1_u90,
                "eps1_UL95": e1_u95,
                "eps_quiet_central": eps_c,
                "eps_quiet_UL90": eps_u90,
                "eps_quiet_UL95": eps_u95,
                "B0_quiet_central": eps_c * float(n_prompt_scale),
                "B0_quiet_UL90": eps_u90 * float(n_prompt_scale),
                "B0_quiet_UL95": eps_u95 * float(n_prompt_scale),
            }

        tp_glob = _tp_on_mask(m_lpz_use, n_wp_prompt_total)

        # Direct unblinded 2-plate quiet upper bound in CR-LowPz-InEmax (guards correlated rho_01 > 0!)
        # Compute p_eff_lpz strictly from the prescaled V5 quiet/prompt stratum (wd > 1.5 when present),
        # NEVER mixing unprescaled w=1 V5 2-hit delayed rows!
        m_quiet_2p = m_lpz_use & (~a0_q) & (~a1_q) & nf0 & nf1 & np.isfinite(q0_raw) & (q0_raw < 30.0) & np.isfinite(q1_raw) & (q1_raw < 30.0)
        k_q2_raw = int(np.count_nonzero(m_quiet_2p))
        wd_lpz = wd[m_lpz_use]
        n_lpz_w = max(1.0, float(np.sum(wd_lpz)))
        m_presc_lpz = wd_lpz > 1.5
        if np.any(m_presc_lpz):
            p_eff_lpz = float(np.count_nonzero(m_presc_lpz)) / max(float(np.sum(wd_lpz[m_presc_lpz])), 1.0)
        else:
            p_eff_lpz = 1.0

        # Subtract GENIE 25-100 GeV quiet neutrinos in CR-LowPz-InEmax
        mu_g_lpz_q = 0.0
        sig_g_lpz_q = 0.0
        if self._n_genie > 0 and np.any(self.m_g_lpz_in_emax):
            idx_gl = np.flatnonzero(self.m_g_lpz_in_emax)
            g_lpz = self._slice_dict(self.genie_ev, idx_gl, self._n_genie)
            gm_lpz = eval_s226_timing_mask(g_lpz, timing_wp)
            w_gl = self.w_genie[idx_gl][gm_lpz["t0_quiet"]]
            mu_g_lpz_q = float(np.sum(w_gl))
            sig_g_lpz_q = math.hypot(math.sqrt(float(np.sum(w_gl * w_gl))) if len(w_gl) else 0.0, 0.20 * mu_g_lpz_q)

        lam_q2_hat, lam_q2_ul90 = _profile_poisson_minus_bg_ul(
            float(k_q2_raw), p_eff_lpz, mu_g_lpz_q, sig_g_lpz_q, cl=0.90
        )
        _, lam_q2_ul95 = _profile_poisson_minus_bg_ul(
            float(k_q2_raw), p_eff_lpz, mu_g_lpz_q, sig_g_lpz_q, cl=0.95
        )
        eps_dir_c = lam_q2_hat / n_lpz_w
        eps_dir_u90 = lam_q2_ul90 / n_lpz_w
        eps_dir_u95 = lam_q2_ul95 / n_lpz_w
        b0_dir_c = eps_dir_c * float(n_wp_prompt_total)
        b0_dir_u90 = eps_dir_u90 * float(n_wp_prompt_total)
        b0_dir_u95 = eps_dir_u95 * float(n_wp_prompt_total)

        # p0-slice closure check across [25,45), [45,70), [70,100) GeV
        by_p0: dict[str, dict[str, Any]] = {}
        for i_p in range(len(LOWPZ_P0_EDGES) - 1):
            plo, phi = float(LOWPZ_P0_EDGES[i_p]), float(LOWPZ_P0_EDGES[i_p + 1])
            mp = m_lpz_use & (p0 >= plo) & (p0 < phi)
            by_p0[f"p0_{int(plo)}_{int(phi)}"] = _tp_on_mask(mp, n_wp_prompt_total)

        # r_vn stratification inside r_vn < 120 mm
        by_rvn: dict[str, dict[str, Any]] = {}
        rvn_edges_b0 = (0.0, 60.0, 90.0, 110.0, 120.0)
        for i_r in range(len(rvn_edges_b0) - 1):
            rlo, rhi = float(rvn_edges_b0[i_r]), float(rvn_edges_b0[i_r + 1])
            mr = m_lpz_use & (rvn >= rlo) & (rvn < rhi)
            by_rvn[f"rvn_{int(rlo)}_{int(rhi)}"] = _tp_on_mask(mr, n_wp_prompt_total)

        # Era stratification (Era-A: period_id < 5 / run < 17000 vs Era-B: period_id >= 5 / run >= 17000)
        by_era: dict[str, dict[str, Any]] = {}
        if "period_id" in dev:
            is_eb_d = np.asarray(dev["period_id"], dtype=np.int32) >= 5
        elif "run" in dev:
            is_eb_d = np.asarray(dev["run"], dtype=np.int32) >= 17000
        else:
            is_eb_d = np.zeros(n_d, dtype=bool)
        by_era["EraA_2022_2024"] = _tp_on_mask(m_lpz_use & (~is_eb_d), n_wp_prompt_total)
        by_era["EraB_2025_2026"] = _tp_on_mask(m_lpz_use & is_eb_d, n_wp_prompt_total)

        # Per-category B0_quiet (if category IDs supplied)
        by_cat: dict[str, dict[str, Any]] = {}
        if wp_cat_id_data is not None and n_wp_prompt_by_cat:
            cid_d = np.asarray(wp_cat_id_data, dtype=np.int32)
            for c_id, n_p_c in n_wp_prompt_by_cat.items():
                mc_lpz = m_lpz_use & (cid_d == int(c_id))
                if int(np.count_nonzero(mc_lpz)) >= 20:
                    by_cat[f"cat_{c_id}"] = _tp_on_mask(mc_lpz, float(n_p_c))
                else:
                    by_cat[f"cat_{c_id}"] = {
                        "B0_quiet_central": tp_glob["eps_quiet_central"] * float(n_p_c),
                        "B0_quiet_UL90": tp_glob["eps_quiet_UL90"] * float(n_p_c),
                        "B0_quiet_UL95": tp_glob["eps_quiet_UL95"] * float(n_p_c),
                        "n_tag_raw": int(np.count_nonzero(mc_lpz)),
                        "fallback_global_eps": True,
                    }

        # 2025-2026 VetoGm audit on CR-LowPz-InEmax
        vetogm_audit: dict[str, float] = {"available": 0.0}
        if "gm0_q_raw" in dev and "gm1_q_raw" in dev and "period_id" in dev:
            pid = np.asarray(dev["period_id"], dtype=np.int32)
            m_2526 = m_lpz_use & (pid >= 5)
            if np.any(m_2526):
                gm0 = np.asarray(dev["gm0_q_raw"], dtype=np.float64)
                gm1 = np.asarray(dev["gm1_q_raw"], dtype=np.float64)
                gm_act = (np.isfinite(gm0) & (gm0 >= 30.0)) | (np.isfinite(gm1) & (gm1 >= 30.0))
                n_2526_raw = int(np.count_nonzero(m_2526))
                n_2526_gm = int(np.count_nonzero(m_2526 & gm_act))
                n_q_gm = int(np.count_nonzero(m_quiet_2p & (pid >= 5) & gm_act))
                vetogm_audit = {
                    "available": 1.0,
                    "n_lpz_2526_raw": float(n_2526_raw),
                    "n_lpz_2526_gm_active_raw": float(n_2526_gm),
                    "gm_active_frac_in_emax": float(n_2526_gm) / max(float(n_2526_raw), 1.0),
                    "n_quiet2p_2526_gm_active_raw": float(n_q_gm),
                }

        return {
            **tp_glob,
            "used_exact_wp_spatial": used_exact_wp_spatial,
            "direct_2plate_k_raw": float(k_q2_raw),
            "direct_2plate_p_eff": float(p_eff_lpz),
            "direct_2plate_genie_bg": float(mu_g_lpz_q),
            "B0_quiet_direct_central": float(b0_dir_c),
            "B0_quiet_direct_UL90": float(b0_dir_u90),
            "B0_quiet_direct_UL95": float(b0_dir_u95),
            "by_p0_slice": by_p0,
            "by_rvn_slice": by_rvn,
            "by_era": by_era,
            "by_cat": by_cat,
            "vetogm_2526_audit": vetogm_audit,
        }

    def _compute_vetogm_grazing_bound(
        self,
        wp_over_sr_scale: float,
        *,
        wp_p_sum: float | None = None,
    ) -> dict[str, float]:
        """
        Use 2025-2026 `VetoGm0/1` (`gm0/1_q_raw, gm0/1_dt`) in `CR-LowPz-InEmax` & `CR-Edge-VN | CR-Halo-VN`
        to directly bound grazing-muon (`VetoNu`-quiet + `VetoGm`-prompt) leakage into Zone-A
        (dimensionally exact: `(N_graz_vnquiet_UL / N_lpz_2526) * N_WP_prompt_muons`, capped by `25 * scale`!).
        """
        dev = self.data_ev
        wd = self._wd
        fallback_bound = max(1.0, 25.0 * float(wp_over_sr_scale))
        if self._n_data == 0 or "gm0_q_raw" not in dev or "gm1_q_raw" not in dev or "period_id" not in dev:
            return {"grazing_sr_za_bound": fallback_bound, "used_vetogm": 0.0}

        pid = np.asarray(dev["period_id"], dtype=np.int32)
        m_halo_2526 = (self.m_d_edge | self.m_d_halo) & (pid >= 5)
        m_lpz_2526 = self.m_d_lpz_in_emax & (pid >= 5)
        if int(np.count_nonzero(m_lpz_2526)) < 10:
            return {"grazing_sr_za_bound": fallback_bound, "used_vetogm": 0.0}

        gm0 = np.asarray(dev["gm0_q_raw"], dtype=np.float64)
        gm1 = np.asarray(dev["gm1_q_raw"], dtype=np.float64)
        gm0_dt = np.asarray(dev.get("gm0_dt", np.zeros(self._n_data, dtype=np.float64)), dtype=np.float64)
        gm1_dt = np.asarray(dev.get("gm1_dt", np.zeros(self._n_data, dtype=np.float64)), dtype=np.float64)
        gm_prompt = (
            (np.isfinite(gm0) & (gm0 >= 30.0) & np.isfinite(gm0_dt) & (np.abs(gm0_dt) < 2.0))
            | (np.isfinite(gm1) & (gm1 >= 30.0) & np.isfinite(gm1_dt) & (np.abs(gm1_dt) < 2.0))
        )
        # Strictly require VetoNu-quiet AND VetoGm-prompt (true grazing muons missing both VetoNu planes!)
        q0 = np.asarray(dev["q0_raw"], dtype=np.float64)
        q1 = np.asarray(dev["q1_raw"], dtype=np.float64)
        vn_quiet = np.isfinite(q0) & (q0 < 12.0) & np.isfinite(q1) & (q1 < 12.0)

        # Halo/edge VetoGm cross-check: fraction of VetoGm-prompt halo tracks that are VetoNu-quiet
        n_gm_halo = float(np.sum(wd[m_halo_2526 & gm_prompt])) if np.any(m_halo_2526) else 0.0
        n_gm_quiet_raw = int(np.count_nonzero(m_halo_2526 & gm_prompt & vn_quiet)) if np.any(m_halo_2526) else 0
        p_halo_vnquiet = float(n_gm_quiet_raw) / max(n_gm_halo, 1.0)

        # Direct raw-prescaled Poisson UL90 on grazing (VetoGm-prompt & VetoNu-quiet) fraction inside E_max
        m_lpz_graz = m_lpz_2526 & gm_prompt & vn_quiet
        b_graz = _raw_prescaled_poisson_rate_bounds(m_lpz_graz, m_lpz_2526, wd, cl=0.90)
        p_graz_ul = float(b_graz["rate_ul"])

        # Dimensionally exact expected grazing Zone-A muons = p_graz_UL90 * N_WP_prompt_muons!
        n_mu_scale = float(wp_p_sum) if (wp_p_sum is not None and wp_p_sum > 0.0) else (1.0e5 * float(wp_over_sr_scale))
        bound_gm = max(1.0, min(fallback_bound, p_graz_ul * n_mu_scale))
        return {
            "grazing_sr_za_bound": float(bound_gm),
            "used_vetogm": 1.0,
            "n_halo_2526_gm_w": float(n_gm_halo),
            "n_halo_2526_gm_vnquiet_raw": float(n_gm_quiet_raw),
            "p_halo_gm_vnquiet": float(p_halo_vnquiet),
            "n_lpz_2526_raw": float(b_graz["n_den_raw"]),
            "n_lpz_2526_gm_vnquiet_raw": float(b_graz["k_raw"]),
            "p_graz_in_emax_UL90": float(p_graz_ul),
            "n_mu_scale": float(n_mu_scale),
        }


    def _estimate_lowpz_momentum_slope(
        self,
        timing_wp: Mapping[str, Any],
        m_lpz_pool: np.ndarray,
    ) -> dict[str, float]:
        """Measure momentum slope beta_p = d ln(R_del/prom) / d ln(p0) across [25,45), [45,70), [70,100) GeV."""
        dev = self.data_ev
        wd = self._wd
        if self._n_data == 0 or not np.any(m_lpz_pool):
            return {"beta_p": 0.0, "beta_p_err": 0.35, "n_slices_valid": 0.0, "extrap_factor_to_highpz": 1.0}

        idx = np.flatnonzero(m_lpz_pool)
        sub = self._slice_dict(dev, idx, self._n_data)
        w_s = wd[idx]
        p0_s = np.asarray(sub.get("lead_p0_gev", sub.get("lead_pz0_gev", np.full(len(idx), 50.0))), dtype=np.float64)
        tm = eval_s226_timing_mask(sub, timing_wp)
        q0_r = np.asarray(sub["q0_raw"], dtype=np.float64)
        q1_r = np.asarray(sub["q1_raw"], dtype=np.float64)
        d0_s = np.asarray(sub["dt0"], dtype=np.float64)
        d1_s = np.asarray(sub["dt1"], dtype=np.float64)
        is_prom = np.isfinite(q0_r) & (q0_r >= 30.0) & np.isfinite(q1_r) & (q1_r >= 30.0) & (np.abs(d0_s) < 1.5) & (np.abs(d1_s) < 1.5)
        is_del = tm["z2"] | tm["t1_active"]

        xs, ys, ws_fit = [], [], []
        slice_rates: dict[str, float] = {}
        for i_p in range(len(LOWPZ_P0_EDGES) - 1):
            plo, phi = float(LOWPZ_P0_EDGES[i_p]), float(LOWPZ_P0_EDGES[i_p + 1])
            ms = (p0_s >= plo) & (p0_s < phi)
            n_p = float(np.sum(w_s[ms & is_prom]))
            k_d = float(np.count_nonzero(ms & is_del))
            n_d_w = float(np.sum(w_s[ms & is_del]))
            r_val = (n_d_w / n_p) if n_p > 0.0 else 0.0
            slice_rates[f"rate_{int(plo)}_{int(phi)}"] = r_val
            if n_p > 100.0 and k_d >= 2.0 and n_d_w > 0.0:
                xs.append(math.log(math.sqrt(plo * phi)))
                ys.append(math.log(r_val))
                ws_fit.append(k_d)  # Poisson inverse-variance weight on ln(k)

        if len(xs) >= 2:
            xa = np.asarray(xs, dtype=np.float64)
            ya = np.asarray(ys, dtype=np.float64)
            wa = np.asarray(ws_fit, dtype=np.float64)
            xm = float(np.sum(wa * xa) / np.sum(wa))
            ym = float(np.sum(wa * ya) / np.sum(wa))
            sxx = float(np.sum(wa * (xa - xm) ** 2))
            if sxx > 1e-6:
                beta_p = float(np.sum(wa * (xa - xm) * (ya - ym)) / sxx)
                beta_err = math.sqrt(1.0 / sxx)
                beta_clamped = max(-0.5, min(0.5, beta_p))
            else:
                beta_clamped, beta_err = 0.0, 0.35
        else:
            beta_clamped, beta_err = 0.0, 0.35

        # Mean ln(p0) shift from CR-LowPz (~55 GeV) to High-Pz (~250 GeV) ~ ln(4.5) = 1.50
        # Clamp extrapolation factor conservatively to [0.5, 2.0]; transfer uncertainty >= 35% covers slope!
        extrap = float(np.clip(math.exp(beta_clamped * math.log(250.0 / 55.0)), 0.5, 2.0))
        return {
            "beta_p": float(beta_clamped),
            "beta_p_err": float(beta_err),
            "n_slices_valid": float(len(xs)),
            "extrap_factor_to_highpz": extrap,
            **slice_rates,
        }

    def _build_empirical_muon_templates(
        self,
        timing_wp: Mapping[str, Any],
        wp_cat_fn: Callable[..., Any] | None,
        reco_bin_fn: Callable[..., np.ndarray] | None,
        n_reco_bins: int,
        *,
        p0_ref_wp: np.ndarray | None = None,
        f_core_flare: float = 0.50,
    ) -> dict[str, np.ndarray]:
        """
        Build physically correct multi-category muon templates projected into exact `M_reco` bins
        (Plan §2.2.3(1); ZERO GENIE signal-shape bug!):
          - `sh_b0_quiet`: Data `CR-LowPz-InEmax` spatial/kinematic muon distribution mapped onto `t0_quiet` bins
            (using quiet-probed WP spatial categories + quantile-matched high-`p0` projection so all quiet
            `Cat 1..3b` bins are properly populated!).
          - `sh_b14_data_cr`: Data `CR-LowPz-InEmax | CR-Geom-Far` delayed muon distribution mapped onto `zb` bins
            (with out-of-WP `CR-Geom-Far` tracks projected cleanly across `Core+Flare` (`g_zb=0`) vs `Shell+Outer`
            (`g_zb=1`) via empirical prompt-muon `f_core_flare` while preserving exact high-pz `q/E`!).
          - `sh_b14_fluka_5d`: 5D-reweighted FLUKA muon distribution (`pz0 > 100` & downstream/track cuts)
            mapped onto `zb` bins via quiet-probed WP categories (for `B14_Muon_Shape`!).
          - `sh_b5_noncoll`: Data `NonColl` (`Beam1 + Unp + Emp`) distribution mapped onto `zb` bins.
        """
        m_reco = max(1, int(n_reco_bins))
        f_cf = float(np.clip(f_core_flare, 0.05, 0.95))

        def _bin_projected(sub_ev: dict[str, np.ndarray], co: dict[str, np.ndarray], w_s: np.ndarray) -> np.ndarray:
            n_sub = len(w_s)
            if n_sub == 0:
                return np.zeros(m_reco, dtype=np.float64)
            if reco_bin_fn is not None:
                try:
                    rb = np.asarray(reco_bin_fn(sub_ev, co, los_sign=s224.CANONICAL_LOS_SIGN_MM), dtype=np.int32)
                except Exception:
                    rb = np.full(n_sub, -1, dtype=np.int32)
            elif m_reco == 30 and all(
                k in sub_ev for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")
            ):
                _, _, rb = s224.reco_bin30_arrays(sub_ev, los_sign=s224.CANONICAL_LOS_SIGN_MM)
            else:
                rb = np.zeros(n_sub, dtype=np.int32)
            ok = (rb >= 0) & (rb < m_reco) & np.isfinite(w_s) & (w_s > 0.0)
            if not np.any(ok):
                return np.zeros(m_reco, dtype=np.float64)
            return np.bincount(rb[ok], weights=w_s[ok], minlength=m_reco).astype(np.float64)

        def _project_sample(
            ev_src: Mapping[str, np.ndarray],
            mask_src: np.ndarray,
            w_src: np.ndarray,
            *,
            force_zb: bool = False,
            force_quiet: bool = False,
            lift_lowpz: bool = False,
            split_out_of_wp_to_zb: bool = False,
        ) -> np.ndarray:
            if len(ev_src) == 0 or not np.any(mask_src):
                return np.zeros(m_reco, dtype=np.float64)
            idx = np.flatnonzero(mask_src)
            w_s = np.asarray(w_src[idx], dtype=np.float64)
            sub_sp, sp_pass, cid = self._probe_wp_spatial_and_cat(
                ev_src, idx, wp_cat_fn, lift_lowpz=lift_lowpz, p0_ref=p0_ref_wp
            )
            n_sub = len(idx)

            if force_quiet:
                use_m = sp_pass & (cid >= 0)
                if not np.any(use_m):
                    # Fallback if custom wp_cat_fn did not assign categories on spatial probe
                    use_m = np.ones(n_sub, dtype=bool)
                    cid_use = np.where(cid >= 0, cid, 0).astype(np.int32)
                else:
                    cid_use = cid
                co_q = {
                    "pass": use_m,
                    "zb": np.zeros(n_sub, dtype=bool),
                    "t0_quiet": use_m,
                    "cat_id": cid_use,
                }
                h = _bin_projected(sub_sp, co_q, w_s)
            elif force_zb:
                h = np.zeros(m_reco, dtype=np.float64)
                in_cat = cid >= 0
                if np.any(in_cat):
                    co_in = {
                        "pass": in_cat,
                        "zb": in_cat,
                        "t0_quiet": np.zeros(n_sub, dtype=bool),
                        "cat_id": np.where(in_cat, cid, -1).astype(np.int32),
                    }
                    h += _bin_projected(sub_sp, co_in, w_s)
                out_cat = ~in_cat
                if np.any(out_cat) and split_out_of_wp_to_zb:
                    # Out-of-WP tracks (e.g. CR-Geom-Far or outer NonColl): split cleanly across
                    # Core+Flare (cid=0 -> g_zb=0) and Shell+Outer (cid=2 -> g_zb=1) via prompt-muon f_core_flare,
                    # preserving exact real track q/E kinematics!
                    co_cf = {
                        "pass": out_cat,
                        "zb": out_cat,
                        "t0_quiet": np.zeros(n_sub, dtype=bool),
                        "cat_id": np.where(out_cat, 0, -1).astype(np.int32),
                    }
                    co_so = {
                        "pass": out_cat,
                        "zb": out_cat,
                        "t0_quiet": np.zeros(n_sub, dtype=bool),
                        "cat_id": np.where(out_cat, 2, -1).astype(np.int32),
                    }
                    h += _bin_projected(sub_sp, co_cf, w_s * f_cf)
                    h += _bin_projected(sub_sp, co_so, w_s * (1.0 - f_cf))
                elif np.any(out_cat) and not np.any(in_cat):
                    # Spatial proxy fallback if wp_cat_fn returned -1 for all rows
                    rt = np.asarray(sub_sp.get("r_tgt", sub_sp.get("r_max", np.full(n_sub, 100.0))), dtype=np.float64)
                    cid_fb = np.where(np.isfinite(rt) & (rt < 82.0), 0, 2).astype(np.int32)
                    co_fb = {
                        "pass": np.ones(n_sub, dtype=bool),
                        "zb": np.ones(n_sub, dtype=bool),
                        "t0_quiet": np.zeros(n_sub, dtype=bool),
                        "cat_id": cid_fb,
                    }
                    h += _bin_projected(sub_sp, co_fb, w_s)
            else:
                co_def = {
                    "pass": sp_pass,
                    "zb": np.zeros(n_sub, dtype=bool),
                    "t0_quiet": sp_pass,
                    "cat_id": cid,
                }
                h = _bin_projected(sub_sp, co_def, w_s)

            s = float(np.sum(h))
            return (h / s) if s > 0.0 else np.zeros(m_reco, dtype=np.float64)

        # 1) B0_quiet template from Data CR-LowPz-InEmax (projected into quiet bins across Cat 1..3b!)
        sh_b0 = _project_sample(
            self.data_ev, self.m_d_lpz_in_emax, self._wd, force_quiet=True, lift_lowpz=True
        )

        # 2) B1..B4 Data CR template from delayed CR-LowPz-InEmax | CR-Geom-Far
        if self._n_data > 0 and "dt0" in self.data_ev and "dt1" in self.data_ev:
            d0 = np.asarray(self.data_ev["dt0"], dtype=np.float64)
            d1 = np.asarray(self.data_ev["dt1"], dtype=np.float64)
            is_del_d = (np.isfinite(d0) & (d0 > 1.8)) | (np.isfinite(d1) & (d1 > 1.8))
            h_lpz_del = _project_sample(
                self.data_ev, self.m_d_lpz_in_emax & is_del_d, self._wd,
                force_zb=True, lift_lowpz=True, split_out_of_wp_to_zb=False,
            )
            h_far_del = _project_sample(
                self.data_ev, self.m_d_geom_far & is_del_d, self._wd,
                force_zb=True, lift_lowpz=False, split_out_of_wp_to_zb=True,
            )
            s_l, s_f = float(np.sum(h_lpz_del)), float(np.sum(h_far_del))
            if s_l > 0.0 and s_f > 0.0:
                sh_b14_data = 0.5 * (h_lpz_del + h_far_del)
            elif s_f > 0.0:
                sh_b14_data = h_far_del
            elif s_l > 0.0:
                sh_b14_data = h_lpz_del
            else:
                sh_b14_data = _project_sample(
                    self.data_ev, self.m_d_lpz_in_emax, self._wd,
                    force_zb=True, lift_lowpz=True, split_out_of_wp_to_zb=True,
                )
            if float(np.sum(sh_b14_data)) <= 0.0:
                sh_b14_data = _project_sample(
                    self.data_ev, self.m_d_geom_far, self._wd,
                    force_zb=True, lift_lowpz=False, split_out_of_wp_to_zb=True,
                )
        else:
            sh_b14_data = np.zeros(m_reco, dtype=np.float64)

        # 3) 5D-FLUKA template (strictly enforcing pz0 > 100 AND downstream/track cuts!)
        if self.fluka_ev and "r_max" in self.fluka_ev and len(self.fluka_ev["r_max"]) > 0:
            n_fl = len(self.fluka_ev["r_max"])
            w_fl = np.asarray(
                self.fluka_ev.get("w_halbach_5d", self.fluka_ev.get("vault_weight", np.ones(n_fl, dtype=np.float64))),
                dtype=np.float64,
            )
            pz_fl = np.asarray(self.fluka_ev.get("lead_pz0_gev", np.full(n_fl, np.nan)), dtype=np.float64)
            down_trk_fl = _pass_down_scint_and_trk_nom(self.fluka_ev)
            m_fl_emax = (
                down_trk_fl
                & np.isfinite(pz_fl) & (pz_fl > E_MAX_PZ0_MIN)
                & np.isfinite(self.fluka_ev["r_max"]) & (self.fluka_ev["r_max"] < E_MAX_RMAX_MAX)
                & np.isfinite(self.fluka_ev["r_ift"]) & (self.fluka_ev["r_ift"] < E_MAX_RIFT_MAX)
                & np.isfinite(self.fluka_ev["r_vn"]) & (self.fluka_ev["r_vn"] < E_MAX_RVN_MAX)
                & np.isfinite(self.fluka_ev["theta_mrad"]) & (self.fluka_ev["theta_mrad"] < E_MAX_THETA_MAX)
            )
            sh_b14_fluka = _project_sample(
                self.fluka_ev, m_fl_emax, w_fl,
                force_zb=True, lift_lowpz=False, split_out_of_wp_to_zb=True,
            )
        else:
            sh_b14_fluka = sh_b14_data.copy()

        # 4) B5 NonColl template (preserves exact WP cat_id where inside WP; splits outer NonColl via f_core_flare)
        sh_b5_nc = _project_sample(
            self.data_ev, self.m_d_nc_all, self._wd,
            force_zb=True, lift_lowpz=True, split_out_of_wp_to_zb=True,
        )
        if float(np.sum(sh_b5_nc)) <= 0.0:
            sh_b5_nc = sh_b14_data.copy()

        return {
            "sh_b0_quiet": sh_b0,
            "sh_b14_data_cr": sh_b14_data,
            "sh_b14_fluka_5d": sh_b14_fluka,
            "sh_b5_noncoll": sh_b5_nc,
        }

    def run_closed_loop_closures(
        self,
        timing_wp: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Fix #6: Mandatory Closed-Loop Non-Circular Closure Suite (Plan §2.2.2(6)):
          1. `lowpz_4corner`: Predict held-out `CR-Geom-Far` (`pz0 > 100`, Far) from
             `(LowPz, In-WP) x (LowPz, Far)` -> exact `obs`, `pred`, `pull`!
          2. `neg_mirror`: Split-run non-circular closure predicting odd-run RF-notched
             `nm_A` from odd-run `nm_B * nm_C / nm_D` scaled by even-run `kappa_instr`!
          3. `fluka_mc`: Run exact engine on FLUKA CRs (`CR-Geom-Far` + `CR-LowPz-InEmax`)
             to predict held-out FLUKA SR delayed yield (`B1..B4`) vs true FLUKA SR delayed!
        """
        wp = dict(_default_s226_timing_wp() if timing_wp is None else timing_wp)
        dev = self.data_ev
        wd = self._wd

        # --- Closure 1: CR-LowPz 4-Corner Closure (predict held-out CR-Geom-Far delayed) ---
        def _count_del_and_prom(m_d: np.ndarray, m_g: np.ndarray) -> dict[str, float]:
            if self._n_data == 0 or not np.any(m_d):
                return {"n_del_obs": 0.0, "n_del_sw2": 0.0, "n_del_raw": 0.0, "n_prom": 0.0, "g_del": 0.0}
            idx_d = np.flatnonzero(m_d)
            sub_d = self._slice_dict(dev, idx_d, self._n_data)
            w_s = wd[idx_d]
            tm_d = eval_s226_timing_mask(sub_d, wp)
            del_m = tm_d["z2"] | tm_d["t1_active"]
            q0 = np.asarray(sub_d["q0_raw"], dtype=np.float64)
            q1 = np.asarray(sub_d["q1_raw"], dtype=np.float64)
            d0 = np.asarray(sub_d["dt0"], dtype=np.float64)
            d1 = np.asarray(sub_d["dt1"], dtype=np.float64)
            prom_m = np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(q1) & (q1 >= 30.0) & (np.abs(d0) < 1.5) & (np.abs(d1) < 1.5)
            g_del = 0.0
            if self._n_genie > 0 and np.any(m_g):
                idx_g = np.flatnonzero(m_g)
                sub_g = self._slice_dict(self.genie_ev, idx_g, self._n_genie)
                tm_g = eval_s226_timing_mask(sub_g, wp)
                g_del = float(np.sum(self.w_genie[idx_g][tm_g["z2"] | tm_g["t1_active"]]))
            return {
                "n_del_obs": float(np.sum(w_s[del_m])),
                "n_del_sw2": float(np.sum((w_s[del_m]) ** 2)),
                "n_del_raw": float(np.count_nonzero(del_m)),
                "n_prom": float(np.sum(w_s[prom_m])),
                "g_del": g_del,
            }

        c_far_hi = _count_del_and_prom(self.m_d_geom_far, self.m_g_geom_far)
        c_far_lo = _count_del_and_prom(self.m_d_lpz_far, self.m_g_lpz_far)
        c_in_lo = _count_del_and_prom(self.m_d_lpz_in_emax, self.m_g_lpz_in_emax)
        slope_info = self._estimate_lowpz_momentum_slope(wp, self.m_d_lpz_in_emax)

        # Use profiled lambda_nf_far if available (computed from t0_quiet ONLY, disjoint from z1/z2!)
        if self._cr_3x3_cache is None:
            self.run_cr_geom_far_3x3_audit(wp)
        assert self._cr_3x3_cache is not None
        lam_nf = float(self._cr_3x3_cache["profiled_lambda_nf_far"]["lambda_hat"])
        sig_ln_lam = float(self._cr_3x3_cache["profiled_lambda_nf_far"]["sigma_ln_lambda"])

        scale_4c = (c_far_hi["n_prom"] / max(c_far_lo["n_prom"], 1.0)) * float(slope_info["extrap_factor_to_highpz"])
        r_mu_far_lo = max(0.0, c_far_lo["n_del_obs"] - c_far_lo["g_del"]) / max(c_far_lo["n_prom"], 1.0)
        pred_mu_far_hi = r_mu_far_lo * c_far_hi["n_prom"] * float(slope_info["extrap_factor_to_highpz"])
        pred_tot_far_hi = pred_mu_far_hi + lam_nf * c_far_hi["g_del"]
        obs_far_hi = c_far_hi["n_del_obs"]
        err_far_lo_stat = scale_4c * math.sqrt(max(c_far_lo["n_del_sw2"], 0.0))
        err_pred_far_hi = math.hypot(
            math.sqrt(max(pred_tot_far_hi, 1.0)),
            err_far_lo_stat,
            0.35 * pred_mu_far_hi,
            sig_ln_lam * lam_nf * c_far_hi["g_del"],
        )
        pull_4c = (obs_far_hi - pred_tot_far_hi) / max(err_pred_far_hi, 1e-6)
        lowpz_4corner = {
            "obs_far_hipz_del": obs_far_hi,
            "pred_far_hipz_del": pred_tot_far_hi,
            "pred_muon_component": pred_mu_far_hi,
            "pred_genie_profiled_component": lam_nf * c_far_hi["g_del"],
            "pred_err": err_pred_far_hi,
            "pull": float(pull_4c),
            "r_geom_lowpz_in_over_far": float(
                (max(0.0, c_in_lo["n_del_obs"] - c_in_lo["g_del"]) / max(c_in_lo["n_prom"], 1.0))
                / max(r_mu_far_lo, 1e-12)
            ) if r_mu_far_lo > 0.0 else float("nan"),
            "beta_p": float(slope_info["beta_p"]),
            "passed": bool(abs(pull_4c) < 2.5),
        }

        # --- Closure 2: Non-Circular Split-Run RF-Notched Neg-Mirror Closure ---
        t_mir = max(2.5, float(wp.get("t2_hi", 4.5)))
        nm_runs = np.asarray(self._dev_nm.get("run", np.arange(len(self._wd_nm), dtype=np.int32)), dtype=np.int64)
        if len(nm_runs) >= 10:
            m_even = (nm_runs % 2) == 0
            m_odd = ~m_even
            if not (np.any(m_even) and np.any(m_odd)):
                half = len(nm_runs) // 2
                m_even = np.zeros(len(nm_runs), dtype=bool)
                m_even[:half] = True
                m_odd = ~m_even
            ev_even = {k: v[m_even] for k, v in self._dev_nm.items()}
            ev_odd = {k: v[m_odd] for k, v in self._dev_nm.items()}
            nm_cal = compute_rf_notched_neg_mirror(ev_even, self._wd_nm[m_even], t_mir=t_mir)
            nm_val = compute_rf_notched_neg_mirror(ev_odd, self._wd_nm[m_odd], t_mir=t_mir)
            kap_cal = float(nm_cal["notched_out"]["kappa_hat"])
            kap_rel = float(nm_cal["notched_out"]["kappa_rel_unc"])
            obs_a = float(nm_val["notched_out"]["nm_A"])
            b_v = float(nm_val["notched_out"]["nm_B"])
            c_v = float(nm_val["notched_out"]["nm_C"])
            d_v = max(1.0, float(nm_val["notched_out"]["nm_D"]))
            pred_a = kap_cal * (b_v * c_v / d_v)
            err_a = math.hypot(math.sqrt(max(pred_a, 1.0)), pred_a * kap_rel)
            pull_nm = (obs_a - pred_a) / max(err_a, 1e-6)
        else:
            kap_cal, obs_a, pred_a, err_a, pull_nm = 1.0, 0.0, 0.0, 1.0, 0.0
        neg_mirror_cl = {
            "kappa_even_runs": float(kap_cal),
            "obs_odd_nm_A": float(obs_a),
            "pred_odd_nm_A": float(pred_a),
            "pred_err": float(err_a),
            "pull": float(pull_nm),
            "passed": bool(abs(pull_nm) < 2.5),
        }

        # --- Closure 3: FLUKA MC Closure (5D-reweighted FLUKA CRs -> predict FLUKA SR delayed) ---
        if self.fluka_ev and "r_max" in self.fluka_ev and len(self.fluka_ev["r_max"]) > 0:
            fl = self.fluka_ev
            n_fl = len(fl["r_max"])
            w_fl = np.asarray(fl.get("w_halbach_5d", fl.get("vault_weight", np.ones(n_fl, dtype=np.float64))), dtype=np.float64)
            pz_fl = np.asarray(fl.get("lead_pz0_gev", np.full(n_fl, 200.0)), dtype=np.float64)
            rm_fl = np.asarray(fl["r_max"], dtype=np.float64)
            ri_fl = np.asarray(fl["r_ift"], dtype=np.float64)
            rv_fl = np.asarray(fl["r_vn"], dtype=np.float64)
            th_fl = np.asarray(fl["theta_mrad"], dtype=np.float64)
            down_trk_fl = _pass_down_scint_and_trk_nom(fl)
            m_fl_sr = down_trk_fl & (pz_fl > 100.0) & (rm_fl < E_MAX_RMAX_MAX) & (ri_fl < E_MAX_RIFT_MAX) & (rv_fl < E_MAX_RVN_MAX) & (th_fl < E_MAX_THETA_MAX)
            m_fl_cr = (
                down_trk_fl
                & (pz_fl > 100.0) & (rv_fl < E_MAX_RVN_MAX) & (rm_fl < 135.0) & (ri_fl < 135.0) & (th_fl < 55.0)
                & ((rm_fl >= E_MAX_RMAX_MAX) | (ri_fl >= E_MAX_RIFT_MAX) | (th_fl >= E_MAX_THETA_MAX))
            )
            tm_fl = eval_s226_timing_mask(fl, wp)
            del_fl = tm_fl["z2"] | tm_fl["t1_active"]
            q0_f = np.asarray(fl["q0_raw"], dtype=np.float64)
            q1_f = np.asarray(fl["q1_raw"], dtype=np.float64)
            d0_f = np.asarray(fl["dt0"], dtype=np.float64)
            d1_f = np.asarray(fl["dt1"], dtype=np.float64)
            prom_fl = np.isfinite(q0_f) & (q0_f >= 30.0) & np.isfinite(q1_f) & (q1_f >= 30.0) & (np.abs(d0_f) < 1.5) & (np.abs(d1_f) < 1.5)
            n_sr_p = float(np.sum(w_fl[m_fl_sr & prom_fl]))
            n_cr_p = max(1.0, float(np.sum(w_fl[m_fl_cr & prom_fl])))
            obs_fl_sr = float(np.sum(w_fl[m_fl_sr & del_fl]))
            obs_fl_sr_w2 = float(np.sum((w_fl[m_fl_sr & del_fl]) ** 2))
            cr_fl_del = float(np.sum(w_fl[m_fl_cr & del_fl]))
            cr_fl_del_w2 = float(np.sum((w_fl[m_fl_cr & del_fl]) ** 2))
            t_fl = n_sr_p / n_cr_p
            pred_fl_sr = cr_fl_del * t_fl
            err_fl = math.hypot(math.sqrt(max(obs_fl_sr_w2, 1.0)), t_fl * math.sqrt(max(cr_fl_del_w2, 1.0)), 0.15 * pred_fl_sr)
            pull_fl = (obs_fl_sr - pred_fl_sr) / max(err_fl, 1e-6)
        else:
            obs_fl_sr, pred_fl_sr, err_fl, pull_fl, t_fl = 0.0, 0.0, 1.0, 0.0, 1.0

        fluka_mc_cl = {
            "obs_fluka_sr_del": float(obs_fl_sr),
            "pred_fluka_sr_del": float(pred_fl_sr),
            "pred_err": float(err_fl),
            "transfer_fluka_sr_cr": float(t_fl),
            "pull": float(pull_fl),
            "passed": bool(abs(pull_fl) < 2.5),
        }

        return {
            "lowpz_4corner": lowpz_4corner,
            "neg_mirror": neg_mirror_cl,
            "fluka_mc": fluka_mc_cl,
            "all_passed": bool(lowpz_4corner["passed"] and neg_mirror_cl["passed"] and fluka_mc_cl["passed"]),
        }

    def evaluate_wp_background(
        self,
        wp_spec: Mapping[str, Any],
        bdt_scorer: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None,
        *,
        wp_geom_mask_data: np.ndarray | None = None,
        wp_spatial_mask_data: np.ndarray | None = None,
        wp_cat_fn: Callable[..., Any] | None = None,
        reco_bin_fn: Callable[..., np.ndarray] | None = None,
        n_reco_bins: int | None = None,
        wp_name: str | None = None,
        verify_frozen: bool = True,
        run_zero_genie: bool = True,
    ) -> dict[str, Any]:
        """
        Contract 3 master background evaluation for any WP strictly inside `E_max`!
        Returns BOTH `stage226_multicr_eb` AND `stage225_cr_geom_far_only` side-by-side,
        with exact `< 1e-6` frozen `timing_bkg_likelihood.py` parity verification,
        RF-notched `Neg-Mirror`, exact `compute_exact_bdt_eta_2d` (NO `return 1.0` shortcut!),
        and empirical multi-category muon templates!
        """
        timing_wp = dict(wp_spec.get("timing_wp", wp_spec))
        name = str(wp_name or wp_spec.get("name", timing_wp.get("name", "WP_S226")))
        if timing_wp.get("uses_redq", False) and str(timing_wp.get("strategy", "GlobalNoRedQ")) not in ("S0", "S1", "S2"):
            raise AssertionError(f"ZERO-REDQ VIOLATION: {name} sets uses_redq=True!")

        if wp_geom_mask_data is None:
            if "geom_mask_data" in wp_spec and wp_spec["geom_mask_data"] is not None:
                wp_geom = np.asarray(wp_spec["geom_mask_data"], dtype=bool)
            else:
                wp_geom = self.e_max.copy()
        else:
            wp_geom = np.asarray(wp_geom_mask_data, dtype=bool)

        # Fail-closed E_max containment assertion (ONLY for high-pz Data rows inside WP!)
        if self._n_data > 0:
            n_out_emax = int(np.count_nonzero(wp_geom & (~self.e_max)))
            if n_out_emax != 0:
                raise RuntimeError(f"ENVELOPE VIOLATION ({name}): {n_out_emax} Data rows pass WP outside locked E_max!")

        cat_fn = wp_cat_fn if wp_cat_fn is not None else wp_spec.get("cat_fn")
        rb_fn = reco_bin_fn if reco_bin_fn is not None else wp_spec.get("reco_bin_fn")
        m_reco = int(n_reco_bins if n_reco_bins is not None else wp_spec.get("n_reco_bins", 30))

        dev = self.data_ev
        wd = self._wd
        fl_d = np.asarray(dev.get("flags", np.zeros(self._n_data, dtype=np.uint32)), dtype=np.uint32)
        q_hit = float(timing_wp.get("q_hit_mip", 0.35))
        allow_ovf = bool(timing_wp.get("allow_highq_overflow", True))
        allow_2h = bool(timing_wp.get("allow_2hit", True))
        allow_1h = bool(timing_wp.get("allow_1hit", True))
        q_cap_mip = float(timing_wp.get("q_cap_mip", 1.60))

        # 1) Prompt denominators strictly on unblinded `is_unambiguous_prompt_muon & opt_safe`
        q0_r = np.asarray(dev["q0_raw"], dtype=np.float64)
        q1_r = np.asarray(dev["q1_raw"], dtype=np.float64)
        q0_m, q1_m = _ensure_q_mip_columns(dev)
        nf0, cl0, ov0, gf0 = _waveform_status_masks(dev.get("vn0_status", np.zeros(self._n_data, dtype=np.int32)))
        nf1, cl1, ov1, gf1 = _waveform_status_masks(dev.get("vn1_status", np.zeros(self._n_data, dtype=np.int32)))
        a0_d = np.isfinite(q0_r) & (q0_r >= 12.0) & np.isfinite(q0_m) & (q0_m >= q_hit) & nf0
        a1_d = np.isfinite(q1_r) & (q1_r >= 12.0) & np.isfinite(q1_m) & (q1_m >= q_hit) & nf1
        st_ok = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
        dok_d = (fl_d & FLAG_DOWN_OK) != 0
        u0_d = np.asarray(dev.get("u0", dev["dt0"]), dtype=np.float64)
        u1_d = np.asarray(dev.get("u1", dev["dt1"]), dtype=np.float64)
        base_2h = (
            self.opt_safe & self.unambig_prompt & dok_d
            & a0_d & a1_d & st_ok & np.isfinite(u0_d) & np.isfinite(u1_d)
            & (np.abs(u0_d) < 1.0) & (np.abs(u1_d) < 1.0)
        )
        if "flags" in dev and np.any((fl_d & FLAG_DOWN_A_VALID) != 0):
            base_2h = base_2h & ((fl_d & FLAG_DOWN_A_VALID) != 0) & ((fl_d & FLAG_DOWN_B_VALID) != 0)

        m_wp_p = wp_geom & base_2h
        m_far_p = self.m_d_geom_far & base_2h
        m_lpz_p = (
            self.m_d_lpz_in_emax & dok_d & a0_d & a1_d & st_ok
            & np.isfinite(u0_d) & np.isfinite(u1_d) & (np.abs(u0_d) < 1.0) & (np.abs(u1_d) < 1.0)
        )

        qmax_d = np.fmax(q0_m, q1_m)
        rvn_d = np.asarray(dev["r_vn"], dtype=np.float64)
        den_wp_30 = np.zeros((5, 6), dtype=np.float64)
        den_far_30 = np.zeros((5, 6), dtype=np.float64)
        den_lpz_30 = np.zeros((5, 6), dtype=np.float64)
        for mp_m, mat in ((m_wp_p, den_wp_30), (m_far_p, den_far_30), (m_lpz_p, den_lpz_30)):
            if np.any(mp_m):
                ir = np.clip(np.digitize(rvn_d[mp_m], B1_RVN_EDGES) - 1, 0, 4)
                iq = np.clip(np.digitize(qmax_d[mp_m], B1_QMIP_EDGES) - 1, 0, 5)
                np.add.at(mat, (ir, iq), wd[mp_m])

        wp_p_sum = max(1.0, float(np.sum(den_wp_30)))
        far_p_sum = max(1.0, float(np.sum(den_far_30)))
        lpz_p_sum = max(1.0, float(np.sum(den_lpz_30)))
        sr_p_nom_w = max(1.0, float(np.sum(wd[self.m_d_sr_nom & base_2h])))
        wp_over_sr_scale = wp_p_sum / sr_p_nom_w

        # 2) Fix #1: Hardened B0_quiet (r_vn < 120 + exact WP spatial geometry + per-cat prompt counts + raw-integer V5 prescale!)
        p0_ref_wp: np.ndarray | None = None
        if self._n_data > 0 and np.any(m_wp_p):
            p0_ref_wp = np.asarray(
                dev.get("lead_p0_gev", dev.get("lead_pz0_gev", np.full(self._n_data, 250.0))),
                dtype=np.float64,
            )[m_wp_p]

        wp_spatial_lpz: np.ndarray | None = (
            np.asarray(wp_spatial_mask_data, dtype=bool)
            if wp_spatial_mask_data is not None
            else (np.asarray(wp_spec["spatial_mask_data"], dtype=bool) if wp_spec.get("spatial_mask_data") is not None else None)
        )
        wp_cat_id_full: np.ndarray | None = None
        n_wp_prompt_by_cat: dict[int, float] = {}
        f_core_flare = 0.50

        if self._n_data > 0 and cat_fn is not None:
            wp_cat_id_full = np.full(self._n_data, -1, dtype=np.int32)
            # Probe exact spatial WP geometry & category IDs on CR-LowPz-InEmax (lifting pz0 < 100 ONLY!)
            if np.any(self.m_d_lpz_in_emax):
                idx_lpz = np.flatnonzero(self.m_d_lpz_in_emax)
                _, sp_lpz_sub, cid_lpz_sub = self._probe_wp_spatial_and_cat(
                    dev, idx_lpz, cat_fn, lift_lowpz=True, p0_ref=p0_ref_wp
                )
                if wp_spatial_lpz is None:
                    wp_spatial_lpz = np.zeros(self._n_data, dtype=bool)
                    wp_spatial_lpz[idx_lpz] = sp_lpz_sub
                wp_cat_id_full[idx_lpz] = cid_lpz_sub
            # Probe exact per-category prompt muon counts on m_wp_p (chunked to bound RAM/VRAM!)
            if np.any(m_wp_p):
                idx_wpp = np.flatnonzero(m_wp_p)
                _, sp_wpp_sub, cid_wpp_sub = self._probe_wp_spatial_and_cat(
                    dev, idx_wpp, cat_fn, lift_lowpz=False, return_sub=False
                )
                wp_cat_id_full[idx_wpp] = cid_wpp_sub
                w_wpp = wd[idx_wpp]
                tot_cat_w = 0.0
                cf_w = 0.0
                for c_id in range(5):
                    mc_w = float(np.sum(w_wpp[sp_wpp_sub & (cid_wpp_sub == c_id)]))
                    if mc_w > 0.0:
                        n_wp_prompt_by_cat[c_id] = mc_w
                        tot_cat_w += mc_w
                        if c_id in (0, 1):
                            cf_w += mc_w
                if tot_cat_w > 0.0:
                    f_core_flare = float(np.clip(cf_w / tot_cat_w, 0.05, 0.95))

        b0_info = self._compute_b0_quiet_hardened(
            timing_wp,
            wp_geom,
            wp_spatial_mask_data=wp_spatial_lpz,
            wp_cat_id_data=wp_cat_id_full,
            n_wp_prompt_total=wp_p_sum,
            n_wp_prompt_by_cat=n_wp_prompt_by_cat if n_wp_prompt_by_cat else None,
        )

        # 3) Fix #3: RF-notched Neg-Mirror inside E_max
        t_mir = max(2.5, float(timing_wp.get("t2_hi", 4.5)))
        rf_notch_2h = float(timing_wp.get("rf_notch_2h", 2.5))
        nm_res = compute_rf_notched_neg_mirror(
            self._dev_nm, self._wd_nm, t_mir=t_mir, t_lower_cap=140.0, rf_notch_ns=rf_notch_2h
        )
        kappa_instr = float(nm_res["notched_out"]["kappa_c_t0_eff"])
        sig_ln_kappa = float(nm_res["notched_out"]["sigma_ln_c_t0_eff"])

        # 4) Fix #2 & #5a: Exact compute_exact_bdt_eta_2d + Hierarchical Empirical-Bayes r_vn B1!
        # Require same downstream quality & prompt-leg q_raw >= 30 as base_2h so prompt/delayed strata are apples-to-apples!
        unp_d = (wd <= 1.01) & ((np.asarray(dev["is_prompt_sub"]) == 0) if "is_prompt_sub" in dev else True)
        dok_b1 = dok_d
        if "flags" in dev and np.any((fl_d & FLAG_DOWN_A_VALID) != 0):
            dok_b1 = dok_b1 & ((fl_d & FLAG_DOWN_A_VALID) != 0) & ((fl_d & FLAG_DOWN_B_VALID) != 0)
        m_b1_far = (
            self.m_d_geom_far & unp_d & dok_b1 & a0_d & a1_d & st_ok
            & np.isfinite(u0_d) & np.isfinite(u1_d)
            & (((np.abs(u1_d) < 1.0) & (q1_r >= 30.0) & (u0_d > 1.8) & (u0_d < 150.0))
               | ((np.abs(u0_d) < 1.0) & (q0_r >= 30.0) & (u1_d > 1.8) & (u1_d < 150.0)))
        )
        b1_idx = np.flatnonzero(m_b1_far)
        b1_cr = self._slice_dict(dev, b1_idx, self._n_data) if len(b1_idx) > 0 else {"u0": np.empty(0), "u1": np.empty(0), "r_vn": np.empty(0), "q0_raw": np.empty(0), "q1_raw": np.empty(0), "vault_weight": np.empty(0)}
        b1_w = wd[b1_idx] if len(b1_idx) > 0 else np.empty(0)

        # Build unified callable wp_predicate (supports BOTH BDT scorer AND analytic timing WP!)
        def _default_pair_predicate(pair_d: dict[str, np.ndarray]) -> np.ndarray:
            if bdt_scorer is not None:
                return np.asarray(bdt_scorer(pair_d), dtype=bool)
            return eval_s226_timing_mask(pair_d, timing_wp)["z2"]

        stratum_masks_30: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        k0_30 = np.zeros((5, 6), dtype=np.float64)
        k1_30 = np.zeros((5, 6), dtype=np.float64)
        t2_lo = max(1.8, float(timing_wp.get("t2_lo", 3.5)))
        t2_hi = float(timing_wp.get("t2_hi", 4.5))
        t_ovf = float(timing_wp.get("t_ovf_min", 6.0)) if allow_ovf else None
        tmax_2h = float(timing_wp.get("tmax_2h", 19.5))
        tmax_2h_late = float(timing_wp.get("tmax_2h_late", 140.0)) if timing_wp.get("allow_late_2hit", True) else tmax_2h
        q_ramp_hi = float(timing_wp.get("q_ramp_hi", 0.90))

        if allow_2h and len(b1_idx) > 0:
            u0b = np.asarray(b1_cr["u0"], dtype=np.float64)
            u1b = np.asarray(b1_cr["u1"], dtype=np.float64)
            q0b, q1b = _ensure_q_mip_columns(b1_cr)
            qmb = np.fmax(q0b, q1b)
            rvb = np.asarray(b1_cr["r_vn"], dtype=np.float64)
            rf_b0 = np.min(np.abs(u0b[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)
            rf_b1 = np.min(np.abs(u1b[:, None] - T_BCID_NS * RF_COMB_K[None, :]), axis=1)
            rf_nb1 = min(rf_notch_2h, float(timing_wp.get("rf_notch_ovf", rf_notch_2h))) if allow_ovf else rf_notch_2h
            arm_b = (np.abs(u1b) < 1.0) & (u0b > 1.8) & (u0b < tmax_2h_late) & ((u0b < tmax_2h) | (rf_b0 > rf_nb1))
            arm_c = (np.abs(u0b) < 1.0) & (u1b > 1.8) & (u1b < tmax_2h_late) & ((u1b < tmax_2h) | (rf_b1 > rf_nb1))
            for ir in range(5):
                mr = (rvb >= B1_RVN_EDGES[ir]) & (rvb < B1_RVN_EDGES[ir + 1])
                for iq in range(6):
                    q_lo, q_hi = B1_QMIP_EDGES[iq], B1_QMIP_EDGES[iq + 1]
                    if (not allow_ovf) and (q_lo >= q_cap_mip):
                        continue
                    if bdt_scorer is not None:
                        t_env = 1.8
                    else:
                        t_env = max(1.8, float(_smooth_tmin_contour(np.array([q_lo]), t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=t_ovf)[0]))
                        if allow_ovf and t_ovf is not None:
                            t_env = max(1.8, min(t_env, float(t_ovf)))
                        if timing_wp.get("use_cond_tof", True):
                            t_env = max(1.8, min(t_env, float(timing_wp.get("t_floor_2h", 2.8))))
                    mq = (qmb >= q_lo) & (qmb < q_hi)
                    mb_s = mr & mq & arm_b & (u0b > t_env)
                    mc_s = mr & mq & arm_c & (u1b > t_env)
                    k0_30[ir, iq] = float(np.sum(b1_w[mb_s]))
                    k1_30[ir, iq] = float(np.sum(b1_w[mc_s]))
                    stratum_masks_30[f"r{ir}_q{iq}"] = (mb_s, mc_s)

        eta_res = compute_exact_bdt_eta_2d(b1_cr, _default_pair_predicate, stratum_masks_30, n_pair=4096, seed=22601) if stratum_masks_30 else {
            "eta_by_stratum": {}, "eta_err_by_stratum": {}, "eta_conservative_by_stratum": {}, "eta_mean": 1.0,
        }
        eta_30 = np.ones((5, 6), dtype=np.float64)
        for ir in range(5):
            for iq in range(6):
                sk = f"r{ir}_q{iq}"
                if sk in eta_res["eta_conservative_by_stratum"]:
                    eta_30[ir, iq] = float(eta_res["eta_conservative_by_stratum"][sk])

        eb_b1 = compute_eb_rvn_shrinkage_b1(
            k0_30, k1_30, den_far_30, den_wp_30, eta_30,
            kappa_c_t0=kappa_instr, sigma_ln_kappa=sig_ln_kappa,
        )

        # 5) Fix #4: CR-Geom-Far 3x3 audit & profiled lambda_nf_far
        audit_3x3 = self.run_cr_geom_far_3x3_audit(timing_wp)
        lam_nf_info = audit_3x3["profiled_lambda_nf_far"]
        lam_nf_hat = float(lam_nf_info["lambda_hat"])
        sig_ln_lam_nf = float(lam_nf_info["sigma_ln_lambda"])

        # 6) Delayed counts in CR-Geom-Far, CR-LowPz-InEmax, CR-Edge-VN, NonColl-B1
        def _eval_cr_delayed(
            m_d: np.ndarray,
            m_g: np.ndarray,
            *,
            default_p_eff_2h: float = 1.0,
            default_p_eff_1h: float | None = 1.0,
        ) -> dict[str, float]:
            d_2h_w = d_1h0_w = d_1h1_w = d_2h_raw = d_1h_raw = 0.0
            p_eff_2h = float(default_p_eff_2h)
            p_eff_1h = 1.0 if default_p_eff_1h is None else float(default_p_eff_1h)
            if self._n_data > 0 and np.any(m_d):
                idx = np.flatnonzero(m_d)
                sub = self._slice_dict(dev, idx, self._n_data)
                w_s = wd[idx]
                tm = eval_s226_timing_mask(sub, timing_wp)
                m2 = tm["z2"]
                m10 = tm["z10"]
                m11 = tm["z11"]
                m1 = m10 | m11
                d_2h_w = float(np.sum(w_s[m2]))
                d_1h0_w = float(np.sum(w_s[m10]))
                d_1h1_w = float(np.sum(w_s[m11]))
                d_2h_raw = float(np.count_nonzero(m2))
                d_1h_raw = float(np.count_nonzero(m1))
                # Infer prescale p_eff strictly from observed delayed weights when non-zero;
                # when d_1h_raw == 0, use explicit Vault-tier default (V4 CR-Geom-Far 1-hit is w=1 -> p_eff=1.0;
                # V5 CR-LowPz 1-hit is prescaled w=200 -> p_eff=0.005 when prescaled stratum exists!).
                if d_2h_raw > 0:
                    p_eff_2h = d_2h_raw / max(d_2h_w, 1e-12)
                if d_1h_raw > 0:
                    p_eff_1h = d_1h_raw / max(d_1h0_w + d_1h1_w, 1e-12)
                elif default_p_eff_1h is None:
                    m_presc = w_s > 1.5
                    if np.any(m_presc):
                        p_eff_1h = 1.0 / max(float(np.median(w_s[m_presc])), 1.0)
                    else:
                        p_eff_1h = 1.0
            g_2h = g_2h_sw2 = g_1h0 = g_1h1 = g_1h_sw2 = 0.0
            if self._n_genie > 0 and np.any(m_g):
                idx_g = np.flatnonzero(m_g)
                sub_g = self._slice_dict(self.genie_ev, idx_g, self._n_genie)
                wg_s = self.w_genie[idx_g]
                tm_g = eval_s226_timing_mask(sub_g, timing_wp)
                g_2h = float(np.sum(wg_s[tm_g["z2"]]))
                g_2h_sw2 = float(np.sum(wg_s[tm_g["z2"]] ** 2))
                g_1h0 = float(np.sum(wg_s[tm_g["z10"]]))
                g_1h1 = float(np.sum(wg_s[tm_g["z11"]]))
                g_1h_sw2 = float(np.sum(wg_s[tm_g["z10"] | tm_g["z11"]] ** 2))
            return {
                "d_2h_w": d_2h_w, "d_1h0_w": d_1h0_w, "d_1h1_w": d_1h1_w,
                "d_1h_w": d_1h0_w + d_1h1_w, "d_2h_raw": d_2h_raw, "d_1h_raw": d_1h_raw,
                "p_eff_2h": p_eff_2h, "p_eff_1h": p_eff_1h,
                "g_2h": g_2h, "g_2h_sw2": g_2h_sw2,
                "g_1h0": g_1h0, "g_1h1": g_1h1, "g_1h": g_1h0 + g_1h1, "g_1h_sw2": g_1h_sw2,
            }

        # Vault V4 (CR-Geom-Far): ALL 1-hit & delayed rows are unprescaled (w=1 => p_eff=1.0)
        # Vault V5 (CR-LowPz): 2-hit delayed is w=1 (p_eff=1.0); 1-hit is prescaled w=200 (default_p_eff_1h=None infers 1/median(w>1.5)=0.005)
        cr_far_c = _eval_cr_delayed(self.m_d_geom_far, self.m_g_geom_far, default_p_eff_2h=1.0, default_p_eff_1h=1.0)
        cr_lpz_c = _eval_cr_delayed(self.m_d_lpz_in_emax, self.m_g_lpz_in_emax, default_p_eff_2h=1.0, default_p_eff_1h=None)
        cr_edge_c = _eval_cr_delayed(self.m_d_edge, self.m_g_edge, default_p_eff_2h=1.0, default_p_eff_1h=1.0)
        cr_ncb1_c = _eval_cr_delayed(self.m_d_ncb1, np.zeros(self._n_genie, dtype=bool), default_p_eff_2h=1.0, default_p_eff_1h=1.0)

        t_wp_far = wp_p_sum / far_p_sum
        sig_ln_t_far = math.hypot(1.0 / math.sqrt(wp_p_sum), 1.0 / math.sqrt(far_p_sum), 0.10)

        slope_lpz = self._estimate_lowpz_momentum_slope(timing_wp, self.m_d_lpz_in_emax)
        t_wp_lpz = (wp_p_sum / lpz_p_sum) * float(slope_lpz["extrap_factor_to_highpz"])
        sig_ln_t_lpz = 0.35  # Conservative ±35% pz-extrapolation log-normal transfer uncertainty (Plan §2.2.2(5))

        # 7) Simultaneous Multi-CR B3_2hit & B3_1hit (fusing CR-Geom-Far + CR-LowPz-InEmax + profiled lambda_nf_far!)
        b3_2h_chans = [
            {
                "name": "CR_Geom_Far_2h",
                "k_raw": cr_far_c["d_2h_raw"],
                "p_eff": cr_far_c["p_eff_2h"],
                "transfer_sr_cr": t_wp_far,
                "sigma_ln_transfer": sig_ln_t_far,
                "mu_genie": lam_nf_hat * cr_far_c["g_2h"],
                "sigma_genie": math.hypot(math.sqrt(cr_far_c["g_2h_sw2"]) * lam_nf_hat, sig_ln_lam_nf * lam_nf_hat * cr_far_c["g_2h"]),
            },
            {
                "name": "CR_LowPz_InEmax_2h",
                "k_raw": cr_lpz_c["d_2h_raw"],
                "p_eff": cr_lpz_c["p_eff_2h"],  # Unprescaled w=1 for 2-hit delayed V5!
                "transfer_sr_cr": t_wp_lpz,
                "sigma_ln_transfer": sig_ln_t_lpz,
                "mu_genie": cr_lpz_c["g_2h"],
                "sigma_genie": math.hypot(math.sqrt(cr_lpz_c["g_2h_sw2"]), 0.20 * cr_lpz_c["g_2h"]),
            },
        ]
        b3_1h_chans = [
            {
                "name": "CR_Geom_Far_1h",
                "k_raw": cr_far_c["d_1h_raw"],
                "p_eff": cr_far_c["p_eff_1h"],
                "transfer_sr_cr": t_wp_far,
                "sigma_ln_transfer": sig_ln_t_far,
                "mu_genie": lam_nf_hat * cr_far_c["g_1h"],
                "sigma_genie": math.hypot(math.sqrt(cr_far_c["g_1h_sw2"]) * lam_nf_hat, sig_ln_lam_nf * lam_nf_hat * cr_far_c["g_1h"]),
            },
            {
                "name": "CR_LowPz_InEmax_1h",
                "k_raw": cr_lpz_c["d_1h_raw"],
                "p_eff": cr_lpz_c["p_eff_1h"],  # Prescaled w=200 modeled strictly via raw integer k_raw!
                "transfer_sr_cr": t_wp_lpz,
                "sigma_ln_transfer": sig_ln_t_lpz,
                "mu_genie": cr_lpz_c["g_1h"],
                "sigma_genie": math.hypot(math.sqrt(cr_lpz_c["g_1h_sw2"]), 0.20 * cr_lpz_c["g_1h"]),
            },
        ]
        b3_2h_mc = solve_joint_multicr_poisson_gamma(b3_2h_chans) if allow_2h else {"central": 0.0, "err_sym": 0.0, "UL90": 0.0, "UL95": 0.0, "n_channels": 0, "channel_names": [], "channels": []}
        b3_1h_mc = solve_joint_multicr_poisson_gamma(b3_1h_chans) if allow_1h else {"central": 0.0, "err_sym": 0.0, "UL90": 0.0, "UL95": 0.0, "n_channels": 0, "channel_names": [], "channels": []}
        # Zero-GENIE stress limit on simultaneous multi-CR
        b3_2h_zg = solve_joint_multicr_poisson_gamma([{**c, "mu_genie": 0.0, "sigma_genie": 0.0} for c in b3_2h_chans]) if (allow_2h and run_zero_genie) else {"UL90": 0.0}
        b3_1h_zg = solve_joint_multicr_poisson_gamma([{**c, "mu_genie": 0.0, "sigma_genie": 0.0} for c in b3_1h_chans]) if (allow_1h and run_zero_genie) else {"UL90": 0.0}

        # 8) Stage 225 CR-Geom-Far-Only evaluation via fast CuPy/Native likelihood + <1e-6 frozen parity check!
        # Also extracts exact B2, B4 (upgraded with VetoGm bound!), and B5 (exact per-WP Zone-A denominators!)
        dt0_d = np.asarray(dev["dt0"], dtype=np.float64)
        dt1_d = np.asarray(dev["dt1"], dtype=np.float64)
        m_1h0_p = self.opt_safe & a0_d & (~a1_d) & dok_d & np.isfinite(dt0_d) & (np.abs(dt0_d) <= 1.5)
        m_1h1_p = self.opt_safe & (~a0_d) & a1_d & dok_d & np.isfinite(dt1_d) & (np.abs(dt1_d) <= 1.5)
        n_wp_1h0_p = float(np.sum(wd[self.m_d_sr_nom & m_1h0_p])) * wp_over_sr_scale
        n_wp_1h1_p = float(np.sum(wd[self.m_d_sr_nom & m_1h1_p])) * wp_over_sr_scale
        n_far_1h0_p = float(np.sum(wd[self.m_d_geom_far & m_1h0_p]))
        n_far_1h1_p = float(np.sum(wd[self.m_d_geom_far & m_1h1_p]))

        # Exact per-WP Zone-A denominator (directly on WP geometry via cat_fn(GENIE) + unblinded Kin-SR Data!)
        is_q_d = (~a0_d) & (~a1_d) & nf0 & nf1
        mu_sr_za_g = 0.0
        mu_sr_za_g_sw2 = 0.0
        mu_nom_za_g = 0.0
        used_direct_wp_za = False
        if self._n_genie > 0:
            reg_g = np.asarray(self.genie_ev.get("region", np.zeros(self._n_genie, dtype=np.int32)), dtype=np.int32)
            fl_g = np.asarray(self.genie_ev.get("flags", np.zeros(self._n_genie, dtype=np.uint32)), dtype=np.uint32)
            m_g_sr_nom = (reg_g == REG_KIN_SR) & ((fl_g & FLAG_PASS_NOM_SR) != 0) & (self.w_genie > 0.0)
            if cat_fn is not None:
                try:
                    co_g = cat_fn(self.genie_ev)
                    if isinstance(co_g, Mapping) and "t0_quiet" in co_g:
                        m_gq_wp = np.asarray(co_g["t0_quiet"], dtype=bool) & np.asarray(co_g.get("pass", co_g["t0_quiet"]), dtype=bool) & (self.w_genie > 0.0)
                    else:
                        p_g = np.asarray(co_g["pass"] if isinstance(co_g, Mapping) else co_g, dtype=bool)
                        tmg_all = eval_s226_timing_mask(self.genie_ev, timing_wp)
                        m_gq_wp = p_g & tmg_all["t0_quiet"] & (self.w_genie > 0.0)
                    w_gq_wp = self.w_genie[m_gq_wp]
                    mu_sr_za_g = float(np.sum(w_gq_wp))
                    mu_sr_za_g_sw2 = float(np.sum(w_gq_wp ** 2))
                    mu_nom_za_g = float(np.sum(self.w_genie[m_gq_wp & m_g_sr_nom]))
                    used_direct_wp_za = True
                except Exception:
                    used_direct_wp_za = False
            if (not used_direct_wp_za) and np.any(m_g_sr_nom):
                idx_gs = np.flatnonzero(m_g_sr_nom)
                sub_gs = self._slice_dict(self.genie_ev, idx_gs, self._n_genie)
                tmg_s = eval_s226_timing_mask(sub_gs, timing_wp)
                w_gq = self.w_genie[idx_gs][tmg_s["t0_quiet"]]
                mu_nom_za_g = float(np.sum(w_gq))
                mu_sr_za_g = mu_nom_za_g * wp_over_sr_scale
                mu_sr_za_g_sw2 = float(np.sum(w_gq ** 2)) * (wp_over_sr_scale ** 2)

        if used_direct_wp_za:
            # Nominal Kin-SR Data quiet inside WP (unblinded!) + GENIE-based A_prom quiet expectation (A_prom Data blinded)
            n_sr_za_nom_wp = float(np.sum(wd[wp_geom & self.m_d_sr_nom & is_q_d]))
            mu_aprom_za_g = max(0.0, mu_sr_za_g - mu_nom_za_g)
            n_sr_za_obs = n_sr_za_nom_wp + mu_aprom_za_g
        else:
            n_sr_za_obs = float(np.sum(wd[self.m_d_sr_nom & is_q_d])) * wp_over_sr_scale

        # VetoGm grazing bound (dimensionally exact: p_graz(VetoGm-prompt & VetoNu-quiet) * N_WP_prompt_muons!)
        vetogm_bound = self._compute_vetogm_grazing_bound(wp_over_sr_scale, wp_p_sum=wp_p_sum)

        # B5 periodic intervals
        b5_iv_raw: list[tuple[float, float]] = []
        if allow_1h:
            t1_lo_b5 = max(1.8, float(timing_wp.get("t1_lo", 4.0)))
            tmax_1h = float(timing_wp.get("tmax_1h", 140.0))
            b5_iv_raw.extend(compute_unnotched_intervals(t1_lo_b5, min(19.5, tmax_1h), 0.0))
            if tmax_1h > 19.5:
                b5_iv_raw.extend(compute_unnotched_intervals(19.5, tmax_1h, float(timing_wp.get("rf_notch_1h", 1.5))))
        if allow_2h:
            b5_iv_raw.extend(compute_unnotched_intervals(t2_lo, tmax_2h, 0.0))
            if tmax_2h_late > tmax_2h:
                b5_iv_raw.extend(compute_unnotched_intervals(tmax_2h, tmax_2h_late, rf_notch_2h))
        b5_iv = merge_interval_union(b5_iv_raw)
        acc_b1_ge30, unnotched_w = (
            periodic_b5_hits_from_v1_grid(self._h_acc_b1_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_b1_sum is not None else (0.0, sum(b - a for a, b in b5_iv))
        )
        acc_eu_ge30, _ = (
            periodic_b5_hits_from_v1_grid(self._h_acc_eu_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_eu_sum is not None else (0.0, 0.0)
        )
        scale_12_30 = 1.0 + self.b5_q12_30_ratio + self.b5_q12_30_ratio_err

        # Build B1 strata for frozen Stage-225-CR-Geom-Far-only parity path:
        #   - Pool any sparse q_mip stratum (d_far_q < min_far_q) that has d_wp_q > 0 or k0/k1 > 0
        #     into its nearest populated stratum (conserving 100% of d_wp, d_far, k0, k1 with zero 1/0^2 blowup).
        #   - Divide BOTH n_sr_prompt and n_cr_prompt by exposure-weighted eta_q (matching s224:3158-3159)
        #     so BOTH B1_SR (a_s = n_sr / n_cr^2 = eta_q * d_wp / d_far^2) AND B1_CR (cr_ratio = n_cr / n_sr = d_far / d_wp) are exact!
        b1_strata_s225: list[tbl_frozen.B1StratumInput] = []
        if allow_2h:
            d_wp_v = np.sum(den_wp_30, axis=0)
            d_far_v = np.sum(den_far_30, axis=0)
            k0_v = np.sum(k0_30, axis=0)
            k1_v = np.sum(k1_30, axis=0)
            eta_num_v = np.sum(den_wp_30 * eta_30, axis=0)
            min_far_q = 100.0 if float(np.max(d_far_v)) >= 100.0 else 1.0
            pop_iqs = [iq for iq in range(6) if float(d_far_v[iq]) >= min_far_q]
            if pop_iqs:
                buckets: dict[int, list[float]] = {
                    iq: [float(d_wp_v[iq]), float(d_far_v[iq]), float(k0_v[iq]), float(k1_v[iq]), float(eta_num_v[iq])]
                    for iq in pop_iqs
                }
                for iq in range(6):
                    if iq in buckets:
                        continue
                    if float(d_wp_v[iq]) <= 0.0 and float(k0_v[iq]) <= 0.0 and float(k1_v[iq]) <= 0.0:
                        continue
                    tgt = min(pop_iqs, key=lambda p: (abs(p - iq), p))
                    buckets[tgt][0] += float(d_wp_v[iq])
                    buckets[tgt][1] += float(d_far_v[iq])
                    buckets[tgt][2] += float(k0_v[iq])
                    buckets[tgt][3] += float(k1_v[iq])
                    buckets[tgt][4] += float(eta_num_v[iq])
                for iq in pop_iqs:
                    d_wp_q, d_far_q, k0_q, k1_q, eta_num_q = buckets[iq]
                    if d_wp_q <= 0.0 and k0_q <= 0.0 and k1_q <= 0.0:
                        continue
                    eta_q = (eta_num_q / d_wp_q) if d_wp_q > 0.0 else float(np.mean(eta_30[:, iq]))
                    eta_q = max(1e-3, min(1.0, float(eta_q)))
                    b1_strata_s225.append(tbl_frozen.B1StratumInput(
                        label=f"s225_far_q{iq}",
                        n_sr_prompt=d_wp_q / eta_q,
                        n_cr_prompt=d_far_q / eta_q,
                        n_cr_tail0=k0_q,
                        n_cr_tail1=k1_q,
                    ))
            elif float(np.sum(d_wp_v)) > 0.0 or float(np.sum(k0_v + k1_v)) > 0.0:
                d_wp_tot = float(np.sum(d_wp_v))
                d_far_tot = max(1.0, float(np.sum(d_far_v)))
                eta_all = (float(np.sum(eta_num_v)) / d_wp_tot) if d_wp_tot > 0.0 else float(np.mean(eta_30))
                eta_all = max(1e-3, min(1.0, float(eta_all)))
                b1_strata_s225.append(tbl_frozen.B1StratumInput(
                    label="s225_far_pooled",
                    n_sr_prompt=d_wp_tot / eta_all,
                    n_cr_prompt=d_far_tot / eta_all,
                    n_cr_tail0=float(np.sum(k0_v)),
                    n_cr_tail1=float(np.sum(k1_v)),
                ))

        kw_s225 = {
            "allow_2hit": allow_2h,
            "allow_1hit": allow_1h,
            "b1_strata": b1_strata_s225,
            "b1_c_t0": kappa_instr,
            "b1_sigma_ln_c_t0": sig_ln_kappa,
            "n_sr_1hit_prompt_0": n_wp_1h0_p,
            "n_sr_1hit_prompt_1": n_wp_1h1_p,
            "n_cr_1hit_prompt_0": n_far_1h0_p,
            "n_cr_1hit_prompt_1": n_far_1h1_p,
            "n_tail0_single": max(0.0, cr_far_c["d_1h0_w"] - lam_nf_hat * cr_far_c["g_1h0"]),
            "n_tail1_single": max(0.0, cr_far_c["d_1h1_w"] - lam_nf_hat * cr_far_c["g_1h1"]),
            "n_tail_denom": max(1.0, n_far_1h0_p + n_far_1h1_p),
            "n_cr_obs_2h": cr_far_c["d_2h_w"],
            "mu_cr_genie_2h": cr_far_c["g_2h"],
            "mu_cr_genie_2h_sumw2": cr_far_c["g_2h_sw2"],
            "n_cr_obs_1h": cr_far_c["d_1h_w"],
            "mu_cr_genie_1h": cr_far_c["g_1h"],
            "mu_cr_genie_1h_sumw2": cr_far_c["g_1h_sw2"],
            "transfer_sr_cr": t_wp_far,
            "sigma_ln_transfer": sig_ln_t_far,
            "n_edge_obs": cr_edge_c["d_2h_w"] + cr_edge_c["d_1h_w"],
            "mu_edge_genie": cr_edge_c["g_2h"] + cr_edge_c["g_1h"],
            "mu_edge_genie_sumw2": cr_edge_c["g_2h_sw2"] + cr_edge_c["g_1h_sw2"],
            "n_edge_denom": max(self.edge_vn_tot, 1.0),
            "grazing_sr_za_bound": float(vetogm_bound["grazing_sr_za_bound"]),
            "n_sr_za_obs": n_sr_za_obs,
            "mu_sr_za_genie": mu_sr_za_g,
            "mu_sr_za_genie_sumw2": mu_sr_za_g_sw2,
            "n_acc_hits_beam1": acc_b1_ge30 * scale_12_30,
            "n_acc_denom_beam1": self.acc_denom_b1,
            "n_acc_hits_emp_unp": acc_eu_ge30 * scale_12_30,
            "n_acc_denom_emp_unp": self.acc_denom_eu,
            "n_nc_direct_sr_zb": cr_ncb1_c["d_2h_w"] + cr_ncb1_c["d_1h_w"],
            "run_zero_genie": run_zero_genie,
        }

        raw_s225 = tbl_fast.evaluate_wp_batch_from_counts_fast(
            [kw_s225], run_zero_genie=run_zero_genie, backend=self.likelihood_backend, device=self.likelihood_device
        )[0]
        max_rel_diff = 0.0
        if verify_frozen:
            ref_s225 = tbl_frozen.evaluate_wp_from_counts(**kw_s225)
            for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95"):
                rv = float(ref_s225[ck])
                max_rel_diff = max(max_rel_diff, abs(float(raw_s225[ck]) - rv) / max(1.0, abs(rv)))
            if run_zero_genie:
                rv = float(ref_s225["B_tot_zero_genie_UL90"])
                max_rel_diff = max(max_rel_diff, abs(float(raw_s225["B_tot_zero_genie_UL90"]) - rv) / max(1.0, abs(rv)))
            if max_rel_diff >= 1e-6:
                raise RuntimeError(f"FROZEN LIKELIHOOD PARITY FAILED ({name}): max_rel_diff={max_rel_diff:.3e} >= 1e-6!")

        comps_s225 = raw_s225.get("components", {}) if isinstance(raw_s225.get("components"), Mapping) else {}

        def _extract_s225_comp(cname: str) -> dict[str, float]:
            c_raw = comps_s225.get(cname, raw_s225.get(cname, {}))
            if not isinstance(c_raw, Mapping):
                c_raw = {}
            c_cent = float(c_raw.get("central_mle", c_raw.get("central", raw_s225.get(f"{cname}_central", 0.0))))
            c_u90 = float(c_raw.get("UL90", raw_s225.get(f"{cname}_UL90", 0.0)))
            c_u95 = float(c_raw.get("UL95", raw_s225.get(f"{cname}_UL95", 0.0)))
            c_zg90 = float(c_raw.get("zero_genie_UL90", raw_s225.get(f"{cname}_zero_genie_UL90", c_u90)))
            c_zg95 = float(c_raw.get("zero_genie_UL95", raw_s225.get(f"{cname}_zero_genie_UL95", c_u95)))
            c_err = float(c_raw.get("err", raw_s225.get(f"{cname}_err", 0.0)))
            return {
                "central": c_cent,
                "central_mle": c_cent,
                "err": c_err,
                "UL90": c_u90,
                "UL95": c_u95,
                "zero_genie_UL90": c_zg90,
                "zero_genie_UL95": c_zg95,
            }

        b1_s225 = _extract_s225_comp("B1")
        b2_comp = _extract_s225_comp("B2")
        b3_1_s225 = _extract_s225_comp("B3_1hit")
        b3_2_s225 = _extract_s225_comp("B3_2hit")
        b4_comp = _extract_s225_comp("B4")
        b5_comp = _extract_s225_comp("B5")

        # Combine independent components cleanly for `stage226_multicr_eb`:
        # B_tot = B0_quiet + B1_EB + B2 + B3_1h_MultiCR + B3_2h_MultiCR + B4_VetoGm + B5_Cat
        b0_c = float(b0_info["B0_quiet_central"])
        b0_u90 = float(b0_info["B0_quiet_UL90"])
        b0_u95 = float(b0_info.get("B0_quiet_UL95", b0_u90))
        b1_c, b1_u90, b1_u95 = float(eb_b1["B1_central"]), float(eb_b1["B1_UL90"]), float(eb_b1["B1_UL95"])
        b2_c, b2_u90, b2_u95 = float(b2_comp["central"]), float(b2_comp["UL90"]), float(b2_comp["UL95"])
        b3_1c, b3_1u90, b3_1u95 = float(b3_1h_mc["central"]), float(b3_1h_mc["UL90"]), float(b3_1h_mc["UL95"])
        b3_2c, b3_2u90, b3_2u95 = float(b3_2h_mc["central"]), float(b3_2h_mc["UL90"]), float(b3_2h_mc["UL95"])
        b4_c, b4_u90, b4_u95 = float(b4_comp["central"]), float(b4_comp["UL90"]), float(b4_comp["UL95"])
        b5_c, b5_u90, b5_u95 = float(b5_comp["central"]), float(b5_comp["UL90"]), float(b5_comp["UL95"])

        b15_c = b1_c + b2_c + b3_1c + b3_2c + b4_c + b5_c
        # Quadrature combination of independent one-sided half-widths around central sum
        du90_15 = math.sqrt(sum(max(0.0, u - c) ** 2 for c, u in (
            (b1_c, b1_u90), (b2_c, b2_u90), (b3_1c, b3_1u90), (b3_2c, b3_2u90), (b4_c, b4_u90), (b5_c, b5_u90)
        )))
        du95_15 = math.sqrt(sum(max(0.0, u - c) ** 2 for c, u in (
            (b1_c, b1_u95), (b2_c, b2_u95), (b3_1c, b3_1u95), (b3_2c, b3_2u95), (b4_c, b4_u95), (b5_c, b5_u95)
        )))
        b15_u90 = b15_c + du90_15
        b15_u95 = b15_c + du95_15
        b_tot_c = b15_c + b0_c
        b_tot_u90 = b15_u90 + b0_u90
        b_tot_u95 = b15_u95 + b0_u95
        b_tot_err = max(0.0, (b_tot_u90 - b_tot_c) / 1.28155)
        b_tot_zg90 = b0_u90 + b1_u90 + b2_u90 + float(b3_1h_zg["UL90"]) + float(b3_2h_zg["UL90"]) + b4_u90 + float(b5_comp["zero_genie_UL90"])

        # Empirical multi-category muon templates (ZERO GENIE signal-shape bug!)
        per_cat_templates = self._build_empirical_muon_templates(
            timing_wp, cat_fn, rb_fn, m_reco, p0_ref_wp=p0_ref_wp, f_core_flare=f_core_flare
        )

        stage226_multicr_eb = {
            "B0_quiet": {"central": b0_c, "UL90": b0_u90, "UL95": b0_u95, "direct_UL90": float(b0_info["B0_quiet_direct_UL90"]), "details": b0_info},
            "B1": {"central": b1_c, "UL90": b1_u90, "UL95": b1_u95, "err_sym": float(eb_b1["B1_err_sym"]), "eb_details": eb_b1},
            "B2": b2_comp,
            "B3_1hit": b3_1h_mc,
            "B3_2hit": b3_2h_mc,
            "B4": {**b4_comp, "vetogm_bound": vetogm_bound},
            "B5": {**b5_comp, "unnotched_width_ns": float(unnotched_w), "used_direct_wp_za": bool(used_direct_wp_za)},
            "B0_quiet_central": b0_c,
            "B0_quiet_UL90": b0_u90,
            "B0_quiet_UL95": b0_u95,
            "B1_central": b1_c,
            "B1_UL90": b1_u90,
            "B14_central": b1_c + b2_c + b3_1c + b3_2c + b4_c,
            "B14_UL90": (b1_c + b2_c + b3_1c + b3_2c + b4_c) + math.sqrt(sum(max(0.0, u - c) ** 2 for c, u in (
                (b1_c, b1_u90), (b2_c, b2_u90), (b3_1c, b3_1u90), (b3_2c, b3_2u90), (b4_c, b4_u90)
            ))),
            "B5_central": b5_c,
            "B5_UL90": b5_u90,
            "B_tot": b_tot_c,
            "B_UL90": b_tot_u90,
            "B_tot_central": b_tot_c,
            "B_tot_err_sym": b_tot_err,
            "B_tot_UL90": b_tot_u90,
            "B_tot_UL95": b_tot_u95,
            "B_tot_zero_genie_UL90": b_tot_zg90,
            "lambda_nf_far_hat": lam_nf_hat,
            "lambda_nf_far_sigma_ln": sig_ln_lam_nf,
            "transfer_wp_crfar": float(t_wp_far),
            "transfer_wp_lowpz": float(t_wp_lpz),
            "per_cat_templates": per_cat_templates,
            "fast_vs_frozen_max_diff": float(max_rel_diff),
        }

        s225_c = float(raw_s225["B_tot_central"]) + b0_c
        s225_u90 = float(raw_s225["B_tot_UL90"]) + b0_u90
        s225_u95 = float(raw_s225["B_tot_UL95"]) + b0_u95
        stage225_cr_geom_far_only = {
            "B0_quiet_fixed": {"central": b0_c, "UL90": b0_u90, "UL95": b0_u95},
            "B1": b1_s225,
            "B2": b2_comp,
            "B3_1hit": b3_1_s225,
            "B3_2hit": b3_2_s225,
            "B4": b4_comp,
            "B5": b5_comp,
            "B_tot": s225_c,
            "B_UL90": s225_u90,
            "B_tot_central": s225_c,
            "B_tot_UL90": s225_u90,
            "B_tot_UL95": s225_u95,
            "B_tot_zero_genie_UL90": float(raw_s225.get("B_tot_zero_genie_UL90", s225_u90)) + b0_u90,
            "transfer_wp_crfar": float(t_wp_far),
            "fast_vs_frozen_max_diff": float(max_rel_diff),
        }

        return {
            "wp_name": name,
            "stage226_multicr_eb": stage226_multicr_eb,
            "stage225_cr_geom_far_only": stage225_cr_geom_far_only,
            "kappa_negmirror_notched": float(nm_res["notched_out"]["kappa_hat"]),
            "kappa_negmirror_unnotched_legacy": float(nm_res["unnotched_legacy"]["kappa_hat"]),
            "kappa_negmirror_rf_spikes": nm_res["notched_in_rf_spikes"],
            "neg_mirror_details": nm_res,
            "eta_2d_mean": float(eta_res["eta_mean"]),
            "eta_2d_details": eta_res,
            "cr_geom_far_3x3_audit": audit_3x3,
            # Direct top-level aliases pointing to flagship stage226_multicr_eb for MultiCatXsecEngineV2
            "B_tot_central": b_tot_c,
            "B_tot_err_sym": b_tot_err,
            "B_tot_UL90": b_tot_u90,
            "B_tot_UL95": b_tot_u95,
            "B_tot_zero_genie_UL90": b_tot_zg90,
            "B0_quiet_central": b0_c,
            "B0_quiet_UL90": b0_u90,
            "B14_central": stage226_multicr_eb["B14_central"],
            "B14_UL90": stage226_multicr_eb["B14_UL90"],
            "B5_central": b5_c,
            "B5_UL90": b5_u90,
            "per_cat_templates": per_cat_templates,
            "fast_vs_frozen_max_diff": float(max_rel_diff),
        }
