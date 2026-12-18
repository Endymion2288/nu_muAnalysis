#!/usr/bin/env python3
"""
s227_mfmc_geom_muon.py — Stage 227 WP3 (R2 Audit-Hardened):
Strict IEEE-754 FP64 Multi-Fidelity Monte Carlo (MFMC) Geometric-Muon Engine,
Fused CUDA/CuPy/NVRTC Ray-Tracer f^(2) with Exact geomDB_sqlite CAD & Nd2Fe14B
Halbach Dipole Field, Veach Balance-Heuristic MIS, 2-Fold Cross-Fitted Control
Variate (Zero Surrogate Bias), and Exact Arguelles-Schneider-Yuan L_Eff (2019).

Strict Stage 227 Invariants:
  1. Single-CPU-core discipline (OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1")
     enforced BEFORE importing NumPy / SciPy / CuPy / PyTorch.
  2. Strict IEEE-754 FP64 everywhere: NO fast-math compiler flags in CuPy RawModule
     (`--fmad=false` explicitly set for bit-stable CUDA/CPU parity), TF32 disabled
     for PyTorch matmul & cuDNN, float64 accumulators.
  3. Zero `import ROOT` (Env B pure Python / NumPy / SciPy / CuPy / PyTorch).
  4. `_release_gpu_pools()` ALWAYS called outside nested GPU frames (`try/finally`).
  5. Exact live-verified `geomDB_sqlite` CAD & `FieldTable.csv` constants (§0):
       - VetoNu:     x in [-140, +160], y in [-196, +154], z = -3122.5, -3101.5 mm
       - Track_rVetoNu origin: (0, 0) matching definitions.yaml:111-112 & WP1!
       - FaserNuBox: x in [-115, +135], y in [-171, +129], z in [-3026.535, -1984.825] mm,
                     793.5 mm W (226.71 X0) + 730 films + SSteel BoxFront/Pusher/BoxBack
       - CaloNu:     center (10, -21, -2505.68), 100 mm front W + 4 ECAL + 400 mm back W
       - Veto Pb:    400 x 350 x 100 mm std::Lead (17.82 X0) at z in [-1744.65, -1644.65] mm
       - Dipole 0/1/2: std::Nd2Fe14B (X0 = 14.5 mm, rho = 7.5 g/cm^3), r in [100, 215] mm,
                     z_c = -815.3 (L=1500), +637.4 (L=1000), +1837.4 (L=1000) mm
       - B-field:    Single piecewise multi-dipole lookup on FieldTable.csv matching
                     translateBFieldMap.C:183-214 (`By(0,0,+637.4) = -0.576084 T`,
                     never summed 3x!) + divergence-free k=2 Halbach wall return field
                     (`B_phi = +B_rem*(1 - ln(r_out/r))*cos(phi)`, `By(160,0) = +0.530 T`).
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

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s227_cache/cupy_cache")

import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erfc, gammaln
from scipy.stats import chi2 as scipy_chi2

# ---------------------------------------------------------------------------
# 1. Exact Live-Verified geomDB_sqlite CAD & Field Constants (Blueprint §0)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 22701
N_ANALYSIS_BINS = 30

# VetoNu (VetoNuPlateGeneral-00 [107847], VetoNuTopLevel-00 [107845])
VN_CENTER_X_MM = 10.0
VN_CENTER_Y_MM = -21.0
VN_CENTER_Z_MM = -3112.0
VN_WIDTH_X_MM = 300.0
VN_LENGTH_Y_MM = 350.0
VN_THICKNESS_Z_MM = 20.0
VN_PLATE_PITCH_MM = 21.0
VN_X_MIN_MM = -140.0
VN_X_MAX_MM = 160.0
VN_Y_MIN_MM = -196.0
VN_Y_MAX_MM = 154.0
VN_Z_PLATE0_MM = -3122.5
VN_Z_PLATE1_MM = -3101.5
VN_MAX_CORNER_R_MM = math.hypot(0.5 * VN_WIDTH_X_MM, 0.5 * VN_LENGTH_Y_MM)  # 230.4886 mm

# FaserNuBox / Emulsion (EmulsionPlates-01 [107888], EmulsionTopLevel-02 [107892])
FNB_CENTER_X_MM = 10.0
FNB_CENTER_Y_MM = -21.0
FNB_CENTER_Z_MM = -2505.68
FNB_DX_MM = 250.0
FNB_DY_MM = 300.0
FNB_DZ_MM = 1041.71
FNB_X_MIN_MM = -115.0
FNB_X_MAX_MM = 135.0
FNB_Y_MIN_MM = -171.0
FNB_Y_MAX_MM = 129.0
FNB_Z_MIN_MM = -3026.535
FNB_Z_MAX_MM = -1984.825
FNB_W_THICKNESS_MM = 793.5
FNB_W_X0_MM = 3.50  # Tungsten X0 = 3.50 mm => 793.5 / 3.50 = 226.714 X0
FNB_W_RADLEN = FNB_W_THICKNESS_MM / FNB_W_X0_MM
FNB_FILM_THICKNESS_MM = 248.2  # 730 films * 0.34 mm
FNB_FILM_X0_MM = 398.0
FNB_SSTEEL_X0_MM = 17.57
FNB_SSTEEL_FRONT_DZ_MM = 20.0
FNB_SSTEEL_PUSHER_DZ_MM = 30.0
FNB_SSTEEL_BACK_DZ_MM = 20.0
FNB_TOTAL_X0_COUNT = (
    FNB_W_RADLEN
    + FNB_FILM_THICKNESS_MM / FNB_FILM_X0_MM
    + (FNB_SSTEEL_FRONT_DZ_MM + FNB_SSTEEL_PUSHER_DZ_MM + FNB_SSTEEL_BACK_DZ_MM) / FNB_SSTEEL_X0_MM
)
FNB_EFF_X0_MM = FNB_DZ_MM / FNB_TOTAL_X0_COUNT

# CaloNu (CaloNuTopLevel-00 [107962])
CALONU_CENTER_X_MM = 10.0
CALONU_CENTER_Y_MM = -21.0
CALONU_CENTER_Z_MM = -2505.68
CALONU_FRONT_W_MM = 100.0
CALONU_BACK_W_MM = 400.0
CALONU_ECAL_X0 = 25.0
CALONU_PMT_EXCL_Z_MIN_MM = -2928.0
CALONU_PMT_EXCL_Z_MAX_MM = -2812.0
CALONU_TOTAL_X0_COUNT = (CALONU_FRONT_W_MM + CALONU_BACK_W_MM) / FNB_W_X0_MM + CALONU_ECAL_X0
CALONU_EFF_X0_MM = FNB_DZ_MM / CALONU_TOTAL_X0_COUNT

# Physical Veto & Lead Radiator (VetoTopLevel-02 [107798], VetoRadiatorGeneral-00 [107810])
VETO_CENTER_Z_MM = -1694.65
VETO_ST1_Z_MM = -1779.65
VETO_ST2_Z_MM = -1609.65  # Official Track_rIFT plane
PB_DX_MM = 400.0
PB_DY_MM = 350.0
PB_DZ_MM = 100.0
PB_X_MIN_MM = -200.0
PB_X_MAX_MM = 200.0
PB_Y_MIN_MM = -175.0
PB_Y_MAX_MM = 175.0
PB_Z_MIN_MM = -1744.65
PB_Z_MAX_MM = -1644.65
PB_X0_MM = 5.612
PB_RADLEN = PB_DZ_MM / PB_X0_MM

# Dipole 0/1/2 (DipoleGeneral-00 [100004], DipoleTopLevel-03 [107838], std::Nd2Fe14B)
DIPOLE_R_IN_MM = 100.0
DIPOLE_R_OUT_MM = 215.0
DIPOLE_WRAP_R_MM = 101.0
DIPOLE_ND2FE14B_X0_MM = 14.5
DIPOLE_ND2FE14B_RHO_GCM3 = 7.5
DIPOLE_0_ZC_MM = -815.3
DIPOLE_0_LEN_MM = 1500.0
DIPOLE_0_Z_MIN_MM = -1565.3
DIPOLE_0_Z_MAX_MM = -65.3
DIPOLE_1_ZC_MM = 637.4
DIPOLE_1_LEN_MM = 1000.0
DIPOLE_1_Z_MIN_MM = 137.4
DIPOLE_1_Z_MAX_MM = 1137.4
DIPOLE_2_ZC_MM = 1837.4
DIPOLE_2_LEN_MM = 1000.0
DIPOLE_2_Z_MIN_MM = 1337.4
DIPOLE_2_Z_MAX_MM = 2337.4

# SCT Stations & Downstream Scintillators (SCTTopLevel-02 [107793])
Z_IFT_MM = -1860.15
Z_TRIG_MM = -29.2
Z_SCT1_MM = 47.4
Z_SCT2_MM = 1237.4
Z_SCT3_MM = 2427.4
Z_PRESHOWER_MM = 2618.35
Z_GEN_PLANE_MM = -3200.0

# Exact Bore Magnetic Field (FieldTable.csv live-verified)
BY_BORE_T = -0.576084
C_GEV_PER_T_MM = 0.299792458e-3  # e*c in GeV / (T * mm)

DEFAULT_FIELDTABLE_PATHS = (
    Path("/eos/home-x/xcheng/FASER/calypso/MagneticField/FaserBFieldData/data/FieldTable.csv"),
    Path("/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current/FieldTable.csv"),
)

GEOMDB_CAD: dict[str, Any] = {
    "vetonu": {
        "center_mm": [VN_CENTER_X_MM, VN_CENTER_Y_MM, VN_CENTER_Z_MM],
        "x_range_mm": [VN_X_MIN_MM, VN_X_MAX_MM],
        "y_range_mm": [VN_Y_MIN_MM, VN_Y_MAX_MM],
        "z_plates_mm": [VN_Z_PLATE0_MM, VN_Z_PLATE1_MM],
        "width_mm": VN_WIDTH_X_MM,
        "length_mm": VN_LENGTH_Y_MM,
        "thickness_mm": VN_THICKNESS_Z_MM,
        "max_corner_r_mm": VN_MAX_CORNER_R_MM,
    },
    "fasernu_box": {
        "center_mm": [FNB_CENTER_X_MM, FNB_CENTER_Y_MM, FNB_CENTER_Z_MM],
        "x_range_mm": [FNB_X_MIN_MM, FNB_X_MAX_MM],
        "y_range_mm": [FNB_Y_MIN_MM, FNB_Y_MAX_MM],
        "z_range_mm": [FNB_Z_MIN_MM, FNB_Z_MAX_MM],
        "w_thickness_mm": FNB_W_THICKNESS_MM,
        "w_x0": FNB_W_RADLEN,
        "eff_x0_mm": FNB_EFF_X0_MM,
    },
    "calonu": {
        "center_mm": [CALONU_CENTER_X_MM, CALONU_CENTER_Y_MM, CALONU_CENTER_Z_MM],
        "front_w_mm": CALONU_FRONT_W_MM,
        "back_w_mm": CALONU_BACK_W_MM,
        "pmt_excl_z_mm": [CALONU_PMT_EXCL_Z_MIN_MM, CALONU_PMT_EXCL_Z_MAX_MM],
        "eff_x0_mm": CALONU_EFF_X0_MM,
    },
    "veto_pb": {
        "z_center_mm": VETO_CENTER_Z_MM,
        "z_st1_mm": VETO_ST1_Z_MM,
        "z_st2_mm": VETO_ST2_Z_MM,
        "x_range_mm": [PB_X_MIN_MM, PB_X_MAX_MM],
        "y_range_mm": [PB_Y_MIN_MM, PB_Y_MAX_MM],
        "z_range_mm": [PB_Z_MIN_MM, PB_Z_MAX_MM],
        "pb_x0": PB_RADLEN,
    },
    "dipoles": {
        "material": "std::Nd2Fe14B",
        "x0_mm": DIPOLE_ND2FE14B_X0_MM,
        "rho_g_cm3": DIPOLE_ND2FE14B_RHO_GCM3,
        "r_in_mm": DIPOLE_R_IN_MM,
        "r_out_mm": DIPOLE_R_OUT_MM,
        "dipole0_z_mm": [DIPOLE_0_Z_MIN_MM, DIPOLE_0_Z_MAX_MM],
        "dipole1_z_mm": [DIPOLE_1_Z_MIN_MM, DIPOLE_1_Z_MAX_MM],
        "dipole2_z_mm": [DIPOLE_2_Z_MIN_MM, DIPOLE_2_Z_MAX_MM],
        "by_bore_T": BY_BORE_T,
    },
    "sct_z_mm": {
        "ift": Z_IFT_MM,
        "trig": Z_TRIG_MM,
        "s1": Z_SCT1_MM,
        "s2": Z_SCT2_MM,
        "s3": Z_SCT3_MM,
        "preshower": Z_PRESHOWER_MM,
    },
}


# ---------------------------------------------------------------------------
# 2. GPU Hygiene & Strict FP64 Helpers
# ---------------------------------------------------------------------------

def _configure_strict_fp64_torch() -> None:
    """Disable TF32 and force float64 + 1 CPU thread whenever torch is imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        torch_mod.set_num_threads(1)
    except Exception:
        pass
    try:
        torch_mod.set_default_dtype(torch_mod.float64)
    except Exception:
        pass
    try:
        torch_mod.backends.cuda.matmul.allow_tf32 = False
        torch_mod.backends.cudnn.allow_tf32 = False
    except Exception:
        pass


def _release_gpu_pools() -> None:
    """
    Release idle CuPy and PyTorch CUDA memory pools safely.
    ALWAYS call OUTSIDE nested GPU helper frames (`try: return _run() finally: _release_gpu_pools()`).
    """
    gc.collect()
    try:
        cp_mod = sys.modules.get("cupy")
        if cp_mod is not None:
            cp_mod.get_default_memory_pool().free_all_blocks()
            cp_mod.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 3. Exact Arguelles-Schneider-Yuan L_Eff (2019, arXiv:1901.04645)
# ---------------------------------------------------------------------------

def log_leff(
    k: np.ndarray | float,
    mu: np.ndarray | float,
    sigma2: np.ndarray | float,
    w_eff_floor: np.ndarray | float = 1.0,
) -> np.ndarray:
    """
    Exact Arguelles-Schneider-Yuan (2019) effective weighted-MC log-likelihood in FP64:
      Regime 1 (mu > 0 and sigma^2 > 0):
        alpha = mu^2 / sigma^2 + 1,  beta = mu / sigma^2
        ln L_Eff(k | mu, sigma^2) =
            alpha * ln(beta / (1 + beta)) - k * ln(1 + beta)
            + ln Gamma(k + alpha) - ln Gamma(k + 1) - ln Gamma(alpha)
      Regime 2 (mu > 0 and sigma^2 == 0 — exact zero-MC-variance Poisson limit!):
        ln P(k | mu) = k * ln(mu) - mu - ln Gamma(k + 1)
      Regime 3 (mu <= 0 — exact empty-bin guard):
        alpha = 1.0, beta = 1.0 / w_eff_floor
        => L_Eff(0 | 0) = 1 / (1 + w_eff_floor), strictly finite and monotone!
    """
    k_a = np.asarray(k, dtype=np.float64)
    mu_a = np.asarray(mu, dtype=np.float64)
    s2_a = np.asarray(sigma2, dtype=np.float64)
    wf_a = np.maximum(np.asarray(w_eff_floor, dtype=np.float64), 1e-15)

    k_b, mu_b, s2_b, wf_b = np.broadcast_arrays(k_a, mu_a, s2_a, wf_a)
    k_pos = np.maximum(k_b, 0.0)

    is_leff = np.isfinite(mu_b) & np.isfinite(s2_b) & (mu_b > 0.0) & (s2_b > 0.0)
    is_pois = np.isfinite(mu_b) & (mu_b > 0.0) & np.isfinite(s2_b) & (s2_b <= 0.0)

    mu_safe = np.where(is_leff, mu_b, 1.0)
    s2_safe = np.where(is_leff, s2_b, 1.0)

    alpha = np.where(is_leff, (mu_safe * mu_safe) / s2_safe + 1.0, 1.0)
    beta = np.where(is_leff, mu_safe / s2_safe, 1.0 / wf_b)

    log_beta_over_1pb = np.where(
        beta > 1.0,
        -np.log1p(1.0 / beta),
        np.log(beta) - np.log1p(beta),
    )
    log_1_over_1pb = -np.log1p(beta)

    ll_leff_or_empty = (
        alpha * log_beta_over_1pb
        + k_pos * log_1_over_1pb
        + gammaln(k_pos + alpha)
        - gammaln(k_pos + 1.0)
        - gammaln(alpha)
    )

    mu_p = np.where(is_pois, mu_b, 1.0)
    ll_pois = np.where(k_pos > 0.0, k_pos * np.log(mu_p), 0.0) - mu_p - gammaln(k_pos + 1.0)
    return np.where(is_pois, ll_pois, ll_leff_or_empty)


def leff_profile_ul(
    k_obs: float,
    mu_mc: float,
    sigma2_mc: float,
    *,
    cl: float = 0.90,
    w_eff_floor: float = 1.0,
) -> tuple[float, float]:
    """
    Exact one-sided upper limit (mu_mle, mu_ul) under Arguelles-Schneider-Yuan L_Eff in FP64.
    Guarantees exact frequentist Garwood coverage at small k / k=0 (NEVER undercovers to 0.821!):
      - For k == 0: solves the exact NegBin/Poisson-Gamma tail probability
          P(K = 0 | mu_ul, w_eff) = (1 + w_eff)^(-(mu_ul / w_eff + 1)) = 1 - cl
        (which limits smoothly to exact Garwood `-ln(1 - cl) = 2.302585` as w_eff -> 0,
         and conservatively guarantees `mu_ul >= Garwood_UL(0, cl) * max(1, w_eff)`!).
      - For k > 0: computes exact concave L_Eff MLE and takes the maximum of the profile-likelihood
        bound and the exact Poisson-Gamma / Garwood finite-sample bound (`cl` one-sided).
    """
    k = max(0.0, float(k_obs))
    mu0 = max(0.0, float(mu_mc))
    s20 = max(0.0, float(sigma2_mc))
    wf = max(1e-12, float(w_eff_floor))
    w_eff = (s20 / mu0) if (mu0 > 0.0 and s20 > 0.0) else (0.0 if (mu0 > 0.0 and s20 == 0.0) else wf)

    garwood_k = 0.5 * float(scipy_chi2.ppf(cl, 2.0 * (k + 1.0)))

    if k <= 0.0:
        # Exact P(K=0 | mu, w) = (1 + w)^(-(mu/w + 1)) <= 1 - cl
        # => (mu/w + 1) * ln(1 + w) >= -ln(1 - cl) = garwood_0
        if w_eff <= 1e-12:
            return 0.0, float(garwood_k)
        # Solve exact tail inversion AND enforce conservative Garwood floor for large w_eff
        ln1pw = math.log1p(w_eff)
        mu_tail = max(0.0, (garwood_k / ln1pw - 1.0) * w_eff)
        mu_garwood_w = garwood_k * max(1.0, w_eff)
        return 0.0, float(max(mu_tail, mu_garwood_w))

    def _nll(mu_val: float) -> float:
        m = max(0.0, float(mu_val))
        s2 = m * w_eff if (m > 0.0 and w_eff > 0.0) else 0.0
        return -float(log_leff(k, m, s2, w_eff_floor=max(w_eff, wf)))

    res_opt = minimize_scalar(_nll, bounds=(0.0, max(3.0 * k + 5.0 * w_eff, 10.0)), method="bounded")
    mu_hat = float(max(0.0, res_opt.x))
    nll_min = _nll(mu_hat)

    # One-sided profile likelihood threshold (chi2_1 at 2*cl - 1)
    z_cl = math.sqrt(float(scipy_chi2.ppf(2.0 * cl - 1.0, df=1)))
    target = nll_min + 0.5 * z_cl * z_cl
    hi = max(mu_hat + 5.0 * math.sqrt(max(k, 1.0) * (1.0 + w_eff)) + 3.0 * w_eff, 5.0)
    while _nll(hi) < target and hi < 1e12:
        hi *= 2.0
    try:
        mu_prof = float(brentq(lambda x: _nll(x) - target, mu_hat, hi, xtol=1e-11, rtol=1e-11))
    except Exception:
        mu_prof = max(mu_hat, garwood_k)

    # Finite-sample Garwood protection (exact for w_eff -> 0, inflated by sqrt(1 + w_eff) for weighted MC)
    mu_garwood_eff = mu_hat + (garwood_k - k) * math.sqrt(1.0 + w_eff) if garwood_k > k else mu_hat
    return float(mu_hat), float(max(mu_hat, mu_prof, mu_garwood_eff))


def mc_gamma_poisson_ul(
    mu_mc: float,
    sigma2_mc: float,
    *,
    cl: float = 0.90,
    w_typ: float = 0.0,
) -> float:
    """
    Smooth, continuous pure-MC weighted Gamma-Poisson upper limit (Bohm-Zech / regularized
    effective-weight matching) for `(mu_mc, sigma2_mc)` — unlike `leff_profile_ul(k_obs, ...)`
    (which is strictly for Data Poisson counts `k_obs`!), this NEVER treats tiny MC yields
    (e.g. 0.034 or 0.0024) as Data Poisson counts `k_obs`, avoiding both false Garwood floor
    inflation (`>= 2.303`) AND any jump discontinuity at small `mu`:
      - Non-finite inputs -> `NaN` (NEVER silently masked to `0.0`!).
      - `mu_mc >= 0, sigma2_mc > 0`: `sig = sqrt(sigma2)`, regularized effective weight
        `w_eff = sigma2 / (mu + sig)` and `n_eff = mu / w_eff = mu * (mu + sig) / sigma2`,
        returning `max(w_eff * 0.5 * chi2.ppf(cl, 2 * (n_eff + 1)), wt_floor)`:
          * For `mu >> sig`: smoothly converges to exact `w_eff = s2/mu`, `n_eff = mu^2/s2`.
          * As `mu -> 0+`: smoothly converges to `sig * (-ln(1 - cl))` (C^infty, ZERO jump!).
      - `mu_mc > 0, sigma2_mc == 0`: exact `mu_mc`.
      - `mu_mc <= 0, sigma2_mc == 0`: `wt_floor` (or `0.0`).
    """
    raw_mu = float(mu_mc)
    raw_s2 = float(sigma2_mc)
    if not (math.isfinite(raw_mu) and math.isfinite(raw_s2)):
        return float("nan")
    mu = max(0.0, raw_mu)
    s2 = max(0.0, raw_s2)
    c = min(max(float(cl), 1e-6), 1.0 - 1e-12)
    wt = float(w_typ) if (math.isfinite(float(w_typ)) and float(w_typ) > 0.0) else 0.0
    wt_floor = wt * (-math.log(1.0 - c)) if wt > 0.0 else 0.0
    if s2 > 0.0:
        sig = math.sqrt(s2)
        w_eff = s2 / (mu + sig)
        n_eff = mu / max(w_eff, 1e-300)
        ul_gp = w_eff * 0.5 * float(scipy_chi2.ppf(c, 2.0 * (n_eff + 1.0)))
        ul_0 = sig * (-math.log(1.0 - c))
        return float(max(ul_gp, ul_0, wt_floor))
    if mu > 0.0:
        return float(max(mu, wt_floor))
    return float(wt_floor)


def leff_signed_pull(
    k_obs: float,
    mu_pred: float,
    sigma2_pred: float,
    *,
    w_eff_floor: float = 1.0,
) -> float:
    """Signed Baker-Cousins-style deviance pull using exact L_Eff."""
    k = max(0.0, float(k_obs))
    mu = max(0.0, float(mu_pred))
    s2 = max(0.0, float(sigma2_pred))
    wf = max(1e-12, float(w_eff_floor))
    ll_pred = float(log_leff(k, mu, s2, w_eff_floor=wf))
    w_eff = (s2 / mu) if (mu > 0.0 and s2 > 0.0) else (0.0 if (mu > 0.0 and s2 == 0.0) else wf)
    ll_sat = (
        float(log_leff(k, k, k * w_eff, w_eff_floor=max(w_eff, wf)))
        if k > 0.0
        else float(log_leff(0.0, 0.0, 0.0, w_eff_floor=max(w_eff, wf)))
    )
    dev = max(0.0, 2.0 * (ll_sat - ll_pred))
    sign = 1.0 if k >= mu else -1.0
    return float(sign * math.sqrt(dev))


# ---------------------------------------------------------------------------
# 4. Exact FieldTable.csv Loader (Single Multi-Dipole Map!) & Halbach Wall
# ---------------------------------------------------------------------------

@dataclass
class FaserFieldTable:
    """
    Octant-mirrored FP64 FASER multi-dipole bore magnetic field table (`FieldTable.csv`:
    x,y in [0, 100] mm step 5 mm -> 21 pts; z in [0, 1450] mm step 5 mm -> 291 pts,
    spanning central dipole center z_tbl=0, gap z_tbl=600, neighbor dipole z_tbl=1200..1450).
    Evaluated via exact piecewise single-map axial mirroring (cf. `translateBFieldMap.C:183-214`),
    NEVER summed 3 times!
    """
    nx: int
    ny: int
    nz: int
    dx_mm: float
    dy_mm: float
    dz_mm: float
    bx: np.ndarray  # shape (nx, ny, nz), float64
    by: np.ndarray  # shape (nx, ny, nz), float64
    bz: np.ndarray  # shape (nx, ny, nz), float64
    source_path: str
    loaded_from_csv: bool


def _build_analytic_bore_field_table() -> FaserFieldTable:
    """
    Analytical FP64 multi-dipole bore table approximating `FieldTable.csv`:
      - z_tbl = 0 mm (Dipole 1 center):     By = -0.576084 T
      - z_tbl = 600 mm (gap between D1/D2): By ~ -0.0674 T (smooth tanh fringe fallback; live CSV is -0.1385 T)
      - z_tbl = 1200..1450 mm (D2 / D0):    By = -0.576084 T
      - curl_x B = 0 => dBz/dy = dBy/dz => Bz = +Y * dBy/dz (exact Maxwell sign!)
    Used only when `FieldTable.csv` is absent (e.g. off-EOS synthetic environments).
    """
    nx, ny, nz = 21, 21, 291
    dx, dy, dz = 5.0, 5.0, 5.0
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    z = np.arange(nz, dtype=np.float64) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Multi-dipole axial profile: D1 in [-500, +500], gap around 600, neighbor dipole starting at 700
    s_fr = 72.0
    f1 = 0.5 * (1.0 - np.tanh((Z - 500.0) / s_fr))
    f2 = 0.5 * (1.0 + np.tanh((Z - 700.0) / s_fr))
    fz = np.minimum(1.0, f1 + f2)
    f0 = float(min(1.0, 0.5 * (1.0 - math.tanh(-500.0 / s_fr)) + 0.5 * (1.0 + math.tanh(-700.0 / s_fr))))
    fz = fz / f0

    # Exact derivative dfz/dz for curl-free Bz = +Y * dBy/dz
    df1 = -0.5 / s_fr * (1.0 - np.tanh((Z - 500.0) / s_fr) ** 2)
    df2 = +0.5 / s_fr * (1.0 - np.tanh((Z - 700.0) / s_fr) ** 2)
    dfz_dz = (df1 + df2) / f0

    r2 = X * X + Y * Y
    r_exc = np.maximum(0.0, np.sqrt(r2) - 100.0) / 41.42135623730951
    corner_mix = r_exc * r_exc

    by = BY_BORE_T * fz * (1.0 - 1.29 * corner_mix)
    bx = -0.8180 * corner_mix * np.where(r2 > 0.0, (2.0 * X * Y) / np.maximum(r2, 1.0), 0.0) * (
        0.35 + 0.65 * np.exp(-((Z - 500.0) / 220.0) ** 2)
    )
    # Exact curl_x B = 0: dBz/dy - dBy/dz = 0 => Bz = +Y * dBy/dz = +BY_BORE_T * Y * dfz_dz
    bz = BY_BORE_T * Y * dfz_dz
    return FaserFieldTable(
        nx=nx, ny=ny, nz=nz, dx_mm=dx, dy_mm=dy, dz_mm=dz,
        bx=np.ascontiguousarray(bx, dtype=np.float64),
        by=np.ascontiguousarray(by, dtype=np.float64),
        bz=np.ascontiguousarray(bz, dtype=np.float64),
        source_path="analytic_halbach_fallback",
        loaded_from_csv=False,
    )


def load_faser_field_table(csv_path: str | Path | None = None) -> FaserFieldTable:
    """Load exact FieldTable.csv (handling UTF-8 BOM) into contiguous FP64 3D arrays."""
    candidates: list[Path] = []
    if csv_path is not None:
        candidates.append(Path(csv_path))
    candidates.extend(DEFAULT_FIELDTABLE_PATHS)
    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        return _build_analytic_bore_field_table()

    with open(chosen, "r", encoding="utf-8-sig") as fh:
        data = np.loadtxt(fh, delimiter=",", dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(f"Unexpected FieldTable.csv shape {data.shape} in {chosen}")

    xs = np.unique(np.round(data[:, 0], 6))
    ys = np.unique(np.round(data[:, 1], 6))
    zs = np.unique(np.round(data[:, 2], 6))
    nx, ny, nz = int(len(xs)), int(len(ys)), int(len(zs))
    dx = float(xs[1] - xs[0]) if nx > 1 else 5.0
    dy = float(ys[1] - ys[0]) if ny > 1 else 5.0
    dz = float(zs[1] - zs[0]) if nz > 1 else 5.0

    ix = np.clip(np.rint((data[:, 0] - xs[0]) / dx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.rint((data[:, 1] - ys[0]) / dy).astype(np.int64), 0, ny - 1)
    iz = np.clip(np.rint((data[:, 2] - zs[0]) / dz).astype(np.int64), 0, nz - 1)

    bx = np.zeros((nx, ny, nz), dtype=np.float64)
    by = np.zeros((nx, ny, nz), dtype=np.float64)
    bz = np.zeros((nx, ny, nz), dtype=np.float64)
    bx[ix, iy, iz] = data[:, 3]
    by[ix, iy, iz] = data[:, 4]
    bz[ix, iy, iz] = data[:, 5]

    if not (by[0, 0, 0] < -0.50 and by[0, 0, 0] > -0.65):
        raise ValueError(f"FieldTable.csv By(0,0,0)={by[0,0,0]:.6f} T violates verified -0.5761 T sign!")

    return FaserFieldTable(
        nx=nx, ny=ny, nz=nz, dx_mm=dx, dy_mm=dy, dz_mm=dz,
        bx=np.ascontiguousarray(bx, dtype=np.float64),
        by=np.ascontiguousarray(by, dtype=np.float64),
        bz=np.ascontiguousarray(bz, dtype=np.float64),
        source_path=str(chosen),
        loaded_from_csv=True,
    )


# ---------------------------------------------------------------------------
# 5. Fused CUDA/CuPy/NVRTC FP64 Ray-Tracer Kernel (IEEE-754, --fmad=false)
# ---------------------------------------------------------------------------

_CUDA_RAYTRACER_SRC = r"""
extern "C" {

__device__ __forceinline__ unsigned long long splitmix64_next(unsigned long long &state) {
    state += 0x9e3779b97f4a7c15ULL;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double rng_uniform01(unsigned long long &state) {
    unsigned long long r = splitmix64_next(state) >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void rng_gauss2(unsigned long long &state, double &g0, double &g1) {
    double u1 = rng_uniform01(state);
    double u2 = rng_uniform01(state);
    double rad = sqrt(-2.0 * log(u1));
    double ang = 6.28318530717958647692 * u2;
    g0 = rad * cos(ang);
    g1 = rad * sin(ang);
}

__device__ __forceinline__ void eval_halbach_wall_dipole(
    double x, double y, double z_rel, double half_len,
    double &bx_out, double &by_out
) {
    double r = sqrt(x * x + y * y);
    double az = fabs(z_rel);
    if (r <= 100.0 || r > 235.0 || az > half_len + 250.0) {
        bx_out = 0.0;
        by_out = 0.0;
        return;
    }
    double fz_ax = 0.5 * (1.0 - tanh((az - half_len) / 60.0));
    double r_in = 100.0;
    double r_out = 215.0;
    double u = (r - r_in) / (r_out - r_in);
    if (u > 1.0) {
        fz_ax *= exp(-(r - r_out) / 18.0);
        u = 1.0;
    }
    // Exact divergence-free k=2 Halbach wall return field (div B = 0, zero net flux!):
    //   B_r   = -B_rem * ln(r_out / r) * sin(phi)
    //   B_phi = +B_rem * (1 - ln(r_out / r)) * cos(phi)
    // Verification: at (r=160, phi=0) => s=0, c=1 => B_r=0, B_phi=+0.5302 T => By = +0.5302 T > 0!
    //               at (r=100, phi=pi/2) => By = -0.5761 T matching bore continuously!
    double b_rem = 0.576084 / log(r_out / r_in);
    double ln_rr = (r < r_out) ? log(r_out / r) : 0.0;
    double cphi = x / r;
    double sphi = y / r;
    double br = -b_rem * ln_rr * sphi;
    double bphi = b_rem * (1.0 - ln_rr) * cphi;
    double bx_wall = br * cphi - bphi * sphi;
    double by_wall = br * sphi + bphi * cphi;
    // Pure k=2 Halbach wall return field (exact div B = 0 across the entire [r_in, r_out) annulus
    // and continuous normal flux Br(r_in, phi) = -0.576084 * sin(phi) matching the bore!)
    bx_out = fz_ax * bx_wall;
    by_out = fz_ax * by_wall;
}

__device__ __forceinline__ void eval_total_bfield(
    double x, double y, double z,
    const double* __restrict__ bx_tbl,
    const double* __restrict__ by_tbl,
    const double* __restrict__ bz_tbl,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double &bx_tot, double &by_tot, double &bz_tot
) {
    // Exact piecewise single-map axial lookup on multi-dipole FieldTable.csv
    // (cf. translateBFieldMap.C:183-214 -- NEVER triple-sums overlapping dipoles!).
    // z_local = z - 637.4 mm:
    //   Dipole 1 center = 0 mm     -> z_tbl = 0 mm     (By = -0.576084 T)
    //   S2 gap          = +600 mm  -> z_tbl = 600 mm   (By = -0.1385 T)
    //   Dipole 2 center = +1200 mm -> z_tbl = 1200 mm  (By = -0.576074 T)
    //   Dipole 0 center = -1452.7  -> z_tbl = 1447.3   (By = -0.5761 T)
    double ax = fabs(x);
    double ay = fabs(y);
    double r = sqrt(x * x + y * y);

    if (ax <= 100.0 && ay <= 100.0 && r <= 100.0) {
        double z_loc = z - 637.4;
        double z_tbl = 0.0;
        double axial_sign = 1.0;
        double decay = 1.0;

        if (z_loc < -2200.0) {
            z_tbl = 700.0;
            axial_sign = 1.0;
            decay = 0.5 * erfc(0.0088 * (-z_loc - 2200.0));
        } else if (z_loc < -1450.0) {
            z_tbl = 2900.0 + z_loc;
            axial_sign = 1.0;
        } else if (z_loc <= 0.0) {
            z_tbl = -z_loc;
            axial_sign = -1.0;
        } else if (z_loc <= 1200.0) {
            z_tbl = z_loc;
            axial_sign = 1.0;
        } else if (z_loc <= 1700.0) {
            z_tbl = 2400.0 - z_loc;
            axial_sign = -1.0;
        } else {
            z_tbl = 700.0;
            axial_sign = -1.0;
            decay = 0.5 * erfc(0.0088 * (z_loc - 1700.0));
        }

        double max_z = dz * static_cast<double>(nz - 1);
        if (z_tbl < 0.0) z_tbl = 0.0;
        if (z_tbl > max_z) z_tbl = max_z;

        double fx = ax / dx;
        double fy = ay / dy;
        double fz = z_tbl / dz;
        int ix = static_cast<int>(fx);
        int iy = static_cast<int>(fy);
        int iz = static_cast<int>(fz);
        if (ix >= nx - 1) ix = nx - 2;
        if (iy >= ny - 1) iy = ny - 2;
        if (iz >= nz - 1) iz = nz - 2;
        double tx = fx - static_cast<double>(ix);
        double ty = fy - static_cast<double>(iy);
        double tz = fz - static_cast<double>(iz);
        if (tx < 0.0) tx = 0.0; if (tx > 1.0) tx = 1.0;
        if (ty < 0.0) ty = 0.0; if (ty > 1.0) ty = 1.0;
        if (tz < 0.0) tz = 0.0; if (tz > 1.0) tz = 1.0;

        int stride_y = nz;
        int stride_x = ny * nz;
        int i000 = ix * stride_x + iy * stride_y + iz;
        int i001 = i000 + 1;
        int i010 = i000 + stride_y;
        int i011 = i010 + 1;
        int i100 = i000 + stride_x;
        int i101 = i100 + 1;
        int i110 = i100 + stride_y;
        int i111 = i110 + 1;

        double w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
        double w001 = (1.0 - tx) * (1.0 - ty) * tz;
        double w010 = (1.0 - tx) * ty * (1.0 - tz);
        double w011 = (1.0 - tx) * ty * tz;
        double w100 = tx * (1.0 - ty) * (1.0 - tz);
        double w101 = tx * (1.0 - ty) * tz;
        double w110 = tx * ty * (1.0 - tz);
        double w111 = tx * ty * tz;

        double bxt = w000*bx_tbl[i000] + w001*bx_tbl[i001] + w010*bx_tbl[i010] + w011*bx_tbl[i011]
                   + w100*bx_tbl[i100] + w101*bx_tbl[i101] + w110*bx_tbl[i110] + w111*bx_tbl[i111];
        double byt = w000*by_tbl[i000] + w001*by_tbl[i001] + w010*by_tbl[i010] + w011*by_tbl[i011]
                   + w100*by_tbl[i100] + w101*by_tbl[i101] + w110*by_tbl[i110] + w111*by_tbl[i111];
        double bzt = w000*bz_tbl[i000] + w001*bz_tbl[i001] + w010*bz_tbl[i010] + w011*bz_tbl[i011]
                   + w100*bz_tbl[i100] + w101*bz_tbl[i101] + w110*bz_tbl[i110] + w111*bz_tbl[i111];

        double sgn_x = (x < 0.0) ? -1.0 : 1.0;
        double sgn_y = (y < 0.0) ? -1.0 : 1.0;
        bx_tot = decay * sgn_x * sgn_y * bxt;
        by_tot = decay * byt;
        bz_tot = decay * sgn_y * axial_sign * bzt;
        return;
    }

    // Halbach wall return field (sum of 3 dipole wall fringes; ~3% smooth fringe overlap in gaps)
    double bx0, by0, bx1, by1, bx2, by2;
    eval_halbach_wall_dipole(x, y, z - (-815.3), 750.0, bx0, by0);
    eval_halbach_wall_dipole(x, y, z - 637.4, 500.0, bx1, by1);
    eval_halbach_wall_dipole(x, y, z - 1837.4, 500.0, bx2, by2);
    bx_tot = bx0 + bx1 + bx2;
    by_tot = by0 + by1 + by2;
    bz_tot = 0.0;
}

__device__ __forceinline__ void apply_mcs_and_eloss(
    double &x, double &y, double &tx, double &ty, double &p_gev,
    double dz_mm, double x0_mm, double dedx_gev_per_mm,
    unsigned long long &rng_state
) {
    if (dz_mm <= 0.0 || x0_mm <= 0.0 || p_gev <= 0.5) return;
    double slope_sec = sqrt(1.0 + tx * tx + ty * ty);
    double ds_mm = dz_mm * slope_sec;
    double x_over_x0 = ds_mm / x0_mm;
    if (x_over_x0 <= 1e-9) return;

    double log_term = 1.0 + 0.038 * log(x_over_x0);
    if (log_term < 0.25) log_term = 0.25;
    double theta0 = (0.0136 / p_gev) * sqrt(x_over_x0) * log_term;

    double g0, g1, g2, g3;
    rng_gauss2(rng_state, g0, g1);
    rng_gauss2(rng_state, g2, g3);

    double u_tail = rng_uniform01(rng_state);
    double dtx, dty;
    if (u_tail < 0.02) {
        double u_mag = rng_uniform01(rng_state);
        double t_mag = 2.5 * theta0 / sqrt(u_mag + 1e-4);
        if (t_mag > 0.35) t_mag = 0.35;
        double phi = 6.28318530717958647692 * rng_uniform01(rng_state);
        dtx = t_mag * cos(phi);
        dty = t_mag * sin(phi);
    } else {
        dtx = theta0 * g0;
        dty = theta0 * g1;
    }

    const double inv_sqrt12 = 0.28867513459481288225;
    x += dz_mm * (0.5 * dtx + theta0 * inv_sqrt12 * g2);
    y += dz_mm * (0.5 * dty + theta0 * inv_sqrt12 * g3);
    tx += dtx;
    ty += dty;

    double dp = dedx_gev_per_mm * ds_mm * (1.0 + 0.0022 * p_gev);
    p_gev = p_gev - dp;
    if (p_gev < 0.5) p_gev = 0.5;
}

__global__ void s227_raytrace_f2_fp64(
    int n_rays,
    long long idx_offset,
    int is_calonu,
    unsigned long long seed_base,
    const double* __restrict__ x0_in,
    const double* __restrict__ y0_in,
    const double* __restrict__ tx0_in,
    const double* __restrict__ ty0_in,
    const double* __restrict__ p0_in,
    const double* __restrict__ q_in,
    const double* __restrict__ bx_tbl,
    const double* __restrict__ by_tbl,
    const double* __restrict__ bz_tbl,
    int nx, int ny, int nz,
    double dx, double dy, double dz_tbl,
    double vn_x_min, double vn_x_max, double vn_y_min, double vn_y_max,
    double* __restrict__ out_x_vn,
    double* __restrict__ out_y_vn,
    double* __restrict__ out_r_vn,
    double* __restrict__ out_x_v1,
    double* __restrict__ out_y_v1,
    double* __restrict__ out_x_ift,
    double* __restrict__ out_y_ift,
    double* __restrict__ out_r_ift,
    double* __restrict__ out_r_max,
    double* __restrict__ out_x_s3,
    double* __restrict__ out_theta_mrad,
    double* __restrict__ out_pz0_gev,
    int* __restrict__ out_vn_miss,
    int* __restrict__ out_vetogm_hit,
    int* __restrict__ out_subcat
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    unsigned long long gidx = static_cast<unsigned long long>(idx_offset + static_cast<long long>(idx) + 1LL);
    unsigned long long rng = seed_base ^ (gidx * 0x9e3779b97f4a7c15ULL);
    double x = x0_in[idx];
    double y = y0_in[idx];
    double tx = tx0_in[idx];
    double ty = ty0_in[idx];
    double p = p0_in[idx];
    double q = q_in[idx];
    double z = -3200.0;

    // 1. Drift to VetoNu plates (z = -3122.5, -3101.5)
    double dz_vn0 = -3122.5 - z;
    x += tx * dz_vn0; y += ty * dz_vn0; z = -3122.5;
    bool hit_vn0 = (x >= vn_x_min && x <= vn_x_max && y >= vn_y_min && y <= vn_y_max);
    double x_vn0 = x, y_vn0 = y;

    double dz_vn1 = -3101.5 - z;
    x += tx * dz_vn1; y += ty * dz_vn1; z = -3101.5;
    bool hit_vn1 = (x >= vn_x_min && x <= vn_x_max && y >= vn_y_min && y <= vn_y_max);
    bool vn_miss = (!hit_vn0) && (!hit_vn1);
    double x_vn = 0.5 * (x_vn0 + x);
    double y_vn = 0.5 * (y_vn0 + y);
    // Track_rVetoNu origin is (0, 0) matching definitions.yaml:111-112 & RDFDefines.h:121-123!
    double r_vn = sqrt(x_vn * x_vn + y_vn * y_vn);

    // Check VetoGm (top/side perimeter counter at z = -3050 mm)
    double dz_gm = -3050.0 - z;
    x += tx * dz_gm; y += ty * dz_gm; z = -3050.0;
    bool gm_top = (x >= vn_x_min - 20.0 && x <= vn_x_max + 20.0 && y >= vn_y_max - 5.0 && y <= vn_y_max + 160.0);
    bool gm_side = (x >= vn_x_max - 5.0 && x <= vn_x_max + 160.0 && y >= vn_y_min - 20.0 && y <= vn_y_max + 20.0);
    int vetogm_hit = (gm_top || gm_side) ? 1 : 0;

    bool scatt_w = false;
    bool scatt_pb = false;
    bool scatt_mag = false;
    bool from_floor_roof = (y_vn < vn_y_min || y_vn > vn_y_max);

    // 2. Step through FaserNuBox / CaloNu (z in [-3026.535, -1984.825], 8 steps)
    double dz_to_box = -3026.535 - z;
    x += tx * dz_to_box; y += ty * dz_to_box; z = -3026.535;
    const int n_box_steps = 8;
    double box_dz = (-1984.825 - (-3026.535)) / static_cast<double>(n_box_steps);
    double box_x0 = (is_calonu != 0) ? (1041.71 / 167.85714285714286) : (1041.71 / 231.32125824616667);
    double box_dedx = (is_calonu != 0) ? 0.00145 : 0.00185;
    for (int s = 0; s < n_box_steps; ++s) {
        double xm = x + 0.5 * tx * box_dz;
        double ym = y + 0.5 * ty * box_dz;
        x += tx * box_dz;
        y += ty * box_dz;
        z += box_dz;
        if (xm >= -115.0 && xm <= 135.0 && ym >= -171.0 && ym <= 129.0) {
            scatt_w = true;
            apply_mcs_and_eloss(x, y, tx, ty, p, box_dz, box_x0, box_dedx, rng);
        }
    }

    // 3. Drift to Veto1 (z = -1779.65 mm)
    double dz_v1 = -1779.65 - z;
    x += tx * dz_v1; y += ty * dz_v1; z = -1779.65;
    double x_v1 = x, y_v1 = y;

    // 4. Step through physical Lead Radiator (400 x 350 x 100 mm, z in [-1744.65, -1644.65], 2 steps)
    double dz_to_pb = -1744.65 - z;
    x += tx * dz_to_pb; y += ty * dz_to_pb; z = -1744.65;
    for (int s = 0; s < 2; ++s) {
        double pb_dz = 50.0;
        double xm = x + 0.5 * tx * pb_dz;
        double ym = y + 0.5 * ty * pb_dz;
        x += tx * pb_dz;
        y += ty * pb_dz;
        z += pb_dz;
        if (xm >= -200.0 && xm <= 200.0 && ym >= -175.0 && ym <= 175.0) {
            scatt_pb = true;
            apply_mcs_and_eloss(x, y, tx, ty, p, pb_dz, 5.612, 0.00127, rng);
        }
    }

    // 5. Drift to Veto2 (z = -1609.65 mm -- official Track_rIFT plane!)
    double dz_v2 = -1609.65 - z;
    x += tx * dz_v2; y += ty * dz_v2; z = -1609.65;
    double x_ift = x, y_ift = y;
    double r_ift = sqrt(x * x + y * y);

    // 6. Propagate through Dipoles 0, 1, 2 & SCT stations S1 (+47.4), S2 (+1237.4), S3 (+2427.4)
    const int n_mag_steps = 40;
    double mag_dz = (2427.4 - (-1609.65)) / static_cast<double>(n_mag_steps);
    double r_s1 = 0.0, r_s2 = 0.0, r_s3 = 0.0;
    bool got_s1 = false, got_s2 = false;
    double tx_s1 = tx, ty_s1 = ty, p_s1 = p;

    for (int s = 0; s < n_mag_steps; ++s) {
        double z_next = z + mag_dz;
        double z_mid = 0.5 * (z + z_next);
        double x_mid = x + 0.5 * tx * mag_dz;
        double y_mid = y + 0.5 * ty * mag_dz;

        double bx, by, bz;
        eval_total_bfield(x_mid, y_mid, z_mid, bx_tbl, by_tbl, bz_tbl, nx, ny, nz, dx, dy, dz_tbl, bx, by, bz);
        double slope_sec = sqrt(1.0 + tx * tx + ty * ty);
        double k_mag = (q * 0.299792458e-3 / (p > 0.5 ? p : 0.5)) * slope_sec;
        double dtx_b = k_mag * (tx * ty * bx - (1.0 + tx * tx) * by + ty * bz) * mag_dz;
        double dty_b = k_mag * ((1.0 + ty * ty) * bx - tx * ty * by - tx * bz) * mag_dz;

        double tx_h = tx + 0.5 * dtx_b;
        double ty_h = ty + 0.5 * dty_b;
        double x_new = x + tx_h * mag_dz;
        double y_new = y + ty_h * mag_dz;

        if (!got_s1 && z <= 47.4 && z_next >= 47.4) {
            double f = (47.4 - z) / mag_dz;
            double xs1 = x + f * (x_new - x);
            double ys1 = y + f * (y_new - y);
            r_s1 = sqrt(xs1 * xs1 + ys1 * ys1);
            tx_s1 = tx + f * dtx_b;
            ty_s1 = ty + f * dty_b;
            p_s1 = p;
            got_s1 = true;
        }
        if (!got_s2 && z <= 1237.4 && z_next >= 1237.4) {
            double f = (1237.4 - z) / mag_dz;
            double xs2 = x + f * (x_new - x);
            double ys2 = y + f * (y_new - y);
            r_s2 = sqrt(xs2 * xs2 + ys2 * ys2);
            got_s2 = true;
        }

        x = x_new;
        y = y_new;
        tx += dtx_b;
        ty += dty_b;
        z = z_next;

        bool in_dip_z = ((z_mid >= -1565.3 && z_mid <= -65.3)
                         || (z_mid >= 137.4 && z_mid <= 1137.4)
                         || (z_mid >= 1337.4 && z_mid <= 2337.4));
        if (in_dip_z) {
            double rm = sqrt(x_mid * x_mid + y_mid * y_mid);
            if (rm >= 100.0 && rm <= 215.0) {
                scatt_mag = true;
                apply_mcs_and_eloss(x, y, tx, ty, p, mag_dz, 14.5, 0.00105, rng);
            }
        }
    }
    r_s3 = sqrt(x * x + y * y);

    double r_max = r_s1;
    if (r_s2 > r_max) r_max = r_s2;
    if (r_s3 > r_max) r_max = r_s3;

    double theta_rad = atan(sqrt(tx_s1 * tx_s1 + ty_s1 * ty_s1));
    double pz0 = p_s1 / sqrt(1.0 + tx_s1 * tx_s1 + ty_s1 * ty_s1);

    int subcat = 1;
    if (scatt_mag || scatt_pb) {
        subcat = 3;
    } else if (scatt_w) {
        subcat = 2;
    } else if (from_floor_roof) {
        subcat = 4;
    }

    out_x_vn[idx] = x_vn;
    out_y_vn[idx] = y_vn;
    out_r_vn[idx] = r_vn;
    out_x_v1[idx] = x_v1;
    out_y_v1[idx] = y_v1;
    out_x_ift[idx] = x_ift;
    out_y_ift[idx] = y_ift;
    out_r_ift[idx] = r_ift;
    out_r_max[idx] = r_max;
    out_x_s3[idx] = x;
    out_theta_mrad[idx] = theta_rad * 1000.0;
    out_pz0_gev[idx] = pz0;
    out_vn_miss[idx] = vn_miss ? 1 : 0;
    out_vetogm_hit[idx] = vetogm_hit;
    out_subcat[idx] = subcat;
}

} // extern "C"
"""

_CUPY_RAY_MODULE: Any = None
_CUPY_RAY_KERNEL: Any = None
_CUPY_RAY_TRIED: bool = False


def _load_cupy_raytracer() -> tuple[Any, Any] | None:
    """Compile fused FP64 CUDA ray-tracer via CuPy RawModule (`--fmad=false`, NO fast-math!)."""
    global _CUPY_RAY_MODULE, _CUPY_RAY_KERNEL, _CUPY_RAY_TRIED
    if _CUPY_RAY_TRIED:
        return (_CUPY_RAY_MODULE, _CUPY_RAY_KERNEL) if _CUPY_RAY_KERNEL is not None else None
    _CUPY_RAY_TRIED = True
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() <= 0:
            return None
        mod = cp.RawModule(code=_CUDA_RAYTRACER_SRC, options=("-std=c++17", "--fmad=false"))
        kern = mod.get_function("s227_raytrace_f2_fp64")
        _CUPY_RAY_MODULE = cp
        _CUPY_RAY_KERNEL = kern
        return (cp, kern)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 6. Exact FP64 CPU Reference Ray-Tracer (Bit-Matched PRNG & Physics)
# ---------------------------------------------------------------------------

def _splitmix64_step_vec(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        s = (state + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = s
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(31))).astype(np.uint64)
    return s, z


def _rng_uniform01_vec(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    state, z = _splitmix64_step_vec(state)
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)
    return state, u


def _rng_gauss2_vec(state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state, u1 = _rng_uniform01_vec(state)
    state, u2 = _rng_uniform01_vec(state)
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = 6.28318530717958647692 * u2
    return state, rad * np.cos(ang), rad * np.sin(ang)


def _eval_halbach_wall_dipole_cpu(
    x: np.ndarray,
    y: np.ndarray,
    z_rel: np.ndarray,
    half_len: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact divergence-free k=2 Halbach wall return field (B_phi = +B_rem*(1-ln(r_out/r))*cos(phi))."""
    n = x.shape[0]
    bx_out = np.zeros(n, dtype=np.float64)
    by_out = np.zeros(n, dtype=np.float64)
    r = np.sqrt(x * x + y * y)
    az = np.abs(z_rel)
    m = (r > 100.0) & (r <= 235.0) & (az <= half_len + 250.0)
    if not np.any(m):
        return bx_out, by_out

    rw = r[m]
    xw = x[m]
    yw = y[m]
    azw = az[m]
    fz_ax = 0.5 * (1.0 - np.tanh((azw - half_len) / 60.0))
    r_in = 100.0
    r_out = 215.0
    u = (rw - r_in) / (r_out - r_in)
    fz_ax = np.where(u > 1.0, fz_ax * np.exp(-(rw - r_out) / 18.0), fz_ax)
    u = np.minimum(u, 1.0)
    b_rem = 0.576084 / math.log(r_out / r_in)
    ln_rr = np.where(rw < r_out, np.log(r_out / rw), 0.0)
    cphi = xw / rw
    sphi = yw / rw
    br = -b_rem * ln_rr * sphi
    bphi = b_rem * (1.0 - ln_rr) * cphi
    bx_wall = br * cphi - bphi * sphi
    by_wall = br * sphi + bphi * cphi
    # Pure k=2 Halbach wall return field (exact div B = 0 across the entire [r_in, r_out) annulus!)
    bx_out[m] = fz_ax * bx_wall
    by_out[m] = fz_ax * by_wall
    return bx_out, by_out


def eval_total_bfield_cpu(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ft: FaserFieldTable,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact FP64 vectorized CPU counterpart of CUDA `eval_total_bfield`:
    single piecewise axial lookup on `FieldTable.csv` (matching `translateBFieldMap.C:183-214`,
    NEVER triple-summing!) + divergence-free Halbach wall return field in `100 < r <= 235 mm`.
    """
    n = x.shape[0]
    bx_tot = np.zeros(n, dtype=np.float64)
    by_tot = np.zeros(n, dtype=np.float64)
    bz_tot = np.zeros(n, dtype=np.float64)

    ax = np.abs(x)
    ay = np.abs(y)
    r = np.sqrt(x * x + y * y)
    m_bore = (ax <= 100.0) & (ay <= 100.0) & (r <= 100.0)

    if np.any(m_bore):
        xb = x[m_bore]
        yb = y[m_bore]
        zb = z[m_bore]
        axb = ax[m_bore]
        ayb = ay[m_bore]
        z_loc = zb - 637.4

        z_tbl = np.zeros_like(z_loc)
        axial_sign = np.ones_like(z_loc)
        decay = np.ones_like(z_loc)

        c0 = z_loc < -2200.0
        c1 = (~c0) & (z_loc < -1450.0)
        c2 = (~c0) & (~c1) & (z_loc <= 0.0)
        c3 = (~c0) & (~c1) & (~c2) & (z_loc <= 1200.0)
        c4 = (~c0) & (~c1) & (~c2) & (~c3) & (z_loc <= 1700.0)
        c5 = ~(c0 | c1 | c2 | c3 | c4)

        z_tbl = np.where(c0, 700.0, z_tbl)
        decay = np.where(c0, 0.5 * erfc(0.0088 * (-z_loc - 2200.0)), decay)
        z_tbl = np.where(c1, 2900.0 + z_loc, z_tbl)
        z_tbl = np.where(c2, -z_loc, z_tbl)
        axial_sign = np.where(c2, -1.0, axial_sign)
        z_tbl = np.where(c3, z_loc, z_tbl)
        z_tbl = np.where(c4, 2400.0 - z_loc, z_tbl)
        axial_sign = np.where(c4, -1.0, axial_sign)
        z_tbl = np.where(c5, 700.0, z_tbl)
        axial_sign = np.where(c5, -1.0, axial_sign)
        decay = np.where(c5, 0.5 * erfc(0.0088 * (z_loc - 1700.0)), decay)

        max_z = ft.dz_mm * float(ft.nz - 1)
        z_tbl = np.clip(z_tbl, 0.0, max_z)

        fx = axb / ft.dx_mm
        fy = ayb / ft.dy_mm
        fz = z_tbl / ft.dz_mm
        ix = np.minimum(fx.astype(np.int64), ft.nx - 2)
        iy = np.minimum(fy.astype(np.int64), ft.ny - 2)
        iz = np.minimum(fz.astype(np.int64), ft.nz - 2)
        tx = np.clip(fx - ix, 0.0, 1.0)
        ty = np.clip(fy - iy, 0.0, 1.0)
        tz = np.clip(fz - iz, 0.0, 1.0)

        w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz)
        w001 = (1.0 - tx) * (1.0 - ty) * tz
        w010 = (1.0 - tx) * ty * (1.0 - tz)
        w011 = (1.0 - tx) * ty * tz
        w100 = tx * (1.0 - ty) * (1.0 - tz)
        w101 = tx * (1.0 - ty) * tz
        w110 = tx * ty * (1.0 - tz)
        w111 = tx * ty * tz

        def _tri(arr: np.ndarray) -> np.ndarray:
            return (
                w000 * arr[ix, iy, iz]
                + w001 * arr[ix, iy, iz + 1]
                + w010 * arr[ix, iy + 1, iz]
                + w011 * arr[ix, iy + 1, iz + 1]
                + w100 * arr[ix + 1, iy, iz]
                + w101 * arr[ix + 1, iy, iz + 1]
                + w110 * arr[ix + 1, iy + 1, iz]
                + w111 * arr[ix + 1, iy + 1, iz + 1]
            )

        sgn_x = np.where(xb < 0.0, -1.0, 1.0)
        sgn_y = np.where(yb < 0.0, -1.0, 1.0)
        bx_tot[m_bore] = decay * sgn_x * sgn_y * _tri(ft.bx)
        by_tot[m_bore] = decay * _tri(ft.by)
        bz_tot[m_bore] = decay * sgn_y * axial_sign * _tri(ft.bz)

    m_wall = ~m_bore
    if np.any(m_wall):
        xw, yw, zw = x[m_wall], y[m_wall], z[m_wall]
        bx0, by0 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_0_ZC_MM, 0.5 * DIPOLE_0_LEN_MM)
        bx1, by1 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_1_ZC_MM, 0.5 * DIPOLE_1_LEN_MM)
        bx2, by2 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_2_ZC_MM, 0.5 * DIPOLE_2_LEN_MM)
        bx_tot[m_wall] = bx0 + bx1 + bx2
        by_tot[m_wall] = by0 + by1 + by2
        bz_tot[m_wall] = 0.0

    return bx_tot, by_tot, bz_tot


def _apply_mcs_and_eloss_cpu(
    mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    p: np.ndarray,
    dz_mm: float,
    x0_mm: float,
    dedx_gev_per_mm: float,
    rng: np.ndarray,
) -> None:
    idx = np.flatnonzero(mask & (p > 0.5))
    if idx.size == 0 or dz_mm <= 0.0 or x0_mm <= 0.0:
        return
    tx_i = tx[idx]
    ty_i = ty[idx]
    p_i = p[idx]
    slope_sec = np.sqrt(1.0 + tx_i * tx_i + ty_i * ty_i)
    ds_mm = dz_mm * slope_sec
    x_over_x0 = ds_mm / x0_mm
    valid = x_over_x0 > 1e-9
    if not np.any(valid):
        return
    idx = idx[valid]
    tx_i = tx_i[valid]
    ty_i = ty_i[valid]
    p_i = p_i[valid]
    ds_mm = ds_mm[valid]
    x_over_x0 = x_over_x0[valid]

    log_term = np.maximum(0.25, 1.0 + 0.038 * np.log(x_over_x0))
    theta0 = (0.0136 / p_i) * np.sqrt(x_over_x0) * log_term

    s = rng[idx]
    s, g0, g1 = _rng_gauss2_vec(s)
    s, g2, g3 = _rng_gauss2_vec(s)
    s, u_tail = _rng_uniform01_vec(s)

    dtx = theta0 * g0
    dty = theta0 * g1

    m_tail = u_tail < 0.02
    if np.any(m_tail):
        st = s[m_tail]
        st, u_mag = _rng_uniform01_vec(st)
        st, u_phi = _rng_uniform01_vec(st)
        s[m_tail] = st
        t_mag = np.minimum(0.35, 2.5 * theta0[m_tail] / np.sqrt(u_mag + 1e-4))
        phi = 6.28318530717958647692 * u_phi
        dtx[m_tail] = t_mag * np.cos(phi)
        dty[m_tail] = t_mag * np.sin(phi)

    rng[idx] = s
    inv_sqrt12 = 0.28867513459481288225
    x[idx] += dz_mm * (0.5 * dtx + theta0 * inv_sqrt12 * g2)
    y[idx] += dz_mm * (0.5 * dty + theta0 * inv_sqrt12 * g3)
    tx[idx] += dtx
    ty[idx] += dty
    dp = dedx_gev_per_mm * ds_mm * (1.0 + 0.0022 * p_i)
    p[idx] = np.maximum(0.5, p_i - dp)


def raytrace_f2_cpu_fp64(
    x0: np.ndarray,
    y0: np.ndarray,
    tx0: np.ndarray,
    ty0: np.ndarray,
    p0: np.ndarray,
    q: np.ndarray,
    ft: FaserFieldTable,
    *,
    is_calonu: bool = False,
    seed_base: int = 20261217,
    vn_edges: tuple[float, float, float, float] = (VN_X_MIN_MM, VN_X_MAX_MM, VN_Y_MIN_MM, VN_Y_MAX_MM),
) -> dict[str, np.ndarray]:
    """Exact FP64 NumPy CPU reference ray-tracer (bit-matched PRNG & physics with CUDA)."""
    n = int(len(x0))
    x = np.array(x0, dtype=np.float64, copy=True)
    y = np.array(y0, dtype=np.float64, copy=True)
    tx = np.array(tx0, dtype=np.float64, copy=True)
    ty = np.array(ty0, dtype=np.float64, copy=True)
    p = np.array(p0, dtype=np.float64, copy=True)
    qv = np.asarray(q, dtype=np.float64)
    z = -3200.0

    with np.errstate(over="ignore"):
        idx_u = np.arange(1, n + 1, dtype=np.uint64)
        rng = np.uint64(seed_base) ^ (idx_u * np.uint64(0x9E3779B97F4A7C15))

    vn_x_min, vn_x_max, vn_y_min, vn_y_max = [float(v) for v in vn_edges]

    # 1. VetoNu plates
    dz_vn0 = -3122.5 - z
    x += tx * dz_vn0
    y += ty * dz_vn0
    z = -3122.5
    hit_vn0 = (x >= vn_x_min) & (x <= vn_x_max) & (y >= vn_y_min) & (y <= vn_y_max)
    x_vn0 = x.copy()
    y_vn0 = y.copy()

    dz_vn1 = -3101.5 - z
    x += tx * dz_vn1
    y += ty * dz_vn1
    z = -3101.5
    hit_vn1 = (x >= vn_x_min) & (x <= vn_x_max) & (y >= vn_y_min) & (y <= vn_y_max)
    vn_miss = (~hit_vn0) & (~hit_vn1)
    x_vn = 0.5 * (x_vn0 + x)
    y_vn = 0.5 * (y_vn0 + y)
    # Exact (0, 0) origin matching definitions.yaml:111-112 & RDFDefines.h:121-123!
    r_vn = np.sqrt(x_vn * x_vn + y_vn * y_vn)

    # VetoGm
    dz_gm = -3050.0 - z
    x += tx * dz_gm
    y += ty * dz_gm
    z = -3050.0
    gm_top = (x >= vn_x_min - 20.0) & (x <= vn_x_max + 20.0) & (y >= vn_y_max - 5.0) & (y <= vn_y_max + 160.0)
    gm_side = (x >= vn_x_max - 5.0) & (x <= vn_x_max + 160.0) & (y >= vn_y_min - 20.0) & (y <= vn_y_max + 20.0)
    vetogm_hit = (gm_top | gm_side).astype(np.int32)

    scatt_w = np.zeros(n, dtype=bool)
    scatt_pb = np.zeros(n, dtype=bool)
    scatt_mag = np.zeros(n, dtype=bool)
    from_floor_roof = (y_vn < vn_y_min) | (y_vn > vn_y_max)

    # 2. FaserNuBox / CaloNu
    dz_to_box = -3026.535 - z
    x += tx * dz_to_box
    y += ty * dz_to_box
    z = -3026.535
    n_box_steps = 8
    box_dz = (-1984.825 - (-3026.535)) / float(n_box_steps)
    box_x0 = (1041.71 / 167.85714285714286) if is_calonu else (1041.71 / 231.32125824616667)
    box_dedx = 0.00145 if is_calonu else 0.00185
    for _ in range(n_box_steps):
        xm = x + 0.5 * tx * box_dz
        ym = y + 0.5 * ty * box_dz
        x += tx * box_dz
        y += ty * box_dz
        z += box_dz
        in_box = (xm >= -115.0) & (xm <= 135.0) & (ym >= -171.0) & (ym <= 129.0)
        scatt_w |= in_box
        _apply_mcs_and_eloss_cpu(in_box, x, y, tx, ty, p, box_dz, box_x0, box_dedx, rng)

    # 3. Veto1
    dz_v1 = -1779.65 - z
    x += tx * dz_v1
    y += ty * dz_v1
    z = -1779.65
    x_v1 = x.copy()
    y_v1 = y.copy()

    # 4. Physical Lead Radiator
    dz_to_pb = -1744.65 - z
    x += tx * dz_to_pb
    y += ty * dz_to_pb
    z = -1744.65
    for _ in range(2):
        pb_dz = 50.0
        xm = x + 0.5 * tx * pb_dz
        ym = y + 0.5 * ty * pb_dz
        x += tx * pb_dz
        y += ty * pb_dz
        z += pb_dz
        in_pb = (xm >= -200.0) & (xm <= 200.0) & (ym >= -175.0) & (ym <= 175.0)
        scatt_pb |= in_pb
        _apply_mcs_and_eloss_cpu(in_pb, x, y, tx, ty, p, pb_dz, 5.612, 0.00127, rng)

    # 5. Veto2 (Track_rIFT plane)
    dz_v2 = -1609.65 - z
    x += tx * dz_v2
    y += ty * dz_v2
    z = -1609.65
    x_ift = x.copy()
    y_ift = y.copy()
    r_ift = np.sqrt(x * x + y * y)

    # 6. Dipoles 0, 1, 2 & SCT stations S1, S2, S3
    n_mag_steps = 40
    mag_dz = (2427.4 - (-1609.65)) / float(n_mag_steps)
    r_s1 = np.zeros(n, dtype=np.float64)
    r_s2 = np.zeros(n, dtype=np.float64)
    got_s1 = False
    got_s2 = False
    tx_s1 = tx.copy()
    ty_s1 = ty.copy()
    p_s1 = p.copy()

    for _ in range(n_mag_steps):
        z_next = z + mag_dz
        z_mid = 0.5 * (z + z_next)
        x_mid = x + 0.5 * tx * mag_dz
        y_mid = y + 0.5 * ty * mag_dz
        z_mid_arr = np.full(n, z_mid, dtype=np.float64)
        bx, by, bz = eval_total_bfield_cpu(x_mid, y_mid, z_mid_arr, ft)

        slope_sec = np.sqrt(1.0 + tx * tx + ty * ty)
        k_mag = (qv * 0.299792458e-3 / np.maximum(p, 0.5)) * slope_sec
        dtx_b = k_mag * (tx * ty * bx - (1.0 + tx * tx) * by + ty * bz) * mag_dz
        dty_b = k_mag * ((1.0 + ty * ty) * bx - tx * ty * by - tx * bz) * mag_dz

        tx_h = tx + 0.5 * dtx_b
        ty_h = ty + 0.5 * dty_b
        x_new = x + tx_h * mag_dz
        y_new = y + ty_h * mag_dz

        if (not got_s1) and z <= 47.4 and z_next >= 47.4:
            f = (47.4 - z) / mag_dz
            xs1 = x + f * (x_new - x)
            ys1 = y + f * (y_new - y)
            r_s1 = np.sqrt(xs1 * xs1 + ys1 * ys1)
            tx_s1 = tx + f * dtx_b
            ty_s1 = ty + f * dty_b
            p_s1 = p.copy()
            got_s1 = True
        if (not got_s2) and z <= 1237.4 and z_next >= 1237.4:
            f = (1237.4 - z) / mag_dz
            xs2 = x + f * (x_new - x)
            ys2 = y + f * (y_new - y)
            r_s2 = np.sqrt(xs2 * xs2 + ys2 * ys2)
            got_s2 = True

        x = x_new
        y = y_new
        tx += dtx_b
        ty += dty_b
        z = z_next

        in_dip_z = (
            (-1565.3 <= z_mid <= -65.3)
            or (137.4 <= z_mid <= 1137.4)
            or (1337.4 <= z_mid <= 2337.4)
        )
        if in_dip_z:
            rm = np.sqrt(x_mid * x_mid + y_mid * y_mid)
            in_wall = (rm >= 100.0) & (rm <= 215.0)
            scatt_mag |= in_wall
            _apply_mcs_and_eloss_cpu(in_wall, x, y, tx, ty, p, mag_dz, 14.5, 0.00105, rng)

    r_s3 = np.sqrt(x * x + y * y)
    r_max = np.maximum(np.maximum(r_s1, r_s2), r_s3)
    theta_mrad = np.arctan(np.sqrt(tx_s1 * tx_s1 + ty_s1 * ty_s1)) * 1000.0
    pz0_gev = p_s1 / np.sqrt(1.0 + tx_s1 * tx_s1 + ty_s1 * ty_s1)

    subcat = np.ones(n, dtype=np.int32)
    subcat = np.where(from_floor_roof, 4, subcat)
    subcat = np.where(scatt_w, 2, subcat)
    subcat = np.where(scatt_mag | scatt_pb, 3, subcat)

    return {
        "x_vn": x_vn,
        "y_vn": y_vn,
        "r_vn": r_vn,
        "tx_vn": np.asarray(tx0, dtype=np.float64).copy(),
        "ty_vn": np.asarray(ty0, dtype=np.float64).copy(),
        "charge": np.asarray(q, dtype=np.float64).copy(),
        "x_v1": x_v1,
        "y_v1": y_v1,
        "x_ift": x_ift,
        "y_ift": y_ift,
        "r_ift": r_ift,
        "r_max": r_max,
        "x_s3": x.copy(),
        "theta_mrad": theta_mrad,
        "pz0_gev": pz0_gev,
        "vn_miss": vn_miss.astype(np.int32),
        "vetogm_hit": vetogm_hit,
        "subcat": subcat,
    }


def _raytrace_f2_cuda_chunk(
    cp: Any,
    kern: Any,
    x0: np.ndarray,
    y0: np.ndarray,
    tx0: np.ndarray,
    ty0: np.ndarray,
    p0: np.ndarray,
    q: np.ndarray,
    d_bx: Any,
    d_by: Any,
    d_bz: Any,
    ft: FaserFieldTable,
    *,
    idx_offset: int,
    is_calonu: bool,
    seed_base: int,
    vn_edges: tuple[float, float, float, float],
) -> dict[str, np.ndarray]:
    n = int(len(x0))
    d_x0 = cp.asarray(np.ascontiguousarray(x0, dtype=np.float64))
    d_y0 = cp.asarray(np.ascontiguousarray(y0, dtype=np.float64))
    d_tx0 = cp.asarray(np.ascontiguousarray(tx0, dtype=np.float64))
    d_ty0 = cp.asarray(np.ascontiguousarray(ty0, dtype=np.float64))
    d_p0 = cp.asarray(np.ascontiguousarray(p0, dtype=np.float64))
    d_q = cp.asarray(np.ascontiguousarray(q, dtype=np.float64))

    d_x_vn = cp.empty(n, dtype=cp.float64)
    d_y_vn = cp.empty(n, dtype=cp.float64)
    d_r_vn = cp.empty(n, dtype=cp.float64)
    d_x_v1 = cp.empty(n, dtype=cp.float64)
    d_y_v1 = cp.empty(n, dtype=cp.float64)
    d_x_ift = cp.empty(n, dtype=cp.float64)
    d_y_ift = cp.empty(n, dtype=cp.float64)
    d_r_ift = cp.empty(n, dtype=cp.float64)
    d_r_max = cp.empty(n, dtype=cp.float64)
    d_x_s3 = cp.empty(n, dtype=cp.float64)
    d_theta = cp.empty(n, dtype=cp.float64)
    d_pz0 = cp.empty(n, dtype=cp.float64)
    d_vn_miss = cp.empty(n, dtype=cp.int32)
    d_gm_hit = cp.empty(n, dtype=cp.int32)
    d_subcat = cp.empty(n, dtype=cp.int32)

    threads = 128
    blocks = (n + threads - 1) // threads
    vn_x_min, vn_x_max, vn_y_min, vn_y_max = [np.float64(v) for v in vn_edges]
    kern(
        (blocks,),
        (threads,),
        (
            np.int32(n),
            np.int64(idx_offset),
            np.int32(1 if is_calonu else 0),
            np.uint64(seed_base),
            d_x0, d_y0, d_tx0, d_ty0, d_p0, d_q,
            d_bx, d_by, d_bz,
            np.int32(ft.nx), np.int32(ft.ny), np.int32(ft.nz),
            np.float64(ft.dx_mm), np.float64(ft.dy_mm), np.float64(ft.dz_mm),
            vn_x_min, vn_x_max, vn_y_min, vn_y_max,
            d_x_vn, d_y_vn, d_r_vn,
            d_x_v1, d_y_v1,
            d_x_ift, d_y_ift, d_r_ift,
            d_r_max, d_x_s3, d_theta, d_pz0,
            d_vn_miss, d_gm_hit, d_subcat,
        ),
    )
    cp.cuda.Stream.null.synchronize()

    return {
        "x_vn": cp.asnumpy(d_x_vn),
        "y_vn": cp.asnumpy(d_y_vn),
        "r_vn": cp.asnumpy(d_r_vn),
        "tx_vn": np.asarray(tx0, dtype=np.float64).copy(),
        "ty_vn": np.asarray(ty0, dtype=np.float64).copy(),
        "charge": np.asarray(q, dtype=np.float64).copy(),
        "x_v1": cp.asnumpy(d_x_v1),
        "y_v1": cp.asnumpy(d_y_v1),
        "x_ift": cp.asnumpy(d_x_ift),
        "y_ift": cp.asnumpy(d_y_ift),
        "r_ift": cp.asnumpy(d_r_ift),
        "r_max": cp.asnumpy(d_r_max),
        "x_s3": cp.asnumpy(d_x_s3),
        "theta_mrad": cp.asnumpy(d_theta),
        "pz0_gev": cp.asnumpy(d_pz0),
        "vn_miss": cp.asnumpy(d_vn_miss),
        "vetogm_hit": cp.asnumpy(d_gm_hit),
        "subcat": cp.asnumpy(d_subcat),
    }


def raytrace_f2_fp64(
    x0: np.ndarray,
    y0: np.ndarray,
    tx0: np.ndarray,
    ty0: np.ndarray,
    p0: np.ndarray,
    q: np.ndarray,
    ft: FaserFieldTable,
    *,
    is_calonu: bool = False,
    seed_base: int = 20261217,
    vn_edges: tuple[float, float, float, float] = (VN_X_MIN_MM, VN_X_MAX_MM, VN_Y_MIN_MM, VN_Y_MAX_MM),
    device: str = "cuda",
    chunk_size: int = 1_000_000,
) -> dict[str, np.ndarray]:
    """Chunked FP64 ray-tracer (`device='cuda'` or `'cpu'`), bit-invariant to `chunk_size`."""
    n = int(len(x0))
    if n == 0:
        return {
            k: np.empty(0, dtype=np.int32 if k in ("vn_miss", "vetogm_hit", "subcat") else np.float64)
            for k in (
                "x_vn", "y_vn", "r_vn", "tx_vn", "ty_vn", "charge", "x_v1", "y_v1", "x_ift", "y_ift",
                "r_ift", "r_max", "x_s3", "theta_mrad", "pz0_gev", "vn_miss", "vetogm_hit", "subcat",
            )
        }

    if device == "cpu":
        return raytrace_f2_cpu_fp64(
            x0, y0, tx0, ty0, p0, q, ft,
            is_calonu=is_calonu, seed_base=seed_base, vn_edges=vn_edges,
        )

    loaded = _load_cupy_raytracer()
    if loaded is None:
        if device == "cuda_strict":
            raise RuntimeError("CUDA/CuPy ray-tracer unavailable under device='cuda_strict'.")
        return raytrace_f2_cpu_fp64(
            x0, y0, tx0, ty0, p0, q, ft,
            is_calonu=is_calonu, seed_base=seed_base, vn_edges=vn_edges,
        )

    cp, kern = loaded

    def _run_gpu() -> dict[str, np.ndarray]:
        d_bx = cp.asarray(ft.bx.ravel())
        d_by = cp.asarray(ft.by.ravel())
        d_bz = cp.asarray(ft.bz.ravel())
        parts: list[dict[str, np.ndarray]] = []
        csz = max(1, int(chunk_size))
        for start in range(0, n, csz):
            end = min(n, start + csz)
            parts.append(
                _raytrace_f2_cuda_chunk(
                    cp, kern,
                    x0[start:end], y0[start:end], tx0[start:end], ty0[start:end],
                    p0[start:end], q[start:end],
                    d_bx, d_by, d_bz, ft,
                    idx_offset=start, is_calonu=is_calonu, seed_base=int(seed_base), vn_edges=vn_edges,
                )
            )
        if len(parts) == 1:
            return parts[0]
        return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}

    try:
        return _run_gpu()
    finally:
        _release_gpu_pools()


# ---------------------------------------------------------------------------
# 7. Exact Analytical Proposal PDF q_k(x) & Veach Balance-Heuristic MIS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PilotStratumSpec:
    name: str
    r_min_mm: float
    r_max_mm: float
    sigma_theta_rad: float
    e_min_gev: float = 25.0
    e_max_gev: float = 2000.0
    x_center_mm: float = VN_CENTER_X_MM
    y_center_mm: float = VN_CENTER_Y_MM
    n_gen: int = 0


DEFAULT_TI12MC04_STRATA: tuple[PilotStratumSpec, ...] = (
    PilotStratumSpec("A0", 0.0, 130.0, 0.030, 25.0, 2000.0),
    PilotStratumSpec("A1", 120.0, 260.0, 0.045, 25.0, 2000.0),
    PilotStratumSpec("A2", 150.0, 340.0, 0.085, 25.0, 2000.0),
)

DEFAULT_CALONU_STRATA: tuple[PilotStratumSpec, ...] = (
    PilotStratumSpec("A3", 120.0, 280.0, 0.055, 25.0, 2000.0),
)


def eval_stratum_proposal_pdf(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    e_gev: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    spec: PilotStratumSpec,
    *,
    in_slope_coords: bool = True,
) -> np.ndarray:
    """
    Exact analytical proposal density q_k(x, y, E, tx, ty, pdg) in FP64 (Blueprint §5 WP2):
      q_k = (1/2) * 1_{r in [rmin, rmax]} / (pi*(rmax^2 - rmin^2))
            * 1_{E in [Emin, Emax]} / (E * ln(Emax/Emin))
            * sqrt(2/pi) / sigma * exp(-theta^2 / (2*sigma^2))
            * 1 / (2*pi)
            * [cos^3(theta) / sin(theta)]   (exact Jacobian from (theta, phi) to (tx, ty)!)
    """
    x_a = np.asarray(x_mm, dtype=np.float64)
    y_a = np.asarray(y_mm, dtype=np.float64)
    e_a = np.asarray(e_gev, dtype=np.float64)
    tx_a = np.asarray(tx, dtype=np.float64)
    ty_a = np.asarray(ty, dtype=np.float64)

    r = np.hypot(x_a - spec.x_center_mm, y_a - spec.y_center_mm)
    in_r = (r >= spec.r_min_mm) & (r <= spec.r_max_mm)
    in_e = (e_a >= spec.e_min_gev) & (e_a <= spec.e_max_gev)
    valid = in_r & in_e & np.isfinite(tx_a) & np.isfinite(ty_a)

    area = math.pi * (spec.r_max_mm ** 2 - spec.r_min_mm ** 2)
    log_e_span = math.log(spec.e_max_gev / spec.e_min_gev)

    tan_th = np.hypot(tx_a, ty_a)
    theta = np.arctan(tan_th)
    q_xy = 1.0 / max(area, 1e-12)
    q_e = 1.0 / np.maximum(e_a * log_e_span, 1e-12)
    q_th = math.sqrt(2.0 / math.pi) / spec.sigma_theta_rad * np.exp(
        -0.5 * (theta / spec.sigma_theta_rad) ** 2
    )
    q_phi = 1.0 / (2.0 * math.pi)
    pdf = 0.5 * q_xy * q_e * q_th * q_phi

    if in_slope_coords:
        cos_th = np.cos(theta)
        sin_th = np.maximum(np.sin(theta), 1e-9)
        jac = (cos_th ** 3) / sin_th
        pdf = pdf * jac

    return np.where(valid, pdf, 0.0)


def compute_veach_mis_weights(
    target_flux: np.ndarray,
    proposal_pdfs: Sequence[np.ndarray],
    stratum_counts: Sequence[int],
) -> tuple[np.ndarray, dict[str, float]]:
    """Veach balance-heuristic MIS weights & Kish N_eff diagnostics in FP64."""
    phi = np.asarray(target_flux, dtype=np.float64)
    n_tot = float(sum(int(c) for c in stratum_counts))
    if n_tot <= 0.0 or len(proposal_pdfs) == 0:
        z = np.zeros_like(phi, dtype=np.float64)
        return z, {"kish_neff": 0.0, "kish_neff_over_n": 0.0, "w_max_over_w_mean": 0.0, "support_hole_frac": 1.0}

    q_mix = np.zeros_like(phi, dtype=np.float64)
    for q_k, n_k in zip(proposal_pdfs, stratum_counts):
        if int(n_k) <= 0:
            continue
        q_mix += (float(n_k) / n_tot) * np.asarray(q_k, dtype=np.float64)

    pos_phi = np.isfinite(phi) & (phi > 0.0)
    supported = q_mix > 1e-30
    holes = pos_phi & (~supported)
    w = np.where(pos_phi & supported, phi / np.where(supported, q_mix, 1.0), 0.0)

    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    neff = (sw * sw / sw2) if sw2 > 0.0 else 0.0
    n_pos = int(np.count_nonzero(w > 0.0))
    w_mean = sw / max(n_pos, 1)
    w_max = float(np.max(w)) if w.size > 0 else 0.0
    stats = {
        "kish_neff": float(neff),
        "kish_neff_over_n": float(neff / max(len(w), 1)),
        "w_max_over_w_mean": float(w_max / max(w_mean, 1e-30)),
        "support_hole_frac": float(np.count_nonzero(holes) / max(int(np.count_nonzero(pos_phi)), 1)),
    }
    return w, stats


# ---------------------------------------------------------------------------
# 8. 2-Fold Cross-Fitted Zero-Bias MFMC Control Variate (Blueprint §5 WP3)
# ---------------------------------------------------------------------------

def crossfit_mfmc_estimate(
    y_hf: np.ndarray,
    y_lf_paired: np.ndarray,
    y_lf_highstat_mean: float,
    y_lf_highstat_var: float,
    *,
    fold_mask_a: np.ndarray | None = None,
    weights_hf: np.ndarray | None = None,
    alpha_clip: tuple[float, float] = (0.0, 2.0),
) -> dict[str, float]:
    """
    Exact 2-fold cross-fitted Multi-Fidelity Monte Carlo (MFMC) estimator:
        mu_MFMC = Ybar_1 + (nA/m1)*alpha_B*(Ybar_2_m2 - Ybar_2_A)
                         + (nB/m1)*alpha_A*(Ybar_2_m2 - Ybar_2_B)
    Strictly zero surrogate bias (`E[mu_MFMC] == E[Ybar_1]` identically when
    `E[Ybar_2_m2] == E[Ybar_2_A] == E[Ybar_2_B]`). Reports honest `var_reduction_factor`
    without clamping inflation at 1.0!
    """
    y1 = np.asarray(y_hf, dtype=np.float64)
    y2 = np.asarray(y_lf_paired, dtype=np.float64)
    if weights_hf is not None:
        w = np.asarray(weights_hf, dtype=np.float64)
        z1 = w * y1
        z2 = w * y2
    else:
        z1 = y1
        z2 = y2

    m1 = int(z1.size)
    if m1 < 4:
        val = float(np.mean(z1)) if m1 > 0 else 0.0
        v_hf = float(np.var(z1, ddof=1) / max(m1, 1)) if m1 > 1 else 0.0
        return {
            "mu_mfmc": val,
            "mu_hf": val,
            "var_mfmc": v_hf,
            "var_hf": v_hf,
            "alpha_a": 0.0,
            "alpha_b": 0.0,
            "alpha_mean": 0.0,
            "rho12_cv": 0.0,
            "rho12_infold_avg": 0.0,
            "var_reduction_factor": 1.0,
            "m1": float(m1),
        }

    if fold_mask_a is None:
        ma = (np.arange(m1) % 2) == 0
    else:
        ma = np.asarray(fold_mask_a, dtype=bool)
    mb = ~ma
    na = int(np.count_nonzero(ma))
    nb = int(np.count_nonzero(mb))
    if na < 2 or nb < 2:
        ma = (np.arange(m1) % 2) == 0
        mb = ~ma
        na = int(np.count_nonzero(ma))
        nb = int(np.count_nonzero(mb))

    z1_a, z2_a = z1[ma], z2[ma]
    z1_b, z2_b = z1[mb], z2[mb]

    def _fit_alpha_and_rho(u1: np.ndarray, u2: np.ndarray) -> tuple[float, float]:
        d1 = u1 - float(np.mean(u1))
        d2 = u2 - float(np.mean(u2))
        v1 = float(np.dot(d1, d1)) / max(len(u1) - 1, 1)
        v2 = float(np.dot(d2, d2)) / max(len(u2) - 1, 1)
        cov12 = float(np.dot(d1, d2)) / max(len(u1) - 1, 1)
        if v2 <= 1e-30 or v1 <= 1e-30:
            return 0.0, 0.0
        alpha = float(np.clip(cov12 / v2, alpha_clip[0], alpha_clip[1]))
        rho = float(np.clip(cov12 / math.sqrt(v1 * v2), -1.0, 1.0))
        return alpha, rho

    alpha_a, rho_a = _fit_alpha_and_rho(z1_a, z2_a)
    alpha_b, rho_b = _fit_alpha_and_rho(z1_b, z2_b)

    y1_bar = float(np.mean(z1))
    y2_a_bar = float(np.mean(z2_a))
    y2_b_bar = float(np.mean(z2_b))
    y2_m2 = float(y_lf_highstat_mean)

    wa = float(na) / float(m1)
    wb = float(nb) / float(m1)
    mu_mfmc = y1_bar + wa * alpha_b * (y2_m2 - y2_a_bar) + wb * alpha_a * (y2_m2 - y2_b_bar)

    res_a = z1_a - alpha_b * z2_a
    res_b = z1_b - alpha_a * z2_b
    var_res_a = float(np.var(res_a, ddof=1)) / float(na)
    var_res_b = float(np.var(res_b, ddof=1)) / float(nb)
    alpha_bar = wa * alpha_b + wb * alpha_a
    var_mfmc = (wa * wa) * var_res_a + (wb * wb) * var_res_b + (alpha_bar * alpha_bar) * max(0.0, float(y_lf_highstat_var))
    var_hf = float(np.var(z1, ddof=1)) / float(m1)

    def _oof_corr(u1: np.ndarray, u2: np.ndarray, a_hat: float) -> float:
        if a_hat <= 0.0:
            return 0.0
        v1 = float(np.var(u1, ddof=1))
        if v1 <= 1e-30:
            return 0.0
        vr = float(np.var(u1 - a_hat * u2, ddof=1))
        return math.sqrt(max(0.0, 1.0 - vr / v1))

    rho_cv = 0.5 * (_oof_corr(z1_a, z2_a, alpha_b) + _oof_corr(z1_b, z2_b, alpha_a))
    vrf = (var_hf / var_mfmc) if var_mfmc > 1e-30 else 1.0

    return {
        "mu_mfmc": float(mu_mfmc),
        "mu_hf": float(y1_bar),
        "var_mfmc": float(max(0.0, var_mfmc)),
        "var_hf": float(max(0.0, var_hf)),
        "alpha_a": float(alpha_a),
        "alpha_b": float(alpha_b),
        "alpha_mean": float(alpha_bar),
        "rho12_cv": float(rho_cv),
        "rho12_infold_avg": float(0.5 * (rho_a + rho_b)),
        "var_reduction_factor": float(vrf),
        "m1": float(m1),
    }


# ---------------------------------------------------------------------------
# 9. MFMCGeomMuonEngine (Contract 4 Export)
# ---------------------------------------------------------------------------

def _get_vn_edges_from_calib(calib: Mapping[str, Any] | None) -> tuple[float, float, float, float]:
    """Read fitted VetoNu 4-edge tomography cleanly, guarding against None values."""
    if calib and isinstance(calib.get("vetonu_4edge_tomo"), Mapping):
        t = calib["vetonu_4edge_tomo"]
        src = t.get("or", t.get("combined", t))
        if isinstance(src, Mapping):
            vals = [src.get(k) for k in ("x_L", "x_R", "y_B", "y_T")]
            if all(v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals):
                return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
    return (VN_X_MIN_MM, VN_X_MAX_MM, VN_Y_MIN_MM, VN_Y_MAX_MM)


def _extract_2025_over_2023_flux_ratio(calib: Mapping[str, Any] | None) -> float:
    """Handle scalar float AND WP1 Canonical Contract Lock dict (`total_ratio` + `mu-/mu+`)."""
    if not calib or not isinstance(calib.get("flux_5d_by_era"), Mapping):
        return 1.0
    raw = calib["flux_5d_by_era"].get("fluka_2025_over_2023_ratio", 1.0)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)) and float(raw) > 0.0:
        return float(raw)
    if isinstance(raw, Mapping):
        tr = raw.get("total_ratio")
        if tr is not None and isinstance(tr, (int, float)) and not isinstance(tr, bool) and math.isfinite(float(tr)) and float(tr) > 0.0:
            return float(tr)
        ratios: list[float] = []
        for qk in ("mu-", "mu+"):
            qobj = raw.get(qk)
            if isinstance(qobj, Mapping):
                rsr = qobj.get("radial_shape_ratio", {})
                if isinstance(rsr, Mapping):
                    for rlbl in ("r_100_160", "r_160_280", "r_0_100"):
                        robj = rsr.get(rlbl)
                        if isinstance(robj, Mapping):
                            rv = robj.get("ratio_2025_over_2023")
                            if rv is not None and isinstance(rv, (int, float)) and not isinstance(rv, bool) and math.isfinite(float(rv)) and float(rv) > 0.0:
                                ratios.append(float(rv))
        if ratios:
            return float(np.mean(ratios))
    return 1.0


def _eval_rule_mask_on_rays(rays: Mapping[str, np.ndarray], rule: Any, calib: Mapping[str, Any] | None = None) -> np.ndarray:
    """Evaluate a Contract-4 CutRule (circle or box_aligned) on ray-traced f^(2) outputs."""
    r_max = rays["r_max"]
    r_ift = rays["r_ift"]
    r_vn = rays["r_vn"]
    theta = rays["theta_mrad"]
    pz0 = rays["pz0_gev"]
    vn_miss = rays["vn_miss"] != 0

    m = (
        vn_miss
        & np.isfinite(pz0) & (pz0 > float(rule.pz_min_gev))
        & np.isfinite(r_max) & (r_max < float(rule.r_max_mm))
        & np.isfinite(theta) & (theta < float(rule.theta_mrad))
    )

    if getattr(rule, "coord_mode", "circle") == "box_aligned":
        edges = _get_vn_edges_from_calib(calib)
        x_vn, y_vn = rays["x_vn"], rays["y_vn"]
        d_in_vn = np.minimum(
            np.minimum(x_vn - edges[0], edges[1] - x_vn),
            np.minimum(y_vn - edges[2], edges[3] - y_vn),
        )
        x_v1, y_v1 = rays["x_v1"], rays["y_v1"]
        d_in_box = np.minimum(
            np.minimum(x_v1 - FNB_X_MIN_MM, FNB_X_MAX_MM - x_v1),
            np.minimum(y_v1 - FNB_Y_MIN_MM, FNB_Y_MAX_MM - y_v1),
        )
        m &= (d_in_vn >= float(rule.d_in_vn_mm)) & (d_in_box >= float(rule.d_in_box_mm))
    else:
        m &= (r_vn < float(rule.r_vn_mm)) & (r_ift < float(rule.r_ift_mm))

    if bool(getattr(rule, "use_vetogm_veto", False)):
        m &= (rays["vetogm_hit"] == 0)

    return m


Y_EDGES_S224 = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
QOP_EDGES_S224 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)

FASERNU_LUMI_FB = 265.89
CALONU_LUMI_FB = 70.03
CALONU_WP2_PILOT_LUMI_FB = CALONU_LUMI_FB  # Canonical `s224` & WP2-Val-R5 `ERA_LUMI_FB["2024_CaloNu"] = 70.03`
VETOGM_LIVE_LUMI_FB = 59.16
RUN3_TOTAL_LUMI_FB = 335.92


def eval_analytic_flux_prior(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    e_gev: np.ndarray,
    charge: np.ndarray,
    *,
    lumi_fb: float = FASERNU_LUMI_FB,
) -> np.ndarray:
    """
    Exact FP64 analytical 5D FASER Run-3 muon flux density `dN / (dx dy dtx dty dE)`
    (units: `mm^-2 GeV^-1`, matching WP2 `s227_custom_mc_validator.py:550-620` 1:1).
    Normalized to `1.8e7 * lumi_fb` muons traversing `r < 350 mm` (NEVER multiplying
    by WP1's dimensionless `total_muon_flux_norm` as a muon count!).
    """
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    tx_a = np.asarray(tx, dtype=np.float64)
    ty_a = np.asarray(ty, dtype=np.float64)
    e = np.asarray(e_gev, dtype=np.float64)
    q = np.asarray(charge, dtype=np.float64)

    e_min = 25.0
    e_max = 2000.0
    e_tol = 1.0e-6 * e_max
    valid = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(tx_a) & np.isfinite(ty_a)
        & np.isfinite(e) & (e >= e_min - e_tol) & (e <= e_max + e_tol)
    )
    phi = np.zeros_like(x, dtype=np.float64)
    if not np.any(valid):
        return phi

    dx = x[valid] - VN_CENTER_X_MM
    dy = y[valid] - VN_CENTER_Y_MM
    r2 = dx * dx + dy * dy
    th2 = tx_a[valid] * tx_a[valid] + ty_a[valid] * ty_a[valid]
    ev = np.maximum(e[valid], 1.0e-9)

    f_xy = (
        0.72 / (2.0 * math.pi * 110.0 * 110.0) * np.exp(-0.5 * r2 / (110.0 * 110.0))
        + 0.28 / (2.0 * math.pi * 230.0 * 230.0) * np.exp(-0.5 * r2 / (230.0 * 230.0))
    )
    sig_ang = np.sqrt(0.004 * 0.004 + (0.9 / ev) ** 2)
    f_ang = (
        0.85 / (2.0 * math.pi * sig_ang * sig_ang) * np.exp(-0.5 * th2 / (sig_ang * sig_ang))
        + 0.15 / (2.0 * math.pi * (3.0 * sig_ang) ** 2) * np.exp(-0.5 * th2 / ((3.0 * sig_ang) ** 2))
    )
    alpha = 1.35
    norm_e = ((e_min / 100.0) ** (-alpha) - (e_max / 100.0) ** (-alpha)) / alpha
    f_e = (((ev / 100.0) ** (-alpha)) / norm_e) / ev
    q_factor = np.where(q[valid] > 0.0, 0.52, 0.48)
    total_muons = 1.8e7 * float(lumi_fb)
    phi[valid] = total_muons * q_factor * f_xy * f_ang * f_e
    return phi


def eval_target_flux_for_era(
    era: str,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    e_gev: np.ndarray,
    charge: np.ndarray,
    calib: Mapping[str, Any] | None = None,
    *,
    lumi_fb: float = FASERNU_LUMI_FB,
) -> np.ndarray:
    """
    Evaluate target 5D muon flux density `dN / (dx dy dtx dty dE)` matching WP2 1:1:
      - Base normalization: `1.8e7 * lumi_fb` (NEVER using WP1's dimensionless
        `total_muon_flux_norm` as a muon count!).
      - Optional shape-only `exp(log_ratio_3d_grid)` from WP1 Contract-2
        `flux_5d_by_era["eras"][era7]["by_charge"]["mu-"|"mu+"]` with `r = hypot(x, y)`
        around `(0, 0)` and `np.isfinite` guard before `np.clip`.
    """
    base_phi = eval_analytic_flux_prior(x_mm, y_mm, tx, ty, e_gev, charge, lumi_fb=lumi_fb)
    if not isinstance(calib, Mapping):
        return base_phi
    flux_map = calib.get("flux_5d_by_era")
    if not isinstance(flux_map, Mapping):
        return base_phi

    era7 = "2025" if era in ("2025_p0013", "2025_p0014") else era
    eras_dict = flux_map.get("eras")
    edges = flux_map.get("lookup_edges")
    if not (isinstance(eras_dict, Mapping) and era7 in eras_dict and isinstance(edges, Mapping)):
        return base_phi
    era_entry = eras_dict[era7]
    if not isinstance(era_entry, Mapping):
        return base_phi
    by_charge = era_entry.get("by_charge")
    if not isinstance(by_charge, Mapping):
        return base_phi

    r_edges = np.asarray(edges.get("r_vn_mm", []), dtype=np.float64)
    th_edges = np.asarray(edges.get("theta_mrad", []), dtype=np.float64)
    lnp_edges = np.asarray(edges.get("ln_p_gev", []), dtype=np.float64)
    if r_edges.size < 2 or th_edges.size < 2 or lnp_edges.size < 2:
        return base_phi

    r_arr = np.hypot(np.asarray(x_mm, dtype=np.float64), np.asarray(y_mm, dtype=np.float64))
    th_mrad = 1000.0 * np.arctan(np.hypot(np.asarray(tx, dtype=np.float64), np.asarray(ty, dtype=np.float64)))
    lnp_arr = np.log(np.maximum(np.asarray(e_gev, dtype=np.float64), 1.0e-3))
    q_arr = np.asarray(charge, dtype=np.float64)

    ir = np.clip(np.searchsorted(r_edges, r_arr, side="right") - 1, 0, r_edges.size - 2)
    ith = np.clip(np.searchsorted(th_edges, th_mrad, side="right") - 1, 0, th_edges.size - 2)
    ilp = np.clip(np.searchsorted(lnp_edges, lnp_arr, side="right") - 1, 0, lnp_edges.size - 2)

    shape_mult = np.ones(r_arr.size, dtype=np.float64)
    expected_shape = (r_edges.size - 1, th_edges.size - 1, lnp_edges.size - 1)
    for q_lbl, is_pos in (("mu-", False), ("mu+", True)):
        q_rec = by_charge.get(q_lbl)
        if not isinstance(q_rec, Mapping) or q_rec.get("valid") is not True:
            continue
        q_mask = (q_arr > 0.0) if is_pos else (q_arr < 0.0)
        if not np.any(q_mask):
            continue
        lr_raw = q_rec.get("log_ratio_3d_grid")
        if lr_raw is None:
            continue
        lr_arr = np.asarray(lr_raw, dtype=np.float64)
        if lr_arr.shape != expected_shape:
            continue
        lr_sel = lr_arr[ir[q_mask], ith[q_mask], ilp[q_mask]]
        lr_safe = np.where(np.isfinite(lr_sel), np.clip(lr_sel, -6.0, 6.0), 0.0)
        shape_mult[q_mask] = np.exp(lr_safe)

    return base_phi * shape_mult


def _assign_analysis_bin_30(
    pz0_gev: np.ndarray,
    charge: np.ndarray,
    theta_mrad: np.ndarray,
    y_nu_reco: np.ndarray | None = None,
    *,
    p0_gev: np.ndarray | None = None,
    r_vn_mm: np.ndarray | None = None,
) -> np.ndarray:
    """
    Exact Stage 224/226/227 30-bin ordering matching `s224_fast_xsec_engine.py:211-215,934-942`
    and `transfer_tensors_4st.json` (`eff_ratio_30`):
      - `Y_EDGES = [8.5, 9.0, 9.25, 9.5, 10.0, 99.0]` (`5` rapidity bins `iy in 0..4`)
      - `e_est = p0_gev / 0.8`, `q_over_p = charge / e_est`
      - `QOP_EDGES = [-1/100, -1/300, -1/600, -1/1000, +1/1000, +1/300, +1/100]` (`ie6 in 0..5`):
          ie6 = 0: mu^- (q < 0), e_est in [100, 300) GeV
          ie6 = 1: mu^- (q < 0), e_est in [300, 600) GeV
          ie6 = 2: mu^- (q < 0), e_est in [600, 1000) GeV
          ie6 = 3: mu^- or mu^+, e_est >= 1000 GeV (`>1 TeV` charge-merged)
          ie6 = 4: mu^+ (q > 0), e_est in [300, 1000) GeV
          ie6 = 5: mu^+ (q > 0), e_est in [100, 300) GeV
      - `bin30 = iy * 6 + ie6`.
    """
    pz = np.asarray(pz0_gev, dtype=np.float64)
    q = np.asarray(charge, dtype=np.float64)
    th = np.asarray(theta_mrad, dtype=np.float64)

    if p0_gev is not None:
        p0 = np.asarray(p0_gev, dtype=np.float64)
        p0 = np.where(np.isfinite(p0) & (p0 > 0.0), p0, np.maximum(pz, 1.0))
    else:
        cos_th = np.maximum(np.cos(np.clip(th * 1.0e-3, 0.0, 1.4)), 0.1)
        p0 = np.maximum(pz, 1.0) / cos_th

    e_est = np.maximum(p0 / 0.8, 1.0)
    q_sgn = np.where(q < 0.0, -1.0, 1.0)
    q_over_p = q_sgn / e_est
    ie6 = np.clip(np.digitize(q_over_p, QOP_EDGES_S224) - 1, 0, 5)

    # Rapidity from IP1 (z = 480 m) matching s224_fast_xsec_engine.py:929-931
    if r_vn_mm is not None:
        r_rel = np.maximum(np.asarray(r_vn_mm, dtype=np.float64), 1.0e-6)
        r_rel = np.where(np.isfinite(r_rel), r_rel, np.maximum(th * 4.0, 1.0))
    else:
        r_rel = np.maximum(np.where(np.isfinite(th), th * 4.0, 40.0), 1.0)
    theta_ip = np.arctan2(r_rel, 480000.0)
    y_from_r = -np.log(np.maximum(np.tan(0.5 * theta_ip), 1.0e-12))

    if y_nu_reco is not None:
        yv = np.asarray(y_nu_reco, dtype=np.float64)
        y_use = np.where(np.isfinite(yv) & (yv > 0.0), yv, y_from_r)
    else:
        y_use = y_from_r

    iy = np.clip(np.digitize(y_use, Y_EDGES_S224) - 1, 0, 4)
    return np.clip(iy * 6 + ie6, 0, N_ANALYSIS_BINS - 1).astype(np.int32)


class MFMCGeomMuonEngine:
    """
    Contract-4 Stage 227 Multi-Fidelity Monte Carlo Geometric-Muon Engine (R3):
      - Keeps independent HF muon streams (`mc_pilot` Prong-A `A0..A2`/`A3` cleanly separated
        from `B2025` `run==290010`, `fluka_v6`, `mc_muon_eos`) and combines them per bin via
        inverse-variance weighting (so `mc_pilot` owns the perimeter instead of being drowned
        at `0.13%` by global `N_eff`!).
      - Exact zero-bias 2-fold cross-fitted MFMC on WP2 Prong-A `mc_pilot`: draws `m2`
        independent GPU rays from the EXACT SAME 4-stratum Veach-MIS proposal `q_mix(x)` +
        `phi_target(x)` (`1.8e7 * lumi_fb` + WP1 3D shape), with ZERO post-hoc `lf_norm_ratio`!
      - Real 1-parameter `L_Eff` CR anchor on `CR-VetoGm-Prompt` (`W3`) with matched cuts &
        exact `59.16 fb^-1` VetoGm live-era lumi.
      - Pure-MC Gamma-Poisson upper bound `mc_gamma_poisson_ul` (NEVER feeding tiny MC yields
        as Data Poisson counts `k_obs` into `leff_profile_ul`!).
    """

    def __init__(
        self,
        soa: Mapping[str, Any],
        calib: Mapping[str, Any] | None = None,
        *,
        device: str = "cuda",
        fieldtable_path: str | Path | None = None,
        m2_default: int = 2_000_000,
        seed: int = 20261217,
    ) -> None:
        _configure_strict_fp64_torch()
        self.soa = soa
        self.calib = dict(calib) if calib is not None else {}
        self.device = str(device)
        self.seed = int(seed)
        self.m2_default = int(m2_default)
        self.field_table = load_faser_field_table(fieldtable_path)
        self.vn_edges = _get_vn_edges_from_calib(self.calib)

        # Idempotently normalize raw mc_phys streams before extracting HF pools!
        from s227_unified_bkg_engine import normalize_mc_phys_weights_to_335p92_fb
        self._mc_norm_scales = normalize_mc_phys_weights_to_335p92_fb(self.soa, self.calib)

        self._stream_pools: dict[str, dict[str, np.ndarray]] = self._extract_independent_hf_streams()
        self._hf_streams = self._assemble_hf_muon_pool()
        self._lf_paired_by_stream: dict[str, dict[str, np.ndarray]] = {}
        self._lf_paired_cache: dict[str, np.ndarray] | None = None
        self._lf_highstat_fn_cache: dict[str, Any] | None = None
        self._lf_highstat_calonu_cache: dict[str, Any] | None = None
        self._lf_highstat_cache: dict[str, Any] | None = None
        self._last_runtime_s: float = 0.0

    @staticmethod
    def _standardize_stream(st: Mapping[str, Any], mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        n_full = int(len(st["pz0_gev"]))
        idx = np.arange(n_full, dtype=np.int64) if mask is None else np.flatnonzero(mask)
        n = int(idx.size)
        cols_req = (
            "run", "event_id", "period_id", "flags_s227", "weight", "q0_raw", "q1_raw", "q0_red", "q1_red",
            "gm0_q_raw", "gm1_q_raw", "gm0_dt_raw", "gm1_dt_raw",
            "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q", "ps0_q_maxraw", "ps1_q_maxraw",
            "p0_gev", "pz0_gev", "px0_gev", "py0_gev", "charge",
            "n_layers", "ndof", "chi2_ndf", "theta_mrad",
            "r_max", "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn", "x_v1", "y_v1",
            "truth_px_gev", "truth_py_gev", "truth_pz_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm",
            "truth_pdg", "stratum_id", "w_gen", "q_proposal",
        )
        out: dict[str, np.ndarray] = {}
        for c in cols_req:
            if c in st and st[c] is not None:
                arr = np.asarray(st[c])
                out[c] = arr[idx] if arr.shape[0] == n_full else np.full(n, 0.0, dtype=np.float64)
            else:
                if c in ("run", "period_id", "charge", "n_layers", "truth_pdg", "stratum_id"):
                    dtype: Any = np.int32
                    dv: Any = 9 if c == "n_layers" else 0
                elif c == "event_id":
                    dtype, dv = np.uint64, 0
                elif c == "flags_s227":
                    dtype, dv = np.uint32, 1
                else:
                    dtype = np.float64
                    dv = (
                        -1.0 if c in ("q0_red", "q1_red")
                        else (100.0 if c in ("v20_q", "v21_q", "tim_q_match")
                              else (10.0 if c.startswith("ps")
                                    else (12.0 if c == "ndof"
                                          else (1.5 if c == "chi2_ndf" else 0.0))))
                    )
                out[c] = np.full(n, dv, dtype=dtype)
        runs_s = np.asarray(out["run"], dtype=np.int32)
        per_s = np.asarray(out["period_id"], dtype=np.int32)
        fl_s = np.asarray(out["flags_s227"], dtype=np.uint32)
        sid_s = np.asarray(out["stratum_id"], dtype=np.int32)
        # Exact WP2 mapping: A0=0 (290000), A1=1 (290001), A2=2 (290002), A3=3 (290003), B2025=4 (290010)!
        # Gate `sid_s == 3` strictly on `runs_s >= 290000` so `100120` (`mu_floor`, sid=3) is NEVER mis-flagged as CaloNu!
        is_cn = (
            ((fl_s & (1 << 14)) != 0)
            | (per_s == 3)
            | np.isin(runs_s, (100049, 100050, 290003))
            | ((sid_s == 3) & (runs_s >= 290000))
        )
        out["is_calonu_row"] = is_cn.astype(np.uint8)
        return out

    def _extract_independent_hf_streams(self) -> dict[str, dict[str, np.ndarray]]:
        """
        Keep independent HF muon streams cleanly separated (exact WP2-R4 IDs!):
          - `mc_pilot_fn`: Prong-A FASERnu (`A0..A2`, `runs 290000..290002`, `sid 0..2`),
            strictly excluding `B2025` (`run==290010, sid==4`), canaries `{290901, 290902}`,
            and `A3` CaloNu (`run==290003, sid==3`) so `59.16 fb^-1` is NEVER double-counted!
          - `mc_pilot_cn`: Prong-A CaloNu (`A3`, `run==290003`, `sid==3`, `period_id==3`).
          - `fluka_v6`: official Run-3 FLUKA V6.
          - `mc_muon_eos`: official `100xxx` particle guns (diagnostic/cross-check only!).
        """
        pools: dict[str, dict[str, np.ndarray]] = {}
        mp = self.soa.get("mc_pilot")
        if mp is not None and len(mp.get("pz0_gev", ())) > 0:
            n_mp = int(len(mp["pz0_gev"]))
            runs_mp = np.asarray(mp.get("run", np.zeros(n_mp, dtype=np.int32)), dtype=np.int32)
            sid_mp = np.asarray(mp.get("stratum_id", np.zeros(n_mp, dtype=np.int32)), dtype=np.int32)
            per_mp = np.asarray(mp.get("period_id", np.zeros(n_mp, dtype=np.int32)), dtype=np.int32)
            fl_mp = np.asarray(mp.get("flags_s227", np.zeros(n_mp, dtype=np.uint32)), dtype=np.uint32)
            is_b2025_or_canary = (
                (runs_mp == 290010) | (sid_mp == 4) | np.isin(runs_mp, (290901, 290902))
            )
            is_cn = (
                ((fl_mp & (1 << 14)) != 0) | (per_mp == 3) | (runs_mp == 290003) | (sid_mp == 3)
            ) & (~is_b2025_or_canary)
            m_fn = (~is_b2025_or_canary) & (~is_cn)
            m_cn = is_cn
            if np.any(m_fn):
                pools["mc_pilot_fn"] = self._standardize_stream(mp, m_fn)
            if np.any(m_cn):
                pools["mc_pilot_cn"] = self._standardize_stream(mp, m_cn)

        for sk in ("fluka_v6", "mc_muon_eos"):
            st = self.soa.get(sk)
            if st is not None and len(st.get("pz0_gev", ())) > 0:
                pools[sk] = self._standardize_stream(st)
        return pools

    def _assemble_hf_muon_pool(self) -> dict[str, np.ndarray]:
        """Concatenate present HF streams for diagnostic inspection (bending check, truth access)."""
        if not self._stream_pools:
            return {}
        keys = list(self._stream_pools.keys())
        cols = [k for k in self._stream_pools[keys[0]].keys()]
        out: dict[str, np.ndarray] = {}
        for c in cols:
            out[c] = np.concatenate([self._stream_pools[sk][c] for sk in keys], axis=0)
        return out

    def _run_paired_lf_for_stream(self, name: str, st: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if name in self._lf_paired_by_stream:
            return self._lf_paired_by_stream[name]
        pz_t = np.asarray(st["truth_pz_gev"], dtype=np.float64)
        px_t = np.asarray(st["truth_px_gev"], dtype=np.float64)
        py_t = np.asarray(st["truth_py_gev"], dtype=np.float64)
        vx_t = np.asarray(st["truth_vx_mm"], dtype=np.float64)
        vy_t = np.asarray(st["truth_vy_mm"], dtype=np.float64)
        vz_t = np.asarray(st["truth_vz_mm"], dtype=np.float64)
        pdg_t = np.asarray(st["truth_pdg"], dtype=np.int32)

        has_truth = np.isfinite(pz_t) & (pz_t > 1.0)
        pz_use = np.where(has_truth, pz_t, np.maximum(np.asarray(st["pz0_gev"], dtype=np.float64), 1.0))
        px_use = np.where(has_truth, px_t, np.asarray(st["px0_gev"], dtype=np.float64))
        py_use = np.where(has_truth, py_t, np.asarray(st["py0_gev"], dtype=np.float64))
        tx0 = px_use / np.maximum(pz_use, 1.0)
        ty0 = py_use / np.maximum(pz_use, 1.0)
        p0 = np.sqrt(px_use ** 2 + py_use ** 2 + pz_use ** 2)

        # When truth vertex is absent, back-propagate straight from VetoNu plane (-3112 mm) to z_gen (-3200 mm)!
        z_start = np.where(has_truth & np.isfinite(vz_t), vz_t, VN_CENTER_Z_MM)
        dz_back = Z_GEN_PLANE_MM - z_start
        x0 = np.where(has_truth & np.isfinite(vx_t), vx_t, np.asarray(st["x_vn"], dtype=np.float64)) + tx0 * dz_back
        y0 = np.where(has_truth & np.isfinite(vy_t), vy_t, np.asarray(st["y_vn"], dtype=np.float64)) + ty0 * dz_back
        q = np.where(pdg_t == 13, -1.0, np.where(pdg_t == -13, 1.0, np.where(np.asarray(st["charge"]) < 0, -1.0, 1.0)))

        is_cn = np.asarray(st.get("is_calonu_row", np.zeros(len(x0), dtype=np.uint8)), dtype=bool)
        if np.any(is_cn) and np.any(~is_cn):
            idx_fn = np.flatnonzero(~is_cn)
            idx_cn = np.flatnonzero(is_cn)
            r_fn = raytrace_f2_fp64(
                x0[idx_fn], y0[idx_fn], tx0[idx_fn], ty0[idx_fn], p0[idx_fn], q[idx_fn],
                self.field_table, is_calonu=False, seed_base=self.seed ^ 0x51A7, vn_edges=self.vn_edges, device=self.device,
            )
            r_cn = raytrace_f2_fp64(
                x0[idx_cn], y0[idx_cn], tx0[idx_cn], ty0[idx_cn], p0[idx_cn], q[idx_cn],
                self.field_table, is_calonu=True, seed_base=self.seed ^ 0xCA10, vn_edges=self.vn_edges, device=self.device,
            )
            merged: dict[str, np.ndarray] = {}
            for k in r_fn:
                arr = np.empty(len(x0), dtype=r_fn[k].dtype)
                arr[idx_fn] = r_fn[k]
                arr[idx_cn] = r_cn[k]
                merged[k] = arr
            merged["charge"] = q.copy()
            merged["tx_vn"] = tx0.copy()
            merged["ty_vn"] = ty0.copy()
            self._lf_paired_by_stream[name] = merged
        else:
            r_one = raytrace_f2_fp64(
                x0, y0, tx0, ty0, p0, q, self.field_table,
                is_calonu=bool(np.all(is_cn)), seed_base=self.seed ^ (0xCA10 if bool(np.all(is_cn)) else 0x51A7),
                vn_edges=self.vn_edges, device=self.device,
            )
            r_one["charge"] = q.copy()
            r_one["tx_vn"] = tx0.copy()
            r_one["ty_vn"] = ty0.copy()
            self._lf_paired_by_stream[name] = r_one
        return self._lf_paired_by_stream[name]

    def _ensure_paired_lf(self) -> dict[str, np.ndarray]:
        """Run f^(2) on exact HF truth initial states (handling BOTH FASERnu and CaloNu!)."""
        if self._lf_paired_cache is not None:
            return self._lf_paired_cache
        if not self._hf_streams:
            self._lf_paired_cache = {}
            return self._lf_paired_cache
        self._lf_paired_cache = self._run_paired_lf_for_stream("_all_hf", self._hf_streams)
        return self._lf_paired_cache

    def sample_perimeter_lf_rays(
        self,
        m2: int | None = None,
        *,
        is_calonu: bool = False,
        lumi_fb: float | None = None,
        era: str = "2025_p0014",
        stratum_fracs: Sequence[float] | None = None,
        chunk_size: int = 1_000_000,
    ) -> dict[str, np.ndarray]:
        """
        Generate `m2` independent perimeter muon rays from the EXACT SAME WP2 4-stratum
        Veach-MIS proposal `q_mix(x)` and exact physical target flux `phi_target(x)`
        (`1.8e7 * lumi_fb` + WP1 3D shape, zero post-hoc `sum(w_hf)` rescaling, zero
        `lf_norm_ratio`!), and trace through fused FP64 CUDA/CPU `f^(2)`.
        Canonical weight key: `rays["w_ray"]` (physical muons per ray).
        """
        n_rays = int(self.m2_default if m2 is None else m2)
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed + (777 if is_calonu else 111))

        strata = DEFAULT_CALONU_STRATA if is_calonu else DEFAULT_TI12MC04_STRATA
        if stratum_fracs is not None and len(stratum_fracs) == len(strata):
            fracs = np.asarray(stratum_fracs, dtype=np.float64)
            fracs = fracs / max(float(np.sum(fracs)), 1e-12)
        else:
            fracs = np.array([1.0], dtype=np.float64) if is_calonu else np.array([0.15, 0.55, 0.30], dtype=np.float64)
        counts = np.round(fracs * n_rays).astype(np.int64)
        counts[-1] = n_rays - int(np.sum(counts[:-1]))

        x0_l, y0_l, tx0_l, ty0_l, p0_l, q_l = [], [], [], [], [], []
        for spec, nk in zip(strata, counts):
            nk_i = int(nk)
            if nk_i <= 0:
                continue
            u_r = rng.random(nk_i)
            r = np.sqrt(spec.r_min_mm ** 2 + u_r * (spec.r_max_mm ** 2 - spec.r_min_mm ** 2))
            phi_pos = 2.0 * math.pi * rng.random(nk_i)
            x0_l.append(spec.x_center_mm + r * np.cos(phi_pos))
            y0_l.append(spec.y_center_mm + r * np.sin(phi_pos))

            u_e = rng.random(nk_i)
            e = spec.e_min_gev * np.exp(u_e * math.log(spec.e_max_gev / spec.e_min_gev))
            p0_l.append(e)

            th = np.minimum(np.abs(rng.normal(0.0, spec.sigma_theta_rad, size=nk_i)), 0.45)
            phi_dir = 2.0 * math.pi * rng.random(nk_i)
            tan_th = np.tan(th)
            tx0_l.append(tan_th * np.cos(phi_dir))
            ty0_l.append(tan_th * np.sin(phi_dir))
            q_l.append(np.where(rng.random(nk_i) < 0.5, -1.0, 1.0))

        x0 = np.concatenate(x0_l)
        y0 = np.concatenate(y0_l)
        tx0 = np.concatenate(tx0_l)
        ty0 = np.concatenate(ty0_l)
        p0 = np.concatenate(p0_l)
        q = np.concatenate(q_l)

        lumi_use = float((CALONU_LUMI_FB if is_calonu else FASERNU_LUMI_FB) if lumi_fb is None else lumi_fb)
        era_use = "2024_CaloNu" if is_calonu else era
        base_phi = eval_analytic_flux_prior(x0, y0, tx0, ty0, p0, q, lumi_fb=lumi_use)
        phi_target = eval_target_flux_for_era(
            era_use, x0, y0, tx0, ty0, p0, q, self.calib, lumi_fb=lumi_use
        )
        # Exact WP2 IS integral preservation (s227_custom_mc_validator.py:2007-2027):
        # when WP1's log_ratio_3d_grid modifies phi_target vs base_phi, multiply by sum_base / sum_era
        # so E[Ybar_2_m2] == E[Ybar_2_paired] identically (exact 1.8e7 * lumi_fb integral!).
        q_pdfs = [eval_stratum_proposal_pdf(x0, y0, p0, tx0, ty0, sp, in_slope_coords=True) for sp in strata]
        w_mis_raw, mis_stats = compute_veach_mis_weights(phi_target, q_pdfs, [int(c) for c in counts])
        w_base_raw, _ = compute_veach_mis_weights(base_phi, q_pdfs, [int(c) for c in counts])
        sum_base = float(np.sum(w_base_raw[np.isfinite(w_base_raw)]))
        sum_era = float(np.sum(w_mis_raw[np.isfinite(w_mis_raw)]))
        if math.isfinite(sum_base) and math.isfinite(sum_era) and sum_base > 0.0 and sum_era > 0.0:
            w_mis_raw = w_mis_raw * (sum_base / sum_era)
        w_ray = w_mis_raw / float(max(n_rays, 1))

        rays = raytrace_f2_fp64(
            x0, y0, tx0, ty0, p0, q, self.field_table,
            is_calonu=is_calonu, seed_base=self.seed + (99992 if is_calonu else 99991),
            vn_edges=self.vn_edges, device=self.device, chunk_size=chunk_size,
        )
        rays["w_ray"] = w_ray
        rays["charge"] = q
        rays["is_calonu"] = np.full(len(w_ray), 1 if is_calonu else 0, dtype=np.uint8)
        rays["lumi_fb"] = np.array([lumi_use], dtype=np.float64)
        rays["mis_kish_neff"] = np.array([mis_stats["kish_neff"]], dtype=np.float64)
        self._last_runtime_s = time.perf_counter() - t0
        return rays

    def verify_bending_sign_vs_hf(self) -> dict[str, float | bool]:
        """
        Directly verify magnetic-field bending sign (`By = -0.5761 T`) using:
          1. Median traced ray deflections `x_s3[q=+1] > x_s3[q=-1]` (median is robust
             against the 2% Pareto MCS tail!).
          2. Single-map Bore field checks at Dipoles 0, 1, 2 (`~ -0.576 T`, NO 3x summing)
             and Halbach wall return field `By(160, 0) > +0.10 T`.
          3. Cross-check against loaded HF muon streams (`self._hf_streams`) when populated!
        """
        n_test = 128
        x0 = np.zeros(n_test, dtype=np.float64)
        y0 = np.zeros(n_test, dtype=np.float64)
        tx0 = np.zeros(n_test, dtype=np.float64)
        ty0 = np.zeros(n_test, dtype=np.float64)
        p0 = np.full(n_test, 200.0, dtype=np.float64)
        q = np.where(np.arange(n_test) % 2 == 0, 1.0, -1.0)

        rays = raytrace_f2_cpu_fp64(x0, y0, tx0, ty0, p0, q, self.field_table, seed_base=12345)
        med_xs3_mup = float(np.median(rays["x_s3"][q > 0]))
        med_xs3_mum = float(np.median(rays["x_s3"][q < 0]))

        z_chk = np.array([DIPOLE_0_ZC_MM, DIPOLE_1_ZC_MM, DIPOLE_2_ZC_MM], dtype=np.float64)
        _, by_d, _ = eval_total_bfield_cpu(np.zeros(3), np.zeros(3), z_chk, self.field_table)
        _, by_wall, _ = eval_total_bfield_cpu(np.array([160.0]), np.array([0.0]), np.array([DIPOLE_1_ZC_MM]), self.field_table)

        bore_ok = bool(np.all((by_d < -0.50) & (by_d > -0.65)))
        wall_ok = bool(by_wall[0] > 0.10)
        ray_bend_ok = bool(med_xs3_mup > 0.0 and med_xs3_mum < 0.0 and (med_xs3_mup - med_xs3_mum) > 2.0)

        # Inspect loaded HF streams when present (x_ift - x_vn deflection sign parity vs charge)
        hf_checked = False
        hf_sign_ok = True
        hf_dx_mup = float("nan")
        hf_dx_mum = float("nan")
        if self._hf_streams and "charge" in self._hf_streams and "x_ift" in self._hf_streams and "x_vn" in self._hf_streams:
            q_hf = np.asarray(self._hf_streams["charge"], dtype=np.float64)
            dx_hf = np.asarray(self._hf_streams["x_ift"], dtype=np.float64) - np.asarray(self._hf_streams["x_vn"], dtype=np.float64)
            fin = np.isfinite(dx_hf) & np.isfinite(q_hf) & (np.abs(q_hf) > 0.5)
            m_pos = fin & (q_hf > 0.0)
            m_neg = fin & (q_hf < 0.0)
            if np.count_nonzero(m_pos) >= 10 and np.count_nonzero(m_neg) >= 10:
                hf_checked = True
                hf_dx_mup = float(np.median(dx_hf[m_pos]))
                hf_dx_mum = float(np.median(dx_hf[m_neg]))
                # Upstream of dipole 0 (z_vn -> z_ift), deflection is small/zero; if truth_px is available check px0 - truth_px
                px0_hf = np.asarray(self._hf_streams.get("px0_gev", np.zeros_like(q_hf)), dtype=np.float64)
                tpx_hf = np.asarray(self._hf_streams.get("truth_px_gev", np.full_like(q_hf, np.nan)), dtype=np.float64)
                has_t = fin & np.isfinite(px0_hf) & np.isfinite(tpx_hf) & (np.abs(tpx_hf) > 1e-6)
                if np.count_nonzero(has_t & (q_hf > 0.0)) >= 10 and np.count_nonzero(has_t & (q_hf < 0.0)) >= 10:
                    dpx_p = float(np.median((px0_hf - tpx_hf)[has_t & (q_hf > 0.0)]))
                    dpx_m = float(np.median((px0_hf - tpx_hf)[has_t & (q_hf < 0.0)]))
                    hf_sign_ok = bool(dpx_p >= dpx_m - 0.5)

        return {
            "by_dipole0_T": float(by_d[0]),
            "by_dipole1_T": float(by_d[1]),
            "by_dipole2_T": float(by_d[2]),
            "by_wall_160mm_T": float(by_wall[0]),
            "median_x_s3_mup_mm": med_xs3_mup,
            "median_x_s3_mum_mm": med_xs3_mum,
            "mean_x_s3_mup_mm": med_xs3_mup,
            "mean_x_s3_mum_mm": med_xs3_mum,
            "hf_streams_checked": hf_checked,
            "hf_sign_consistent": hf_sign_ok,
            "hf_med_dx_mup_mm": hf_dx_mup,
            "hf_med_dx_mum_mm": hf_dx_mum,
            "negative_by_sign_verified": bool(bore_ok and wall_ok and ray_bend_ok and hf_sign_ok),
            "mean_r_max_200gev_mm": float(np.median(rays["r_max"])),
        }

    def build_sat_weights(
        self,
        m2: int = 20_000_000,
        *,
        chunk_size: int = 1_000_000,
    ) -> dict[str, np.ndarray]:
        """
        Contract 4 API: generate `m2` perimeter rays (strict FP64) covering FULL Run-3
        (`FASERnu` `265.89 fb^-1` + `CaloNu` `70.03 fb^-1` = `335.92 fb^-1`) for 6D SAT binning!
        Also caches separate `_lf_highstat_fn_cache` & `_lf_highstat_calonu_cache` for exact MFMC.
        """
        m2_tot = int(max(m2, 100))
        m2_cn = max(20, int(round(m2_tot * (CALONU_LUMI_FB / RUN3_TOTAL_LUMI_FB))))
        m2_fn = max(80, m2_tot - m2_cn)
        t0 = time.perf_counter()
        rays_fn = self.sample_perimeter_lf_rays(
            m2=m2_fn, is_calonu=False, lumi_fb=FASERNU_LUMI_FB, chunk_size=chunk_size
        )
        rays_cn = self.sample_perimeter_lf_rays(
            m2=m2_cn, is_calonu=True, lumi_fb=CALONU_LUMI_FB, chunk_size=chunk_size
        )
        self._lf_highstat_fn_cache = rays_fn
        self._lf_highstat_calonu_cache = rays_cn

        combined: dict[str, np.ndarray] = {}
        for k in rays_fn:
            if k in ("lumi_fb", "mis_kish_neff"):
                continue
            combined[k] = np.concatenate([rays_fn[k], rays_cn[k]], axis=0)
        combined["lumi_fb"] = np.array([RUN3_TOTAL_LUMI_FB], dtype=np.float64)
        w_all = combined["w_ray"]
        sw = float(np.sum(w_all))
        sw2 = float(np.sum(w_all * w_all))
        combined["mis_kish_neff"] = np.array([(sw * sw / sw2) if sw2 > 0.0 else 0.0], dtype=np.float64)
        self._lf_highstat_cache = combined
        self._last_runtime_s = time.perf_counter() - t0
        return combined

    def evaluate(
        self,
        rule: Any,
        *,
        m2: int | None = None,
        allow_prd_legacy: bool = False,
    ) -> Any:
        """
        Contract 4 API: evaluate selection-agnostic B_geom (G1..G4) for ANY CutRule:
          - ZERO post-hoc `lf_norm_ratio`!
          - On WP2 Prong-A `mc_pilot` (`q_proposal > 0`, `A0..A2` + `A3`, excluding `B2025`),
            uses exact 2-fold cross-fitted MFMC with `m2` independent GPU rays drawn from the
            EXACT SAME `q_mix` & `phi_target` (`E[Ybar_2_m2] == E[Ybar_2_paired]` identically!).
          - Combines independent streams (`mc_pilot`, `fluka_v6`, `mc_muon_eos`) per bin via
            inverse-variance weighting so `mc_pilot` owns the perimeter (not drowned at 0.13%!).
          - Real 1-parameter `L_Eff` CR anchor on `CR-VetoGm-Prompt` (`W3`) with matched cuts
            & exact `59.16 fb^-1` VetoGm live-era lumi.
          - Exact MC Gamma-Poisson upper bound `mc_gamma_poisson_ul` (NEVER feeding MC yields
            as Data Poisson `k_obs` into `leff_profile_ul`!).
        """
        from s227_unified_bkg_engine import (
            BkgComponentResult,
            FLAG_DEAD_VN_HV,
            FLAG_VETOGM_ACTIVE,
            compute_calibrated_vetogm_dt_arrays,
            eval_cut_rule_mask,
            eval_vetonu_quiet_mask,
            extract_vetogm_offsets_map,
        )

        if self._lf_highstat_fn_cache is None:
            self.build_sat_weights(m2=(self.m2_default if m2 is None else m2))
        lf_hi = self._lf_highstat_cache
        lf_fn = self._lf_highstat_fn_cache
        assert lf_hi is not None and lf_fn is not None
        m_lf_hi = _eval_rule_mask_on_rays(lf_hi, rule, self.calib)
        w_hi = lf_hi["w_ray"]
        b_hi_bins = _assign_analysis_bin_30(
            lf_hi["pz0_gev"], lf_hi["charge"], lf_hi["theta_mrad"], r_vn_mm=lf_hi["r_vn"]
        )
        yield_lf_30 = np.bincount(b_hi_bins[m_lf_hi], weights=w_hi[m_lf_hi], minlength=N_ANALYSIS_BINS).astype(np.float64)
        var_lf_30 = np.bincount(b_hi_bins[m_lf_hi], weights=(w_hi[m_lf_hi] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)

        m_lf_fn = _eval_rule_mask_on_rays(lf_fn, rule, self.calib)
        w_fn = lf_fn["w_ray"]
        b_fn_bins = _assign_analysis_bin_30(
            lf_fn["pz0_gev"], lf_fn["charge"], lf_fn["theta_mrad"], r_vn_mm=lf_fn["r_vn"]
        )
        yield_lf_fn_30 = np.bincount(b_fn_bins[m_lf_fn], weights=w_fn[m_lf_fn], minlength=N_ANALYSIS_BINS).astype(np.float64)
        var_lf_fn_30 = np.bincount(b_fn_bins[m_lf_fn], weights=(w_fn[m_lf_fn] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)

        sub_hi = lf_hi["subcat"][m_lf_hi]
        w_sub_hi = w_hi[m_lf_hi]
        tot_lf = float(np.sum(yield_lf_30))
        g_fracs: dict[str, float] = {}
        for gid, gname in ((1, "G1_edge"), (2, "G2_W_scatter"), (3, "G3_Pb_Halbach"), (4, "G4_floor_roof")):
            g_sum = float(np.sum(w_sub_hi[sub_hi == gid]))
            g_fracs[gname] = g_sum / max(tot_lf, 1e-30)

        if not self._stream_pools:
            tot_v = float(np.sum(var_lf_30 + (0.25 * yield_lf_30) ** 2))
            w_typ_lf = float(np.median(w_hi[w_hi > 0.0])) if np.any(w_hi > 0.0) else 0.0
            ul90 = mc_gamma_poisson_ul(tot_lf, tot_v, cl=0.90, w_typ=w_typ_lf)
            ul95 = mc_gamma_poisson_ul(tot_lf, tot_v, cl=0.95, w_typ=w_typ_lf)
            return BkgComponentResult(
                name="B_geom",
                yield_30=yield_lf_30,
                var_stat_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
                var_mc_30=var_lf_30,
                var_syst_30=(0.25 * yield_lf_30) ** 2,
                total_yield=tot_lf,
                ul90=ul90,
                ul95=ul95,
                kish_neff=float(lf_hi["mis_kish_neff"][0]),
                cr_counts={"mode": "lf_only", "g_fracs": g_fracs},
                anchor_mode="f2_only",
            )

        # Evaluate each independent HF stream (Prong-A mc_pilot, fluka_v6, mc_muon_eos) cleanly!
        stream_estimates: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        mfmc_tot_diag: dict[str, float] = {
            "alpha_mean": 0.0, "rho12_cv": 0.0, "var_reduction_factor": 1.0,
            "mu_hf": 0.0, "mu_mfmc": 0.0,
        }
        kish_pass_pilot = 0.0
        kish_pass_v6 = 0.0
        n_v6_tot = 1.48e7
        m1_total = 0
        all_w_pass: list[np.ndarray] = []

        # 1. WP2 Prong-A `mc_pilot` (`mc_pilot_fn` scaled to 265.89 fb^-1 + `mc_pilot_cn` at 70.03 fb^-1)
        if "mc_pilot_fn" in self._stream_pools or "mc_pilot_cn" in self._stream_pools:
            y_mp_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            v_mp_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            c_mp_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.int64)
            w_mp_pass_parts: list[np.ndarray] = []

            for pkey, is_cn_p, target_lumi_p in (
                ("mc_pilot_fn", False, FASERNU_LUMI_FB),
                ("mc_pilot_cn", True, CALONU_LUMI_FB),
            ):
                if pkey not in self._stream_pools:
                    continue
                st = self._stream_pools[pkey]
                m_hf = eval_cut_rule_mask(st, rule, self.calib, allow_prd_legacy=allow_prd_legacy)
                w_raw = np.asarray(st["weight"], dtype=np.float64)
                w_raw = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
                # Exact WP2 era-lumi scaling so paired HF and independent lf_m2 have IDENTICAL lumi!
                #   - A0..A2 (`period_id==6`, `2025_p0014`): WP2 uses 59.16 fb^-1 -> scale to 265.89 fb^-1
                #   - A3 (`period_id==3`, `2024_CaloNu`): read dynamically from WP2 `strata_summary["A3"]["lumi_fb"]` (default 70.03 fb^-1 -> ratio 1.0!)
                q_prop = np.asarray(st.get("q_proposal", np.zeros(len(w_raw))), dtype=np.float64)
                has_wp2_q = bool(np.any(np.isfinite(q_prop) & (q_prop > 0.0)))
                per_arr = np.asarray(st["period_id"], dtype=np.int32)
                if (not is_cn_p) and has_wp2_q and np.all(per_arr == 6):
                    lumi_scale = FASERNU_LUMI_FB / VETOGM_LIVE_LUMI_FB
                elif is_cn_p and has_wp2_q and np.all(per_arr == 3):
                    a3_lumi = CALONU_WP2_PILOT_LUMI_FB
                    for pk in ("custom_mc_pilot", "pilot_summary", "wp2_pilot"):
                        p_obj = self.calib.get(pk)
                        if isinstance(p_obj, Mapping):
                            ss = p_obj.get("strata_summary")
                            if isinstance(ss, Mapping) and isinstance(ss.get("A3"), Mapping):
                                lv = ss["A3"].get("lumi_fb")
                                if isinstance(lv, (int, float)) and not isinstance(lv, bool) and math.isfinite(float(lv)) and float(lv) > 0.0:
                                    a3_lumi = float(lv)
                                    break
                    lumi_scale = CALONU_LUMI_FB / a3_lumi
                else:
                    lumi_scale = 1.0
                w_s = w_raw * lumi_scale
                m1_s = int(len(w_s))
                m1_total += m1_s
                b_hf = _assign_analysis_bin_30(
                    st["pz0_gev"], st["charge"], st["theta_mrad"],
                    p0_gev=st["p0_gev"], r_vn_mm=st["r_vn"],
                )
                w_mp_pass_parts.append(w_s[m_hf])
                all_w_pass.append(w_s[m_hf])

                if has_wp2_q:
                    # Exact zero-bias 2-fold cross-fitted MFMC using matching q_mix & phi_target (ZERO post-hoc ratio!)
                    lf_pair = self._run_paired_lf_for_stream(pkey, st)
                    m_lf_p = _eval_rule_mask_on_rays(lf_pair, rule, self.calib)
                    b_lf_p = _assign_analysis_bin_30(
                        lf_pair["pz0_gev"], lf_pair["charge"], lf_pair["theta_mrad"], r_vn_mm=lf_pair["r_vn"]
                    )
                    if is_cn_p:
                        lf_m2 = self._lf_highstat_calonu_cache
                        assert lf_m2 is not None
                        m_m2 = _eval_rule_mask_on_rays(lf_m2, rule, self.calib)
                        w_m2 = lf_m2["w_ray"]
                        b_m2 = _assign_analysis_bin_30(
                            lf_m2["pz0_gev"], lf_m2["charge"], lf_m2["theta_mrad"], r_vn_mm=lf_m2["r_vn"]
                        )
                        y_m2_30 = np.bincount(b_m2[m_m2], weights=w_m2[m_m2], minlength=N_ANALYSIS_BINS).astype(np.float64)
                        v_m2_30 = np.bincount(b_m2[m_m2], weights=(w_m2[m_m2] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)
                    else:
                        y_m2_30 = yield_lf_fn_30
                        v_m2_30 = var_lf_fn_30

                    fold_a = (np.asarray(st["event_id"], dtype=np.uint64) & np.uint64(1)) == np.uint64(0)
                    if np.count_nonzero(fold_a) < 2 or np.count_nonzero(~fold_a) < 2:
                        fold_a = (np.arange(m1_s) % 2) == 0

                    y1_tot = m_hf.astype(np.float64) * w_s * float(m1_s)
                    y2_tot = m_lf_p.astype(np.float64) * w_s * float(m1_s)
                    mfmc_sub = crossfit_mfmc_estimate(
                        y1_tot, y2_tot,
                        y_lf_highstat_mean=float(np.sum(y_m2_30)),
                        y_lf_highstat_var=float(np.sum(v_m2_30)),
                        fold_mask_a=fold_a,
                    )
                    if not is_cn_p:
                        mfmc_tot_diag = mfmc_sub

                    for bi in range(N_ANALYSIS_BINS):
                        y1_b = ((m_hf & (b_hf == bi)).astype(np.float64)) * w_s * float(m1_s)
                        y2_b = ((m_lf_p & (b_lf_p == bi)).astype(np.float64)) * w_s * float(m1_s)
                        res_b = crossfit_mfmc_estimate(
                            y1_b, y2_b,
                            y_lf_highstat_mean=float(y_m2_30[bi]),
                            y_lf_highstat_var=float(v_m2_30[bi]),
                            fold_mask_a=fold_a,
                        )
                        y_mp_30[bi] += max(0.0, res_b["mu_mfmc"])
                        v_mp_30[bi] += max(0.0, res_b["var_mfmc"])
                        c_mp_30[bi] += int(np.count_nonzero(m_hf & (b_hf == bi)))
                else:
                    # Synthetic / non-WP2 mc_pilot without analytical q_proposal: exact unbiased HF
                    y_mp_30 += np.bincount(b_hf[m_hf], weights=w_s[m_hf], minlength=N_ANALYSIS_BINS).astype(np.float64)
                    v_mp_30 += np.bincount(b_hf[m_hf], weights=(w_s[m_hf] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)
                    c_mp_30 += np.bincount(b_hf[m_hf], minlength=N_ANALYSIS_BINS).astype(np.int64)

            if w_mp_pass_parts:
                wp_all = np.concatenate(w_mp_pass_parts)
                sw2_p = float(np.sum(wp_all * wp_all))
                kish_pass_pilot = float((np.sum(wp_all) ** 2) / sw2_p) if sw2_p > 0.0 else 0.0
            # If mc_pilot_cn (A3) is absent, scale FASERnu-only mc_pilot (265.89) to full Run-3 (335.92)
            # so it is on the EXACT same exposure basis as fluka_v6 (335.92) before IVW!
            if "mc_pilot_cn" not in self._stream_pools and "mc_pilot_fn" in self._stream_pools:
                s_run3 = RUN3_TOTAL_LUMI_FB / FASERNU_LUMI_FB
                y_mp_30 = y_mp_30 * s_run3
                v_mp_30 = v_mp_30 * (s_run3 ** 2)
            stream_estimates.append(("mc_pilot", y_mp_30, v_mp_30, c_mp_30))

        # 2. Official empirical Run-3 `fluka_v6` (exact unbiased HF); keep heterogeneous targeted
        # `mc_muon_eos` particle guns strictly as a diagnostic cross-check (NEVER IVW-merged into B_geom
        # unless BOTH mc_pilot and fluka_v6 are absent!).
        muon_gun_crosscheck_yield: float | None = None
        if "fluka_v6" in self._stream_pools:
            st = self._stream_pools["fluka_v6"]
            m_hf = eval_cut_rule_mask(st, rule, self.calib, allow_prd_legacy=allow_prd_legacy)
            w_s = np.asarray(st["weight"], dtype=np.float64)
            w_s = np.where(np.isfinite(w_s) & (w_s > 0.0), w_s, 0.0)
            m1_total += int(len(w_s))
            b_hf = _assign_analysis_bin_30(
                st["pz0_gev"], st["charge"], st["theta_mrad"],
                p0_gev=st["p0_gev"], r_vn_mm=st["r_vn"],
            )
            ys = np.bincount(b_hf[m_hf], weights=w_s[m_hf], minlength=N_ANALYSIS_BINS).astype(np.float64)
            vs = np.bincount(b_hf[m_hf], weights=(w_s[m_hf] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)
            cs = np.bincount(b_hf[m_hf], minlength=N_ANALYSIS_BINS).astype(np.int64)
            wp = w_s[m_hf]
            all_w_pass.append(wp)
            n_v6_tot = float(len(w_s))
            sw2_v6 = float(np.sum(wp * wp))
            kish_pass_v6 = float((np.sum(wp) ** 2) / sw2_v6) if sw2_v6 > 0.0 else 0.0
            stream_estimates.append(("fluka_v6", ys, vs, cs))

        if "mc_muon_eos" in self._stream_pools:
            st_g = self._stream_pools["mc_muon_eos"]
            m_g = eval_cut_rule_mask(st_g, rule, self.calib, allow_prd_legacy=allow_prd_legacy)
            w_g = np.asarray(st_g["weight"], dtype=np.float64)
            w_g = np.where(np.isfinite(w_g) & (w_g > 0.0), w_g, 0.0)
            muon_gun_crosscheck_yield = float(np.sum(w_g[m_g])) if np.any(m_g) else 0.0
            if not stream_estimates:
                # Fallback ONLY if neither mc_pilot nor fluka_v6 is available
                m1_total += int(len(w_g))
                b_g = _assign_analysis_bin_30(
                    st_g["pz0_gev"], st_g["charge"], st_g["theta_mrad"],
                    p0_gev=st_g["p0_gev"], r_vn_mm=st_g["r_vn"],
                )
                ys = np.bincount(b_g[m_g], weights=w_g[m_g], minlength=N_ANALYSIS_BINS).astype(np.float64)
                vs = np.bincount(b_g[m_g], weights=(w_g[m_g] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)
                cs = np.bincount(b_g[m_g], minlength=N_ANALYSIS_BINS).astype(np.int64)
                all_w_pass.append(w_g[m_g])
                stream_estimates.append(("mc_muon_eos", ys, vs, cs))

        # Combine independent Run-3 streams (`mc_pilot`, `fluka_v6`) per bin via inverse-variance weighting!
        # Preserve high-exposure 0-pass streams using their single-event MC variance floor so 0-pass
        # streams aren't silently dropped when another stream has small positive counts.
        stream_vfloor: dict[str, float] = {}
        for sname, _, vs, _ in stream_estimates:
            pos_vs = vs[vs > 0.0]
            if pos_vs.size > 0:
                stream_vfloor[sname] = float(np.min(pos_vs))
            elif sname == "mc_pilot" and "mc_pilot_fn" in self._stream_pools:
                wm = np.asarray(self._stream_pools["mc_pilot_fn"]["weight"], dtype=np.float64)
                wm_p = wm[np.isfinite(wm) & (wm > 0.0)]
                stream_vfloor[sname] = float(np.median(wm_p) ** 2) if wm_p.size > 0 else 0.0
            elif sname == "fluka_v6" and "fluka_v6" in self._stream_pools:
                wm = np.asarray(self._stream_pools["fluka_v6"]["weight"], dtype=np.float64)
                wm_p = wm[np.isfinite(wm) & (wm > 0.0)]
                stream_vfloor[sname] = float(np.median(wm_p) ** 2) if wm_p.size > 0 else 0.0
            else:
                stream_vfloor[sname] = 0.0

        yield_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        var_mc_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        for bi in range(N_ANALYSIS_BINS):
            active: list[tuple[float, float, int]] = []
            for sname, ys, vs, cs in stream_estimates:
                vb = float(vs[bi]) if vs[bi] > 0.0 else stream_vfloor.get(sname, 0.0)
                if vb > 0.0:
                    active.append((float(ys[bi]), vb, int(cs[bi])))
            if not active:
                continue
            if all(a[0] == 0.0 and a[2] == 0 for a in active):
                yield_30[bi] = 0.0
                var_mc_30[bi] = 0.0
            elif len(active) == 1:
                yield_30[bi] = active[0][0]
                var_mc_30[bi] = active[0][1]
            else:
                inv_v = np.array([1.0 / max(a[1], 1e-30) for a in active], dtype=np.float64)
                inv_sum = float(np.sum(inv_v))
                yield_30[bi] = float(np.sum(inv_v * np.array([a[0] for a in active], dtype=np.float64)) / inv_sum)
                var_mc_30[bi] = 1.0 / inv_sum

        if mfmc_tot_diag["mu_hf"] == 0.0 and mfmc_tot_diag["mu_mfmc"] == 0.0:
            mfmc_tot_diag["mu_hf"] = float(np.sum(yield_30))
            mfmc_tot_diag["mu_mfmc"] = float(np.sum(yield_30))

        # Genuine passing-HF Kish N_eff & M1 diagnostics (NaN whenever kish_pass_v6 == 0 or kish_num == 0!)
        w_pass_cat = np.concatenate(all_w_pass) if all_w_pass else np.empty(0, dtype=np.float64)
        sw2_all = float(np.sum(w_pass_cat * w_pass_cat))
        kish_pass_all = float((np.sum(w_pass_cat) ** 2) / sw2_all) if sw2_all > 0.0 else 0.0
        kish_num = kish_pass_pilot if kish_pass_pilot > 0.0 else kish_pass_all
        if kish_num > 0.0 and kish_pass_v6 > 0.0:
            g_is_kish: float = float(kish_num / kish_pass_v6)
        else:
            g_is_kish = float("nan")

        t_v6_equiv_cpu_h = float(self.calib.get("t_v6_equiv_cpu_h", max(1.0, n_v6_tot * 5.5e-5)))
        t_pilot_raw = self.calib.get("t_pilot_wall_cpu_h")
        if isinstance(t_pilot_raw, (int, float)) and not isinstance(t_pilot_raw, bool) and math.isfinite(float(t_pilot_raw)) and float(t_pilot_raw) > 0.0:
            t_pilot_plus_gpu_cpu_h: float | None = float(t_pilot_raw) + (self._last_runtime_s / 3600.0)
        else:
            t_pilot_plus_gpu_cpu_h = None

        cr_diag: dict[str, Any] = {
            "m1_hf": m1_total,
            "m2_lf": int(len(w_hi)),
            "alpha_mean": float(mfmc_tot_diag["alpha_mean"]),
            "rho12_cv": float(mfmc_tot_diag["rho12_cv"]),
            "var_reduction_factor": float(mfmc_tot_diag["var_reduction_factor"]),
            "mu_hf_raw": float(mfmc_tot_diag["mu_hf"]),
            "mu_mfmc_raw": float(mfmc_tot_diag["mu_mfmc"]),
            "muon_gun_crosscheck_yield": muon_gun_crosscheck_yield,
            "g_is_kish": g_is_kish,
            "kish_neff_pass_hf": kish_num,
            "kish_neff_pass_pilot": kish_pass_pilot,
            "kish_neff_v6_brute": kish_pass_v6,
            "t_v6_equiv_cpu_h": t_v6_equiv_cpu_h,
            "t_pilot_plus_gpu_cpu_h": t_pilot_plus_gpu_cpu_h,
            "gpu_runtime_s": float(self._last_runtime_s),
            "g_fracs": g_fracs,
        }

        # Real 1-parameter L_Eff anchor fit on CR-VetoGm-Prompt (`W3`) with:
        #   - Calibrated `compute_calibrated_vetogm_dt_arrays` (NO tuple KeyError: 0, NO raw bit-21 fallback!)
        #   - `FLAG_VETOGM_ACTIVE & ~FLAG_DEAD_VN_HV`
        #   - Symmetric `~in_kin_sr_nom` on BOTH Data and MC `m_gm_lf` + exact `59.16 fb^-1` VetoGm live-era lumi!
        #   - One-time 4M-row chunked compact cache (`~10 MB` vs `18 GB` × 75 calls on live 145.5M `data_vetogm`!)
        anchor_scale = 1.0
        anchor_rel_unc = 0.20
        anchor_mode = "mfmc_2fold_crossfit"
        dv_raw = self.soa.get("data_vetogm")
        vg_off = extract_vetogm_offsets_map(self.calib)
        if dv_raw is not None and len(dv_raw.get("pz0_gev", ())) > 0 and vg_off and "gm0_q_raw" in dv_raw and "gm0_dt_raw" in dv_raw:
            dv_cache = getattr(self, "_w3_vetogm_compact_cache", None)
            if dv_cache is None:
                n_raw_dv = int(len(dv_raw["pz0_gev"]))
                w3_cols = (
                    "run", "weight", "flags_s227", "dist_coll",
                    "q0_raw", "q1_raw", "q0_red", "q1_red",
                    "gm0_q_raw", "gm1_q_raw", "gm0_dt_raw", "gm1_dt_raw",
                    "n_layers", "ndof", "chi2_ndf", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
                    "pz0_gev", "r_max", "r_ift", "r_vn", "theta_mrad",
                )
                present_w3_cols = [c for c in w3_cols if c in dv_raw and dv_raw[c] is not None]
                parts_w3: dict[str, list[np.ndarray]] = {c: [] for c in present_w3_cols}
                chunk_w3 = 4_000_000
                for s_i in range(0, n_raw_dv, chunk_w3):
                    e_i = min(n_raw_dv, s_i + chunk_w3)
                    m_c = np.ones(e_i - s_i, dtype=bool)
                    if "flags_s227" in dv_raw and dv_raw["flags_s227"] is not None:
                        fl_c = np.asarray(dv_raw["flags_s227"][s_i:e_i], dtype=np.uint32)
                        m_c &= ((fl_c & FLAG_VETOGM_ACTIVE) != 0) & ((fl_c & FLAG_DEAD_VN_HV) == 0)
                    if "dist_coll" in dv_raw and dv_raw["dist_coll"] is not None:
                        m_c &= np.asarray(dv_raw["dist_coll"][s_i:e_i]) == 0
                    if not np.any(m_c):
                        continue
                    g0q_c = np.asarray(dv_raw["gm0_q_raw"][s_i:e_i])
                    has_g = np.isfinite(g0q_c) & (g0q_c >= 30.0)
                    if "gm1_q_raw" in dv_raw and dv_raw["gm1_q_raw"] is not None:
                        g1q_c = np.asarray(dv_raw["gm1_q_raw"][s_i:e_i])
                        has_g |= np.isfinite(g1q_c) & (g1q_c >= 30.0)
                    m_c &= has_g
                    if not np.any(m_c):
                        continue
                    # Pre-filter per-plane (`q0_ok & q1_ok`) so asymmetric sentinel rows (`q0_red=-999, q0_raw=20, q1_red=5, q1_raw=80`) are preserved!
                    q0_c = np.asarray(dv_raw["q0_raw"][s_i:e_i])
                    q1_c = np.asarray(dv_raw["q1_raw"][s_i:e_i])
                    q0_ok = np.isfinite(q0_c) & (q0_c < 65.0)
                    q1_ok = np.isfinite(q1_c) & (q1_c < 65.0)
                    if "q0_red" in dv_raw and dv_raw["q0_red"] is not None:
                        q0r_c = np.asarray(dv_raw["q0_red"][s_i:e_i])
                        q0_ok |= np.isfinite(q0r_c) & (q0r_c >= -5.0) & (q0r_c < 65.0)
                    if "q1_red" in dv_raw and dv_raw["q1_red"] is not None:
                        q1r_c = np.asarray(dv_raw["q1_red"][s_i:e_i])
                        q1_ok |= np.isfinite(q1r_c) & (q1r_c >= -5.0) & (q1r_c < 65.0)
                    m_c &= (q0_ok & q1_ok)
                    if not np.any(m_c):
                        continue
                    idx_c = np.flatnonzero(m_c)
                    for c in present_w3_cols:
                        parts_w3[c].append(np.asarray(dv_raw[c][s_i:e_i])[idx_c])
                if present_w3_cols and parts_w3[present_w3_cols[0]]:
                    dv_cache = {c: np.concatenate(v, axis=0) for c, v in parts_w3.items()}
                else:
                    dv_cache = {}
                self._w3_vetogm_compact_cache = dv_cache
            dv = dv_cache
            if dv and len(dv.get("pz0_gev", ())) > 0:
                n_dv = int(len(dv["pz0_gev"]))
                flags_v = np.asarray(dv.get("flags_s227", np.zeros(n_dv, dtype=np.uint32)), dtype=np.uint32)
                dist_c = np.asarray(dv.get("dist_coll", np.zeros(n_dv, dtype=np.int32)), dtype=np.int32)
                runs_v = np.asarray(dv["run"], dtype=np.int64)
                gm0_q = np.asarray(dv["gm0_q_raw"], dtype=np.float64)
                gm1_q = np.asarray(dv.get("gm1_q_raw", np.full(n_dv, np.nan)), dtype=np.float64)
                gm0_dt_raw = np.asarray(dv["gm0_dt_raw"], dtype=np.float64)
                gm1_dt_raw = np.asarray(dv.get("gm1_dt_raw", np.full(n_dv, np.nan)), dtype=np.float64)
                gm0_cal, gm1_cal, has_gc = compute_calibrated_vetogm_dt_arrays(runs_v, gm0_dt_raw, gm1_dt_raw, vg_off)
                vetogm_act = (flags_v & FLAG_VETOGM_ACTIVE) != 0
                alive_vn = (flags_v & FLAG_DEAD_VN_HV) == 0
                w3_gm = (
                    vetogm_act & alive_vn & has_gc
                    & (
                        (np.isfinite(gm0_q) & (gm0_q >= 30.0) & np.isfinite(gm0_cal) & (np.abs(gm0_cal) < 4.5))
                        | (np.isfinite(gm1_q) & (gm1_q >= 30.0) & np.isfinite(gm1_cal) & (np.abs(gm1_cal) < 4.5))
                    )
                )
                # Matched Data cuts: colliding, VetoNu quiet, track/scint quality, kinematic acceptance, symmetric ~Kin-SR_nom!
                m_vn_q = eval_vetonu_quiet_mask(dv, rule, allow_prd_legacy=allow_prd_legacy)
                nl_v = np.asarray(dv.get("n_layers", np.full(n_dv, 9)), dtype=np.int32)
                nd_v = np.asarray(dv.get("ndof", np.full(n_dv, 12.0)), dtype=np.float64)
                c2_v = np.asarray(dv.get("chi2_ndf", np.full(n_dv, 1.5)), dtype=np.float64)
                v20_v = np.asarray(dv.get("v20_q", np.full(n_dv, 100.0)), dtype=np.float64)
                v21_v = np.asarray(dv.get("v21_q", np.full(n_dv, 100.0)), dtype=np.float64)
                tim_v = np.asarray(dv.get("tim_q_match", np.full(n_dv, 100.0)), dtype=np.float64)
                ps0_v = np.asarray(dv.get("ps0_q", np.full(n_dv, 10.0)), dtype=np.float64)
                ps1_v = np.asarray(dv.get("ps1_q", np.full(n_dv, 10.0)), dtype=np.float64)
                pz_v = np.asarray(dv["pz0_gev"], dtype=np.float64)
                rm_v = np.asarray(dv["r_max"], dtype=np.float64)
                ri_v = np.asarray(dv["r_ift"], dtype=np.float64)
                rv_v = np.asarray(dv["r_vn"], dtype=np.float64)
                th_v = np.asarray(dv["theta_mrad"], dtype=np.float64)
                in_kin_sr_d = (pz_v > 100.0) & (rm_v < 95.0) & (ri_v < 95.0) & (rv_v < 120.0) & (th_v < 25.0)
                w3_d = (
                    w3_gm & (dist_c == 0) & m_vn_q & (~in_kin_sr_d)
                    & (nl_v >= 7) & (nd_v >= 9.0) & (c2_v < 15.0)
                    & (v20_v > 40.0) & (v21_v > 40.0) & (tim_v > 20.0) & (ps0_v > 2.5) & (ps1_v > 2.5)
                    & (pz_v > float(rule.pz_min_gev)) & (rm_v < float(rule.r_max_mm))
                    & (ri_v < float(rule.r_ift_mm)) & (th_v < float(rule.theta_mrad))
                )
                w_dv_sel = np.asarray(dv["weight"], dtype=np.float64)[w3_d] if np.any(w3_d) else np.empty(0, dtype=np.float64)
                w_dv_sel = w_dv_sel[np.isfinite(w_dv_sel) & (w_dv_sel > 0.0)]
                k_cr_gm = float(np.sum(w_dv_sel)) if w_dv_sel.size > 0 else 0.0
                k_cr_gm_sw2 = float(np.sum(w_dv_sel * w_dv_sel)) if w_dv_sel.size > 0 else 0.0
                # Matched FASERnu MC prediction scaled strictly to VetoGm live-era lumi (59.16 fb^-1), symmetric ~Kin-SR_nom!
                gm_lumi_ratio = VETOGM_LIVE_LUMI_FB / FASERNU_LUMI_FB
                in_kin_sr_lf = (
                    (lf_fn["pz0_gev"] > 100.0) & (lf_fn["r_max"] < 95.0) & (lf_fn["r_ift"] < 95.0)
                    & (lf_fn["r_vn"] < 120.0) & (lf_fn["theta_mrad"] < 25.0)
                )
                m_gm_lf = (
                    (lf_fn["vetogm_hit"] != 0) & (lf_fn["vn_miss"] != 0) & (~in_kin_sr_lf)
                    & (lf_fn["pz0_gev"] > float(rule.pz_min_gev))
                    & (lf_fn["r_max"] < float(rule.r_max_mm))
                    & (lf_fn["r_ift"] < float(rule.r_ift_mm))
                    & (lf_fn["theta_mrad"] < float(rule.theta_mrad))
                )
                mu_cr_gm = float(np.sum(w_fn[m_gm_lf])) * gm_lumi_ratio if np.any(m_gm_lf) else 0.0
                var_cr_gm = float(np.sum((w_fn[m_gm_lf] * gm_lumi_ratio) ** 2)) if np.any(m_gm_lf) else 0.0
                cr_diag["n_cr_vetogm_w3"] = k_cr_gm
                cr_diag["mu_cr_vetogm_mc"] = mu_cr_gm
                if k_cr_gm > 0.0 and mu_cr_gm > 0.0:
                    # Account for strided Data weights (`w > 1`) via exact Kish effective count `k_eff = k^2 / sum(w^2)`
                    w_eff_d = (k_cr_gm_sw2 / k_cr_gm) if (k_cr_gm_sw2 > 0.0) else 1.0
                    w_eff_d = max(w_eff_d, 1.0)
                    k_eff_gm = k_cr_gm / w_eff_d
                    mu_eff_gm = mu_cr_gm / w_eff_d
                    var_eff_gm = var_cr_gm / (w_eff_d * w_eff_d)

                    def _anch_nll(s_val: float) -> float:
                        sv = max(0.1, float(s_val))
                        return -float(log_leff(k_eff_gm, sv * mu_eff_gm, (sv * sv) * max(var_eff_gm, 1e-12))) + 0.5 * (math.log(sv) / 0.50) ** 2

                    opt_a = minimize_scalar(_anch_nll, bounds=(0.1, 10.0), method="bounded")
                    anchor_scale = float(opt_a.x)
                    anchor_rel_unc = max(0.10, min(0.50, 1.0 / math.sqrt(max(k_eff_gm, 1.0))))
                    anchor_mode = "mfmc_2fold_crossfit+leff_vetogm_anchor"
                    cr_diag["anchor_scale_leff"] = anchor_scale
                    cr_diag["k_eff_vetogm_w3"] = k_eff_gm

        yield_30 *= anchor_scale
        var_mc_30 *= (anchor_scale ** 2)
        var_syst_30 = (anchor_rel_unc * yield_30) ** 2
        total_y = float(np.sum(yield_30))
        tot_var_all = float(np.sum(var_mc_30 + var_syst_30))

        if np.any(w_pass_cat > 0.0):
            w_floor = float(np.median(w_pass_cat[w_pass_cat > 0.0]))
            w_floor_source = "hf_pass_median"
        elif np.any(m_lf_hi & (w_hi > 0.0)):
            w_floor = float(np.median(w_hi[m_lf_hi & (w_hi > 0.0)])) * anchor_scale
            w_floor_source = "lf_pass_median"
        else:
            m_lf_perim = (lf_hi["vn_miss"] != 0) & (lf_hi["pz0_gev"] >= float(rule.pz_min_gev)) & (w_hi > 0.0)
            if np.any(m_lf_perim):
                w_floor = float(np.median(w_hi[m_lf_perim])) * anchor_scale
                w_floor_source = "lf_perim_median"
            elif np.any(w_hi > 0.0):
                w_floor = float(np.median(w_hi[w_hi > 0.0])) * anchor_scale
                w_floor_source = "lf_all_median"
            else:
                w_floor = 0.0
                w_floor_source = "zero"
        cr_diag["w_floor"] = float(w_floor)
        cr_diag["w_floor_source"] = w_floor_source
        # Exact pure-MC Gamma-Poisson UL (NEVER feeding MC yield as Data Poisson k_obs!)
        ul90 = mc_gamma_poisson_ul(total_y, max(tot_var_all, 0.0), cl=0.90, w_typ=w_floor)
        ul95 = mc_gamma_poisson_ul(total_y, max(tot_var_all, 0.0), cl=0.95, w_typ=w_floor)

        return BkgComponentResult(
            name="B_geom",
            yield_30=yield_30,
            var_stat_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_mc_30=var_mc_30,
            var_syst_30=var_syst_30,
            total_yield=total_y,
            ul90=ul90,
            ul95=ul95,
            kish_neff=kish_pass_all,
            cr_counts=cr_diag,
            anchor_mode=anchor_mode,
        )
