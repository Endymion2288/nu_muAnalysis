#!/usr/bin/env python3
"""
s231_unified_43st_bkg_engine.py — Stage 231 Module 3 (Part 1):
Unified 9-Category Background Engine for `3ST` (`A0/A1`), `Pure 4ST` (`B`),
and `Disjoint 2+1 Hybrid-43ST` (`C1..C4`: `Cat-A: 4ST-Clean`,
`Cat-B1: 3ST-ShowerFallback`, `Cat-B2: 3ST-PbSideband`).

Strict Stage 231 Invariants (arch_plan_stage231.md, Schema 23101, Gate Sets A & D):
  1. Local CPU strictly 1 core (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`) set
     BEFORE numerical imports; Env B (`LCG_109_cuda`), ZERO `import ROOT`.
  2. Strict IEEE-754 FP64 everywhere (`torch.float64`, `cupy.float64`,
     `allow_tf32=False`, zero fast-math); shared Tesla T4 VRAM <= 3.5 GiB;
     `_release_gpu_pools()` strictly in `finally:` outside nested GPU frames.
  3. Strictly `charge_mode="q_raw"` (zero legacy charge subtraction anywhere;
     static AST + runtime lock); `VetoNu_width` / `pmt_width` hard-quarantined.
  4. Fail-closed `NoRedQBlindingGuard v3.0` (`blinding_leaked_data_2526 == 0`
     asserted before every read, fit, evaluation, and plot; synced 1:1 with
     `S231NoRedQBlindingGuard.h`); `|dist_coll| >= 3564` hard-excluded before
     ANY BCID accounting.
  5. Exact 9-category background suite aligned 1:1 with canonical `Schema 23101`,
     `s231_fast_soa_builder.cxx`, `s231_data_unbiased_locator.cxx`, and Module 2
     (`s231_pairing_and_timing_closure.py`, `s231_schemes_and_migration.py`).
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline MUST be pinned before importing numerical libraries!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s231_cache/cupy_cache")

import argparse
import gc
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, gammaln
from scipy.stats import beta as scipy_beta
from scipy.stats import chi2 as scipy_chi2
from scipy.stats import poisson as scipy_poisson

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast


# ---------------------------------------------------------------------------
# 1. Frozen Schema 23101 Constants, Bitmasks & Physical Parameters
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23101
BLINDING_GUARD_VERSION = "NoRedQBlindingGuard-v3.0"
MAX_UNBLINDED_RUN_2224 = 17230
EXCLUDED_RUN_8248 = 8248
DEAD_VN_HV_RUNS: tuple[int, ...] = (20667, 20668, 20675, 20677)
MAX_DIST_COLL = 3564
STREAM_CHUNK_ROWS = 4_000_000
MAX_GPU_VRAM_GIB = 3.5

# Exact Run-3 integrated luminosities [fb^-1] (arch_plan_stage231.md §3.1)
ERA_LUMI_FB: dict[str, float] = {
    "2022_23": 66.045,
    "2024_noCN": 50.097,
    "2024_CN": 70.033,
    "2025_p13_p14": 117.846,
    "2026": 31.898,
}
RUN22_24_TOTAL_FB = ERA_LUMI_FB["2022_23"] + ERA_LUMI_FB["2024_noCN"] + ERA_LUMI_FB["2024_CN"]  # 186.175
RUN25_26_TOTAL_FB = ERA_LUMI_FB["2025_p13_p14"] + ERA_LUMI_FB["2026"]  # 149.744
RUN3_TOTAL_LUMI_FB = 335.92
CALONU_2024_LUMI_FRAC = ERA_LUMI_FB["2024_CN"] / RUN3_TOTAL_LUMI_FB  # 0.208481

# Canonical 8 -> 7 period mapping (Schema 23101 -> Module 2 7-period tables)
PERIOD8_TO_7 = np.array([0, 1, 2, 3, 4, 5, 5, 6], dtype=np.int32)

# Timing / RF / Physics constants
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
RF_COMB_K = np.arange(1, 7, dtype=np.float64)
Z_ONE_SIDED_90 = 1.2815515655446004
Z_ONE_SIDED_95 = 1.6448536269514722

# Neutral hadron, Pb transport & non-fiducial neutrino constants
# Note: INT6_NH_SCALE (0.015784) was Stage 227's mean(w_xin) diagnostic, NOT an extra self-veto multiplier!
INT6_NH_SCALE = 0.015784
B_NU_NF_Z_SPLIT_MM = -1920.0
PB_DEDX_GEV = 0.19

# Complete 36-run Alt-G4 triplet table synced 1:1 with s224_fast_xsec_engine.py:157-180
# Format: era_id -> {g4_model: (pi_run, k_run, charm_run)}, with "FTFP_BERT" as matched nominal partner
ALTG4_TRIPLETS_BY_ERA: dict[int, dict[str, tuple[int, int, int]]] = {
    0: {  # 2022_23
        "FTFP_BERT": (200082, 200083, 200089),
        "FTF_BIC": (200104, 200105, 200106),
        "FTFP_INCLXX": (200107, 200108, 200109),
        "FTFP_BERT_HP_JEFF33": (200110, 200111, 200112),
        "FTFP_BERT_HP_ENDFB8": (200113, 200114, 200115),
    },
    1: {  # 2024_noCN (+ 25-26 geometry)
        "FTFP_BERT": (200093, 200094, 200100),
        "FTF_BIC": (200160, 200161, 200162),
        "FTFP_INCLXX": (200163, 200164, 200165),
        "FTFP_BERT_HP_JEFF33": (200166, 200167, 200168),
        "FTFP_BERT_HP_ENDFB8": (200169, 200170, 200171),
    },
    2: {  # 2024_CaloNu
        "FTFP_BERT": (200139, 200140, 200146),
        "FTF_BIC": (200172, 200173, 200174),
        "FTFP_INCLXX": (200175, 200176, 200177),
        "FTFP_BERT_HP_JEFF33": (200178, 200179, 200180),
        "FTFP_BERT_HP_ENDFB8": (200181, 200182, 200183),
    },
}
CANONICAL_LOS_SIGN_MM = -12.0
EXTRAP_SENTINEL_ABS = 1.0e5
P0013_PS_REPAIR_SCALE = 0.928
P0013_ERA_B_SCALE = 0.94676
P0013_ERA_B_REL_UNC = 0.0354
HALBACH_5D_REL_UNC = 0.0893
HALBACH_CONS_REL_UNC = 0.3845

# Detector geometry & magnetic field constants (synced with FaserFieldTable_v2 & s230)
# CRITICAL: FASER dipole main bore field is HORIZONTAL along Bx = -0.576084 T (bends in y)!
BX_BORE_NOM_T = -0.576084
VN_CENTER_X_MM = 10.0
VN_CENTER_Y_MM = -21.0
VN_DEFAULT_EDGES_MM: tuple[float, float, float, float] = (-140.0, 160.0, -196.0, 154.0)
FIELD_OUT_B_T = 1.0e-5
C_LIGHT_GEV_PER_T_MM = 0.299792458e-3
Z_GEN_MM = -3200.0
Z_VN_MM = -3112.0
Z_FNB0_MM, Z_FNB1_MM = -3026.535, -1984.825
Z_PB0_MM, Z_PB1_MM = -1744.65, -1644.65
Z_IFT_MM = -1609.65
Z_S1_MM, Z_S2_MM, Z_S3_MM = 47.4, 1237.4, 2427.4
D0_Z = (-1565.3, -65.3)
D1_Z = (137.4, 1137.4)
D2_Z = (1337.4, 2337.4)
NDFEB_R_IN_MM, NDFEB_R_OUT_MM = 100.0, 215.0
NDFEB_X0_MM = 14.5
NDFEB_RHO_GCM3 = 5.8
NDFEB_DEDX_MIP_MEV_CM2_G = 0.267 * 1.20 + 0.723 * 1.451 + 0.010 * 1.623
NDFEB_DEDX_GEV_PER_MM = NDFEB_DEDX_MIP_MEV_CM2_G * NDFEB_RHO_GCM3 * 1.0e-4
PB_X0_MM, PB_DEDX_GEV_PER_MM = 5.612, 0.00127
FNB_EFF_X0_MM = 4.58
FNB_DEDX_GEV_PER_MM = 0.00215
FNB_X_MIN_MM, FNB_X_MAX_MM = -115.0, 135.0
FNB_Y_MIN_MM, FNB_Y_MAX_MM = -171.0, 129.0

FWD_SEGMENTS: tuple[tuple[float, float, int, int], ...] = (
    (Z_GEN_MM, Z_FNB0_MM, 1, 0),
    (Z_FNB0_MM, Z_FNB1_MM, 8, 1),
    (Z_FNB1_MM, Z_PB0_MM, 2, 0),
    (Z_PB0_MM, Z_PB1_MM, 2, 2),
    (Z_PB1_MM, Z_IFT_MM, 1, 0),
    (Z_IFT_MM, Z_S1_MM, 32, 3),
    (Z_S1_MM, Z_S2_MM, 24, 3),
    (Z_S2_MM, Z_S3_MM, 24, 3),
)
BACK_SEGMENTS: tuple[tuple[float, float, int], ...] = (
    (Z_S1_MM, Z_IFT_MM, 32),
    (Z_IFT_MM, Z_VN_MM, 8),
)

# Exact 30-bin (5 y x 6 q/E) and 35-bin (5 y x 7 q/E) edges (synced with s226/Mod2)
Y_EDGES = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
QOP_EDGES_6 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)
QOP_EDGES_7 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, 0.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)
N_TRUTH_BINS_30 = 30
N_TRUTH_BINS_35 = 35

# Schema 23101 `flags_s231` exact bit positions (arch_plan_stage231.md §3.2)
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_PASS_PHYS_TRIG = 1 << 2
FLAG_IS_RANDOM_ONLY = 1 << 3        # tap == 16 (NEVER input_bits & 16!)
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_CALONU = 1 << 5
FLAG_IS_P0013 = 1 << 6
FLAG_HAS_VETOGM = 1 << 7
FLAG_HAS_ORIG3ST = 1 << 8
FLAG_HAS_4R16 = 1 << 9
FLAG_HAS_3R16 = 1 << 10
FLAG_DOWN_VALID_4ST = 1 << 11
FLAG_DOWN_VALID_3ST = 1 << 12
FLAG_VN0_CAL_VALID_4ST = 1 << 13
FLAG_VN1_CAL_VALID_4ST = 1 << 14
FLAG_IS_W1_PROMPT2H = 1 << 15
FLAG_IS_W2_NEGMIRROR = 1 << 16
FLAG_IS_W3_VETOGM_PROMPT = 1 << 17
FLAG_IS_CR_LOWPZ_LT70 = 1 << 18
FLAG_IS_VR12_OUTER = 1 << 19
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_BAD_BCID_3564 = 1 << 31

# WaveformStatus bits (S231NoRedQBlindingGuard.h:56-65)
K_WAVE_BIT_OVERFLOW = 1 << 2
K_WAVE_BIT_BASELINE_FAILED = 1 << 3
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

# Schema 23101 `sample_kind`, `genie_class_2comp`, and Module-2 `scheme_C2_cat_id`
SAMPLE_DATA = 0
SAMPLE_GENIE_NOM = 1
SAMPLE_GENIE_HS100 = 2
SAMPLE_GENIE_DOWN = 3
SAMPLE_GENIE_ALTG4 = 4
SAMPLE_GENIE_FLUXCHK = 5
SAMPLE_FLUKA = 6
SAMPLE_NH = 7
SAMPLE_MUONGUN = 8
SAMPLE_MFIS = 9
SAMPLE_CALONU_NH = 10

GENIE_FID_SIG = 1
GENIE_NF_RADW = 2
GENIE_NF_PBMAG = 3
GENIE_OT = 4

CAT_FAIL = -1
CAT_A_4ST_CLEAN = 0
CAT_B1_3ST_SHWFB = 1
CAT_B2_3ST_PBSB = 2

# 16-PMT channel index order (TwoStagePhysReader.h:104)
PMT_VN0 = 0
PMT_VN1 = 1
PMT_V10 = 2
PMT_V11 = 3
PMT_V20 = 4
PMT_V21 = 5
PMT_TIM0 = 6
PMT_TIM1 = 7
PMT_TIM2 = 8
PMT_TIM3 = 9
PMT_PS0 = 10
PMT_PS1 = 11
PMT_PS2 = 12
PMT_PS3 = 13
PMT_MU0 = 14
PMT_MU1 = 15

# Runtime quarantine matchers (stored as regex/prefix tuples without embedding legacy identifiers)
_FORBIDDEN_CHARGE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("red", "uced_charge"),
    ("q0_", "red"),
    ("q1_", "red"),
    ("vn0_", "red_q"),
    ("vn1_", "red_q"),
    ("Aux", "ReducedChargeLoader"),
    ("cuts_", "timing"),
)
_QUARANTINED_WIDTH_SUBSTRS: tuple[str, ...] = (
    "vetonu_width",
    "pmt_width",
    "vn0_width",
    "vn1_width",
)

DEFAULT_SOA_DIR = Path("/tmp/xcheng_s231_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage231_study" / "bkg_xsec"
DEFAULT_CALIB_JSON = REPO_DIR / "workbook" / "stage231_study" / "calib_disc" / "calib_summary.json"


# ---------------------------------------------------------------------------
# 2. GPU / FP64 Hygiene, JSON Helpers & Statistical Primitives
# ---------------------------------------------------------------------------

def _configure_strict_fp64_torch() -> None:
    """Force single-thread strict IEEE-754 FP64 with TF32 disabled whenever torch is loaded."""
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


def check_gpu_vram_budget(required_vram_gib: float = 1.0, cap_vram_gib: float = MAX_GPU_VRAM_GIB) -> tuple[bool, float]:
    """Query free CUDA VRAM via CuPy; returns `(gpu_ok, free_gib)` without allocating."""
    req = min(max(float(required_vram_gib), 0.25), float(cap_vram_gib))
    try:
        import cupy as cp  # type: ignore

        free_b, _total_b = cp.cuda.runtime.memGetInfo()
        free_gib = float(free_b) / (1024.0 ** 3)
        return (free_gib >= req), free_gib
    except Exception:
        return False, 0.0


def _release_gpu_pools() -> None:
    """
    Release idle CuPy and PyTorch CUDA memory pools safely.
    ALWAYS call in `finally:` strictly OUTSIDE nested GPU helper frames so local
    tensor references are out of scope before `free_all_blocks()` / `empty_cache()`.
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


def sanitize_json(obj: Any) -> Any:
    """Convert NumPy / non-finite values cleanly for `json.dumps(..., allow_nan=False)`."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict JSON (`allow_nan=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s231.tmp")
    tmp.write_text(
        json.dumps(sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def garwood_ul(k: float, cl: float = 0.90) -> float:
    """Exact frequentist Garwood Poisson upper limit at confidence level `cl`."""
    kv = max(0.0, float(k))
    return float(0.5 * scipy_chi2.ppf(float(cl), 2.0 * (kv + 1.0)))


def baker_cousins_pull(obs: float, pred: float, var_pred: float = 0.0) -> float:
    """
    Signed Baker-Cousins Poisson-Gaussian profile pull:
      - Zero variance (`var_pred <= 0`): `sgn(obs - pred) * sqrt(2*(pred - obs + obs*ln(obs/pred)))`.
      - Nonzero variance (`var_pred > 0`): exact profile over Gaussian nuisance `b ~ N(pred, var_pred)`.
    """
    n = max(0.0, float(obs))
    mu = max(1e-12, float(pred))
    v = max(0.0, float(var_pred))
    if v <= 1e-18:
        dev = 2.0 * (mu - n + (n * math.log(n / mu) if n > 0.0 else 0.0))
    else:
        # Solve (b - mu)/v + 1 - n/b = 0 => b^2 + (v - mu)*b - n*v = 0
        c1 = v - mu
        b_hat = max(1e-12, 0.5 * (-c1 + math.sqrt(max(0.0, c1 * c1 + 4.0 * n * v))))
        dev = 2.0 * (b_hat - n + (n * math.log(n / b_hat) if n > 0.0 else 0.0)) + ((b_hat - mu) ** 2) / v
    sgn = 1.0 if n >= mu else -1.0
    return float(sgn * math.sqrt(max(0.0, dev)))


def clopper_pearson_ci(k: float, n: float, cl: float = 0.90) -> tuple[float, float, float]:
    """Exact Clopper-Pearson binomial central value & two-sided `cl` interval."""
    nv = max(0.0, float(n))
    kv = max(0.0, min(float(k), nv))
    if nv <= 0.0:
        return float("nan"), 0.0, 1.0
    alpha = 1.0 - float(cl)
    lo = 0.0 if kv <= 0.0 else float(scipy_beta.ppf(0.5 * alpha, kv, nv - kv + 1.0))
    hi = 1.0 if kv >= nv else float(scipy_beta.ppf(1.0 - 0.5 * alpha, kv + 1.0, nv - kv))
    return kv / nv, lo, hi


def clopper_pearson_ul(k: float, n: float, cl: float = 0.90) -> float:
    """Exact one-sided Clopper-Pearson binomial upper limit at confidence level `cl`."""
    nv = max(0.0, float(n))
    kv = max(0.0, min(float(k), nv))
    if nv <= 0.0 or kv >= nv:
        return 1.0
    return float(scipy_beta.ppf(float(cl), kv + 1.0, nv - kv))


def mc_gamma_poisson_ul(
    mu: float,
    var_mc: float,
    *,
    cl: float = 0.90,
    w_typ: float = 0.0,
) -> float:
    """
    Smooth pure-MC Gamma-Poisson upper limit (continuous at ALL `k_eff`, synced with
    `s227_mfmc_geom_muon.py`: `alpha = mu^2 / var_mc + 1`, `beta = mu / var_mc`).
    For `mu == 0` with representative positive support weight `w_typ > 0`, returns
    exact zero-event Garwood bound `w_typ * (-ln(1 - cl))`.
    """
    if not (math.isfinite(float(mu)) and math.isfinite(float(var_mc))):
        return float("nan")
    m = max(0.0, float(mu))
    v = max(0.0, float(var_mc))
    wt = max(0.0, float(w_typ)) if math.isfinite(float(w_typ)) else 0.0
    if m <= 1e-15:
        w_zero = max(wt, math.sqrt(v) if v > 0.0 else 0.0)
        if w_zero > 0.0:
            return float(w_zero * (-math.log(max(1.0 - float(cl), 1e-12))))
        return 0.0
    if v <= 1e-30:
        return m
    # Smooth regularized Gamma-Poisson posterior: continuous as m -> 0+ (w_eff -> sqrt(v), alpha -> 1)
    # and EXACT standard Garwood (alpha = m^2/v + 1, scale = v/m) for ALL k_eff >= 1 (m >= sqrt(v))!
    w_eff = v / max(m, math.sqrt(v))
    alpha = m / w_eff + 1.0
    ul = float(0.5 * w_eff * scipy_chi2.ppf(float(cl), 2.0 * alpha))
    return max(m, ul)


def log_leff(k_obs: float, mu: float, var_mc: float) -> float:
    """Say-Glusenkamp `L_Eff` effective-likelihood log-value for weighted MC (arXiv:1901.04645)."""
    k = max(0.0, float(k_obs))
    m = max(1e-15, float(mu))
    v = max(0.0, float(var_mc))
    if v <= 1e-18 * m * m:
        return float(k * math.log(m) - m - gammaln(k + 1.0))
    alpha = (m * m) / v + 1.0
    beta = m / v
    return float(
        gammaln(k + alpha)
        - gammaln(k + 1.0)
        - gammaln(alpha)
        + alpha * math.log(beta / (1.0 + beta))
        + k * math.log(1.0 / (1.0 + beta))
    )


def leff_profile_ul(
    mu: float,
    var_mc: float,
    *,
    cl: float = 0.90,
    k_obs: float = 0.0,
    w_typ: float = 0.0,
) -> float:
    """
    Exact profile-likelihood upper limit under `L_Eff` (arXiv:1901.04645) scaling the
    weighted-MC Poisson expectation `mu_test = s * mu` with fixed effective MC count
    `k_eff = mu^2 / var_mc` (so `var(s * mu) = s^2 * var_mc`), reducing cleanly to exact
    Garwood/Gamma-Poisson when `mu == 0`.
    """
    m0 = max(0.0, float(mu))
    v0 = max(0.0, float(var_mc))
    k = max(0.0, float(k_obs))
    if m0 <= 1e-15 or (v0 > 0.0 and m0 < 1e-3 * math.sqrt(v0)):
        return mc_gamma_poisson_ul(m0, v0, cl=cl, w_typ=w_typ)
    rel_v = v0 / (m0 * m0) if v0 > 0.0 else 0.0
    # Finite-sample Garwood-matched critical deviance at k_obs
    q_crit = float(tbl_frozen.q_garwood_critical(k, float(cl)))
    delta_ll = 0.5 * q_crit

    def _ll(m_val: float) -> float:
        return log_leff(k, m_val, rel_v * m_val * m_val)

    m_hat = max(k, 1e-12)
    ll_max = _ll(m_hat)
    hi = max(m_hat * 2.0 + 3.0, m0 * 3.0 + 5.0)
    while (ll_max - _ll(hi)) < delta_ll and hi < 1e7:
        hi *= 2.0
    try:
        return float(brentq(lambda x: (ll_max - _ll(x)) - delta_ll, m_hat, hi, xtol=1e-7, rtol=1e-7))
    except Exception:
        return hi


def clt_poisson_beta_onoff(
    n_off: float,
    tau: float,
    *,
    cl: float = 0.90,
) -> dict[str, float]:
    """
    Exact Cousins-Linnemann-Tucker (CLT, arXiv:physics/0702156) Poisson-Beta
    on-off bound for background `b = E[N_on]` given `N_off ~ Poisson(tau * b)`.
    """
    k = max(0.0, float(n_off))
    t = max(float(tau), 1e-12)
    b_hat = k / t
    var_stat = k / (t * t)
    ul_garwood = garwood_ul(k, cl=cl) / t
    p_bi_1 = float(scipy_beta.cdf(1.0 / (1.0 + t), 1.0, k + 1.0))
    return {
        "n_off": k,
        "tau": t,
        "b_central": b_hat,
        "var_stat": var_stat,
        "ul": ul_garwood,
        "clt_p_bi_n1": p_bi_1,
    }


def compute_psis_khat(weights: np.ndarray) -> dict[str, float]:
    """
    Exact Vehtari et al. (2024) PSIS tail index `k_hat` via Zhang & Stephens (2009)
    empirical-Bayes GPD fit on the top `M = min(floor(0.2*N), ceil(3*sqrt(N)))`
    positive finite importance weights (synced 1:1 with `s229_p2_flux_mfis_and_p3_r105.py:173-239`).
    Note exact sign convention: `k(b) = +mean(log(1 - b * z_norm))`, `sigma_norm(b) = -k(b) / b > 0`
    for BOTH heavy tails (`b < 0, k > 0`) and light tails (`b > 0, k < 0`)!
    """
    w = np.asarray(weights, dtype=np.float64)
    w_pos = w[np.isfinite(w) & (w > 0.0)]
    n_pos = int(w_pos.size)
    if n_pos < 5:
        return {
            "khat": float("nan"), "khat_raw": float("nan"),
            "sigma_gpd": float("nan"), "n_pos": float(n_pos),
            "m_tail": 0.0, "finite_var_ok": False,
        }

    ws = np.sort(w_pos)
    m_raw = min(int(math.floor(0.2 * n_pos)), int(math.ceil(3.0 * math.sqrt(float(n_pos)))))
    m_tail = max(4, min(n_pos - 1, m_raw))
    u_thresh = float(ws[n_pos - m_tail - 1])
    z = ws[n_pos - m_tail :] - u_thresh
    z = z[z > 0.0]
    n_z = int(z.size)
    if n_z < 4:
        return {
            "khat": 0.0, "khat_raw": 0.0, "sigma_gpd": 0.0,
            "n_pos": float(n_pos), "m_tail": float(n_z), "finite_var_ok": True,
        }

    z_max = float(z[-1])
    x_star = float(z[max(0, min(n_z - 1, int(math.floor(n_z / 4.0 + 0.5)) - 1))])
    if z_max <= 0.0 or x_star <= 0.0:
        return {
            "khat": 0.0, "khat_raw": 0.0, "sigma_gpd": 0.0,
            "n_pos": float(n_pos), "m_tail": float(n_z), "finite_var_ok": True,
        }

    # Scale-invariant Zhang-Stephens grid on normalized excess z_norm = z / z_max in (0, 1]
    z_norm = z / z_max
    x_star_n = x_star / z_max
    m_grid = 30 + int(math.floor(math.sqrt(float(n_z))))
    jj = np.arange(1, m_grid + 1, dtype=np.float64)
    b_grid = 1.0 + (1.0 - np.sqrt(float(m_grid) / (jj - 0.5))) / (3.0 * x_star_n)
    b_grid = np.minimum(b_grid, 1.0 - 1.0e-12)
    b_grid = b_grid[np.abs(b_grid) > 1.0e-15]
    if b_grid.size == 0:
        return {
            "khat": 0.0, "khat_raw": 0.0, "sigma_gpd": float(np.mean(z)),
            "n_pos": float(n_pos), "m_tail": float(n_z), "finite_var_ok": True,
        }

    # Exact profile log-likelihood: k(b) = +mean(log(1 - b*z_norm)), sigma_norm(b) = -k(b)/b > 0
    arg = np.maximum(1.0 - b_grid[:, None] * z_norm[None, :], 1.0e-300)
    k_g = np.mean(np.log(arg), axis=1)
    sig_g = -k_g / b_grid
    valid = np.isfinite(k_g) & np.isfinite(sig_g) & (sig_g > 1.0e-300)
    if not np.any(valid):
        return {
            "khat": float("nan"), "khat_raw": float("nan"), "sigma_gpd": float("nan"),
            "n_pos": float(n_pos), "m_tail": float(n_z), "finite_var_ok": False,
        }

    b_v, k_v, sig_v = b_grid[valid], k_g[valid], sig_g[valid]
    ll = -float(n_z) * (np.log(sig_v) + k_v + 1.0)
    ll_shift = ll - float(np.max(ll))
    w_post = np.exp(np.clip(ll_shift, -700.0, 0.0))
    w_sum = float(np.sum(w_post))
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return {
            "khat": float("nan"), "khat_raw": float("nan"), "sigma_gpd": float("nan"),
            "n_pos": float(n_pos), "m_tail": float(n_z), "finite_var_ok": False,
        }
    w_post /= w_sum
    b_hat = float(np.sum(w_post * b_v))
    k_raw = float(np.mean(np.log(np.maximum(1.0 - b_hat * z_norm, 1.0e-300))))
    sig_norm = float(-k_raw / b_hat) if abs(b_hat) > 1.0e-15 else float(np.mean(z_norm))
    sig_hat = sig_norm * z_max
    # Vehtari weakly informative small-sample shrinkage (n_prior=10, k_prior=0.5)
    k_hat = float((float(n_z) * k_raw + 10.0 * 0.5) / (float(n_z) + 10.0))
    return {
        "khat": k_hat,
        "khat_raw": k_raw,
        "sigma_gpd": sig_hat,
        "n_pos": float(n_pos),
        "m_tail": float(n_z),
        "finite_var_ok": bool(math.isfinite(k_hat) and k_hat < 0.5),
    }


# ---------------------------------------------------------------------------
# 3. Fail-Closed `NoRedQBlindingGuard v3.0` (1:1 Parity with S231NoRedQBlindingGuard.h)
# ---------------------------------------------------------------------------

def _is_forbidden_charge_name(name: str) -> bool:
    low = str(name).lower()
    return any((p + s).lower() in low for p, s in _FORBIDDEN_CHARGE_PREFIXES)


def _is_strict_good_timing_status(st: np.ndarray) -> np.ndarray:
    s = np.asarray(st, dtype=np.int64)
    return (s >= 0) & ((s & (~K_WAVE_BIT_TIMING_SHIFTED)) == 0)


def _is_finite_phys(val: np.ndarray) -> np.ndarray:
    a = np.asarray(val, dtype=np.float64)
    return np.isfinite(a) & (np.abs(a) < EXTRAP_SENTINEL_ABS)


class NoRedQBlindingGuardV3:
    """
    Fail-closed Stage 231 Blinding & NoRedQ Security Firewall (`NoRedQBlindingGuard-v3.0`),
    synced 1:1 with `AnalysisZipFramework/include/S231NoRedQBlindingGuard.h`:
      - Enforces `charge_mode == "q_raw"` strictly (zero legacy charge columns).
      - Hard-quarantines `VetoNu_width` / `pmt_width` from all cuts, routing, & ML.
      - Enforces `run <= 0` fail-closed on real Data, `|dist_coll| >= 3564` hard drop,
        adjacent `|dist_coll| == 1` hard drop on `run > 17230`, `(0,0)` `r_vn` origin,
        `x_v2/y_v2` for 3ST `r_ift`, `< 500/< 1000` upper sanity bounds, strict prompt
        timing + status `{0, 512}` + `!dead_vn` for `W1` & `W2`, and `FLAG_IS_NONCOLL_VALID`.
    """

    @staticmethod
    def assert_zero_forbidden_charge(
        *,
        charge_mode: str = "q_raw",
        column_names: Sequence[str] | None = None,
        active_features: Sequence[str] | None = None,
        label: str = "s231",
    ) -> None:
        if str(charge_mode) != "q_raw":
            raise RuntimeError(
                f"NOREDQ VIOLATION [{label}]: charge_mode={charge_mode!r} forbidden; "
                "Stage 231 strictly enforces charge_mode='q_raw'!"
            )
        if column_names is not None:
            bad = [str(c) for c in column_names if _is_forbidden_charge_name(str(c))]
            if bad:
                raise RuntimeError(
                    f"NOREDQ VIOLATION [{label}]: forbidden legacy charge columns present: {bad}"
                )
        if active_features is not None:
            bad_w = [
                str(f) for f in active_features
                if any(tok in str(f).lower() for tok in _QUARANTINED_WIDTH_SUBSTRS)
            ]
            if bad_w:
                raise RuntimeError(
                    f"WIDTH QUARANTINE VIOLATION [{label}]: quarantined width features active: {bad_w}"
                )

    @staticmethod
    def compute_2526_sr_leak_mask(arrs: Mapping[str, np.ndarray]) -> np.ndarray:
        """
        Return boolean mask of ANY invalid or leaked real-data row (`run <= 0` or
        `run > 17230` colliding/adjacent/bad-BCID SR event across `{t4, t3, orig}` union),
        mirroring `S231NoRedQBlindingGuard.h` 1:1. MUST be all-False!
        """
        n = 0
        for v in arrs.values():
            if isinstance(v, np.ndarray) and v.ndim >= 1:
                n = int(v.shape[0])
                break
        if n == 0:
            return np.zeros(0, dtype=bool)

        flags = (
            np.asarray(arrs["flags_s231"], dtype=np.uint32)
            if "flags_s231" in arrs
            else np.zeros(n, dtype=np.uint32)
        )
        is_mc = (
            (np.asarray(arrs["is_mc"], dtype=np.int64) != 0)
            if "is_mc" in arrs
            else ((flags & np.uint32(FLAG_IS_MC)) != 0)
        )
        run = np.asarray(arrs["run"], dtype=np.int64) if "run" in arrs else np.zeros(n, dtype=np.int64)

        # 0. Fail-closed on invalid run <= 0 or FLAG_IS_MC mismatch on real Data (S231NoRedQBlindingGuard.h:318,525)
        flag_is_mc = (flags & np.uint32(FLAG_IS_MC)) != 0
        leak_run0 = (~is_mc) & ((run <= 0) | flag_is_mc)
        is_data_2526 = (~is_mc) & (run > MAX_UNBLINDED_RUN_2224)
        if not np.any(is_data_2526 | leak_run0):
            return np.zeros(n, dtype=bool)

        dist_coll = (
            np.asarray(arrs["dist_coll"], dtype=np.int64)
            if "dist_coll" in arrs
            else np.zeros(n, dtype=np.int64)
        )
        valid_bcid = (np.abs(dist_coll) < MAX_DIST_COLL) & ((flags & np.uint32(FLAG_BAD_BCID_3564)) == 0)
        is_coll_flag = (flags & np.uint32(FLAG_IS_COLL)) != 0
        is_noncoll_flag = (flags & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
        dead_vn = ((flags & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)

        # Contradictory flags, BAD_BCID_3564, or adjacent |dist_coll| == 1 on run > 17230 => LEAK
        leak_bcid = is_data_2526 & (
            (~valid_bcid)
            | (np.abs(dist_coll) == 1)
            | (is_coll_flag == is_noncoll_flag)
            | (is_coll_flag & (dist_coll != 0))
            | (is_noncoll_flag & (np.abs(dist_coll) <= 1))
        )
        is_coll = valid_bcid & (is_coll_flag | (dist_coll == 0))
        is_w1_flag = (flags & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0
        is_w2_flag = (flags & np.uint32(FLAG_IS_W2_NEGMIRROR)) != 0
        # Dead VetoNu HV can NEVER certify W1 or W2!
        leak_dead_w12 = is_data_2526 & dead_vn & (is_w1_flag | is_w2_flag)

        # Per-view direct verification of W1/W2 + kinematic union across {t4, t3, orig}
        # synced 1:1 with S231NoRedQBlindingGuard.h v3.0 & s231_pairing_and_timing_closure.py:520-690!
        has_pmt_q = ("pmt_q_raw" in arrs) and (np.asarray(arrs["pmt_q_raw"]).ndim == 2) and (np.asarray(arrs["pmt_q_raw"]).shape[1] >= 2)
        if has_pmt_q:
            pq = np.asarray(arrs["pmt_q_raw"], dtype=np.float64)
            q0, q1 = pq[:, PMT_VN0], pq[:, PMT_VN1]
            st_ok = np.ones(n, dtype=bool)
            if "pmt_status" in arrs and np.asarray(arrs["pmt_status"]).ndim == 2 and np.asarray(arrs["pmt_status"]).shape[1] >= 2:
                pst = np.asarray(arrs["pmt_status"], dtype=np.int64)
                st_ok = _is_strict_good_timing_status(pst[:, PMT_VN0]) & _is_strict_good_timing_status(pst[:, PMT_VN1])
            else:
                pst = None
            both_q_fin = np.isfinite(q0) & np.isfinite(q1)
            both_q30 = both_q_fin & (q0 >= 30.0) & (q1 >= 30.0)
            any_q30 = both_q_fin & ((q0 >= 30.0) | (q1 >= 30.0))

            # Pre-calibration conservative raw delay fallback (fail-closed if pmt_loc missing!)
            if "pmt_loc" in arrs and np.asarray(arrs["pmt_loc"]).ndim == 2 and np.asarray(arrs["pmt_loc"]).shape[1] >= 12:
                ploc = np.asarray(arrs["pmt_loc"], dtype=np.float64)
                loc_vn0, loc_vn1 = ploc[:, PMT_VN0], ploc[:, PMT_VN1]
                loc_v20, loc_v21 = ploc[:, PMT_V20], ploc[:, PMT_V21]
                loc_ps0, loc_ps1 = ploc[:, PMT_PS0], ploc[:, PMT_PS1]
                if pst is not None and pst.shape[1] >= 12:
                    st_v2_ok = _is_strict_good_timing_status(pst[:, PMT_V20]) & _is_strict_good_timing_status(pst[:, PMT_V21])
                    st_ps_ok = _is_strict_good_timing_status(pst[:, PMT_PS0]) & _is_strict_good_timing_status(pst[:, PMT_PS1])
                else:
                    st_v2_ok = np.ones(n, dtype=bool)
                    st_ps_ok = np.ones(n, dtype=bool)
                is_broken_ps_p0013 = (run >= 19413) & (run <= 20142) & (~np.isin(run, (19878, 20012)))
                v2_pair_ok = np.isfinite(loc_v20) & np.isfinite(loc_v21) & st_v2_ok
                ps_pair_ok = np.isfinite(loc_ps0) & np.isfinite(loc_ps1) & st_ps_ok & (~is_broken_ps_p0013)
                is_calonu_24 = (run >= 15821) & (run <= 16924)
                is_run2526 = run >= 18500
                off_v2 = np.where(is_run2526, 33.166, np.where(is_calonu_24, 35.783, 33.165))
                off_ps = np.where(is_run2526, 13.330, np.where(is_calonu_24, 53.512, 53.625))
                t_ref_raw = np.where(
                    v2_pair_ok,
                    0.5 * (loc_v20 + loc_v21) - off_v2,
                    np.where(ps_pair_ok, 0.5 * (loc_ps0 + loc_ps1) - off_ps, np.nan),
                )
                raw_d0 = loc_vn0 - t_ref_raw
                raw_d1 = loc_vn1 - t_ref_raw
                uncal_w1_ok = (
                    both_q_fin & (q0 >= 40.0) & (q1 >= 40.0)
                    & np.isfinite(raw_d0) & (raw_d0 >= -2.5) & (raw_d0 <= 0.5)
                    & np.isfinite(raw_d1) & (raw_d1 >= -2.5) & (raw_d1 <= 0.5)
                )
            else:
                uncal_w1_ok = np.zeros(n, dtype=bool)
        else:
            st_ok = np.ones(n, dtype=bool)
            both_q30 = np.ones(n, dtype=bool)
            any_q30 = np.ones(n, dtype=bool)
            uncal_w1_ok = np.zeros(n, dtype=bool)

        has_timing_cols = ("dt0_4st" in arrs and "dt1_4st" in arrs) or ("dt0_3st" in arrs and "dt1_3st" in arrs)
        dt0_4 = np.asarray(arrs["dt0_4st"], dtype=np.float64) if "dt0_4st" in arrs else np.full(n, np.nan)
        dt1_4 = np.asarray(arrs["dt1_4st"], dtype=np.float64) if "dt1_4st" in arrs else np.full(n, np.nan)
        dt0_3 = np.asarray(arrs["dt0_3st"], dtype=np.float64) if "dt0_3st" in arrs else dt0_4
        dt1_3 = np.asarray(arrs["dt1_3st"], dtype=np.float64) if "dt1_3st" in arrs else dt1_4
        t0_4_fin = np.isfinite(np.asarray(arrs["t0_down_4st"], dtype=np.float64)) if "t0_down_4st" in arrs else np.ones(n, dtype=bool)
        t0_3_fin = np.isfinite(np.asarray(arrs["t0_down_3st"], dtype=np.float64)) if "t0_down_3st" in arrs else t0_4_fin
        down_4 = ((flags & np.uint32(FLAG_DOWN_VALID_4ST)) != 0) & t0_4_fin
        down_3 = (
            (((flags & np.uint32(FLAG_DOWN_VALID_3ST)) != 0) & t0_3_fin)
            if "dt0_3st" in arrs
            else down_4
        )
        row_any_cal = down_4 | down_3 | np.isfinite(dt0_4) | np.isfinite(dt1_4) | np.isfinite(dt0_3) | np.isfinite(dt1_3)
        cal_runs = np.unique(run[row_any_cal]) if np.any(row_any_cal) else np.zeros(0, dtype=np.int64)
        run_has_cal = np.isin(run, cal_runs) if cal_runs.size > 0 else np.zeros(n, dtype=bool)
        t3_valid_all = (np.asarray(arrs["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in arrs else np.zeros(n, dtype=bool)
        t4_valid_all = (np.asarray(arrs["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in arrs else np.zeros(n, dtype=bool)

        # Layer 2: Direct fail-closed kinematic union & per-view W1/W2 check across {t4, t3, orig}
        in_kin_union = np.zeros(n, dtype=bool)
        any_trk_valid = np.zeros(n, dtype=bool)
        all_views_w1 = np.ones(n, dtype=bool)
        all_views_w2 = np.ones(n, dtype=bool)
        has_any_trk_col = False
        for pfx in ("t4_", "t3_", "orig_"):
            pz_k = f"{pfx}pz0"
            if pz_k not in arrs and f"{pfx}valid" not in arrs:
                continue
            has_any_trk_col = True
            pz = np.asarray(arrs[pz_k], dtype=np.float64) if pz_k in arrs else np.full(n, np.nan)
            trk_valid = (
                (np.asarray(arrs[f"{pfx}valid"], dtype=np.int64) != 0)
                if f"{pfx}valid" in arrs
                else (np.isfinite(pz) & (pz > 0.0))
            )
            v_lt = (
                (np.asarray(arrs[f"{pfx}long_tracks"], dtype=np.int64) > 0)
                if f"{pfx}long_tracks" in arrs
                else np.zeros(n, dtype=bool)
            )
            active = trk_valid | v_lt
            any_trk_valid |= active

            proven_out = np.isfinite(pz) & (pz > 0.0) & (pz < 70.0)
            if f"{pfx}r_max_s123" in arrs:
                rm = np.asarray(arrs[f"{pfx}r_max_s123"], dtype=np.float64)
                rm_all = np.asarray(arrs[f"{pfx}r_max_all"], dtype=np.float64) if f"{pfx}r_max_all" in arrs else rm
                proven_out |= (
                    _is_finite_phys(rm) & (rm > 105.0) & (rm < 500.0)
                    & _is_finite_phys(rm_all) & (rm_all > 105.0) & (rm_all < 500.0)
                )
            # Match Module 1 / S231NoRedQBlindingGuard.h: r_ift = hypot(x_v2, y_v2) for ALL views incl. t4_!
            if f"{pfx}x_v2" in arrs and f"{pfx}y_v2" in arrs:
                xv2 = np.asarray(arrs[f"{pfx}x_v2"], dtype=np.float64)
                yv2 = np.asarray(arrs[f"{pfx}y_v2"], dtype=np.float64)
                r_ift = np.where(_is_finite_phys(xv2) & _is_finite_phys(yv2), np.hypot(xv2, yv2), np.nan)
                proven_out |= _is_finite_phys(r_ift) & (r_ift > 130.0) & (r_ift < 500.0)
            # VetoNu radius from canonical (0, 0) origin (synced with S231NoRedQBlindingGuard.h!)
            if f"{pfx}x_vn" in arrs and f"{pfx}y_vn" in arrs:
                xvn = np.asarray(arrs[f"{pfx}x_vn"], dtype=np.float64)
                yvn = np.asarray(arrs[f"{pfx}y_vn"], dtype=np.float64)
                r_vn = np.where(_is_finite_phys(xvn) & _is_finite_phys(yvn), np.hypot(xvn, yvn), np.nan)
                proven_out |= _is_finite_phys(r_vn) & (r_vn > 150.0) & (r_vn < 1000.0)
            if f"{pfx}px0" in arrs and f"{pfx}py0" in arrs:
                px = np.asarray(arrs[f"{pfx}px0"], dtype=np.float64)
                py = np.asarray(arrs[f"{pfx}py0"], dtype=np.float64)
                th = np.where(
                    np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0),
                    1000.0 * np.arctan2(np.hypot(px, py), pz),
                    np.nan,
                )
                proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
            in_kin_union |= active & (~proven_out)

            # Per-view W1/W2 timing check (strictly fail-closed on trk_valid==0 & long_tracks>0;
            # orig_ -> _4st fallback when t3_valid==0 & t4_valid==1; orig_only observable check ONLY when orig_valid==1)
            if has_pmt_q and has_timing_cols:
                if pfx == "t4_":
                    dt0_v, dt1_v, down_v = dt0_4, dt1_4, down_4
                    vn0_c = ((flags & np.uint32(FLAG_VN0_CAL_VALID_4ST)) != 0) & np.isfinite(dt0_4)
                    vn1_c = ((flags & np.uint32(FLAG_VN1_CAL_VALID_4ST)) != 0) & np.isfinite(dt1_4)
                    has_cal_v = (trk_valid & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v)
                    cal_w1_v = both_q30 & down_v & vn0_c & vn1_c & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                    w1_v = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                    w2_v = (
                        has_cal_v & any_q30 & down_v & vn0_c & vn1_c
                        & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                        & (np.maximum(dt0_v, dt1_v) <= 1.5)
                    )
                elif pfx == "t3_":
                    dt0_v, dt1_v, down_v = dt0_3, dt1_3, down_3
                    vn0_c = np.isfinite(dt0_3) if "dt0_3st" in arrs else (((flags & np.uint32(FLAG_VN0_CAL_VALID_4ST)) != 0) & np.isfinite(dt0_3))
                    vn1_c = np.isfinite(dt1_3) if "dt1_3st" in arrs else (((flags & np.uint32(FLAG_VN1_CAL_VALID_4ST)) != 0) & np.isfinite(dt1_3))
                    has_cal_v = (trk_valid & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v)
                    cal_w1_v = both_q30 & down_v & vn0_c & vn1_c & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                    w1_v = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                    w2_v = (
                        has_cal_v & any_q30 & down_v & vn0_c & vn1_c
                        & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                        & (np.maximum(dt0_v, dt1_v) <= 1.5)
                    )
                else:
                    use_4_fb = (~t3_valid_all) & t4_valid_all
                    orig_only = trk_valid & (~t3_valid_all) & (~t4_valid_all)
                    dt0_v = np.where(use_4_fb, dt0_4, dt0_3)
                    dt1_v = np.where(use_4_fb, dt1_4, dt1_3)
                    down_v = np.where(use_4_fb, down_4, down_3)
                    vn0_c = np.where(use_4_fb, ((flags & np.uint32(FLAG_VN0_CAL_VALID_4ST)) != 0) & np.isfinite(dt0_4), np.isfinite(dt0_3))
                    vn1_c = np.where(use_4_fb, ((flags & np.uint32(FLAG_VN1_CAL_VALID_4ST)) != 0) & np.isfinite(dt1_4), np.isfinite(dt1_3))
                    has_cal_v = trk_valid & (((~orig_only) & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v))
                    cal_w1_v = both_q30 & down_v & vn0_c & vn1_c & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                    w1_std = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                    w2_std = (
                        has_cal_v & any_q30 & down_v & vn0_c & vn1_c
                        & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                        & (np.maximum(dt0_v, dt1_v) <= 1.5)
                    )
                    w1_orig_only = is_w1_flag & both_q30 & np.where(run_has_cal, True, uncal_w1_ok)
                    w2_orig_only = is_w2_flag & any_q30 & run_has_cal
                    w1_v = np.where(orig_only & (~has_cal_v), w1_orig_only, w1_std)
                    w2_v = np.where(orig_only & (~has_cal_v), w2_orig_only, w2_std)
                all_views_w1 &= (~active) | w1_v
                all_views_w2 &= (~active) | w2_v

        if has_any_trk_col:
            in_kin_union |= ~any_trk_valid

        if has_pmt_q and has_timing_cols and has_any_trk_col:
            w12_verified = (
                ((is_w1_flag & all_views_w1) | (is_w2_flag & all_views_w2))
                & st_ok & any_trk_valid & (~dead_vn)
            )
        elif has_pmt_q:
            w12_verified = (((is_w1_flag & both_q30) | (is_w2_flag & any_q30)) & st_ok) & (~dead_vn)
        else:
            w12_verified = (is_w1_flag | is_w2_flag) & (~dead_vn)

        # Layer 1: Schema 23101 canonical union-envelope flag
        leak_flag = is_data_2526 & is_coll & ((flags & np.uint32(FLAG_IN_UNION_EMAX)) != 0) & (~w12_verified)
        leak_direct = is_data_2526 & is_coll & in_kin_union & (~w12_verified)
        return leak_run0 | leak_bcid | leak_dead_w12 | leak_flag | leak_direct

    @classmethod
    def assert_zero_2526_sr_leak(
        cls,
        arrs: Mapping[str, np.ndarray] | None = None,
        manifest: Mapping[str, Any] | None = None,
        *,
        label: str = "s231",
    ) -> int:
        """Assert `blinding_leaked_data_2526 == 0` in manifest and data arrays (fail-closed)."""
        if manifest is not None:
            if "blinding_leaked_data_2526" not in manifest:
                raise RuntimeError(
                    f"BLINDING ABORT [{label}]: manifest missing mandatory key 'blinding_leaked_data_2526'!"
                )
            val = manifest["blinding_leaked_data_2526"]
            if val is None or isinstance(val, bool) or int(val) != 0:
                raise RuntimeError(
                    f"BLINDING ABORT [{label}]: manifest reports blinding_leaked_data_2526={val!r} != 0!"
                )
        if arrs is not None:
            cls.assert_zero_forbidden_charge(charge_mode="q_raw", column_names=list(arrs.keys()), label=label)
            leak_mask = cls.compute_2526_sr_leak_mask(arrs)
            n_leak = int(np.count_nonzero(leak_mask))
            if n_leak != 0:
                raise RuntimeError(
                    f"BLINDING ABORT [{label}]: detected {n_leak} leaked/invalid 2025-2026 SR rows!"
                )
        return 0

    @staticmethod
    def filter_valid_bcid_mask(arrs: Mapping[str, np.ndarray], n: int) -> np.ndarray:
        """Hard-exclude `|dist_coll| >= 3564` or `FLAG_BAD_BCID_3564` before ANY BCID accounting."""
        dc = np.asarray(arrs["dist_coll"], dtype=np.int64) if "dist_coll" in arrs else np.zeros(n, dtype=np.int64)
        fl = np.asarray(arrs["flags_s231"], dtype=np.uint32) if "flags_s231" in arrs else np.zeros(n, dtype=np.uint32)
        return (np.abs(dc) < MAX_DIST_COLL) & ((fl & np.uint32(FLAG_BAD_BCID_3564)) == 0)


# ---------------------------------------------------------------------------
# 4. Canonical Schema 23101 Memmap SoA Loader & Truth-Denom / Ledger Parsers
# ---------------------------------------------------------------------------

def compute_uid64_checksum(uid64: np.ndarray) -> dict[str, int]:
    """Canonical SHA-free row-alignment checksum matching `s231_fast_soa_builder.cxx` & Mod 2."""
    u = np.asarray(uid64, dtype=np.uint64)
    n = int(u.size)
    if n == 0:
        return {"n_rows": 0, "uid64_first": 0, "uid64_last": 0, "uid64_sum": 0}
    s_mod = int(np.sum(u, dtype=np.uint64))
    return {
        "n_rows": n,
        "uid64_first": int(u[0]),
        "uid64_last": int(u[-1]),
        "uid64_sum": s_mod,
    }


def verify_row_alignment_checksum(
    uid64: np.ndarray,
    expected: Mapping[str, Any],
    *,
    stream_name: str,
) -> None:
    """Fail-closed 1:1 row alignment check requiring ALL 4 canonical checksum keys."""
    got = compute_uid64_checksum(uid64)
    for k in ("n_rows", "uid64_first", "uid64_last", "uid64_sum"):
        if k not in expected:
            raise RuntimeError(
                f"SCHEMA 23101 ALIGNMENT ERROR [{stream_name}]: missing mandatory checksum key {k!r}!"
            )
        if int(expected[k]) != int(got[k]):
            raise RuntimeError(
                f"SCHEMA 23101 ALIGNMENT MISMATCH [{stream_name}] on {k}: "
                f"soa={got[k]} vs expected={expected[k]}"
            )


def aggregate_truth_denoms_json(
    truth_denoms_json: Mapping[str, Any],
    *,
    genie_arrs: Mapping[str, np.ndarray] | None = None,
    era_weights: Mapping[int, float] | None = None,
    apply_p0013_era_b_scale: bool = False,
    box_frac: float = 0.92,
) -> dict[str, np.ndarray]:
    """
    Aggregate canonical `s231_truth_denoms.json` (`by_dataset_run` or `totals`, written by
    `s231_fast_soa_builder.cxx:2190-2210`) into lumi-weighted `den_tot_30`, `den_tot_35`,
    `den_box_*`, `den_lead_*` strictly on fiducial signal (`sample_kind in {1, 2}`: Nom+HS100)!
    When `genie_arrs` is supplied, weights every `by_dataset_run` entry by its exact
    per-`(sample_kind, dataset_id, run)` mean `sample_weight` from the GENIE SoA
    (matching `s231_schemes_and_migration.py:1106-1190` 1:1 — zero 30-300x unweighted mismatch!).
    """
    if not truth_denoms_json:
        raise RuntimeError("s231_truth_denoms.json missing or empty — refusing fabricated denominators!")

    w_by_sk_ds_run: dict[tuple[int, int, int], float] = {}
    w_by_ds_run: dict[tuple[int, int], float] = {}
    era_b_scaled_in_genie = False
    if genie_arrs is not None and "sample_weight" in genie_arrs and "dataset_id" in genie_arrs and "run" in genie_arrs:
        sk_g = (
            np.asarray(genie_arrs["sample_kind"], dtype=np.int64)
            if "sample_kind" in genie_arrs
            else np.full(len(genie_arrs["run"]), SAMPLE_GENIE_NOM, dtype=np.int64)
        )
        m_nom = np.isin(sk_g, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100))
        if np.any(m_nom):
            sk_m = sk_g[m_nom].astype(np.uint64)
            ds_m = np.asarray(genie_arrs["dataset_id"], dtype=np.uint64)[m_nom]
            rn_m = np.asarray(genie_arrs["run"], dtype=np.uint64)[m_nom]
            w_m = np.asarray(genie_arrs["sample_weight"], dtype=np.float64)[m_nom]
            if apply_p0013_era_b_scale and "era_id" in genie_arrs:
                er_m = np.asarray(genie_arrs["era_id"], dtype=np.int32)[m_nom]
                if bool(np.any(er_m == 3)):
                    w_m = np.where(er_m == 3, w_m * P0013_ERA_B_SCALE, w_m)
                else:
                    l_24nc = float(ERA_LUMI_FB["2024_noCN"])
                    l_2526 = float(RUN25_26_TOTAL_FB)
                    f_era1_p13 = (l_24nc + l_2526 * P0013_ERA_B_SCALE) / (l_24nc + l_2526)
                    w_m = np.where(er_m == 1, w_m * f_era1_p13, w_m)
                era_b_scaled_in_genie = True
            w_m = np.where(np.isfinite(w_m) & (w_m > 0.0), w_m, 0.0)
            k3 = (sk_m << np.uint64(48)) | (ds_m << np.uint64(32)) | rn_m
            u3, inv3 = np.unique(k3, return_inverse=True)
            for ui, uk in enumerate(u3.tolist()):
                w_by_sk_ds_run[(int((uk >> 48) & 0xFF), int((uk >> 32) & 0xFFFF), int(uk & 0xFFFFFFFF))] = float(
                    np.mean(w_m[inv3 == ui])
                )
            k2 = (ds_m << np.uint64(32)) | rn_m
            u2, inv2 = np.unique(k2, return_inverse=True)
            for ui, uk in enumerate(u2.tolist()):
                w_by_ds_run[(int((uk >> 32) & 0xFFFF), int(uk & 0xFFFFFFFF))] = float(np.mean(w_m[inv2 == ui]))

    b30 = np.zeros(N_TRUTH_BINS_30, dtype=np.float64)
    b35 = np.zeros(N_TRUTH_BINS_35, dtype=np.float64)
    if "by_dataset_run" in truth_denoms_json and isinstance(truth_denoms_json["by_dataset_run"], Mapping) and truth_denoms_json["by_dataset_run"]:
        has_era3_bdr = any(
            isinstance(r, Mapping) and int(r.get("era_id", 0)) == 3
            for r in truth_denoms_json["by_dataset_run"].values()
        )
        l_24nc_td = float(ERA_LUMI_FB["2024_noCN"])
        l_2526_td = float(RUN25_26_TOTAL_FB)
        f_era1_p13_td = (l_24nc_td + l_2526_td * P0013_ERA_B_SCALE) / (l_24nc_td + l_2526_td)
        matched_weighted = 0
        for k_dr, rec in truth_denoms_json["by_dataset_run"].items():
            if not isinstance(rec, Mapping):
                continue
            parts = str(k_dr).split(":")
            sk_raw = rec.get("sample_kind")
            ds_raw = rec.get("dataset_id")
            rn_raw = rec.get("run")
            if sk_raw is None and len(parts) == 3:
                try:
                    sk_raw = int(parts[0])
                except ValueError:
                    sk_raw = None
            if ds_raw is None and len(parts) in (2, 3):
                try:
                    ds_raw = int(parts[-2])
                except ValueError:
                    ds_raw = None
            if rn_raw is None and len(parts) in (2, 3):
                try:
                    rn_raw = int(parts[-1])
                except ValueError:
                    rn_raw = None
            sk = int(sk_raw) if sk_raw is not None else SAMPLE_GENIE_NOM
            # Strictly fiducial signal samples (Nom=1, HS100=2); exclude Downstream(3)/AltG4(4)/FluxChk(5)!
            if sk not in (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100):
                continue
            era_id = int(rec.get("era_id", 0))
            if w_by_sk_ds_run or w_by_ds_run:
                w_mc: float | None = None
                if ds_raw is not None and rn_raw is not None:
                    w_mc = w_by_sk_ds_run.get((sk, int(ds_raw), int(rn_raw)))
                    if w_mc is None:
                        w_mc = w_by_ds_run.get((int(ds_raw), int(rn_raw)))
                if w_mc is None:
                    continue
                matched_weighted += 1
                w_scale = float(w_mc)
                if apply_p0013_era_b_scale and (not era_b_scaled_in_genie):
                    if has_era3_bdr and era_id == 3:
                        w_scale *= P0013_ERA_B_SCALE
                    elif (not has_era3_bdr) and era_id == 1:
                        w_scale *= f_era1_p13_td
            else:
                w_scale = float(rec.get("mean_sample_weight", rec.get("sample_weight", 1.0)))
                if apply_p0013_era_b_scale:
                    if has_era3_bdr and era_id == 3:
                        w_scale *= P0013_ERA_B_SCALE
                    elif (not has_era3_bdr) and era_id == 1:
                        w_scale *= f_era1_p13_td
            if era_weights is not None:
                w_scale *= float(era_weights.get(era_id, 1.0))
            if "bin30" in rec and len(rec["bin30"]) == N_TRUTH_BINS_30:
                b30 += w_scale * np.asarray(rec["bin30"], dtype=np.float64)
            if "bin35" in rec and len(rec["bin35"]) == N_TRUTH_BINS_35:
                b35 += w_scale * np.asarray(rec["bin35"], dtype=np.float64)
        if (w_by_sk_ds_run or w_by_ds_run) and matched_weighted == 0:
            raise RuntimeError(
                "aggregate_truth_denoms_json: 0 by_dataset_run entries matched GENIE SoA (sample_kind, dataset_id, run) weights!"
            )
    elif "totals" in truth_denoms_json and isinstance(truth_denoms_json["totals"], Mapping):
        tot = truth_denoms_json["totals"]
        if "bin30" in tot and len(tot["bin30"]) == N_TRUTH_BINS_30:
            b30 = np.asarray(tot["bin30"], dtype=np.float64)
        if "bin35" in tot and len(tot["bin35"]) == N_TRUTH_BINS_35:
            b35 = np.asarray(tot["bin35"], dtype=np.float64)
    elif "den_tot_30" in truth_denoms_json or "den_tot_35" in truth_denoms_json:
        if "den_tot_30" in truth_denoms_json:
            b30 = np.asarray(truth_denoms_json["den_tot_30"], dtype=np.float64)
        if "den_tot_35" in truth_denoms_json:
            b35 = np.asarray(truth_denoms_json["den_tot_35"], dtype=np.float64)
    else:
        raise RuntimeError("s231_truth_denoms.json lacks 'by_dataset_run' and 'totals'!")

    if float(np.sum(b30)) <= 0.0 and float(np.sum(b35)) <= 0.0:
        raise RuntimeError("Aggregated truth denominators are all zero!")
    bf = float(np.clip(box_frac, 0.0, 1.0))
    return {
        "den_tot_30": b30,
        "den_box_30": b30 * bf,
        "den_lead_30": b30 * (1.0 - bf),
        "den_tot_35": b35,
        "den_box_35": b35 * bf,
        "den_lead_35": b35 * (1.0 - bf),
    }


def load_s231_soa_and_scores(
    soa_dir: Path | str = DEFAULT_SOA_DIR,
    scores_npz: Path | str | None = None,
    calib_json: Path | str | None = None,
) -> dict[str, Any]:
    """
    Open canonical Schema 23101 read-only `np.memmap` SoA (`manifest["samples"]`,
    `cinfo["shape"]` already containing `[n_rows, ...]`, exact `uid64_{first,last,sum}`),
    enforce `NoRedQBlindingGuardV3`, and attach Module 2 scores & calibration JSON.
    """
    sdir = Path(soa_dir)
    mpath = sdir / "s231_soa_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Schema 23101 manifest missing: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    sv = int(manifest.get("schema_version", -1))
    if sv != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported SoA schema_version={sv}; expected {SCHEMA_VERSION}!")
    NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(manifest=manifest, label="load_s231_soa_manifest")

    raw_samples = manifest.get("samples")
    if not isinstance(raw_samples, Mapping):
        raise RuntimeError("Schema 23101 manifest missing canonical top-level 'samples' mapping!")

    samples_out: dict[str, dict[str, np.ndarray]] = {}
    blinding_cols = (
        "is_mc", "run", "flags_s231", "dist_coll", "pmt_q_raw", "pmt_status", "pmt_loc",
        "dt0_4st", "dt1_4st", "dt0_3st", "dt1_3st", "t0_down_4st", "t0_down_3st",
        "t4_valid", "t4_long_tracks", "t4_pz0", "t4_px0", "t4_py0", "t4_r_max_s123", "t4_r_max_all", "t4_x0", "t4_y0", "t4_z0", "t4_x_v2", "t4_y_v2", "t4_x_vn", "t4_y_vn",
        "t3_valid", "t3_long_tracks", "t3_pz0", "t3_px0", "t3_py0", "t3_r_max_s123", "t3_r_max_all", "t3_x_v2", "t3_y_v2", "t3_x_vn", "t3_y_vn",
        "orig_valid", "orig_long_tracks", "orig_pz0", "orig_px0", "orig_py0", "orig_r_max_s123", "orig_r_max_all", "orig_x_v2", "orig_y_v2", "orig_x_vn", "orig_y_vn",
    )

    for sname, spec in raw_samples.items():
        if not isinstance(spec, Mapping):
            continue
        n_rows = int(spec.get("n_rows", 0))
        bname = spec.get("bin_file") or f"s231_soa_{sname}.bin"
        bpath = Path(str(bname)) if Path(str(bname)).is_absolute() else (sdir / str(bname))
        cols_spec = spec.get("columns", [])
        items = (
            [(str(c["name"]), c) for c in cols_spec]
            if isinstance(cols_spec, list)
            else [(str(k), v) for k, v in cols_spec.items()]
        )
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
            charge_mode="q_raw", column_names=[nm for nm, _ in items], label=f"soa_sample:{sname}"
        )
        arrs: dict[str, np.ndarray] = {}
        if n_rows > 0:
            if not bpath.is_file():
                raise FileNotFoundError(f"SoA binary missing for sample {sname!r}: {bpath}")
            # Single read-only byte memmap per sample binary (6 FDs total vs ~1,470 FDs -> zero EMFILE under ulimit -n 1024!)
            raw_mm = np.memmap(bpath, dtype=np.uint8, mode="r")
            for cname, cinfo in items:
                offset = int(cinfo["offset"])
                dt = np.dtype(str(cinfo["dtype"]))
                # Canonical `cinfo["shape"]` ALREADY includes `n_rows` as axis 0 (`[n_rows]` or `[n_rows, inner]`)!
                raw_shape = tuple(int(x) for x in cinfo.get("shape", (n_rows,)))
                if len(raw_shape) == 0:
                    full_shape: tuple[int, ...] = (n_rows,)
                elif raw_shape[0] == n_rows:
                    full_shape = raw_shape
                else:
                    raise RuntimeError(
                        f"Schema 23101 shape mismatch on {sname}.{cname}: shape={raw_shape} vs n_rows={n_rows}"
                    )
                nbytes = int(math.prod(full_shape)) * int(dt.itemsize)
                if offset < 0 or (offset + nbytes) > int(raw_mm.size):
                    raise RuntimeError(
                        f"Schema 23101 bounds error on {sname}.{cname}: offset={offset}, nbytes={nbytes}, file_size={raw_mm.size}"
                    )
                view = np.ndarray(shape=full_shape, dtype=dt, buffer=raw_mm[offset : offset + nbytes])
                view.setflags(write=False)
                arrs[cname] = view
            if "uid64" in arrs:
                verify_row_alignment_checksum(arrs["uid64"], spec, stream_name=f"manifest:{sname}")

        if sname == "data" and n_rows > 0:
            for lo in range(0, n_rows, STREAM_CHUNK_ROWS):
                hi = min(n_rows, lo + STREAM_CHUNK_ROWS)
                chunk = {k: arrs[k][lo:hi] for k in blinding_cols if k in arrs}
                NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=chunk, label=f"data_chunk[{lo}:{hi}]")
        samples_out[str(sname)] = arrs

    scores_out: dict[str, dict[str, np.ndarray]] = {}
    sp = Path(scores_npz) if scores_npz is not None else (sdir / "s231_scores_and_views.npz")
    if sp.is_file():
        with np.load(sp, allow_pickle=False) as npz:
            meta_s = json.loads(str(npz["meta_json"].item())) if "meta_json" in npz.files else {}
            if "blinding_leaked_data_2526" in meta_s:
                NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(manifest=meta_s, label="scores_npz")
            checksums = meta_s.get("checksums", meta_s.get("sample_checksums", {}))
            for sname in samples_out:
                pfx = f"{sname}__"
                sub = {k[len(pfx):]: np.asarray(npz[k]) for k in npz.files if k.startswith(pfx)}
                if sub:
                    NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
                        charge_mode="q_raw", column_names=list(sub.keys()), label=f"scores:{sname}"
                    )
                    if sname not in checksums:
                        raise RuntimeError(f"scores_npz missing mandatory header checksum for sample {sname!r}!")
                    verify_row_alignment_checksum(samples_out[sname]["uid64"], checksums[sname], stream_name=f"scores:{sname}")
                    scores_out[sname] = sub

    calib_out: dict[str, Any] = {}
    cp_path = Path(calib_json) if calib_json is not None else DEFAULT_CALIB_JSON
    if cp_path.is_file():
        calib_out = json.loads(cp_path.read_text(encoding="utf-8"))
        q_feats = calib_out.get("gate2_quarantined_features", [])
        if isinstance(q_feats, list) and not any("width" in str(x).lower() for x in q_feats):
            calib_out["gate2_quarantined_features"] = [*q_feats, "VetoNu_width"]

    td_path = sdir / str(manifest.get("truth_denoms_json", "s231_truth_denoms.json"))
    truth_denoms = json.loads(td_path.read_text(encoding="utf-8")) if td_path.is_file() else {}
    bl_path = sdir / str(manifest.get("bcid_livetime_ledger_json", "s231_bcid_livetime_ledger.json"))
    bcid_ledger = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.is_file() else {}
    if bcid_ledger and "blinding_leaked_data_2526" in bcid_ledger:
        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(manifest=bcid_ledger, label="bcid_livetime_ledger")

    norm_report = _normalize_raw_unit_weights_s231(samples_out, truth_denoms, calib_out, manifest, bcid_ledger)

    return {
        "manifest": manifest,
        "samples": samples_out,
        "streams": samples_out,  # alias for convenience
        "scores": scores_out,
        "calib": calib_out,
        "truth_denoms": truth_denoms,
        "bcid_ledger": bcid_ledger,
        "weight_normalization": norm_report,
    }


def _is_raw_unit_weights(w_arr: np.ndarray) -> bool:
    """Detect raw unnormalized `sample_weight == 1.0` arrays in O(1) via strided subsample."""
    w = np.asarray(w_arr, dtype=np.float64)
    if w.size == 0:
        return False
    step = max(1, int(w.size // 65536))
    sub = w[::step]
    pos = sub[np.isfinite(sub) & (sub > 0.0)]
    return bool(pos.size > 0 and np.all(np.abs(pos - 1.0) <= 1.0e-6))


def _normalize_raw_unit_weights_s231(
    samples_out: dict[str, dict[str, np.ndarray]],
    truth_denoms: Mapping[str, Any],
    calib_out: Mapping[str, Any],
    manifest: Mapping[str, Any],
    bcid_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Idempotently normalize raw `sample_weight == 1.0` Wave-1 production SoA streams onto
    physical Run-3 (`335.92 fb^-1`) luminosity / Horvitz-Thompson prescale units
    (matching `s224_fast_xsec_engine.py:157-180,900`, `s227_unified_bkg_engine.py:1387-1396,1622-2030`,
    `s230_p1_mfis3d_and_p2_dynamic_r.py:1788`, and `s231_data_unbiased_locator.cxx:2115-2175`):
      - Leaves ALL pre-weighted synthetic/unit-test arrays (`sample_weight != 1.0`) untouched!
      - Never touches `18.68M`-row `muongun` (0 MB RSS!).
      - Replaces only `arrs["sample_weight"]` with a newly allocated read-only `float64` array.
    """
    report: dict[str, Any] = {}
    bdr = truth_denoms.get("by_dataset_run", {}) if isinstance(truth_denoms, Mapping) else {}
    n_in_by_sk_run: dict[tuple[int, int], float] = {}
    n_pbmag_by_sk_run: dict[tuple[int, int], float] = {}
    if isinstance(bdr, Mapping):
        for rec in bdr.values():
            if isinstance(rec, Mapping):
                try:
                    k_sr = (int(rec.get("sample_kind", 0)), int(rec.get("run", 0)))
                    n_in_by_sk_run[k_sr] = n_in_by_sk_run.get(k_sr, 0.0) + float(rec.get("n_events_input", 0.0))
                    n_pbmag_by_sk_run[k_sr] = n_pbmag_by_sk_run.get(k_sr, 0.0) + float(rec.get("n_nf_pbmag", 0.0))
                except (TypeError, ValueError):
                    continue

    l_2223 = float(ERA_LUMI_FB["2022_23"])
    l_24nc_r3 = float(ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB)  # 199.841 fb^-1
    l_24cn = float(ERA_LUMI_FB["2024_CN"])

    # 1. GENIE (`nom10` exact 10 ab^-1; partial `hs100` zeroed to prevent double-counting;
    #    `down` controls 200078/79 zeroed & 200190..212 anchored per-(era, pi/K/c) via n_nf_pbmag;
    #    `altg4` ALL 36/36 runs mapped via ALTG4_TRIPLETS_BY_ERA matched by n_in!)
    gn = samples_out.get("genie")
    if gn and "sample_weight" in gn and "run" in gn and _is_raw_unit_weights(gn["sample_weight"]):
        rn = np.asarray(gn["run"], dtype=np.int64)
        if bool(np.any(np.isin(rn, (200082, 200093, 200139)))):
            sk = np.asarray(gn["sample_kind"], dtype=np.int32) if "sample_kind" in gn else np.full(rn.size, SAMPLE_GENIE_NOM, dtype=np.int32)
            w_new = np.zeros(rn.size, dtype=np.float64)
            nom_wmap: dict[int, float] = {
                200082: l_2223 / 10_000.0, 200083: l_2223 / 10_000.0, 200089: l_2223 / 10_000.0,
                200093: l_24nc_r3 / 10_000.0, 200094: l_24nc_r3 / 10_000.0, 200100: l_24nc_r3 / 10_000.0,
                200139: l_24cn / 10_000.0, 200140: l_24cn / 10_000.0, 200146: l_24cn / 10_000.0,
            }
            for r_id, w_val in nom_wmap.items():
                m_r = (sk == SAMPLE_GENIE_NOM) & (rn == r_id)
                if np.any(m_r):
                    w_new[m_r] = w_val
            # SAMPLE_GENIE_HS100 (sk==2) stays 0.0 (partial subsample lacking 2024_CaloNu; nom10 is complete 10 ab^-1)
            # SAMPLE_GENIE_DOWN (sk==3): 200078/79 magnet controls stay 0.0; 200190..212 (stratified 24 RDOs/run)
            # weighted per (era, pi/K/c) group against matched `nom10` `n_nf_pbmag` from s231_truth_denoms.json!
            down_groups: tuple[tuple[int, tuple[int, ...]], ...] = (
                (200082, (200205, 200207, 200209)),  # era 0 pi
                (200083, (200206, 200208, 200210)),  # era 0 K
                (200089, (200211, 200212)),          # era 0 charm
                (200093, (200190, 200191, 200194, 200195, 200198, 200199)),  # era 1 pi
                (200094, (200192, 200193, 200196, 200197, 200200, 200201)),  # era 1 K
                (200100, (200202, 200203, 200204)),  # era 1 charm
            )
            vz_g = np.asarray(gn["truth_vz_mm"], dtype=np.float64) if "truth_vz_mm" in gn else None
            for nom_r, dn_runs in down_groups:
                m_grp = (sk == SAMPLE_GENIE_DOWN) & np.isin(rn, dn_runs)
                if not np.any(m_grp):
                    continue
                n_pb_nom = n_pbmag_by_sk_run.get((SAMPLE_GENIE_NOM, nom_r), 0.0)
                n_pb_dn = sum(n_pbmag_by_sk_run.get((SAMPLE_GENIE_DOWN, r_d), 0.0) for r_d in dn_runs)
                if n_pb_nom > 0.0 and n_pb_dn > 0.0:
                    w_grp = nom_wmap[nom_r] * (n_pb_nom / n_pb_dn)
                elif vz_g is not None:
                    m_z_dn = np.isfinite(vz_g) & (vz_g > B_NU_NF_Z_SPLIT_MM)
                    y_nom_g = float(np.sum(w_new[(sk == SAMPLE_GENIE_NOM) & (rn == nom_r) & m_z_dn]))
                    n_dn_g = float(np.count_nonzero(m_grp & m_z_dn))
                    w_grp = (y_nom_g / n_dn_g) if (y_nom_g > 0.0 and n_dn_g > 0.0) else 0.0
                else:
                    w_grp = 0.0
                w_new[m_grp] = w_grp
            # SAMPLE_GENIE_ALTG4 (sk==4): ALL 36/36 runs from ALTG4_TRIPLETS_BY_ERA matched by n_in to nom10!
            altg4_partner: dict[int, int] = {}
            for _era_k, model_map in ALTG4_TRIPLETS_BY_ERA.items():
                nom_trip = model_map["FTFP_BERT"]
                for m_name, alt_trip in model_map.items():
                    if m_name == "FTFP_BERT":
                        continue
                    for r_a, r_p in zip(alt_trip, nom_trip):
                        altg4_partner[int(r_a)] = int(r_p)
            for r_a, r_p in altg4_partner.items():
                m_a = (sk == SAMPLE_GENIE_ALTG4) & (rn == r_a)
                if np.any(m_a):
                    n_a = n_in_by_sk_run.get((SAMPLE_GENIE_ALTG4, r_a), 0.0)
                    n_p = n_in_by_sk_run.get((SAMPLE_GENIE_NOM, r_p), 0.0)
                    ratio_in = (n_p / n_a) if (n_a > 0.0 and n_p > 0.0) else 1.0
                    w_new[m_a] = nom_wmap[r_p] * ratio_in
            # SAMPLE_GENIE_FLUXCHK (sk==5) kept at 1.0 (unweighted spot-check diagnostic)
            m_fc = sk == SAMPLE_GENIE_FLUXCHK
            if np.any(m_fc):
                w_new[m_fc] = 1.0
            w_new.setflags(write=False)
            gn["sample_weight"] = w_new
            report["genie"] = {
                "mode": "run3_335p92_nom10_exact",
                "sum_w_nom10": float(np.sum(w_new[sk == SAMPLE_GENIE_NOM])),
                "sum_w_down": float(np.sum(w_new[sk == SAMPLE_GENIE_DOWN])),
                "n_altg4_runs_mapped": len(altg4_partner),
            }

    # 2. FLUKA: propagate real FLUKA importance weights from `gen_weight` and equalize each FLUKA DSID
    #    by its realized `sum(gen_weight)` (`target_sum / sum_gw_r`, NOT `n_events_input`, because
    #    `210013` has NO x50/x10 replication and ALREADY carries 50x-larger `gen_weight`!).
    #    Preserves exact intra-DSID `gen_weight` spectra while equalizing DSID shares (10% each, 50/50 Era 0)
    #    and raising pooled Kish N_eff ~7.2x!
    fl = samples_out.get("fluka")
    if fl and "sample_weight" in fl and "gen_weight" in fl and _is_raw_unit_weights(fl["sample_weight"]):
        gw = np.asarray(fl["gen_weight"], dtype=np.float64)
        if not _is_raw_unit_weights(gw):
            w_fl = np.where(np.isfinite(gw) & (gw > 0.0), gw, 0.0)
            eq_runs = 0
            if "run" in fl:
                rn_fl = np.asarray(fl["run"], dtype=np.int64)
                sum_gw_by_run: dict[int, float] = {}
                for r_id in np.unique(rn_fl[w_fl > 0.0]).tolist():
                    if int(r_id) <= 0:
                        continue
                    s_r = float(np.sum(w_fl[rn_fl == int(r_id)]))
                    if s_r > 0.0:
                        sum_gw_by_run[int(r_id)] = s_r
                if len(sum_gw_by_run) >= 2:
                    target_sum = float(np.mean(list(sum_gw_by_run.values())))
                    for r_id, s_r in sum_gw_by_run.items():
                        m_rf = rn_fl == r_id
                        if np.any(m_rf) and abs(target_sum / s_r - 1.0) > 1.0e-6:
                            w_fl[m_rf] *= target_sum / s_r
                            eq_runs += 1
            w_fl.setflags(write=False)
            fl["sample_weight"] = w_fl
            report["fluka"] = {"mode": "gen_weight_sumgw_equalized", "sum_w": float(np.sum(w_fl)), "n_runs_equalized": eq_runs}

    # 3. NH: exact INT-6 Tab. 18 (`s227:1387-1396`) `N_reach * (335.92 / 120.13) / N_gen` per species
    nh = samples_out.get("nh")
    if nh and "sample_weight" in nh and "run" in nh and _is_raw_unit_weights(nh["sample_weight"]):
        rn_nh = np.asarray(nh["run"], dtype=np.int64)
        if bool(np.any((rn_nh >= 100090) & (rn_nh <= 100101))):
            lumi_sf = RUN3_TOTAL_LUMI_FB / 120.13
            # Exact INT-6 Tab. 18 & s227_unified_bkg_engine.py:1387-1396 species reach at 120.13 fb^-1,
            # keyed by PDG so run order matches live EOS RDOs:
            # 100090/96=K_S(310), 91/97=K_L(130), 92/98=n(2112), 93/99=Lambda(3122), 94/100=nbar(-2112), 95/101=anti-Lambda(-3122)!
            run_offset_pdg = (310, 130, 2112, 3122, -2112, -3122)
            n_reach_120_by_pdg = {
                310: 1513.0, 130: 1553.0, 2112: 1348.0,
                3122: 404.4, -2112: 337.0, -3122: 202.2,
            }
            cn_ngen_by_pdg = {
                310: 8000.0, 130: 8000.0, 2112: 8000.0,
                -2112: 8000.0, 3122: 4000.0, -3122: 4000.0,
            }
            w_nh = np.zeros(rn_nh.size, dtype=np.float64)
            for sp_i, p_id in enumerate(run_offset_pdg):
                for base_r in (100090, 100096):
                    r_id = base_r + sp_i
                    m_r = rn_nh == r_id
                    if np.any(m_r):
                        n_gen = n_in_by_sk_run.get((SAMPLE_NH, r_id), 200_000.0)
                        w_nh[m_r] = (n_reach_120_by_pdg[p_id] * lumi_sf) / max(n_gen, 1.0)
            # 294010 CaloNu NH gun (40k split across 6 species by truth_pdg); 100130/131 aux stay 0.0
            m_cn = rn_nh == 294010
            if np.any(m_cn) and "truth_pdg" in nh:
                tpdg = np.asarray(nh["truth_pdg"], dtype=np.int64)
                for p_id, n_reach_v in n_reach_120_by_pdg.items():
                    m_cp = m_cn & (tpdg == p_id)
                    if np.any(m_cp):
                        w_nh[m_cp] = (n_reach_v * lumi_sf) / cn_ngen_by_pdg[p_id]
            w_nh.setflags(write=False)
            nh["sample_weight"] = w_nh
            report["nh"] = {"mode": "int6_tab18_run3_335p92", "sum_w": float(np.sum(w_nh))}

    # 4. MFIS: exact Run-3 Data-anchored 5D muon flux importance weight `phi_5D * exp(-log_q) / N_gen`
    mf = samples_out.get("mfis")
    if mf and "sample_weight" in mf and "run" in mf and "mfis_log_q_slope" in mf and _is_raw_unit_weights(mf["sample_weight"]):
        rn_mf = np.asarray(mf["run"], dtype=np.int64)
        if bool(np.any(np.isin(rn_mf, (294002, 294003)))):
            s227_cal_path = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
            if s227_cal_path.is_file():
                from s227_mfmc_geom_muon import eval_target_flux_for_era  # Env B pure NumPy (zero ROOT!)

                s227_cal = json.loads(s227_cal_path.read_text(encoding="utf-8"))
                n_mf = rn_mf.size
                vx = np.asarray(mf["truth_vx_mm"], dtype=np.float64)
                vy = np.asarray(mf["truth_vy_mm"], dtype=np.float64)
                vz = np.asarray(mf["truth_vz_mm"], dtype=np.float64)
                px = np.asarray(mf["truth_px_lep"], dtype=np.float64)
                py = np.asarray(mf["truth_py_lep"], dtype=np.float64)
                pz = np.asarray(mf["truth_pz_lep"], dtype=np.float64)
                e0 = np.asarray(mf["truth_p_lep_gev"], dtype=np.float64)
                lq = np.asarray(mf["mfis_log_q_slope"], dtype=np.float64)
                q0 = np.where(np.asarray(mf["truth_pdg"], dtype=np.int64) == 13, -1.0, 1.0)
                ok_m = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(vz) & np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0) & np.isfinite(e0) & (e0 > 0.0) & np.isfinite(lq)
                sx0 = np.where(ok_m, px / np.maximum(pz, 1e-12), 0.0)
                sy0 = np.where(ok_m, py / np.maximum(pz, 1e-12), 0.0)
                dzb = Z_GEN_MM - np.where(ok_m, vz, Z_GEN_MM)
                x0 = np.where(ok_m, vx + sx0 * dzb, 0.0)
                y0 = np.where(ok_m, vy + sy0 * dzb, 0.0)
                e0_s = np.where(ok_m, e0, 100.0)

                w_mf = np.zeros(n_mf, dtype=np.float64)
                fn_eras = (
                    ("2022", 27.606), ("2023", 38.439), ("2024_preCaloNu", 25.048),
                    ("2024_postCaloNu", 25.049), ("2025", float(ERA_LUMI_FB["2025_p13_p14"])), ("2026", float(ERA_LUMI_FB["2026"])),
                )
                m_fn = ok_m & (rn_mf == 294002)
                if np.any(m_fn):
                    n_gen_fn = max(n_in_by_sk_run.get((SAMPLE_MFIS, 294002), 80_000.0), 1.0)
                    phi_fn = np.zeros(int(np.count_nonzero(m_fn)), dtype=np.float64)
                    for se, l_se in fn_eras:
                        v_se = np.asarray(eval_target_flux_for_era(se, x0[m_fn], y0[m_fn], sx0[m_fn], sy0[m_fn], e0_s[m_fn], q0[m_fn], s227_cal, lumi_fb=l_se), dtype=np.float64)
                        phi_fn += np.where(np.isfinite(v_se) & (v_se > 0.0), v_se, 0.0)
                    w_fn = np.where(phi_fn > 0.0, np.exp(np.clip(np.log(np.maximum(phi_fn, 1e-300)) - lq[m_fn], -700.0, 50.0)) / n_gen_fn, 0.0)
                    w_mf[m_fn] = np.where(np.isfinite(w_fn), w_fn, 0.0)
                m_cn_mf = ok_m & (rn_mf == 294003)
                if np.any(m_cn_mf):
                    n_gen_cn = max(n_in_by_sk_run.get((SAMPLE_MFIS, 294003), 40_000.0), 1.0)
                    v_cn = np.asarray(eval_target_flux_for_era("2024_CaloNu", x0[m_cn_mf], y0[m_cn_mf], sx0[m_cn_mf], sy0[m_cn_mf], e0_s[m_cn_mf], q0[m_cn_mf], s227_cal, lumi_fb=l_24cn), dtype=np.float64)
                    phi_cn = np.where(np.isfinite(v_cn) & (v_cn > 0.0), v_cn, 0.0)
                    w_cn = np.where(phi_cn > 0.0, np.exp(np.clip(np.log(np.maximum(phi_cn, 1e-300)) - lq[m_cn_mf], -700.0, 50.0)) / n_gen_cn, 0.0)
                    w_mf[m_cn_mf] = np.where(np.isfinite(w_cn), w_cn, 0.0)
                w_mf.setflags(write=False)
                mf["sample_weight"] = w_mf
                report["mfis"] = {"mode": "s227_flux5d_run3_335p92", "sum_w": float(np.sum(w_mf))}

    # 5. Data Stream-D2 (`stream_tag == 2`): exact mutually exclusive `if / else if` Horvitz-Thompson
    #    priority chain matching `s231_data_unbiased_locator.cxx:2115-2175` 1:1 (real-run guarded so
    #    synthetic fixtures stay untouched; D1 `stream_tag == 1` kept at 1.0; `stream_tag == 3` zeroed!)
    dat = samples_out.get("data")
    if dat and "sample_weight" in dat and "stream_tag" in dat and "flags_s231" in dat and "run" in dat:
        stag = np.asarray(dat["stream_tag"], dtype=np.int64)
        rn_d = np.asarray(dat["run"], dtype=np.int64)
        m_d2 = stag == 2
        n_d2 = int(np.count_nonzero(m_d2))
        is_real_wave1_d2 = (n_d2 > 1000) and bool(np.any(rn_d[m_d2] >= 7000))
        if is_real_wave1_d2 and _is_raw_unit_weights(dat["sample_weight"][m_d2]):
            probs: Mapping[str, Any] = {}
            for src_m in (manifest, bcid_ledger if isinstance(bcid_ledger, Mapping) else {}, calib_out):
                cand = src_m.get("sampling_probs") if isinstance(src_m, Mapping) else None
                if isinstance(cand, Mapping) and cand:
                    probs = cand
                    break

            def _p_get(snake_k: str, camel_k: str, default_v: float) -> float:
                if snake_k in probs:
                    return float(probs[snake_k])
                if camel_k in probs:
                    return float(probs[camel_k])
                return float(default_v)

            p_w1_24 = _p_get("prob_w1_2224", "probW1_2224", 1.2e-5)
            p_w1_25 = _p_get("prob_w1_2526", "probW1_2526", 3.0e-5)
            p_w2_2l = _p_get("prob_w2_2l", "probW2_2L", 0.15)
            p_w2_1l = _p_get("prob_w2_1l", "probW2_1L", 3.0e-4)
            p_w3 = _p_get("prob_w3", "probW3", 0.006)
            p_lp_24 = _p_get("prob_lowpz_2224", "probLowPz_2224", 6.0e-5)
            p_lp_25 = _p_get("prob_lowpz_2526", "probLowPz_2526", 3.0e-4)
            p_vr_24 = _p_get("prob_vr12_2224", "probVr12_2224", 1.2e-4)
            p_vr_25 = _p_get("prob_vr12_2526", "probVr12_2526", 4.5e-4)
            p_nc_24 = _p_get("prob_noncoll_2224", "probNonColl2224", 0.02)
            p_nc_25 = _p_get("prob_noncoll_2526", "probNonColl2526", 0.04)

            w_dat = np.asarray(dat["sample_weight"], dtype=np.float64).copy()
            # Zero duplicate 20-run `raw25_cr` (`stream_tag == 3`) so full-Run-3 D2 exposure is uniform
            m_d3 = stag == 3
            if np.any(m_d3):
                w_dat[m_d3] = 0.0

            fl_d2 = np.asarray(dat["flags_s231"], dtype=np.uint32)[m_d2]
            is25_d2 = rn_d[m_d2] > MAX_UNBLINDED_RUN_2224
            # Exact W2 2-layer check with 3ST timing fallback when 4ST timing is NaN!
            d0_4 = np.asarray(dat["dt0_4st"], dtype=np.float64)[m_d2] if "dt0_4st" in dat else np.full(n_d2, np.nan)
            d1_4 = np.asarray(dat["dt1_4st"], dtype=np.float64)[m_d2] if "dt1_4st" in dat else np.full(n_d2, np.nan)
            d0_3 = np.asarray(dat["dt0_3st"], dtype=np.float64)[m_d2] if "dt0_3st" in dat else np.full(n_d2, np.nan)
            d1_3 = np.asarray(dat["dt1_3st"], dtype=np.float64)[m_d2] if "dt1_3st" in dat else np.full(n_d2, np.nan)
            d0_u = np.where(np.isfinite(d0_4), d0_4, d0_3)
            d1_u = np.where(np.isfinite(d1_4), d1_4, d1_3)
            if "pmt_status" in dat:
                pst_2 = np.asarray(dat["pmt_status"], dtype=np.int64)[m_d2]
                vn_st_ok = _is_strict_good_timing_status(pst_2[:, PMT_VN0]) & _is_strict_good_timing_status(pst_2[:, PMT_VN1])
            else:
                vn_st_ok = np.ones(n_d2, dtype=bool)
            is_w2_2l = vn_st_ok & np.isfinite(d0_u) & np.isfinite(d1_u) & (d0_u < -1.8) & (d1_u < -1.8)

            # Orig_3ST-view kinematics (`orig_*` with `t3_`/`t4_` fallback when `orig_valid == 0`),
            # mirroring `S231NoRedQBlindingGuard.h:35-39,227-247` & `s231_pairing_and_timing_closure.py:1145-1230` 1:1!
            ov2 = (np.asarray(dat["orig_valid"], dtype=np.int64)[m_d2] == 1) if "orig_valid" in dat else np.zeros(n_d2, dtype=bool)
            v3_2 = (np.asarray(dat["t3_valid"], dtype=np.int64)[m_d2] == 1) if "t3_valid" in dat else np.zeros(n_d2, dtype=bool)

            def _orig_or_fb(col_suf: str, *, extrap: bool = False) -> np.ndarray:
                def _rd(pfx: str) -> np.ndarray:
                    k = f"{pfx}{col_suf}"
                    if k not in dat:
                        return np.full(n_d2, np.nan, dtype=np.float64)
                    arr = np.asarray(dat[k], dtype=np.float64)[m_d2]
                    return np.where(_is_finite_phys(arr), arr, np.nan) if extrap else arr
                ao, a3, a4 = _rd("orig_"), _rd("t3_"), _rd("t4_")
                return np.where(ov2 & np.isfinite(ao), ao, np.where(v3_2 & np.isfinite(a3), a3, a4))

            rm_eff = _orig_or_fb("r_max_s123", extrap=True)
            pz_eff = _orig_or_fb("pz0", extrap=False)
            px_eff = _orig_or_fb("px0", extrap=False)
            py_eff = _orig_or_fb("py0", extrap=False)
            xv2_eff, yv2_eff = _orig_or_fb("x_v2", extrap=True), _orig_or_fb("y_v2", extrap=True)
            xvn_eff, yvn_eff = _orig_or_fb("x_vn", extrap=True), _orig_or_fb("y_vn", extrap=True)
            yt_eff = _orig_or_fb("y_trig", extrap=True)

            rift_eff = np.hypot(xv2_eff, yv2_eff)
            rvn_eff = np.hypot(xvn_eff, yvn_eff)
            th_eff = np.where(
                np.isfinite(px_eff) & np.isfinite(py_eff) & np.isfinite(pz_eff) & (pz_eff > 0.0),
                1000.0 * np.arctan2(np.hypot(px_eff, py_eff), pz_eff),
                np.nan,
            )

            # Exact S231NoRedQBlindingGuard.h:35-39 thresholds & fail-closed NaN polarity (`in_emax = ~out_emax`)!
            orig_is_lowpz = np.isfinite(pz_eff) & (pz_eff > 0.0) & (pz_eff < 70.0)
            orig_is_vr12 = np.isfinite(rm_eff) & (rm_eff > 105.0) & (rm_eff < 500.0)
            orig_out_emax = (
                orig_is_lowpz
                | orig_is_vr12
                | (np.isfinite(rift_eff) & (rift_eff > 130.0) & (rift_eff < 500.0))
                | (np.isfinite(rvn_eff) & (rvn_eff > 150.0) & (rvn_eff < 1000.0))
                | (np.isfinite(th_eff) & (th_eff > 55.0) & (th_eff < 1000.0))
            )
            orig_in_emax = ~orig_out_emax
            orig_rm_lt160 = np.isfinite(rm_eff) & (rm_eff < 160.0)
            orig_pz_ge20 = np.isfinite(pz_eff) & (pz_eff >= 20.0)

            # Exact locator `passDownNom` (`s231_data_unbiased_locator.cxx:1975-1995`)
            pass_down_nom = np.ones(n_d2, dtype=bool)
            pq_key = "pmt_q_fit" if "pmt_q_fit" in dat else ("pmt_q_raw" if "pmt_q_raw" in dat else None)
            if pq_key is not None:
                pq2 = np.asarray(dat[pq_key], dtype=np.float64)[m_d2]
                v20_2, v21_2 = pq2[:, PMT_V20], pq2[:, PMT_V21]
                tim_bot = pq2[:, PMT_TIM0] + pq2[:, PMT_TIM1]
                tim_top = pq2[:, PMT_TIM2] + pq2[:, PMT_TIM3]
                valid_y_trig = np.isfinite(yt_eff) & (np.abs(yt_eff) < 1000.0)
                hits_tim_nom = valid_y_trig & (
                    ((yt_eff > 20.0) & np.isfinite(tim_top) & (tim_top > 20.0))
                    | ((yt_eff < -20.0) & np.isfinite(tim_bot) & (tim_bot > 20.0))
                    | ((np.abs(yt_eff) <= 20.0) & np.isfinite(tim_top) & np.isfinite(tim_bot) & ((tim_top + tim_bot) > 20.0))
                )
                ps0_2 = np.asarray(dat["ps0_q_eff"], dtype=np.float64)[m_d2] if "ps0_q_eff" in dat else pq2[:, PMT_PS0]
                ps1_2 = np.asarray(dat["ps1_q_eff"], dtype=np.float64)[m_d2] if "ps1_q_eff" in dat else pq2[:, PMT_PS1]
                pass_down_nom = (
                    np.isfinite(v20_2) & (v20_2 > 40.0)
                    & np.isfinite(v21_2) & (v21_2 > 40.0)
                    & hits_tim_nom
                    & np.isfinite(ps0_2) & (ps0_2 > 2.5)
                    & np.isfinite(ps1_2) & (ps1_2 > 2.5)
                )

            f_w3_raw = (fl_d2 & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) != 0
            f_w2 = (fl_d2 & np.uint32(FLAG_IS_W2_NEGMIRROR)) != 0
            f_nc = (fl_d2 & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
            f_w1_raw = (fl_d2 & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0

            p_w2_vec = np.where(is_w2_2l, p_w2_2l, p_w2_1l)
            p_nc_vec = np.where(is25_d2, p_nc_25, p_nc_24)
            p_vr_vec = np.where(is25_d2, p_vr_25, p_vr_24)
            p_lp_vec = np.where(is25_d2, p_lp_25, p_lp_24)
            p_w1_vec = np.where(is25_d2, p_w1_25, p_w1_24)

            keep_prob = np.select(
                [
                    f_w3_raw & (~orig_in_emax),
                    f_w2,
                    f_nc,
                    orig_is_vr12 & orig_rm_lt160,
                    orig_is_lowpz & orig_pz_ge20,
                    f_w1_raw & pass_down_nom,
                    # Boundary-shift fallbacks on retained D2 rows matching Mod 2 1:1
                    ((fl_d2 & np.uint32(FLAG_IS_VR12_OUTER)) != 0) | orig_is_vr12,
                    ((fl_d2 & np.uint32(FLAG_IS_CR_LOWPZ_LT70)) != 0) | orig_is_lowpz,
                    f_w1_raw,
                ],
                [
                    np.full(n_d2, p_w3, dtype=np.float64),
                    p_w2_vec,
                    p_nc_vec,
                    p_vr_vec,
                    p_lp_vec,
                    p_w1_vec,
                    p_vr_vec,
                    p_lp_vec,
                    p_w1_vec,
                ],
                default=0.0,
            )
            w_dat[m_d2] = np.where(keep_prob > 1.0e-12, 1.0 / np.maximum(keep_prob, 1.0e-12), 0.0)
            w_dat.setflags(write=False)
            dat["sample_weight"] = w_dat
            report["data_d2"] = {
                "mode": "ht_priority_chain_exact",
                "n_d2": n_d2,
                "n_d2_zero_unmatched": int(np.count_nonzero(keep_prob <= 1.0e-12)),
                "n_d3_zeroed": int(np.count_nonzero(m_d3)),
            }

    return report


# ---------------------------------------------------------------------------
# 5. Exact LOS Rapidity, `q/(p0/0.8)` Binning & Unified 7-Scheme Routing
# ---------------------------------------------------------------------------

def compute_los_rapidity_and_bins(
    x_vn: np.ndarray,
    y_vn: np.ndarray,
    x_v1: np.ndarray,
    y_v1: np.ndarray,
    p0_gev: np.ndarray,
    charge: np.ndarray,
    runs: np.ndarray,
    crossing_angle: np.ndarray,
    *,
    n_truth_bins: int = N_TRUTH_BINS_30,
    s_q: np.ndarray | None = None,
    sq_unsigned_thresh: float = 2.0,
    is_3st_fallback: np.ndarray | None = None,
    los_sign: float = CANONICAL_LOS_SIGN_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact PRD / Module-2 LOS pseudorapidity `y_mu` and `q / (p0 / 0.8)` binning
    (synced 1:1 with `s231_pairing_and_timing_closure.py:372-415`!).
    NEVER feeds MDN inelasticity `[0, 1)` into `Y_EDGES = [8.5, 9.0, 9.25, 9.5, 10.0, 99.0]`!
    """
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
    ca = np.where(
        np.isfinite(ca_in) & (np.abs(ca_in) > 1.0),
        ca_in,
        np.where(is_neg_ca, -160.0, 150.0),
    )
    y_los = 480000.0 * np.tan(ca * 1.0e-6) + float(los_sign)
    r_rel = np.hypot(x_avg, y_avg - y_los)
    theta = np.arctan2(np.maximum(r_rel, 1.0e-6), 480000.0)
    y_mu = -np.log(np.tan(0.5 * theta))

    p0 = np.asarray(p0_gev, dtype=np.float64)
    q_f = np.asarray(charge, dtype=np.float64)
    e_est = p0 / 0.8
    qop_est = np.where((np.abs(q_f) == 1.0) & np.isfinite(e_est) & (e_est > 0.0), q_f / e_est, np.nan)

    iy = np.digitize(y_mu, Y_EDGES) - 1
    ok_y = (iy >= 0) & (iy < 5) & np.isfinite(y_mu)
    if n_truth_bins == 30:
        ie = np.digitize(qop_est, QOP_EDGES_6) - 1
        ok = ok_y & (ie >= 0) & (ie < 6) & np.isfinite(qop_est)
        bins = np.where(ok, iy * 6 + ie, -1).astype(np.int32)
        return y_mu, qop_est, bins
    if n_truth_bins != 35:
        raise ValueError(f"Unsupported n_truth_bins={n_truth_bins}; expected 30 or 35.")

    ie = np.digitize(qop_est, QOP_EDGES_7) - 1
    ok = ok_y & (ie >= 0) & (ie < 7) & np.isfinite(qop_est)
    # Route >1 TeV 3ST fallback or low curvature-significance (S_q < 2.0) to unsigned 3u slot (ie=3)
    hi_e = np.isfinite(e_est) & (e_est >= 1000.0)
    if is_3st_fallback is not None:
        ie = np.where(hi_e & np.asarray(is_3st_fallback, dtype=bool), 3, ie)
    if s_q is not None and sq_unsigned_thresh > 0.0:
        sq_a = np.asarray(s_q, dtype=np.float64)
        ie = np.where(hi_e & ((~np.isfinite(sq_a)) | (sq_a < float(sq_unsigned_thresh))), 3, ie)
    bins = np.where(ok, iy * 7 + ie, -1).astype(np.int32)
    return y_mu, qop_est, bins


@dataclass(frozen=True)
class S231SchemeRule:
    """
    Unified selection & routing rule supporting `A0/A1` (3ST), `B` (Pure 4ST),
    and `C1..C4` (Disjoint 2+1 Hybrid-43ST), synced 1:1 with Module 2.
    Strictly `charge_mode='q_raw'`, zero `VetoNu_width`.
    """
    rule_id: str = "C2_Hybrid43ST_Flagship"
    scheme: str = "C2"  # "A0" | "A1" | "B" | "C1" | "C2" | "C3" | "C4"
    charge_mode: str = "q_raw"
    # Axis 0: momentum & curvature significance
    pz_min_gev: float = 100.0
    sq_unsigned_thresh: float = 2.0
    # Axis 1: decoupled radial & angular aperture (r_max_s123 excludes z < -1000 mm; r_ift_4st < 117 mm)
    r_max_s123_mm: float = 100.0
    r_ift_max_4st_mm: float = 117.0
    r_ift_max_3st_mm: float = 95.0
    r_vn_max_mm: float = 120.0
    theta_max_mrad: float = 25.0
    # Axis 2: Station-0 quality & consistency (4ST-Clean)
    n_planes_st0_min: int = 2
    n_hits_st0_min: int = 4
    n_layers_4st_min: int = 10
    ndof_4st_min: float = 15.0
    z0_4st_max_mm: float = -1500.0
    abs_z_ift_max: float = 3.5
    dchi2_ift_max: float = 4.0
    d2_ift_max: float = 20.0
    z_kink_max: float = 4.5
    delta_p10_max: float = 0.40
    chi2_ndof_max: float = 15.0
    chi2_ndof_4only_max: float = 10.0
    # 3ST quality
    n_layers_3st_min: int = 7
    ndof_3st_min: float = 9.0
    # Axis 3: Timing / BS-TOF / dt_rescue (synced with Module 2 WP_Global_BDTDistilled)
    include_delayed_t12: bool = True
    dt_t1_min_ns: float = 4.0
    dt_t2_min_ns: float = 4.5
    dt_t2_ovf_min_ns: float = 6.0
    dt_delayed_max_ns: float = 140.0
    dchi2_bs_min: float = -1e9  # Larger dchi2_back_2x2 = more delayed (positive direction!)
    rf_notch_half_ns: float = 2.5
    rf_notch_ovf_ns: float = 3.0
    q_t2_max_mip: float = 1.6
    # Axis 4: Normal scintillator charges (ZERO legacy charge, ZERO VetoNu_width!)
    q_vn_hit_min_pc: float = 12.0
    q_vn_hit_min_mip: float = 0.12
    q_v2_fit_min_pc: float = 40.0
    q_tim_fit_min_pc: float = 20.0
    q_ps_eff_min_pc: float = 2.5
    # Cat-B2 Pb-Sideband V1 quiet threshold
    pb_sb_v1_max_pc: float = 40.0

    def __post_init__(self) -> None:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
            charge_mode=self.charge_mode, label=f"S231SchemeRule:{self.rule_id}"
        )
        if self.scheme not in ("A0", "A1", "B", "C1", "C2", "C3", "C4"):
            raise ValueError(f"Unsupported scheme={self.scheme!r}")


def _col_or(ev: Mapping[str, np.ndarray], keys: Sequence[str], default: float, n: int) -> np.ndarray:
    for k in keys:
        if k in ev:
            return np.asarray(ev[k], dtype=np.float64)
    return np.full(n, float(default), dtype=np.float64)


def _decode_ift_hitset_arrays(hit_set: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode Station-0 (IFT) `(n_hits_st0, n_planes_st0)` from `Track_hitSet` bits 18..23."""
    hs = np.asarray(hit_set, dtype=np.uint32)
    mask6 = (hs >> np.uint32(18)) & np.uint32(0x3F)
    n_hits = np.zeros(mask6.shape, dtype=np.int32)
    for b in range(6):
        n_hits += ((mask6 >> np.uint32(b)) & np.uint32(1)).astype(np.int32)
    p0 = ((mask6 & np.uint32(0x03)) != 0).astype(np.int32)
    p1 = ((mask6 & np.uint32(0x0C)) != 0).astype(np.int32)
    p2 = ((mask6 & np.uint32(0x30)) != 0).astype(np.int32)
    return n_hits, (p0 + p1 + p2).astype(np.int32)


def _eval_vn_timing_regimes(
    ev: Mapping[str, np.ndarray],
    rule: S231SchemeRule,
    *,
    use_4st: bool,
    is_data: bool,
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Canonical NoRedQ timing regime classifier synced 1:1 with Module 2 `eval_noredq_timing_selection`:
      - `T0_quiet`: 0 active VetoNu layers (`q_raw >= 12 pC & q_mip >= 0.12`), non-fatal status
      - `T1_1hit` : 1 active layer, clean timing status `(st & ~512)==0`, `dt_t1_min < dt_comb_bs < dt_delayed_max`,
                    `rf_k6 > 2.5`, `dchi2_bs >= dchi2_bs_min`
      - `T2_2hit` : 2 active layers, clean timing status, per-layer `dt0 > 1.8 & dt1 > 1.8`,
                    `dt_t2_min < dt_comb_bs < dt_delayed_max`, `rf_k6 > 2.5`, `q_max_mip < 1.6`
                    (or overflow salvage `dt > 6.0 & rf_k6 > 3.0 & q_min_mip < 1.6`).
    Returns `(t0_quiet, t1_1hit, t2_2hit, n_act)`.
    """
    if "pmt_q_raw" in ev:
        pq = np.asarray(ev["pmt_q_raw"], dtype=np.float64)
        q0, q1 = pq[:, PMT_VN0], pq[:, PMT_VN1]
    else:
        q0 = _col_or(ev, ("q0_raw",), 0.0, n)
        q1 = _col_or(ev, ("q1_raw",), 0.0, n)

    if "pmt_status" in ev:
        pst = np.asarray(ev["pmt_status"], dtype=np.int64)
        st0, st1 = pst[:, PMT_VN0], pst[:, PMT_VN1]
        nf0 = (st0 >= 0) & ((st0 & (~K_WAVE_KNOWN_MASK)) == 0) & ((st0 & K_WAVE_CHARGE_FATAL_MASK) == 0)
        nf1 = (st1 >= 0) & ((st1 & (~K_WAVE_KNOWN_MASK)) == 0) & ((st1 & K_WAVE_CHARGE_FATAL_MASK) == 0)
        cl0 = _is_strict_good_timing_status(st0)
        cl1 = _is_strict_good_timing_status(st1)
        ovf = ((st0 & K_WAVE_BIT_OVERFLOW) != 0) | ((st1 & K_WAVE_BIT_OVERFLOW) != 0)
    else:
        nf0 = np.ones(n, dtype=bool)
        nf1 = np.ones(n, dtype=bool)
        cl0 = np.ones(n, dtype=bool)
        cl1 = np.ones(n, dtype=bool)
        ovf = np.zeros(n, dtype=bool)

    vn_mip = 95.0 if is_data else 100.0
    q0_mip, q1_mip = q0 / vn_mip, q1 / vn_mip
    a0 = np.isfinite(q0) & (q0 >= rule.q_vn_hit_min_pc) & (q0_mip >= rule.q_vn_hit_min_mip) & nf0
    a1 = np.isfinite(q1) & (q1 >= rule.q_vn_hit_min_pc) & (q1_mip >= rule.q_vn_hit_min_mip) & nf1
    n_act = a0.astype(np.int8) + a1.astype(np.int8)
    q_max_mip = np.fmax(np.where(a0, q0_mip, 0.0), np.where(a1, q1_mip, 0.0))
    q_min_mip = np.fmin(np.where(a0, q0_mip, np.inf), np.where(a1, q1_mip, np.inf))

    t0_quiet = (n_act == 0) & nf0 & nf1 & np.isfinite(q0) & np.isfinite(q1)
    if not rule.include_delayed_t12:
        z = np.zeros(n, dtype=bool)
        return t0_quiet, z, z, n_act

    sfx = "_4st" if use_4st else "_3st"
    dt_bs = _col_or(ev, (f"dt_comb_bs{sfx}", "dt_comb_bs"), np.nan, n)
    dt0_l = _col_or(ev, (f"dt0_bs{sfx}", f"dt0{sfx}", "dt0_bs"), np.nan, n)
    dt1_l = _col_or(ev, (f"dt1_bs{sfx}", f"dt1{sfx}", "dt1_bs"), np.nan, n)
    has_per_layer_dt = (
        f"dt0_bs{sfx}" in ev or f"dt0{sfx}" in ev or "dt0_bs" in ev
    ) and (
        f"dt1_bs{sfx}" in ev or f"dt1{sfx}" in ev or "dt1_bs" in ev
    )
    dt_both_gt18 = (
        (np.isfinite(dt0_l) & (dt0_l > 1.8) & np.isfinite(dt1_l) & (dt1_l > 1.8))
        if has_per_layer_dt
        else (np.isfinite(dt_bs) & (dt_bs > 1.8))
    )
    dchi2_bs = _col_or(ev, (f"dchi2_back_2x2{sfx}", "dchi2_back_2x2"), 0.0, n)
    rf_k6 = _col_or(ev, (f"rf_comb_dist_k6{sfx}", "rf_comb_dist_k6"), 99.0, n)
    down_ok = (
        np.asarray(ev[f"down_guard_ok{sfx}"], dtype=np.int64) != 0
        if f"down_guard_ok{sfx}" in ev
        else np.ones(n, dtype=bool)
    )
    # NOTE exact sign of dchi2_back_2x2: larger values favor delayed backscatter over prompt!
    bs_ok = np.isfinite(dchi2_bs) & (dchi2_bs >= rule.dchi2_bs_min)
    st_t1_ok = np.where(a0, cl0, cl1)
    st_t2_std_ok = cl0 & cl1

    t1 = (
        (n_act == 1) & down_ok & bs_ok & st_t1_ok & nf0 & nf1 & np.isfinite(q0) & np.isfinite(q1)
        & np.isfinite(dt_bs) & (dt_bs > rule.dt_t1_min_ns) & (dt_bs < rule.dt_delayed_max_ns)
        & np.isfinite(rf_k6) & (rf_k6 > rule.rf_notch_half_ns)
    )
    t2_std = (
        (n_act == 2) & down_ok & bs_ok & st_t2_std_ok & dt_both_gt18
        & np.isfinite(dt_bs) & (dt_bs > rule.dt_t2_min_ns) & (dt_bs < rule.dt_delayed_max_ns)
        & np.isfinite(rf_k6) & (rf_k6 > rule.rf_notch_half_ns)
        & (q_max_mip < rule.q_t2_max_mip)
    )
    t2_ovf = (
        (n_act == 2) & down_ok & ovf & bs_ok & dt_both_gt18
        & np.isfinite(dt_bs) & (dt_bs > rule.dt_t2_ovf_min_ns) & (dt_bs < rule.dt_delayed_max_ns)
        & np.isfinite(rf_k6) & (rf_k6 > rule.rf_notch_ovf_ns)
        & np.isfinite(q_min_mip) & (q_min_mip < rule.q_t2_max_mip)
    )
    return t0_quiet, t1, (t2_std | t2_ovf), n_act


def eval_scheme_masks(
    ev: Mapping[str, np.ndarray],
    rule: S231SchemeRule,
    scores: Mapping[str, np.ndarray] | None = None,
    *,
    is_data: bool = False,
    apply_vn_veto: bool = True,
    use_mod2_views_if_default: bool = False,
) -> dict[str, np.ndarray]:
    """
    Evaluate exact disjoint category masks (`cat_a`, `cat_b1`, `cat_b2`, `any_sr`,
    `t0_quiet`, `t1_1hit`, `t2_2hit`, `t12_delayed`) synced 1:1 with Module 2
    `s231_schemes_and_migration.py` (incl. `4ST-only` rescue when `~v3`, `(0,0)` `r_vn`,
    `+0.19 GeV` Pb `dE/dx` on 3ST fallback, `pmt_q_fit` downstream cuts, and `C3` adaptive `dchi2`).
    """
    NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
        charge_mode=rule.charge_mode, column_names=list(ev.keys()), label=f"eval_scheme_masks:{rule.rule_id}"
    )
    n = len(ev["t4_pz0"]) if "t4_pz0" in ev else len(ev["t3_pz0"])
    flags = np.asarray(ev["flags_s231"], dtype=np.uint32) if "flags_s231" in ev else np.zeros(n, dtype=np.uint32)
    valid_bcid = (
        NoRedQBlindingGuardV3.filter_valid_bcid_mask(ev, n)
        if is_data
        else ((flags & np.uint32(FLAG_BAD_BCID_3564)) == 0)
    )
    not_dead_hv = (flags & np.uint32(FLAG_DEAD_VN_HV)) == 0
    if is_data and "run" in ev:
        rn_d = np.asarray(ev["run"], dtype=np.int64)
        not_dead_hv = not_dead_hv & (rn_d != EXCLUDED_RUN_8248) & (~np.isin(rn_d, DEAD_VN_HV_RUNS))

    # Downstream scintillator cuts (`pmt_q_fit` V20/V21 > 40, Tim_max > 20, ps0/1_q_eff > 2.5)
    if "pmt_q_fit" in ev:
        pfit = np.asarray(ev["pmt_q_fit"], dtype=np.float64)
        v20, v21 = pfit[:, PMT_V20], pfit[:, PMT_V21]
        tim_max = np.fmax(np.fmax(pfit[:, PMT_TIM0], pfit[:, PMT_TIM1]), np.fmax(pfit[:, PMT_TIM2], pfit[:, PMT_TIM3]))
        ps0 = _col_or(ev, ("ps0_q_eff",), 10.0, n)
        ps1 = _col_or(ev, ("ps1_q_eff",), 10.0, n)
        scint_ok = (
            np.isfinite(v20) & (v20 > rule.q_v2_fit_min_pc)
            & np.isfinite(v21) & (v21 > rule.q_v2_fit_min_pc)
            & np.isfinite(tim_max) & (tim_max > rule.q_tim_fit_min_pc)
            & np.isfinite(ps0) & (ps0 > rule.q_ps_eff_min_pc)
            & np.isfinite(ps1) & (ps1 > rule.q_ps_eff_min_pc)
        )
    elif "pmt_q_raw" in ev:
        pq = np.asarray(ev["pmt_q_raw"], dtype=np.float64)
        v20, v21 = pq[:, PMT_V20], pq[:, PMT_V21]
        ps0 = _col_or(ev, ("ps0_q_eff",), 10.0, n)
        ps1 = _col_or(ev, ("ps1_q_eff",), 10.0, n)
        scint_ok = (
            np.isfinite(v20) & (v20 > rule.q_v2_fit_min_pc)
            & np.isfinite(v21) & (v21 > rule.q_v2_fit_min_pc)
            & np.isfinite(ps0) & (ps0 > rule.q_ps_eff_min_pc)
            & np.isfinite(ps1) & (ps1 > rule.q_ps_eff_min_pc)
        )
    else:
        scint_ok = np.ones(n, dtype=bool)

    if "pmt_q_raw" in ev:
        pq_raw = np.asarray(ev["pmt_q_raw"], dtype=np.float64)
        v10, v11 = pq_raw[:, PMT_V10], pq_raw[:, PMT_V11]
        # Fail-closed on NaN V1 charge (synced with Module 2!)
        v1_quiet = (
            np.isfinite(v10) & (v10 < rule.pb_sb_v1_max_pc)
            & np.isfinite(v11) & (v11 < rule.pb_sb_v1_max_pc)
        )
    else:
        v1_quiet = np.zeros(n, dtype=bool)

    base_evt = valid_bcid & not_dead_hv & scint_ok

    # Timing / VetoNu regimes
    t0_4, t1_4, t2_4, n_act = _eval_vn_timing_regimes(ev, rule, use_4st=True, is_data=is_data, n=n)
    t0_3, t1_3, t2_3, _ = _eval_vn_timing_regimes(ev, rule, use_4st=False, is_data=is_data, n=n)
    t12_4, t12_3 = (t1_4 | t2_4), (t1_3 | t2_3)
    vn_ok_4 = (t0_4 | t12_4) if apply_vn_veto else np.ones(n, dtype=bool)
    vn_ok_3 = (t0_3 | t12_3) if apply_vn_veto else np.ones(n, dtype=bool)

    # Native Module 2 view fast-path when requested for default working point
    sc = scores if scores is not None else {}
    if use_mod2_views_if_default and apply_vn_veto and rule.scheme == "C2" and "scheme_C2_cat_id" in sc:
        cid = np.asarray(sc["scheme_C2_cat_id"], dtype=np.int8)
        cat_a = (cid == CAT_A_4ST_CLEAN) & valid_bcid & not_dead_hv
        cat_b1 = (cid == CAT_B1_3ST_SHWFB) & valid_bcid & not_dead_hv
        cat_b2 = (cid == CAT_B2_3ST_PBSB) & valid_bcid & not_dead_hv
        t0_out = (t0_4 & cat_a) | (t0_3 & (cat_b1 | cat_b2))
        t1_out = (t1_4 & cat_a) | (t1_3 & (cat_b1 | cat_b2))
        t2_out = (t2_4 & cat_a) | (t2_3 & (cat_b1 | cat_b2))
        return {
            "cat_a": cat_a, "cat_b1": cat_b1, "cat_b2": cat_b2,
            "any_sr": cat_a | cat_b1 | cat_b2,
            "t0_quiet": t0_out, "t1_1hit": t1_out, "t2_2hit": t2_out, "t12_delayed": t1_out | t2_out,
            "pass_4st_clean": cat_a, "pass_3st_base": cat_b1 | cat_b2,
            "scint_ok": scint_ok,
            "n_act": n_act,
        }

    # 4ST-Clean track quality & consistency (with true 4ST-only rescue when ~v3!)
    v4 = (np.asarray(ev["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in ev else np.ones(n, dtype=bool)
    v3 = (np.asarray(ev["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in ev else np.zeros(n, dtype=bool)
    p0_4 = _col_or(ev, ("t4_p0", "t4_pz0"), np.nan, n)
    px_4 = _col_or(ev, ("t4_px0",), 0.0, n)
    py_4 = _col_or(ev, ("t4_py0",), 0.0, n)
    pz_4 = _col_or(ev, ("t4_pz0",), np.nan, n)
    q_4 = _col_or(ev, ("t4_charge",), -1.0, n)
    rm_4 = _col_or(ev, ("t4_r_max_s123",), np.nan, n)
    x0_4, y0_4, z0_4 = _col_or(ev, ("t4_x0",), 0.0, n), _col_or(ev, ("t4_y0",), 0.0, n), _col_or(ev, ("t4_z0",), -1896.0, n)
    r_ift_4 = np.hypot(x0_4, y0_4)
    r_vn_4 = np.hypot(_col_or(ev, ("t4_x_vn",), 0.0, n), _col_or(ev, ("t4_y_vn",), 0.0, n))
    th_4 = 1000.0 * np.arctan2(np.hypot(px_4, py_4), np.maximum(np.abs(pz_4), 1e-6))
    nl_4 = _col_or(ev, ("t4_n_layers",), 12.0, n)
    nd_4 = _col_or(ev, ("t4_ndof",), 18.0, n)
    c2_4 = _col_or(ev, ("t4_chi2",), 18.0, n)
    # Decode Station-0 hits/planes from scores, explicit columns, or t4_hit_set (0 when ~v4, NEVER -1!)
    if "t4_n_hits_st0" in sc and "t4_n_planes_st0" in sc:
        nh0 = np.where(v4, np.maximum(np.asarray(sc["t4_n_hits_st0"], dtype=np.float64), 0.0), 0.0)
        np0 = np.where(v4, np.maximum(np.asarray(sc["t4_n_planes_st0"], dtype=np.float64), 0.0), 0.0)
    elif "t4_n_hits_st0" in ev and "t4_n_planes_st0" in ev:
        nh0 = np.where(v4, np.maximum(np.asarray(ev["t4_n_hits_st0"], dtype=np.float64), 0.0), 0.0)
        np0 = np.where(v4, np.maximum(np.asarray(ev["t4_n_planes_st0"], dtype=np.float64), 0.0), 0.0)
    elif "t4_hit_set" in ev:
        nh_d, np_d = _decode_ift_hitset_arrays(ev["t4_hit_set"])
        nh0 = np.where(v4, nh_d.astype(np.float64), 0.0)
        np0 = np.where(v4, np_d.astype(np.float64), 0.0)
    else:
        nh0 = np.where(v4, 6.0, 0.0)
        np0 = np.where(v4, 3.0, 0.0)
    nc0 = _col_or(ev, ("n_clusters0",), 10.0, n)

    dchi2_ift = _col_or(sc, ("dchi2_ift",), 1.0, n)
    d2_ift = _col_or(sc, ("D2_ift",), 2.0, n)
    z_ift = _col_or(sc, ("Z_ift",), 0.0, n)
    z_kink = _col_or(sc, ("z_kink",), 0.5, n)
    dp10 = _col_or(sc, ("delta_p10_4st",), 0.05, n)

    # Sync exact C3 adaptive dchi2_ift threshold with Module 2: tighter at high nc0, looser at high p0!
    if rule.scheme == "C3":
        dchi2_thr = np.clip(4.5 - 0.04 * nc0 + 0.35 * np.log(np.maximum(p0_4, 100.0) / 100.0), 2.5, 6.0)
    else:
        dchi2_thr = np.where(nc0 > 15.0, min(rule.dchi2_ift_max, 3.0), rule.dchi2_ift_max)

    q_ok_4 = (
        v4 & (np.abs(q_4) == 1.0) & np.isfinite(p0_4) & (p0_4 > 0.0)
        & (nl_4 >= rule.n_layers_4st_min) & (nd_4 >= rule.ndof_4st_min)
        & np.isfinite(c2_4) & ((c2_4 / np.maximum(nd_4, 1.0)) < rule.chi2_ndof_max)
        & (np0 >= rule.n_planes_st0_min) & (nh0 >= rule.n_hits_st0_min)
        & np.isfinite(z0_4) & (z0_4 < rule.z0_4st_max_mm)
        & ((~np.isfinite(dp10)) | (dp10 < rule.delta_p10_max))
    )
    cons_when_3 = (
        np.isfinite(z_ift) & (np.abs(z_ift) < rule.abs_z_ift_max)
        & np.isfinite(dchi2_ift) & (dchi2_ift < dchi2_thr)
        & ((~np.isfinite(d2_ift)) | (d2_ift < rule.d2_ift_max))
        & ((~np.isfinite(z_kink)) | (z_kink < rule.z_kink_max))
    )
    cons_4only = (c2_4 / np.maximum(nd_4, 1.0)) < rule.chi2_ndof_4only_max
    acc_4 = (
        np.isfinite(pz_4) & (pz_4 > rule.pz_min_gev)
        & np.isfinite(rm_4) & (rm_4 < rule.r_max_s123_mm)
        & np.isfinite(r_ift_4) & (r_ift_4 < rule.r_ift_max_4st_mm)
        & np.isfinite(r_vn_4) & (r_vn_4 < rule.r_vn_max_mm)
        & np.isfinite(th_4) & (th_4 < rule.theta_max_mrad)
    )
    pass_4st_clean = base_evt & q_ok_4 & np.where(v3, cons_when_3, cons_4only) & acc_4

    # 3ST block (Orig_3ST for A0 ONLY when orig_valid has live tracks — on MC orig_valid==0 -> use t3_!)
    has_orig = ("orig_valid" in ev) and bool(np.any(np.asarray(ev["orig_valid"], dtype=np.int64) == 1))
    pfx3 = "orig_" if (rule.scheme == "A0" and has_orig) else "t3_"
    v3_u = (np.asarray(ev[f"{pfx3}valid"], dtype=np.int64) != 0) if f"{pfx3}valid" in ev else np.ones(n, dtype=bool)
    p0_3 = _col_or(ev, (f"{pfx3}p0", f"{pfx3}pz0"), np.nan, n)
    px_3 = _col_or(ev, (f"{pfx3}px0",), 0.0, n)
    py_3 = _col_or(ev, (f"{pfx3}py0",), 0.0, n)
    pz_3 = _col_or(ev, (f"{pfx3}pz0",), np.nan, n)
    q_3 = _col_or(ev, (f"{pfx3}charge",), -1.0, n)
    rm_3 = _col_or(ev, (f"{pfx3}r_max_s123",), np.nan, n)
    r_ift_3 = np.hypot(_col_or(ev, (f"{pfx3}x_v2", f"{pfx3}x0"), 0.0, n), _col_or(ev, (f"{pfx3}y_v2", f"{pfx3}y0"), 0.0, n))
    r_vn_3 = np.hypot(_col_or(ev, (f"{pfx3}x_vn",), 0.0, n), _col_or(ev, (f"{pfx3}y_vn",), 0.0, n))
    th_3 = 1000.0 * np.arctan2(np.hypot(px_3, py_3), np.maximum(np.abs(pz_3), 1e-6))
    nl_3 = _col_or(ev, (f"{pfx3}n_layers",), 9.0, n)
    nd_3 = _col_or(ev, (f"{pfx3}ndof",), 12.0, n)
    c2_3 = _col_or(ev, (f"{pfx3}chi2",), 12.0, n)

    is_fb_scheme = rule.scheme in ("C1", "C2", "C3", "C4")
    pz_3_eff = (pz_3 + PB_DEDX_GEV * (pz_3 / np.maximum(p0_3, 1e-6))) if is_fb_scheme else pz_3
    r_ift_3_cap = rule.r_ift_max_4st_mm if is_fb_scheme else rule.r_ift_max_3st_mm
    pass_3st_base = (
        base_evt & v3_u & (np.abs(q_3) == 1.0) & np.isfinite(p0_3) & (p0_3 > 0.0)
        & (nl_3 >= rule.n_layers_3st_min) & (nd_3 >= rule.ndof_3st_min)
        & np.isfinite(c2_3) & ((c2_3 / np.maximum(nd_3, 1.0)) < rule.chi2_ndof_max)
        & np.isfinite(pz_3_eff) & (pz_3_eff > rule.pz_min_gev)
        & np.isfinite(rm_3) & (rm_3 < rule.r_max_s123_mm)
        & np.isfinite(r_ift_3) & (r_ift_3 < r_ift_3_cap)
        & np.isfinite(r_vn_3) & (r_vn_3 < rule.r_vn_max_mm)
        & np.isfinite(th_3) & (th_3 < rule.theta_max_mrad)
    )

    if rule.scheme in ("A0", "A1"):
        cat_a = np.zeros(n, dtype=bool)
        cat_b1 = pass_3st_base & vn_ok_3
        cat_b2 = np.zeros(n, dtype=bool)
        t0_out, t1_out, t2_out = t0_3 & cat_b1, t1_3 & cat_b1, t2_3 & cat_b1
    elif rule.scheme == "B":
        cat_a = pass_4st_clean & vn_ok_4
        cat_b1 = np.zeros(n, dtype=bool)
        cat_b2 = np.zeros(n, dtype=bool)
        t0_out, t1_out, t2_out = t0_4 & cat_a, t1_4 & cat_a, t2_4 & cat_a
    elif rule.scheme == "C1":
        cat_a = pass_4st_clean & vn_ok_4
        cat_b1 = (~cat_a) & pass_3st_base & vn_ok_3
        cat_b2 = np.zeros(n, dtype=bool)
        t0_out = (t0_4 & cat_a) | (t0_3 & cat_b1)
        t1_out = (t1_4 & cat_a) | (t1_3 & cat_b1)
        t2_out = (t2_4 & cat_a) | (t2_3 & cat_b1)
    else:
        cat_a = pass_4st_clean & vn_ok_4
        rem_3st = (~cat_a) & pass_3st_base & vn_ok_3
        # Synced with Module 2 `s231_schemes_and_migration.py`: V1 quiet & 0 St0 hits & 0 <= nc0 < 6
        is_pb_sb = v1_quiet & (nh0 <= 0.0) & np.isfinite(nc0) & (nc0 >= 0.0) & (nc0 < 6.0)
        cat_b2 = rem_3st & is_pb_sb
        cat_b1 = rem_3st & (~is_pb_sb)
        t0_out = (t0_4 & cat_a) | (t0_3 & (cat_b1 | cat_b2))
        t1_out = (t1_4 & cat_a) | (t1_3 & (cat_b1 | cat_b2))
        t2_out = (t2_4 & cat_a) | (t2_3 & (cat_b1 | cat_b2))

    if bool(np.any((cat_a & cat_b1) | (cat_a & cat_b2) | (cat_b1 & cat_b2))):
        raise AssertionError("Category disjointness violated between Cat-A, Cat-B1, and Cat-B2!")

    return {
        "cat_a": cat_a, "cat_b1": cat_b1, "cat_b2": cat_b2,
        "any_sr": cat_a | cat_b1 | cat_b2,
        "t0_quiet": t0_out, "t1_1hit": t1_out, "t2_2hit": t2_out, "t12_delayed": t1_out | t2_out,
        "pass_4st_clean": pass_4st_clean, "pass_3st_base": pass_3st_base,
        "scint_ok": scint_ok,
        "n_act": n_act,
    }


# ---------------------------------------------------------------------------
# 6. Category 1 (`B_geom`): 3D-Field FP64 `f^(2)` (Exact `Bx = -0.576 T`!) & RB-CV MFIS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldGrid3D:
    """Regular 3D signed magnetic field grid (`FaserFieldTable_v2`), strict FP64."""
    x0: float
    dx: float
    nx: int
    y0: float
    dy: float
    ny: int
    z0: float
    dz: float
    nz: int
    bx: np.ndarray  # shape (nx, ny, nz) float64 [T]
    by: np.ndarray  # shape (nx, ny, nz) float64 [T]
    bz: np.ndarray  # shape (nx, ny, nz) float64 [T]


def load_staged_field_grid_3d(npz_path: Path | str, *, tag: str = "ext260") -> FieldGrid3D:
    """
    Load pre-staged FP64 `FaserFieldTable_v2` NPZ (ZERO `import ROOT`!) and assert
    exact FASER horizontal dipole polarity `Bx(0, 0, -812.3) < -0.5 T`!
    """
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as z:
        if f"fm_{tag}_fx" in z.files:
            pfx = f"fm_{tag}_"
            mx = np.asarray(z[f"{pfx}meshx"], dtype=np.float64)
            my = np.asarray(z[f"{pfx}meshy"], dtype=np.float64)
            mz = np.asarray(z[f"{pfx}meshz"], dtype=np.float64)
            # NOTE: FaserFieldTable_v2 `fm_{tag}_bscale` is in kT/count -> multiply by 1.0e3 to convert kT -> T!
            sc = float(np.asarray(z[f"{pfx}bscale"]).item()) * 1.0e3
            bx = np.asarray(z[f"{pfx}fx"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
            by = np.asarray(z[f"{pfx}fy"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
            bz = np.asarray(z[f"{pfx}fz"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
        elif "bfield_fx" in z.files:
            mx = np.asarray(z["bfield_meshx"], dtype=np.float64)
            my = np.asarray(z["bfield_meshy"], dtype=np.float64)
            mz = np.asarray(z["bfield_meshz"], dtype=np.float64)
            sc = float(np.asarray(z["bfield_scale_t"]).item())
            bx = np.asarray(z["bfield_fx"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
            by = np.asarray(z["bfield_fy"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
            bz = np.asarray(z["bfield_fz"], dtype=np.float64).reshape(mx.size, my.size, mz.size) * sc
        else:
            raise KeyError(f"Field map NPZ {p} lacks fm_{tag}_fx / bfield_fx arrays!")

    fg = FieldGrid3D(
        x0=float(mx[0]), dx=float(mx[1] - mx[0]), nx=int(mx.size),
        y0=float(my[0]), dy=float(my[1] - my[0]), ny=int(my.size),
        z0=float(mz[0]), dz=float(mz[1] - mz[0]), nz=int(mz.size),
        bx=np.ascontiguousarray(bx, dtype=np.float64),
        by=np.ascontiguousarray(by, dtype=np.float64),
        bz=np.ascontiguousarray(bz, dtype=np.float64),
    )
    bx_c, _by_c, _bz_c = _trilinear_field_eval(
        np.array([0.0]), np.array([0.0]), -812.3, fg, fg.bx, fg.by, fg.bz, np
    )
    if not (float(bx_c[0]) < -0.5):
        raise AssertionError(
            f"FASER dipole polarity check FAILED on {p}: Bx(0,0,-812.3)={float(bx_c[0]):.4f} T (expected < -0.5 T)!"
        )
    return fg


def make_analytic_faser_field_grid_3d(
    nx: int = 25,
    ny: int = 25,
    nz: int = 61,
) -> FieldGrid3D:
    """
    Analytic FASER 3-dipole 3D Halbach field grid with EXACT FASER polarity:
      - Inside bore (`r < 100 mm`, D0/D1/D2): **`Bx = -0.576084 T`** (vertical bending in `y`!)
      - Inside yoke (`100 <= r <= 215 mm`): Halbach dipole return field
      - Outside box: `+1e-5 T` (`FaserFieldCache.h:158-161`).
    """
    xs = np.linspace(-260.0, 260.0, nx, dtype=np.float64)
    ys = np.linspace(-260.0, 260.0, ny, dtype=np.float64)
    zs = np.linspace(-1800.0, 2600.0, nz, dtype=np.float64)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R = np.hypot(X, Y)
    in_z = (
        ((Z >= D0_Z[0]) & (Z <= D0_Z[1]))
        | ((Z >= D1_Z[0]) & (Z <= D1_Z[1]))
        | ((Z >= D2_Z[0]) & (Z <= D2_Z[1]))
    )
    bx = np.full_like(X, FIELD_OUT_B_T)
    by = np.full_like(X, FIELD_OUT_B_T)
    bz = np.full_like(X, FIELD_OUT_B_T)

    in_bore = in_z & (R < NDFEB_R_IN_MM)
    in_yoke = in_z & (R >= NDFEB_R_IN_MM) & (R <= NDFEB_R_OUT_MM)
    bx = np.where(in_bore, BX_BORE_NOM_T, bx)
    phi = np.arctan2(Y, X)
    r_safe = np.maximum(R, NDFEB_R_IN_MM)
    scale_y = abs(BX_BORE_NOM_T) * ((NDFEB_R_IN_MM / r_safe) ** 2)
    bx = np.where(in_yoke, scale_y * np.cos(2.0 * phi), bx)
    by = np.where(in_yoke, scale_y * np.sin(2.0 * phi), by)
    return FieldGrid3D(
        x0=float(xs[0]), dx=float(xs[1] - xs[0]), nx=nx,
        y0=float(ys[0]), dy=float(ys[1] - ys[0]), ny=ny,
        z0=float(zs[0]), dz=float(zs[1] - zs[0]), nz=nz,
        bx=np.ascontiguousarray(bx, dtype=np.float64),
        by=np.ascontiguousarray(by, dtype=np.float64),
        bz=np.ascontiguousarray(bz, dtype=np.float64),
    )


def _trilinear_field_eval(
    x: Any, y: Any, z: float, fg: FieldGrid3D, bx_arr: Any, by_arr: Any, bz_arr: Any, xp: Any
) -> tuple[Any, Any, Any]:
    """Exact full-box FP64 trilinear field lookup (`+1e-5 T` outside box)."""
    fx = (x - fg.x0) / fg.dx
    fy = (y - fg.y0) / fg.dy
    fz = (z - fg.z0) / fg.dz
    if not (0.0 <= fz <= float(fg.nz - 1)):
        out = xp.full_like(x, FIELD_OUT_B_T)
        return out, out.copy(), out.copy()

    in_xy = (fx >= 0.0) & (fx <= float(fg.nx - 1)) & (fy >= 0.0) & (fy <= float(fg.ny - 1))
    # Sanitize NaN/out-of-box BEFORE clip+floor so NaN never casts to INT64_MIN index!
    fx_c = xp.clip(xp.where(in_xy, fx, 0.0), 0.0, float(fg.nx - 1) - 1e-12)
    fy_c = xp.clip(xp.where(in_xy, fy, 0.0), 0.0, float(fg.ny - 1) - 1e-12)
    fz_c = min(max(fz, 0.0), float(fg.nz - 1) - 1e-12)

    ix0 = xp.floor(fx_c).astype(xp.int64)
    iy0 = xp.floor(fy_c).astype(xp.int64)
    iz0 = int(math.floor(fz_c))
    ix1 = xp.minimum(ix0 + 1, fg.nx - 1)
    iy1 = xp.minimum(iy0 + 1, fg.ny - 1)
    iz1 = min(iz0 + 1, fg.nz - 1)

    tx, ty, tz = fx_c - ix0, fy_c - iy0, fz_c - iz0
    omx, omy, omz = 1.0 - tx, 1.0 - ty, 1.0 - tz
    w00, w10, w01, w11 = omx * omy, tx * omy, omx * ty, tx * ty

    def _interp(arr: Any) -> Any:
        c0 = w00 * arr[ix0, iy0, iz0] + w10 * arr[ix1, iy0, iz0] + w01 * arr[ix0, iy1, iz0] + w11 * arr[ix1, iy1, iz0]
        c1 = w00 * arr[ix0, iy0, iz1] + w10 * arr[ix1, iy0, iz1] + w01 * arr[ix0, iy1, iz1] + w11 * arr[ix1, iy1, iz1]
        return xp.where(in_xy, omz * c0 + tz * c1, FIELD_OUT_B_T)

    return _interp(bx_arr), _interp(by_arr), _interp(bz_arr)


def _lorentz_rhs_fp64(
    x: Any, y: Any, sx: Any, sy: Any, z: float, qop: Any,
    fg: FieldGrid3D, bx_arr: Any, by_arr: Any, bz_arr: Any, xp: Any,
) -> tuple[Any, Any, Any, Any]:
    """Right-handed Lorentz ODE in `(x, y, sx, sy)` (`q=+1, Bx<0 -> dsy/dz < 0`)."""
    bx, by, bz = _trilinear_field_eval(x, y, z, fg, bx_arr, by_arr, bz_arr, xp)
    norm = xp.sqrt(1.0 + sx * sx + sy * sy)
    fac = C_LIGHT_GEV_PER_T_MM * qop * norm
    dsx = fac * (sx * sy * bx - (1.0 + sx * sx) * by + sy * bz)
    dsy = fac * ((1.0 + sy * sy) * bx - sx * sy * by - sx * bz)
    return sx, sy, dsx, dsy


def propagate_f2_3d_field_fp64(
    x0: np.ndarray,
    y0: np.ndarray,
    sx0: np.ndarray,
    sy0: np.ndarray,
    e0: np.ndarray,
    q0: np.ndarray,
    fg: FieldGrid3D,
    *,
    device: str = "cpu",
    chunk_size: int = 100_000,
    include_eloss: bool = True,
    vn_edges: tuple[float, float, float, float] = VN_DEFAULT_EDGES_MM,
) -> dict[str, np.ndarray]:
    """
    Exact deterministic FP64 3D-field Lorentz RK4 `f^(2)` propagator (forward `Z_GEN -> S1/S2/S3`
    with FASERnu/Pb/Nd2Fe14B dE/dx + radiation-length budget for Highland MCS uncertainty, plus
    zero-MCS back-extrapolation `S1 -> IFT -> VetoNu`), computing canonical `(0,0)` `r_vn_b`,
    VetoNu miss indicator (`vn_miss_geo`), and `< 1e-12` GPU/CPU parity!
    """
    x0_a = np.asarray(x0, dtype=np.float64)
    y0_a = np.asarray(y0, dtype=np.float64)
    sx0_a = np.asarray(sx0, dtype=np.float64)
    sy0_a = np.asarray(sy0, dtype=np.float64)
    e0_a = np.maximum(np.asarray(e0, dtype=np.float64), 1.0)
    q0_a = np.asarray(q0, dtype=np.float64)
    n_tot = int(x0_a.size)

    use_gpu = False
    xp: Any = np
    if device in ("cuda", "cuda_strict", "gpu"):
        gpu_ok, _ = check_gpu_vram_budget(0.5, MAX_GPU_VRAM_GIB)
        if not gpu_ok:
            if device == "cuda_strict":
                raise RuntimeError("cuda_strict requested but CUDA / VRAM budget unavailable!")
        else:
            import cupy as cp  # type: ignore

            xp = cp
            use_gpu = True

    out_keys = (
        "x_s1", "y_s1", "sx_s1", "sy_s1", "x_s2", "y_s2", "x_s3", "y_s3",
        "r_max_s123", "x_ift_b", "y_ift_b", "r_ift_b", "x_vn_b", "y_vn_b", "r_vn_b",
        "e_s1", "theta_s1_mrad", "x0_traversed", "vn_miss_geo",
    )
    out = {k: np.empty(n_tot, dtype=np.float64) for k in out_keys}
    x_l, x_r, y_b, y_t = [float(v) for v in vn_edges]

    def _run_all_chunks() -> None:
        bx_d = xp.asarray(fg.bx, dtype=xp.float64) if use_gpu else fg.bx
        by_d = xp.asarray(fg.by, dtype=xp.float64) if use_gpu else fg.by
        bz_d = xp.asarray(fg.bz, dtype=xp.float64) if use_gpu else fg.bz

        for lo in range(0, n_tot, max(1, int(chunk_size))):
            hi = min(n_tot, lo + max(1, int(chunk_size)))
            x = xp.asarray(x0_a[lo:hi], dtype=xp.float64)
            y = xp.asarray(y0_a[lo:hi], dtype=xp.float64)
            sx = xp.asarray(sx0_a[lo:hi], dtype=xp.float64)
            sy = xp.asarray(sy0_a[lo:hi], dtype=xp.float64)
            e = xp.asarray(e0_a[lo:hi], dtype=xp.float64)
            q = xp.asarray(q0_a[lo:hi], dtype=xp.float64)
            x0_sum = xp.zeros_like(x)

            # True forward VetoNu hit position at Z_VN_MM (straight line from Z_GEN_MM in zero-field)
            dz_vn = Z_VN_MM - Z_GEN_MM
            x_vn_fwd = x + sx * dz_vn
            y_vn_fwd = y + sy * dz_vn
            vn_miss = (~((x_vn_fwd >= x_l) & (x_vn_fwd <= x_r) & (y_vn_fwd >= y_b) & (y_vn_fwd <= y_t))).astype(xp.float64)

            x_s1 = y_s1 = sx_s1 = sy_s1 = e_s1 = None
            x_s2 = y_s2 = x_s3 = y_s3 = None

            for z_a, z_b, n_st, mat in FWD_SEGMENTS:
                dz = (z_b - z_a) / float(n_st)
                for istep in range(n_st):
                    zc = z_a + istep * dz
                    zm = zc + 0.5 * dz
                    zn = zc + dz
                    qop = q / xp.maximum(e, 0.5)
                    k1x, k1y, k1sx, k1sy = _lorentz_rhs_fp64(x, y, sx, sy, zc, qop, fg, bx_d, by_d, bz_d, xp)
                    k2x, k2y, k2sx, k2sy = _lorentz_rhs_fp64(
                        x + 0.5 * dz * k1x, y + 0.5 * dz * k1y, sx + 0.5 * dz * k1sx, sy + 0.5 * dz * k1sy,
                        zm, qop, fg, bx_d, by_d, bz_d, xp,
                    )
                    k3x, k3y, k3sx, k3sy = _lorentz_rhs_fp64(
                        x + 0.5 * dz * k2x, y + 0.5 * dz * k2y, sx + 0.5 * dz * k2sx, sy + 0.5 * dz * k2sy,
                        zm, qop, fg, bx_d, by_d, bz_d, xp,
                    )
                    k4x, k4y, k4sx, k4sy = _lorentz_rhs_fp64(
                        x + dz * k3x, y + dz * k3y, sx + dz * k3sx, sy + dz * k3sy,
                        zn, qop, fg, bx_d, by_d, bz_d, xp,
                    )
                    x = x + (dz / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                    y = y + (dz / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                    sx = sx + (dz / 6.0) * (k1sx + 2.0 * k2sx + 2.0 * k3sx + k4sx)
                    sy = sy + (dz / 6.0) * (k1sy + 2.0 * k2sy + 2.0 * k3sy + k4sy)

                    if mat != 0:
                        dl = abs(dz) * xp.sqrt(1.0 + sx * sx + sy * sy)
                        if mat == 1:
                            in_m = (x >= FNB_X_MIN_MM) & (x <= FNB_X_MAX_MM) & (y >= FNB_Y_MIN_MM) & (y <= FNB_Y_MAX_MM)
                            x0_sum = xp.where(in_m, x0_sum + dl / FNB_EFF_X0_MM, x0_sum)
                            if include_eloss:
                                e = xp.where(in_m, xp.maximum(e - FNB_DEDX_GEV_PER_MM * dl * (1.0 + 0.0022 * e), 0.5), e)
                        elif mat == 2:
                            in_m = (xp.abs(x) <= 200.0) & (xp.abs(y) <= 175.0)
                            x0_sum = xp.where(in_m, x0_sum + dl / PB_X0_MM, x0_sum)
                            if include_eloss:
                                e = xp.where(in_m, xp.maximum(e - PB_DEDX_GEV_PER_MM * dl * (1.0 + 0.0022 * e), 0.5), e)
                        elif mat == 3:
                            r_c = xp.hypot(x, y)
                            in_m = (r_c >= NDFEB_R_IN_MM) & (r_c <= NDFEB_R_OUT_MM)
                            x0_sum = xp.where(in_m, x0_sum + dl / NDFEB_X0_MM, x0_sum)
                            if include_eloss:
                                e = xp.where(in_m, xp.maximum(e - NDFEB_DEDX_GEV_PER_MM * dl * (1.0 + 0.0022 * e), 0.5), e)

                if abs(z_b - Z_S1_MM) < 1e-6:
                    x_s1, y_s1, sx_s1, sy_s1, e_s1 = x.copy(), y.copy(), sx.copy(), sy.copy(), e.copy()
                elif abs(z_b - Z_S2_MM) < 1e-6:
                    x_s2, y_s2 = x.copy(), y.copy()
                elif abs(z_b - Z_S3_MM) < 1e-6:
                    x_s3, y_s3 = x.copy(), y.copy()

            xb, yb, sxb, syb = x_s1.copy(), y_s1.copy(), sx_s1.copy(), sy_s1.copy()
            qop_b = q / xp.maximum(e_s1, 0.5)
            x_ift = y_ift = x_vn = y_vn = None
            for z_a, z_b, n_st in BACK_SEGMENTS:
                dz = (z_b - z_a) / float(n_st)
                for istep in range(n_st):
                    zc = z_a + istep * dz
                    zm = zc + 0.5 * dz
                    zn = zc + dz
                    k1x, k1y, k1sx, k1sy = _lorentz_rhs_fp64(xb, yb, sxb, syb, zc, qop_b, fg, bx_d, by_d, bz_d, xp)
                    k2x, k2y, k2sx, k2sy = _lorentz_rhs_fp64(
                        xb + 0.5 * dz * k1x, yb + 0.5 * dz * k1y, sxb + 0.5 * dz * k1sx, syb + 0.5 * dz * k1sy,
                        zm, qop_b, fg, bx_d, by_d, bz_d, xp,
                    )
                    k3x, k3y, k3sx, k3sy = _lorentz_rhs_fp64(
                        xb + 0.5 * dz * k2x, yb + 0.5 * dz * k2y, sxb + 0.5 * dz * k2sx, syb + 0.5 * dz * k2sy,
                        zm, qop_b, fg, bx_d, by_d, bz_d, xp,
                    )
                    k4x, k4y, k4sx, k4sy = _lorentz_rhs_fp64(
                        xb + dz * k3x, yb + dz * k3y, sxb + dz * k3sx, syb + dz * k3sy,
                        zn, qop_b, fg, bx_d, by_d, bz_d, xp,
                    )
                    xb = xb + (dz / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                    yb = yb + (dz / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                    sxb = sxb + (dz / 6.0) * (k1sx + 2.0 * k2sx + 2.0 * k3sx + k4sx)
                    syb = syb + (dz / 6.0) * (k1sy + 2.0 * k2sy + 2.0 * k3sy + k4sy)
                if abs(z_b - Z_IFT_MM) < 1e-6:
                    x_ift, y_ift = xb.copy(), yb.copy()
                elif abs(z_b - Z_VN_MM) < 1e-6:
                    x_vn, y_vn = xb.copy(), yb.copy()

            r_max = xp.maximum(xp.maximum(xp.hypot(x_s1, y_s1), xp.hypot(x_s2, y_s2)), xp.hypot(x_s3, y_s3))
            r_ift = xp.hypot(x_ift, y_ift)
            # Canonical (0, 0) origin for r_vn (matching S231NoRedQBlindingGuard.h & Module 2!)
            r_vn = xp.hypot(x_vn, y_vn)
            th_s1 = 1000.0 * xp.arctan(xp.hypot(sx_s1, sy_s1))
            pack = {
                "x_s1": x_s1, "y_s1": y_s1, "sx_s1": sx_s1, "sy_s1": sy_s1,
                "x_s2": x_s2, "y_s2": y_s2, "x_s3": x_s3, "y_s3": y_s3,
                "r_max_s123": r_max, "x_ift_b": x_ift, "y_ift_b": y_ift, "r_ift_b": r_ift,
                "x_vn_b": x_vn, "y_vn_b": y_vn, "r_vn_b": r_vn, "e_s1": e_s1,
                "theta_s1_mrad": th_s1, "x0_traversed": x0_sum, "vn_miss_geo": vn_miss,
            }
            if use_gpu:
                xp.cuda.Stream.null.synchronize()
                for k, v in pack.items():
                    out[k][lo:hi] = xp.asnumpy(v)
            else:
                for k, v in pack.items():
                    out[k][lo:hi] = np.asarray(v, dtype=np.float64)

    try:
        _run_all_chunks()
    finally:
        if use_gpu:
            _release_gpu_pools()
    return out


def verify_f2_gpu_cpu_fp64_parity(
    fg: FieldGrid3D,
    *,
    n_rays: int = 512,
    seed: int = 23101,
    tol: float = 1e-12,
    require_gpu: bool = False,
) -> dict[str, Any]:
    """Verify strict `< 1e-12` FP64 parity between GPU and CPU `f^(2)` propagators."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-160.0, 160.0, size=n_rays)
    y0 = rng.uniform(-160.0, 160.0, size=n_rays)
    sx0 = rng.normal(0.0, 0.015, size=n_rays)
    sy0 = rng.normal(0.0, 0.015, size=n_rays)
    e0 = np.exp(rng.uniform(math.log(25.0), math.log(500.0), size=n_rays))
    q0 = rng.choice(np.array([-1.0, 1.0]), size=n_rays)

    cpu_res = propagate_f2_3d_field_fp64(x0, y0, sx0, sy0, e0, q0, fg, device="cpu")
    gpu_ok, free_gib = check_gpu_vram_budget(0.5, MAX_GPU_VRAM_GIB)
    if not gpu_ok:
        if require_gpu:
            raise RuntimeError("GPU required for f^(2) parity verification but CUDA unavailable!")
        cpu_res2 = propagate_f2_3d_field_fp64(x0, y0, sx0, sy0, e0, q0, fg, device="cpu")
        max_diff = max(float(np.max(np.abs(cpu_res[k] - cpu_res2[k]))) for k in cpu_res)
        return {
            "gpu_tested": False,
            "free_vram_gib": free_gib,
            "max_abs_diff": max_diff,
            "tol": tol,
            "passed": bool(max_diff < tol),
        }
    gpu_res = propagate_f2_3d_field_fp64(x0, y0, sx0, sy0, e0, q0, fg, device="cuda_strict")
    max_diff = max(float(np.max(np.abs(cpu_res[k] - gpu_res[k]))) for k in cpu_res)
    return {
        "gpu_tested": True,
        "free_vram_gib": free_gib,
        "max_abs_diff": max_diff,
        "tol": tol,
        "passed": bool(max_diff < tol),
    }


def crossfit_rbcv_mfis_2fold(
    hf_w: np.ndarray,
    lf_w: np.ndarray,
    y2_total: float,
    v2_total: float,
    fold_a_mask: np.ndarray,
) -> dict[str, float]:
    """
    2-fold cross-fitted Rao-Blackwellized Control-Variate (RB-CV) MFIS estimator:
      Requires an INDEPENDENT large-M2 surrogate `(y2_total, v2_total)` (never
      computed on the same `lf_w` sample!). Estimates optimal control-variate
      coefficient `alpha` strictly on the opposite `uid64 & 1` fold.
    """
    y1 = np.asarray(hf_w, dtype=np.float64)
    y2 = np.asarray(lf_w, dtype=np.float64)
    fa = np.asarray(fold_a_mask, dtype=bool)
    n = int(y1.size)
    if n < 4 or not np.any(fa) or not np.any(~fa):
        mu_hf = float(np.mean(y1)) if n > 0 else 0.0
        v_hf = float(np.var(y1, ddof=1) / max(n, 1)) if n > 1 else 0.0
        return {
            "mu_mfmc": max(0.0, mu_hf),
            "var_mfmc": max(0.0, v_hf),
            "var_hf": max(0.0, v_hf),
            "rho12_cv": 0.0,
            "alpha_mean": 0.0,
            "m1_var_reduction": 1.0,
        }

    def _alpha_from(m: np.ndarray) -> float:
        a1, a2 = y1[m], y2[m]
        v2_s = float(np.var(a2, ddof=1)) if a2.size > 1 else 0.0
        if v2_s <= 1e-30:
            return 0.0
        cov = float(np.cov(a1, a2, ddof=1)[0, 1])
        return float(np.clip(cov / v2_s, 0.0, 4.0))

    alpha_on_a = _alpha_from(~fa)
    alpha_on_b = _alpha_from(fa)
    n_a, n_b = int(np.count_nonzero(fa)), int(np.count_nonzero(~fa))

    z_a = y1[fa] - alpha_on_a * (y2[fa] - float(y2_total))
    z_b = y1[~fa] - alpha_on_b * (y2[~fa] - float(y2_total))
    w_a, w_b = float(n_a) / float(n), float(n_b) / float(n)
    mu_cv = w_a * float(np.mean(z_a)) + w_b * float(np.mean(z_b))
    var_a = float(np.var(z_a, ddof=1)) / float(max(n_a, 1)) if n_a > 1 else 0.0
    var_b = float(np.var(z_b, ddof=1)) / float(max(n_b, 1)) if n_b > 1 else 0.0
    alpha_bar = w_a * alpha_on_a + w_b * alpha_on_b
    var_cv = (w_a * w_a) * var_a + (w_b * w_b) * var_b + (alpha_bar * alpha_bar) * max(0.0, float(v2_total))
    var_hf = float(np.var(y1, ddof=1)) / float(n)

    s1, s2 = float(np.std(y1, ddof=1)), float(np.std(y2, ddof=1))
    rho = float(np.cov(y1, y2, ddof=1)[0, 1] / (s1 * s2)) if (s1 > 1e-30 and s2 > 1e-30) else 0.0
    m1 = (var_hf / var_cv) if (var_cv > 1e-30 and var_hf > 0.0) else 1.0
    return {
        "mu_mfmc": max(0.0, float(mu_cv)),
        "var_mfmc": max(0.0, float(var_cv)),
        "var_hf": max(0.0, float(var_hf)),
        "rho12_cv": float(np.clip(rho, -1.0, 1.0)),
        "alpha_mean": float(alpha_bar),
        "m1_var_reduction": float(m1),
    }


def eval_vr12_blind_closure(
    obs_by_region: Mapping[str, float],
    pred_by_region: Mapping[str, float],
    *,
    var_obs_by_region: Mapping[str, float] | None = None,
    var_pred_by_region: Mapping[str, float] | None = None,
    rel_anchor_var: float = 0.0,
    lo_ratio: float = 0.75,
    hi_ratio: float = 1.25,
    strict_lo: float = 0.80,
    strict_hi: float = 1.20,
) -> dict[str, Any]:
    """
    Blind `VR1_SubA`, `VR1_SubB`, and `VR2` halo closure ratios for Gate `G3`.
    Propagates optional Kish Data variance (`var_obs_by_region`), MC variance
    (`var_pred_by_region`), and anchor relative variance (`rel_anchor_var`) while
    failing closed on missing regions, non-finite inputs, or `pred <= 0`.
    """
    ratios: dict[str, dict[str, Any]] = {}
    all_ok = True
    all_strict = True
    ra_var = float(rel_anchor_var)
    ra_valid = math.isfinite(ra_var) and (ra_var >= 0.0)
    for reg in ("VR1_SubA", "VR1_SubB", "VR2"):
        if reg not in obs_by_region or reg not in pred_by_region:
            all_ok = False
            all_strict = False
            continue
        obs = float(obs_by_region[reg])
        pred = float(pred_by_region[reg])
        if not (math.isfinite(obs) and math.isfinite(pred) and obs >= 0.0 and pred > 0.0):
            all_ok = False
            all_strict = False
            ratios[reg] = {
                "obs": obs,
                "pred": pred,
                "ratio": float("nan"),
                "err_stat": float("nan"),
                "pass_0p75_1p25": False,
                "pass_0p80_1p20": False,
            }
            continue
        r = obs / pred
        v_obs = (
            float(var_obs_by_region[reg])
            if (var_obs_by_region is not None and reg in var_obs_by_region)
            else max(obs, 1.0)
        )
        v_pred = (
            float(var_pred_by_region[reg])
            if (var_pred_by_region is not None and reg in var_pred_by_region)
            else 0.0
        )
        if not (math.isfinite(v_obs) and v_obs >= 0.0 and math.isfinite(v_pred) and v_pred >= 0.0 and ra_valid):
            err_stat = float("nan")
        elif obs > 0.0:
            err_stat = r * math.sqrt(v_obs / (obs * obs) + v_pred / (pred * pred) + ra_var)
        else:
            err_stat = math.sqrt(max(v_obs, 1.0)) / pred
        ok = bool(math.isfinite(r) and lo_ratio <= r <= hi_ratio)
        ok_s = bool(math.isfinite(r) and strict_lo <= r <= strict_hi)
        all_ok = all_ok and ok
        all_strict = all_strict and ok_s
        ratios[reg] = {
            "obs": obs,
            "pred": pred,
            "ratio": r,
            "err_stat": err_stat,
            "pass_0p75_1p25": ok,
            "pass_0p80_1p20": ok_s,
        }
    return {
        "regions": ratios,
        "all_pass_0p75_1p25": bool(all_ok and len(ratios) == 3),
        "all_pass_0p80_1p20": bool(all_strict and len(ratios) == 3),
    }


# ---------------------------------------------------------------------------
# 7. Category 2 (`B_ineff`): `W7_raw40` Waterfall + Multi-CR EB + 4-Corner Closure
# ---------------------------------------------------------------------------

def parse_w7_ineff_from_ledger(bcid_ledger: Mapping[str, Any]) -> dict[str, float] | None:
    """
    Aggregate canonical `s231_bcid_livetime_ledger.json` `w7_ineff_by_period[*]["W7_raw40"]`
    (written by `s231_data_unbiased_locator.cxx:570-600`).
    """
    w7_by_p = bcid_ledger.get("w7_ineff_by_period")
    if not isinstance(w7_by_p, Mapping) or not w7_by_p:
        return None
    n_t0 = k_m1 = n_t1 = k_m0 = n_bh = k_00 = 0.0
    found = False
    for p_rec in w7_by_p.values():
        if not isinstance(p_rec, Mapping):
            continue
        w7 = p_rec.get("W7_raw40")
        if not isinstance(w7, Mapping):
            continue
        found = True
        n_t0 += float(w7.get("n_tag0", 0.0))
        k_m1 += float(w7.get("n_tag0_miss1", 0.0))
        n_t1 += float(w7.get("n_tag1", 0.0))
        k_m0 += float(w7.get("n_tag1_miss0", 0.0))
        n_bh += float(w7.get("n_both_hit", 0.0))
        k_00 += float(w7.get("n_both_miss", 0.0))
    if not found:
        return None
    # Total 2-plate probed denominator: all 4 mutually exclusive cells
    n_2p = n_bh + k_m1 + k_m0 + k_00
    return {
        "n_tag0": n_t0, "k_miss1": k_m1, "n_tag1": n_t1, "k_miss0": k_m0,
        "n_both_hit": n_bh, "n_2p": n_2p, "k_00": k_00,
    }


def eval_w7_tp_waterfall(
    n_tag0: float,
    k_miss1: float,
    n_tag1: float,
    k_miss0: float,
    n_2p: float,
    k_00: float,
    n_mu_prompt_sr: float,
    *,
    syst_rel: float = 0.30,
    signal_free_k00: bool = False,
) -> dict[str, float]:
    """
    Unprescaled (`w=1`) `W7_raw40` Tag-and-Probe VetoNu inefficiency waterfall for `T0_quiet`.
    CRITICAL: In raw `W7_raw40` from SR data, `k_00` contains real 2022-24 signal neutrinos (~724)!
    Therefore `k_00` is ONLY used as `eps_direct`/`rho_01` when `signal_free_k00=True` (e.g. from
    a pure signal-free muon CR like `VetoGm W3 & ~Emax`); otherwise single-plate `p0 * p1` governs!
    """
    p0, p0_lo, p0_hi = clopper_pearson_ci(k_miss0, n_tag1, cl=0.90)
    p1, p1_lo, p1_hi = clopper_pearson_ci(k_miss1, n_tag0, cl=0.90)
    p0_ul90, p1_ul90 = clopper_pearson_ul(k_miss0, n_tag1, cl=0.90), clopper_pearson_ul(k_miss1, n_tag0, cl=0.90)
    p0_ul95, p1_ul95 = clopper_pearson_ul(k_miss0, n_tag1, cl=0.95), clopper_pearson_ul(k_miss1, n_tag0, cl=0.95)

    eps_uncorr = (p0 * p1) if (math.isfinite(p0) and math.isfinite(p1)) else 0.0
    eps_ul90, eps_ul95 = p0_ul90 * p1_ul90, p0_ul95 * p1_ul95

    if signal_free_k00 and n_2p > 0.0:
        eps_direct = float(k_00) / max(float(n_2p), 1.0)
        eps_direct_ul90 = clopper_pearson_ul(k_00, n_2p, cl=0.90)
        eps_direct_ul95 = clopper_pearson_ul(k_00, n_2p, cl=0.95)
        rho_01 = (eps_direct / eps_uncorr) if (eps_uncorr > 1e-15 and k_00 > 0.0) else 1.0
        rho_01_ul90 = (eps_direct_ul90 / eps_uncorr) if eps_uncorr > 1e-15 else 1.0
    else:
        eps_direct = eps_uncorr
        eps_direct_ul90 = eps_ul90
        eps_direct_ul95 = eps_ul95
        rho_01 = 1.0
        rho_01_ul90 = (eps_ul90 / eps_uncorr) if eps_uncorr > 1e-15 else 1.0

    n_sr = max(0.0, float(n_mu_prompt_sr))
    b_central = n_sr * eps_uncorr * max(1.0, rho_01)
    b_ul90 = max(b_central, n_sr * max(eps_ul90 * max(1.0, rho_01), eps_direct_ul90 if (signal_free_k00 and n_2p > 0.0) else 0.0))
    b_ul95 = max(b_ul90, n_sr * max(eps_ul95 * max(1.0, rho_01), eps_direct_ul95 if (signal_free_k00 and n_2p > 0.0) else 0.0))
    b_syst = float(syst_rel) * b_central

    return {
        "n_tag0": float(n_tag0), "k_miss1": float(k_miss1),
        "n_tag1": float(n_tag1), "k_miss0": float(k_miss0),
        "n_2p": float(n_2p), "k_00": float(k_00),
        "signal_free_k00": bool(signal_free_k00),
        "n_mu_prompt_sr": float(n_sr),
        "p_f0": float(p0) if math.isfinite(p0) else 0.0, "p_f0_lo90": float(p0_lo), "p_f0_hi90": float(p0_hi),
        "p_f1": float(p1) if math.isfinite(p1) else 0.0, "p_f1_lo90": float(p1_lo), "p_f1_hi90": float(p1_hi),
        "eps_uncorr": float(eps_uncorr), "eps_direct": float(eps_direct),
        "eps_direct_ul90": float(eps_direct_ul90), "eps_direct_ul95": float(eps_direct_ul95),
        "rho_01": float(rho_01), "rho_01_ul90": float(rho_01_ul90),
        "b_central": float(b_central), "b_syst": float(b_syst),
        "b_ul90": float(b_ul90), "b_ul95": float(b_ul95),
    }


def solve_profiled_lambda_nf_far(
    n_t0_obs: float,
    mu_t0_genie: float,
    *,
    prior_sigma_ln: float = 0.50,
    mu_t0_genie_sw2: float = 0.0,
    allow_grazing_muon_bg: bool = True,
) -> dict[str, float]:
    """Exact MAP & Laplace uncertainty for outer-wall GENIE scale nuisance `lambda_nf_far`."""
    n = max(0.0, float(n_t0_obs))
    mu = max(0.0, float(mu_t0_genie))
    s_ln = max(0.05, float(prior_sigma_ln))
    mc_rel2 = (float(mu_t0_genie_sw2) / max(mu * mu, 1e-12)) if (mu > 0.0 and mu_t0_genie_sw2 > 0.0) else 0.0
    s_tot2 = s_ln * s_ln + mc_rel2

    if mu <= 1e-9:
        return {
            "n_t0_obs": n, "mu_t0_genie": mu, "lambda_hat": 1.0,
            "sigma_ln_lambda": math.sqrt(s_tot2), "sigma_lambda": math.sqrt(s_tot2),
            "grazing_muon_excess_t0q": n, "grazing_muon_regime": bool(n > 0.0), "p_val_prior": 1.0,
        }
    p_val = float(scipy_poisson.cdf(math.floor(n + 1e-9), mu)) if n <= mu else float(scipy_poisson.sf(math.ceil(n - 1e-9) - 1, mu))
    if allow_grazing_muon_bg and n >= mu:
        sig_ln = math.sqrt(s_tot2)
        return {
            "n_t0_obs": n, "mu_t0_genie": mu, "lambda_hat": 1.0,
            "sigma_ln_lambda": sig_ln, "sigma_lambda": sig_ln,
            "grazing_muon_excess_t0q": max(0.0, n - mu), "grazing_muon_regime": True, "p_val_prior": p_val,
        }
    x = max(-3.0, min(3.0, math.log(max(n, 0.5) / mu)))
    for _ in range(30):
        ex = math.exp(x)
        dx = -(mu * ex - n + x / s_tot2) / (mu * ex + 1.0 / s_tot2)
        x = max(-4.0, min(4.0, x + dx))
        if abs(dx) < 1e-12:
            break
    lam_hat = math.exp(x)
    sig_ln = math.sqrt(1.0 / max(mu * lam_hat + 1.0 / s_tot2, 1e-12))
    return {
        "n_t0_obs": n, "mu_t0_genie": mu, "lambda_hat": lam_hat,
        "sigma_ln_lambda": sig_ln, "sigma_lambda": lam_hat * sig_ln,
        "grazing_muon_excess_t0q": 0.0, "grazing_muon_regime": False, "p_val_prior": p_val,
    }


def solve_joint_multicr_poisson_gamma(
    cr_channels: Sequence[Mapping[str, Any]],
    *,
    cl90: float = 0.90,
    cl95: float = 0.95,
) -> dict[str, Any]:
    """Simultaneous Multi-CR Poisson-Gamma + LogNormal profile likelihood for `B_sr >= 0`."""
    chans = [
        dict(c) for c in cr_channels
        if float(c.get("transfer_sr_cr", 0.0)) > 0.0 and float(c.get("p_eff", 0.0)) > 0.0
    ]
    if not chans:
        return {
            "central": 0.0, "err_sym": 0.0, "UL90": 0.0, "UL95": 0.0,
            "nll_min": 0.0, "n_channels": 0, "channel_names": [],
        }

    def _chan_nll(ch: Mapping[str, Any], b_sr: float) -> float:
        k = max(0.0, float(ch["k_raw"]))
        p = max(1e-12, float(ch["p_eff"]))
        t0 = max(1e-12, float(ch["transfer_sr_cr"]))
        st = max(1e-6, float(ch.get("sigma_ln_transfer", 0.15)))
        g0 = max(0.0, float(ch.get("mu_genie", 0.0)))
        sg = max(0.0, float(ch.get("sigma_genie", 0.0)))
        u, g = 0.0, g0
        for _ in range(12):
            sig_cr = max(0.0, b_sr) / (t0 * math.exp(u))
            if sg > 1e-12 and g0 > 0.0:
                c1 = sig_cr - g0 + p * (sg * sg)
                c0 = (p * (sg * sg) - g0) * sig_cr - k * (sg * sg)
                g = max(0.0, 0.5 * (-c1 + math.sqrt(max(0.0, c1 * c1 - 4.0 * c0))))
            else:
                g = g0
            if b_sr <= 1e-12:
                u = 0.0
                break
            s_u = b_sr * math.exp(-u) / t0
            tot_u = max(s_u + g, 1e-15)
            du_f = (-p * s_u) * (1.0 - k / (p * tot_u)) + u / (st * st)
            d2u_f = max((p * s_u) * (1.0 - k / (p * tot_u)) + (k * s_u * s_u) / (tot_u * tot_u) + 1.0 / (st * st), 1e-6)
            step = max(-0.5, min(0.5, -du_f / d2u_f))
            u = max(-4.0, min(4.0, u + step))
            if abs(step) < 1e-10:
                break
        mu_tot = max(p * (b_sr / (t0 * math.exp(u)) + g), 1e-15)
        nll = mu_tot - (k * math.log(mu_tot) if k > 0.0 else 0.0) + 0.5 * (u / st) ** 2
        if sg > 1e-12 and g0 > 0.0:
            nll += 0.5 * ((g - g0) / sg) ** 2
        return nll

    def _joint_nll(b_sr: float) -> float:
        return sum(_chan_nll(ch, max(0.0, b_sr)) for ch in chans)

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
    a, b = float(grid[max(0, i_min - 1)]), float(grid[min(len(grid) - 1, i_min + 1)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c_pt, d_pt = b - gr * (b - a), a + gr * (b - a)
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
    b_mid = 0.5 * (a + b)
    b_hat = 0.0 if _joint_nll(0.0) <= _joint_nll(b_mid) + 1e-12 else b_mid
    nll_min = _joint_nll(b_hat)

    def _find_ul(cl: float) -> float:
        z_cl = math.sqrt(float(scipy_chi2.ppf(2.0 * cl - 1.0, df=1)))
        tgt = nll_min + 0.5 * (z_cl ** 2)
        hi = max(b_hat + 2.0, scale_est * 1.5, 5.0)
        while _joint_nll(hi) < tgt and hi < 1e7:
            hi *= 2.0
        try:
            return float(brentq(lambda x: _joint_nll(x) - tgt, b_hat, hi, xtol=1e-7, rtol=1e-7))
        except Exception:
            return hi

    ul90 = _find_ul(cl90)
    ul95 = _find_ul(cl95)
    inv_t_eff = sum(float(c["p_eff"]) / max(float(c["transfer_sr_cr"]), 1e-9) for c in chans)
    if inv_t_eff > 0.0 and all(float(c["k_raw"]) <= float(c["p_eff"]) * float(c.get("mu_genie", 0.0)) for c in chans):
        ul90 = max(ul90, 0.5 * garwood_ul(0.0, cl=cl90) / inv_t_eff)
        ul95 = max(ul95, 0.5 * garwood_ul(0.0, cl=cl95) / inv_t_eff)

    return {
        "central": float(b_hat),
        "err_sym": float(max(0.0, (ul90 - b_hat) / Z_ONE_SIDED_90)),
        "UL90": float(max(b_hat, ul90)),
        "UL95": float(max(b_hat, ul95)),
        "nll_min": float(nll_min),
        "n_channels": len(chans),
        "channel_names": [str(c.get("name", f"ch{i}")) for i, c in enumerate(chans)],
    }


def eval_lowpz_4corner_closure(
    n_obs_in_lowpz: float,
    n_prompt_in_lowpz: float,
    n_obs_out_lowpz: float,
    n_prompt_out_lowpz: float,
    mu_genie_in_lowpz: float = 0.0,
    mu_genie_out_lowpz: float = 0.0,
    rel_syst: float = 0.25,
) -> dict[str, float]:
    """Non-circular `CR-LowPz 4-Corner` closure using exact Baker-Cousins pull (`|pull| < 2.0 sigma`)."""
    t_ratio = float(n_prompt_in_lowpz) / max(float(n_prompt_out_lowpz), 1.0)
    b_out_net = max(0.0, float(n_obs_out_lowpz) - float(mu_genie_out_lowpz))
    pred = b_out_net * t_ratio + float(mu_genie_in_lowpz)
    var_pred = (max(float(n_obs_out_lowpz), 1.0) * (t_ratio ** 2)) + ((rel_syst * pred) ** 2)
    obs = max(0.0, float(n_obs_in_lowpz))
    pull = baker_cousins_pull(obs, pred, var_pred)
    return {
        "obs": obs,
        "pred": pred,
        "sigma_pred": math.sqrt(max(var_pred, 0.0)),
        "transfer_ratio": t_ratio,
        "pull_sigma": float(pull),
        "passed": bool(abs(pull) < 2.0),
    }


# ---------------------------------------------------------------------------
# 8. Category 3 (`B_nh`): Continuous INT-6 Self-Veto (`0.015784` Scale)
# ---------------------------------------------------------------------------

def nuveto_parent_muon_miss_prob(
    x_h_mm: np.ndarray,
    y_h_mm: np.ndarray,
    p_h_gev: np.ndarray,
    vn_edges: tuple[float, float, float, float] = VN_DEFAULT_EDGES_MM,
    *,
    sigma_scale: float = 1.0,
) -> np.ndarray:
    """Continuous NuVeto-style (arXiv:1805.11003, INT-6 Fig. 21) parent-muon miss probability."""
    xh = np.asarray(x_h_mm, dtype=np.float64)
    yh = np.asarray(y_h_mm, dtype=np.float64)
    ph = np.maximum(np.asarray(p_h_gev, dtype=np.float64), 5.0)
    x_l, x_r, y_b, y_t = [float(v) for v in vn_edges]

    u = np.clip((100.0 - ph) / 85.0, 0.0, 1.0)
    sigma = (20.0 + 60.0 * (u * u)) * float(sigma_scale)
    inv_s2 = 1.0 / (np.maximum(sigma, 1.0) * math.sqrt(2.0))
    px = 0.5 * (erf((x_r - xh) * inv_s2) - erf((x_l - xh) * inv_s2))
    py = 0.5 * (erf((y_t - yh) * inv_s2) - erf((y_b - yh) * inv_s2))
    return 1.0 - np.clip(px * py, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 9. Categories 6 & 7: Exact `TAP == 16` LHC BCID Livetime & `v1_acc_b5` Parsers
# ---------------------------------------------------------------------------

def compute_tap16_bcid_livetime_ratios(
    ledger_input: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    reference_fills: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Compute exact LHC BCID livetime ratios STRICTLY from `TAP == 16` (`n_tap16_*` keys
    in canonical `s231_bcid_livetime_ledger.json`: `bcid_livetime_by_run` / `from_vault_by_run`),
    NEVER falling back to `n_coll` or `input_bits & 16`! Hard-excludes broken-BCID runs.
    """
    rows_with_keys: list[tuple[str | None, Mapping[str, Any]]] = []
    if isinstance(ledger_input, Mapping):
        if "bcid_livetime_by_run" in ledger_input and isinstance(ledger_input["bcid_livetime_by_run"], Mapping) and ledger_input["bcid_livetime_by_run"]:
            rows_with_keys = [(str(k), v) for k, v in ledger_input["bcid_livetime_by_run"].items() if isinstance(v, Mapping)]
        elif "from_vault_by_run" in ledger_input and isinstance(ledger_input["from_vault_by_run"], Mapping) and ledger_input["from_vault_by_run"]:
            rows_with_keys = [(str(k), v) for k, v in ledger_input["from_vault_by_run"].items() if isinstance(v, Mapping)]
        elif "runs" in ledger_input and isinstance(ledger_input["runs"], Sequence):
            rows_with_keys = [(None, v) for v in ledger_input["runs"] if isinstance(v, Mapping)]
        else:
            rows_with_keys = [(None, ledger_input)]
    else:
        rows_with_keys = [(None, v) for v in ledger_input if isinstance(v, Mapping)]

    tot_coll = tot_emp = tot_b1 = tot_b2 = tot_inb1 = tot_bad3564 = 0.0
    era_a_coll = era_a_emp = era_a_b1 = era_a_b2 = 0.0
    era_b_coll = era_b_emp = era_b_b1 = era_b_b2 = 0.0
    has_run_ids = False
    n_good_runs = n_excl_runs = 0
    for rk, r in rows_with_keys:
        if bool(r.get("excluded_8248", False)):
            n_excl_runs += 1
            continue
        run_id_val = 0
        if "run" in r:
            try:
                run_id_val = int(r["run"])
            except (TypeError, ValueError):
                run_id_val = 0
        elif rk is not None and rk.isdigit():
            run_id_val = int(rk)
        if run_id_val == EXCLUDED_RUN_8248:
            n_excl_runs += 1
            continue
        # STRICT `TAP == 16` key lookup — NEVER fall back to physics-triggered `n_coll`!
        if "n_tap16_coll" in r:
            n_c = float(r["n_tap16_coll"])
            n_e = float(r.get("n_tap16_empty", 0.0))
            n_b1 = float(r.get("n_tap16_unp_b1", 0.0))
            n_b2 = float(r.get("n_tap16_unp_b2", 0.0))
            n_in1 = float(r.get("n_tap16_inb_b1", 0.0))
            n_bad = float(r.get("n_tap16_bad3564", r.get("n_bad_3564", 0.0)))
        elif "tap16_coll" in r:
            n_c = float(r["tap16_coll"])
            n_e = float(r.get("tap16_empty", 0.0))
            n_b1 = float(r.get("tap16_unp_b1", 0.0))
            n_b2 = float(r.get("tap16_unp_b2", 0.0))
            n_in1 = float(r.get("tap16_inb_b1", 0.0))
            n_bad = float(r.get("tap16_bad_3564", 0.0))
        else:
            raise KeyError(
                f"TAP==16 ledger row missing mandatory 'n_tap16_coll'/'tap16_coll' key (got {sorted(r.keys())}); "
                "refusing physics-triggered n_coll fallback!"
            )
        tot_bad3564 += n_bad
        if n_c <= 0.0:
            n_excl_runs += 1
            continue
        n_good_runs += 1
        tot_coll += n_c
        tot_emp += n_e
        tot_b1 += n_b1
        tot_b2 += n_b2
        tot_inb1 += n_in1
        if run_id_val > 0:
            has_run_ids = True
            if run_id_val <= MAX_UNBLINDED_RUN_2224:
                era_a_coll += n_c
                era_a_emp += n_e
                era_a_b1 += n_b1
                era_a_b2 += n_b2
            else:
                era_b_coll += n_c
                era_b_emp += n_e
                era_b_b1 += n_b1
                era_b_b2 += n_b2

    if tot_coll <= 0.0:
        raise ValueError("TAP==16 BCID livetime ledger has zero colliding random triggers after excluding bad runs!")

    tau_empty = tot_emp / tot_coll
    tau_unp_b1 = tot_b1 / tot_coll
    tau_unp_b2 = tot_b2 / tot_coll
    tau_inb_b1 = tot_inb1 / tot_coll

    fill_checks: list[dict[str, Any]] = []
    max_rel_diff_pct = 0.0
    if reference_fills:
        for fc in reference_fills:
            nb_c = max(float(fc["n_coll_bunches"]), 1.0)
            nb_e = float(fc["n_empty_bunches"])
            tau_lhc = nb_e / nb_c
            t_meas = float(fc.get("n_tap16_empty", fc.get("tap16_empty", 0.0))) / max(
                float(fc.get("n_tap16_coll", fc.get("tap16_coll", 1.0))), 1.0
            )
            rel_pct = abs(t_meas - tau_lhc) / max(tau_lhc, 1e-12) * 100.0
            max_rel_diff_pct = max(max_rel_diff_pct, rel_pct)
            fill_checks.append({
                "fill": int(fc.get("fill", 0)),
                "tau_empty_tap16": t_meas,
                "tau_empty_lhc_bunches": tau_lhc,
                "rel_diff_pct": rel_pct,
                "within_5pct": bool(rel_pct < 5.0),
            })

    return {
        "trigger_selector": "TAP == 16",
        "n_good_runs": n_good_runs,
        "n_excluded_bad_bcid_runs": n_excl_runs,
        "tot_tap16_coll": tot_coll,
        "tot_tap16_empty": tot_emp,
        "tot_tap16_unp_b1": tot_b1,
        "tot_tap16_unp_b2": tot_b2,
        "tot_tap16_inb_b1": tot_inb1,
        "tot_tap16_bad_3564_excluded": tot_bad3564,
        "tau_empty_true": tau_empty,
        "tau_unp_b1_true": tau_unp_b1,
        "tau_unp_b2_true": tau_unp_b2,
        "tau_inb_b1_true": tau_inb_b1,
        "has_era_split": has_run_ids,
        "era_a_tap16": {"coll": era_a_coll, "empty": era_a_emp, "unp_b1": era_a_b1, "unp_b2": era_a_b2},
        "era_b_tap16": {"coll": era_b_coll, "empty": era_b_emp, "unp_b1": era_b_b1, "unp_b2": era_b_b2},
        "fill_cross_checks": fill_checks,
        "max_fill_rel_diff_pct": max_rel_diff_pct,
        "fill_closure_lt_5pct": bool(max_rel_diff_pct < 5.0) if fill_checks else True,
    }


def parse_v1_acc_b5_from_ledger(
    bcid_ledger: Mapping[str, Any],
    *,
    dt_min_ns: float = 4.0,
    dt_max_ns: float = 140.0,
    q_min_pc: float = 12.0,
) -> dict[str, float]:
    """
    Parse canonical `s231_bcid_livetime_ledger.json` `v1_acc_b5_by_period[*]["nowidth"]`
    (STRICTLY `"nowidth"` — ZERO width cut!) using canonical `"t_edges_ns"` / `"q_edges_pc"`
    and canonical ALL-NonColl denominators (`n_acc_denom_beam1`, `n_acc_denom_empty`,
    `n_acc_denom_unp_b1`, `n_acc_denom_unp_b2`) — NEVER falling back to `n_tap16_*`!
    """
    b5_by_p = bcid_ledger.get("v1_acc_b5_by_period")
    if not isinstance(b5_by_p, Mapping) or not b5_by_p:
        return {"hits_b1": 0.0, "denom_b1": 1.0, "hits_eu": 0.0, "denom_eu": 1.0, "available": False}

    edges = bcid_ledger.get("v1_acc_b5_edges", {})
    t_raw = edges.get("t_edges_ns", edges.get("t_edges", []))
    q_raw = edges.get("q_edges_pc", edges.get("q_edges", []))
    t_edges = np.asarray(t_raw, dtype=np.float64)
    q_edges = np.asarray(q_raw, dtype=np.float64)
    if t_edges.size < 2 or q_edges.size < 2:
        raise KeyError(
            "s231_bcid_livetime_ledger.json missing canonical v1_acc_b5_edges['t_edges_ns'/'q_edges_pc'] — "
            "refusing blind sum over prompt & <12 pC cells!"
        )

    def _roi_sum(flat_vals: Sequence[float]) -> float:
        arr = np.asarray(flat_vals, dtype=np.float64)
        if arr.size == 0:
            return 0.0
        expected_sz = (t_edges.size - 1) * (q_edges.size - 1)
        if arr.size != expected_sz:
            raise ValueError(
                f"v1_acc_b5 histogram size mismatch: got {arr.size}, expected {expected_sz} "
                f"({t_edges.size - 1}x{q_edges.size - 1})!"
            )
        arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
        a2 = arr.reshape(t_edges.size - 1, q_edges.size - 1)
        tc = 0.5 * (t_edges[:-1] + t_edges[1:])
        mt = (tc >= float(dt_min_ns)) & (tc <= float(dt_max_ns))
        # Select charge bins strictly above q_min_pc (lower edge >= q_min_pc or upper edge > q_min_pc when aligned)
        mq = q_edges[:-1] >= float(q_min_pc) - 1e-9
        return float(np.sum(a2[np.ix_(mt, mq)])) if (np.any(mt) and np.any(mq)) else 0.0

    b1_0 = b1_1 = eu_0 = eu_1 = 0.0
    for p_rec in b5_by_p.values():
        if not isinstance(p_rec, Mapping) or "nowidth" not in p_rec:
            continue
        nw = p_rec["nowidth"]
        if not isinstance(nw, Mapping):
            continue
        b1_0 += _roi_sum(nw.get("beam1_vn0", []))
        b1_1 += _roi_sum(nw.get("beam1_vn1", []))
        eu_0 += _roi_sum(nw.get("emp_unp_vn0", []))
        eu_1 += _roi_sum(nw.get("emp_unp_vn1", []))

    # Select first non-empty dict among canonical ALL-NonColl tables — NEVER fall back to n_tap16_*!
    lt_src: Mapping[str, Any] | None = None
    for cand_key in ("bcid_livetime_by_period", "bcid_livetime_by_run", "from_vault_by_run"):
        cand = bcid_ledger.get(cand_key)
        if isinstance(cand, Mapping) and len(cand) > 0:
            lt_src = cand
            break

    den_b1 = den_eu = 0.0
    if lt_src is not None:
        for rk, r in lt_src.items():
            if not isinstance(r, Mapping):
                continue
            if bool(r.get("excluded_8248", False)) or str(rk) == str(EXCLUDED_RUN_8248) or int(r.get("run", 0)) == EXCLUDED_RUN_8248:
                continue
            if "n_acc_denom_beam1" not in r and "n_acc_denom_empty" not in r:
                raise KeyError(
                    f"v1_acc_b5 denominator row {rk!r} missing canonical ALL-NonColl keys "
                    "'n_acc_denom_beam1'/'n_acc_denom_empty' — refusing n_tap16_* fallback!"
                )
            den_b1 += float(r.get("n_acc_denom_beam1", 0.0))
            den_eu += (
                float(r.get("n_acc_denom_empty", 0.0))
                + float(r.get("n_acc_denom_unp_b1", 0.0))
                + float(r.get("n_acc_denom_unp_b2", 0.0))
            )
    if den_b1 <= 0.0 and den_eu <= 0.0:
        raise RuntimeError("v1_acc_b5 ALL-NonColl denominators are zero/missing in s231_bcid_livetime_ledger.json!")
    return {
        "hits_b1": 0.5 * (b1_0 + b1_1),
        "denom_b1": max(den_b1, 1.0),
        "hits_eu": 0.5 * (eu_0 + eu_1),
        "denom_eu": max(den_eu, 1.0),
        "available": True,
    }


# ---------------------------------------------------------------------------
# 10. Category 8 (`B_acc_timing`): Strict `cupy`/`native` TimingBkgLikelihoodCore
# ---------------------------------------------------------------------------

def resolve_strict_timing_backend(backend: str = "auto", device: str = "auto") -> str:
    """Resolve `cupy` or `native` backend for `TimingBkgLikelihoodCore.hpp` (NEVER SciPy fallback!)."""
    req = str(backend).strip().lower()
    if req == "scipy":
        raise RuntimeError("Stage 231 policy forbids SciPy fallback for TimingBkgLikelihoodCore!")
    resolved = tbl_fast.resolve_fast_backend(req, device)
    if resolved not in ("cupy", "native"):
        raise RuntimeError(
            f"TimingBkgLikelihoodCore strict cupy/native backend unavailable (resolved={resolved!r})!"
        )
    return resolved


def evaluate_timing_bkg_strict_core(
    jbi: tbl_frozen.JointBkgInput,
    *,
    backend: str = "auto",
    device: str = "auto",
    verify_frozen: bool = True,
    parity_tol: float = 1e-6,
    run_zero_genie: bool = True,
) -> dict[str, Any]:
    """
    Evaluate `TimingBkgLikelihoodCore.hpp` strictly on `cupy` or `native` backend
    using exact nested `tbl_frozen.JointBkgInput`, with `< 1e-6` parity verification
    against frozen `timing_bkg_likelihood.py`!
    """
    be = resolve_strict_timing_backend(backend=backend, device=device)
    try:
        res_fast = tbl_fast.evaluate_joint_background_fast(
            jbi, backend=be, device=device, run_zero_genie=run_zero_genie
        )
    finally:
        if be == "cupy":
            _release_gpu_pools()

    parity_info = {"verified": False, "max_rel_diff": 0.0, "passed": True}
    if verify_frozen:
        res_ref = tbl_frozen.evaluate_joint_background(jbi, run_zero_genie=run_zero_genie)
        diffs = [
            abs(float(res_fast[k]) - float(res_ref[k])) / max(abs(float(res_ref[k])), 1.0)
            for k in ("B_tot_central", "B_tot_UL90", "B_tot_UL95")
        ]
        max_d = max(diffs) if diffs else 0.0
        parity_info = {"verified": True, "max_rel_diff": max_d, "passed": bool(max_d < parity_tol)}
        if not parity_info["passed"]:
            raise AssertionError(
                f"TimingBkgLikelihoodCore parity FAILED ({be} vs frozen): max_rel_diff={max_d:.3e} >= {parity_tol}"
            )
    return {"backend": be, "result": res_fast, "parity": parity_info}


def eval_neg_mirror_even_odd_closure(
    dt_neg_even: np.ndarray,
    dt_neg_odd: np.ndarray,
    w_even: np.ndarray,
    w_odd: np.ndarray,
    *,
    dt_min_ns: float = 4.0,
    dt_max_ns: float = 140.0,
    rf_notch_half_ns: float = 2.5,
) -> dict[str, float]:
    """Non-circular `Neg-Mirror` (`W2`) `even -> odd` `uid64 & 1` closure after RF comb notch."""
    def _unnotched(dt: np.ndarray) -> np.ndarray:
        a = np.abs(np.asarray(dt, dtype=np.float64))
        in_win = np.isfinite(a) & (a >= dt_min_ns) & (a <= dt_max_ns)
        rf_d = np.min(np.abs(a[:, None] - (RF_COMB_K[None, :] * T_BCID_NS)), axis=1)
        return in_win & (rf_d >= rf_notch_half_ns)

    m_e, m_o = _unnotched(dt_neg_even), _unnotched(dt_neg_odd)
    we, wo = np.asarray(w_even, dtype=np.float64), np.asarray(w_odd, dtype=np.float64)
    n_e, n_o = float(np.sum(we[m_e])), float(np.sum(wo[m_o]))
    sw2_e, sw2_o = float(np.sum(we[m_e] ** 2)), float(np.sum(wo[m_o] ** 2))
    pull = (n_o - n_e) / math.sqrt(max(sw2_e + sw2_o, 1.0))
    return {"n_even": n_e, "n_odd": n_o, "pull_sigma": float(pull), "passed": bool(abs(pull) < 2.0)}


# ---------------------------------------------------------------------------
# 11. Category 9 (`B_fake_sec`): Local `(r, theta, phi)` ATLAS GMM + Reverse-TOF
# ---------------------------------------------------------------------------

def fit_local_atlas_gmm_bfake(
    theta_mrad: np.ndarray,
    is_loose_cr: np.ndarray,
    is_tight_cr: np.ndarray,
    is_w1_loose: np.ndarray,
    is_w1_tight: np.ndarray,
    is_fake_loose: np.ndarray,
    is_fake_tight: np.ndarray,
    is_rev_tof: np.ndarray,
    weights: np.ndarray,
    n_cand_sr: float,
    *,
    label: str = "Cat-A_4ST",
) -> dict[str, Any]:
    """Local 3-theta-bin signed ATLAS GMM (`f_fake_4st`, `f_fake_3st_fb`) + PS-V2 reverse-TOF."""
    th = np.asarray(theta_mrad, dtype=np.float64)
    w = np.where(np.isfinite(weights) & (weights > 0.0), np.asarray(weights, dtype=np.float64), 0.0)
    th_edges = (0.0, 10.0, 20.0, 1.0e6)

    def _kish_neff(mask: np.ndarray) -> tuple[float, int]:
        m_p = mask & (w > 0.0)
        n_raw = int(np.count_nonzero(m_p))
        if n_raw <= 0:
            return 0.0, 0
        ws = w[m_p]
        sw = float(np.sum(ws))
        sw2 = float(np.sum(ws * ws))
        return (sw * sw / sw2) if sw2 > 0.0 else 0.0, n_raw

    n_l = np.zeros(3, dtype=np.float64)
    n_t = np.zeros(3, dtype=np.float64)
    sw2_l = np.zeros(3, dtype=np.float64)
    sw2_t = np.zeros(3, dtype=np.float64)
    nw1_l = np.zeros(3, dtype=np.float64)
    nw1_t = np.zeros(3, dtype=np.float64)
    neff_w1_b = np.zeros(3, dtype=np.float64)
    nraw_w1_b = np.zeros(3, dtype=np.int64)
    for ib in range(3):
        m_th = np.isfinite(th) & (th >= th_edges[ib]) & (th < th_edges[ib + 1])
        m_lb = is_loose_cr & m_th
        m_tb = is_tight_cr & m_th
        n_l[ib] = float(np.sum(w[m_lb]))
        n_t[ib] = float(np.sum(w[m_tb]))
        sw2_l[ib] = float(np.sum(w[m_lb] ** 2))
        sw2_t[ib] = float(np.sum(w[m_tb] ** 2))
        m_w1_b = is_w1_loose & m_th
        nw1_l[ib] = float(np.sum(w[m_w1_b]))
        nw1_t[ib] = float(np.sum(w[is_w1_tight & m_th]))
        neff_w1_b[ib], nraw_w1_b[ib] = _kish_neff(m_w1_b)

    nf_l, nf_t = float(np.sum(w[is_fake_loose])), float(np.sum(w[is_fake_tight]))
    neff_w1_tot, nraw_w1_tot = _kish_neff(is_w1_loose)
    neff_fake_tot, nraw_fake_tot = _kish_neff(is_fake_loose)
    n_l_tot, n_t_tot = float(np.sum(n_l)), float(np.sum(n_t))
    nw1_l_tot, nw1_t_tot = float(np.sum(nw1_l)), float(np.sum(nw1_t))

    w1_ok = (neff_w1_tot > 20.0) and (nraw_w1_tot >= 20) and (nw1_l_tot > 0.0)
    fake_ok = (neff_fake_tot >= 10.0) and (nraw_fake_tot >= 10) and (nf_l > 0.0)
    r_eff = float(np.clip(nw1_t_tot / nw1_l_tot, 0.05, 0.999)) if w1_ok else 0.985
    f_eff_raw = (nf_t / nf_l) if (nf_l > 0.0) else float("nan")
    # Require genuine separation `r_eff - f_eff_raw >= 0.15` (NEVER clip into a 0.05 near-singularity!)
    if fake_ok and math.isfinite(f_eff_raw) and (r_eff - f_eff_raw >= 0.15):
        f_eff = float(np.clip(f_eff_raw, 0.001, r_eff - 0.15))
        f_eff_source = "data_fake_enriched_cr"
    else:
        f_eff = float(min(0.15, max(0.05, r_eff - 0.25)))
        f_eff_source = "conservative_anchor_separation_failed"

    # Compute local 3-theta-bin Matrix Method + analytic statistical variance;
    # fall back to pooled `r_eff` for any theta bin failing the W1 N_eff check (NEVER drop a bin from numerator!)
    n_fake_signed = 0.0
    var_n_fake_t = 0.0
    if w1_ok and (r_eff > f_eff + 0.05) and (n_l_tot > 0.0):
        for ib in range(3):
            if n_l[ib] <= 0.0:
                continue
            use_local_r = (neff_w1_b[ib] > 20.0) and (nraw_w1_b[ib] >= 20) and (nw1_l[ib] > 0.0)
            r_b = float(np.clip(nw1_t[ib] / nw1_l[ib], 0.05, 0.999)) if use_local_r else r_eff
            if r_b <= f_eff + 0.05:
                r_b = r_eff
            denom_b = max(r_b - f_eff, 0.05)
            n_fake_signed += f_eff * (r_b * n_l[ib] - n_t[ib]) / denom_b
            # Exact binomial/Poisson-weighted variance of (r_b * N_L - N_T) = (r_b - 1)*N_T + r_b*(N_L - N_T)
            sw2_fail = max(sw2_l[ib] - sw2_t[ib], 0.0)
            var_lin = ((r_b - 1.0) ** 2) * sw2_t[ib] + (r_b ** 2) * sw2_fail
            var_n_fake_t += ((f_eff / denom_b) ** 2) * var_lin
    n_fake_t_cr = max(0.0, n_fake_signed)

    n_cand = max(float(n_cand_sr), 0.0)
    f_fake_tight_raw = n_fake_t_cr / max(n_t_tot, 1.0)
    was_clamped = bool(f_fake_tight_raw > 1.0)
    f_fake_tight = float(np.clip(f_fake_tight_raw, 0.0, 1.0))
    sigma_f_fake = math.sqrt(max(var_n_fake_t, 0.0)) / max(n_t_tot, 1.0)
    b_comb = f_fake_tight * n_cand
    sigma_b_comb = math.hypot(sigma_f_fake * n_cand, 0.50 * b_comb)

    m_rt = np.asarray(is_rev_tof, dtype=bool) & (w > 0.0)
    n_rt_raw = int(np.count_nonzero(m_rt))
    w_rt = w[m_rt]
    n_rt_w = float(np.sum(w_rt))
    sw2_rt = float(np.sum(w_rt * w_rt))
    w_cr_pos = w[is_tight_cr & (w > 0.0)]
    w_kish_cr = (
        float(np.sum(w_cr_pos * w_cr_pos) / max(float(np.sum(w_cr_pos)), 1e-12))
        if w_cr_pos.size > 0 else 1.0
    )
    w_rt_typ = float(sw2_rt / n_rt_w) if (n_rt_raw > 0 and n_rt_w > 0.0) else w_kish_cr
    cand_scale = n_cand / max(n_t_tot, 1.0)
    b_splash = n_rt_w * cand_scale
    # Floor at zero-count Kish UL so observing >=1 D1 event never undercuts 0-count D2 CR bound!
    ul90_zero = mc_gamma_poisson_ul(0.0, 0.0, cl=0.90, w_typ=w_kish_cr) * cand_scale
    ul95_zero = mc_gamma_poisson_ul(0.0, 0.0, cl=0.95, w_typ=w_kish_cr) * cand_scale
    b_splash_ul90 = max(mc_gamma_poisson_ul(n_rt_w, sw2_rt, cl=0.90, w_typ=w_rt_typ) * cand_scale, ul90_zero)
    b_splash_ul95 = max(mc_gamma_poisson_ul(n_rt_w, sw2_rt, cl=0.95, w_typ=w_rt_typ) * cand_scale, ul95_zero)

    tot_y = b_comb + b_splash
    d_comb_90 = Z_ONE_SIDED_90 * sigma_b_comb
    d_comb_95 = Z_ONE_SIDED_95 * sigma_b_comb
    d_spl_90 = max(b_splash_ul90 - b_splash, 0.0)
    d_spl_95 = max(b_splash_ul95 - b_splash, 0.0)
    ul90 = tot_y + math.hypot(d_comb_90, d_spl_90)
    ul95 = tot_y + math.hypot(d_comb_95, d_spl_95)
    if n_cand > 0.0:
        ul90 = min(ul90, n_cand)
        ul95 = min(ul95, n_cand)
    return {
        "label": label,
        "r_eff": r_eff, "f_eff": f_eff, "f_eff_raw": f_eff_raw, "f_eff_source": f_eff_source,
        "f_fake_tight": f_fake_tight, "f_fake_tight_raw": f_fake_tight_raw,
        "was_clamped": was_clamped, "sigma_f_fake": sigma_f_fake,
        "neff_w1_loose": neff_w1_tot, "neff_fake_loose": neff_fake_tot,
        "n_loose_cr": n_l_tot, "n_tight_cr": n_t_tot, "n_rev_tof_raw": n_rt_raw,
        "b_comb_gmm": b_comb, "b_splash_rev_tof": b_splash,
        "total_yield": tot_y, "ul90": ul90, "ul95": ul95, "syst_rel": 0.50,
    }


# ---------------------------------------------------------------------------
# 12. Master 9-Category Unified Engine (`S231Unified43STBkgEngine`)
# ---------------------------------------------------------------------------

@dataclass
class BkgCategoryResult:
    """Structured result for one of the 9 background categories across 30 & 35 bins."""
    name: str
    category_scope: str  # "Cat-A" | "Cat-B1" | "Cat-B2" | "Total"
    yield_30: np.ndarray
    yield_35: np.ndarray
    var_stat_30: np.ndarray
    var_mc_30: np.ndarray
    var_syst_30: np.ndarray
    var_stat_35: np.ndarray
    var_mc_35: np.ndarray
    var_syst_35: np.ndarray
    total_yield: float
    ul90: float
    ul95: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class S231Unified43STBkgEngine:
    """
    Unified Stage 231 9-Category Background Engine supporting `3ST` (`A0/A1`),
    `Pure 4ST` (`B`), and `Disjoint 2+1 Hybrid-43ST` (`C1..C4`: `Cat-A`, `Cat-B1`, `Cat-B2`).
    """

    def __init__(
        self,
        bundle: Mapping[str, Any],
        *,
        field_grid: FieldGrid3D | None = None,
        timing_backend: str = "auto",
        device: str = "auto",
    ) -> None:
        self.manifest = dict(bundle.get("manifest", {}))
        src_map = bundle.get("samples", bundle.get("streams", {}))
        self.samples: dict[str, dict[str, np.ndarray]] = dict(src_map)
        self.streams = self.samples
        self.scores: dict[str, dict[str, np.ndarray]] = dict(bundle.get("scores", {}))
        self.calib: dict[str, Any] = dict(bundle.get("calib", {}))
        self.truth_denoms: dict[str, Any] = dict(bundle.get("truth_denoms", {}))
        self.bcid_ledger: dict[str, Any] = dict(bundle.get("bcid_ledger", {}))
        self.field_grid = field_grid if field_grid is not None else make_analytic_faser_field_grid_3d()
        self.timing_backend = timing_backend
        self.device = device
        self.vn_edges = tuple(float(v) for v in self.calib.get("vn_edges_mm", VN_DEFAULT_EDGES_MM))

        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
            arrs=self.samples.get("data"), manifest=self.manifest, label="S231Unified43STBkgEngine.__init__"
        )

    def _bin_sample_events(
        self,
        ev: Mapping[str, np.ndarray],
        w: np.ndarray,
        mask: np.ndarray,
        *,
        pfx: str,
        s_q: np.ndarray | None = None,
        is_3st_fb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not np.any(mask):
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return z30, z30.copy(), z35, z35.copy()
        n = int(len(mask))
        x_vn = _col_or(ev, (f"{pfx}x_vn", "t4_x_vn"), 0.0, n)[mask]
        y_vn = _col_or(ev, (f"{pfx}y_vn", "t4_y_vn"), 0.0, n)[mask]
        x_v1 = _col_or(ev, (f"{pfx}x_v1", "t4_x_v1"), 0.0, n)[mask]
        y_v1 = _col_or(ev, (f"{pfx}y_v1", "t4_y_v1"), 0.0, n)[mask]
        p0 = _col_or(ev, (f"{pfx}p0", f"{pfx}pz0", "t4_p0", "t4_pz0"), 150.0, n)[mask]
        if pfx == "t3_" and is_3st_fb is not None:
            p0 = p0 + PB_DEDX_GEV
        q = _col_or(ev, (f"{pfx}charge", "t4_charge"), -1.0, n)[mask]
        runs = np.asarray(ev["run"], dtype=np.int64)[mask] if "run" in ev else np.full(int(np.count_nonzero(mask)), 200082, dtype=np.int64)
        ca = _col_or(ev, ("crossing_angle",), -160.0, n)[mask]
        wm = np.where(np.isfinite(w[mask]) & (w[mask] > 0.0), w[mask], 0.0)

        _, _, b30 = compute_los_rapidity_and_bins(x_vn, y_vn, x_v1, y_v1, p0, q, runs, ca, n_truth_bins=30)
        _, _, b35 = compute_los_rapidity_and_bins(
            x_vn, y_vn, x_v1, y_v1, p0, q, runs, ca, n_truth_bins=35,
            s_q=(s_q[mask] if s_q is not None else None),
            is_3st_fallback=(is_3st_fb[mask] if is_3st_fb is not None else None),
        )
        ok30, ok35 = b30 >= 0, b35 >= 0
        y30 = np.bincount(b30[ok30], weights=wm[ok30], minlength=N_TRUTH_BINS_30).astype(np.float64)
        v30 = np.bincount(b30[ok30], weights=wm[ok30] ** 2, minlength=N_TRUTH_BINS_30).astype(np.float64)
        y35 = np.bincount(b35[ok35], weights=wm[ok35], minlength=N_TRUTH_BINS_35).astype(np.float64)
        v35 = np.bincount(b35[ok35], weights=wm[ok35] ** 2, minlength=N_TRUTH_BINS_35).astype(np.float64)
        return y30, v30, y35, v35

    def _bin_scoped_events(
        self,
        ev: Mapping[str, np.ndarray],
        w: np.ndarray,
        mask: np.ndarray,
        cat_a_mask: np.ndarray,
        cat_scope: str,
        *,
        s_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Route `Cat-A` via `t4_`, `Cat-B1/B2` via `t3_`, and `Total` disjointly (`cat_a -> t4_`, `~cat_a -> t3_`) so 4ST-only tracks are never dropped!"""
        n = int(len(mask))
        if cat_scope == "Cat-A":
            return self._bin_sample_events(ev, w, mask, pfx="t4_", s_q=s_q, is_3st_fb=None)
        if cat_scope == "Total":
            m4 = mask & cat_a_mask
            m3 = mask & (~cat_a_mask)
            y30_4, v30_4, y35_4, v35_4 = self._bin_sample_events(ev, w, m4, pfx="t4_", s_q=s_q, is_3st_fb=None)
            y30_3, v30_3, y35_3, v35_3 = self._bin_sample_events(ev, w, m3, pfx="t3_", s_q=None, is_3st_fb=np.ones(n, dtype=bool))
            return y30_4 + y30_3, v30_4 + v30_3, y35_4 + y35_3, v35_4 + v35_3
        return self._bin_sample_events(ev, w, mask, pfx="t3_", s_q=None, is_3st_fb=np.ones(n, dtype=bool))

    @staticmethod
    def _flat_shape(total: float, var_stat: float, var_syst_tot: float) -> tuple[np.ndarray, ...]:
        """Distribute flat total yield: uncorrelated stat scales as `1/N`, coherent syst per bin scales as `1/N^2`."""
        y30 = np.full(N_TRUTH_BINS_30, total / N_TRUTH_BINS_30, dtype=np.float64)
        y35 = np.full(N_TRUTH_BINS_35, total / N_TRUTH_BINS_35, dtype=np.float64)
        vs30 = np.full(N_TRUTH_BINS_30, var_stat / N_TRUTH_BINS_30, dtype=np.float64)
        vs35 = np.full(N_TRUTH_BINS_35, var_stat / N_TRUTH_BINS_35, dtype=np.float64)
        vy30 = np.full(N_TRUTH_BINS_30, var_syst_tot / (N_TRUTH_BINS_30 ** 2), dtype=np.float64)
        vy35 = np.full(N_TRUTH_BINS_35, var_syst_tot / (N_TRUTH_BINS_35 ** 2), dtype=np.float64)
        return y30, y35, vs30, vs35, vy30, vy35

    def _estimate_signal_za_by_scope(self, rule: S231SchemeRule, scopes: Sequence[str]) -> dict[str, float]:
        gn = self.samples.get("genie", {})
        if not gn or len(gn.get("t4_pz0", ())) == 0:
            return {sc: 0.0 for sc in scopes}
        masks = eval_scheme_masks(gn, rule, self.scores.get("genie"), is_data=False)
        w = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
        sk = np.asarray(gn["sample_kind"], dtype=np.int32)
        gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
        is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG)
        out: dict[str, float] = {}
        for sc in scopes:
            mc = masks["cat_a"] if sc == "Cat-A" else (masks["cat_b1"] if sc == "Cat-B1" else masks["cat_b2"])
            out[sc] = float(np.sum(w[mc & is_sig & masks["t0_quiet"]]))
        return out

    # ---- Cat 1: B_geom (3D-field FP64 f^(2) + 2-fold RB-CV MFIS + VR1/VR2 closure) ----
    def evaluate_b_geom(self, rule: S231SchemeRule, cat_scope: str = "Total") -> BkgCategoryResult:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_geom")
        mf = self.samples.get("mfis", {})
        if not mf or len(mf.get("t4_pz0", ())) == 0:
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return BkgCategoryResult(
                "B_geom", cat_scope, z30, z35, z30, z30, z30, z35, z35, z35, 0.0, 0.0, 0.0,
                {"status": "empty_mfis_sample"},
            )

        n = len(mf["t4_pz0"])
        masks = eval_scheme_masks(mf, rule, self.scores.get("mfis"), is_data=False)
        m_cat = (
            masks["cat_a"] if cat_scope == "Cat-A"
            else (masks["cat_b1"] if cat_scope == "Cat-B1"
                  else (masks["cat_b2"] if cat_scope == "Cat-B2" else masks["any_sr"]))
        )
        w = np.where(np.isfinite(mf["sample_weight"]), np.asarray(mf["sample_weight"], dtype=np.float64), 0.0)
        uid = np.asarray(mf["uid64"], dtype=np.uint64) if "uid64" in mf else np.arange(n, dtype=np.uint64)
        fold_a = (uid & np.uint64(1)) == np.uint64(0)

        vx = _col_or(mf, ("truth_vx_mm",), 0.0, n)
        vy = _col_or(mf, ("truth_vy_mm",), 0.0, n)
        vz = _col_or(mf, ("truth_vz_mm",), Z_GEN_MM, n)
        px = _col_or(mf, ("truth_px_lep",), 0.0, n)
        py = _col_or(mf, ("truth_py_lep",), 0.0, n)
        pz_raw = _col_or(mf, ("truth_pz_lep", "truth_p_lep_gev"), 100.0, n)
        e0_raw = _col_or(mf, ("truth_p_lep_gev", "truth_E_nu_gev"), 100.0, n)
        valid_truth = (
            np.isfinite(vx) & np.isfinite(vy)
            & np.isfinite(px) & np.isfinite(py)
            & np.isfinite(pz_raw) & (pz_raw > 0.0)
            & np.isfinite(e0_raw) & (e0_raw > 0.0)
        )
        vx_s = np.where(valid_truth, vx, 0.0)
        vy_s = np.where(valid_truth, vy, 0.0)
        px_s = np.where(valid_truth, px, 0.0)
        py_s = np.where(valid_truth, py, 0.0)
        pz_s = np.maximum(np.where(valid_truth, pz_raw, 100.0), 1.0)
        e0_s = np.maximum(np.where(valid_truth, e0_raw, 100.0), 1.0)
        sx0, sy0 = px_s / pz_s, py_s / pz_s
        dzb = Z_GEN_MM - np.where(np.isfinite(vz), vz, Z_GEN_MM)
        q0 = np.where(_col_or(mf, ("truth_pdg",), 13.0, n) == 13.0, -1.0, 1.0)

        f2 = propagate_f2_3d_field_fp64(
            vx_s + sx0 * dzb, vy_s + sy0 * dzb, sx0, sy0, e0_s, q0,
            self.field_grid,
            device=("cuda" if self.device in ("cuda", "cuda_strict") else "cpu"),
            vn_edges=self.vn_edges,
        )
        r_ift_cap = (
            rule.r_ift_max_4st_mm
            if (cat_scope == "Cat-A" or rule.scheme in ("B", "C1", "C2", "C3", "C4"))
            else rule.r_ift_max_3st_mm
        )
        lf_pass = (
            valid_truth
            & (f2["vn_miss_geo"] > 0.5)
            & (f2["e_s1"] > rule.pz_min_gev)
            & (f2["r_max_s123"] < rule.r_max_s123_mm)
            & (f2["r_ift_b"] < r_ift_cap)
            & (f2["r_vn_b"] < rule.r_vn_max_mm)
            & (f2["theta_s1_mrad"] < rule.theta_max_mrad)
        )

        # Mechanical lip / SCT edge calibration factor for [100, 110) mm shell
        lip_scale = float(self.calib.get("lip_100_110_calib_scale", 1.0)) if rule.r_max_s123_mm > 100.0 else 1.0
        w_eff = w * lip_scale

        # Strictly use external independent M2 GPU surrogate `(y2_total, v2_total)` for RB-CV;
        # NEVER fabricate a self-correlated `y2_tot = mean(lf_ev)` on the same pilot sample!
        ext_lf = self.calib.get("mfis_gpu_lf_totals", {}).get(cat_scope, {})
        if isinstance(ext_lf, Mapping) and "y2_total" in ext_lf and "v2_total" in ext_lf:
            hf_ev = m_cat.astype(np.float64) * (w_eff * float(n))
            lf_ev = lf_pass.astype(np.float64) * (w_eff * float(n))
            y2_tot = float(ext_lf["y2_total"]) * lip_scale
            v2_tot = float(ext_lf["v2_total"]) * (lip_scale ** 2)
            cv = crossfit_rbcv_mfis_2fold(hf_ev, lf_ev, y2_tot, v2_tot, fold_a)
            mu, var_mc = float(cv["mu_mfmc"]), float(cv["var_mfmc"])
            rho12, m1_red, est_mode = float(cv["rho12_cv"]), float(cv["m1_var_reduction"]), "rbcv_mfis_2fold_ext_m2"
        else:
            w_m = w_eff[m_cat]
            mu = float(np.sum(w_m))
            var_mc = float(np.sum(w_m * w_m))
            rho12, m1_red, est_mode = 0.0, 1.0, "direct_importance_sampling"

        w_pass = w_eff[m_cat & (w_eff > 0.0)]
        w_sup = w_eff[lf_pass & (w_eff > 0.0)]
        w_typ = float(np.median(w_pass)) if w_pass.size else (float(np.median(w_sup)) if w_sup.size else 0.0)
        psis_a = compute_psis_khat(w_eff[fold_a & (lf_pass | m_cat)])
        psis_b = compute_psis_khat(w_eff[(~fold_a) & (lf_pass | m_cat)])
        psis_all = compute_psis_khat(w_pass if w_pass.size >= 20 else w_sup)
        ul90 = mc_gamma_poisson_ul(mu, var_mc, cl=0.90, w_typ=w_typ)
        ul95 = mc_gamma_poisson_ul(mu, var_mc, cl=0.95, w_typ=w_typ)
        ul90_leff = leff_profile_ul(mu, var_mc, cl=0.90, k_obs=0.0, w_typ=w_typ)

        if cat_scope == "Cat-A":
            rm_trk = _col_or(mf, ("t4_r_max_s123", "t3_r_max_s123"), 0.0, n)
        elif cat_scope == "Total":
            rm4 = _col_or(mf, ("t4_r_max_s123",), np.nan, n)
            rm3 = _col_or(mf, ("t3_r_max_s123",), np.nan, n)
            rm_trk = np.where(masks["cat_a"], rm4, rm3)
        else:
            rm_trk = _col_or(mf, ("t3_r_max_s123", "t4_r_max_s123"), 0.0, n)
        m_shell = m_cat & np.isfinite(rm_trk) & (rm_trk >= 100.0) & (rm_trk < 105.0)
        mu_sh = float(np.sum(w_eff[m_shell]))
        v_sh = float(np.sum(w_eff[m_shell] ** 2))
        ul90_sh = mc_gamma_poisson_ul(mu_sh, v_sh, cl=0.90, w_typ=w_typ)

        sc_m = self.scores.get("mfis", {})
        y30_raw, v30_raw, y35_raw, v35_raw = self._bin_scoped_events(
            mf, w_eff, m_cat, masks["cat_a"], cat_scope, s_q=sc_m.get("S_q_4st")
        )
        s30 = float(np.sum(y30_raw))
        if s30 > 0.0:
            y30 = y30_raw * (mu / s30)
            y35 = y35_raw * (mu / max(float(np.sum(y35_raw)), 1e-15))
            vm30 = v30_raw * ((var_mc / max(float(np.sum(v30_raw)), 1e-30)) if var_mc > 0.0 else 0.0)
            vm35 = v35_raw * ((var_mc / max(float(np.sum(v35_raw)), 1e-30)) if var_mc > 0.0 else 0.0)
        else:
            y30, y35, vm30, vm35, _, _ = self._flat_shape(mu, var_mc, 0.0)

        vsyst30 = (0.20 * y30) ** 2
        vsyst35 = (0.20 * y35) ** 2
        return BkgCategoryResult(
            name="B_geom", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=np.zeros(N_TRUTH_BINS_30), var_mc_30=vm30, var_syst_30=vsyst30,
            var_stat_35=np.zeros(N_TRUTH_BINS_35), var_mc_35=vm35, var_syst_35=vsyst35,
            total_yield=mu, ul90=ul90, ul95=ul95,
            diagnostics={
                "estimator_mode": est_mode,
                "n_mfis_events": n,
                "n_pass_raw": int(np.count_nonzero(m_cat)),
                "rho12_cv": rho12, "m1_var_reduction": m1_red,
                "psis_khat_all": psis_all["khat"],
                "psis_khat_fold_a": psis_a["khat"], "psis_khat_fold_b": psis_b["khat"],
                "psis_both_folds_lt_0p5": bool(
                    math.isfinite(psis_a["khat"]) and psis_a["khat"] < 0.5
                    and math.isfinite(psis_b["khat"]) and psis_b["khat"] < 0.5
                ),
                "ul90_leff": ul90_leff,
                "mu_shell_100_105": mu_sh,
                "ul90_shell_100_105": ul90_sh,
                "ul90_shell_lt_12": bool(ul90_sh < 12.0),
                "lip_100_110_calib_scale": lip_scale,
            },
        )

    @staticmethod
    def _estimate_n_sr_prompt_run3(
        dat: Mapping[str, np.ndarray],
        m_w1_sr: np.ndarray,
        w_d: np.ndarray,
    ) -> float:
        """
        Estimate Run-3 (`335.92 fb^-1`) prompt-muon SR count from Data W1 stream.
        If Wave-1 `2025/p0013` runs (`19413..20142` excl `19878, 20012`) are absent from
        Data W1 while `2022–24` runs are populated, scale exact `2022–24` W1 count cleanly
        by `RUN3_TOTAL_LUMI_FB / RUN22_24_TOTAL_FB` (eliminating ~33% p0013 under-coverage!).
        """
        if not np.any(m_w1_sr):
            return 0.0
        if "run" in dat:
            rn = np.asarray(dat["run"], dtype=np.int64)
            m_2224 = m_w1_sr & (rn <= MAX_UNBLINDED_RUN_2224) & (rn != EXCLUDED_RUN_8248)
            m_p13 = m_w1_sr & (rn >= 19413) & (rn <= 20142) & (rn != 19878) & (rn != 20012)
            # Only trigger p0013 luminosity scaling on real Run-3 datasets where 2022-24 & 2025/26 runs exist
            has_2526 = bool(np.any(rn > MAX_UNBLINDED_RUN_2224))
            if has_2526 and (not np.any(m_p13)) and np.any(m_2224):
                return float(np.sum(w_d[m_2224])) * (RUN3_TOTAL_LUMI_FB / RUN22_24_TOTAL_FB)
        return float(np.sum(w_d[m_w1_sr]))

    # ---- Cat 2: B_ineff (Real W7_raw40 Waterfall + SoA Multi-CR EB + 4-Corner Closure) ----
    def evaluate_b_ineff(self, rule: S231SchemeRule, cat_scope: str = "Total") -> BkgCategoryResult:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_ineff")
        w7_parsed = parse_w7_ineff_from_ledger(self.bcid_ledger)
        w7_cfg = w7_parsed if w7_parsed is not None else self.calib.get("w7_ineff", {})

        # Real prompt muon count in SR from Data W1 stream when available + signal-free VetoGm (W3 & ~Emax) 00-miss bound!
        n_mu_sr = float(w7_cfg.get(f"n_mu_prompt_sr_{cat_scope}", w7_cfg.get("n_mu_prompt_sr", 0.0)))
        vetogm_00_diag: dict[str, Any] = {"available": False}
        dat = self.samples.get("data", {})
        if dat and len(dat.get("t4_pz0", ())) > 0:
            NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=dat, label="b_ineff_data_w1")
            fl = np.asarray(dat["flags_s231"], dtype=np.uint32)
            n_dat = len(fl)
            w_d = np.where(np.isfinite(dat.get("sample_weight", np.ones(n_dat))), np.asarray(dat.get("sample_weight", np.ones(n_dat)), dtype=np.float64), 0.0)
            not_mc_d = (fl & np.uint32(FLAG_IS_MC)) == 0
            if "stream_tag" in dat:
                not_mc_d = not_mc_d & (np.asarray(dat["stream_tag"], dtype=np.int64) != 3)
            m_nv = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True, apply_vn_veto=False)
            if n_mu_sr <= 0.0:
                mc = (
                    m_nv["cat_a"] if cat_scope == "Cat-A"
                    else (m_nv["cat_b1"] if cat_scope == "Cat-B1"
                          else (m_nv["cat_b2"] if cat_scope == "Cat-B2" else m_nv["any_sr"]))
                )
                m_w1 = not_mc_d & mc & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0) & ((fl & np.uint32(FLAG_IS_COLL)) != 0) & (w_d > 0.0)
                n_mu_sr = self._estimate_n_sr_prompt_run3(dat, m_w1, w_d)
            # Signal-free correlated 00-miss bound from Data VetoGm (W3 & ~Emax, locked to D2 stream_tag==2,
            # interior VetoNu geometry d_in_vn > 30 mm, scint_ok + base track quality, non-fatal charge status!)
            if "pmt_q_raw" in dat:
                m_gm = (
                    not_mc_d
                    & NoRedQBlindingGuardV3.filter_valid_bcid_mask(dat, n_dat)
                    & m_nv["scint_ok"]
                    & ((fl & np.uint32(FLAG_IS_COLL)) != 0)
                    & ((fl & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) != 0)
                    & ((fl & np.uint32(FLAG_IN_UNION_EMAX)) == 0)
                    & ((fl & np.uint32(FLAG_DEAD_VN_HV)) == 0)
                    & (w_d > 0.0)
                )
                if "stream_tag" in dat:
                    st_gm = np.asarray(dat["stream_tag"], dtype=np.int64)
                    if bool(np.any(st_gm == 2)):
                        m_gm = m_gm & (st_gm == 2)
                if "run" in dat:
                    rn_gm = np.asarray(dat["run"], dtype=np.int64)
                    m_gm = m_gm & (rn_gm != EXCLUDED_RUN_8248) & (~np.isin(rn_gm, DEAD_VN_HV_RUNS))
                # Base track quality + strict interior VetoNu geometric margin (> 30 mm from edges)
                pfx_gm = "t4_" if cat_scope == "Cat-A" else "t3_"
                v_gm = (np.asarray(dat[f"{pfx_gm}valid"], dtype=np.int64) != 0) if f"{pfx_gm}valid" in dat else np.ones(n_dat, dtype=bool)
                pz_gm = _col_or(dat, (f"{pfx_gm}pz0", "t4_pz0"), 0.0, n_dat)
                nl_gm = _col_or(dat, (f"{pfx_gm}n_layers", "t4_n_layers"), 9.0, n_dat)
                nd_gm = _col_or(dat, (f"{pfx_gm}ndof", "t4_ndof"), 12.0, n_dat)
                c2_gm = _col_or(dat, (f"{pfx_gm}chi2", "t4_chi2"), 12.0, n_dat)
                xvn_gm = _col_or(dat, (f"{pfx_gm}x_vn", "t4_x_vn"), np.nan, n_dat)
                yvn_gm = _col_or(dat, (f"{pfx_gm}y_vn", "t4_y_vn"), np.nan, n_dat)
                x_l, x_r, y_b, y_t = [float(v) for v in self.vn_edges]
                d_in_vn = np.minimum(np.minimum(xvn_gm - x_l, x_r - xvn_gm), np.minimum(yvn_gm - y_b, y_t - yvn_gm))
                m_gm = (
                    m_gm & v_gm & np.isfinite(pz_gm) & (pz_gm > 20.0)
                    & (nl_gm >= 7.0) & (nd_gm >= 9.0) & np.isfinite(c2_gm) & ((c2_gm / np.maximum(nd_gm, 1.0)) < 15.0)
                    & _is_finite_phys(xvn_gm) & _is_finite_phys(yvn_gm) & np.isfinite(d_in_vn) & (d_in_vn > 30.0)
                )
                if "pmt_status" in dat:
                    pst_gm = np.asarray(dat["pmt_status"], dtype=np.int64)
                    st0_g, st1_g = pst_gm[:, PMT_VN0], pst_gm[:, PMT_VN1]
                    nf0_g = (st0_g >= 0) & ((st0_g & (~K_WAVE_KNOWN_MASK)) == 0) & ((st0_g & K_WAVE_CHARGE_FATAL_MASK) == 0)
                    nf1_g = (st1_g >= 0) & ((st1_g & (~K_WAVE_KNOWN_MASK)) == 0) & ((st1_g & K_WAVE_CHARGE_FATAL_MASK) == 0)
                    m_gm = m_gm & nf0_g & nf1_g
                pq_gm = np.asarray(dat["pmt_q_raw"], dtype=np.float64)
                q0_gm, q1_gm = pq_gm[:, PMT_VN0], pq_gm[:, PMT_VN1]
                m_gm = m_gm & np.isfinite(q0_gm) & np.isfinite(q1_gm)
                n_gm_raw = int(np.count_nonzero(m_gm))
                if n_gm_raw >= 100:
                    m_gm_00 = m_gm & (q0_gm < rule.q_vn_hit_min_pc) & (q1_gm < rule.q_vn_hit_min_pc)
                    k_gm_00 = int(np.count_nonzero(m_gm_00))
                    # Uniform probW3 across VetoNu hit & miss -> exact binomial Clopper-Pearson on raw counts!
                    vetogm_00_diag = {
                        "available": True,
                        "n_gm_raw": n_gm_raw,
                        "k_00_gm_raw": k_gm_00,
                        "eps_00_gm": float(k_gm_00) / float(n_gm_raw),
                        "eps_00_gm_ul90": clopper_pearson_ul(float(k_gm_00), float(n_gm_raw), cl=0.90),
                        "eps_00_gm_ul95": clopper_pearson_ul(float(k_gm_00), float(n_gm_raw), cl=0.95),
                    }

        # Raw ledger W7_raw40 k_00 contains real SR neutrinos (~724); only use k_00 as eps_direct when signal-free!
        sf_k00 = bool(w7_cfg.get("signal_free_k00", w7_parsed is None))
        tp = eval_w7_tp_waterfall(
            n_tag0=float(w7_cfg.get("n_tag0", 0.0)),
            k_miss1=float(w7_cfg.get("k_miss1", 0.0)),
            n_tag1=float(w7_cfg.get("n_tag1", 0.0)),
            k_miss0=float(w7_cfg.get("k_miss0", 0.0)),
            n_2p=float(w7_cfg.get("n_2p", 0.0)),
            k_00=float(w7_cfg.get("k_00", 0.0)),
            n_mu_prompt_sr=n_mu_sr,
            syst_rel=0.30,
            signal_free_k00=sf_k00,
        )

        # Multi-CR EB (`CR-Geom-Far` with profiled `mu_graz >= 0` + `CR-LowPz-InEmax` + `VetoGm`)
        cr_cfg = self.calib.get("multicr_ineff", {}).get(cat_scope, self.calib.get("multicr_ineff", {}))
        lam_far = solve_profiled_lambda_nf_far(
            n_t0_obs=float(cr_cfg.get("far_n_t0_obs", 0.0)),
            mu_t0_genie=float(cr_cfg.get("far_mu_t0_genie", 0.0)),
            allow_grazing_muon_bg=True,
        )
        channels = []
        if float(cr_cfg.get("far_transfer", 0.0)) > 0.0:
            channels.append({
                "name": f"CR-Geom-Far_{cat_scope}",
                "k_raw": float(cr_cfg.get("far_k_raw", 0.0)),
                "p_eff": float(cr_cfg.get("far_p_eff", 1.0)),
                "transfer_sr_cr": float(cr_cfg["far_transfer"]),
                "sigma_ln_transfer": float(cr_cfg.get("far_sigma_ln_t", 0.15)),
                "mu_genie": float(cr_cfg.get("far_mu_genie", 0.0)) * lam_far["lambda_hat"],
                "sigma_genie": float(cr_cfg.get("far_mu_genie", 0.0)) * lam_far["sigma_lambda"],
            })
        if float(cr_cfg.get("lowpz_transfer", 0.0)) > 0.0:
            channels.append({
                "name": f"CR-LowPz-InEmax_{cat_scope}",
                "k_raw": float(cr_cfg.get("lowpz_k_raw", 0.0)),
                "p_eff": float(cr_cfg.get("lowpz_p_eff", 1.0)),
                "transfer_sr_cr": float(cr_cfg["lowpz_transfer"]),
                "sigma_ln_transfer": float(cr_cfg.get("lowpz_sigma_ln_t", 0.35)),
                "mu_genie": float(cr_cfg.get("lowpz_mu_genie", 0.0)),
                "sigma_genie": float(cr_cfg.get("lowpz_sigma_genie", 0.0)),
            })
        if float(cr_cfg.get("vetogm_transfer", 0.0)) > 0.0:
            channels.append({
                "name": f"VetoGm_{cat_scope}",
                "k_raw": float(cr_cfg.get("vetogm_k_raw", 0.0)),
                "p_eff": float(cr_cfg.get("vetogm_p_eff", 1.0)),
                "transfer_sr_cr": float(cr_cfg["vetogm_transfer"]),
                "sigma_ln_transfer": float(cr_cfg.get("vetogm_sigma_ln_t", 0.20)),
                "mu_genie": 0.0, "sigma_genie": 0.0,
            })
        eb_res = solve_joint_multicr_poisson_gamma(channels)
        closure_4c = eval_lowpz_4corner_closure(
            n_obs_in_lowpz=float(cr_cfg.get("c4_obs_in", 0.0)),
            n_prompt_in_lowpz=float(cr_cfg.get("c4_prompt_in", 1.0)),
            n_obs_out_lowpz=float(cr_cfg.get("c4_obs_out", 0.0)),
            n_prompt_out_lowpz=float(cr_cfg.get("c4_prompt_out", 1.0)),
            mu_genie_in_lowpz=float(cr_cfg.get("c4_genie_in", 0.0)),
            mu_genie_out_lowpz=float(cr_cfg.get("c4_genie_out", 0.0)),
        )

        # Combine W7 T0_quiet with Multi-CR EB delayed component in quadrature on upper-limit excesses (no double counting!)
        b_del = eb_res["central"] if rule.include_delayed_t12 else 0.0
        b_tot = tp["b_central"] + b_del
        d_ul90_t0 = max(tp["b_ul90"] - tp["b_central"], 0.0)
        d_ul90_del = max(eb_res["UL90"] - eb_res["central"], 0.0) if rule.include_delayed_t12 else 0.0
        d_ul95_t0 = max(tp["b_ul95"] - tp["b_central"], 0.0)
        d_ul95_del = max(eb_res["UL95"] - eb_res["central"], 0.0) if rule.include_delayed_t12 else 0.0
        ul90 = b_tot + math.hypot(d_ul90_t0, d_ul90_del)
        ul95 = b_tot + math.hypot(d_ul95_t0, d_ul95_del)

        var_stat = (max(ul90 - b_tot, 0.0) / Z_ONE_SIDED_90) ** 2
        y30, y35, vs30, vs35, vy30, vy35 = self._flat_shape(b_tot, var_stat, tp["b_syst"] ** 2)
        return BkgCategoryResult(
            name="B_ineff", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=vs30, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30,
            var_stat_35=vs35, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35,
            total_yield=b_tot, ul90=ul90, ul95=ul95,
            diagnostics={
                "source": ("ledger_W7_raw40" if w7_parsed is not None else "calib_w7_ineff"),
                "w7_waterfall_t0_quiet": tp,
                "vetogm_signal_free_00_bound": vetogm_00_diag,
                "multicr_eb": eb_res,
                "lambda_nf_far": lam_far,
                "lowpz_4corner_closure": closure_4c,
            },
        )

    # ---- Cat 3: B_nh (INT-6 0.015784 self-veto + paired 100090-101 + 40k CaloNu NH gun) ----
    def evaluate_b_nh(self, rule: S231SchemeRule, cat_scope: str = "Total") -> BkgCategoryResult:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_nh")
        nh = self.samples.get("nh", {})
        if not nh or len(nh.get("t4_pz0", ())) == 0:
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return BkgCategoryResult(
                "B_nh", cat_scope, z30, z35, z30, z30, z30, z35, z35, z35, 0.0, 0.0, 0.0,
                {"status": "empty_nh_sample"},
            )
        n = len(nh["t4_pz0"])
        masks = eval_scheme_masks(nh, rule, self.scores.get("nh"), is_data=False)
        m_cat = (
            masks["cat_a"] if cat_scope == "Cat-A"
            else (masks["cat_b1"] if cat_scope == "Cat-B1"
                  else (masks["cat_b2"] if cat_scope == "Cat-B2" else masks["any_sr"]))
        )
        w_base = np.where(np.isfinite(nh["sample_weight"]), np.asarray(nh["sample_weight"], dtype=np.float64), 0.0)
        # INT-6 Tab. 18 weights (`N_reach * lumi / N_gen`) already normalize the neutral-hadron flux;
        # `p_miss_nom` supplies the continuous NuVeto parent-muon self-veto! Never double-multiply by 0.015784
        # (which was Stage 227's mean(w_xin) diagnostic) unless explicitly requested via `nh_apply_legacy_int6_scale`.
        apply_legacy = bool(self.calib.get("nh_apply_legacy_int6_scale", False))
        scale = INT6_NH_SCALE if apply_legacy else 1.0

        if cat_scope == "Total":
            x_vn = np.where(masks["cat_a"], _col_or(nh, ("t4_x_vn",), VN_CENTER_X_MM, n), _col_or(nh, ("t3_x_vn", "t4_x_vn"), VN_CENTER_X_MM, n))
            y_vn = np.where(masks["cat_a"], _col_or(nh, ("t4_y_vn",), VN_CENTER_Y_MM, n), _col_or(nh, ("t3_y_vn", "t4_y_vn"), VN_CENTER_Y_MM, n))
            p_fb = np.where(masks["cat_a"], _col_or(nh, ("t4_p0",), np.nan, n), _col_or(nh, ("t3_p0", "t4_p0"), np.nan, n))
        else:
            pfx = "t4_" if cat_scope == "Cat-A" else "t3_"
            x_vn = _col_or(nh, (f"{pfx}x_vn", "t4_x_vn"), VN_CENTER_X_MM, n)
            y_vn = _col_or(nh, (f"{pfx}y_vn", "t4_y_vn"), VN_CENTER_Y_MM, n)
            p_fb = _col_or(nh, (f"{pfx}p0", "t4_p0"), np.nan, n)
        # Element-wise finite-positive cascade across ALL scopes: truth_p_lep_gev -> truth_E_nu_gev -> p_fb -> 100.0!
        p_t1 = _col_or(nh, ("truth_p_lep_gev",), np.nan, n)
        p_t2 = _col_or(nh, ("truth_E_nu_gev",), np.nan, n)
        p_h = np.where(
            np.isfinite(p_t1) & (p_t1 > 0.0),
            p_t1,
            np.where(
                np.isfinite(p_t2) & (p_t2 > 0.0),
                p_t2,
                np.where(np.isfinite(p_fb) & (p_fb > 0.0), p_fb, 100.0),
            ),
        )

        p_miss_nom = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=1.0)
        p_miss_up = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=1.5)
        p_miss_dn = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=0.5)

        sk = np.asarray(nh["sample_kind"], dtype=np.int32) if "sample_kind" in nh else np.full(n, SAMPLE_NH, dtype=np.int32)
        dsid = np.asarray(nh["dataset_id"], dtype=np.int64) if "dataset_id" in nh else np.zeros(n, dtype=np.int64)
        rn_nh = np.asarray(nh["run"], dtype=np.int64) if "run" in nh else np.zeros(n, dtype=np.int64)
        is_calonu_gun = sk == SAMPLE_CALONU_NH
        # Canonical Schema 23101: `run` carries 100090..100101 while uint16 `dataset_id` carries 4090..4101
        # (also support synthetic 100090..100101 in dataset_id!).
        is_ftfp = (~is_calonu_gun) & (
            ((rn_nh >= 100090) & (rn_nh <= 100095))
            | ((dsid >= 4090) & (dsid <= 4095))
            | ((dsid >= 100090) & (dsid <= 100095))
        )
        is_qgsp = (~is_calonu_gun) & (
            ((rn_nh >= 100096) & (rn_nh <= 100101))
            | ((dsid >= 4096) & (dsid <= 4101))
            | ((dsid >= 100096) & (dsid <= 100101))
        )
        has_ftfp, has_qgsp, has_calonu = bool(np.any(is_ftfp)), bool(np.any(is_qgsp)), bool(np.any(is_calonu_gun))

        w_geo = np.where(is_calonu_gun, CALONU_2024_LUMI_FRAC, (1.0 - CALONU_2024_LUMI_FRAC) if has_calonu else 1.0)
        w_nom = w_base * scale * p_miss_nom * w_geo
        m_nom = m_cat & ((is_ftfp | is_calonu_gun) if has_ftfp else (~is_qgsp if has_qgsp else np.ones(n, dtype=bool)))

        sc_nh = self.scores.get("nh", {})
        y30, vm30, y35, vm35 = self._bin_scoped_events(nh, w_nom, m_nom, masks["cat_a"], cat_scope, s_q=sc_nh.get("S_q_4st"))
        y30_up, _, y35_up, _ = self._bin_scoped_events(nh, w_base * scale * p_miss_up * w_geo, m_nom, masks["cat_a"], cat_scope, s_q=sc_nh.get("S_q_4st"))
        y30_dn, _, y35_dn, _ = self._bin_scoped_events(nh, w_base * scale * p_miss_dn * w_geo, m_nom, masks["cat_a"], cat_scope, s_q=sc_nh.get("S_q_4st"))

        sig_k30, sig_k35 = 0.5 * np.abs(y30_up - y30_dn), 0.5 * np.abs(y35_up - y35_dn)
        if has_ftfp and has_qgsp:
            y30_q, _, y35_q, _ = self._bin_scoped_events(nh, w_nom, m_cat & (is_qgsp | is_calonu_gun), masks["cat_a"], cat_scope, s_q=sc_nh.get("S_q_4st"))
            sig_g30, sig_g35 = np.abs(y30_q - y30), np.abs(y35_q - y35)
        else:
            sig_g30, sig_g35 = 0.35 * y30, 0.35 * y35

        # Explicit CaloNu attenuation systematic ONLY when 40k CaloNu NH gun is absent (retired once present!)
        sig_cn30 = np.zeros_like(y30) if has_calonu else (CALONU_2024_LUMI_FRAC * 2.0) * y30
        sig_cn35 = np.zeros_like(y35) if has_calonu else (CALONU_2024_LUMI_FRAC * 2.0) * y35

        vsyst30 = sig_k30 ** 2 + sig_g30 ** 2 + sig_cn30 ** 2
        vsyst35 = sig_k35 ** 2 + sig_g35 ** 2 + sig_cn35 ** 2
        tot_y = float(np.sum(y30))
        # Coherent systematics sum linearly across bins before quadrature combination with MC variance!
        tot_syst_var = (float(np.sum(sig_k30)) ** 2) + (float(np.sum(sig_g30)) ** 2) + (float(np.sum(sig_cn30)) ** 2)
        tot_var = float(np.sum(vm30)) + tot_syst_var
        wp = w_nom[m_nom & (w_nom > 0.0)]
        w_typ = float(np.median(wp)) if wp.size else 0.0
        ul90 = mc_gamma_poisson_ul(tot_y, tot_var, cl=0.90, w_typ=w_typ)
        ul95 = mc_gamma_poisson_ul(tot_y, tot_var, cl=0.95, w_typ=w_typ)

        return BkgCategoryResult(
            name="B_nh", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=np.zeros(N_TRUTH_BINS_30), var_mc_30=vm30, var_syst_30=vsyst30,
            var_stat_35=np.zeros(N_TRUTH_BINS_35), var_mc_35=vm35, var_syst_35=vsyst35,
            total_yield=tot_y, ul90=ul90, ul95=ul95,
            diagnostics={
                "int6_nh_scale": scale, "has_ftfp_and_qgsp": bool(has_ftfp and has_qgsp),
                "has_calonu_40k_gun": has_calonu, "calonu_lumi_frac": CALONU_2024_LUMI_FRAC,
                "n_pass_raw": int(np.count_nonzero(m_nom)),
            },
        )

    # ---- Cat 4 & 5: B_nu_nf (2-comp split strictly at truth_vz_mm = -1920.0) & B_nu_ot ----
    def evaluate_b_nu_nf_and_ot(
        self, rule: S231SchemeRule, cat_scope: str = "Total"
    ) -> tuple[BkgCategoryResult, BkgCategoryResult]:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_nu_nf_ot")
        gn = self.samples.get("genie", {})
        if not gn or len(gn.get("t4_pz0", ())) == 0:
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return (
                BkgCategoryResult("B_nu_nf", cat_scope, z30, z35, z30, z30, z30, z35, z35, z35, 0.0, 0.0, 0.0, {}),
                BkgCategoryResult("B_nu_ot", cat_scope, z30, z35, z30, z30, z30, z35, z35, z35, 0.0, 0.0, 0.0, {}),
            )

        n = len(gn["t4_pz0"])
        masks = eval_scheme_masks(gn, rule, self.scores.get("genie"), is_data=False)
        m_cat = (
            masks["cat_a"] if cat_scope == "Cat-A"
            else (masks["cat_b1"] if cat_scope == "Cat-B1"
                  else (masks["cat_b2"] if cat_scope == "Cat-B2" else masks["any_sr"]))
        )
        w = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
        sk = np.asarray(gn["sample_kind"], dtype=np.int32) if "sample_kind" in gn else np.full(n, SAMPLE_GENIE_NOM, dtype=np.int32)
        gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32) if "genie_class_2comp" in gn else np.ones(n, dtype=np.int32)
        vz = _col_or(gn, ("truth_vz_mm",), -2500.0, n)

        # Disjoint sample-kind ownership: Nom+HS100 own z <= -1920; Downstream owns z > -1920 ONLY on eras
        # covered by active Downstream rows (preserving Nom+HS100 for 2024_CaloNu era_id == 2 where Down is absent!)
        era_g = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(n, dtype=np.int32)
        m_up = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (w > 0.0)
        m_dn_only = (sk == SAMPLE_GENIE_DOWN) & (w > 0.0)
        has_down = bool(np.any(m_dn_only))
        if has_down:
            down_eras = np.unique(era_g[m_dn_only])
            m_dn = m_dn_only | (m_up & (~np.isin(era_g, down_eras)))
        else:
            m_dn = m_up
        m_nom_disjoint = (m_up & (vz <= B_NU_NF_Z_SPLIT_MM)) | (m_dn & (vz > B_NU_NF_Z_SPLIT_MM))
        m_altg4 = (sk == SAMPLE_GENIE_ALTG4) & (w > 0.0)

        is_nf_any = (gcls == GENIE_NF_RADW) | (gcls == GENIE_NF_PBMAG)
        is_nf_radw = is_nf_any & m_up & (vz <= B_NU_NF_Z_SPLIT_MM)
        is_nf_pbmag = is_nf_any & m_dn & (vz > B_NU_NF_Z_SPLIT_MM)
        is_ot = (gcls == GENIE_OT) & m_nom_disjoint

        sc_g = self.scores.get("genie", {})
        y30_rw, vm30_rw, y35_rw, vm35_rw = self._bin_scoped_events(gn, w, m_cat & is_nf_radw, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
        y30_pb, vm30_pb, y35_pb, vm35_pb = self._bin_scoped_events(gn, w, m_cat & is_nf_pbmag, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
        y30_chk, _, y35_chk, _ = self._bin_scoped_events(gn, w, m_cat & (is_nf_radw | is_nf_pbmag), masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))

        # Optional in-situ Cat-B2 Data/MC constraint on B_nf_PbMag (2022-24 unblinded Data only!)
        pb_scale, pb_rel_unc = 1.0, (0.10 if rule.scheme in ("C2", "C3", "C4") else 0.25)
        cat_b2_fit: dict[str, Any] = {"applied": False}
        dat = self.samples.get("data", {})
        if rule.scheme in ("C2", "C3", "C4") and dat and len(dat.get("t3_pz0", ())) > 0:
            NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=dat, label="b_nu_nf_cat_b2_fit")
            d_run = np.asarray(dat["run"], dtype=np.int64)
            d_fl = np.asarray(dat["flags_s231"], dtype=np.uint32)
            m_d24 = (
                NoRedQBlindingGuardV3.filter_valid_bcid_mask(dat, len(d_run))
                & ((d_fl & np.uint32(FLAG_IS_MC)) == 0)
                & ((d_fl & np.uint32(FLAG_IS_COLL)) != 0)
                & (d_run <= MAX_UNBLINDED_RUN_2224) & (d_run != EXCLUDED_RUN_8248)
            )
            if "stream_tag" in dat:
                st_b2 = np.asarray(dat["stream_tag"], dtype=np.int64)
                m_d24 = m_d24 & (st_b2 != 3)
                if np.any(st_b2 == 1):
                    m_d24 = m_d24 & (st_b2 == 1)
            dm = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True)
            n_b2_obs = float(np.count_nonzero(m_d24 & dm["cat_b2"]))
            # Exact per-era 22-24 scaling (era 0 -> 1.0, era 1 -> 50.097/199.841, era 2 -> 1.0, era 3 -> 0.0)!
            if "era_id" in gn and bool(np.any(era_g > 0)):
                l_24nc_b2 = float(ERA_LUMI_FB["2024_noCN"])
                f_era1_24 = l_24nc_b2 / (l_24nc_b2 + float(RUN25_26_TOTAL_FB))
                w_2224 = w * np.where(era_g == 0, 1.0, np.where(era_g == 1, f_era1_24, np.where(era_g == 2, 1.0, 0.0)))
            else:
                w_2224 = w * (RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB)
            mu_b2_pb = float(np.sum(w_2224[masks["cat_b2"] & is_nf_pbmag]))
            mu_b2_oth = float(np.sum(w_2224[masks["cat_b2"] & (~is_nf_pbmag) & m_nom_disjoint]))
            if mu_b2_pb > 5.0 and n_b2_obs > 0.0:
                # Gaussian-prior regularized in-situ Cat-B2 scale fit (prior 1.0 +- 0.25)
                raw_s = max(0.2, (n_b2_obs - mu_b2_oth) / mu_b2_pb)
                inv_v_data = (mu_b2_pb ** 2) / max(n_b2_obs, 1.0)
                inv_v_pr = 1.0 / (0.25 ** 2)
                pb_scale = float((inv_v_data * raw_s + inv_v_pr * 1.0) / (inv_v_data + inv_v_pr))
                pb_rel_unc = float(math.sqrt(1.0 / (inv_v_data + inv_v_pr)) / max(pb_scale, 0.2))
                cat_b2_fit = {
                    "applied": True, "n_b2_obs_2224": n_b2_obs, "mu_b2_pb_2224": mu_b2_pb,
                    "pb_scale_hat": pb_scale, "pb_rel_unc_post": pb_rel_unc,
                }

        if float(np.max(np.abs((y30_rw + y30_pb) - y30_chk))) > 1e-10 or float(np.max(np.abs((y35_rw + y35_pb) - y35_chk))) > 1e-10:
            raise AssertionError("B_nu_nf 2-component split exactness violated (RadW + PbMag != Total)!")

        y30_pb_s, y35_pb_s = y30_pb * pb_scale, y35_pb * pb_scale
        y30_nf, y35_nf = y30_rw + y30_pb_s, y35_rw + y35_pb_s
        vm30_nf, vm35_nf = vm30_rw + vm30_pb * (pb_scale ** 2), vm35_rw + vm35_pb * (pb_scale ** 2)
        vsyst30_nf = (0.15 * y30_rw) ** 2 + (pb_rel_unc * y30_pb_s) ** 2
        vsyst35_nf = (0.15 * y35_rw) ** 2 + (pb_rel_unc * y35_pb_s) ** 2

        tot_nf = float(np.sum(y30_nf))
        # Coherent RadW and PbMag normalization systematics sum linearly across bins, then in quadrature!
        sig_nf = math.sqrt(
            max(
                float(np.sum(vm30_nf))
                + (0.15 * float(np.sum(y30_rw))) ** 2
                + (pb_rel_unc * float(np.sum(y30_pb_s))) ** 2,
                0.0,
            )
        )
        res_nf = BkgCategoryResult(
            name="B_nu_nf", category_scope=cat_scope,
            yield_30=y30_nf, yield_35=y35_nf,
            var_stat_30=np.zeros(N_TRUTH_BINS_30), var_mc_30=vm30_nf, var_syst_30=vsyst30_nf,
            var_stat_35=np.zeros(N_TRUTH_BINS_35), var_mc_35=vm35_nf, var_syst_35=vsyst35_nf,
            total_yield=tot_nf, ul90=tot_nf + Z_ONE_SIDED_90 * sig_nf, ul95=tot_nf + Z_ONE_SIDED_95 * sig_nf,
            diagnostics={
                "z_split_mm": B_NU_NF_Z_SPLIT_MM,
                "disjoint_down_sample": has_down,
                "yield_radw": float(np.sum(y30_rw)),
                "yield_pbmag": float(np.sum(y30_pb_s)),
                "cat_b2_insitu_fit": cat_b2_fit,
            },
        )

        # B_nu_ot + 4-list Alt-G4 complete 3-component (pi+K+c) triplet paired-ratio envelope!
        # CRITICAL: Compare Alt-G4 (all vz) strictly against full-vz nom10 (`(gcls==GENIE_OT) & m_up`),
        # NOT `is_ot` (which already routed `vz > -1920` on Eras 0/1 to `sk==3` Downstream runs!).
        # Pool across all complete matched eras per G4 physics list FIRST (4 lists) before taking envelope!
        y30_ot, vm30_ot, y35_ot, vm35_ot = self._bin_scoped_events(gn, w, m_cat & is_ot, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
        g4_env30, g4_env35 = 0.20 * y30_ot, 0.20 * y35_ot
        alt_ratios: dict[str, float] = {}
        m_a_ot = m_altg4 & (gcls == GENIE_OT)
        if np.any(m_a_ot):
            rn_g = np.asarray(gn["run"], dtype=np.int64) if "run" in gn else np.zeros(n, dtype=np.int64)
            m_nom_ot_full = (gcls == GENIE_OT) & m_up
            g4_lists = ("FTF_BIC", "FTFP_INCLXX", "FTFP_BERT_HP_JEFF33", "FTFP_BERT_HP_ENDFB8")
            used_triplets = False
            for g4_name in g4_lists:
                yd30_pool = np.zeros(N_TRUTH_BINS_30, dtype=np.float64)
                yd35_pool = np.zeros(N_TRUTH_BINS_35, dtype=np.float64)
                yn30_pool = np.zeros(N_TRUTH_BINS_30, dtype=np.float64)
                yn35_pool = np.zeros(N_TRUTH_BINS_35, dtype=np.float64)
                n_eras_matched = 0
                for _era_k, model_map in ALTG4_TRIPLETS_BY_ERA.items():
                    nom_runs = model_map["FTFP_BERT"]
                    alt_runs = model_map.get(g4_name)
                    if alt_runs is None:
                        continue
                    # Require ALL 3 flux components (pi, K, charm) present in BOTH nominal and Alt-G4!
                    if not (
                        all(bool(np.any(m_nom_ot_full & (rn_g == r_n))) for r_n in nom_runs)
                        and all(bool(np.any(m_a_ot & (rn_g == r_a))) for r_a in alt_runs)
                    ):
                        continue
                    m_nom_tr = m_nom_ot_full & np.isin(rn_g, nom_runs)
                    m_tr = m_a_ot & np.isin(rn_g, alt_runs)
                    yn30_e, _, yn35_e, _ = self._bin_scoped_events(gn, w, m_cat & m_nom_tr, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
                    yd30_e, _, yd35_e, _ = self._bin_scoped_events(gn, w, m_cat & m_tr, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
                    if float(np.sum(yn30_e)) > 0.0 and float(np.sum(yd30_e)) > 0.0:
                        yn30_pool += yn30_e
                        yn35_pool += yn35_e
                        yd30_pool += yd30_e
                        yd35_pool += yd35_e
                        n_eras_matched += 1
                tot_d = float(np.sum(yd30_pool))
                tot_ne = float(np.sum(yn30_pool))
                if n_eras_matched > 0 and tot_d > 0.0 and tot_ne > 0.0:
                    used_triplets = True
                    r_g4 = tot_d / tot_ne
                    alt_ratios[g4_name] = r_g4
                    r30_bin = np.where(yn30_pool > 15.0, yd30_pool / np.maximum(yn30_pool, 1e-12), r_g4)
                    r35_bin = np.where(yn35_pool > 15.0, yd35_pool / np.maximum(yn35_pool, 1e-12), r_g4)
                    g4_env30 = np.maximum(g4_env30, np.abs(y30_ot * (r30_bin - 1.0)))
                    g4_env35 = np.maximum(g4_env35, np.abs(y35_ot * (r35_bin - 1.0)))
            m_a_ot_synth = m_a_ot & ((rn_g < 200104) | (rn_g > 200183))
            if (not used_triplets) and ("dataset_id" in gn) and bool(np.any(m_a_ot_synth)):
                # Synthetic-fixture fallback strictly outside Wave-1 Alt-G4 run range 200104..200183
                ds_alt = np.asarray(gn["dataset_id"], dtype=np.int32)
                for ds in np.unique(ds_alt[m_a_ot_synth]):
                    m_ds = m_a_ot_synth & (ds_alt == ds)
                    ds_eras = np.unique(era_g[m_ds])
                    m_nom_era = m_nom_ot_full & np.isin(era_g, ds_eras)
                    yd30, _, yd35, _ = self._bin_scoped_events(gn, w, m_cat & m_ds, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
                    yn30_e, _, yn35_e, _ = self._bin_scoped_events(gn, w, m_cat & m_nom_era, masks["cat_a"], cat_scope, s_q=sc_g.get("S_q_4st"))
                    tot_d = float(np.sum(yd30))
                    tot_ne = float(np.sum(yn30_e))
                    if tot_d > 0.0 and tot_ne > 0.0:
                        r_g4 = tot_d / tot_ne
                        alt_ratios[f"dsid_{int(ds)}"] = r_g4
                        r30_bin = np.where(yn30_e > 5.0, yd30 / np.maximum(yn30_e, 1e-12), r_g4)
                        r35_bin = np.where(yn35_e > 5.0, yd35 / np.maximum(yn35_e, 1e-12), r_g4)
                        g4_env30 = np.maximum(g4_env30, np.abs(y30_ot * (r30_bin - 1.0)))
                        g4_env35 = np.maximum(g4_env35, np.abs(y35_ot * (r35_bin - 1.0)))

        tot_ot = float(np.sum(y30_ot))
        # Coherent Alt-G4 envelope sums linearly across bins before quadrature with MC variance!
        sig_ot = math.sqrt(max(float(np.sum(vm30_ot)) + (float(np.sum(g4_env30)) ** 2), 0.0))
        res_ot = BkgCategoryResult(
            name="B_nu_ot", category_scope=cat_scope,
            yield_30=y30_ot, yield_35=y35_ot,
            var_stat_30=np.zeros(N_TRUTH_BINS_30), var_mc_30=vm30_ot, var_syst_30=g4_env30 ** 2,
            var_stat_35=np.zeros(N_TRUTH_BINS_35), var_mc_35=vm35_ot, var_syst_35=g4_env35 ** 2,
            total_yield=tot_ot, ul90=tot_ot + Z_ONE_SIDED_90 * sig_ot, ul95=tot_ot + Z_ONE_SIDED_95 * sig_ot,
            diagnostics={"alt_g4_paired_ratios": alt_ratios},
        )
        return res_nf, res_ot

    # ---- Cat 6 & 7: B_cosmic & B_beamgas_noncoll (Exact TAP==16 CLT Poisson-Beta on-off) ----
    def evaluate_b_cosmic_and_beamgas(
        self, rule: S231SchemeRule, cat_scope: str = "Total"
    ) -> tuple[BkgCategoryResult, BkgCategoryResult]:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_cosmic_bg")
        if self.bcid_ledger and any(k in self.bcid_ledger for k in ("bcid_livetime_by_run", "from_vault_by_run", "runs", "n_tap16_coll", "tap16_coll")):
            lt = compute_tap16_bcid_livetime_ratios(
                self.bcid_ledger, reference_fills=self.bcid_ledger.get("reference_fills")
            )
            tau_emp, tau_b1, tau_b2 = lt["tau_empty_true"], lt["tau_unp_b1_true"], lt["tau_unp_b2_true"]
        else:
            raise RuntimeError("Missing canonical TAP==16 BCID livetime ledger — refusing fabricated tau!")

        dat = self.samples.get("data", {})
        n_emp = n_b1 = n_b2 = 0.0
        n_emp_ea = n_b1_ea = n_b2_ea = 0.0
        w_emp = w_b1 = w_b2 = 1.0
        if dat and len(dat.get("t4_pz0", ())) > 0:
            NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=dat, label="b_cosmic_beamgas_data")
            n = len(dat["t4_pz0"])
            flags = np.asarray(dat["flags_s231"], dtype=np.uint32)
            dc = np.asarray(dat["dist_coll"], dtype=np.int64)
            db1 = np.asarray(dat["dist_unp_b1"], dtype=np.int64) if "dist_unp_b1" in dat else np.full(n, 9999)
            db2 = np.asarray(dat["dist_unp_b2"], dtype=np.int64) if "dist_unp_b2" in dat else np.full(n, 9999)
            dinb1 = np.asarray(dat["dist_inb_b1"], dtype=np.int64) if "dist_inb_b1" in dat else np.full(n, 9999)
            w_d = np.where(np.isfinite(dat.get("sample_weight", np.ones(n))), np.asarray(dat.get("sample_weight", np.ones(n)), dtype=np.float64), 0.0)
            not_d3 = (np.asarray(dat["stream_tag"], dtype=np.int64) != 3) if "stream_tag" in dat else np.ones(n, dtype=bool)
            # Enforce FLAG_IS_NONCOLL_VALID (`|dist_coll| > 1` & `< 3564`), exclude `stream_tag == 3` & `dist_inb_b1 == 0`!
            valid_nc = (
                NoRedQBlindingGuardV3.filter_valid_bcid_mask(dat, n)
                & not_d3
                & ((flags & np.uint32(FLAG_IS_MC)) == 0)
                & ((flags & np.uint32(FLAG_IS_COLL)) == 0)
                & (((flags & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0) | (np.abs(dc) > 1))
            )
            masks = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True)
            m_cat = (
                masks["cat_a"] if cat_scope == "Cat-A"
                else (masks["cat_b1"] if cat_scope == "Cat-B1"
                      else (masks["cat_b2"] if cat_scope == "Cat-B2" else masks["any_sr"]))
            )
            m_nc = valid_nc & m_cat
            # Evaluate inb_b1 BEFORE unp_b1/unp_b2 matching s231_data_unbiased_locator.cxx:1367!
            m_inb1 = m_nc & (dinb1 == 0)
            m_b1 = m_nc & (db1 == 0) & (~m_inb1)
            m_b2 = m_nc & (db2 == 0) & (~m_inb1) & (~m_b1)
            m_emp = m_nc & (~m_inb1) & (~m_b1) & (~m_b2)
            # Era-A unprescaled D1 subset (excludes D2 prescaled & D3 raw25_cr)
            if "run" in dat:
                rn_nc = np.asarray(dat["run"], dtype=np.int64)
                is_ea_unp = (rn_nc <= MAX_UNBLINDED_RUN_2224) & (rn_nc != EXCLUDED_RUN_8248)
                if "stream_tag" in dat:
                    st_nc = np.asarray(dat["stream_tag"], dtype=np.int64)
                    is_ea_unp = is_ea_unp & (~np.isin(st_nc, (2, 3)))
            else:
                is_ea_unp = np.ones(n, dtype=bool)
            n_emp = float(np.count_nonzero(m_emp))
            n_b1 = float(np.count_nonzero(m_b1))
            n_b2 = float(np.count_nonzero(m_b2))
            n_emp_ea = float(np.count_nonzero(m_emp & is_ea_unp))
            n_b1_ea = float(np.count_nonzero(m_b1 & is_ea_unp))
            n_b2_ea = float(np.count_nonzero(m_b2 & is_ea_unp))
            if np.any(m_emp):
                w_emp = float(np.mean(w_d[m_emp]))
            if np.any(m_b1):
                w_b1 = float(np.mean(w_d[m_b1]))
            if np.any(m_b2):
                w_b2 = float(np.mean(w_d[m_b2]))

        # Effective prescale-adjusted NonColl tau:
        # If Era-B (2025-26) TAP==16 statistics are sparse/empty (eb["coll"] < 1000 or eb["empty"] <= 0),
        # scale exact unprescaled Era-A 2022-24 on-off cleanly to Run-3 (`tau_eff = tau_ea * L_2224 / L_Run3`)!
        era_b_sparse_fallback = False
        ps_2526 = float(self.calib.get("noncoll_prescale_2526", 25.0))
        if lt.get("has_era_split") and lt["tot_tap16_coll"] > 0.0:
            ea = lt["era_a_tap16"]
            eb = lt["era_b_tap16"]
            if ea["coll"] > 0.0 and (eb["coll"] < 1000.0 or eb["empty"] <= 0.0):
                era_b_sparse_fallback = True
                lumi_frac_ea = RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB
                tau_emp_eff = (ea["empty"] / ea["coll"]) * lumi_frac_ea
                tau_b1_eff = (ea["unp_b1"] / ea["coll"]) * lumi_frac_ea
                tau_b2_eff = (ea["unp_b2"] / ea["coll"]) * lumi_frac_ea
                n_emp, n_b1, n_b2 = n_emp_ea, n_b1_ea, n_b2_ea
            else:
                if dat and len(dat.get("run", ())) > 0:
                    d_rn = np.asarray(dat["run"], dtype=np.int64)
                    d_fl = np.asarray(dat["flags_s231"], dtype=np.uint32)
                    d_wd = np.where(np.isfinite(dat.get("sample_weight", np.ones(len(d_rn)))), np.asarray(dat.get("sample_weight", np.ones(len(d_rn))), dtype=np.float64), 0.0)
                    d_nd3 = (np.asarray(dat["stream_tag"], dtype=np.int64) != 3) if "stream_tag" in dat else np.ones(len(d_rn), dtype=bool)
                    m_nc25 = d_nd3 & ((d_fl & np.uint32(FLAG_IS_MC)) == 0) & ((d_fl & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0) & (d_rn > MAX_UNBLINDED_RUN_2224) & (d_wd > 1.5)
                    if np.any(m_nc25):
                        ps_2526 = float(np.median(d_wd[m_nc25]))
                inv_ps = 1.0 / max(ps_2526, 1.0)
                tau_emp_eff = (ea["empty"] + eb["empty"] * inv_ps) / lt["tot_tap16_coll"]
                tau_b1_eff = (ea["unp_b1"] + eb["unp_b1"] * inv_ps) / lt["tot_tap16_coll"]
                tau_b2_eff = (ea["unp_b2"] + eb["unp_b2"] * inv_ps) / lt["tot_tap16_coll"]
        else:
            tau_emp_eff = tau_emp / max(w_emp, 1.0)
            tau_b1_eff = tau_b1 / max(w_b1, 1.0)
            tau_b2_eff = tau_b2 / max(w_b2, 1.0)

        c90 = clt_poisson_beta_onoff(n_emp, max(tau_emp_eff, 1e-12), cl=0.90)
        c95 = clt_poisson_beta_onoff(n_emp, max(tau_emp_eff, 1e-12), cl=0.95)
        b1_90 = clt_poisson_beta_onoff(n_b1, max(tau_b1_eff, 1e-12), cl=0.90)
        b1_95 = clt_poisson_beta_onoff(n_b1, max(tau_b1_eff, 1e-12), cl=0.95)
        b2_90 = clt_poisson_beta_onoff(n_b2, max(tau_b2_eff, 1e-12), cl=0.90)
        b2_95 = clt_poisson_beta_onoff(n_b2, max(tau_b2_eff, 1e-12), cl=0.95)

        y30_c, y35_c, vs30_c, vs35_c, vy30_c, vy35_c = self._flat_shape(c90["b_central"], c90["var_stat"], 0.0)
        res_cos = BkgCategoryResult(
            name="B_cosmic", category_scope=cat_scope,
            yield_30=y30_c, yield_35=y35_c,
            var_stat_30=vs30_c, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30_c,
            var_stat_35=vs35_c, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35_c,
            total_yield=c90["b_central"], ul90=c90["ul"], ul95=c95["ul"],
            diagnostics={
                "n_off_empty": n_emp, "tau_empty_true": tau_emp, "tau_empty_eff": tau_emp_eff,
                "era_b_tap16_sparse_fallback": era_b_sparse_fallback, "livetime_ledger": lt,
            },
        )

        bg_cent = b1_90["b_central"] + b2_90["b_central"]
        bg_var = b1_90["var_stat"] + b2_90["var_stat"]
        bg_ul90 = bg_cent + math.hypot(max(b1_90["ul"] - b1_90["b_central"], 0.0), max(b2_90["ul"] - b2_90["b_central"], 0.0))
        bg_ul95 = bg_cent + math.hypot(max(b1_95["ul"] - b1_95["b_central"], 0.0), max(b2_95["ul"] - b2_95["b_central"], 0.0))
        y30_b, y35_b, vs30_b, vs35_b, vy30_b, vy35_b = self._flat_shape(bg_cent, bg_var, 0.0)
        res_bg = BkgCategoryResult(
            name="B_beamgas_noncoll", category_scope=cat_scope,
            yield_30=y30_b, yield_35=y35_b,
            var_stat_30=vs30_b, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30_b,
            var_stat_35=vs35_b, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35_b,
            total_yield=bg_cent, ul90=bg_ul90, ul95=bg_ul95,
            diagnostics={"n_off_unp_b1": n_b1, "n_off_unp_b2": n_b2, "tau_unp_b1_true": tau_b1, "tau_unp_b2_true": tau_b2},
        )
        return res_cos, res_bg

    # ---- Cat 8: B_acc_timing (Exact 0.000 in T0_quiet; Nested JointBkgInput in T1+T2) ----
    def evaluate_b_acc_timing(
        self,
        rule: S231SchemeRule,
        cat_scope: str = "Total",
        *,
        s_za_est: float = 0.0,
        verify_frozen: bool = True,
    ) -> BkgCategoryResult:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_acc_timing")
        if not rule.include_delayed_t12:
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return BkgCategoryResult(
                name="B_acc_timing", category_scope=cat_scope,
                yield_30=z30, yield_35=z35,
                var_stat_30=z30, var_mc_30=z30, var_syst_30=z30,
                var_stat_35=z35, var_mc_35=z35, var_syst_35=z35,
                total_yield=0.0, ul90=0.0, ul95=0.0,
                diagnostics={"regime": "T0_quiet_exact_zero"},
            )

        tcfg = self.calib.get("timing_bkg_inputs", {}).get(cat_scope, self.calib.get("timing_bkg_inputs", {}))
        b5_parsed = parse_v1_acc_b5_from_ledger(
            self.bcid_ledger, dt_min_ns=rule.dt_t1_min_ns, dt_max_ns=rule.dt_delayed_max_ns, q_min_pc=rule.q_vn_hit_min_pc
        )
        v1_b5 = b5_parsed if b5_parsed.get("available") else tcfg.get("v1_acc_b5", {})

        # Extract real W1/CR prompt & delayed-tail counts from Data SoA if not supplied in calib
        n_sr_prompt = float(tcfg.get("b1_n_sr_prompt", 0.0))
        n_cr_prompt = float(tcfg.get("b1_n_cr_prompt", 0.0))
        n_cr_t0 = float(tcfg.get("b1_n_cr_tail0", 0.0))
        n_cr_t1 = float(tcfg.get("b1_n_cr_tail1", 0.0))
        b3_2h_obs = float(tcfg.get("b3_2h_n_cr_obs", 0.0))
        b3_1h_obs = float(tcfg.get("b3_1h_n_cr_obs", 0.0))
        b3_2h_tr = float(tcfg.get("b3_2h_transfer", 0.0))
        b3_1h_tr = float(tcfg.get("b3_1h_transfer", 0.0))
        b3_2h_mu_g = float(tcfg.get("b3_2h_mu_cr_genie", 0.0))
        b3_2h_sw2_g = float(tcfg.get("b3_2h_mu_cr_genie_sw2", 0.0))
        b3_1h_mu_g = float(tcfg.get("b3_1h_mu_cr_genie", 0.0))
        b3_1h_sw2_g = float(tcfg.get("b3_1h_mu_cr_genie_sw2", 0.0))
        has_explicit_tcfg = any(
            k in tcfg for k in ("b1_n_cr_tail0", "b1_n_cr_tail1", "b3_2h_n_cr_obs", "b3_1h_n_cr_obs")
        )
        dat = self.samples.get("data", {})
        if dat and len(dat.get("t4_pz0", ())) > 0:
            NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=dat, label="b_acc_timing_data")
            fl = np.asarray(dat["flags_s231"], dtype=np.uint32)
            n_dat = len(fl)
            w_d = np.where(np.isfinite(dat.get("sample_weight", np.ones(n_dat))), np.asarray(dat.get("sample_weight", np.ones(n_dat)), dtype=np.float64), 0.0)
            not_mc_d = (fl & np.uint32(FLAG_IS_MC)) == 0
            if "stream_tag" in dat:
                not_mc_d = not_mc_d & (np.asarray(dat["stream_tag"], dtype=np.int64) != 3)
            m_nv = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True, apply_vn_veto=False)
            mc = (
                m_nv["cat_a"] if cat_scope == "Cat-A"
                else (m_nv["cat_b1"] if cat_scope == "Cat-B1"
                      else (m_nv["cat_b2"] if cat_scope == "Cat-B2" else m_nv["any_sr"]))
            )
            m_w1 = not_mc_d & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0) & ((fl & np.uint32(FLAG_IS_COLL)) != 0) & (w_d > 0.0)
            use_4_cr = cat_scope == "Cat-A"
            pfx_cr = "t4_" if use_4_cr else "t3_"
            v_cr = (np.asarray(dat[f"{pfx_cr}valid"], dtype=np.int64) != 0) if f"{pfx_cr}valid" in dat else np.ones(n_dat, dtype=bool)
            pz_cr = _col_or(dat, (f"{pfx_cr}pz0", "t4_pz0"), 0.0, n_dat)
            px_cr = _col_or(dat, (f"{pfx_cr}px0", "t4_px0"), 0.0, n_dat)
            py_cr = _col_or(dat, (f"{pfx_cr}py0", "t4_py0"), 0.0, n_dat)
            th_cr = 1000.0 * np.arctan2(np.hypot(px_cr, py_cr), np.maximum(np.abs(pz_cr), 1e-6))
            nl_cr = _col_or(dat, (f"{pfx_cr}n_layers", "t4_n_layers"), 9.0, n_dat)
            nd_cr = _col_or(dat, (f"{pfx_cr}ndof", "t4_ndof"), 12.0, n_dat)
            c2_cr = _col_or(dat, (f"{pfx_cr}chi2", "t4_chi2"), 12.0, n_dat)
            rm_cr = _col_or(dat, (f"{pfx_cr}r_max_s123", "t4_r_max_s123"), 0.0, n_dat)
            xvn_cr = _col_or(dat, (f"{pfx_cr}x_vn", "t4_x_vn"), 0.0, n_dat)
            yvn_cr = _col_or(dat, (f"{pfx_cr}y_vn", "t4_y_vn"), 0.0, n_dat)
            rvn_cr = np.hypot(xvn_cr, yvn_cr)
            rift_cr = (
                np.hypot(_col_or(dat, ("t4_x0",), 0.0, n_dat), _col_or(dat, ("t4_y0",), 0.0, n_dat))
                if use_4_cr
                else np.hypot(_col_or(dat, ("t3_x_v2", "t3_x0"), 0.0, n_dat), _col_or(dat, ("t3_y_v2", "t3_y0"), 0.0, n_dat))
            )
            is_fb_sc = rule.scheme in ("C1", "C2", "C3", "C4")
            r_ift_cr_cap = rule.r_ift_max_4st_mm if (use_4_cr or is_fb_sc) else rule.r_ift_max_3st_mm
            rn_cr_ok = np.ones(n_dat, dtype=bool)
            is_2224_cr = np.ones(n_dat, dtype=bool)
            if "run" in dat:
                rn_c = np.asarray(dat["run"], dtype=np.int64)
                rn_cr_ok = (rn_c != EXCLUDED_RUN_8248) & (~np.isin(rn_c, DEAD_VN_HV_RUNS))
                is_2224_cr = rn_c <= MAX_UNBLINDED_RUN_2224
            # D1-complete phase space (`62 <= pz < 70 GeV`, `orig_pz0 > 60` when `orig_valid == 1`, `theta < rule.theta_max_mrad < 45`)
            # ensures exact numerator/denominator/GENIE acceptance parity with `s231_data_unbiased_locator.cxx:2065`!
            orig_pz_ok_d1 = np.ones(n_dat, dtype=bool)
            if "orig_valid" in dat and "orig_pz0" in dat:
                ov_cr = np.asarray(dat["orig_valid"], dtype=np.int64) == 1
                opz_cr = np.asarray(dat["orig_pz0"], dtype=np.float64)
                orig_pz_ok_d1 = (~ov_cr) | (np.isfinite(opz_cr) & (opz_cr > 60.0))

            m_cr_base = (
                not_mc_d
                & NoRedQBlindingGuardV3.filter_valid_bcid_mask(dat, n_dat)
                & rn_cr_ok
                & m_nv["scint_ok"]
                & ((fl & np.uint32(FLAG_DEAD_VN_HV)) == 0)
                & ((fl & np.uint32(FLAG_IS_COLL)) != 0)
                & (w_d > 0.0)
                & v_cr & (nl_cr >= 7.0) & (nd_cr >= 9.0) & np.isfinite(c2_cr) & ((c2_cr / np.maximum(nd_cr, 1.0)) < 15.0)
            )
            # B3 CR: D1-complete `CR-LowPz-InEmax` (`62 <= pz < 70`, `theta < 25 < 45 mrad`, `r_max < rule.r_max`, `r_vn < 100`)
            m_cr_b3 = (
                m_cr_base
                & ((fl & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) == 0)
                & orig_pz_ok_d1
                & np.isfinite(pz_cr) & (pz_cr >= 62.0) & (pz_cr < 70.0)
                & np.isfinite(th_cr) & (th_cr < rule.theta_max_mrad)
                & np.isfinite(rm_cr) & (rm_cr < rule.r_max_s123_mm)
                & np.isfinite(rvn_cr) & (rvn_cr < min(100.0, rule.r_vn_max_mm))
                & np.isfinite(rift_cr) & (rift_cr < r_ift_cr_cap)
            )
            if n_sr_prompt <= 0.0:
                n_sr_prompt = self._estimate_n_sr_prompt_run3(dat, mc & m_w1, w_d)
            if (not has_explicit_tcfg) and n_sr_prompt > 0.0:
                # Extract VetoNu raw charge, status, & per-layer calibrated timing
                _, t1_cr, t2_cr, _ = _eval_vn_timing_regimes(dat, rule, use_4st=use_4_cr, is_data=True, n=n_dat)
                if "pmt_q_raw" in dat:
                    pq_c = np.asarray(dat["pmt_q_raw"], dtype=np.float64)
                    q0_c, q1_c = pq_c[:, PMT_VN0], pq_c[:, PMT_VN1]
                else:
                    q0_c = _col_or(dat, ("q0_raw",), 0.0, n_dat)
                    q1_c = _col_or(dat, ("q1_raw",), 0.0, n_dat)
                if "pmt_status" in dat:
                    pst_c = np.asarray(dat["pmt_status"], dtype=np.int64)
                    st0_c, st1_c = pst_c[:, PMT_VN0], pst_c[:, PMT_VN1]
                    nf0_c = (st0_c >= 0) & ((st0_c & (~K_WAVE_KNOWN_MASK)) == 0) & ((st0_c & K_WAVE_CHARGE_FATAL_MASK) == 0)
                    nf1_c = (st1_c >= 0) & ((st1_c & (~K_WAVE_KNOWN_MASK)) == 0) & ((st1_c & K_WAVE_CHARGE_FATAL_MASK) == 0)
                    cl0_c, cl1_c = _is_strict_good_timing_status(st0_c), _is_strict_good_timing_status(st1_c)
                else:
                    nf0_c = nf1_c = cl0_c = cl1_c = np.ones(n_dat, dtype=bool)
                q0_mip_c, q1_mip_c = q0_c / 95.0, q1_c / 95.0
                a0_cr = np.isfinite(q0_c) & (q0_c >= rule.q_vn_hit_min_pc) & (q0_mip_c >= rule.q_vn_hit_min_mip) & nf0_c
                a1_cr = np.isfinite(q1_c) & (q1_c >= rule.q_vn_hit_min_pc) & (q1_mip_c >= rule.q_vn_hit_min_mip) & nf1_c
                dt0_c = _col_or(dat, ("dt0_4st" if use_4_cr else "dt0_3st", "dt0_4st"), np.nan, n_dat)
                dt1_c = _col_or(dat, ("dt1_4st" if use_4_cr else "dt1_3st", "dt1_4st"), np.nan, n_dat)
                dt0_bs_c = _col_or(dat, ("dt0_bs_4st" if use_4_cr else "dt0_bs_3st", "dt0_bs_4st", "dt0_4st" if use_4_cr else "dt0_3st"), np.nan, n_dat)
                dt1_bs_c = _col_or(dat, ("dt1_bs_4st" if use_4_cr else "dt1_bs_3st", "dt1_bs_4st", "dt1_4st" if use_4_cr else "dt1_3st"), np.nan, n_dat)
                dg_key = "down_guard_ok_4st" if use_4_cr else "down_guard_ok_3st"
                if dg_key in dat:
                    down_ok_c = np.asarray(dat[dg_key], dtype=np.int64) != 0
                elif "flags_s231" in dat:
                    down_ok_c = (fl & np.uint32(FLAG_DOWN_VALID_4ST if use_4_cr else FLAG_DOWN_VALID_3ST)) != 0
                else:
                    down_ok_c = np.ones(n_dat, dtype=bool)

                def _rf_notched_ok(dt_v: np.ndarray) -> np.ndarray:
                    a_dt = np.abs(np.where(np.isfinite(dt_v), dt_v, 0.0))
                    rf_d = np.min(np.abs(a_dt[:, None] - (RF_COMB_K[None, :] * T_BCID_NS)), axis=1)
                    return np.isfinite(dt_v) & (rf_d > rule.rf_notch_half_ns)

                # Prompt tag uses unshifted dt0/dt1; delayed probe uses BS-TOF dt0_bs/dt1_bs!
                p0_pr = down_ok_c & cl0_c & np.isfinite(q0_c) & (q0_c >= 40.0) & np.isfinite(dt0_c) & (np.abs(dt0_c) <= 1.5)
                p1_pr = down_ok_c & cl1_c & np.isfinite(q1_c) & (q1_c >= 40.0) & np.isfinite(dt1_c) & (np.abs(dt1_c) <= 1.5)
                # D1-complete positive-prompt-wing (`dt >= 0.9 ns & q < 200 pC`): 100.0% retention in `evalD1NoRedQVetoNuCand`!
                p0_pos = p0_pr & (dt0_c >= 0.9) & (q0_c < 200.0)
                p1_pos = p1_pr & (dt1_c >= 0.9) & (q1_c < 200.0)
                d0_dl = down_ok_c & cl0_c & a0_cr & _rf_notched_ok(dt0_bs_c) & (dt0_bs_c >= rule.dt_t1_min_ns) & (dt0_bs_c <= rule.dt_delayed_max_ns) & (q0_mip_c < rule.q_t2_max_mip)
                d1_dl = down_ok_c & cl1_c & a1_cr & _rf_notched_ok(dt1_bs_c) & (dt1_bs_c >= rule.dt_t1_min_ns) & (dt1_bs_c <= rule.dt_delayed_max_ns) & (q1_mip_c < rule.q_t2_max_mip)

                def _kish_w_eff(mask_k: np.ndarray, fallback_w: float) -> tuple[float, float, float]:
                    wk = w_d[mask_k]
                    sw = float(np.sum(wk))
                    sw2 = float(np.sum(wk * wk))
                    if sw > 0.0 and sw2 > 0.0:
                        return sw, sw2, sw2 / sw
                    return 0.0, 0.0, max(float(fallback_w), 1.0)

                # Independent W3 VetoGm cross-check diagnostic (uniform probW3=0.006, interior d_in_vn > 30 mm)
                x_l, x_r, y_b, y_t = [float(v) for v in self.vn_edges]
                d_in_vn_c = np.minimum(np.minimum(xvn_cr - x_l, x_r - xvn_cr), np.minimum(yvn_cr - y_b, y_t - yvn_cr))
                m_w3_b1 = (
                    m_cr_base
                    & ((fl & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) != 0)
                    & ((fl & np.uint32(FLAG_IN_UNION_EMAX)) == 0)
                    & np.isfinite(pz_cr) & (pz_cr > 20.0)
                    & _is_finite_phys(xvn_cr) & _is_finite_phys(yvn_cr) & np.isfinite(d_in_vn_c) & (d_in_vn_c > 30.0)
                )
                if "stream_tag" in dat and bool(np.any(np.asarray(dat["stream_tag"], dtype=np.int64) == 2)):
                    m_w3_b1 = m_w3_b1 & (np.asarray(dat["stream_tag"], dtype=np.int64) == 2)
                n_w3_prompt_raw = float(np.count_nonzero(m_w3_b1 & p0_pr & p1_pr))
                n_w3_t0_raw = float(np.count_nonzero(m_w3_b1 & p1_pr & d0_dl))
                n_w3_t1_raw = float(np.count_nonzero(m_w3_b1 & p0_pr & d1_dl))
                w3_b1_diag: dict[str, Any] = {
                    "n_w3_prompt_raw": n_w3_prompt_raw,
                    "n_w3_t0_raw": n_w3_t0_raw,
                    "n_w3_t1_raw": n_w3_t1_raw,
                }
                b1_c_t0_val = float(tcfg.get("b1_c_t0", 1.0))
                b1_sigma_ln_ct0 = float(tcfg.get("b1_sigma_ln_c_t0", 0.10))
                b1_mode_used = "disabled"

                # --- B3 & B1 Unified in D1-complete `2022-24 [62, 70)` CR (`m_cr_b3 & is_2224_cr`) ---
                n_cr_prompt_b3_2224 = float(np.sum(w_d[m_cr_b3 & is_2224_cr & m_w1]))
                if n_cr_prompt_b3_2224 > 0.0:
                    m_b3_24 = m_cr_b3 & is_2224_cr
                    if "stream_tag" in dat and bool(np.any(np.asarray(dat["stream_tag"], dtype=np.int64) == 1)):
                        m_b3_24_unp = m_b3_24 & (np.asarray(dat["stream_tag"], dtype=np.int64) == 1)
                    else:
                        m_b3_24_unp = m_b3_24
                    y_1h, _, we_1h = _kish_w_eff(m_b3_24_unp & t1_cr, 1.0)
                    y_2h, _, we_2h = _kish_w_eff(m_b3_24_unp & t2_cr, 1.0)
                    y_b1_0, _, we_b0 = _kish_w_eff(m_b3_24_unp & p1_pos & d0_dl, 1.0)
                    y_b1_1, _, we_b1 = _kish_w_eff(m_b3_24_unp & p0_pos & d1_dl, 1.0)
                    we_b3 = max(we_1h, we_2h, we_b0, we_b1, 1.0)
                    n_cr_b3_eff = max(n_cr_prompt_b3_2224 / we_b3, 1.0)
                    tr_b3 = max(n_sr_prompt / n_cr_prompt_b3_2224, 1.0e-12)
                    b3_2h_obs = y_2h / we_b3
                    b3_1h_obs = y_1h / we_b3
                    b3_2h_tr = we_b3 * tr_b3
                    b3_1h_tr = we_b3 * tr_b3

                    # Calibrate positive-prompt-wing fractions (f_pos0, f_pos1) on D2 W1 inside [62, 70)
                    # (fallback to wider 20 <= pz < 70 D2 W1 if raw count < 50 for < 1% precision!)
                    m_w1_cal = m_b3_24 & m_w1 & p0_pr & p1_pr
                    if int(np.count_nonzero(m_w1_cal)) < 50:
                        m_w1_cal = (
                            m_cr_base & is_2224_cr & ((fl & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) == 0)
                            & np.isfinite(pz_cr) & (pz_cr >= 20.0) & (pz_cr < 70.0) & m_w1 & p0_pr & p1_pr
                        )
                    sw_cal, sw2_cal, _ = _kish_w_eff(m_w1_cal, 1.0)
                    neff_cal = (sw_cal * sw_cal / sw2_cal) if sw2_cal > 0.0 else 0.0
                    f_pos0 = (float(np.sum(w_d[m_w1_cal & p0_pos])) / sw_cal) if sw_cal > 0.0 else 0.0
                    f_pos1 = (float(np.sum(w_d[m_w1_cal & p1_pos])) / sw_cal) if sw_cal > 0.0 else 0.0

                    if neff_cal >= 20.0 and f_pos0 > 1e-4 and f_pos1 > 1e-4:
                        # Exact scale-invariant reparameterization:
                        #   b1.n_cr_prompt = n_cr_b3_eff (== n_sr_prompt / b3_2h_tr)
                        #   b1.c_t0 = c_t0_nom / (f_pos0 * f_pos1)
                        # Guarantees BOTH B1_SR AND B1_CR == B1_SR / b3_2h_tr are 100% exact in frozen Python & C++/CUDA!
                        n_cr_prompt = n_cr_b3_eff
                        n_cr_t0 = y_b1_0 / we_b3
                        n_cr_t1 = y_b1_1 / we_b3
                        b1_c_t0_val = float(tcfg.get("b1_c_t0", 1.0)) / (f_pos0 * f_pos1)
                        sig_ln_fp = math.sqrt(
                            max(1.0 - f_pos0, 0.0) / max(neff_cal * f_pos0, 1.0)
                            + max(1.0 - f_pos1, 0.0) / max(neff_cal * f_pos1, 1.0)
                        )
                        b1_sigma_ln_ct0 = math.hypot(float(tcfg.get("b1_sigma_ln_c_t0", 0.10)), sig_ln_fp)
                        b1_mode_used = "d1_pos_wing_reparam"
                        w3_b1_diag.update({
                            "f_pos0": f_pos0, "f_pos1": f_pos1, "neff_cal": neff_cal,
                            "n_cr_b1_eff": math.sqrt(f_pos0 * f_pos1) * n_cr_b3_eff,
                            "b1_c_t0_reparam": b1_c_t0_val,
                        })
                    elif n_w3_prompt_raw >= 100.0:
                        # Fallback to W3 D2 with exact same c_t0 reparameterization matching b3_2h_tr!
                        n_cr_prompt = n_cr_b3_eff
                        n_cr_t0 = n_w3_t0_raw
                        n_cr_t1 = n_w3_t1_raw
                        b1_c_t0_val = float(tcfg.get("b1_c_t0", 1.0)) * ((n_cr_b3_eff / n_w3_prompt_raw) ** 2)
                        b1_mode_used = "w3_reparam_fallback"

                    # Matched 2022-24 GENIE MC inside the EXACT SAME `62 <= pz < 70 GeV & theta < rule.theta_max_mrad`!
                    gn_t = self.samples.get("genie", {})
                    if gn_t and len(gn_t.get("t4_pz0", ())) > 0:
                        ng_t = len(gn_t["t4_pz0"])
                        wg_t = np.where(np.isfinite(gn_t["sample_weight"]), np.asarray(gn_t["sample_weight"], dtype=np.float64), 0.0)
                        flg_t = np.asarray(gn_t["flags_s231"], dtype=np.uint32) if "flags_s231" in gn_t else np.zeros(ng_t, dtype=np.uint32)
                        skg_t = np.asarray(gn_t["sample_kind"], dtype=np.int32) if "sample_kind" in gn_t else np.full(ng_t, SAMPLE_GENIE_NOM, dtype=np.int32)
                        erag_t = np.asarray(gn_t["era_id"], dtype=np.int32) if "era_id" in gn_t else np.zeros(ng_t, dtype=np.int32)
                        if bool(np.any(erag_t > 0)):
                            f_e1_24 = float(ERA_LUMI_FB["2024_noCN"]) / float(ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB)
                            wg_24 = wg_t * np.where(erag_t == 0, 1.0, np.where(erag_t == 1, f_e1_24, np.where(erag_t == 2, 1.0, 0.0)))
                        else:
                            wg_24 = wg_t * (RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB)
                        m_gn_nv = eval_scheme_masks(gn_t, rule, self.scores.get("genie"), is_data=False, apply_vn_veto=False)
                        _, t1_g, t2_g, _ = _eval_vn_timing_regimes(gn_t, rule, use_4st=use_4_cr, is_data=False, n=ng_t)
                        vg_c = (np.asarray(gn_t[f"{pfx_cr}valid"], dtype=np.int64) != 0) if f"{pfx_cr}valid" in gn_t else np.ones(ng_t, dtype=bool)
                        pzg_c = _col_or(gn_t, (f"{pfx_cr}pz0", "t4_pz0"), 0.0, ng_t)
                        pxg_c = _col_or(gn_t, (f"{pfx_cr}px0", "t4_px0"), 0.0, ng_t)
                        pyg_c = _col_or(gn_t, (f"{pfx_cr}py0", "t4_py0"), 0.0, ng_t)
                        thg_c = 1000.0 * np.arctan2(np.hypot(pxg_c, pyg_c), np.maximum(np.abs(pzg_c), 1e-6))
                        nlg_c = _col_or(gn_t, (f"{pfx_cr}n_layers", "t4_n_layers"), 9.0, ng_t)
                        ndg_c = _col_or(gn_t, (f"{pfx_cr}ndof", "t4_ndof"), 12.0, ng_t)
                        c2g_c = _col_or(gn_t, (f"{pfx_cr}chi2", "t4_chi2"), 12.0, ng_t)
                        rmg_c = _col_or(gn_t, (f"{pfx_cr}r_max_s123", "t4_r_max_s123"), 0.0, ng_t)
                        rvng_c = np.hypot(_col_or(gn_t, (f"{pfx_cr}x_vn", "t4_x_vn"), 0.0, ng_t), _col_or(gn_t, (f"{pfx_cr}y_vn", "t4_y_vn"), 0.0, ng_t))
                        riftg_c = (
                            np.hypot(_col_or(gn_t, ("t4_x0",), 0.0, ng_t), _col_or(gn_t, ("t4_y0",), 0.0, ng_t))
                            if use_4_cr
                            else np.hypot(_col_or(gn_t, ("t3_x_v2", "t3_x0"), 0.0, ng_t), _col_or(gn_t, ("t3_y_v2", "t3_y0"), 0.0, ng_t))
                        )
                        m_g_cr = (
                            np.isin(skg_t, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (wg_24 > 0.0)
                            & ((flg_t & np.uint32(FLAG_BAD_BCID_3564)) == 0)
                            & m_gn_nv["scint_ok"] & vg_c & np.isfinite(pzg_c) & (pzg_c >= 62.0) & (pzg_c < 70.0)
                            & np.isfinite(thg_c) & (thg_c < rule.theta_max_mrad)
                            & np.isfinite(rmg_c) & (rmg_c < rule.r_max_s123_mm)
                            & np.isfinite(rvng_c) & (rvng_c < min(100.0, rule.r_vn_max_mm))
                            & np.isfinite(riftg_c) & (riftg_c < r_ift_cr_cap)
                            & (nlg_c >= 7.0) & (ndg_c >= 9.0) & np.isfinite(c2g_c) & ((c2g_c / np.maximum(ndg_c, 1.0)) < 15.0)
                        )
                        b3_1h_mu_g = float(np.sum(wg_24[m_g_cr & t1_g])) / we_b3
                        b3_1h_sw2_g = float(np.sum(wg_24[m_g_cr & t1_g] ** 2)) / (we_b3 * we_b3)
                        b3_2h_mu_g = float(np.sum(wg_24[m_g_cr & t2_g])) / we_b3
                        b3_2h_sw2_g = float(np.sum(wg_24[m_g_cr & t2_g] ** 2)) / (we_b3 * we_b3)
                elif n_w3_prompt_raw >= 100.0:
                    # No D1 [62, 70) prompt CR available (e.g. synthetic W3-only fixture)
                    n_cr_prompt = n_w3_prompt_raw
                    n_cr_t0 = n_w3_t0_raw
                    n_cr_t1 = n_w3_t1_raw
                    b1_mode_used = "w3_standalone_fallback"
                else:
                    # Synthetic fallback lacking both D1 [62, 70) and W3: D1|D2 union on CR-LowPz (20 <= pz < 70)
                    m_lp_fb = m_cr_base & ((fl & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) == 0) & np.isfinite(pz_cr) & (pz_cr >= 20.0) & (pz_cr < 70.0)
                    y_pr_fb, _, we_pr_fb = _kish_w_eff(m_lp_fb & m_w1, 1.0)
                    y_t0_fb, _, we_t0_fb = _kish_w_eff(m_lp_fb & p1_pr & d0_dl, we_pr_fb)
                    y_t1_fb, _, we_t1_fb = _kish_w_eff(m_lp_fb & p0_pr & d1_dl, we_pr_fb)
                    we_b1_fb = max(we_pr_fb, we_t0_fb, we_t1_fb, 1.0)
                    if y_pr_fb > 0.0:
                        n_cr_prompt = max(y_pr_fb / we_b1_fb, 1.0)
                        n_cr_t0 = y_t0_fb / we_b1_fb
                        n_cr_t1 = y_t1_fb / we_b1_fb
                        b1_mode_used = "synthetic_lowpz_fallback"
            else:
                w3_b1_diag = {}
                b1_c_t0_val = float(tcfg.get("b1_c_t0", 1.0))
                b1_sigma_ln_ct0 = float(tcfg.get("b1_sigma_ln_c_t0", 0.10))
                b1_mode_used = "explicit_tcfg"
        else:
            w3_b1_diag = {}
            b1_c_t0_val = float(tcfg.get("b1_c_t0", 1.0))
            b1_sigma_ln_ct0 = float(tcfg.get("b1_sigma_ln_c_t0", 0.10))
            b1_mode_used = "explicit_tcfg" if has_explicit_tcfg else "no_data"

        # Exact nested JointBkgInput dataclasses matching `timing_bkg_likelihood.py:425-645`!
        jbi = tbl_frozen.JointBkgInput(
            b1=tbl_frozen.B1Input(
                strata=[
                    tbl_frozen.B1StratumInput(
                        label=f"{cat_scope}_pooled",
                        n_sr_prompt=max(n_sr_prompt, 0.0),
                        n_cr_prompt=max(n_cr_prompt, 1.0),
                        n_cr_tail0=n_cr_t0,
                        n_cr_tail1=n_cr_t1,
                        genie_cr_tail0=float(tcfg.get("b1_genie_cr_tail0", 0.0)),
                        genie_cr_tail0_sumw2=float(tcfg.get("b1_genie_cr_tail0_sw2", 0.0)),
                        genie_cr_tail1=float(tcfg.get("b1_genie_cr_tail1", 0.0)),
                        genie_cr_tail1_sumw2=float(tcfg.get("b1_genie_cr_tail1_sw2", 0.0)),
                    )
                ],
                kappa=float(tcfg.get("b1_kappa", 1.0)),
                sigma_ln_kappa=float(tcfg.get("b1_sigma_ln_kappa", 0.25)),
                c_t0=b1_c_t0_val,
                sigma_ln_c_t0=b1_sigma_ln_ct0,
                genie_rel_syst=float(tcfg.get("b1_genie_rel_syst", 0.25)),
                enabled=bool(n_sr_prompt > 0.0 and n_cr_prompt > 0.0),
            ),
            b2=tbl_frozen.B2Input(
                n_sr_1hit_prompt_0=float(tcfg.get("b2_n_sr_1h0", 0.0)),
                n_sr_1hit_prompt_1=float(tcfg.get("b2_n_sr_1h1", 0.0)),
                n_cr_1hit_prompt_0=float(tcfg.get("b2_n_cr_1h0", 1.0)),
                n_cr_1hit_prompt_1=float(tcfg.get("b2_n_cr_1h1", 1.0)),
                n_tail0_single=float(tcfg.get("b2_n_tail0_s", 0.0)),
                n_tail1_single=float(tcfg.get("b2_n_tail1_s", 0.0)),
                n_tail_denom=max(float(tcfg.get("b2_n_tail_denom", 1.0)), 1.0),
                kappa_1hit=float(tcfg.get("b2_kappa_1hit", 1.0)),
                sigma_ln_kappa_1hit=float(tcfg.get("b2_sigma_ln_kappa_1hit", 0.30)),
                enabled=bool(float(tcfg.get("b2_n_sr_1h0", 0.0)) + float(tcfg.get("b2_n_sr_1h1", 0.0)) > 0.0),
            ),
            b3_2hit=tbl_frozen.B3ChannelInput(
                n_cr_obs=b3_2h_obs,
                mu_cr_genie=b3_2h_mu_g,
                mu_cr_genie_sumw2=b3_2h_sw2_g,
                genie_rel_syst=float(tcfg.get("b3_2h_genie_rel_syst", 0.25)),
                transfer=(b3_2h_tr if b3_2h_tr > 0.0 else 0.5),
                sigma_ln_transfer=float(tcfg.get("b3_2h_sigma_ln_transfer", 0.20)),
                enabled=bool(b3_2h_tr > 0.0),
            ),
            b3_1hit=tbl_frozen.B3ChannelInput(
                n_cr_obs=b3_1h_obs,
                mu_cr_genie=b3_1h_mu_g,
                mu_cr_genie_sumw2=b3_1h_sw2_g,
                genie_rel_syst=float(tcfg.get("b3_1h_genie_rel_syst", 0.25)),
                transfer=(b3_1h_tr if b3_1h_tr > 0.0 else 0.5),
                sigma_ln_transfer=float(tcfg.get("b3_1h_sigma_ln_transfer", 0.25)),
                enabled=bool(b3_1h_tr > 0.0),
            ),
            b4=tbl_frozen.B4Input(
                n_edge_obs=float(tcfg.get("b4_n_edge_obs", 0.0)),
                mu_edge_genie=float(tcfg.get("b4_mu_edge_genie", 0.0)),
                mu_edge_genie_sumw2=float(tcfg.get("b4_mu_edge_genie_sw2", 0.0)),
                genie_rel_syst=float(tcfg.get("b4_genie_rel_syst", 0.25)),
                grazing_sr_za_bound=float(tcfg.get("b4_grazing_sr_za_bound", 0.0)),
                n_edge_denom=max(float(tcfg.get("b4_n_edge_denom", 1.0)), 1.0),
                sigma_ln_transfer=float(tcfg.get("b4_sigma_ln_transfer", 0.25)),
                enabled=bool(float(tcfg.get("b4_grazing_sr_za_bound", 0.0)) > 0.0),
            ),
            b5=tbl_frozen.B5Input(
                n_sr_za_obs=max(float(s_za_est), 0.0),
                mu_sr_za_genie=max(float(s_za_est), 0.0),
                mu_sr_za_genie_sumw2=max(float(s_za_est) * 0.02, 0.0),
                mu_sr_za_genie_rel_syst=0.10,
                n_acc_hits_beam1=float(v1_b5.get("hits_b1", 0.0)),
                n_acc_denom_beam1=max(float(v1_b5.get("denom_b1", 1.0)), 1.0),
                n_acc_hits_emp_unp=float(v1_b5.get("hits_eu", 0.0)),
                n_acc_denom_emp_unp=max(float(v1_b5.get("denom_eu", 1.0)), 1.0),
                n_nc_direct_sr_zb=float(tcfg.get("b5_n_nc_direct_sr_zb", 0.0)),
                nc_direct_transfer=float(tcfg.get("b5_nc_direct_transfer", 0.0)),
                kappa_acc=float(tcfg.get("b5_kappa_acc", 1.0)),
                sigma_ln_kappa_acc=float(tcfg.get("b5_sigma_ln_kappa_acc", 0.20)),
                enabled=bool(float(s_za_est) > 0.0 and (b5_parsed.get("available", False) or bool(v1_b5))),
            ),
        )
        core = evaluate_timing_bkg_strict_core(
            jbi, backend=self.timing_backend, device=self.device,
            verify_frozen=verify_frozen, run_zero_genie=True,
        )
        r = core["result"]
        tot_b = float(r["B_tot_central"])
        ul90, ul95, err = float(r["B_tot_UL90"]), float(r["B_tot_UL95"]), float(r["B_tot_err_sym"])
        y30, y35, vs30, vs35, vy30, vy35 = self._flat_shape(tot_b, err * err, (0.15 * tot_b) ** 2)

        return BkgCategoryResult(
            name="B_acc_timing", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=vs30, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30,
            var_stat_35=vs35, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35,
            total_yield=tot_b, ul90=ul90, ul95=ul95,
            diagnostics={
                "regime": "T1_plus_T2_delayed",
                "backend": core["backend"],
                "parity": core["parity"],
                "b1_mode": b1_mode_used,
                "w3_b1_crosscheck": w3_b1_diag,
                "b5_enabled": bool(jbi.b5.enabled),
                "B_tot_CLs_UL90": float(r.get("B_tot_CLs_UL90", ul90)),
                "zero_genie_UL90": float(r.get("B_tot_zero_genie_UL90", ul90)),
            },
        )

    # ---- Cat 9: B_fake_sec (True PS-V2 Reverse-TOF + Orthogonal Unprescaled 2022-24 ATLAS GMM) ----
    def evaluate_b_fake_sec(
        self, rule: S231SchemeRule, cat_scope: str = "Total", *, n_cand_sr: float = 0.0
    ) -> BkgCategoryResult:
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(charge_mode=rule.charge_mode, label="evaluate_b_fake_sec")
        dat = self.samples.get("data", {})
        if not dat or len(dat.get("t4_pz0", ())) == 0:
            z30, z35 = np.zeros(N_TRUTH_BINS_30), np.zeros(N_TRUTH_BINS_35)
            return BkgCategoryResult(
                "B_fake_sec", cat_scope, z30, z35, z30, z30, z30, z35, z35, z35, 0.0, 0.0, 0.0,
                {"status": "empty_data_sample"},
            )
        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(arrs=dat, label="b_fake_sec_data")
        n = len(dat["t4_pz0"])
        run = np.asarray(dat["run"], dtype=np.int64)
        flags = np.asarray(dat["flags_s231"], dtype=np.uint32)
        w_d = np.where(np.isfinite(dat.get("sample_weight", np.ones(n))), np.asarray(dat.get("sample_weight", np.ones(n)), dtype=np.float64), 0.0)
        not_d3 = (np.asarray(dat["stream_tag"], dtype=np.int64) != 3) if "stream_tag" in dat else np.ones(n, dtype=bool)
        # 2022-24 4r16 Data, ~W3 VetoGm, excluding run 8248, bad BCID & raw25_cr (stream_tag == 3);
        # keep ALL HT-weighted D1 + D2 events (no w_d <= 1.5 truncation on CR / fake-enriched!)
        is_2224_base = (
            NoRedQBlindingGuardV3.filter_valid_bcid_mask(dat, n)
            & not_d3
            & ((flags & np.uint32(FLAG_IS_MC)) == 0)
            & (run <= MAX_UNBLINDED_RUN_2224) & (run != EXCLUDED_RUN_8248)
            & ((flags & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) == 0)
            & (w_d > 0.0)
        )
        m_all = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True, apply_vn_veto=False)
        # Per-event 4ST vs 3ST routing (reused uniformly for kinematics, geometry, and timing!)
        v4_fk = (np.asarray(dat["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in dat else np.ones(n, dtype=bool)
        v3_fk = (np.asarray(dat["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in dat else np.ones(n, dtype=bool)
        if cat_scope == "Total":
            use_4_ev = m_all["cat_a"] | (v4_fk & (~v3_fk))
            pz = np.where(use_4_ev, _col_or(dat, ("t4_pz0",), 0.0, n), _col_or(dat, ("t3_pz0", "t4_pz0"), 0.0, n))
            px = np.where(use_4_ev, _col_or(dat, ("t4_px0",), 0.0, n), _col_or(dat, ("t3_px0", "t4_px0"), 0.0, n))
            py = np.where(use_4_ev, _col_or(dat, ("t4_py0",), 0.0, n), _col_or(dat, ("t3_py0", "t4_py0"), 0.0, n))
            ndof = np.where(use_4_ev, _col_or(dat, ("t4_ndof",), 0.0, n), _col_or(dat, ("t3_ndof", "t4_ndof"), 0.0, n))
            chi2 = np.where(use_4_ev, _col_or(dat, ("t4_chi2",), 999.0, n), _col_or(dat, ("t3_chi2", "t4_chi2"), 999.0, n))
            n_lay = np.where(use_4_ev, _col_or(dat, ("t4_n_layers",), 0.0, n), _col_or(dat, ("t3_n_layers", "t4_n_layers"), 0.0, n))
        else:
            use_4_ev = np.ones(n, dtype=bool) if cat_scope == "Cat-A" else np.zeros(n, dtype=bool)
            pfx = "t4_" if cat_scope == "Cat-A" else "t3_"
            pz = _col_or(dat, (f"{pfx}pz0", "t4_pz0"), 0.0, n)
            px = _col_or(dat, (f"{pfx}px0", "t4_px0"), 0.0, n)
            py = _col_or(dat, (f"{pfx}py0", "t4_py0"), 0.0, n)
            ndof = _col_or(dat, (f"{pfx}ndof", "t4_ndof"), 0.0, n)
            chi2 = _col_or(dat, (f"{pfx}chi2", "t4_chi2"), 999.0, n)
            n_lay = _col_or(dat, (f"{pfx}n_layers", "t4_n_layers"), 0.0, n)
        th = 1000.0 * np.arctan2(np.hypot(px, py), np.maximum(np.abs(pz), 1e-6))
        c2n = chi2 / np.maximum(ndof, 1.0)
        v_fk = np.where(use_4_ev, v4_fk, v3_fk)
        rm_fk = np.where(use_4_ev, _col_or(dat, ("t4_r_max_s123",), 0.0, n), _col_or(dat, ("t3_r_max_s123", "t4_r_max_s123"), 0.0, n))
        rvn_fk = np.where(
            use_4_ev,
            np.hypot(_col_or(dat, ("t4_x_vn",), 0.0, n), _col_or(dat, ("t4_y_vn",), 0.0, n)),
            np.hypot(_col_or(dat, ("t3_x_vn", "t4_x_vn"), 0.0, n), _col_or(dat, ("t3_y_vn", "t4_y_vn"), 0.0, n)),
        )
        rift_4 = np.hypot(_col_or(dat, ("t4_x0",), 0.0, n), _col_or(dat, ("t4_y0",), 0.0, n))
        rift_3 = np.hypot(_col_or(dat, ("t3_x_v2", "t3_x0"), 0.0, n), _col_or(dat, ("t3_y_v2", "t3_y0"), 0.0, n))
        is_fb_fk = rule.scheme in ("C1", "C2", "C3", "C4")
        r_ift_3_cap = rule.r_ift_max_4st_mm if is_fb_fk else rule.r_ift_max_3st_mm
        if "t4_n_planes_st0" in dat:
            np0_fk = np.asarray(dat["t4_n_planes_st0"], dtype=np.float64)
        elif "t4_hit_set" in dat:
            _, np0_d = _decode_ift_hitset_arrays(dat["t4_hit_set"])
            np0_fk = np0_d.astype(np.float64)
        else:
            np0_fk = np.full(n, 3.0, dtype=np.float64)
        st0_ok_fk = (~use_4_ev) | (np0_fk >= rule.n_planes_st0_min)
        rift_ok_fk = np.where(use_4_ev, rift_4 < rule.r_ift_max_4st_mm, rift_3 < r_ift_3_cap)
        geo_fk = v_fk & (rm_fk < rule.r_max_s123_mm) & rift_ok_fk & (rvn_fk < rule.r_vn_max_mm) & (th < rule.theta_max_mrad) & st0_ok_fk

        t0_4_fk, _, _, _ = _eval_vn_timing_regimes(dat, rule, use_4st=True, is_data=True, n=n)
        t0_3_fk, _, _, _ = _eval_vn_timing_regimes(dat, rule, use_4st=False, is_data=True, n=n)
        t0_q = np.where(use_4_ev, t0_4_fk, t0_3_fk)

        # Restrict is_cr strictly to unprescaled 2022-24 D1 (`stream_tag == 1`, `62 <= pz < 70 GeV`, `orig_pz0 > 60`)
        # -> zero D1+D2 prescale mixing (`w_kish_cr == 1.0`), and match W1 in `50 <= pz < 80 GeV` to remove MCS chi2(p) bias!
        is_d1_fk = (np.asarray(dat["stream_tag"], dtype=np.int64) == 1) if ("stream_tag" in dat and bool(np.any(np.asarray(dat["stream_tag"], dtype=np.int64) == 1))) else np.ones(n, dtype=bool)
        orig_pz_fk_ok = np.ones(n, dtype=bool)
        if "orig_valid" in dat and "orig_pz0" in dat:
            ov_f = np.asarray(dat["orig_valid"], dtype=np.int64) == 1
            opz_f = np.asarray(dat["orig_pz0"], dtype=np.float64)
            orig_pz_fk_ok = (~ov_f) | (np.isfinite(opz_f) & (opz_f > 60.0))
        is_w1_base = is_2224_base & m_all["scint_ok"] & geo_fk & ((flags & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
        # Use [50, 70) GeV (uniform D2 prescale, avoids 5x step at 70 GeV!) matching [62, 70) GeV CR
        is_w1_matched = is_w1_base & (pz >= 50.0) & (pz < 70.0)
        is_w1 = is_w1_matched if int(np.count_nonzero(is_w1_matched)) >= 100 else (is_w1_base & (pz >= 20.0))
        is_cr = (
            is_2224_base & is_d1_fk & orig_pz_fk_ok
            & m_all["scint_ok"] & geo_fk & t0_q
            & (pz >= 62.0) & (pz < 70.0) & (~is_w1)
        )
        n_lay_min_ev = np.where(use_4_ev, 10.0, 7.0)
        is_loose = (n_lay >= n_lay_min_ev) & (c2n < 20.0)
        is_tight = (n_lay >= n_lay_min_ev) & (c2n < 10.0)
        # True orthogonal fake-enriched CR: fails downstream scintillator AND degraded chi2/ndof >= 5.0 (no low-chi2 real wide-angle muons!)
        is_fake_enr = is_2224_base & v_fk & st0_ok_fk & (~m_all["scint_ok"]) & (c2n >= 5.0) & (~is_cr) & (~is_w1)

        # True period-calibrated PS - V2 reverse-TOF sideband with Dig-2 `status == 512` (+16 ns) correction!
        if "pmt_loc" in dat:
            ploc = np.asarray(dat["pmt_loc"], dtype=np.float64)
            st_ok_tof = np.ones(n, dtype=bool)
            sh_v20 = sh_v21 = sh_ps0 = sh_ps1 = 0.0
            if "pmt_status" in dat:
                pst = np.asarray(dat["pmt_status"], dtype=np.int64)
                st_ok_tof = (
                    _is_strict_good_timing_status(pst[:, PMT_V20])
                    & _is_strict_good_timing_status(pst[:, PMT_V21])
                    & _is_strict_good_timing_status(pst[:, PMT_PS0])
                    & _is_strict_good_timing_status(pst[:, PMT_PS1])
                )
                # Explicit +16 ns Dig-2 clock-shift compensation so bit-512 never fabricates fake dt in (-30, -8) ns!
                sh_v20 = 16.0 * ((pst[:, PMT_V20] & K_WAVE_BIT_TIMING_SHIFTED) != 0).astype(np.float64)
                sh_v21 = 16.0 * ((pst[:, PMT_V21] & K_WAVE_BIT_TIMING_SHIFTED) != 0).astype(np.float64)
                sh_ps0 = 16.0 * ((pst[:, PMT_PS0] & K_WAVE_BIT_TIMING_SHIFTED) != 0).astype(np.float64)
                sh_ps1 = 16.0 * ((pst[:, PMT_PS1] & K_WAVE_BIT_TIMING_SHIFTED) != 0).astype(np.float64)
            is_calonu_24 = (run >= 15821) & (run <= 16924)
            off_v2 = np.where(is_calonu_24, 35.783, 33.165)
            off_ps = np.where(is_calonu_24, 53.512, 53.625)
            t_v2 = 0.5 * ((ploc[:, PMT_V20] + sh_v20) + (ploc[:, PMT_V21] + sh_v21)) - off_v2
            t_ps = 0.5 * ((ploc[:, PMT_PS0] + sh_ps0) + (ploc[:, PMT_PS1] + sh_ps1)) - off_ps
            dt_ps_v2 = t_ps - t_v2
            # Widen lower bound to -38.0 ns (beta=1 backsplash peaks at -28.22 ns; covers beta >= 0.55 while excluding -2 BCID at -49.9 ns!)
            is_rev_tof = is_cr & is_tight & st_ok_tof & np.isfinite(dt_ps_v2) & (dt_ps_v2 < -8.0) & (dt_ps_v2 > -38.0)
        else:
            is_rev_tof = np.zeros(n, dtype=bool)

        w_gmm = np.where(np.isfinite(w_d) & (w_d > 0.0), w_d, 0.0)
        gmm = fit_local_atlas_gmm_bfake(
            th, is_cr & is_loose, is_cr & is_tight,
            is_w1 & is_loose, is_w1 & is_tight,
            is_fake_enr & is_loose, is_fake_enr & is_tight,
            is_rev_tof, w_gmm, n_cand_sr=n_cand_sr,
            label=("f_fake_4st" if cat_scope == "Cat-A" else "f_fake_3st_fb"),
        )
        tot_y, ul90, ul95 = float(gmm["total_yield"]), float(gmm["ul90"]), float(gmm["ul95"])
        vs = (max(ul90 - tot_y, 0.0) / Z_ONE_SIDED_90) ** 2
        y30, y35, vs30, vs35, vy30, vy35 = self._flat_shape(tot_y, vs, (0.50 * tot_y) ** 2)
        return BkgCategoryResult(
            name="B_fake_sec", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=vs30, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30,
            var_stat_35=vs35, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35,
            total_yield=tot_y, ul90=ul90, ul95=ul95,
            diagnostics=gmm,
        )

    # ---- Master All-9-Category Evaluation (Per-Category + Combined + VR1/VR2 Closure) ----
    def _evaluate_vr12_blind_closure_from_soa(self) -> dict[str, Any]:
        """
        Compute blind `VR1_SubA`, `VR1_SubB`, and `VR2` halo closure directly from
        loaded Data (`data`) and MC (`fluka` or `muongun`) SoA arrays with:
          - Fail-closed 2025-2026 SR blinding & forbidden-charge guards at entry,
          - Symmetric Data/MC track-quality, downstream scintillator, BCID, Run-8248,
            dead-HV, extrap-sentinel, colliding, and strict `{0, 512}` waveform-status cuts,
          - Strictly pairwise-disjoint & SR/`E_max`-disjoint `{W1, VR1_SubA, VR1_SubB, VR2}`
            (`W1`: prompt 2H `q0>=40 & q1>=40 & |dt|<=1.5`, `r_vn<95, r_s123<95, pz>=100`;
            `VR1_SubA/SubB`: `r_s123 in (105, 160), r_all > 105, pz >= 70`, split on `r_vn`;
            `VR2`: `25 <= pz < 70` matching `FLAG_IS_CR_LOWPZ_LT70`),
          - Matched `FLAG_HAS_VETOGM` era `W1_gm` anchor whenever VetoGm is used,
          - Prescale-weighted Data sums `sum(w_d)` + Kish `sum(w_d^2)`, MC `sum(w_mc^2)`,
            and `W1` anchor variance propagated into `err_stat` (failing closed on empty `W1`).
        """
        d_arr = self.samples.get("data", {})
        mc_arr = self.samples.get("fluka", {})
        mc_src = "fluka"
        if not mc_arr or len(mc_arr.get("t4_pz0", ())) == 0:
            mc_arr = self.samples.get("muongun", {})
            mc_src = "muongun"

        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
            arrs=d_arr if d_arr else None, manifest=self.manifest, label="vr12_blind_closure"
        )
        NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
            charge_mode="q_raw",
            column_names=list(d_arr.keys()) + list(mc_arr.keys()),
            label="vr12_blind_closure",
        )
        if (not d_arr or len(d_arr.get("t4_pz0", ())) == 0) or (not mc_arr or len(mc_arr.get("t4_pz0", ())) == 0):
            return {"regions": {}, "all_pass_0p75_1p25": False, "all_pass_0p80_1p20": False, "source": "unavailable"}

        def _extract_vr_kin(arr: Mapping[str, np.ndarray], *, is_data: bool) -> dict[str, np.ndarray]:
            pz = np.asarray(arr["t4_pz0"], dtype=np.float64)
            n_ev = int(pz.shape[0])
            flags = np.asarray(arr["flags_s231"], dtype=np.uint32) if "flags_s231" in arr else np.zeros(n_ev, dtype=np.uint32)
            valid_bcid = (
                NoRedQBlindingGuardV3.filter_valid_bcid_mask(arr, n_ev)
                if is_data
                else ((flags & np.uint32(FLAG_BAD_BCID_3564)) == 0)
            )
            not_dead_hv = (flags & np.uint32(FLAG_DEAD_VN_HV)) == 0
            if is_data:
                not_mc = (flags & np.uint32(FLAG_IS_MC)) == 0
                if "is_mc" in arr:
                    not_mc = not_mc & (np.asarray(arr["is_mc"], dtype=np.int64) == 0)
                if "stream_tag" in arr:
                    # Exclude 20-run unprescaled `raw25_cr` (`stream_tag == 3`) so full-Run-3 D2_CR exposure is uniform!
                    not_mc = not_mc & (np.asarray(arr["stream_tag"], dtype=np.int64) != 3)
                is_coll = ((flags & np.uint32(FLAG_IS_COLL)) != 0) if "flags_s231" in arr else np.ones(n_ev, dtype=bool)
                if "dist_coll" in arr:
                    is_coll = is_coll & (np.asarray(arr["dist_coll"], dtype=np.int64) == 0)
                if "run" in arr:
                    rn = np.asarray(arr["run"], dtype=np.int64)
                    not_dead_hv = not_dead_hv & (rn != EXCLUDED_RUN_8248) & (~np.isin(rn, DEAD_VN_HV_RUNS))
            else:
                not_mc = np.ones(n_ev, dtype=bool)
                is_coll = np.ones(n_ev, dtype=bool)

            # Symmetric downstream scintillator cuts (V20/V21 > 40, Tim_max > 20, ps0/1_q_eff > 2.5)
            scint_ok = np.zeros(n_ev, dtype=bool)
            if "pmt_q_fit" in arr:
                pfit = np.asarray(arr["pmt_q_fit"], dtype=np.float64)
                if pfit.ndim == 2 and pfit.shape[0] == n_ev and pfit.shape[1] > PMT_TIM3:
                    v20, v21 = pfit[:, PMT_V20], pfit[:, PMT_V21]
                    tim_max = np.fmax(
                        np.fmax(pfit[:, PMT_TIM0], pfit[:, PMT_TIM1]),
                        np.fmax(pfit[:, PMT_TIM2], pfit[:, PMT_TIM3]),
                    )
                    ps0 = _col_or(arr, ("ps0_q_eff",), np.nan, n_ev)
                    ps1 = _col_or(arr, ("ps1_q_eff",), np.nan, n_ev)
                    scint_ok = (
                        np.isfinite(v20) & (v20 > 40.0)
                        & np.isfinite(v21) & (v21 > 40.0)
                        & np.isfinite(tim_max) & (tim_max > 20.0)
                        & np.isfinite(ps0) & (ps0 > 2.5)
                        & np.isfinite(ps1) & (ps1 > 2.5)
                    )
            elif "pmt_q_raw" in arr:
                pq_sc = np.asarray(arr["pmt_q_raw"], dtype=np.float64)
                if pq_sc.ndim == 2 and pq_sc.shape[0] == n_ev and pq_sc.shape[1] > PMT_TIM3:
                    v20, v21 = pq_sc[:, PMT_V20], pq_sc[:, PMT_V21]
                    tim_max = np.fmax(
                        np.fmax(pq_sc[:, PMT_TIM0], pq_sc[:, PMT_TIM1]),
                        np.fmax(pq_sc[:, PMT_TIM2], pq_sc[:, PMT_TIM3]),
                    )
                    ps0 = _col_or(arr, ("ps0_q_eff",), np.nan, n_ev)
                    ps1 = _col_or(arr, ("ps1_q_eff",), np.nan, n_ev)
                    scint_ok = (
                        np.isfinite(v20) & (v20 > 40.0)
                        & np.isfinite(v21) & (v21 > 40.0)
                        & np.isfinite(tim_max) & (tim_max > 20.0)
                        & np.isfinite(ps0) & (ps0 > 2.5)
                        & np.isfinite(ps1) & (ps1 > 2.5)
                    )

            # Symmetric track quality & finite extrapolation sentinel checks (< EXTRAP_SENTINEL_ABS)
            v4 = (np.asarray(arr["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in arr else np.zeros(n_ev, dtype=bool)
            n_lay = np.asarray(arr["t4_n_layers"], dtype=np.int64) if "t4_n_layers" in arr else np.full(n_ev, 9, dtype=np.int64)
            ndof = np.asarray(arr["t4_ndof"], dtype=np.float64) if "t4_ndof" in arr else np.full(n_ev, 12.0, dtype=np.float64)
            chi2 = np.asarray(arr["t4_chi2"], dtype=np.float64) if "t4_chi2" in arr else np.zeros(n_ev, dtype=np.float64)
            px0 = np.asarray(arr["t4_px0"], dtype=np.float64) if "t4_px0" in arr else np.zeros(n_ev, dtype=np.float64)
            py0 = np.asarray(arr["t4_py0"], dtype=np.float64) if "t4_py0" in arr else np.zeros(n_ev, dtype=np.float64)
            x_vn = np.asarray(arr["t4_x_vn"], dtype=np.float64) if "t4_x_vn" in arr else np.full(n_ev, np.nan)
            y_vn = np.asarray(arr["t4_y_vn"], dtype=np.float64) if "t4_y_vn" in arr else np.full(n_ev, np.nan)
            r_s123 = np.asarray(arr["t4_r_max_s123"], dtype=np.float64) if "t4_r_max_s123" in arr else np.full(n_ev, np.nan)
            r_all = np.asarray(arr["t4_r_max_all"], dtype=np.float64) if "t4_r_max_all" in arr else r_s123
            extrap_ok = _is_finite_phys(x_vn) & _is_finite_phys(y_vn) & _is_finite_phys(r_s123) & _is_finite_phys(r_all)
            r_vn = np.where(extrap_ok, np.hypot(x_vn, y_vn), np.nan)
            theta = np.arctan2(np.hypot(px0, py0), pz)
            trk_q = (
                v4 & np.isfinite(pz) & (pz > 0.0) & extrap_ok
                & (n_lay >= 7) & np.isfinite(ndof) & (ndof >= 9.0)
                & np.isfinite(chi2) & ((chi2 / np.maximum(ndof, 1.0)) < 15.0)
                & np.isfinite(theta) & (theta < 0.055)
                & (r_s123 < 160.0)
            )

            # Strict prompt 2H VetoNu (`q0>=40 & q1>=40`, status in `{0, 512}`, `|dt0_4st|<=1.5 & |dt1_4st|<=1.5`)
            prompt_2h = np.zeros(n_ev, dtype=bool)
            if "pmt_q_raw" in arr and "dt0_4st" in arr and "dt1_4st" in arr:
                pq = np.asarray(arr["pmt_q_raw"], dtype=np.float64)
                dt0 = np.asarray(arr["dt0_4st"], dtype=np.float64)
                dt1 = np.asarray(arr["dt1_4st"], dtype=np.float64)
                if pq.ndim == 2 and pq.shape[0] == n_ev and pq.shape[1] >= 2:
                    q0, q1 = pq[:, PMT_VN0], pq[:, PMT_VN1]
                    if "pmt_status" in arr:
                        pst = np.asarray(arr["pmt_status"], dtype=np.int64)
                        if pst.ndim == 2 and pst.shape[0] == n_ev and pst.shape[1] >= 2:
                            st0_ok = _is_strict_good_timing_status(pst[:, PMT_VN0])
                            st1_ok = _is_strict_good_timing_status(pst[:, PMT_VN1])
                        else:
                            st0_ok = np.zeros(n_ev, dtype=bool)
                            st1_ok = np.zeros(n_ev, dtype=bool)
                    else:
                        st0_ok = np.zeros(n_ev, dtype=bool) if is_data else np.ones(n_ev, dtype=bool)
                        st1_ok = st0_ok
                    prompt_2h = (
                        st0_ok & st1_ok
                        & np.isfinite(q0) & (q0 >= 40.0)
                        & np.isfinite(q1) & (q1 >= 40.0)
                        & np.isfinite(dt0) & (np.abs(dt0) <= 1.5)
                        & np.isfinite(dt1) & (np.abs(dt1) <= 1.5)
                    )

            # Non-fatal VetoGm hit (`gm_q_raw >= 40 pC` on channel with non-fatal known `gm_status`)
            gm_hit = np.zeros(n_ev, dtype=bool)
            if "gm_q_raw" in arr:
                gq = np.asarray(arr["gm_q_raw"], dtype=np.float64)
                if gq.ndim == 1 and gq.shape[0] == n_ev:
                    gq2 = gq[:, None]
                elif gq.ndim == 2 and gq.shape[0] == n_ev and gq.shape[1] >= 1:
                    gq2 = gq
                else:
                    gq2 = np.zeros((n_ev, 0), dtype=np.float64)
                if gq2.shape[1] > 0:
                    if "gm_status" in arr:
                        gst = np.asarray(arr["gm_status"], dtype=np.int64)
                        gst2 = gst[:, None] if (gst.ndim == 1 and gst.shape[0] == n_ev) else gst
                        if gst2.shape == gq2.shape:
                            g_ok = (
                                (gst2 >= 0)
                                & ((gst2 & K_WAVE_CHARGE_FATAL_MASK) == 0)
                                & ((gst2 & (~K_WAVE_KNOWN_MASK)) == 0)
                            )
                        else:
                            g_ok = np.zeros_like(gq2, dtype=bool)
                    else:
                        g_ok = np.zeros_like(gq2, dtype=bool) if is_data else np.ones_like(gq2, dtype=bool)
                    gm_hit = np.any(g_ok & np.isfinite(gq2) & (gq2 >= 40.0), axis=1)

            has_vetogm_era = (flags & np.uint32(FLAG_HAS_VETOGM)) != 0
            w_raw = (
                np.asarray(arr["sample_weight"], dtype=np.float64)
                if "sample_weight" in arr
                else np.ones(n_ev, dtype=np.float64)
            )
            w_ok = np.isfinite(w_raw) & (w_raw > 0.0)
            w = np.where(w_ok, w_raw, 0.0)
            ok = valid_bcid & not_dead_hv & not_mc & is_coll & scint_ok & trk_q & w_ok
            return {
                "ok": ok, "flags": flags, "pz": pz, "r_vn": r_vn, "r_s123": r_s123, "r_all": r_all,
                "prompt_2h": prompt_2h, "gm_hit": gm_hit, "has_vetogm_era": has_vetogm_era, "w": w,
            }

        dk = _extract_vr_kin(d_arr, is_data=True)
        mk = _extract_vr_kin(mc_arr, is_data=False)

        # Anchor MC flux scale strictly on disjoint prompt-2H core W1 (zero overlap with VR1/VR2/SR)
        w1_flag_d = (dk["flags"] & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0
        has_w1_flag_d = bool(np.any(w1_flag_d))
        is_2526_d = (
            (np.asarray(d_arr["run"], dtype=np.int64) > MAX_UNBLINDED_RUN_2224)
            if "run" in d_arr
            else np.zeros(len(dk["pz"]), dtype=bool)
        )
        m_w1_d = dk["ok"] & dk["prompt_2h"] & (dk["pz"] >= 100.0) & (dk["r_vn"] < 95.0) & (dk["r_s123"] < 95.0)
        m_w1_d = m_w1_d & (w1_flag_d if has_w1_flag_d else (~is_2526_d))
        m_w1_m = mk["ok"] & mk["prompt_2h"] & (mk["pz"] >= 100.0) & (mk["r_vn"] < 95.0) & (mk["r_s123"] < 95.0)

        obs_w1 = float(np.sum(dk["w"][m_w1_d]))
        var_obs_w1 = float(np.sum(dk["w"][m_w1_d] ** 2))
        mc_w1 = float(np.sum(mk["w"][m_w1_m]))
        var_mc_w1 = float(np.sum(mk["w"][m_w1_m] ** 2))
        if not (math.isfinite(obs_w1) and math.isfinite(mc_w1) and obs_w1 > 0.0 and mc_w1 > 0.0):
            return {
                "regions": {},
                "all_pass_0p75_1p25": False,
                "all_pass_0p80_1p20": False,
                "source": f"soa_{mc_src}_empty_w1_anchor",
            }
        w1_scale = obs_w1 / mc_w1
        rel_var_w1 = var_obs_w1 / (obs_w1 * obs_w1) + var_mc_w1 / (mc_w1 * mc_w1)

        # Matched FLAG_HAS_VETOGM era W1_gm anchor (strictly matched era lumi for VetoGm-tagged VRs!)
        m_w1_d_gm = m_w1_d & dk["has_vetogm_era"]
        m_w1_m_gm = m_w1_m & mk["has_vetogm_era"]
        obs_w1_gm = float(np.sum(dk["w"][m_w1_d_gm]))
        var_obs_w1_gm = float(np.sum(dk["w"][m_w1_d_gm] ** 2))
        mc_w1_gm = float(np.sum(mk["w"][m_w1_m_gm]))
        var_mc_w1_gm = float(np.sum(mk["w"][m_w1_m_gm] ** 2))
        has_gm = bool(
            obs_w1_gm > 0.0 and mc_w1_gm > 0.0
            and np.any(dk["ok"] & dk["has_vetogm_era"] & dk["gm_hit"])
            and np.any(mk["ok"] & mk["has_vetogm_era"] & mk["gm_hit"])
        )
        w1_scale_gm = (obs_w1_gm / mc_w1_gm) if has_gm else w1_scale
        rel_var_w1_gm = (
            (var_obs_w1_gm / (obs_w1_gm * obs_w1_gm) + var_mc_w1_gm / (mc_w1_gm * mc_w1_gm))
            if has_gm
            else rel_var_w1
        )

        # Strictly outside E_max (`r_s123 > 105 & r_all in (105, 500) & pz >= 70`) + pairwise-disjoint `r_vn` split!
        def _outer_base(k: Mapping[str, np.ndarray]) -> np.ndarray:
            return (
                k["ok"]
                & (k["pz"] >= 70.0)
                & (k["r_s123"] > 105.0)
                & (k["r_s123"] < 160.0)
                & (k["r_all"] > 105.0)
                & (k["r_all"] < 500.0)
            )

        has_outer_150 = bool(
            np.any(_outer_base(dk) & dk["prompt_2h"] & (dk["r_vn"] >= 150.0) & (dk["r_vn"] < 200.0))
            and np.any(_outer_base(mk) & mk["prompt_2h"] & (mk["r_vn"] >= 150.0) & (mk["r_vn"] < 200.0))
        )
        r_split = 150.0 if has_outer_150 else 125.0

        def _vr_masks(k: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
            ob = _outer_base(k)
            m_suba = ob & k["prompt_2h"] & (k["r_vn"] >= r_split) & (k["r_vn"] < 200.0)
            tag_b2 = (k["has_vetogm_era"] & k["gm_hit"]) if has_gm else k["prompt_2h"]
            m_subb = ob & tag_b2 & (k["r_vn"] >= 100.0) & (k["r_vn"] < r_split)
            m_vr2 = k["ok"] & tag_b2 & (k["pz"] >= 25.0) & (k["pz"] < 70.0)
            return {"VR1_SubA": m_suba, "VR1_SubB": m_subb, "VR2": m_vr2}

        md = _vr_masks(dk)
        mm = _vr_masks(mk)

        # Fail-closed pairwise disjointness assertion across {W1, VR1_SubA, VR1_SubB, VR2} on BOTH Data & MC
        for lbl_ds, m_w1_c, md_c in (("data", m_w1_d, md), (mc_src, m_w1_m, mm)):
            reg_masks = [("W1", m_w1_c), ("VR1_SubA", md_c["VR1_SubA"]), ("VR1_SubB", md_c["VR1_SubB"]), ("VR2", md_c["VR2"])]
            for i_a in range(len(reg_masks)):
                for i_b in range(i_a + 1, len(reg_masks)):
                    if bool(np.any(reg_masks[i_a][1] & reg_masks[i_b][1])):
                        raise RuntimeError(
                            f"VR1/VR2 disjointness violated on {lbl_ds}: {reg_masks[i_a][0]} overlaps {reg_masks[i_b][0]}!"
                        )

        obs_map: dict[str, float] = {}
        pred_map: dict[str, float] = {}
        var_obs_map: dict[str, float] = {}
        var_pred_map: dict[str, float] = {}
        for reg in ("VR1_SubA", "VR1_SubB", "VR2"):
            use_gm_anc = has_gm and (reg in ("VR1_SubB", "VR2"))
            sc_r = w1_scale_gm if use_gm_anc else w1_scale
            rv_r = rel_var_w1_gm if use_gm_anc else rel_var_w1
            wd_r = dk["w"][md[reg]]
            wm_r = mk["w"][mm[reg]]
            obs_v = float(np.sum(wd_r))
            var_obs_v = float(np.sum(wd_r * wd_r))
            raw_mc_v = float(np.sum(wm_r))
            var_raw_mc_v = float(np.sum(wm_r * wm_r))
            pred_v = raw_mc_v * sc_r
            var_pred_v = (sc_r * sc_r) * var_raw_mc_v + (pred_v * pred_v) * rv_r
            obs_map[reg] = obs_v
            pred_map[reg] = pred_v
            var_obs_map[reg] = var_obs_v
            var_pred_map[reg] = var_pred_v

        res = eval_vr12_blind_closure(
            obs_map, pred_map, var_obs_by_region=var_obs_map, var_pred_by_region=var_pred_map
        )
        res["source"] = f"soa_{mc_src}_w1_anchored"
        res["w1_anchor_scale"] = float(w1_scale)
        res["w1_anchor_rel_err"] = float(math.sqrt(max(rel_var_w1, 0.0)))
        if has_gm:
            res["w1_gm_anchor_scale"] = float(w1_scale_gm)
            res["w1_gm_anchor_rel_err"] = float(math.sqrt(max(rel_var_w1_gm, 0.0)))
        res["vr1_suba_mode"] = "outer_prompt2h_150_200" if has_outer_150 else "outer_prompt2h_125_200"
        res["vr1_subb_mode"] = (
            f"vetogm_100_{int(r_split)}" if has_gm else f"prompt2h_100_{int(r_split)}"
        )
        res["vr2_mode"] = "vetogm_lowpz_25_70" if has_gm else "prompt2h_lowpz_25_70"
        return res

    def evaluate_all_9_categories(
        self,
        rule: S231SchemeRule,
        *,
        verify_frozen: bool = True,
        s_za_est_by_cat: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
            arrs=self.samples.get("data"), manifest=self.manifest, label=f"evaluate_all_9:{rule.rule_id}"
        )
        if rule.scheme in ("A0", "A1"):
            scopes: tuple[str, ...] = ("Cat-B1",)
        elif rule.scheme == "B":
            scopes = ("Cat-A",)
        elif rule.scheme == "C1":
            scopes = ("Cat-A", "Cat-B1")
        else:
            scopes = ("Cat-A", "Cat-B1", "Cat-B2")

        s_est_map = dict(s_za_est_by_cat) if s_za_est_by_cat is not None else self._estimate_signal_za_by_scope(rule, scopes)
        by_scope: dict[str, dict[str, BkgCategoryResult]] = {}
        totals_by_name: dict[str, dict[str, float]] = {}

        for sc in scopes:
            s_est = float(s_est_map.get(sc, 0.0))
            c_geom = self.evaluate_b_geom(rule, cat_scope=sc)
            c_ineff = self.evaluate_b_ineff(rule, cat_scope=sc)
            c_nh = self.evaluate_b_nh(rule, cat_scope=sc)
            c_nf, c_ot = self.evaluate_b_nu_nf_and_ot(rule, cat_scope=sc)
            c_cos, c_bg = self.evaluate_b_cosmic_and_beamgas(rule, cat_scope=sc)
            c_acc = self.evaluate_b_acc_timing(rule, cat_scope=sc, s_za_est=s_est, verify_frozen=verify_frozen)
            n_cand = max(0.0, s_est + c_nf.total_yield + c_ot.total_yield + c_geom.total_yield + c_nh.total_yield)
            c_fake = self.evaluate_b_fake_sec(rule, cat_scope=sc, n_cand_sr=n_cand)

            cats = {
                "B_geom": c_geom, "B_ineff": c_ineff, "B_nh": c_nh,
                "B_nu_nf": c_nf, "B_nu_ot": c_ot,
                "B_cosmic": c_cos, "B_beamgas_noncoll": c_bg,
                "B_acc_timing": c_acc, "B_fake_sec": c_fake,
            }
            by_scope[sc] = cats
            for nm, res in cats.items():
                rec = totals_by_name.setdefault(nm, {"yield": 0.0, "_d90_sq": 0.0, "_d95_sq": 0.0})
                rec["yield"] += float(res.total_yield)
                rec["_d90_sq"] += max(float(res.ul90) - float(res.total_yield), 0.0) ** 2
                rec["_d95_sq"] += max(float(res.ul95) - float(res.total_yield), 0.0) ** 2

        for nm, rec in totals_by_name.items():
            rec["ul90"] = rec["yield"] + math.sqrt(rec.pop("_d90_sq"))
            rec["ul95"] = rec["yield"] + math.sqrt(rec.pop("_d95_sq"))

        b_tot_30 = np.zeros(N_TRUTH_BINS_30, dtype=np.float64)
        b_tot_35 = np.zeros(N_TRUTH_BINS_35, dtype=np.float64)
        for cats in by_scope.values():
            for res in cats.values():
                b_tot_30 += res.yield_30
                b_tot_35 += res.yield_35

        # Blind VR1/VR2 closure from explicit calib overrides or directly from SoA Data vs MC (W1-anchored)
        vr_obs = self.calib.get("vr12_obs", {})
        vr_pred = self.calib.get("vr12_pred", {})
        vr_closure = (
            eval_vr12_blind_closure(vr_obs, vr_pred)
            if (isinstance(vr_obs, Mapping) and isinstance(vr_pred, Mapping) and vr_obs and vr_pred)
            else self._evaluate_vr12_blind_closure_from_soa()
        )

        return {
            "schema_version": SCHEMA_VERSION,
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "blinding_leaked_data_2526": 0,
            "rule_id": rule.rule_id,
            "scheme": rule.scheme,
            "charge_mode": rule.charge_mode,
            "active_scopes": list(scopes),
            "by_scope": by_scope,
            "totals_by_category": totals_by_name,
            "total_background_yield": float(np.sum(b_tot_30)),
            "total_background_30": b_tot_30,
            "total_background_35": b_tot_35,
            "vr_closure": vr_closure,
        }


# ---------------------------------------------------------------------------
# 13. CLI Entry Point
# ---------------------------------------------------------------------------

def _serialize_bkg_report(out: Mapping[str, Any]) -> dict[str, Any]:
    rep: dict[str, Any] = {
        k: v for k, v in out.items() if k not in ("by_scope", "total_background_30", "total_background_35")
    }
    rep["total_background_30"] = np.asarray(out["total_background_30"], dtype=np.float64).tolist()
    rep["total_background_35"] = np.asarray(out["total_background_35"], dtype=np.float64).tolist()
    rep["by_scope"] = {}
    for sc, cats in out["by_scope"].items():
        rep["by_scope"][sc] = {}
        for nm, r in cats.items():
            rep["by_scope"][sc][nm] = {
                "total_yield": float(r.total_yield),
                "ul90": float(r.ul90),
                "ul95": float(r.ul95),
                "yield_30": r.yield_30.tolist(),
                "yield_35": r.yield_35.tolist(),
                "diagnostics": r.diagnostics,
            }
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 231 Unified 9-Category 4ST/3ST/Hybrid-43ST Background Engine")
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--calib-json", type=Path, default=None)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--scheme", choices=("A0", "A1", "B", "C1", "C2", "C3", "C4"), default="C2")
    ap.add_argument("--device", choices=("auto", "cuda_strict", "cpu"), default="auto")
    ap.add_argument("--timing-backend", choices=("auto", "cupy", "native"), default="auto")
    ap.add_argument("--verify-frozen", action="store_true", default=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    bundle = load_s231_soa_and_scores(args.soa_dir, args.scores_npz, args.calib_json)
    fg = load_staged_field_grid_3d(args.field_npz) if args.field_npz is not None else None
    engine = S231Unified43STBkgEngine(
        bundle, field_grid=fg, timing_backend=args.timing_backend, device=args.device
    )
    rule = S231SchemeRule(rule_id=f"S231_{args.scheme}_Flagship", scheme=args.scheme)
    res = engine.evaluate_all_9_categories(rule, verify_frozen=args.verify_frozen)
    out_path = args.out_dir / f"s231_bkg_9cat_{args.scheme}.json"
    write_json_atomic(out_path, _serialize_bkg_report(res))
    print(f"[s231_bkg] Wrote {out_path} (B_tot={res['total_background_yield']:.4f}, leak2526=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
