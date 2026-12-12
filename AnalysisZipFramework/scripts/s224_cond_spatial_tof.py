#!/usr/bin/env python3
"""
Stage 224 WP1 — Event-by-Event Conditional 4D Spatial Density p(r0, r1 | x_obs)
+ 9-Point Sigma-Point Pushforward + Analytical Mirror-WLS Kalman Update.

Implements Stage 224 Plan §3 Module 1 & Audit Checklist A-WP1:
  1. Strict 1-CPU-core + local Tesla T4 CUDA execution (`OMP/OPENBLAS/MKL/NUMEXPR/NUMBA=1`,
     `torch.set_num_threads(1)`, `xgboost` `nthread=1, device="cuda"`).
  2. Exact inner join of 55-run Geant4 HITS (`bs_hits_xy_55runs.root`) with Run3PhysicsVault
     V7 GENIE Tier-1 (`s223_vault_tier1_genie.root`) on `(run, eventID)` asserting 0 duplicate
     keys and >99.9% join rate, plus >=99.9% HITS vertex-match rate.
  3. Exact Trap S224-1 Sim-to-Real forward-folding parity across ALL samples:
       - 55 HITS GENIE runs: forward-fold exact `g4_dt2d_wf_peak_per[k]` onto MC `t_tw{0,1}_no2d`
         and `dt{0,1}` (NEVER train on raw MC `dtime=0` times!).
       - 14 non-HITS GENIE runs (in `predict_cond_tof_batch`): deterministic `SplitMix64(run, eventID)`
         sample `(r0_syn, r1_syn) ~ p_prior(r0, r1 | x_nontime)` + learned `sigma_wf(x)` jitter,
         pushed through period `p`'s exact `VetoNuTofSurface`.
       - FLUKA V6 prompt muons: forward-fold `T_{k,cell}(r_trk)` onto `t_tw{0,1}_no2d` for exact
         algebraic identity with Real Data prompt muons.
  4. Exact `VetoNuTofSurface` bilinear + outermost-3-cell OLS extrapolation on
     `Omega_VN = [-140, +160] x [-196, +154] mm` bit-matched to `bs_hits_xy_extractor.cxx:291-328`
     to `< 1e-12` (verified automatically at runtime).
  5. 5-fold strictly run-grouped CV (`StratifiedGroupKFold` / `GroupKFold` by MC run) comparing:
       - `M0a`: Point lookup `A_point_omega`
       - `M0b`: Stage 223 winner `F_dual_D2fixed_E2` (`alpha_x=0.44, alpha_y=0.35`)
       - `M1a`: 4D Bounded Tangent-Gaussian (`M=1`) + 9-pt Sigma-Point Cubature + waveform jitter
         + analytical `d10` Schur/Kalman update (`prior` & `+d10`)
       - `M1b`: 4D Bounded Tangent-MDN (`M=4`) + 9-pt Sigma-Point Cubature + waveform jitter
         + analytical `d10` Schur/Kalman update (`nontime` vs `causal` ablation where
         `phi_causal == 0` for `dt_raw <= 3.0 ns` and `|dT_hat/d(dt_raw)| < 0.02`)
       - `M2a`: Direct-TOF 2D MDN (`M=4`) + explicit `2024 -> 2025` period-transfer stress test
       - `M2b`: CUDA Distributional XGBoost (`xgboost 2.1.3`, custom analytical 2D Cholesky NLL)
  6. Prompt-safe Occam-penalized Neyman-Pearson statistic `dchi2_NP_cond`:
       - Prompt null `H_0` stays 100% locked at `T_{cell}(r_trk)` and `C_det` (`0.000 ps` broadening).
       - Evaluates 2-layer consistency strictly under prior predictive `p_prior(d10 | x_prior)`
         (zero `d10` double-dipping) with exact Gaussian Occam determinant `ln det(C_bs_prior C_det^-1)`.
  7. Unblinded Real-Data verification (`blinding_leaked_data == 0`, strict `region != 1` for
     X-tomography stratified by `R_leak` and `A_Q` tertiles + prompt iso-B ROC on `CR-LowPz` &
     `SR-Prompt`).
  8. Shared WP3 export contract:
       - Bundle: `/tmp/xcheng_s224_cache/s224_cond_tof_bundle.pt`
       - Function: `predict_cond_tof_batch(bundle_path, ev_dict, is_mc, is_genie, hits_dt2d_wf=None, device="cuda")`
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline MUST be set before importing NumPy/SciPy/PyTorch/XGBoost
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_k] = "1"

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special as sc_special
from scipy import stats as sc_stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import uproot
import xgboost as xgb

try:
    torch.set_num_threads(1)
except RuntimeError:
    pass
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# ── Constants & Physical Geometry (Exact Parity with bs_hits_xy_extractor.cxx & TimingBlindingGuard.h) ──

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_BS_HITS = Path("/tmp/xcheng_s224_cache/bs_hits_xy_55runs.root")
DEFAULT_TIER1_GENIE = Path("/tmp/xcheng_s224_cache/s223_vault_tier1_genie.root")
DEFAULT_TIER1_DATA = Path("/tmp/xcheng_s224_cache/s223_vault_tier1_data.root")
DEFAULT_TIER1_FLUKA = Path("/tmp/xcheng_s224_cache/s223_vault_tier1_fluka.root")
DEFAULT_TOF_MAPS = REPO_DIR / "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json"
DEFAULT_MC_CALIB = REPO_DIR / "AnalysisZipFramework/config/timing_calib/mc_timing_calib.json"
DEFAULT_BUNDLE_OUT = Path("/tmp/xcheng_s224_cache/s224_cond_tof_bundle.pt")
DEFAULT_OUT_DIR = REPO_DIR / "workbook/stage224_study/cond_spatial_tof"

# Physical active scintillator rectangle Omega_VN = [-140, +160] x [-196, +154] mm
OMEGA_VN_XMIN, OMEGA_VN_XMAX = -140.0, 160.0
OMEGA_VN_YMIN, OMEGA_VN_YMAX = -196.0, 154.0
R_W_CENTER = (10.0, -21.0)
R_MID_4D = np.array([10.0, -21.0, 10.0, -21.0], dtype=np.float64)
DELTA_4D = np.array([150.0, 175.0, 150.0, 175.0], dtype=np.float64)

# Stage 223 optimal D2 shrinkage parameters
D2_ALPHA_X = 0.44
D2_ALPHA_Y = 0.35

# 12x12 TOF grid definition (exact match to bs_hits_xy_extractor.cxx:291-337)
GRID_N = 12
GRID_MIN = -150.0
GRID_STEP = 25.0
CENTER_MIN = GRID_MIN + 0.5 * GRID_STEP  # -137.5 mm
CENTER_MAX = CENTER_MIN + (GRID_N - 1) * GRID_STEP  # +137.5 mm

PERIOD_ID_TO_NAME: dict[int, str] = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025",
    6: "2026",
}
FALLBACK_PID = 7  # Maps to 2024_preCaloNu in (8, 2, 12, 12) lookup tensor

# Region & Flag bitmasks (exact match to s223_vault_noredq_extractor.cxx)
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_CR_LOWPZ = 8

FLAG_DOWN_OK = 1 << 2
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
EXT_IS_PROMPT_SUB = 1 << 4

# Waveform status bitmasks (exact match to TimingBlindingGuard.h:196-235)
WAVE_BIT_OVERFLOW = 1 << 2
WAVE_KNOWN_MASK = (1 << 10) - 1
WAVE_CHARGE_FATAL_MASK = (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
Q_HIT_MIP = 0.12  # Continuous active pulse threshold (12 pC)

# Fixed MIP normalization scales (pC) used consistently across Data, FLUKA, GENIE
Q_MIP_SCALE_VN = 100.0
Q_MIP_SCALE_V1 = 100.0
Q_MIP_SCALE_V2 = 100.0
Q_MIP_SCALE_TIM = 100.0

# 9-point 4D Unscented / Sigma-Point Cubature weights (lambda = 1.0, n = 4):
# W0 = 1/5 = 0.2, Wj = 1/10 = 0.1 (j=1..8); strictly positive -> guaranteed PSD pushforward!
UT_DIM = 4
UT_LAMBDA = 1.0
UT_GAMMA = math.sqrt(UT_DIM + UT_LAMBDA)  # sqrt(5.0)
UT_WEIGHTS_NP = np.array(
    [UT_LAMBDA / (UT_DIM + UT_LAMBDA)] + [0.5 / (UT_DIM + UT_LAMBDA)] * (2 * UT_DIM),
    dtype=np.float64,
)

# Cholesky diagonal minimum floor (mm) and waveform jitter minimum floor (ns)
CHOL_DIAG_FLOOR_MM = 8.0
WF_SIGMA_FLOOR_NS = 0.015
SPAT_VAR_FLOOR_NS2 = 1e-6

# Discrete multi-pulse waveform peak-flip contamination model (0.22% empirical rate, |dt2d| in [2, 60] ns)
P_PEAK_FLIP = 0.003
SIGMA_PEAK_FLIP_NS = 15.0
# Physical VN1-VN0 coincident inter-plate flight jitter (21 mm plate spacing: ~70-150 ps)
SIGMA_SYNC_INTER_NS = 0.15

# Feature schema (exact match to Plan §3 Module 1)
NONTIME_FEATURE_NAMES: list[str] = [
    "trk_x_vn",
    "trk_y_vn",
    "theta_mrad",
    "log1p_lead_pz0_gev",
    "lead_q",
    "r_ift",
    "r_vn",
    "r_max",
    "lead_chi2_ndf",
    "is_1h_vn0",
    "is_1h_vn1",
    "is_2h",
    "long_tracks",
    "log1p_v1_q_mip",
    "log1p_v2_q_mip",
    "log1p_tim_q_mip",
    "log1p_ps_q_eff_sum",
    "R_leak",
    "log1p_q0_mip",
    "log1p_q1_mip",
    "A_Q",
    "vn0_sat",
    "vn1_sat",
    "vn0_ovf",
    "vn1_ovf",
]
CAUSAL_FEATURE_NAMES: list[str] = NONTIME_FEATURE_NAMES + ["phi_causal"]

RNG_SEED = 20261212
SPLITMIX_SALT_SYN = np.uint64(0x5224C0D120261212)


# ── Exact Deterministic SplitMix64 PRNG (Trap S224-1 Non-HITS Parity) ──


def _splitmix64_step(state: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 mixing step on uint64 arrays."""
    with np.errstate(over="ignore"):
        z = (state + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        return (z ^ (z >> np.uint64(31))).astype(np.uint64)


def splitmix64_uniform01(run: np.ndarray, event_id: np.ndarray, stream_idx: int) -> np.ndarray:
    """Deterministic U(0, 1) strictly in (0, 1) keyed on (run, eventID, stream_idx)."""
    with np.errstate(over="ignore"):
        r_u = np.asarray(run, dtype=np.int64).astype(np.uint64)
        e_u = np.asarray(event_id, dtype=np.int64).astype(np.uint64)
        s_u = np.uint64(stream_idx) * np.uint64(0xD1B54A32D192ED03)
        seed = (r_u * np.uint64(0x9E3779B97F4A7C15)) ^ e_u ^ SPLITMIX_SALT_SYN ^ s_u
        h = _splitmix64_step(seed)
    # Use top 53 bits mapped strictly inside (0, 1) to guarantee finite Box-Muller logs
    u = ((h >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / float(1 << 53))
    return u


def splitmix64_normals(run: np.ndarray, event_id: np.ndarray, n_dims: int, base_stream: int = 1) -> np.ndarray:
    """Deterministic N(0, 1) matrix of shape (N, n_dims) via vectorized Box-Muller."""
    n = len(run)
    n_pairs = (n_dims + 1) // 2
    out = np.empty((n, n_pairs * 2), dtype=np.float64)
    for p in range(n_pairs):
        u1 = splitmix64_uniform01(run, event_id, base_stream + 2 * p)
        u2 = splitmix64_uniform01(run, event_id, base_stream + 2 * p + 1)
        rad = np.sqrt(-2.0 * np.log(u1))
        ang = (2.0 * math.pi) * u2
        out[:, 2 * p] = rad * np.cos(ang)
        out[:, 2 * p + 1] = rad * np.sin(ang)
    return out[:, :n_dims]


# ── Exact VetoNuTofSurface (Parity < 1e-12 with bs_hits_xy_extractor.cxx:291-337) ──


def _eval_1d_extrap_cpp_ref(vals: np.ndarray, u_mm: float) -> float:
    """Literal transcription of VetoNuTofSurface::eval1DExtrap (bs_hits_xy_extractor.cxx:301-314)."""
    if u_mm <= CENTER_MIN:
        slope_lo = (vals[2] - vals[0]) / (2.0 * GRID_STEP)
        return float(vals[0] + slope_lo * (u_mm - CENTER_MIN))
    if u_mm >= CENTER_MAX:
        slope_hi = (vals[GRID_N - 1] - vals[GRID_N - 3]) / (2.0 * GRID_STEP)
        return float(vals[GRID_N - 1] + slope_hi * (u_mm - CENTER_MAX))
    f_idx = (u_mm - CENTER_MIN) / GRID_STEP
    i0 = max(0, min(GRID_N - 2, int(math.floor(f_idx))))
    frac = max(0.0, min(1.0, f_idx - float(i0)))
    return float(vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac)


def eval_omega_cpp_reference(tbar_12x12: np.ndarray, x_mm: float, y_mm: float) -> float:
    """Literal scalar transcription of VetoNuTofSurface::evalOmega (bs_hits_xy_extractor.cxx:316-328)."""
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return 0.0
    x = max(OMEGA_VN_XMIN, min(OMEGA_VN_XMAX, float(x_mm)))
    y = max(OMEGA_VN_YMIN, min(OMEGA_VN_YMAX, float(y_mm)))
    col_at_y = np.empty(GRID_N, dtype=np.float64)
    for ix in range(GRID_N):
        col_at_y[ix] = _eval_1d_extrap_cpp_ref(tbar_12x12[ix, :], y)
    return _eval_1d_extrap_cpp_ref(col_at_y, x)


def _extrap_1d_indices_weights_np(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-term linear operator matching VetoNuTofSurface::eval1DExtrap."""
    f_idx = (u - CENTER_MIN) / GRID_STEP
    i0 = np.clip(np.floor(f_idx).astype(np.int64), 0, GRID_N - 2)
    frac = np.clip(f_idx - i0, 0.0, 1.0)
    is_lo = u <= CENTER_MIN
    is_hi = u >= CENTER_MAX
    idx_a = np.where(is_lo, 0, np.where(is_hi, GRID_N - 1, i0))
    idx_b = np.where(is_lo, 2, np.where(is_hi, GRID_N - 3, i0 + 1))
    w_b = np.where(
        is_lo,
        (u - CENTER_MIN) / (2.0 * GRID_STEP),
        np.where(is_hi, -(u - CENTER_MAX) / (2.0 * GRID_STEP), frac),
    )
    w_a = 1.0 - w_b
    return idx_a, idx_b, w_a, w_b


def eval_omega_surface_np(tbar_12x12: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Vectorized FP64 evaluation of VetoNuTofSurface::evalOmega on Omega_VN."""
    x_in = np.asarray(x_mm, dtype=np.float64)
    y_in = np.asarray(y_mm, dtype=np.float64)
    fin = np.isfinite(x_in) & np.isfinite(y_in)
    x = np.clip(np.where(fin, x_in, R_W_CENTER[0]), OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y = np.clip(np.where(fin, y_in, R_W_CENTER[1]), OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    ix_a, ix_b, wx_a, wx_b = _extrap_1d_indices_weights_np(x)
    iy_a, iy_b, wy_a, wy_b = _extrap_1d_indices_weights_np(y)
    val = (
        (wx_a * wy_a) * tbar_12x12[ix_a, iy_a]
        + (wx_a * wy_b) * tbar_12x12[ix_a, iy_b]
        + (wx_b * wy_a) * tbar_12x12[ix_b, iy_a]
        + (wx_b * wy_b) * tbar_12x12[ix_b, iy_b]
    )
    return np.where(fin, val, 0.0)


def eval_omega_bank_np(tbar_bank: np.ndarray, pids: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, plane: int) -> np.ndarray:
    """Vectorized multi-period evaluation of T_{plane,Omega}^{(p)}(x, y). `tbar_bank`: (8, 2, 12, 12)."""
    p_idx = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID).astype(np.int64)
    x_in = np.asarray(x_mm, dtype=np.float64)
    y_in = np.asarray(y_mm, dtype=np.float64)
    fin = np.isfinite(x_in) & np.isfinite(y_in)
    x = np.clip(np.where(fin, x_in, R_W_CENTER[0]), OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y = np.clip(np.where(fin, y_in, R_W_CENTER[1]), OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    ix_a, ix_b, wx_a, wx_b = _extrap_1d_indices_weights_np(x)
    iy_a, iy_b, wy_a, wy_b = _extrap_1d_indices_weights_np(y)
    tb = tbar_bank[:, plane, :, :]  # (8, 12, 12)
    val = (
        (wx_a * wy_a) * tb[p_idx, ix_a, iy_a]
        + (wx_a * wy_b) * tb[p_idx, ix_a, iy_b]
        + (wx_b * wy_a) * tb[p_idx, ix_b, iy_a]
        + (wx_b * wy_b) * tb[p_idx, ix_b, iy_b]
    )
    return np.where(fin, val, 0.0)


def eval_legacy_cell_bank_np(
    tbar_bank: np.ndarray, pids: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, plane: int
) -> np.ndarray:
    """Exact legacy TimingCalibration::gridIndex clamped [-150,+150]^2 nearest-cell lookup."""
    p_idx = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID).astype(np.int64)
    x_in = np.asarray(x_mm, dtype=np.float64)
    y_in = np.asarray(y_mm, dtype=np.float64)
    fin = np.isfinite(x_in) & np.isfinite(y_in)
    x = np.where(fin, x_in, 0.0)
    y = np.where(fin, y_in, 0.0)
    ix = np.clip(np.floor((x - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    iy = np.clip(np.floor((y - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    val = tbar_bank[p_idx, plane, ix, iy]
    return np.where(fin, val, 0.0)


def _extrap_1d_indices_weights_torch(
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch 1D outermost-3-cell extrapolated linear operator."""
    f_idx = (u - CENTER_MIN) / GRID_STEP
    i0 = torch.clamp(torch.floor(f_idx).to(torch.long), 0, GRID_N - 2)
    frac = torch.clamp(f_idx - i0.to(u.dtype), 0.0, 1.0)
    is_lo = u <= CENTER_MIN
    is_hi = u >= CENTER_MAX
    z_lo = torch.zeros_like(i0)
    z_2 = torch.full_like(i0, 2)
    z_hi = torch.full_like(i0, GRID_N - 1)
    z_hm2 = torch.full_like(i0, GRID_N - 3)
    idx_a = torch.where(is_lo, z_lo, torch.where(is_hi, z_hi, i0))
    idx_b = torch.where(is_lo, z_2, torch.where(is_hi, z_hm2, i0 + 1))
    w_b = torch.where(
        is_lo,
        (u - CENTER_MIN) / (2.0 * GRID_STEP),
        torch.where(is_hi, -(u - CENTER_MAX) / (2.0 * GRID_STEP), frac),
    )
    w_a = 1.0 - w_b
    return idx_a, idx_b, w_a, w_b


def eval_omega_bank_torch(
    tbar_bank_t: torch.Tensor,
    pid_idx: torch.Tensor,
    x_mm: torch.Tensor,
    y_mm: torch.Tensor,
    plane: int,
) -> torch.Tensor:
    """Differentiable PyTorch VetoNuTofSurface::evalOmega. Supports arbitrary broadcastable shapes."""
    x = torch.clamp(x_mm, OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y = torch.clamp(y_mm, OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    ix_a, ix_b, wx_a, wx_b = _extrap_1d_indices_weights_torch(x)
    iy_a, iy_b, wy_a, wy_b = _extrap_1d_indices_weights_torch(y)
    tb = tbar_bank_t[:, plane, :, :].to(x.dtype)  # (8, 12, 12)
    p = pid_idx
    while p.ndim < x.ndim:
        p = p.unsqueeze(-1)
    p = p.expand_as(ix_a)
    return (
        (wx_a * wy_a) * tb[p, ix_a, iy_a]
        + (wx_a * wy_b) * tb[p, ix_a, iy_b]
        + (wx_b * wy_a) * tb[p, ix_b, iy_a]
        + (wx_b * wy_b) * tb[p, ix_b, iy_b]
    )


def load_tof_bank_and_cov(
    tof_maps_path: Path, mc_calib_path: Path
) -> tuple[np.ndarray, dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    """Load 12x12 VetoNu0/1 t_bar maps as (8, 2, 12, 12) FP64 tensor + SPD covariance bank."""
    raw_tof = json.loads(tof_maps_path.read_text())
    raw_mc = json.loads(mc_calib_path.read_text()) if mc_calib_path.is_file() else {}
    mc_cov_root = raw_mc.get("covariance_model") or raw_mc.get("period_covariance_model") or {}

    bank_dict: dict[str, dict[str, Any]] = {}
    covs: dict[str, dict[str, float]] = {}
    for per, pobj in raw_tof["periods"].items():
        chs = pobj.get("channels", {})
        if "VetoNu0" not in chs or "VetoNu1" not in chs:
            continue
        tb0 = np.asarray(chs["VetoNu0"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        tb1 = np.asarray(chs["VetoNu1"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        bank_dict[per] = {"t_bar": [tb0, tb1]}
        mc_cov_per = mc_cov_root.get(per) if isinstance(mc_cov_root.get(per), dict) else mc_cov_root
        c_src = pobj.get("covariance_model") or mc_cov_per or {}
        covs[per] = {
            "rho_same_station": float(c_src.get("rho_same_station", 0.20)),
            "sigma_shared_board_ns": float(c_src.get("sigma_shared_board_ns", 0.04)),
            "sigma_track_extrap_ns": float(c_src.get("sigma_track_extrap_ns", 0.03)),
            "track_corr_length_m": max(0.1, float(c_src.get("track_corr_length_m", 2.0))),
        }
    if "2024_preCaloNu" not in bank_dict:
        raise RuntimeError(f"Canonical period 2024_preCaloNu missing in {tof_maps_path}")

    tbar_tensor = np.zeros((8, 2, GRID_N, GRID_N), dtype=np.float64)
    for pl in (0, 1):
        tbar_tensor[FALLBACK_PID, pl] = bank_dict["2024_preCaloNu"]["t_bar"][pl]
    for pid, pname in PERIOD_ID_TO_NAME.items():
        src = bank_dict[pname] if pname in bank_dict else bank_dict["2024_preCaloNu"]
        for pl in (0, 1):
            tbar_tensor[pid, pl] = src["t_bar"][pl]
    return tbar_tensor, bank_dict, covs


def verify_tof_surface_parity(tbar_tensor: np.ndarray) -> dict[str, float]:
    """Assert `< 1e-12` FP64 parity of NumPy & PyTorch surfaces vs literal C++ evalOmega."""
    rng = np.random.default_rng(224001)
    xs = rng.uniform(-210.0, 210.0, size=2000)
    ys = rng.uniform(-220.0, 220.0, size=2000)
    # Include exact boundary and grid-center corner test points
    edge_x = np.array([-140.0, -137.5, -137.5001, 0.0, 10.0, 137.5, 137.5001, 160.0, -200.0, 200.0])
    edge_y = np.array([-196.0, -137.5, -137.5001, 0.0, -21.0, 137.5, 137.5001, 154.0, -250.0, 250.0])
    xs = np.concatenate([xs, edge_x])
    ys = np.concatenate([ys, edge_y])
    n_pts = xs.shape[0]

    max_diff_np = 0.0
    max_diff_torch = 0.0
    tb_t = torch.from_numpy(tbar_tensor.copy())
    xs_t = torch.from_numpy(xs)
    ys_t = torch.from_numpy(ys)
    for pid in (2, 5):  # 2024_preCaloNu and 2025
        pids_np = np.full(n_pts, pid, dtype=np.int64)
        pids_t = torch.full((n_pts,), pid, dtype=torch.long)
        for pl in (0, 1):
            ref = np.array(
                [eval_omega_cpp_reference(tbar_tensor[pid, pl], float(xs[i]), float(ys[i])) for i in range(n_pts)],
                dtype=np.float64,
            )
            got_np = eval_omega_bank_np(tbar_tensor, pids_np, xs, ys, pl)
            got_t = eval_omega_bank_torch(tb_t, pids_t, xs_t, ys_t, pl).numpy()
            max_diff_np = max(max_diff_np, float(np.max(np.abs(got_np - ref))))
            max_diff_torch = max(max_diff_torch, float(np.max(np.abs(got_t - ref))))

    if max_diff_np >= 1e-12 or max_diff_torch >= 1e-12:
        raise RuntimeError(
            f"VetoNuTofSurface parity FAILED: max_diff_np={max_diff_np:.3e}, max_diff_torch={max_diff_torch:.3e}"
        )
    return {
        "n_test_points_per_surface": int(n_pts),
        "max_abs_diff_numpy_ns": max_diff_np,
        "max_abs_diff_torch_fp64_ns": max_diff_torch,
    }


# ── Detector Covariance C_det & Active-Layer Helpers ──


def good_charge_status_np(status: np.ndarray, allow_overflow: bool = True) -> np.ndarray:
    """Exact match to TimingBlinding::isGoodChargeWaveformStatus (TimingBlindingGuard.h:228-235)."""
    st = np.asarray(status, dtype=np.int64)
    ok = (st >= 0) & ((st & ~WAVE_KNOWN_MASK) == 0) & ((st & WAVE_CHARGE_FATAL_MASK) == 0)
    if not allow_overflow:
        ok &= (st & WAVE_BIT_OVERFLOW) == 0
    return ok


def compute_active_masks(ev: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Active-layer definition: a_k = (q_{k,mip} >= 0.12) & good_charge_status_k."""
    q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
    st0 = np.asarray(ev["vn0_status"], dtype=np.int64)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int64)
    a0 = np.isfinite(q0) & ((q0 / Q_MIP_SCALE_VN) >= Q_HIT_MIP) & good_charge_status_np(st0, allow_overflow=True)
    a1 = np.isfinite(q1) & ((q1 / Q_MIP_SCALE_VN) >= Q_HIT_MIP) & good_charge_status_np(st1, allow_overflow=True)
    return a0, a1


def compute_detector_cov_2x2(
    sig_dt0: np.ndarray,
    sig_dt1: np.ndarray,
    sig_t0_down: np.ndarray,
    pids: np.ndarray,
    cov_bank: dict[str, dict[str, float]],
    f_dig1_down: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact period-matched SPD detector covariance C_det = [[c00, c01], [c01, c11]].

    Matches `analyze_backscatter_vetonu_xy_tof.py:564-592` & `explore_noredq_timing_bdt.py:1330-1342`.
    """
    n = len(pids)
    def_cov = cov_bank["2024_preCaloNu"]
    rho_st = np.full(n, def_cov["rho_same_station"], dtype=np.float64)
    sig_brd2 = np.full(n, def_cov["sigma_shared_board_ns"] ** 2, dtype=np.float64)
    sig_trk2 = np.full(n, def_cov["sigma_track_extrap_ns"] ** 2, dtype=np.float64)
    lz = np.full(n, max(0.1, def_cov["track_corr_length_m"]), dtype=np.float64)
    for pid, pname in PERIOD_ID_TO_NAME.items():
        if pname == "2024_preCaloNu" or pname not in cov_bank:
            continue
        mp = pids == pid
        if np.any(mp):
            cp = cov_bank[pname]
            rho_st[mp] = cp["rho_same_station"]
            sig_brd2[mp] = cp["sigma_shared_board_ns"] ** 2
            sig_trk2[mp] = cp["sigma_track_extrap_ns"] ** 2
            lz[mp] = max(0.1, cp["track_corr_length_m"])

    s_t0 = np.asarray(sig_t0_down, dtype=np.float64)
    s0 = np.asarray(sig_dt0, dtype=np.float64)
    s1 = np.asarray(sig_dt1, dtype=np.float64)
    s_t0_sq = np.where(np.isfinite(s_t0), np.maximum(s_t0, 0.05) ** 2, 0.0225)
    c00 = np.where(np.isfinite(s0), np.maximum(s0, 0.05) ** 2, 0.49)
    c11 = np.where(np.isfinite(s1), np.maximum(s1, 0.05) ** 2, 0.49)

    c_k_down = f_dig1_down * sig_brd2 + sig_trk2 * np.exp(-2.7 / lz)
    sig_vn0 = np.sqrt(np.maximum(1e-4, c00 - s_t0_sq + 2.0 * c_k_down))
    sig_vn1 = np.sqrt(np.maximum(1e-4, c11 - s_t0_sq + 2.0 * c_k_down))
    c01_vn = rho_st * sig_vn0 * sig_vn1 + sig_brd2 + sig_trk2 * np.exp(-0.021 / lz)
    c01 = c01_vn + s_t0_sq - 2.0 * c_k_down
    max_off = 0.98 * np.sqrt(c00 * c11)
    c01 = np.clip(c01, -max_off, max_off)
    return c00, c11, c01


# ── Feature Matrix Construction (Exact Plan §3 Module 1) ──


def _safe_clip_pos(arr: np.ndarray, hi: float = 1e6) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(a), np.clip(a, 0.0, hi), 0.0)


def _safe_finite(arr: np.ndarray, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(a), np.clip(a, lo, hi), default)


def build_nontime_features(ev: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact 25-D non-timing feature matrix X_nontime and active masks (a0, a1)."""
    n = len(ev["trk_x_vn"])
    a0, a1 = compute_active_masks(ev)

    trk_x = _safe_finite(ev["trk_x_vn"], 0.0, -300.0, 300.0)
    trk_y = _safe_finite(ev["trk_y_vn"], 0.0, -300.0, 300.0)
    theta = _safe_clip_pos(ev["theta_mrad"], 200.0)
    log_pz0 = np.log1p(_safe_clip_pos(ev["lead_pz0_gev"], 1e5))
    lead_q = _safe_finite(ev["lead_q"], 0.0, -2.0, 2.0)
    r_ift = _safe_clip_pos(ev["r_ift"], 300.0)
    r_vn = _safe_clip_pos(ev["r_vn"], 300.0)
    r_max = _safe_clip_pos(ev["r_max"], 300.0)
    chi2_ndf = _safe_clip_pos(ev["lead_chi2_ndf"], 100.0)

    is_1h_vn0 = (a0 & (~a1)).astype(np.float64)
    is_1h_vn1 = ((~a0) & a1).astype(np.float64)
    is_2h = (a0 & a1).astype(np.float64)
    long_tracks = _safe_clip_pos(ev["long_tracks"], 20.0)

    v10 = _safe_clip_pos(ev.get("v10_q_raw", np.zeros(n)), 1e6)
    v11 = _safe_clip_pos(ev.get("v11_q_raw", np.zeros(n)), 1e6)
    v1_q_mip = np.maximum(v10, v11) / Q_MIP_SCALE_V1

    v20_raw = ev.get("v20_q_fit", ev.get("v20_q_raw", np.zeros(n)))
    v21_raw = ev.get("v21_q_fit", ev.get("v21_q_raw", np.zeros(n)))
    v20_arr = np.asarray(v20_raw, dtype=np.float64)
    v21_arr = np.asarray(v21_raw, dtype=np.float64)
    if "v20_q_raw" in ev:
        v20_arr = np.where(np.isfinite(v20_arr), v20_arr, np.asarray(ev["v20_q_raw"], dtype=np.float64))
    if "v21_q_raw" in ev:
        v21_arr = np.where(np.isfinite(v21_arr), v21_arr, np.asarray(ev["v21_q_raw"], dtype=np.float64))
    v20_m = _safe_clip_pos(v20_arr, 1e6) / Q_MIP_SCALE_V2
    v21_m = _safe_clip_pos(v21_arr, 1e6) / Q_MIP_SCALE_V2
    v2_q_mip = 0.5 * (v20_m + v21_m)

    tim_q_mip = _safe_clip_pos(ev.get("tim_q_match", np.zeros(n)), 1e6) / Q_MIP_SCALE_TIM
    ps0_eff = _safe_clip_pos(ev.get("ps0_q_eff", ev.get("ps0_q_raw", np.zeros(n))), 1e6)
    ps1_eff = _safe_clip_pos(ev.get("ps1_q_eff", ev.get("ps1_q_raw", np.zeros(n))), 1e6)
    ps_q_eff_sum = ps0_eff + ps1_eff

    r_leak = np.log((1.0 + v1_q_mip) / (1.0 + v2_q_mip))

    q0_mip = _safe_clip_pos(ev["q0_raw"], 1e6) / Q_MIP_SCALE_VN
    q1_mip = _safe_clip_pos(ev["q1_raw"], 1e6) / Q_MIP_SCALE_VN
    a_q = np.log((q0_mip + 0.05) / (q1_mip + 0.05))

    st0 = np.asarray(ev["vn0_status"], dtype=np.int64)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int64)
    vn0_ovf = ((st0 >= 0) & ((st0 & WAVE_BIT_OVERFLOW) != 0)).astype(np.float64)
    vn1_ovf = ((st1 >= 0) & ((st1 & WAVE_BIT_OVERFLOW) != 0)).astype(np.float64)
    vn0_sat = np.asarray(ev["vn0_sat"], dtype=np.float64) if "vn0_sat" in ev else vn0_ovf.copy()
    vn1_sat = np.asarray(ev["vn1_sat"], dtype=np.float64) if "vn1_sat" in ev else vn1_ovf.copy()

    X = np.column_stack(
        [
            trk_x,
            trk_y,
            theta,
            log_pz0,
            lead_q,
            r_ift,
            r_vn,
            r_max,
            chi2_ndf,
            is_1h_vn0,
            is_1h_vn1,
            is_2h,
            long_tracks,
            np.log1p(v1_q_mip),
            np.log1p(v2_q_mip),
            np.log1p(tim_q_mip),
            np.log1p(ps_q_eff_sum),
            r_leak,
            np.log1p(q0_mip),
            np.log1p(q1_mip),
            a_q,
            vn0_sat,
            vn1_sat,
            vn0_ovf,
            vn1_ovf,
        ]
    ).astype(np.float64)
    assert X.shape == (n, len(NONTIME_FEATURE_NAMES))
    return X, a0, a1


def compute_phi_causal(
    dt0_no2d: np.ndarray,
    dt1_no2d: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    pids: np.ndarray,
    tbar_tensor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal delay ramp phi_causal(dt_raw_avg) = clamp((dt_raw_avg - 3.0)/15.0, 0, 1).

    Uses fixed tungsten center T_Omega(r_W) so phi_causal is strictly 0 for dt_raw_avg <= +3.0 ns
    (0.000 ps prompt distortion; zero circularity).
    """
    n = len(pids)
    rw_x = np.full(n, R_W_CENTER[0], dtype=np.float64)
    rw_y = np.full(n, R_W_CENTER[1], dtype=np.float64)
    tw0 = eval_omega_bank_np(tbar_tensor, pids, rw_x, rw_y, 0)
    tw1 = eval_omega_bank_np(tbar_tensor, pids, rw_x, rw_y, 1)

    dt_raw0 = dt0_no2d - tw0
    dt_raw1 = dt1_no2d - tw1
    v0 = a0 & np.isfinite(dt_raw0)
    v1 = a1 & np.isfinite(dt_raw1)

    dt_raw_avg = np.zeros(n, dtype=np.float64)
    both = v0 & v1
    only0 = v0 & (~v1)
    only1 = (~v0) & v1
    dt_raw_avg[both] = 0.5 * (dt_raw0[both] + dt_raw1[both])
    dt_raw_avg[only0] = dt_raw0[only0]
    dt_raw_avg[only1] = dt_raw1[only1]

    phi = np.clip((dt_raw_avg - 3.0) / 15.0, 0.0, 1.0)
    return phi, dt_raw_avg


class FeatureScaler:
    """Zero-leakage feature standardizer fit strictly on training fold."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> None:
        self.mean = mean
        self.std = std

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "FeatureScaler":
        X_sub = X[mask] if mask is not None else X
        self.mean = np.mean(X_sub, axis=0, dtype=np.float64)
        s = np.std(X_sub, axis=0, dtype=np.float64)
        self.std = np.where(s > 1e-6, s, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return np.clip((X - self.mean) / self.std, -12.0, 12.0).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        assert self.mean is not None and self.std is not None
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureScaler":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
        )


# ── Model 1: 4D Bounded Tangent-MDN + 9-Pt Sigma-Point Cubature (`M1a` M=1, `M1b` M=4) ──


class BoundedSpatial4DMDN(nn.Module):
    """D2-anchored bounded Omega_VN^2 4D Tangent-Gaussian Mixture Density Network.

    Outputs:
      - log_pi: (B, M) mixture log-weights
      - mu:     (B, M, 4) 4D spatial means strictly in int(Omega_VN^2)
      - L:      (B, M, 4, 4) lower-triangular Cholesky factors with diag >= 8.0 mm
      - sig_wf: (B, 2) heteroscedastic multi-pulse waveform jitter std (ns, >= 0.015 ns)
    At zero-init of the residual mean head, starts identically at Stage 223's `D2` shrinkage!
    """

    def __init__(self, in_dim: int, n_components: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_components = int(n_components)
        self.hidden_dim = int(hidden_dim)

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
        )
        self.head_logits = nn.Linear(64, n_components)
        self.head_dz = nn.Linear(64, n_components * 4)
        self.head_chol_diag = nn.Linear(64, n_components * 4)
        self.head_chol_off = nn.Linear(64, n_components * 6)
        self.head_wf = nn.Linear(64, 2)

        # Zero-init mean residual head so epoch-0 starts identically at Stage 223 D2 shrinkage!
        nn.init.zeros_(self.head_dz.weight)
        nn.init.zeros_(self.head_dz.bias)
        nn.init.zeros_(self.head_logits.weight)
        nn.init.zeros_(self.head_logits.bias)
        nn.init.zeros_(self.head_chol_off.weight)
        nn.init.zeros_(self.head_chol_off.bias)
        # Initialize Cholesky diagonal near ~45..95 mm across components (breaks mixture symmetry cleanly!)
        nn.init.zeros_(self.head_chol_diag.weight)
        with torch.no_grad():
            if n_components == 1:
                init_d = torch.full((1, 4), 60.0)
            else:
                scales = torch.linspace(30.0, 95.0, n_components).unsqueeze(-1)
                init_d = scales.expand(n_components, 4).clone()
            # Inverse softplus of (init_d - CHOL_DIAG_FLOOR_MM)
            raw_d = torch.log(torch.expm1(torch.clamp(init_d - CHOL_DIAG_FLOOR_MM, min=1.0)))
            self.head_chol_diag.bias.copy_(raw_d.reshape(-1))
        # Initialize waveform jitter head near ~0.075 ns
        nn.init.zeros_(self.head_wf.weight)
        with torch.no_grad():
            raw_wf = math.log(math.expm1(0.075 - WF_SIGMA_FLOOR_NS))
            self.head_wf.bias.fill_(raw_wf)

        self.register_buffer("r_mid", torch.tensor(R_MID_4D, dtype=torch.float32))
        self.register_buffer("delta", torch.tensor(DELTA_4D, dtype=torch.float32))
        self.register_buffer("ut_w", torch.tensor(UT_WEIGHTS_NP, dtype=torch.float32))
        # Lower-triangular off-diagonal indices (6 entries for 4x4)
        tril_r = torch.tensor([1, 2, 2, 3, 3, 3], dtype=torch.long)
        tril_c = torch.tensor([0, 0, 1, 0, 1, 2], dtype=torch.long)
        self.register_buffer("tril_r", tril_r)
        self.register_buffer("tril_c", tril_c)

    def forward(
        self, x_std: torch.Tensor, trk_xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_std.shape[0]
        M = self.n_components
        h = self.net(x_std)

        log_pi = F.log_softmax(self.head_logits(h), dim=-1)  # (B, M)

        # Stage 223 D2 shrinkage anchor mapped into interior of Omega_VN^2
        x_d2 = (1.0 - D2_ALPHA_X) * trk_xy[:, 0] + D2_ALPHA_X * R_W_CENTER[0]
        y_d2 = (1.0 - D2_ALPHA_Y) * trk_xy[:, 1] + D2_ALPHA_Y * R_W_CENTER[1]
        r_d2 = torch.stack([x_d2, y_d2, x_d2, y_d2], dim=-1)  # (B, 4)
        u_d2 = torch.clamp((r_d2 - self.r_mid) / self.delta, -0.995, 0.995)
        z_d2 = torch.atanh(u_d2).unsqueeze(1)  # (B, 1, 4)

        dz = self.head_dz(h).view(B, M, 4)
        mu = self.r_mid + self.delta * torch.tanh(z_d2 + dz)  # (B, M, 4) in int(Omega_VN^2)

        diag_raw = self.head_chol_diag(h).view(B, M, 4)
        diag_val = F.softplus(diag_raw) + CHOL_DIAG_FLOOR_MM  # >= 8.0 mm strictly
        off_val = 180.0 * torch.tanh(self.head_chol_off(h).view(B, M, 6) / 180.0)

        L = torch.zeros((B, M, 4, 4), dtype=x_std.dtype, device=x_std.device)
        idx4 = torch.arange(4, device=x_std.device)
        L[:, :, idx4, idx4] = diag_val
        L[:, :, self.tril_r, self.tril_c] = off_val

        sig_wf = F.softplus(self.head_wf(h)) + WF_SIGMA_FLOOR_NS  # (B, 2)
        return log_pi, mu, L, sig_wf

    def pushforward_tof_sigma_points(
        self,
        mu: torch.Tensor,
        L: torch.Tensor,
        sig_wf: torch.Tensor,
        pid_idx: torch.Tensor,
        tbar_bank_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """9-point 4D Unscented / Sigma-Point Cubature through exact VetoNuTofSurface.

        Returns:
          - tau_prior:  (B, M, 2) prior TOF mean per mixture component [ns]
          - cov_prior:  (B, M, 2, 2) strictly SPD prior TOF covariance per component [ns^2]
        """
        B, M, _ = mu.shape
        # Construct 9 sigma points per component: (B, M, 9, 4)
        # Columns of L are L[:, :, :, c]; transpose to (B, M, 4, 4) where axis -2 is column index c
        cols = L.transpose(-1, -2) * UT_GAMMA  # (B, M, 4, 4)
        mu_exp = mu.unsqueeze(2)  # (B, M, 1, 4)
        sp = torch.cat([mu_exp, mu_exp + cols, mu_exp - cols], dim=2)  # (B, M, 9, 4)

        # Clamp strictly to active plate Omega_VN^2
        x0 = torch.clamp(sp[..., 0], OMEGA_VN_XMIN, OMEGA_VN_XMAX)
        y0 = torch.clamp(sp[..., 1], OMEGA_VN_YMIN, OMEGA_VN_YMAX)
        x1 = torch.clamp(sp[..., 2], OMEGA_VN_XMIN, OMEGA_VN_XMAX)
        y1 = torch.clamp(sp[..., 3], OMEGA_VN_YMIN, OMEGA_VN_YMAX)

        t0 = eval_omega_bank_torch(tbar_bank_t, pid_idx, x0, y0, 0)  # (B, M, 9)
        t1 = eval_omega_bank_torch(tbar_bank_t, pid_idx, x1, y1, 1)  # (B, M, 9)
        T_pts = torch.stack([t0, t1], dim=-1)  # (B, M, 9, 2)

        w = self.ut_w.view(1, 1, 9, 1)
        tau = torch.sum(w * T_pts, dim=2)  # (B, M, 2)
        diff = T_pts - tau.unsqueeze(2)  # (B, M, 9, 2)
        # Positive weights guarantee PSD outer-product sum
        cov = torch.einsum("s,bmsi,bmsj->bmij", self.ut_w, diff, diff)  # (B, M, 2, 2)
        # Add heteroscedastic waveform jitter variance + SPD safety floor
        wf_var = (sig_wf * sig_wf).unsqueeze(1)  # (B, 1, 2)
        cov = cov + torch.diag_embed(wf_var + SPAT_VAR_FLOOR_NS2)
        return tau, cov


def gmm_4d_spatial_nll(
    log_pi: torch.Tensor,
    mu: torch.Tensor,
    L: torch.Tensor,
    r_true: torch.Tensor,
    m2h: torch.Tensor,
    m1h0: torch.Tensor,
    m1h1: torch.Tensor,
) -> torch.Tensor:
    """Exact 4D spatial GMM NLL with clean analytic 2x2 marginalization on 1-hit events.

    Coordinates are scaled by 1/100 mm internally for numerical conditioning; exact constant
    shift is preserved so gradients are identical to raw mm NLL.
    """
    B, M, _ = mu.shape
    scale = 100.0
    mu_s = mu / scale
    L_s = L / scale
    r_s = r_true / scale  # (B, 4)

    nll = torch.zeros(B, dtype=mu.dtype, device=mu.device)

    # 2-hit: exact 4x4 triangular solve on L_s
    if torch.any(m2h):
        idx = torch.nonzero(m2h, as_tuple=False).squeeze(-1)
        diff = (r_s[idx].unsqueeze(1) - mu_s[idx]).unsqueeze(-1)  # (N2, M, 4, 1)
        L_sub = L_s[idx]  # (N2, M, 4, 4)
        z = torch.linalg.solve_triangular(L_sub, diff, upper=False).squeeze(-1)  # (N2, M, 4)
        quad = torch.sum(z * z, dim=-1)  # (N2, M)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L_sub, dim1=-2, dim2=-1)), dim=-1)  # (N2, M)
        log_prob = log_pi[idx] - 0.5 * (4.0 * math.log(2.0 * math.pi) + logdet + quad)
        nll[idx] = -torch.logsumexp(log_prob, dim=-1)

    # 1-hit VN0: exact top-left 2x2 Cholesky block L_s[:, :, 0:2, 0:2]
    if torch.any(m1h0):
        idx = torch.nonzero(m1h0, as_tuple=False).squeeze(-1)
        diff = r_s[idx, 0:2].unsqueeze(1) - mu_s[idx, :, 0:2]  # (N0, M, 2)
        L0 = L_s[idx, :, 0:2, 0:2]
        l00 = L0[..., 0, 0]
        l10 = L0[..., 1, 0]
        l11 = L0[..., 1, 1]
        z0 = diff[..., 0] / l00
        z1 = (diff[..., 1] - l10 * z0) / l11
        quad = z0 * z0 + z1 * z1
        logdet = 2.0 * (torch.log(l00) + torch.log(l11))
        log_prob = log_pi[idx] - 0.5 * (2.0 * math.log(2.0 * math.pi) + logdet + quad)
        nll[idx] = -torch.logsumexp(log_prob, dim=-1)

    # 1-hit VN1: exact marginal Sigma_{2:4,2:4} = L_{2:4,:} @ L_{2:4,:}^T (NOT just lower-right block!)
    if torch.any(m1h1):
        idx = torch.nonzero(m1h1, as_tuple=False).squeeze(-1)
        diff = r_s[idx, 2:4].unsqueeze(1) - mu_s[idx, :, 2:4]  # (N1, M, 2)
        L_rows = L_s[idx, :, 2:4, :]  # (N1, M, 2, 4)
        S1 = torch.matmul(L_rows, L_rows.transpose(-1, -2))  # (N1, M, 2, 2)
        s00 = torch.clamp(S1[..., 0, 0], min=1e-6)
        s10 = S1[..., 1, 0]
        s11 = torch.clamp(S1[..., 1, 1], min=1e-6)
        c00 = torch.sqrt(s00)
        c10 = s10 / c00
        c11 = torch.sqrt(torch.clamp(s11 - c10 * c10, min=1e-6))
        z0 = diff[..., 0] / c00
        z1 = (diff[..., 1] - c10 * z0) / c11
        quad = z0 * z0 + z1 * z1
        logdet = 2.0 * (torch.log(c00) + torch.log(c11))
        log_prob = log_pi[idx] - 0.5 * (2.0 * math.log(2.0 * math.pi) + logdet + quad)
        nll[idx] = -torch.logsumexp(log_prob, dim=-1)

    return nll


def gmm_2d_tof_nll(
    log_pi: torch.Tensor,
    tau: torch.Tensor,
    cov: torch.Tensor,
    t_true: torch.Tensor,
    m2h: torch.Tensor,
    m1h0: torch.Tensor,
    m1h1: torch.Tensor,
) -> torch.Tensor:
    """Exact 2D pushforward TOF GMM NLL with analytic 1D marginalization on 1-hit events
    and exact `0.003 * N(0, 15^2)` discrete multi-pulse peak-flip contamination term
    (keeps 100% of events while preventing the 0.22% 2..60 ns peak-flips from inflating sig_wf).
    """
    B = tau.shape[0]
    nll = torch.zeros(B, dtype=tau.dtype, device=tau.device)
    log_in = math.log(1.0 - P_PEAK_FLIP)
    log_out = math.log(P_PEAK_FLIP)
    inv_sig2_out = 1.0 / (SIGMA_PEAK_FLIP_NS ** 2)
    log_norm_2d_out = 2.0 * math.log(2.0 * math.pi) + 4.0 * math.log(SIGMA_PEAK_FLIP_NS)
    log_norm_1d_out = math.log(2.0 * math.pi) + 2.0 * math.log(SIGMA_PEAK_FLIP_NS)

    if torch.any(m2h):
        idx = torch.nonzero(m2h, as_tuple=False).squeeze(-1)
        diff = t_true[idx].unsqueeze(1) - tau[idx]  # (N2, M, 2)
        C = cov[idx]  # (N2, M, 2, 2)
        s00 = torch.clamp(C[..., 0, 0], min=SPAT_VAR_FLOOR_NS2)
        s10 = C[..., 1, 0]
        s11 = torch.clamp(C[..., 1, 1], min=SPAT_VAR_FLOOR_NS2)
        c00 = torch.sqrt(s00)
        c10 = s10 / c00
        c11 = torch.sqrt(torch.clamp(s11 - c10 * c10, min=SPAT_VAR_FLOOR_NS2))
        z0 = diff[..., 0] / c00
        z1 = (diff[..., 1] - c10 * z0) / c11
        quad = z0 * z0 + z1 * z1
        logdet = 2.0 * (torch.log(c00) + torch.log(c11))
        log_prob = log_pi[idx] - 0.5 * (2.0 * math.log(2.0 * math.pi) + logdet + quad)
        lp_in = log_in + torch.logsumexp(log_prob, dim=-1)
        tt = t_true[idx]
        lp_out = log_out - 0.5 * (log_norm_2d_out + (tt[:, 0] ** 2 + tt[:, 1] ** 2) * inv_sig2_out)
        nll[idx] = -torch.logaddexp(lp_in, lp_out)

    if torch.any(m1h0):
        idx = torch.nonzero(m1h0, as_tuple=False).squeeze(-1)
        diff0 = t_true[idx, 0].unsqueeze(1) - tau[idx, :, 0]
        v0 = torch.clamp(cov[idx, :, 0, 0], min=SPAT_VAR_FLOOR_NS2)
        log_prob = log_pi[idx] - 0.5 * (math.log(2.0 * math.pi) + torch.log(v0) + (diff0 * diff0) / v0)
        lp_in = log_in + torch.logsumexp(log_prob, dim=-1)
        t0 = t_true[idx, 0]
        lp_out = log_out - 0.5 * (log_norm_1d_out + (t0 * t0) * inv_sig2_out)
        nll[idx] = -torch.logaddexp(lp_in, lp_out)

    if torch.any(m1h1):
        idx = torch.nonzero(m1h1, as_tuple=False).squeeze(-1)
        diff1 = t_true[idx, 1].unsqueeze(1) - tau[idx, :, 1]
        v1 = torch.clamp(cov[idx, :, 1, 1], min=SPAT_VAR_FLOOR_NS2)
        log_prob = log_pi[idx] - 0.5 * (math.log(2.0 * math.pi) + torch.log(v1) + (diff1 * diff1) / v1)
        lp_in = log_in + torch.logsumexp(log_prob, dim=-1)
        t1 = t_true[idx, 1]
        lp_out = log_out - 0.5 * (log_norm_1d_out + (t1 * t1) * inv_sig2_out)
        nll[idx] = -torch.logaddexp(lp_in, lp_out)

    return nll


# ── Model 2a: Direct-TOF 2D MDN (`M2a`, M=4, no 4D (x,y) physics bottleneck) ──


class DirectTof2DMDN(nn.Module):
    """End-to-end 2D Gaussian Mixture Density Network directly predicting p(T0_wf, T1_wf | x)."""

    def __init__(self, in_dim: int, n_components: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_components = int(n_components)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
        )
        self.head_logits = nn.Linear(64, n_components)
        self.head_mu = nn.Linear(64, n_components * 2)
        self.head_chol_diag = nn.Linear(64, n_components * 2)
        self.head_chol_off = nn.Linear(64, n_components)

        nn.init.zeros_(self.head_logits.weight)
        nn.init.zeros_(self.head_logits.bias)
        nn.init.zeros_(self.head_chol_off.weight)
        nn.init.zeros_(self.head_chol_off.bias)
        with torch.no_grad():
            self.head_chol_diag.weight.zero_()
            raw_d = math.log(math.expm1(0.25 - 0.02))
            self.head_chol_diag.bias.fill_(raw_d)

    def forward(self, x_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_std.shape[0]
        M = self.n_components
        h = self.net(x_std)
        log_pi = F.log_softmax(self.head_logits(h), dim=-1)
        tau = self.head_mu(h).view(B, M, 2)
        d = F.softplus(self.head_chol_diag(h).view(B, M, 2)) + 0.02  # >= 20 ps
        l10 = 1.5 * torch.tanh(self.head_chol_off(h).view(B, M) / 1.5)
        c00 = d[..., 0] * d[..., 0]
        c10 = d[..., 0] * l10
        c11 = l10 * l10 + d[..., 1] * d[..., 1]
        cov = torch.stack(
            [torch.stack([c00, c10], dim=-1), torch.stack([c10, c11], dim=-1)],
            dim=-2,
        )  # (B, M, 2, 2) strictly SPD
        return log_pi, tau, cov


# ── Model 2b: CUDA Distributional XGBoost (`M2b`, custom 2D Cholesky Gaussian NLL) ──


def _xgb_2d_gauss_nll_obj(
    preds: np.ndarray,
    dtrain: xgb.DMatrix,
    y_true: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical gradient & Fisher-information SPD diagonal Hessian for 2D Gaussian NLL.

    Targets: (mu0, mu1, log_sig0, log_sig1, r_atanh) with rho = 0.90 * tanh(r_atanh).
    Cleanly handles 2-hit and 1-hit marginalization via `(a0, a1)`.
    """
    n = y_true.shape[0]
    p = preds.reshape(n, 5).astype(np.float64)
    mu0, mu1 = p[:, 0], p[:, 1]
    s0 = np.clip(p[:, 2], -3.5, 1.5)
    s1 = np.clip(p[:, 3], -3.5, 1.5)
    r = np.clip(p[:, 4], -3.0, 3.0)

    sig0 = np.exp(s0)
    sig1 = np.exp(s1)
    th = np.tanh(r)
    rho = 0.90 * th
    drho_dr = 0.90 * (1.0 - th * th)
    q = np.maximum(1.0 - rho * rho, 0.05)

    z0 = np.clip((y_true[:, 0] - mu0) / sig0, -8.0, 8.0)
    z1 = np.clip((y_true[:, 1] - mu1) / sig1, -8.0, 8.0)

    g = np.zeros((n, 5), dtype=np.float64)
    h = np.full((n, 5), 1e-4, dtype=np.float64)

    m2 = a0 & a1
    m0 = a0 & (~a1)
    m1 = (~a0) & a1

    if np.any(m2):
        q2 = q[m2]
        r2 = rho[m2]
        z0m, z1m = z0[m2], z1[m2]
        s0m, s1m = sig0[m2], sig1[m2]
        dr2 = drho_dr[m2]

        g[m2, 0] = -(z0m - r2 * z1m) / (q2 * s0m)
        g[m2, 1] = -(z1m - r2 * z0m) / (q2 * s1m)
        h[m2, 0] = 1.0 / (q2 * s0m * s0m)
        h[m2, 1] = 1.0 / (q2 * s1m * s1m)

        g[m2, 2] = 1.0 - (z0m * (z0m - r2 * z1m)) / q2
        g[m2, 3] = 1.0 - (z1m * (z1m - r2 * z0m)) / q2
        h[m2, 2] = (2.0 - r2 * r2) / q2
        h[m2, 3] = (2.0 - r2 * r2) / q2

        dl_drho = (-r2 * q2 + r2 * (z0m * z0m + z1m * z1m) - (1.0 + r2 * r2) * z0m * z1m) / (q2 * q2)
        g[m2, 4] = dl_drho * dr2
        h[m2, 4] = ((1.0 + r2 * r2) / (q2 * q2)) * (dr2 * dr2) + 1e-3

    if np.any(m0):
        z0m, s0m = z0[m0], sig0[m0]
        g[m0, 0] = -z0m / s0m
        h[m0, 0] = 1.0 / (s0m * s0m)
        g[m0, 2] = 1.0 - z0m * z0m
        h[m0, 2] = 2.0

    if np.any(m1):
        z1m, s1m = z1[m1], sig1[m1]
        g[m1, 1] = -z1m / s1m
        h[m1, 1] = 1.0 / (s1m * s1m)
        g[m1, 3] = 1.0 - z1m * z1m
        h[m1, 3] = 2.0

    g = np.clip(g, -25.0, 25.0)
    h = np.clip(h, 1e-4, 250.0)
    return g.astype(np.float32), h.astype(np.float32)


def train_xgb_2d_dist(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    a0_tr: np.ndarray,
    a1_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    a0_va: np.ndarray,
    a1_va: np.ndarray,
    device: str = "cuda",
    num_boost_round: int = 220,
) -> tuple[xgb.Booster, np.ndarray]:
    """Train CUDA distributional XGBoost (M2b) with exact 2D Gaussian NLL objective."""
    n_tr = X_tr.shape[0]
    n_va = X_va.shape[0]
    # Initial base margin near global mean & std (~0.30 ns, rho ~ -0.4)
    mu0_init = float(np.mean(y_tr[a0_tr, 0])) if np.any(a0_tr) else 0.0
    mu1_init = float(np.mean(y_tr[a1_tr, 1])) if np.any(a1_tr) else 0.0
    init_vec = np.array([mu0_init, mu1_init, math.log(0.30), math.log(0.30), -0.45], dtype=np.float32)

    dtr = xgb.DMatrix(X_tr.astype(np.float32), label=np.zeros((n_tr, 5), dtype=np.float32))
    dtr.set_base_margin(np.broadcast_to(init_vec, (n_tr, 5)).copy())
    dva = xgb.DMatrix(X_va.astype(np.float32))
    dva.set_base_margin(np.broadcast_to(init_vec, (n_va, 5)).copy())

    y_tr_clean = np.where(np.isfinite(y_tr), y_tr, 0.0).astype(np.float64)

    def _obj(preds: np.ndarray, dm: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        return _xgb_2d_gauss_nll_obj(preds, dm, y_tr_clean, a0_tr, a1_tr)

    params = {
        "tree_method": "hist",
        "device": "cuda" if device.startswith("cuda") else "cpu",
        "nthread": 1,
        "multi_strategy": "one_output_per_tree",
        "max_depth": 6,
        "eta": 0.06,
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "min_child_weight": 30.0,
        "reg_lambda": 5.0,
        "reg_alpha": 0.5,
        "seed": RNG_SEED,
        "disable_default_eval_metric": 1,
    }
    bst = xgb.train(params, dtr, num_boost_round=num_boost_round, obj=_obj)
    raw_va = bst.predict(dva).reshape(n_va, 5).astype(np.float64)
    return bst, raw_va


def decode_xgb_2d_params(raw_p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw 5-D XGBoost outputs into M=1 mixture `(log_pi, tau, cov)`."""
    n = raw_p.shape[0]
    mu = raw_p[:, 0:2]
    sig0 = np.exp(np.clip(raw_p[:, 2], -3.5, 1.5))
    sig1 = np.exp(np.clip(raw_p[:, 3], -3.5, 1.5))
    rho = 0.90 * np.tanh(np.clip(raw_p[:, 4], -3.0, 3.0))
    cov = np.zeros((n, 1, 2, 2), dtype=np.float64)
    cov[:, 0, 0, 0] = sig0 * sig0
    cov[:, 0, 1, 1] = sig1 * sig1
    cov[:, 0, 0, 1] = rho * sig0 * sig1
    cov[:, 0, 1, 0] = cov[:, 0, 0, 1]
    log_pi = np.zeros((n, 1), dtype=np.float64)
    tau = mu[:, None, :]
    return log_pi, tau, cov


# ── Analytical Stage-2 Mirror-WLS Kalman Update + Occam-Penalized Neyman-Pearson Statistics ──


def aggregate_mixture_moments(
    pi: np.ndarray, tau: np.ndarray, cov: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Law of Total Covariance aggregation over M components.

    Inputs: `pi (N, M)`, `tau (N, M, 2)`, `cov (N, M, 2, 2)`.
    Returns: `t_hat (N, 2)`, `Sigma (N, 2, 2)`, `sig (N, 2)`, `rho (N,)`.
    """
    t_hat = np.einsum("nm,nmk->nk", pi, tau)  # (N, 2)
    diff = tau - t_hat[:, None, :]  # (N, M, 2)
    cov_between = np.einsum("nm,nmi,nmj->nij", pi, diff, diff)
    cov_within = np.einsum("nm,nmij->nij", pi, cov)
    Sigma = cov_within + cov_between
    # Strict symmetry & SPD safety guard
    Sigma[:, 0, 0] = np.maximum(Sigma[:, 0, 0], SPAT_VAR_FLOOR_NS2)
    Sigma[:, 1, 1] = np.maximum(Sigma[:, 1, 1], SPAT_VAR_FLOOR_NS2)
    s01 = 0.5 * (Sigma[:, 0, 1] + Sigma[:, 1, 0])
    max_off = 0.99 * np.sqrt(Sigma[:, 0, 0] * Sigma[:, 1, 1])
    s01 = np.clip(s01, -max_off, max_off)
    Sigma[:, 0, 1] = s01
    Sigma[:, 1, 0] = s01
    sig = np.sqrt(np.stack([Sigma[:, 0, 0], Sigma[:, 1, 1]], axis=-1))
    rho = np.clip(s01 / np.maximum(sig[:, 0] * sig[:, 1], 1e-12), -0.99, 0.99)
    return t_hat, Sigma, sig, rho


def analytical_kalman_d10_update(
    log_pi_prior: np.ndarray,
    tau_prior: np.ndarray,
    cov_prior: np.ndarray,
    d10_obs: np.ndarray,
    c00_det: np.ndarray,
    c11_det: np.ndarray,
    c01_det: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    sigma_sync_inter_ns: float | np.ndarray = SIGMA_SYNC_INTER_NS,
    p_async: float | np.ndarray = 0.55,
    sigma_async_ns: float | np.ndarray = 15.0,
) -> dict[str, np.ndarray]:
    """Exact closed-form 2-regime {coincident, asynchronous} Bayesian Mirror-WLS Kalman update on `d10`.

    Physical observation model for `d10 = t_tw1_no2d - t_tw0_no2d`:
      p(d10 | T, x) = (1 - p_async) N(d10 | T1 - T0, sig_det_10^2 + sig_sync_inter^2)
                    +      p_async  N(d10 | 0, sigma_async^2)
    - On coincident 2-hit events (|d10 - h_m| <= ~2.5 ns), `w_sync,m -> 1` applies full sharp
      mirror-WLS Kalman gain `K_m = Sigma_m e_- / S_sync,m`.
    - On asynchronous multi-particle 2-hit events (|d10 - h_m| >> 3 ns, e.g. 5..50 ns),
      `w_sync,m -> 0` smoothly reverts component `m` to `(tau_prior, cov_prior)` with ZERO bogus kick.
    - Combines `{sync, async}` regimes via exact Law of Total Covariance (strictly SPD everywhere!)
      and updates mixture weights `pi_m^+` via exact marginal likelihood.
    """
    n, M, _ = tau_prior.shape
    pi_prior = np.exp(log_pi_prior - np.max(log_pi_prior, axis=-1, keepdims=True))
    pi_prior /= np.sum(pi_prior, axis=-1, keepdims=True)

    t_hat_prior, Sigma_prior, sig_prior, rho_prior = aggregate_mixture_moments(pi_prior, tau_prior, cov_prior)

    # Pure detector + physical coincident inter-plate variance (NO 2.6 ns asynchronous inflation!)
    sig_sync_arr = np.broadcast_to(np.asarray(sigma_sync_inter_ns, dtype=np.float64), (n,))
    p_async_arr = np.clip(np.broadcast_to(np.asarray(p_async, dtype=np.float64), (n,)), 1e-4, 0.999)
    sig_async_arr = np.maximum(np.broadcast_to(np.asarray(sigma_async_ns, dtype=np.float64), (n,)), 3.0)

    sig_det_10_sq = np.maximum(c00_det + c11_det - 2.0 * c01_det, 1e-4)
    sig_eff_10_sq = sig_det_10_sq + (sig_sync_arr * sig_sync_arr)

    can_update = a0 & a1 & np.isfinite(d10_obs)

    tau_post_m = tau_prior.copy()
    cov_post_m = cov_prior.copy()
    pi_post = pi_prior.copy()
    w_sync_out = np.zeros(n, dtype=np.float64)

    if np.any(can_update):
        idx = np.flatnonzero(can_update)
        tp = tau_prior[idx]  # (K, M, 2)
        cp = cov_prior[idx]  # (K, M, 2, 2)
        d10 = d10_obs[idx][:, None]  # (K, 1)
        se2 = sig_eff_10_sq[idx][:, None]  # (K, 1)
        pa = p_async_arr[idx][:, None]  # (K, 1)
        sa2 = (sig_async_arr[idx] ** 2)[:, None]  # (K, 1)

        # h_m = tau_1 - tau_0; v_m = Sigma_m @ (-1, +1)^T = (s01 - s00, s11 - s01)
        h_m = tp[..., 1] - tp[..., 0]
        v0 = cp[..., 0, 1] - cp[..., 0, 0]
        v1 = cp[..., 1, 1] - cp[..., 0, 1]
        S_sync_m = np.maximum(cp[..., 0, 0] + cp[..., 1, 1] - 2.0 * cp[..., 0, 1] + se2, 1e-5)
        nu_m = d10 - h_m

        # Exact log-likelihood under coincident vs asynchronous regimes
        log_lik_sync = np.log(1.0 - pa) - 0.5 * (math.log(2.0 * math.pi) + np.log(S_sync_m) + (nu_m * nu_m) / S_sync_m)
        log_lik_async = np.log(pa) - 0.5 * (math.log(2.0 * math.pi) + np.log(sa2) + (d10 * d10) / sa2)
        log_lik_tot = np.logaddexp(log_lik_sync, log_lik_async)
        w_sync_m = np.exp(log_lik_sync - log_lik_tot)  # strictly in [0, 1]

        inv_S = 1.0 / S_sync_m
        k0 = v0 * inv_S
        k1 = v1 * inv_S
        # Linear Kalman innovation shift under coincident regime
        d_tau0 = k0 * nu_m
        d_tau1 = k1 * nu_m

        # Exact Law of Total Mean & Covariance across {sync, async}:
        # tau_m^+ = tau_prior + w_sync * delta_tau
        # Sigma_m^+ = Sigma_prior - w_sync * (v v^T / S_sync) + w_sync * (1 - w_sync) * (delta_tau delta_tau^T)
        tp_new = np.empty_like(tp)
        tp_new[..., 0] = tp[..., 0] + w_sync_m * d_tau0
        tp_new[..., 1] = tp[..., 1] + w_sync_m * d_tau1

        w_var = w_sync_m * (1.0 - w_sync_m)
        cp_new = np.empty_like(cp)
        c00_n = np.maximum(cp[..., 0, 0] - w_sync_m * k0 * v0 + w_var * d_tau0 * d_tau0, SPAT_VAR_FLOOR_NS2)
        c11_n = np.maximum(cp[..., 1, 1] - w_sync_m * k1 * v1 + w_var * d_tau1 * d_tau1, SPAT_VAR_FLOOR_NS2)
        c01_n = cp[..., 0, 1] - w_sync_m * k0 * v1 + w_var * d_tau0 * d_tau1
        max_o = 0.99 * np.sqrt(c00_n * c11_n)
        c01_n = np.clip(c01_n, -max_o, max_o)
        cp_new[..., 0, 0] = c00_n
        cp_new[..., 1, 1] = c11_n
        cp_new[..., 0, 1] = c01_n
        cp_new[..., 1, 0] = c01_n

        log_w = log_pi_prior[idx] + log_lik_tot
        log_w -= np.max(log_w, axis=-1, keepdims=True)
        w = np.exp(log_w)
        w /= np.sum(w, axis=-1, keepdims=True)

        tau_post_m[idx] = tp_new
        cov_post_m[idx] = cp_new
        pi_post[idx] = w
        w_sync_out[idx] = np.sum(w * w_sync_m, axis=-1)

    t_hat_post, Sigma_post, sig_post, rho_post = aggregate_mixture_moments(pi_post, tau_post_m, cov_post_m)

    return {
        "pi_prior": pi_prior,
        "t_hat_prior": t_hat_prior,
        "Sigma_prior": Sigma_prior,
        "sig_spat_prior": sig_prior,
        "rho_spat_prior": rho_prior,
        "pi_post": pi_post,
        "tau_post_m": tau_post_m,
        "cov_post_m": cov_post_m,
        "t_hat_post": t_hat_post,
        "Sigma_post": Sigma_post,
        "sig_spat_post": sig_post,
        "rho_spat_post": rho_post,
        "sig_eff_10_sq": sig_eff_10_sq,
        "w_sync": w_sync_out,
    }


def compute_gls_and_occam_np_stats(
    dt0_no2d: np.ndarray,
    dt1_no2d: np.ndarray,
    dt0_prompt_cell: np.ndarray,
    dt1_prompt_cell: np.ndarray,
    kalman_out: dict[str, np.ndarray],
    c00_det: np.ndarray,
    c11_det: np.ndarray,
    c01_det: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute conditional GLS timing, sync chi2, and prompt-safe Occam-penalized dchi2_NP.

    CRITICAL INVARIANTS (A-WP1 #2):
      1. Prompt null H_0 stays 100% locked at `dt_prompt_cell` (T_cell(r_trk)) and `C_det`!
      2. `chi2_sync_cond` and `dchi2_NP_cond` evaluate 2-layer consistency strictly under the
         PRIOR predictive covariance `C_bs_prior = C_det + Sigma_prior` (NO 2.6 ns inflation;
         ZERO d10 double-dipping!) with exact Occam determinant `ln det(C_bs_prior C_det^-1) > 0`.
      3. One-sided delayed backscatter hypothesis (tau >= 0 vs H0: tau <= 0) guarantees
         strictly negative `dchi2_NP_cond` on negative-time events (`dt_comb_cond <= 0`).
    """
    n = len(dt0_no2d)
    t_hat_prior = kalman_out["t_hat_prior"]
    Sigma_prior = kalman_out["Sigma_prior"]
    t_hat_post = kalman_out["t_hat_post"]
    Sigma_post = kalman_out["Sigma_post"]

    # Per-layer conditional-TOF-corrected times (post 2-regime Kalman update on 2H; prior on 1H)
    dt0_cond = np.where(np.isfinite(dt0_no2d), dt0_no2d - t_hat_post[:, 0], np.nan)
    dt1_cond = np.where(np.isfinite(dt1_no2d), dt1_no2d - t_hat_post[:, 1], np.nan)

    # Prior residual times (used strictly for Occam NP likelihood ratio -> ZERO d10 double-dip!)
    dt0_prior = np.where(np.isfinite(dt0_no2d), dt0_no2d - t_hat_prior[:, 0], np.nan)
    dt1_prior = np.where(np.isfinite(dt1_no2d), dt1_no2d - t_hat_prior[:, 1], np.nan)

    v0 = a0 & np.isfinite(dt0_cond) & np.isfinite(dt0_prompt_cell)
    v1 = a1 & np.isfinite(dt1_cond) & np.isfinite(dt1_prompt_cell)
    both = v0 & v1
    only0 = v0 & (~v1)
    only1 = (~v0) & v1

    dt_comb_cond = np.full(n, np.nan, dtype=np.float64)
    sigma_comb_cond = np.full(n, np.nan, dtype=np.float64)
    dt10_cond = np.full(n, np.nan, dtype=np.float64)
    chi2_sync_cond = np.full(n, np.nan, dtype=np.float64)
    dchi2_back_cond = np.full(n, np.nan, dtype=np.float64)
    dchi2_NP_cond = np.full(n, np.nan, dtype=np.float64)

    # 2-Hit branch
    if np.any(both):
        idx = np.flatnonzero(both)
        # Posterior 2x2 GLS for optimal arrival-time estimator (dt_comb_cond, sigma_comb_cond)
        b00 = c00_det[idx] + Sigma_post[idx, 0, 0]
        b11 = c11_det[idx] + Sigma_post[idx, 1, 1]
        b01 = c01_det[idx] + Sigma_post[idx, 0, 1]
        max_b = 0.99 * np.sqrt(b00 * b11)
        b01 = np.clip(b01, -max_b, max_b)
        det_b = np.maximum(b00 * b11 - b01 * b01, 1e-9)
        u0 = (b11 - b01) / det_b
        u1 = (b00 - b01) / det_b
        den_b = np.maximum(u0 + u1, 1e-9)
        w0 = u0 / den_b
        w1 = u1 / den_b

        tc = w0 * dt0_cond[idx] + w1 * dt1_cond[idx]
        sc = np.sqrt(1.0 / den_b)
        dt_comb_cond[idx] = tc
        sigma_comb_cond[idx] = sc
        dt10_cond[idx] = dt1_cond[idx] - dt0_cond[idx]
        dchi2_back_cond[idx] = (np.maximum(0.0, tc) / sc) ** 2

        # Exact prior 2x2 covariance C_bs_prior = C_det + Sigma_prior (ZERO 2.6 ns inflation!)
        p00 = c00_det[idx] + Sigma_prior[idx, 0, 0]
        p11 = c11_det[idx] + Sigma_prior[idx, 1, 1]
        p01 = c01_det[idx] + Sigma_prior[idx, 0, 1]
        max_p = 0.99 * np.sqrt(p00 * p11)
        p01 = np.clip(p01, -max_p, max_p)
        det_p = np.maximum(p00 * p11 - p01 * p01, 1e-9)

        # Prior GLS mean & variance (exact orthogonal decomposition for tau >= 0 constraint)
        up0 = (p11 - p01) / det_p
        up1 = (p00 - p01) / det_p
        den_p = np.maximum(up0 + up1, 1e-9)
        tau_prior_gls = (up0 * dt0_prior[idx] + up1 * dt1_prior[idx]) / den_p
        var_tau_prior = 1.0 / den_p
        neg_pen = (np.minimum(0.0, tau_prior_gls) ** 2) / var_tau_prior

        # Exact prior predictive sync chi2 under C_bs_prior (e_-^T C_bs_prior e_-)
        d10_prior_res = dt1_prior[idx] - dt0_prior[idx]
        S_sync_prior = np.maximum(p00 + p11 - 2.0 * p01, 1e-5)
        chi2_sync = (d10_prior_res * d10_prior_res) / S_sync_prior
        chi2_sync_cond[idx] = chi2_sync

        # Locked prompt null H_0 (one-sided tau <= 0) at (dt0_prompt_cell, dt1_prompt_cell) with tight C_det
        d00 = c00_det[idx]
        d11 = c11_det[idx]
        d01 = c01_det[idx]
        det_d = np.maximum(d00 * d11 - d01 * d01, 1e-9)
        dp0 = dt0_prompt_cell[idx]
        dp1 = dt1_prompt_cell[idx]
        ud0 = (d11 - d01) / det_d
        ud1 = (d00 - d01) / det_d
        den_d = np.maximum(ud0 + ud1, 1e-9)
        tau_det_gls = (ud0 * dp0 + ud1 * dp1) / den_d
        s10_det = np.maximum(d00 + d11 - 2.0 * d01, 1e-5)
        chi2_sync_det = ((dp1 - dp0) ** 2) / s10_det
        chi2_prompt_onesided = chi2_sync_det + (np.maximum(0.0, tau_det_gls) ** 2) * den_d

        # Exact Gaussian Occam determinant penalty ln det(C_bs_prior C_det^-1) > 0
        occam_logdet = np.log(np.maximum(det_p / det_d, 1.0))
        dchi2_np_raw = chi2_prompt_onesided - (chi2_sync + neg_pen + occam_logdet)
        dchi2_NP_cond[idx] = np.where(tc > 0.0, dchi2_np_raw, np.minimum(dchi2_np_raw, -occam_logdet))

    # 1-Hit VN0 branch
    if np.any(only0):
        idx = np.flatnonzero(only0)
        v_bs0 = c00_det[idx] + Sigma_prior[idx, 0, 0]
        s_bs0 = np.sqrt(v_bs0)
        tc0 = dt0_cond[idx]
        dt_comb_cond[idx] = tc0
        sigma_comb_cond[idx] = s_bs0
        dchi2_back_cond[idx] = (np.maximum(0.0, tc0) / s_bs0) ** 2
        chi2_prompt0 = (np.maximum(0.0, dt0_prompt_cell[idx]) ** 2) / c00_det[idx]
        neg_pen0 = (np.minimum(0.0, dt0_prior[idx]) ** 2) / v_bs0
        occam0 = np.log(np.maximum(v_bs0 / c00_det[idx], 1.0))
        raw0 = chi2_prompt0 - (neg_pen0 + occam0)
        dchi2_NP_cond[idx] = np.where(tc0 > 0.0, raw0, np.minimum(raw0, -occam0))

    # 1-Hit VN1 branch
    if np.any(only1):
        idx = np.flatnonzero(only1)
        v_bs1 = c11_det[idx] + Sigma_prior[idx, 1, 1]
        s_bs1 = np.sqrt(v_bs1)
        tc1 = dt1_cond[idx]
        dt_comb_cond[idx] = tc1
        sigma_comb_cond[idx] = s_bs1
        dchi2_back_cond[idx] = (np.maximum(0.0, tc1) / s_bs1) ** 2
        chi2_prompt1 = (np.maximum(0.0, dt1_prompt_cell[idx]) ** 2) / c11_det[idx]
        neg_pen1 = (np.minimum(0.0, dt1_prior[idx]) ** 2) / v_bs1
        occam1 = np.log(np.maximum(v_bs1 / c11_det[idx], 1.0))
        raw1 = chi2_prompt1 - (neg_pen1 + occam1)
        dchi2_NP_cond[idx] = np.where(tc1 > 0.0, raw1, np.minimum(raw1, -occam1))

    return {
        "dt0_cond": dt0_cond,
        "dt1_cond": dt1_cond,
        "dt_comb_cond": dt_comb_cond,
        "sigma_comb_cond": sigma_comb_cond,
        "dt10_cond": dt10_cond,
        "chi2_sync_cond": chi2_sync_cond,
        "dchi2_back_cond": dchi2_back_cond,
        "dchi2_NP_cond": dchi2_NP_cond,
    }


# ── Closed-Form Gaussian-Mixture CRPS, NLL, PIT & Coverage Metrics ──


def _gmm_expect_abs_normal(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Exact E[|X|] for X ~ N(mu, var) (Gneiting & Raftery 2007)."""
    sig = np.sqrt(np.maximum(var, 1e-12))
    z = mu / sig
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + sc_special.erf(z / math.sqrt(2.0)))
    return mu * (2.0 * Phi - 1.0) + 2.0 * sig * phi


def gmm_1d_crps(y: np.ndarray, pi: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Exact closed-form 1D Gaussian-mixture CRPS (Grimit et al. 2006 / Gneiting & Raftery 2007)."""
    M = pi.shape[1]
    term1 = np.sum(pi * _gmm_expect_abs_normal(y[:, None] - mu, var), axis=1)
    term2 = np.zeros_like(term1)
    for m in range(M):
        for j in range(M):
            term2 += (pi[:, m] * pi[:, j]) * _gmm_expect_abs_normal(mu[:, m] - mu[:, j], var[:, m] + var[:, j])
    return np.maximum(0.0, term1 - 0.5 * term2)


def gmm_1d_pit(y: np.ndarray, pi: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Exact 1D Probability Integral Transform F(y) in (0, 1) for Gaussian mixture."""
    sig = np.sqrt(np.maximum(var, 1e-12))
    z = (y[:, None] - mu) / sig
    cdf = 0.5 * (1.0 + sc_special.erf(z / math.sqrt(2.0)))
    return np.clip(np.sum(pi * cdf, axis=1), 1e-9, 1.0 - 1e-9)


def gmm_2d_nll_np(y: np.ndarray, pi: np.ndarray, tau: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Exact 2D Gaussian-mixture negative log-likelihood in FP64."""
    diff = y[:, None, :] - tau  # (N, M, 2)
    s00 = np.maximum(cov[..., 0, 0], SPAT_VAR_FLOOR_NS2)
    s11 = np.maximum(cov[..., 1, 1], SPAT_VAR_FLOOR_NS2)
    s01 = cov[..., 0, 1]
    det = np.maximum(s00 * s11 - s01 * s01, 1e-12)
    quad = (s11 * diff[..., 0] ** 2 + s00 * diff[..., 1] ** 2 - 2.0 * s01 * diff[..., 0] * diff[..., 1]) / det
    log_p = np.log(np.maximum(pi, 1e-15)) - 0.5 * (2.0 * math.log(2.0 * math.pi) + np.log(det) + quad)
    mx = np.max(log_p, axis=1, keepdims=True)
    return -(mx[:, 0] + np.log(np.sum(np.exp(log_p - mx), axis=1)))


def evaluate_probabilistic_metrics(
    y_true: np.ndarray,
    pi: np.ndarray,
    tau: np.ndarray,
    cov: np.ndarray,
    m0: np.ndarray,
    m1: np.ndarray,
    m2h: np.ndarray,
    d10_obs: np.ndarray | None = None,
    sig_eff_10_sq: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute complete OOF probabilistic calibration & accuracy metrics."""
    t_hat, Sigma, _, _ = aggregate_mixture_moments(pi, tau, cov)
    e0 = y_true[:, 0] - t_hat[:, 0]
    e1 = y_true[:, 1] - t_hat[:, 1]

    rmse_dt0_ps = float(np.sqrt(np.mean(e0[m0] ** 2)) * 1e3) if np.any(m0) else float("nan")
    rmse_dt1_ps = float(np.sqrt(np.mean(e1[m1] ** 2)) * 1e3) if np.any(m1) else float("nan")

    if np.any(m2h):
        # Inverse-variance weighted spatial combination matching GLS weights
        c00 = Sigma[m2h, 0, 0] + 0.58 ** 2
        c11 = Sigma[m2h, 1, 1] + 0.58 ** 2
        c01 = Sigma[m2h, 0, 1]
        det = np.maximum(c00 * c11 - c01 * c01, 1e-9)
        u0 = (c11 - c01) / det
        u1 = (c00 - c01) / det
        w0 = u0 / np.maximum(u0 + u1, 1e-9)
        w1 = u1 / np.maximum(u0 + u1, 1e-9)
        e_comb = w0 * e0[m2h] + w1 * e1[m2h]
        rmse_dtcomb_ps = float(np.sqrt(np.mean(e_comb ** 2)) * 1e3)
        rmse_dt10_ps = float(np.sqrt(np.mean((e1[m2h] - e0[m2h]) ** 2)) * 1e3)
        nll_2d = float(np.mean(gmm_2d_nll_np(y_true[m2h], pi[m2h], tau[m2h], cov[m2h])))
        # 2D Mahalanobis chi2_2 coverage using moment-matched Sigma
        d_m = y_true[m2h] - t_hat[m2h]
        s00 = Sigma[m2h, 0, 0]
        s11 = Sigma[m2h, 1, 1]
        s01 = Sigma[m2h, 0, 1]
        det_s = np.maximum(s00 * s11 - s01 * s01, 1e-12)
        d2 = (s11 * d_m[:, 0] ** 2 + s00 * d_m[:, 1] ** 2 - 2.0 * s01 * d_m[:, 0] * d_m[:, 1]) / det_s
        cov50_2d = float(np.mean(d2 <= -2.0 * math.log(1.0 - 0.50)))
        cov68_2d = float(np.mean(d2 <= -2.0 * math.log(1.0 - 0.68268949)))
        cov90_2d = float(np.mean(d2 <= -2.0 * math.log(1.0 - 0.90)))
        cov95_2d = float(np.mean(d2 <= -2.0 * math.log(1.0 - 0.95)))
        if d10_obs is not None and sig_eff_10_sq is not None:
            valid_d10 = m2h & np.isfinite(d10_obs)
            if np.any(valid_d10):
                h_bar = t_hat[valid_d10, 1] - t_hat[valid_d10, 0]
                s10_tot = (
                    Sigma[valid_d10, 0, 0]
                    + Sigma[valid_d10, 1, 1]
                    - 2.0 * Sigma[valid_d10, 0, 1]
                    + sig_eff_10_sq[valid_d10]
                )
                z10 = (d10_obs[valid_d10] - h_bar) / np.sqrt(np.maximum(s10_tot, 1e-6))
                rms_z10 = float(np.sqrt(np.mean(np.clip(z10, -8.0, 8.0) ** 2)))
            else:
                rms_z10 = float("nan")
        else:
            rms_z10 = float("nan")
    else:
        rmse_dtcomb_ps = rmse_dt10_ps = nll_2d = rms_z10 = float("nan")
        cov50_2d = cov68_2d = cov90_2d = cov95_2d = float("nan")

    crps_0 = float(np.mean(gmm_1d_crps(y_true[m0, 0], pi[m0], tau[m0, :, 0], cov[m0, :, 0, 0])) * 1e3) if np.any(m0) else float("nan")
    crps_1 = float(np.mean(gmm_1d_crps(y_true[m1, 1], pi[m1], tau[m1, :, 1], cov[m1, :, 1, 1])) * 1e3) if np.any(m1) else float("nan")
    crps_avg = float(np.nanmean([crps_0, crps_1]))

    u0 = gmm_1d_pit(y_true[m0, 0], pi[m0], tau[m0, :, 0], cov[m0, :, 0, 0]) if np.any(m0) else np.array([])
    u1 = gmm_1d_pit(y_true[m1, 1], pi[m1], tau[m1, :, 1], cov[m1, :, 1, 1]) if np.any(m1) else np.array([])
    u_all = np.concatenate([u0, u1]) if (u0.size + u1.size) > 0 else np.array([])

    if u_all.size >= 20:
        ks_0 = float(sc_stats.kstest(u0, "uniform").statistic) if u0.size >= 20 else float("nan")
        ks_1 = float(sc_stats.kstest(u1, "uniform").statistic) if u1.size >= 20 else float("nan")
        cvm_0 = float(sc_stats.cramervonmises(u0, "uniform").statistic) if u0.size >= 20 else float("nan")
        cvm_1 = float(sc_stats.cramervonmises(u1, "uniform").statistic) if u1.size >= 20 else float("nan")
        pit_ks = float(np.nanmean([ks_0, ks_1]))
        pit_cvm = float(np.nanmean([cvm_0, cvm_1]))
        cov50_1d = float(np.mean((u_all >= 0.25) & (u_all <= 0.75)))
        cov68_1d = float(np.mean((u_all >= 0.15865525) & (u_all <= 0.84134475)))
        cov90_1d = float(np.mean((u_all >= 0.05) & (u_all <= 0.95)))
        cov95_1d = float(np.mean((u_all >= 0.025) & (u_all <= 0.975)))
    else:
        pit_ks = pit_cvm = cov50_1d = cov68_1d = cov90_1d = cov95_1d = float("nan")

    return {
        "n_m0": int(np.sum(m0)),
        "n_m1": int(np.sum(m1)),
        "n_2h": int(np.sum(m2h)),
        "rmse_dt0_ps": rmse_dt0_ps,
        "rmse_dt1_ps": rmse_dt1_ps,
        "rmse_dtcomb_ps": rmse_dtcomb_ps,
        "rmse_dt10_ps": rmse_dt10_ps,
        "nll_2d": nll_2d,
        "crps_0_ps": crps_0,
        "crps_1_ps": crps_1,
        "crps_avg_ps": crps_avg,
        "pit_ks_avg": pit_ks,
        "pit_cvm_avg": pit_cvm,
        "cov50_1d": cov50_1d,
        "cov68_1d": cov68_1d,
        "cov90_1d": cov90_1d,
        "cov95_1d": cov95_1d,
        "cov50_2d": cov50_2d,
        "cov68_2d": cov68_2d,
        "cov90_2d": cov90_2d,
        "cov95_2d": cov95_2d,
        "rms_z10": rms_z10,
    }


# ── Training & Batched Inference Helpers for PyTorch Models ──


def _train_4d_mdn(
    X_tr: np.ndarray,
    trk_tr: np.ndarray,
    pid_tr: np.ndarray,
    r_tr: np.ndarray,
    t_tr: np.ndarray,
    m2h_tr: np.ndarray,
    m1h0_tr: np.ndarray,
    m1h1_tr: np.ndarray,
    X_va: np.ndarray | None,
    trk_va: np.ndarray | None,
    pid_va: np.ndarray | None,
    r_va: np.ndarray | None,
    t_va: np.ndarray | None,
    m2h_va: np.ndarray | None,
    m1h0_va: np.ndarray | None,
    m1h1_va: np.ndarray | None,
    tbar_tensor: np.ndarray,
    n_components: int,
    device: torch.device,
    is_causal: bool = False,
    causal_col_mean: float = 0.0,
    causal_col_std: float = 1.0,
    epochs: int = 16,
    batch_size: int = 4096,
    lr: float = 2.5e-3,
    seed: int = RNG_SEED,
) -> tuple[BoundedSpatial4DMDN, dict[str, float]]:
    """Train 4D Bounded Tangent-MDN on Tesla T4 CUDA with exact 4D spatial + 2D pushforward TOF NLL.

    When `X_va` is provided (strictly run-disjoint internal validation split, NEVER the outer test fold),
    selects best validation checkpoint. When `X_va is None` (full production refit for fixed `epochs`),
    runs the exact cosine schedule with zero validation peeking.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = BoundedSpatial4DMDN(in_dim=X_tr.shape[1], n_components=n_components, hidden_dim=128).to(device)
    tbar_t = torch.from_numpy(tbar_tensor.astype(np.float32)).to(device)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    trk_tr_t = torch.from_numpy(trk_tr.astype(np.float32)).to(device)
    pid_tr_t = torch.from_numpy(pid_tr.astype(np.int64)).to(device)
    r_tr_t = torch.from_numpy(np.where(np.isfinite(r_tr), r_tr, 0.0).astype(np.float32)).to(device)
    t_tr_t = torch.from_numpy(np.where(np.isfinite(t_tr), t_tr, 0.0).astype(np.float32)).to(device)
    m2_tr_t = torch.from_numpy(m2h_tr).to(device)
    m0_tr_t = torch.from_numpy(m1h0_tr).to(device)
    m1_tr_t = torch.from_numpy(m1h1_tr).to(device)

    has_val = X_va is not None and len(X_va) > 0
    if has_val:
        assert trk_va is not None and pid_va is not None and r_va is not None and t_va is not None
        assert m2h_va is not None and m1h0_va is not None and m1h1_va is not None
        X_va_t = torch.from_numpy(X_va).to(device)
        trk_va_t = torch.from_numpy(trk_va.astype(np.float32)).to(device)
        pid_va_t = torch.from_numpy(pid_va.astype(np.int64)).to(device)
        t_va_t = torch.from_numpy(np.where(np.isfinite(t_va), t_va, 0.0).astype(np.float32)).to(device)
        m2_va_t = torch.from_numpy(m2h_va).to(device)
        m0_va_t = torch.from_numpy(m1h0_va).to(device)
        m1_va_t = torch.from_numpy(m1h1_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    n_tr = X_tr.shape[0]
    best_val = float("inf")
    best_ep = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    causal_idx = X_tr.shape[1] - 1
    c_std = max(causal_col_std, 1e-6)
    # d(phi_std)/d(dt_raw) = (1 / 15.0) / c_std
    dphi_std_ddtraw = (1.0 / 15.0) / c_std

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            ib = perm[start : start + batch_size]
            xb = X_tr_t[ib]
            if is_causal:
                xb = xb.detach().requires_grad_(True)
            trkb = trk_tr_t[ib]
            pidb = pid_tr_t[ib]
            rb = r_tr_t[ib]
            tb = t_tr_t[ib]
            m2b, m0b, m1b = m2_tr_t[ib], m0_tr_t[ib], m1_tr_t[ib]

            log_pi, mu, L, sig_wf = model(xb, trkb)
            tau, cov = model.pushforward_tof_sigma_points(mu, L, sig_wf, pidb, tbar_t)

            loss_spat = gmm_4d_spatial_nll(log_pi, mu, L, rb, m2b, m0b, m1b).mean()
            loss_tof = gmm_2d_tof_nll(log_pi, tau, cov, tb, m2b, m0b, m1b).mean()
            loss = 0.25 * loss_spat + 1.0 * loss_tof

            if is_causal:
                # Autograd Lipschitz penalty on BOTH empirical batch AND off-support uniform phi_rand ~ U(0, 1)
                # enforcing |dT_hat_k / d(dt_raw)| < 0.02 everywhere (mean + max-hinge!)
                pi_b = torch.exp(log_pi)
                t_bar = torch.sum(pi_b.unsqueeze(-1) * tau, dim=1)  # (B, 2)
                g0 = torch.autograd.grad(t_bar[:, 0].sum(), xb, create_graph=True, retain_graph=True)[0][:, causal_idx]
                g1 = torch.autograd.grad(t_bar[:, 1].sum(), xb, create_graph=True, retain_graph=True)[0][:, causal_idx]
                s0 = torch.abs(g0) * dphi_std_ddtraw
                s1 = torch.abs(g1) * dphi_std_ddtraw

                xb_rand = xb.detach().clone()
                phi_rand = torch.rand(xb.shape[0], device=device, dtype=xb.dtype)
                xb_rand[:, causal_idx] = torch.clamp((phi_rand - causal_col_mean) / c_std, -12.0, 12.0)
                xb_rand.requires_grad_(True)
                lp_r, mu_r, L_r, sw_r = model(xb_rand, trkb)
                tau_r, _ = model.pushforward_tof_sigma_points(mu_r, L_r, sw_r, pidb, tbar_t)
                t_bar_r = torch.sum(torch.exp(lp_r).unsqueeze(-1) * tau_r, dim=1)
                gr0 = torch.autograd.grad(t_bar_r[:, 0].sum(), xb_rand, create_graph=True, retain_graph=True)[0][:, causal_idx]
                gr1 = torch.autograd.grad(t_bar_r[:, 1].sum(), xb_rand, create_graph=True, retain_graph=True)[0][:, causal_idx]
                sr0 = torch.abs(gr0) * dphi_std_ddtraw
                sr1 = torch.abs(gr1) * dphi_std_ddtraw

                s_all = torch.cat([s0, s1, sr0, sr1], dim=0)
                lip_pen = (F.relu(s_all - 0.010) ** 2).mean() + 0.5 * (F.relu(s_all.max() - 0.013) ** 2)
                loss = loss + 8000.0 * lip_pen

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        sched.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for start in range(0, X_va_t.shape[0], 4096):
                    sl = slice(start, min(start + 4096, X_va_t.shape[0]))
                    lp, mu, L, sw = model(X_va_t[sl], trk_va_t[sl])
                    tau, cov = model.pushforward_tof_sigma_points(mu, L, sw, pid_va_t[sl], tbar_t)
                    lt = gmm_2d_tof_nll(lp, tau, cov, t_va_t[sl], m2_va_t[sl], m0_va_t[sl], m1_va_t[sl])
                    val_losses.append(lt)
                val_tof_nll = float(torch.cat(val_losses).mean().item())
            if val_tof_nll < best_val:
                best_val = val_tof_nll
                best_ep = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if has_val:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_tof_nll": best_val, "best_epoch": int(best_ep)}


def _infer_4d_mdn(
    model: BoundedSpatial4DMDN,
    X_std: np.ndarray,
    trk_xy: np.ndarray,
    pids: np.ndarray,
    tbar_tensor: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
    return_spatial: bool = False,
) -> dict[str, np.ndarray]:
    """Chunked GPU/CPU inference for BoundedSpatial4DMDN (zero VRAM OOM even on 50M rows)."""
    model.eval()
    n = X_std.shape[0]
    M = model.n_components
    p_idx_all = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID).astype(np.int64)
    tbar_t = torch.from_numpy(tbar_tensor.astype(np.float32)).to(device)

    log_pi_out = np.empty((n, M), dtype=np.float64)
    tau_out = np.empty((n, M, 2), dtype=np.float64)
    cov_out = np.empty((n, M, 2, 2), dtype=np.float64)
    sig_wf_out = np.empty((n, 2), dtype=np.float64)
    mu_out = np.empty((n, M, 4), dtype=np.float64) if return_spatial else None
    L_out = np.empty((n, M, 4, 4), dtype=np.float64) if return_spatial else None

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(X_std[start:end].astype(np.float32)).to(device)
            trkb = torch.from_numpy(trk_xy[start:end].astype(np.float32)).to(device)
            pidb = torch.from_numpy(p_idx_all[start:end]).to(device)
            lp, mu, L, sw = model(xb, trkb)
            tau, cov = model.pushforward_tof_sigma_points(mu, L, sw, pidb, tbar_t)
            log_pi_out[start:end] = lp.cpu().numpy().astype(np.float64)
            tau_out[start:end] = tau.cpu().numpy().astype(np.float64)
            cov_out[start:end] = cov.cpu().numpy().astype(np.float64)
            sig_wf_out[start:end] = sw.cpu().numpy().astype(np.float64)
            if return_spatial:
                assert mu_out is not None and L_out is not None
                mu_out[start:end] = mu.cpu().numpy().astype(np.float64)
                L_out[start:end] = L.cpu().numpy().astype(np.float64)

    res = {
        "log_pi": log_pi_out,
        "tau_prior": tau_out,
        "cov_prior": cov_out,
        "sig_wf": sig_wf_out,
    }
    if return_spatial:
        assert mu_out is not None and L_out is not None
        res["mu_4d"] = mu_out
        res["L_4d"] = L_out
    return res


def verify_causal_lipschitz_bound(
    model: BoundedSpatial4DMDN,
    scaler: FeatureScaler,
    X_nontime: np.ndarray,
    trk_xy: np.ndarray,
    pids: np.ndarray,
    tbar_tensor: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Verify exact causal-ramp safety: phi_causal == 0 for dt_raw <= 3.0 ns and max |dT_hat/d(dt_raw)| < 0.02."""
    n = min(4096, X_nontime.shape[0])
    rng = np.random.default_rng(224009)
    idx = rng.choice(X_nontime.shape[0], size=n, replace=False)
    X_sub = X_nontime[idx]
    trk_sub = trk_xy[idx]
    pid_sub = pids[idx]

    # Check finite-difference derivative across [-5.0, +20.0] ns (including negative prompt & ramp [3, 18] ns)
    dt_grid = np.concatenate([np.array([-5.0, -2.0]), np.linspace(0.0, 20.0, 21)])
    t_prev = None
    dt_prev = None
    max_slope = 0.0
    max_prompt_shift = 0.0
    t_at_0 = None
    for dtv in dt_grid:
        phi = np.full((n, 1), np.clip((dtv - 3.0) / 15.0, 0.0, 1.0), dtype=np.float64)
        X_full = np.hstack([X_sub, phi])
        X_std = scaler.transform(X_full)
        out = _infer_4d_mdn(model, X_std, trk_sub, pid_sub, tbar_tensor, device, batch_size=4096)
        pi = np.exp(out["log_pi"] - np.max(out["log_pi"], axis=-1, keepdims=True))
        pi /= np.sum(pi, axis=-1, keepdims=True)
        t_bar = np.einsum("nm,nmk->nk", pi, out["tau_prior"])
        if dtv == -5.0:
            t_at_0 = t_bar
        if dtv <= 3.0 and t_at_0 is not None:
            max_prompt_shift = max(max_prompt_shift, float(np.max(np.abs(t_bar - t_at_0))))
        if t_prev is not None and dt_prev is not None:
            step = max(1e-6, float(dtv - dt_prev))
            slope = float(np.max(np.abs(t_bar - t_prev)) / step)
            max_slope = max(max_slope, slope)
        t_prev = t_bar
        dt_prev = float(dtv)

    return {
        "max_prompt_shift_dt_le_3ns_ns": max_prompt_shift,
        "max_abs_dThat_ddtraw": max_slope,
        "passes_lipschitz_lt_0p02": bool(max_slope < 0.02 and max_prompt_shift < 1e-12),
    }


def _train_direct_2d_mdn(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    m2h_tr: np.ndarray,
    m1h0_tr: np.ndarray,
    m1h1_tr: np.ndarray,
    X_va: np.ndarray,
    t_va: np.ndarray,
    m2h_va: np.ndarray,
    m1h0_va: np.ndarray,
    m1h1_va: np.ndarray,
    n_components: int,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 4096,
    lr: float = 2.5e-3,
    seed: int = RNG_SEED + 100,
) -> tuple[DirectTof2DMDN, dict[str, float]]:
    """Train Direct-TOF 2D MDN (`M2a`) without 4D (x,y) physics bottleneck."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = DirectTof2DMDN(in_dim=X_tr.shape[1], n_components=n_components, hidden_dim=128).to(device)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    t_tr_t = torch.from_numpy(np.where(np.isfinite(t_tr), t_tr, 0.0).astype(np.float32)).to(device)
    m2_tr_t = torch.from_numpy(m2h_tr).to(device)
    m0_tr_t = torch.from_numpy(m1h0_tr).to(device)
    m1_tr_t = torch.from_numpy(m1h1_tr).to(device)

    X_va_t = torch.from_numpy(X_va).to(device)
    t_va_t = torch.from_numpy(np.where(np.isfinite(t_va), t_va, 0.0).astype(np.float32)).to(device)
    m2_va_t = torch.from_numpy(m2h_va).to(device)
    m0_va_t = torch.from_numpy(m1h0_va).to(device)
    m1_va_t = torch.from_numpy(m1h1_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n_tr = X_tr.shape[0]
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            ib = perm[start : start + batch_size]
            lp, tau, cov = model(X_tr_t[ib])
            loss = gmm_2d_tof_nll(lp, tau, cov, t_tr_t[ib], m2_tr_t[ib], m0_tr_t[ib], m1_tr_t[ib]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vals = []
            for start in range(0, X_va.shape[0], 4096):
                sl = slice(start, min(start + 4096, X_va.shape[0]))
                lp, tau, cov = model(X_va_t[sl])
                vals.append(gmm_2d_tof_nll(lp, tau, cov, t_va_t[sl], m2_va_t[sl], m0_va_t[sl], m1_va_t[sl]))
            vnll = float(torch.cat(vals).mean().item())
        if vnll < best_val:
            best_val = vnll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_tof_nll": best_val}


def _infer_direct_2d_mdn(
    model: DirectTof2DMDN, X_std: np.ndarray, device: torch.device, batch_size: int = 8192
) -> dict[str, np.ndarray]:
    model.eval()
    n = X_std.shape[0]
    M = model.n_components
    lp_o = np.empty((n, M), dtype=np.float64)
    tau_o = np.empty((n, M, 2), dtype=np.float64)
    cov_o = np.empty((n, M, 2, 2), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(X_std[start:end].astype(np.float32)).to(device)
            lp, tau, cov = model(xb)
            lp_o[start:end] = lp.cpu().numpy().astype(np.float64)
            tau_o[start:end] = tau.cpu().numpy().astype(np.float64)
            cov_o[start:end] = cov.cpu().numpy().astype(np.float64)
    return {"log_pi": lp_o, "tau_prior": tau_o, "cov_prior": cov_o}


# ── Shared Export Contract for WP3 (`predict_cond_tof_batch`) ──

_BUNDLE_MEM_CACHE: dict[str, dict[str, Any]] = {}


def _load_bundle_cached(bundle_path: str | Path, device: torch.device) -> dict[str, Any]:
    key = f"{Path(bundle_path).resolve()}::{device}"
    if key in _BUNDLE_MEM_CACHE:
        return _BUNDLE_MEM_CACHE[key]
    raw = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
    model_cfg = raw["model_nontime_cfg"]
    model = BoundedSpatial4DMDN(
        in_dim=int(model_cfg["in_dim"]),
        n_components=int(model_cfg["n_components"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    )
    model.load_state_dict(raw["model_nontime_state"])
    model.to(device)
    model.eval()
    entry = {
        "raw": raw,
        "model_nontime": model,
        "scaler_nontime": FeatureScaler.from_dict(raw["scaler_nontime"]),
        "tbar_tensor": np.asarray(raw["tbar_tensor"], dtype=np.float64),
        "cov_bank": raw["cov_bank"],
        "sigma_sync_inter_ns": float(raw.get("sigma_sync_inter_ns", raw.get("sigma_inter_plate_ns", SIGMA_SYNC_INTER_NS))),
        "p_async_d10": float(raw.get("p_async_d10", 0.55)),
        "sigma_async_d10_ns": float(raw.get("sigma_async_d10_ns", 15.0)),
    }
    _BUNDLE_MEM_CACHE[key] = entry
    return entry


def _sample_synthetic_dt2d_nonhits(
    run: np.ndarray,
    event_id: np.ndarray,
    pids: np.ndarray,
    log_pi: np.ndarray,
    mu_4d: np.ndarray,
    L_4d: np.ndarray,
    sig_wf: np.ndarray,
    tbar_tensor: np.ndarray,
) -> np.ndarray:
    """Deterministic SplitMix64 prior draw (r0_syn, r1_syn) ~ p_prior(r0, r1 | x_nontime) + sigma_wf jitter.

    Used strictly for the 14 non-HITS GENIE runs (Trap S224-1 forward-folding parity).
    """
    n, M = log_pi.shape
    pi = np.exp(log_pi - np.max(log_pi, axis=-1, keepdims=True))
    pi /= np.sum(pi, axis=-1, keepdims=True)
    cdf = np.cumsum(pi, axis=-1)
    cdf[:, -1] = 1.0

    u_cat = splitmix64_uniform01(run, event_id, stream_idx=0)
    m_idx = np.sum(u_cat[:, None] > cdf, axis=1)
    m_idx = np.clip(m_idx, 0, M - 1)

    z = splitmix64_normals(run, event_id, n_dims=6, base_stream=1)  # 4 spatial + 2 waveform jitter
    row_idx = np.arange(n, dtype=np.int64)
    mu_sel = mu_4d[row_idx, m_idx]  # (N, 4)
    L_sel = L_4d[row_idx, m_idx]  # (N, 4, 4)
    r_syn = mu_sel + np.einsum("nij,nj->ni", L_sel, z[:, 0:4])
    x0 = np.clip(r_syn[:, 0], OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y0 = np.clip(r_syn[:, 1], OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    x1 = np.clip(r_syn[:, 2], OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y1 = np.clip(r_syn[:, 3], OMEGA_VN_YMIN, OMEGA_VN_YMAX)

    t0_syn = eval_omega_bank_np(tbar_tensor, pids, x0, y0, 0) + sig_wf[:, 0] * z[:, 4]
    t1_syn = eval_omega_bank_np(tbar_tensor, pids, x1, y1, 1) + sig_wf[:, 1] * z[:, 5]
    return np.column_stack([t0_syn, t1_syn])


def predict_cond_tof_batch(
    bundle_path: str | Path,
    ev_dict: dict[str, np.ndarray],
    is_mc: bool,
    is_genie: bool,
    hits_dt2d_wf: np.ndarray | None = None,
    device: str = "cuda",
    chunk_size: int = 262144,
) -> dict[str, np.ndarray]:
    """Shared WP1 -> WP3 inference contract (Stage 224 Plan §3 Module 1).

    Applies exact Trap S224-1 forward-folding parity across Real Data, 55-run HITS GENIE,
    14 non-HITS GENIE runs (deterministic SplitMix64 prior draw + waveform jitter), and
    FLUKA V6 prompt muons (forward-folding T_{k,cell}(r_trk)).

    Returns dict of float64 numpy arrays:
      - `t_hat_prior (N, 2)`, `sig_spat_prior (N, 2)`, `rho_spat_prior (N,)`
      - `t_hat_post (N, 2)`,  `sig_spat_post (N, 2)`,  `rho_spat_post (N,)`
      - `dt_comb_cond (N,)`, `sigma_comb_cond (N,)`, `dt10_cond (N,)`
      - `chi2_sync_cond (N,)`, `dchi2_back_cond (N,)`, `dchi2_NP_cond (N,)`
      - `dt0_fold_or_obs (N,)`, `dt1_fold_or_obs (N,)` (per-layer conditional-TOF-corrected times)
      - plus `dt0_prompt_fold_or_obs (N,)`, `dt1_prompt_fold_or_obs (N,)` (prompt-cell frame)
    """
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    b = _load_bundle_cached(bundle_path, dev)
    model: BoundedSpatial4DMDN = b["model_nontime"]
    scaler: FeatureScaler = b["scaler_nontime"]
    tbar_tensor: np.ndarray = b["tbar_tensor"]
    cov_bank: dict[str, dict[str, float]] = b["cov_bank"]
    sig_sync_inter = float(b["sigma_sync_inter_ns"])
    p_async_d10 = float(b["p_async_d10"])
    sig_async_d10 = float(b["sigma_async_d10_ns"])

    n = len(ev_dict["trk_x_vn"])
    out: dict[str, np.ndarray] = {
        "t_hat_prior": np.empty((n, 2), dtype=np.float64),
        "sig_spat_prior": np.empty((n, 2), dtype=np.float64),
        "rho_spat_prior": np.empty(n, dtype=np.float64),
        "t_hat_post": np.empty((n, 2), dtype=np.float64),
        "sig_spat_post": np.empty((n, 2), dtype=np.float64),
        "rho_spat_post": np.empty(n, dtype=np.float64),
        "dt_comb_cond": np.empty(n, dtype=np.float64),
        "sigma_comb_cond": np.empty(n, dtype=np.float64),
        "dt10_cond": np.empty(n, dtype=np.float64),
        "chi2_sync_cond": np.empty(n, dtype=np.float64),
        "dchi2_back_cond": np.empty(n, dtype=np.float64),
        "dchi2_NP_cond": np.empty(n, dtype=np.float64),
        "dt0_fold_or_obs": np.empty(n, dtype=np.float64),
        "dt1_fold_or_obs": np.empty(n, dtype=np.float64),
        "dt0_prompt_fold_or_obs": np.empty(n, dtype=np.float64),
        "dt1_prompt_fold_or_obs": np.empty(n, dtype=np.float64),
    }
    if n == 0:
        return out

    f_dig1_down = 1.0 if is_mc else 0.70

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub_ev = {
            k: (v[start:end] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n) else v)
            for k, v in ev_dict.items()
        }
        X_nt, a0, a1 = build_nontime_features(sub_ev)
        X_std = scaler.transform(X_nt)
        trk_xy = X_nt[:, 0:2]
        pids = np.asarray(sub_ev["period_id"], dtype=np.int64)

        need_syn = bool(is_mc and is_genie)
        inf = _infer_4d_mdn(
            model, X_std, trk_xy, pids, tbar_tensor, dev, batch_size=16384, return_spatial=need_syn
        )

        t_cell0 = eval_legacy_cell_bank_np(tbar_tensor, pids, trk_xy[:, 0], trk_xy[:, 1], 0)
        t_cell1 = eval_legacy_cell_bank_np(tbar_tensor, pids, trk_xy[:, 0], trk_xy[:, 1], 1)

        dt0_in = np.asarray(sub_ev["dt0"], dtype=np.float64)
        dt1_in = np.asarray(sub_ev["dt1"], dtype=np.float64)

        if not is_mc:
            # Real Data: dt0/dt1 ALREADY have -T_cell(r_trk) subtracted; t_tw_no2d contains +T_true
            dt0_no2d = dt0_in + t_cell0
            dt1_no2d = dt1_in + t_cell1
            dt0_prompt = dt0_in.copy()
            dt1_prompt = dt1_in.copy()
            if "t_tw0_no2d" in sub_ev and "t_tw1_no2d" in sub_ev:
                tw0 = np.asarray(sub_ev["t_tw0_no2d"], dtype=np.float64)
                tw1 = np.asarray(sub_ev["t_tw1_no2d"], dtype=np.float64)
                d10_obs = np.where(np.isfinite(tw0) & np.isfinite(tw1), tw1 - tw0, dt1_no2d - dt0_no2d)
            else:
                d10_obs = dt1_no2d - dt0_no2d
        elif is_genie:
            # GENIE MC (Trap S224-1): forward-fold exact HITS wf-peak where finite, else deterministic SplitMix64 draw
            syn_dt2d = _sample_synthetic_dt2d_nonhits(
                sub_ev["run"],
                sub_ev["eventID"],
                pids,
                inf["log_pi"],
                inf["mu_4d"],
                inf["L_4d"],
                inf["sig_wf"],
                tbar_tensor,
            )
            if hits_dt2d_wf is not None:
                h_sub = np.asarray(hits_dt2d_wf[start:end], dtype=np.float64)
                dt2d_0 = np.where(np.isfinite(h_sub[:, 0]), h_sub[:, 0], syn_dt2d[:, 0])
                dt2d_1 = np.where(np.isfinite(h_sub[:, 1]), h_sub[:, 1], syn_dt2d[:, 1])
            else:
                dt2d_0 = syn_dt2d[:, 0]
                dt2d_1 = syn_dt2d[:, 1]
            dt0_no2d = dt0_in + dt2d_0
            dt1_no2d = dt1_in + dt2d_1
            dt0_prompt = dt0_no2d - t_cell0
            dt1_prompt = dt1_no2d - t_cell1
            if "t_tw0_no2d" in sub_ev and "t_tw1_no2d" in sub_ev:
                tw0 = np.asarray(sub_ev["t_tw0_no2d"], dtype=np.float64)
                tw1 = np.asarray(sub_ev["t_tw1_no2d"], dtype=np.float64)
                d10_obs = np.where(
                    np.isfinite(tw0) & np.isfinite(tw1), (tw1 - tw0) + (dt2d_1 - dt2d_0), dt1_no2d - dt0_no2d
                )
            else:
                d10_obs = dt1_no2d - dt0_no2d
        else:
            # FLUKA V6 Prompt Muons (Trap S224-1): forward-fold T_{k,cell}(r_trk) for exact Data parity
            dt0_no2d = dt0_in + t_cell0
            dt1_no2d = dt1_in + t_cell1
            dt0_prompt = dt0_in.copy()
            dt1_prompt = dt1_in.copy()
            if "t_tw0_no2d" in sub_ev and "t_tw1_no2d" in sub_ev:
                tw0 = np.asarray(sub_ev["t_tw0_no2d"], dtype=np.float64)
                tw1 = np.asarray(sub_ev["t_tw1_no2d"], dtype=np.float64)
                d10_obs = np.where(
                    np.isfinite(tw0) & np.isfinite(tw1), (tw1 - tw0) + (t_cell1 - t_cell0), dt1_no2d - dt0_no2d
                )
            else:
                d10_obs = dt1_no2d - dt0_no2d

        c00_det, c11_det, c01_det = compute_detector_cov_2x2(
            sub_ev["sig_dt0"], sub_ev["sig_dt1"], sub_ev["sig_t0_down"], pids, cov_bank, f_dig1_down=f_dig1_down
        )
        k_out = analytical_kalman_d10_update(
            inf["log_pi"],
            inf["tau_prior"],
            inf["cov_prior"],
            d10_obs,
            c00_det,
            c11_det,
            c01_det,
            a0,
            a1,
            sigma_sync_inter_ns=sig_sync_inter,
            p_async=p_async_d10,
            sigma_async_ns=sig_async_d10,
        )
        stats = compute_gls_and_occam_np_stats(
            dt0_no2d,
            dt1_no2d,
            dt0_prompt,
            dt1_prompt,
            k_out,
            c00_det,
            c11_det,
            c01_det,
            a0,
            a1,
        )

        sl = slice(start, end)
        out["t_hat_prior"][sl] = k_out["t_hat_prior"]
        out["sig_spat_prior"][sl] = k_out["sig_spat_prior"]
        out["rho_spat_prior"][sl] = k_out["rho_spat_prior"]
        out["t_hat_post"][sl] = k_out["t_hat_post"]
        out["sig_spat_post"][sl] = k_out["sig_spat_post"]
        out["rho_spat_post"][sl] = k_out["rho_spat_post"]
        out["dt_comb_cond"][sl] = stats["dt_comb_cond"]
        out["sigma_comb_cond"][sl] = stats["sigma_comb_cond"]
        out["dt10_cond"][sl] = stats["dt10_cond"]
        out["chi2_sync_cond"][sl] = stats["chi2_sync_cond"]
        out["dchi2_back_cond"][sl] = stats["dchi2_back_cond"]
        out["dchi2_NP_cond"][sl] = stats["dchi2_NP_cond"]
        out["dt0_fold_or_obs"][sl] = stats["dt0_cond"]
        out["dt1_fold_or_obs"][sl] = stats["dt1_cond"]
        out["dt0_prompt_fold_or_obs"][sl] = dt0_prompt
        out["dt1_prompt_fold_or_obs"][sl] = dt1_prompt

    return out


# ── Dataset Join, CV Split & Statistics Helpers ──


def exact_inner_join_hits_and_vault(
    bs_hits_path: Path, vault_genie_path: Path, min_match_rate: float = 0.999
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact inner join of bs_hits_xy_55runs.root and s223_vault_tier1_genie.root on (run, eventID).

    Asserts:
      - HITS vertex match rate >= 99.9%
      - 0 duplicate (run, eventID) keys in bs_hits_xy and matched Vault GENIE
      - > 99.9% inner join rate
    """
    with uproot.open(bs_hits_path) as tf:
        rs = tf["run_summary"].arrays(["run", "n_kin_sr", "n_hits_matched", "n_saved_rows"], library="np")
        tot_kin = int(np.sum(rs["n_kin_sr"]))
        tot_matched = int(np.sum(rs["n_hits_matched"]))
        match_rate = tot_matched / max(1, tot_kin)
        if match_rate < min_match_rate:
            raise RuntimeError(f"HITS match-rate gate FAILED: {100.0 * match_rate:.4f}% < {100.0 * min_match_rate:.3f}%")
        bs = tf["bs_hits_xy"].arrays(
            [
                "run",
                "eventID",
                "hits_vtx_match",
                "target_period_id",
                "in_lead_block",
                "trk_x_vn",
                "trk_y_vn",
                "vn_q_raw",
                "vn_status",
                "vn_valid",
                "vn_dt_mc",
                "vn_sig_mc",
                "vn_sig_dt_mc",
                "t0_down",
                "sigma_t0_down",
                "down_ok",
                "g4_nhits",
                "g4_x_qw",
                "g4_y_qw",
                "g4_rms_x_qw",
                "g4_rms_y_qw",
                "g4_cov_xy_qw",
                "g4_dt2d_wf_peak_per",
                "g4_dt2d_wf_peak_24pre",
                "g4_dt2d_wf_cfd50_per",
                "g4_qfrac_em",
                "g4_qfrac_pi_p",
                "g4_qfrac_n_rec",
                "truth_z_mm",
            ],
            library="np",
        )

    n_bs = len(bs["run"])
    bs_keys = np.empty(n_bs, dtype=[("run", np.int64), ("eventID", np.int64)])
    bs_keys["run"] = bs["run"].astype(np.int64)
    bs_keys["eventID"] = bs["eventID"].astype(np.int64)
    if len(np.unique(bs_keys)) != n_bs:
        raise RuntimeError(f"Duplicate (run, eventID) keys detected in {bs_hits_path}!")

    vault_cols = [
        "run",
        "eventID",
        "period_id",
        "region",
        "flags",
        "dt0",
        "dt1",
        "sig_dt0",
        "sig_dt1",
        "t0_down",
        "sig_t0_down",
        "t_tw0_no2d",
        "t_tw1_no2d",
        "q0_raw",
        "q1_raw",
        "vn0_status",
        "vn1_status",
        "vn0_sat",
        "vn1_sat",
        "v10_q_raw",
        "v11_q_raw",
        "v20_q_raw",
        "v21_q_raw",
        "v20_q_fit",
        "v21_q_fit",
        "ps0_q_raw",
        "ps1_q_raw",
        "ps0_q_eff",
        "ps1_q_eff",
        "tim_q_match",
        "long_tracks",
        "lead_pz0_gev",
        "lead_q",
        "lead_chi2_ndf",
        "trk_x_vn",
        "trk_y_vn",
        "r_ift",
        "r_vn",
        "r_max",
        "theta_mrad",
    ]
    with uproot.open(vault_genie_path) as vf:
        vg = vf["s223_events"].arrays(vault_cols, library="np")

    # Restrict vault rows to the 55 HITS runs & Kin-SR before key uniqueness check
    bs_runs_unique = np.unique(bs["run"].astype(np.int64))
    vg_mask = np.isin(vg["run"].astype(np.int64), bs_runs_unique) & (vg["region"] == REG_KIN_SR)
    vg_idx_all = np.flatnonzero(vg_mask)
    vg_keys = np.empty(vg_idx_all.size, dtype=[("run", np.int64), ("eventID", np.int64)])
    vg_keys["run"] = vg["run"][vg_idx_all].astype(np.int64)
    vg_keys["eventID"] = vg["eventID"][vg_idx_all].astype(np.int64)
    if len(np.unique(vg_keys)) != vg_idx_all.size:
        raise RuntimeError(f"Duplicate (run, eventID) keys detected in Kin-SR of {vault_genie_path}!")

    order_vg = np.argsort(vg_keys)
    vg_keys_sorted = vg_keys[order_vg]
    pos = np.searchsorted(vg_keys_sorted, bs_keys)
    in_bounds = pos < vg_keys_sorted.size
    matched = np.zeros(n_bs, dtype=bool)
    matched[in_bounds] = vg_keys_sorted[pos[in_bounds]] == bs_keys[in_bounds]
    join_rate = float(np.mean(matched))
    if join_rate <= 0.999:
        raise RuntimeError(f"Inner join rate FAILED: {100.0 * join_rate:.4f}% <= 99.9%")

    bs_m = np.flatnonzero(matched)
    vg_m = vg_idx_all[order_vg[pos[matched]]]

    joined: dict[str, np.ndarray] = {}
    for col in vault_cols:
        joined[col] = vg[col][vg_m]
    # Attach all HITS truth columns
    for col in (
        "hits_vtx_match",
        "target_period_id",
        "in_lead_block",
        "vn_valid",
        "vn_dt_mc",
        "vn_sig_mc",
        "vn_sig_dt_mc",
        "down_ok",
        "g4_nhits",
        "g4_x_qw",
        "g4_y_qw",
        "g4_rms_x_qw",
        "g4_rms_y_qw",
        "g4_cov_xy_qw",
        "g4_dt2d_wf_peak_per",
        "g4_dt2d_wf_peak_24pre",
        "g4_dt2d_wf_cfd50_per",
        "g4_qfrac_em",
        "g4_qfrac_pi_p",
        "g4_qfrac_n_rec",
        "truth_z_mm",
    ):
        joined[col] = bs[col][bs_m]

    # Verify exact run/eventID alignment
    assert np.array_equal(joined["run"].astype(np.int64), bs["run"][bs_m].astype(np.int64))
    assert np.array_equal(joined["eventID"].astype(np.int64), bs["eventID"][bs_m].astype(np.int64))

    info = {
        "n_hits_runs": int(bs_runs_unique.size),
        "tot_kin_sr_55runs": tot_kin,
        "tot_hits_matched": tot_matched,
        "hits_vtx_match_rate": float(match_rate),
        "n_bs_rows": int(n_bs),
        "n_joined_rows": int(bs_m.size),
        "join_rate": join_rate,
        "n_duplicate_keys_bs": 0,
        "n_duplicate_keys_vault": 0,
    }
    return joined, info


def assign_run_grouped_folds(runs: np.ndarray, pids: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Strictly run-grouped 5-fold CV assignment, period-stratified & balanced by event count."""
    u_runs, inv, counts = np.unique(runs, return_inverse=True, return_counts=True)
    run_pid = np.zeros(u_runs.size, dtype=np.int64)
    for i, r in enumerate(u_runs):
        run_pid[i] = int(pids[runs == r][0])

    fold_of_run = np.zeros(u_runs.size, dtype=np.int64)
    fold_totals = np.zeros(n_splits, dtype=np.int64)
    # Assign runs largest-first within each period to the currently lightest fold
    for pid in sorted(np.unique(run_pid).tolist()):
        r_idx = np.flatnonzero(run_pid == pid)
        r_idx = r_idx[np.argsort(-counts[r_idx])]
        for ri in r_idx:
            f = int(np.argmin(fold_totals))
            fold_of_run[ri] = f
            fold_totals[f] += counts[ri]

    ev_fold = fold_of_run[inv]
    # Hard zero-leak check: every run appears in strictly ONE fold
    for f in range(n_splits):
        r_in = set(np.unique(runs[ev_fold == f]).tolist())
        r_out = set(np.unique(runs[ev_fold != f]).tolist())
        if r_in & r_out:
            raise RuntimeError(f"CV run leakage detected in fold {f}: {r_in & r_out}")
    return ev_fold


def weighted_quantile(values: np.ndarray, quantiles: list[float], weights: np.ndarray) -> np.ndarray:
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    v = values[m]
    w = weights[m]
    if v.size == 0:
        return np.full(len(quantiles), np.nan)
    order = np.argsort(v)
    v = v[order]
    cdf = np.cumsum(w[order])
    cdf /= cdf[-1]
    return np.interp(quantiles, cdf, v)


def robust_core_sigma(values: np.ndarray, weights: np.ndarray) -> float:
    q16, q84 = weighted_quantile(values, [0.15865525, 0.84134475], weights)
    return float(0.5 * (q84 - q16))


def weighted_ols_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Weighted linear regression y = a + b*x with standard error and Pearson r."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    if int(np.sum(m)) < 10:
        return {"n": int(np.sum(m)), "slope": float("nan"), "slope_err": float("nan"), "intercept": float("nan"), "pearson_r": float("nan")}
    xv, yv, wv = x[m], y[m], w[m]
    ws = float(np.sum(wv))
    mx = float(np.sum(wv * xv) / ws)
    my = float(np.sum(wv * yv) / ws)
    dx = xv - mx
    dy = yv - my
    sxx = float(np.sum(wv * dx * dx))
    syy = float(np.sum(wv * dy * dy))
    sxy = float(np.sum(wv * dx * dy))
    if sxx <= 1e-12 or syy <= 1e-12:
        return {"n": int(xv.size), "slope": float("nan"), "slope_err": float("nan"), "intercept": my, "pearson_r": float("nan")}
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = yv - (intercept + slope * xv)
    n_eff = (ws * ws) / max(1e-12, float(np.sum(wv * wv)))
    s2 = float(np.sum(wv * resid * resid) / ws) * (n_eff / max(1.0, n_eff - 2.0))
    slope_err = math.sqrt(max(0.0, s2 / (sxx / ws * max(1.0, n_eff))))
    r = sxy / math.sqrt(sxx * syy)
    return {
        "n": int(xv.size),
        "n_eff": float(n_eff),
        "slope": float(slope),
        "slope_err": float(slope_err),
        "intercept": float(intercept),
        "pearson_r": float(r),
    }


def write_tsv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    lines = ["\t".join(header)]
    for r in rows:
        vals = []
        for v in r:
            if isinstance(v, float):
                vals.append("nan" if not math.isfinite(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n")


# ── Publication Figures (ZERO \text{} anywhere in matplotlib!) ──


def make_figures(
    out_dir: Path,
    model_metrics: dict[str, dict[str, float]],
    pit_store: dict[str, np.ndarray],
    cov_curves: dict[str, dict[str, list[float]]],
    het_data: dict[str, Any],
    tomo_plot_data: dict[str, Any],
    roc_plot_data: dict[str, Any],
    transfer_metrics: dict[str, dict[str, float]],
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )

    # Fig 01: Model RMSE & CRPS Ladder
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    order_keys = [
        k
        for k in (
            "M0a",
            "M0b",
            "M1a_prior",
            "M1a_post",
            "M1b_nontime_prior",
            "M1b_nontime_post",
            "M1b_causal_prior",
            "M1b_causal_post",
            "M2a_prior",
            "M2a_post",
            "M2b_prior",
            "M2b_post",
        )
        if k in model_metrics
    ]
    y_pos = np.arange(len(order_keys))
    r_comb = [model_metrics[k].get("core_rmse_dtcomb_ps", model_metrics[k]["rmse_dtcomb_ps"]) for k in order_keys]
    r_d10 = [model_metrics[k].get("core_rmse_dt10_ps", model_metrics[k]["rmse_dt10_ps"]) for k in order_keys]
    crps_v = [model_metrics[k]["crps_avg_ps"] for k in order_keys]

    ax = axes[0]
    ax.barh(y_pos - 0.18, r_comb, height=0.34, label="Core RMSE(dt_comb) [ps]", color="#1f77b4")
    ax.barh(y_pos + 0.18, r_d10, height=0.34, label="Core RMSE(dt10) [ps]", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order_keys)
    ax.invert_yaxis()
    ax.set_xlabel("OOF Residual RMSE (99.8% Single-Pulse Core) [ps]")
    ax.set_title("5-Fold Run-Grouped OOF Timing Resolution")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    colors = ["#7f7f7f" if k.startswith("M0") else ("#2ca02c" if k.startswith("M1") else "#9467bd") for k in order_keys]
    ax.barh(y_pos, crps_v, height=0.55, color=colors)
    for i, val in enumerate(crps_v):
        if math.isfinite(val):
            ax.text(val + 1.0, i, f"{val:.1f} ps", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order_keys)
    ax.invert_yaxis()
    ax.set_xlabel("Closed-Form Gaussian-Mixture CRPS [ps]")
    ax.set_title("Proper Probabilistic Score (Lower is Better)")
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Stage 224 WP1: Conditional 4D Spatial TOF & Analytical Mirror-WLS Kalman Update", y=1.01)
    fig.savefig(out_dir / "fig01_model_rmse_crps.png")
    plt.close(fig)

    # Fig 02: PIT Uniformity & Empirical vs Nominal Coverage
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    bins = np.linspace(0.0, 1.0, 21)
    for k, col in (
        ("M0b", "#7f7f7f"),
        ("M1a_prior", "#1f77b4"),
        ("M1b_nontime_prior", "#2ca02c"),
        ("M1b_nontime_post", "#d62728"),
        ("M2b_prior", "#9467bd"),
    ):
        if k in pit_store and pit_store[k].size > 0:
            ax.hist(pit_store[k], bins=bins, density=True, histtype="step", lw=1.8, label=k, color=col)
    ax.axhline(1.0, color="k", ls="--", lw=1.1, label="Ideal Uniform")
    ax.set_xlabel("1D Probability Integral Transform u = F(y)")
    ax.set_ylabel("Density")
    ax.set_title("OOF PIT Calibration")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", ncol=2)

    ax = axes[1]
    nom = [0.50, 0.6827, 0.90, 0.95]
    ax.plot(nom, nom, "k--", lw=1.2, label="Ideal Calibration")
    for k, col, mk in (
        ("M0b", "#7f7f7f", "s"),
        ("M1a_prior", "#1f77b4", "^"),
        ("M1b_nontime_prior", "#2ca02c", "o"),
        ("M1b_nontime_post", "#d62728", "D"),
        ("M2b_prior", "#9467bd", "v"),
    ):
        if k in cov_curves:
            ax.plot(nom, cov_curves[k]["1d"], marker=mk, lw=1.6, color=col, label=f"{k} (1D)")
            ax.plot(nom, cov_curves[k]["2d"], marker=mk, lw=1.1, ls=":", color=col, alpha=0.75)
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Empirical OOF Coverage (solid=1D, dotted=2D chi2)")
    ax.set_title("Credible Interval Calibration (50 / 68.3 / 90 / 95%)")
    ax.set_xlim(0.45, 0.99)
    ax.set_ylim(0.45, 0.99)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.savefig(out_dir / "fig02_pit_coverage.png")
    plt.close(fig)

    # Fig 03: Physical Heteroscedasticity vs R_leak & A_Q
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.errorbar(
        het_data["rleak_centers"],
        het_data["true_sig_r_rleak"],
        yerr=het_data["true_sig_r_rleak_err"],
        fmt="ko-",
        lw=1.6,
        label="True Geant4 RMS(|r_hit - mu_pred|)",
    )
    ax.plot(
        het_data["rleak_centers"],
        het_data["pred_sig_r_rleak"],
        "s-",
        color="#2ca02c",
        lw=1.8,
        label="M1b Predicted Spatial Std",
    )
    ax.set_xlabel("Downstream Leakage Gauge R_leak = ln((1+q_V1)/(1+q_V2))")
    ax.set_ylabel("Transverse Spatial Dispersion [mm]")
    ax.set_title("Depth-Driven Heteroscedasticity (Upstream vs Downstream Vertex)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.errorbar(
        het_data["aq_centers"],
        het_data["true_dx_aq"],
        yerr=het_data["true_dx_aq_err"],
        fmt="ko-",
        lw=1.6,
        label="True Geant4 <x_hit - x_D2>",
    )
    ax.plot(
        het_data["aq_centers"],
        het_data["pred_dx_aq"],
        "D-",
        color="#1f77b4",
        lw=1.8,
        label="M1b Predicted <mu_x - x_D2>",
    )
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.set_xlabel("Opposite-Edge WLS Charge Asymmetry A_Q = ln((q0+0.05)/(q1+0.05))")
    ax.set_ylabel("Horizontal Displacement Relative to D2 [mm]")
    ax.set_title("Charge-Based Horizontal X-Meter Response (2-Hit)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out_dir / "fig03_spatial_heteroscedasticity_rleak_aq.png")
    plt.close(fig)

    # Fig 04: In-Situ Unblinded Real-Data X-Tomography & z10 Pull
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    ax = axes[0]
    for label, col, mk in (
        ("R_leak_T1_low", "#1f77b4", "o"),
        ("R_leak_T2_mid", "#2ca02c", "s"),
        ("R_leak_T3_high", "#d62728", "^"),
    ):
        prof = tomo_plot_data["profiles"].get(label)
        if prof is not None and len(prof["x"]) > 0:
            ax.errorbar(prof["x"], prof["y"], yerr=prof["yerr"], fmt=f"{mk}-", color=col, lw=1.5, label=label)
    ax.plot([-1.0, 1.0], [-1.0, 1.0], "k--", lw=1.1, label="Ideal slope = 1")
    ax.set_xlabel("Model Prior Predicted T_hat_1 - T_hat_0 [ns]")
    ax.set_ylabel("Observed Unblinded Data d10 = t_tw1 - t_tw0 [ns]")
    ax.set_title("Unblinded Real-Data X-Tomography (CR-Geom + CR-LowPz, region != 1)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")

    ax = axes[1]
    z_bins = np.linspace(-5.0, 5.0, 41)
    z_m0b = tomo_plot_data["z10_m0b"]
    z_m1b = tomo_plot_data["z10_m1b"]
    w_tomo = tomo_plot_data["w_tomo"]
    m_z0 = np.isfinite(z_m0b) & np.isfinite(w_tomo) & (w_tomo > 0.0)
    m_z1 = np.isfinite(z_m1b) & np.isfinite(w_tomo) & (w_tomo > 0.0)
    if np.any(m_z0):
        ax.hist(
            np.clip(z_m0b[m_z0], -5.0, 5.0),
            bins=z_bins,
            weights=w_tomo[m_z0],
            density=True,
            histtype="step",
            lw=1.7,
            color="#7f7f7f",
            label=f"M0b (RMS={tomo_plot_data['rms_z10_m0b']:.3f})",
        )
    if np.any(m_z1):
        ax.hist(
            np.clip(z_m1b[m_z1], -5.0, 5.0),
            bins=z_bins,
            weights=w_tomo[m_z1],
            density=True,
            histtype="step",
            lw=1.9,
            color="#2ca02c",
            label=f"M1b Prior (RMS={tomo_plot_data['rms_z10_m1b']:.3f})",
        )
    zg = np.linspace(-5.0, 5.0, 200)
    ax.plot(zg, np.exp(-0.5 * zg * zg) / math.sqrt(2.0 * math.pi), "k--", lw=1.1, label="Unit Normal N(0,1)")
    ax.set_xlabel("Standardized Pull z10 = (d10_obs - h_bar_prior) / sigma_10_tot")
    ax.set_ylabel("Density")
    ax.set_title("Real-Data Delayed 2-Hit Inter-Layer Pull Calibration")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out_dir / "fig04_d10_kalman_tomography_data.png")
    plt.close(fig)

    # Fig 05: Prompt-Safe Occam-Penalized Neyman-Pearson ROC
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    for name, col, ls in (
        ("M0a_dchi2_det", "#7f7f7f", "--"),
        ("M0b_dchi2_E2", "#1f77b4", "-."),
        ("M1b_dchi2_back", "#ff7f0e", "-"),
        ("M1b_dchi2_NP_Occam", "#2ca02c", "-"),
    ):
        curve = roc_plot_data["curves"].get(name)
        if curve is not None:
            ax.plot(curve["fpr"], curve["tpr"], color=col, ls=ls, lw=1.9, label=f"{name} (eff@ref={curve['tpr_at_ref']:.4f})")
    ax.axvline(roc_plot_data["ref_fpr"], color="k", ls=":", lw=1.1, label="Ref CR-LowPz prompt tail rate")
    ax.set_xscale("log")
    ax.set_xlabel("Unblinded Data CR-LowPz Prompt-Muon False-Positive Rate")
    ax.set_ylabel("Forward-Folded GENIE 2-Hit Delayed Backscatter Efficiency")
    ax.set_title("Iso-Background ROC (Prompt Null H0 Locked at T_cell)")
    ax.set_ylim(0.5, 1.005)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    labels = ["M0a (Prompt A)", "M0b (Dual F+E2)", "M1a (4D-G + NP)", "M1b (4D-MDN + NP)"]
    deltas = [
        roc_plot_data["prompt_broadening_ps"].get(k, 0.0)
        for k in ("M0a", "M0b", "M1a", "M1b")
    ]
    ax.bar(np.arange(len(labels)), deltas, color=["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Data CR-LowPz Prompt Core Broadening [ps]")
    ax.set_title("Strict Zero Prompt Broadening Audit (0.000 ps)")
    ax.set_ylim(-5.0, 5.0)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_dir / "fig05_prompt_occam_roc.png")
    plt.close(fig)

    # Fig 06: 2024 -> 2025 Period Transfer Stress Test
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    t_keys = [k for k in ("M0a", "M0b", "M1b_nontime_prior", "M1b_nontime_post", "M2a_prior", "M2a_post") if k in transfer_metrics]
    x_pos = np.arange(len(t_keys))
    w = 0.35
    r_c = [transfer_metrics[k].get("core_rmse_dtcomb_ps", transfer_metrics[k]["rmse_dtcomb_ps"]) for k in t_keys]
    r_10 = [transfer_metrics[k].get("core_rmse_dt10_ps", transfer_metrics[k]["rmse_dt10_ps"]) for k in t_keys]
    ax.bar(x_pos - w / 2, r_c, width=w, label="2025 Core RMSE(dt_comb) [ps]", color="#1f77b4")
    ax.bar(x_pos + w / 2, r_10, width=w, label="2025 Core RMSE(dt10) [ps]", color="#d62728")
    for i, (vc, v10) in enumerate(zip(r_c, r_10)):
        if math.isfinite(vc):
            ax.text(i - w / 2, vc + 3.0, f"{vc:.0f}", ha="center", fontsize=8)
        if math.isfinite(v10):
            ax.text(i + w / 2, v10 + 3.0, f"{v10:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(t_keys, rotation=18)
    ax.set_ylabel("Held-Out 2025 Period RMSE [ps]")
    ax.set_title("2024 -> 2025 Period-Transfer Stress Test (Horizontal Slope Jump +42.5/+26.1 ps/10cm)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(out_dir / "fig06_period2024_to_2025_transfer.png")
    plt.close(fig)


# ── Main End-to-End WP1 Pipeline ──


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 224 WP1: Event-by-Event Conditional 4D Spatial TOF + Mirror-WLS Kalman Update."
    )
    parser.add_argument("--bs-hits-root", default=str(DEFAULT_BS_HITS))
    parser.add_argument("--tier1-genie", default=str(DEFAULT_TIER1_GENIE))
    parser.add_argument("--tier1-data", default=str(DEFAULT_TIER1_DATA))
    parser.add_argument("--tier1-fluka", default=str(DEFAULT_TIER1_FLUKA))
    parser.add_argument("--tof-maps", default=str(DEFAULT_TOF_MAPS))
    parser.add_argument("--mc-calib", default=str(DEFAULT_MC_CALIB))
    parser.add_argument("--bundle-out", default=str(DEFAULT_BUNDLE_OUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--xgb-rounds", type=int, default=120)
    parser.add_argument("--min-match-rate", type=float, default=0.999)
    args = parser.parse_args()

    t0_wall = time.monotonic()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_out = Path(args.bundle_out).expanduser()
    bundle_out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[WP1] Starting Stage 224 WP1 on device={device} ({gpu_name}), OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")

    # 1. Load 2D TOF surfaces & verify < 1e-12 parity with bs_hits_xy_extractor.cxx:291-328
    tbar_tensor, _, cov_bank = load_tof_bank_and_cov(Path(args.tof_maps), Path(args.mc_calib))
    surface_parity = verify_tof_surface_parity(tbar_tensor)
    print(
        f"[WP1] VetoNuTofSurface parity VERIFIED: max_diff_np={surface_parity['max_abs_diff_numpy_ns']:.3e} ns, "
        f"max_diff_torch={surface_parity['max_abs_diff_torch_fp64_ns']:.3e} ns (< 1e-12)"
    )

    # 2. Exact inner join of 55-run HITS + Vault V7 GENIE on (run, eventID)
    ev, join_info = exact_inner_join_hits_and_vault(
        Path(args.bs_hits_root).expanduser(),
        Path(args.tier1_genie).expanduser(),
        min_match_rate=args.min_match_rate,
    )
    print(
        f"[WP1] Joined HITS + Vault V7 GENIE: {join_info['n_joined_rows']:,}/{join_info['n_bs_rows']:,} "
        f"({100.0 * join_info['join_rate']:.4f}%), 0 duplicate keys, HITS vtx match={100.0 * join_info['hits_vtx_match_rate']:.4f}%"
    )

    # 3. Build active masks, targets & Trap S224-1 forward-folded kinematics
    X_nontime, a0_raw, a1_raw = build_nontime_features(ev)
    trk_xy = X_nontime[:, 0:2]
    pids = ev["period_id"].astype(np.int64)
    runs = ev["run"].astype(np.int64)

    vtx_ok = ev["hits_vtx_match"].astype(bool)
    down_ok = ev["down_ok"].astype(bool)
    vn_val = ev["vn_valid"].astype(bool)
    nhits = ev["g4_nhits"]
    wf_pk = ev["g4_dt2d_wf_peak_per"].astype(np.float64)
    g4_x = ev["g4_x_qw"].astype(np.float64)
    g4_y = ev["g4_y_qw"].astype(np.float64)
    dt_mc = ev["vn_dt_mc"].astype(np.float64)

    # Active & HITS-valid per layer (continuous q_mip >= 0.12, zero Zone-A/B cliff!)
    ok0 = (
        vtx_ok
        & down_ok
        & a0_raw
        & vn_val[:, 0]
        & (nhits[:, 0] > 0)
        & np.isfinite(g4_x[:, 0])
        & np.isfinite(g4_y[:, 0])
        & np.isfinite(wf_pk[:, 0])
        & np.isfinite(dt_mc[:, 0])
    )
    ok1 = (
        vtx_ok
        & down_ok
        & a1_raw
        & vn_val[:, 1]
        & (nhits[:, 1] > 0)
        & np.isfinite(g4_x[:, 1])
        & np.isfinite(g4_y[:, 1])
        & np.isfinite(wf_pk[:, 1])
        & np.isfinite(dt_mc[:, 1])
    )
    # Delayed backscatter selection for training/evaluating backscatter spatial density (dt_mc > 1.5 ns)
    m0_del = ok0 & (dt_mc[:, 0] > 1.5)
    m1_del = ok1 & (dt_mc[:, 1] > 1.5)
    m_any = m0_del | m1_del

    # Restrict working training/evaluation dataset to valid delayed backscatter rows (2H + 1H_VN0 + 1H_VN1)
    idx_use = np.flatnonzero(m_any)
    X_nt = X_nontime[idx_use]
    trk_u = trk_xy[idx_use]
    pid_u = pids[idx_use]
    run_u = runs[idx_use]
    m0_u = m0_del[idx_use]
    m1_u = m1_del[idx_use]
    m2h_u = m0_u & m1_u
    m1h0_u = m0_u & (~m1_u)
    m1h1_u = (~m0_u) & m1_u

    r_true_u = np.column_stack(
        [
            np.clip(np.where(m0_u, g4_x[idx_use, 0], R_W_CENTER[0]), OMEGA_VN_XMIN, OMEGA_VN_XMAX),
            np.clip(np.where(m0_u, g4_y[idx_use, 0], R_W_CENTER[1]), OMEGA_VN_YMIN, OMEGA_VN_YMAX),
            np.clip(np.where(m1_u, g4_x[idx_use, 1], R_W_CENTER[0]), OMEGA_VN_XMIN, OMEGA_VN_XMAX),
            np.clip(np.where(m1_u, g4_y[idx_use, 1], R_W_CENTER[1]), OMEGA_VN_YMIN, OMEGA_VN_YMAX),
        ]
    )
    t_true_u = np.column_stack(
        [
            np.where(m0_u, wf_pk[idx_use, 0], 0.0),
            np.where(m1_u, wf_pk[idx_use, 1], 0.0),
        ]
    )

    # Trap S224-1 exact forward-folding on 55 HITS runs
    dt0_mc_u = dt_mc[idx_use, 0]
    dt1_mc_u = dt_mc[idx_use, 1]
    dt0_fold_no2d = dt0_mc_u + t_true_u[:, 0]
    dt1_fold_no2d = dt1_mc_u + t_true_u[:, 1]
    t_tw0_mc = ev["t_tw0_no2d"][idx_use].astype(np.float64)
    t_tw1_mc = ev["t_tw1_no2d"][idx_use].astype(np.float64)
    d10_fold = np.where(
        np.isfinite(t_tw0_mc) & np.isfinite(t_tw1_mc),
        (t_tw1_mc - t_tw0_mc) + (t_true_u[:, 1] - t_true_u[:, 0]),
        dt1_fold_no2d - dt0_fold_no2d,
    )

    # Prompt cell-frame forward-folded dt for H0 null comparison
    t_cell0_u = eval_legacy_cell_bank_np(tbar_tensor, pid_u, trk_u[:, 0], trk_u[:, 1], 0)
    t_cell1_u = eval_legacy_cell_bank_np(tbar_tensor, pid_u, trk_u[:, 0], trk_u[:, 1], 1)
    dt0_prompt_fold = dt0_fold_no2d - t_cell0_u
    dt1_prompt_fold = dt1_fold_no2d - t_cell1_u

    # Causal delay feature phi_causal (identically 0 for dt_raw <= 3.0 ns)
    phi_causal_u, dt_raw_avg_u = compute_phi_causal(dt0_fold_no2d, dt1_fold_no2d, m0_u, m1_u, pid_u, tbar_tensor)
    X_causal = np.column_stack([X_nt, phi_causal_u])

    # Detector covariance C_det on MC (f_dig1_down = 1.0)
    c00_det_u, c11_det_u, c01_det_u = compute_detector_cov_2x2(
        ev["sig_dt0"][idx_use],
        ev["sig_dt1"][idx_use],
        ev["sig_t0_down"][idx_use],
        pid_u,
        cov_bank,
        f_dig1_down=1.0,
    )

    # Strictly run-grouped 5-fold CV
    ev_fold = assign_run_grouped_folds(run_u, pid_u, n_splits=5)
    n_u = idx_use.size
    print(
        f"[WP1] Delayed backscatter sample: N={n_u:,} (2H={int(np.sum(m2h_u)):,}, "
        f"1H_VN0={int(np.sum(m1h0_u)):,}, 1H_VN1={int(np.sum(m1h1_u)):,}) across {len(np.unique(run_u))} runs."
    )

    # Estimate 2-regime {coincident, asynchronous} d10 observation parameters strictly OOF on training folds!
    dt10_mc_raw = dt1_mc_u - dt0_mc_u

    def _fit_d10_regime_params(mask: np.ndarray) -> tuple[float, float, float]:
        mv = mask & m2h_u & np.isfinite(dt10_mc_raw)
        if int(np.sum(mv)) < 100:
            return SIGMA_SYNC_INTER_NS, 0.55, 15.0
        vals = dt10_mc_raw[mv]
        is_async = np.abs(vals) > 3.0
        p_as = float(np.clip(np.mean(is_async), 0.05, 0.90))
        if int(np.sum(is_async)) >= 50:
            a_vals = vals[is_async]
            q16, q84 = np.percentile(a_vals, [15.865525, 84.134475])
            sig_as = float(np.clip(0.5 * (q84 - q16), 6.0, 35.0))
        else:
            sig_as = 15.0
        return SIGMA_SYNC_INTER_NS, p_as, sig_as

    sigma_sync_full, p_async_full, sigma_async_full = _fit_d10_regime_params(np.ones(n_u, dtype=bool))
    print(
        f"[WP1] 2-regime d10 model: sigma_sync_inter={sigma_sync_full * 1e3:.1f} ps, "
        f"p_async={p_async_full:.3f}, sigma_async={sigma_async_full:.2f} ns"
    )

    # ── 4. Baselines M0a (Point A) & M0b (Stage 223 F+E2) ──
    t_m0a = np.column_stack(
        [
            eval_omega_bank_np(tbar_tensor, pid_u, trk_u[:, 0], trk_u[:, 1], 0),
            eval_omega_bank_np(tbar_tensor, pid_u, trk_u[:, 0], trk_u[:, 1], 1),
        ]
    )
    x_d2 = (1.0 - D2_ALPHA_X) * trk_u[:, 0] + D2_ALPHA_X * R_W_CENTER[0]
    y_d2 = (1.0 - D2_ALPHA_Y) * trk_u[:, 1] + D2_ALPHA_Y * R_W_CENTER[1]
    t_m0b = np.column_stack(
        [
            eval_omega_bank_np(tbar_tensor, pid_u, x_d2, y_d2, 0),
            eval_omega_bank_np(tbar_tensor, pid_u, x_d2, y_d2, 1),
        ]
    )

    # Fit OOF homoscedastic 2x2 spatial covariances for M0a and M0b (filtering 0.22% >2ns peak-flips for clean Gaussian core)
    m_core_0 = m0_u & (np.abs(t_true_u[:, 0]) < 2.0)
    m_core_1 = m1_u & (np.abs(t_true_u[:, 1]) < 2.0)
    m_core_2h = m2h_u & (np.abs(t_true_u[:, 0]) < 2.0) & (np.abs(t_true_u[:, 1]) < 2.0)
    cov_m0a_oof = np.zeros((n_u, 1, 2, 2), dtype=np.float64)
    cov_m0b_oof = np.zeros((n_u, 1, 2, 2), dtype=np.float64)
    for f in range(5):
        tr2 = (ev_fold != f) & m_core_2h
        te = ev_fold == f
        ca = np.cov((t_true_u[tr2] - t_m0a[tr2]).T, ddof=1)
        cb = np.cov((t_true_u[tr2] - t_m0b[tr2]).T, ddof=1)
        cov_m0a_oof[te, 0] = ca
        cov_m0b_oof[te, 0] = cb
    cov_m0b_full = np.cov((t_true_u[m_core_2h] - t_m0b[m_core_2h]).T, ddof=1)

    # OOF storage containers for learned models
    oof_store: dict[str, dict[str, np.ndarray]] = {
        "M0a": {"log_pi": np.zeros((n_u, 1)), "tau_prior": t_m0a[:, None, :], "cov_prior": cov_m0a_oof},
        "M0b": {"log_pi": np.zeros((n_u, 1)), "tau_prior": t_m0b[:, None, :], "cov_prior": cov_m0b_oof},
        "M1a": {"log_pi": np.zeros((n_u, 1)), "tau_prior": np.zeros((n_u, 1, 2)), "cov_prior": np.zeros((n_u, 1, 2, 2))},
        "M1b_nontime": {
            "log_pi": np.zeros((n_u, 4)),
            "tau_prior": np.zeros((n_u, 4, 2)),
            "cov_prior": np.zeros((n_u, 4, 2, 2)),
            "mu_4d": np.zeros((n_u, 4, 4)),
            "L_4d": np.zeros((n_u, 4, 4, 4)),
        },
        "M1b_causal": {
            "log_pi": np.zeros((n_u, 4)),
            "tau_prior": np.zeros((n_u, 4, 2)),
            "cov_prior": np.zeros((n_u, 4, 2, 2)),
        },
        "M2a": {
            "log_pi": np.zeros((n_u, 4)),
            "tau_prior": np.zeros((n_u, 4, 2)),
            "cov_prior": np.zeros((n_u, 4, 2, 2)),
        },
        "M2b": {
            "log_pi": np.zeros((n_u, 1)),
            "tau_prior": np.zeros((n_u, 1, 2)),
            "cov_prior": np.zeros((n_u, 1, 2, 2)),
        },
    }
    oof_sig_sync = np.full(n_u, SIGMA_SYNC_INTER_NS, dtype=np.float64)
    oof_p_async = np.full(n_u, 0.55, dtype=np.float64)
    oof_sig_async = np.full(n_u, 15.0, dtype=np.float64)

    # ── 5. 5-Fold Strictly Run-Grouped CV Across M1a, M1b_nontime, M1b_causal, M2a, M2b ──
    # Strictly zero early-stopping leakage: outer test fold `te` is NEVER passed as validation;
    # internal run-disjoint fold `va_in = (fold + 1) % 5` selects checkpoints while `tr_in` fits weights & scalers.
    cv_best_epochs_nt: list[int] = []
    cv_best_epochs_ca: list[int] = []
    for fold in range(5):
        t_f0 = time.monotonic()
        te = ev_fold == fold
        va_in = ev_fold == ((fold + 1) % 5)
        tr_in = (ev_fold != fold) & (~va_in)
        ss_f, pa_f, sa_f = _fit_d10_regime_params(tr_in)
        oof_sig_sync[te] = ss_f
        oof_p_async[te] = pa_f
        oof_sig_async[te] = sa_f

        sc_nt = FeatureScaler().fit(X_nt, tr_in)
        X_tr_nt = sc_nt.transform(X_nt[tr_in])
        X_va_nt = sc_nt.transform(X_nt[va_in])
        X_te_nt = sc_nt.transform(X_nt[te])

        sc_ca = FeatureScaler().fit(X_causal, tr_in)
        X_tr_ca = sc_ca.transform(X_causal[tr_in])
        X_va_ca = sc_ca.transform(X_causal[va_in])
        X_te_ca = sc_ca.transform(X_causal[te])
        causal_mean_f = float(sc_ca.mean[-1]) if sc_ca.mean is not None else 0.0
        causal_std_f = float(sc_ca.std[-1]) if sc_ca.std is not None else 1.0

        # M1a (M=1, nontime)
        m1a, _ = _train_4d_mdn(
            X_tr_nt, trk_u[tr_in], pid_u[tr_in], r_true_u[tr_in], t_true_u[tr_in],
            m2h_u[tr_in], m1h0_u[tr_in], m1h1_u[tr_in],
            X_va_nt, trk_u[va_in], pid_u[va_in], r_true_u[va_in], t_true_u[va_in],
            m2h_u[va_in], m1h0_u[va_in], m1h1_u[va_in],
            tbar_tensor, n_components=1, device=device, is_causal=False, epochs=args.epochs, seed=RNG_SEED + fold,
        )
        o1a = _infer_4d_mdn(m1a, X_te_nt, trk_u[te], pid_u[te], tbar_tensor, device)
        for k in ("log_pi", "tau_prior", "cov_prior"):
            oof_store["M1a"][k][te] = o1a[k]

        # M1b_nontime (M=4, nontime)
        m1b_nt, m1b_nt_info = _train_4d_mdn(
            X_tr_nt, trk_u[tr_in], pid_u[tr_in], r_true_u[tr_in], t_true_u[tr_in],
            m2h_u[tr_in], m1h0_u[tr_in], m1h1_u[tr_in],
            X_va_nt, trk_u[va_in], pid_u[va_in], r_true_u[va_in], t_true_u[va_in],
            m2h_u[va_in], m1h0_u[va_in], m1h1_u[va_in],
            tbar_tensor, n_components=4, device=device, is_causal=False, epochs=args.epochs, seed=RNG_SEED + 10 + fold,
        )
        cv_best_epochs_nt.append(int(m1b_nt_info["best_epoch"]))
        o1b_nt = _infer_4d_mdn(m1b_nt, X_te_nt, trk_u[te], pid_u[te], tbar_tensor, device, return_spatial=True)
        for k in ("log_pi", "tau_prior", "cov_prior", "mu_4d", "L_4d"):
            oof_store["M1b_nontime"][k][te] = o1b_nt[k]

        # M1b_causal (M=4, causal ramp + autograd Lipschitz penalty)
        m1b_ca, m1b_ca_info = _train_4d_mdn(
            X_tr_ca, trk_u[tr_in], pid_u[tr_in], r_true_u[tr_in], t_true_u[tr_in],
            m2h_u[tr_in], m1h0_u[tr_in], m1h1_u[tr_in],
            X_va_ca, trk_u[va_in], pid_u[va_in], r_true_u[va_in], t_true_u[va_in],
            m2h_u[va_in], m1h0_u[va_in], m1h1_u[va_in],
            tbar_tensor, n_components=4, device=device, is_causal=True,
            causal_col_mean=causal_mean_f, causal_col_std=causal_std_f,
            epochs=args.epochs, seed=RNG_SEED + 20 + fold,
        )
        cv_best_epochs_ca.append(int(m1b_ca_info["best_epoch"]))
        o1b_ca = _infer_4d_mdn(m1b_ca, X_te_ca, trk_u[te], pid_u[te], tbar_tensor, device)
        for k in ("log_pi", "tau_prior", "cov_prior"):
            oof_store["M1b_causal"][k][te] = o1b_ca[k]

        # M2a (Direct-TOF 2D MDN M=4, nontime)
        m2a, _ = _train_direct_2d_mdn(
            X_tr_nt, t_true_u[tr_in], m2h_u[tr_in], m1h0_u[tr_in], m1h1_u[tr_in],
            X_va_nt, t_true_u[va_in], m2h_u[va_in], m1h0_u[va_in], m1h1_u[va_in],
            n_components=4, device=device, epochs=args.epochs, seed=RNG_SEED + 30 + fold,
        )
        o2a = _infer_direct_2d_mdn(m2a, X_te_nt, device)
        for k in ("log_pi", "tau_prior", "cov_prior"):
            oof_store["M2a"][k][te] = o2a[k]

        # M2b (CUDA Distributional XGBoost, nontime; fixed rounds, zero early-stopping on te)
        tr_all = ev_fold != fold
        _, raw_xgb_va = train_xgb_2d_dist(
            X_nt[tr_all], t_true_u[tr_all], m0_u[tr_all], m1_u[tr_all],
            X_nt[te], t_true_u[te], m0_u[te], m1_u[te],
            device=str(device), num_boost_round=args.xgb_rounds,
        )
        lp_x, tau_x, cov_x = decode_xgb_2d_params(raw_xgb_va)
        oof_store["M2b"]["log_pi"][te] = lp_x
        oof_store["M2b"]["tau_prior"][te] = tau_x
        oof_store["M2b"]["cov_prior"][te] = cov_x

        print(f"[WP1] Completed CV fold {fold + 1}/5 in {time.monotonic() - t_f0:.1f} s", flush=True)

    # ── 6. Compute OOF Kalman Posteriors, Full Metrics, Calibration & Strata ──
    model_metrics: dict[str, dict[str, float]] = {}
    kalman_oof: dict[str, dict[str, np.ndarray]] = {}
    stats_oof: dict[str, dict[str, np.ndarray]] = {}
    pit_store: dict[str, np.ndarray] = {}
    cov_curves: dict[str, dict[str, list[float]]] = {}

    eval_specs: list[tuple[str, str, bool]] = [
        ("M0a", "M0a", False),
        ("M0b", "M0b", False),
        ("M1a_prior", "M1a", False),
        ("M1a_post", "M1a", True),
        ("M1b_nontime_prior", "M1b_nontime", False),
        ("M1b_nontime_post", "M1b_nontime", True),
        ("M1b_causal_prior", "M1b_causal", False),
        ("M1b_causal_post", "M1b_causal", True),
        ("M2a_prior", "M2a", False),
        ("M2a_post", "M2a", True),
        ("M2b_prior", "M2b", False),
        ("M2b_post", "M2b", True),
    ]

    for base_key in ("M0a", "M0b", "M1a", "M1b_nontime", "M1b_causal", "M2a", "M2b"):
        st = oof_store[base_key]
        ko = analytical_kalman_d10_update(
            st["log_pi"],
            st["tau_prior"],
            st["cov_prior"],
            d10_fold,
            c00_det_u,
            c11_det_u,
            c01_det_u,
            m0_u,
            m1_u,
            sigma_sync_inter_ns=oof_sig_sync,
            p_async=oof_p_async,
            sigma_async_ns=oof_sig_async,
        )
        kalman_oof[base_key] = ko
        stats_oof[base_key] = compute_gls_and_occam_np_stats(
            dt0_fold_no2d,
            dt1_fold_no2d,
            dt0_prompt_fold,
            dt1_prompt_fold,
            ko,
            c00_det_u,
            c11_det_u,
            c01_det_u,
            m0_u,
            m1_u,
        )

    for label, base_key, use_post in eval_specs:
        ko = kalman_oof[base_key]
        if use_post:
            pi_e, tau_e, cov_e = ko["pi_post"], ko["tau_post_m"], ko["cov_post_m"]
        else:
            pi_e, tau_e, cov_e = ko["pi_prior"], oof_store[base_key]["tau_prior"], oof_store[base_key]["cov_prior"]
        met = evaluate_probabilistic_metrics(
            t_true_u, pi_e, tau_e, cov_e, m0_u, m1_u, m2h_u, d10_obs=d10_fold, sig_eff_10_sq=ko["sig_eff_10_sq"]
        )
        # Also record physical single-pulse core (|t_true| < 2.0 ns, 99.78% of events) metrics alongside full sample
        met_core = evaluate_probabilistic_metrics(
            t_true_u, pi_e, tau_e, cov_e, m_core_0, m_core_1, m_core_2h, d10_obs=d10_fold, sig_eff_10_sq=ko["sig_eff_10_sq"]
        )
        met["core_rmse_dt0_ps"] = met_core["rmse_dt0_ps"]
        met["core_rmse_dt1_ps"] = met_core["rmse_dt1_ps"]
        met["core_rmse_dtcomb_ps"] = met_core["rmse_dtcomb_ps"]
        met["core_rmse_dt10_ps"] = met_core["rmse_dt10_ps"]
        met["core_crps_avg_ps"] = met_core["crps_avg_ps"]
        model_metrics[label] = met
        if label in ("M0b", "M1a_prior", "M1b_nontime_prior", "M1b_nontime_post", "M2b_prior"):
            u0 = gmm_1d_pit(t_true_u[m0_u, 0], pi_e[m0_u], tau_e[m0_u, :, 0], cov_e[m0_u, :, 0, 0])
            u1 = gmm_1d_pit(t_true_u[m1_u, 1], pi_e[m1_u], tau_e[m1_u, :, 1], cov_e[m1_u, :, 1, 1])
            pit_store[label] = np.concatenate([u0, u1])
            cov_curves[label] = {
                "1d": [met["cov50_1d"], met["cov68_1d"], met["cov90_1d"], met["cov95_1d"]],
                "2d": [met["cov50_2d"], met["cov68_2d"], met["cov90_2d"], met["cov95_2d"]],
            }

    # ── 7. 2024 -> 2025 Period-Transfer Stress Test (Physics-Guided M1b vs Direct-TOF M2a) ──
    # Note: Under MatchedGeometryOnly, all 55 GENIE HITS runs have period_id in {0..4} (no native 2025 HITS runs).
    # We split 2024 runs strictly run-disjointly into train (~65%), internal early-stopping val (~15%), and
    # held-out test (~20%), then re-project the held-out 2024 test runs onto period 5 (2025) VetoNuTofSurface
    # (+42.5 / +26.1 ps/10 cm horizontal slope jump!) so Physics-Guided M1b (pushed through T_Omega^{(2025)})
    # is tested head-to-head against Direct-TOF M2a (blind to the 2025 optical map shift)!
    m_2024 = np.isin(pid_u, [2, 3, 4])
    runs_24 = np.unique(run_u[m_2024])
    if runs_24.size < 5:
        m_2024 = np.ones(n_u, dtype=bool)
        runs_24 = np.unique(run_u)
    n_te_runs_24 = max(2, int(round(0.20 * runs_24.size)))
    te_runs_24 = runs_24[-n_te_runs_24:]
    rem_runs_24 = runs_24[:-n_te_runs_24]
    n_va_runs_24 = max(1, int(round(0.20 * rem_runs_24.size)))
    va_runs_24 = rem_runs_24[-n_va_runs_24:]
    tr_runs_24 = rem_runs_24[:-n_va_runs_24]

    m_2024_tr = m_2024 & np.isin(run_u, tr_runs_24)
    m_2024_va = m_2024 & np.isin(run_u, va_runs_24)
    m_2024_te = m_2024 & np.isin(run_u, te_runs_24)
    n_te_25 = int(np.sum(m_2024_te))
    print(
        f"[WP1] Running 2024 -> 2025 transfer stress test "
        f"(tr={int(np.sum(m_2024_tr)):,}, va={int(np.sum(m_2024_va)):,}, heldout_reproj2025={n_te_25:,})..."
    )

    sc_24 = FeatureScaler().fit(X_nt, m_2024_tr)
    X_24_tr = sc_24.transform(X_nt[m_2024_tr])
    X_24_va = sc_24.transform(X_nt[m_2024_va])
    X_25 = sc_24.transform(X_nt[m_2024_te])
    ss_24, pa_24, sa_24 = _fit_d10_regime_params(m_2024_tr)

    # Exact surface-difference re-projection of held-out 2024 Geant4 HITS truth onto Period 5 (2025)
    pid5_te = np.full(n_te_25, 5, dtype=np.int64)
    pid_orig_te = pid_u[m_2024_te]
    r_te = r_true_u[m_2024_te]
    dt_surf0_shift = eval_omega_bank_np(tbar_tensor, pid5_te, r_te[:, 0], r_te[:, 1], 0) - eval_omega_bank_np(
        tbar_tensor, pid_orig_te, r_te[:, 0], r_te[:, 1], 0
    )
    dt_surf1_shift = eval_omega_bank_np(tbar_tensor, pid5_te, r_te[:, 2], r_te[:, 3], 1) - eval_omega_bank_np(
        tbar_tensor, pid_orig_te, r_te[:, 2], r_te[:, 3], 1
    )
    t_true_25 = np.column_stack(
        [
            t_true_u[m_2024_te, 0] + dt_surf0_shift,
            t_true_u[m_2024_te, 1] + dt_surf1_shift,
        ]
    )
    d10_fold_25 = np.where(
        np.isfinite(t_tw0_mc[m_2024_te]) & np.isfinite(t_tw1_mc[m_2024_te]),
        (t_tw1_mc[m_2024_te] - t_tw0_mc[m_2024_te]) + (t_true_25[:, 1] - t_true_25[:, 0]),
        (dt1_mc_u[m_2024_te] + t_true_25[:, 1]) - (dt0_mc_u[m_2024_te] + t_true_25[:, 0]),
    )

    m1b_24, _ = _train_4d_mdn(
        X_24_tr, trk_u[m_2024_tr], pid_u[m_2024_tr], r_true_u[m_2024_tr], t_true_u[m_2024_tr],
        m2h_u[m_2024_tr], m1h0_u[m_2024_tr], m1h1_u[m_2024_tr],
        X_24_va, trk_u[m_2024_va], pid_u[m_2024_va], r_true_u[m_2024_va], t_true_u[m_2024_va],
        m2h_u[m_2024_va], m1h0_u[m_2024_va], m1h1_u[m_2024_va],
        tbar_tensor, n_components=4, device=device, is_causal=False, epochs=args.epochs, seed=RNG_SEED + 2024,
    )
    # Physics-guided M1b pushed through Period 5 (2025) VetoNuTofSurface!
    o1b_25 = _infer_4d_mdn(m1b_24, X_25, trk_u[m_2024_te], pid5_te, tbar_tensor, device)

    m2a_24, _ = _train_direct_2d_mdn(
        X_24_tr, t_true_u[m_2024_tr], m2h_u[m_2024_tr], m1h0_u[m_2024_tr], m1h1_u[m_2024_tr],
        X_24_va, t_true_u[m_2024_va], m2h_u[m_2024_va], m1h0_u[m_2024_va], m1h1_u[m_2024_va],
        n_components=4, device=device, epochs=args.epochs, seed=RNG_SEED + 2025,
    )
    # Direct-TOF M2a has no surface map -> predicts 2024 TOF directly on 2025 data
    o2a_25 = _infer_direct_2d_mdn(m2a_24, X_25, device)

    # M0a & M0b evaluated on Period 5 (2025) VetoNuTofSurface with 2024-trained spatial covariances
    trk_25 = trk_u[m_2024_te]
    t_m0a_25 = np.column_stack(
        [
            eval_omega_bank_np(tbar_tensor, pid5_te, trk_25[:, 0], trk_25[:, 1], 0),
            eval_omega_bank_np(tbar_tensor, pid5_te, trk_25[:, 0], trk_25[:, 1], 1),
        ]
    )
    x_d2_25 = (1.0 - D2_ALPHA_X) * trk_25[:, 0] + D2_ALPHA_X * R_W_CENTER[0]
    y_d2_25 = (1.0 - D2_ALPHA_Y) * trk_25[:, 1] + D2_ALPHA_Y * R_W_CENTER[1]
    t_m0b_25 = np.column_stack(
        [
            eval_omega_bank_np(tbar_tensor, pid5_te, x_d2_25, y_d2_25, 0),
            eval_omega_bank_np(tbar_tensor, pid5_te, x_d2_25, y_d2_25, 1),
        ]
    )
    ca_24 = np.cov((t_true_u[m_2024_tr & m_core_2h] - t_m0a[m_2024_tr & m_core_2h]).T, ddof=1)
    cb_24 = np.cov((t_true_u[m_2024_tr & m_core_2h] - t_m0b[m_2024_tr & m_core_2h]).T, ddof=1)

    transfer_metrics: dict[str, dict[str, float]] = {}
    for t_base, t_obj in (
        ("M0a", {"log_pi": np.zeros((n_te_25, 1)), "tau_prior": t_m0a_25[:, None, :], "cov_prior": np.broadcast_to(ca_24, (n_te_25, 1, 2, 2)).copy()}),
        ("M0b", {"log_pi": np.zeros((n_te_25, 1)), "tau_prior": t_m0b_25[:, None, :], "cov_prior": np.broadcast_to(cb_24, (n_te_25, 1, 2, 2)).copy()}),
        ("M1b_nontime", o1b_25),
        ("M2a", o2a_25),
    ):
        k25 = analytical_kalman_d10_update(
            t_obj["log_pi"], t_obj["tau_prior"], t_obj["cov_prior"], d10_fold_25,
            c00_det_u[m_2024_te], c11_det_u[m_2024_te], c01_det_u[m_2024_te],
            m0_u[m_2024_te], m1_u[m_2024_te],
            sigma_sync_inter_ns=ss_24, p_async=pa_24, sigma_async_ns=sa_24,
        )
        m0_25_c = m0_u[m_2024_te] & (np.abs(t_true_25[:, 0]) < 2.0)
        m1_25_c = m1_u[m_2024_te] & (np.abs(t_true_25[:, 1]) < 2.0)
        m2_25_c = m2h_u[m_2024_te] & (np.abs(t_true_25[:, 0]) < 2.0) & (np.abs(t_true_25[:, 1]) < 2.0)
        if t_base in ("M0a", "M0b"):
            tm_all = evaluate_probabilistic_metrics(
                t_true_25, k25["pi_prior"], t_obj["tau_prior"], t_obj["cov_prior"],
                m0_u[m_2024_te], m1_u[m_2024_te], m2h_u[m_2024_te],
                d10_obs=d10_fold_25, sig_eff_10_sq=k25["sig_eff_10_sq"],
            )
            tm_c = evaluate_probabilistic_metrics(
                t_true_25, k25["pi_prior"], t_obj["tau_prior"], t_obj["cov_prior"],
                m0_25_c, m1_25_c, m2_25_c,
                d10_obs=d10_fold_25, sig_eff_10_sq=k25["sig_eff_10_sq"],
            )
            for ck in ("rmse_dt0_ps", "rmse_dt1_ps", "rmse_dtcomb_ps", "rmse_dt10_ps", "crps_avg_ps"):
                tm_all[f"core_{ck}"] = tm_c[ck]
            transfer_metrics[t_base] = tm_all
        else:
            for suf, pi_e, tau_e, cov_e in (
                ("prior", k25["pi_prior"], t_obj["tau_prior"], t_obj["cov_prior"]),
                ("post", k25["pi_post"], k25["tau_post_m"], k25["cov_post_m"]),
            ):
                tm_all = evaluate_probabilistic_metrics(
                    t_true_25, pi_e, tau_e, cov_e,
                    m0_u[m_2024_te], m1_u[m_2024_te], m2h_u[m_2024_te],
                    d10_obs=d10_fold_25, sig_eff_10_sq=k25["sig_eff_10_sq"],
                )
                tm_c = evaluate_probabilistic_metrics(
                    t_true_25, pi_e, tau_e, cov_e,
                    m0_25_c, m1_25_c, m2_25_c,
                    d10_obs=d10_fold_25, sig_eff_10_sq=k25["sig_eff_10_sq"],
                )
                for ck in ("rmse_dt0_ps", "rmse_dt1_ps", "rmse_dtcomb_ps", "rmse_dt10_ps", "crps_avg_ps"):
                    tm_all[f"core_{ck}"] = tm_c[ck]
                transfer_metrics[f"{t_base}_{suf}"] = tm_all
    assert len(transfer_metrics) == 6, f"Expected 6 transfer models, got {list(transfer_metrics.keys())}"

    # ── 8. Train Full Production Bundle (M1b_nontime + M1b_causal) & Save Export Contract ──
    ep_prod_nt = max(8, int(round(float(np.median(cv_best_epochs_nt)))))
    ep_prod_ca = max(8, int(round(float(np.median(cv_best_epochs_ca)))))
    print(f"[WP1] Training full 55-run production bundle (M1b_nontime ep={ep_prod_nt}, M1b_causal ep={ep_prod_ca})...")
    sc_full_nt = FeatureScaler().fit(X_nt)
    X_full_nt_std = sc_full_nt.transform(X_nt)
    model_prod_nt, _ = _train_4d_mdn(
        X_full_nt_std, trk_u, pid_u, r_true_u, t_true_u, m2h_u, m1h0_u, m1h1_u,
        None, None, None, None, None, None, None, None,
        tbar_tensor, n_components=4, device=device, is_causal=False, epochs=ep_prod_nt, seed=RNG_SEED + 777,
    )

    sc_full_ca = FeatureScaler().fit(X_causal)
    X_full_ca_std = sc_full_ca.transform(X_causal)
    model_prod_ca, _ = _train_4d_mdn(
        X_full_ca_std, trk_u, pid_u, r_true_u, t_true_u, m2h_u, m1h0_u, m1h1_u,
        None, None, None, None, None, None, None, None,
        tbar_tensor, n_components=4, device=device, is_causal=True,
        causal_col_mean=float(sc_full_ca.mean[-1]) if sc_full_ca.mean is not None else 0.0,
        causal_col_std=float(sc_full_ca.std[-1]) if sc_full_ca.std is not None else 1.0,
        epochs=ep_prod_ca, seed=RNG_SEED + 888,
    )
    causal_lipschitz = verify_causal_lipschitz_bound(
        model_prod_ca, sc_full_ca, X_nt, trk_u, pid_u, tbar_tensor, device
    )
    print(
        f"[WP1] Causal Lipschitz check: max_prompt_shift(dt<=3ns)={causal_lipschitz['max_prompt_shift_dt_le_3ns_ns']:.3e} ns, "
        f"max |dT_hat/d(dt_raw)|={causal_lipschitz['max_abs_dThat_ddtraw']:.5f} (< 0.02: {causal_lipschitz['passes_lipschitz_lt_0p02']})"
    )
    if not causal_lipschitz["passes_lipschitz_lt_0p02"]:
        raise RuntimeError(f"Causal Lipschitz gate FAILED: {causal_lipschitz}")

    bundle_payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nontime_feature_names": NONTIME_FEATURE_NAMES,
        "causal_feature_names": CAUSAL_FEATURE_NAMES,
        "model_nontime_cfg": {"in_dim": len(NONTIME_FEATURE_NAMES), "n_components": 4, "hidden_dim": 128},
        "model_nontime_state": {k: v.detach().cpu() for k, v in model_prod_nt.state_dict().items()},
        "scaler_nontime": sc_full_nt.to_dict(),
        "model_causal_cfg": {"in_dim": len(CAUSAL_FEATURE_NAMES), "n_components": 4, "hidden_dim": 128},
        "model_causal_state": {k: v.detach().cpu() for k, v in model_prod_ca.state_dict().items()},
        "scaler_causal": sc_full_ca.to_dict(),
        "tbar_tensor": tbar_tensor,
        "cov_bank": cov_bank,
        "sigma_inter_plate_ns": sigma_sync_full,
        "sigma_sync_inter_ns": sigma_sync_full,
        "p_async_d10": p_async_full,
        "sigma_async_d10_ns": sigma_async_full,
        "m0b_sigma_spat_2x2_ns2": cov_m0b_full.tolist(),
        "d2_alpha_x": D2_ALPHA_X,
        "d2_alpha_y": D2_ALPHA_Y,
        "r_w_center_mm": list(R_W_CENTER),
    }
    torch.save(bundle_payload, str(bundle_out))
    print(f"[WP1] Saved WP3 export bundle -> {bundle_out} ({bundle_out.stat().st_size / 1e6:.2f} MB)")

    # ── 9. Stratified OOF Calibration Table ──
    dt_avg_u = np.where(m2h_u, 0.5 * (dt0_mc_u + dt1_mc_u), np.where(m0_u, dt0_mc_u, dt1_mc_u))
    edge_y_u = np.maximum(
        np.where(m0_u, np.abs(r_true_u[:, 1]), 0.0),
        np.where(m1_u, np.abs(r_true_u[:, 3]), 0.0),
    ) > 150.0
    strata_masks = [
        ("2H", m2h_u),
        ("2H_core_99p8", m_core_2h),
        ("2H_coinc_absd10_lt2", m_core_2h & (np.abs(dt10_mc_raw) < 2.0)),
        ("1H_VN0", m1h0_u),
        ("1H_VN1", m1h1_u),
        ("dt_1p5_6", (dt_avg_u > 1.5) & (dt_avg_u <= 6.0)),
        ("dt_6_18", (dt_avg_u > 6.0) & (dt_avg_u <= 18.0)),
        ("dt_18_95", (dt_avg_u > 18.0) & (dt_avg_u <= 95.0)),
        ("edge_absy_gt150", edge_y_u),
    ]
    strata_rows: list[list[Any]] = []
    strata_summary: dict[str, dict[str, Any]] = {}
    for s_name, s_mask in strata_masks:
        strata_summary[s_name] = {}
        for label, base_key, use_post in (
            ("M0a", "M0a", False),
            ("M0b", "M0b", False),
            ("M1a_prior", "M1a", False),
            ("M1a_post", "M1a", True),
            ("M1b_nontime_prior", "M1b_nontime", False),
            ("M1b_nontime_post", "M1b_nontime", True),
            ("M1b_causal_prior", "M1b_causal", False),
            ("M1b_causal_post", "M1b_causal", True),
            ("M2a_prior", "M2a", False),
            ("M2b_prior", "M2b", False),
        ):
            ko = kalman_oof[base_key]
            if use_post:
                pi_e, tau_e, cov_e = ko["pi_post"], ko["tau_post_m"], ko["cov_post_m"]
            else:
                pi_e, tau_e, cov_e = ko["pi_prior"], oof_store[base_key]["tau_prior"], oof_store[base_key]["cov_prior"]
            sm = evaluate_probabilistic_metrics(
                t_true_u, pi_e, tau_e, cov_e, m0_u & s_mask, m1_u & s_mask, m2h_u & s_mask,
                d10_obs=d10_fold, sig_eff_10_sq=ko["sig_eff_10_sq"],
            )
            strata_summary[s_name][label] = sm
            strata_rows.append(
                [
                    s_name,
                    label,
                    int(np.sum(s_mask)),
                    sm["rmse_dt0_ps"],
                    sm["rmse_dt1_ps"],
                    sm["rmse_dtcomb_ps"],
                    sm["rmse_dt10_ps"],
                    sm["nll_2d"],
                    sm["crps_avg_ps"],
                    sm["pit_ks_avg"],
                    sm["pit_cvm_avg"],
                    sm["cov50_1d"],
                    sm["cov68_1d"],
                    sm["cov90_1d"],
                    sm["cov95_1d"],
                    sm["cov68_2d"],
                    sm["cov90_2d"],
                ]
            )
    for t_label, tm in transfer_metrics.items():
        strata_rows.append(
            [
                "transfer_2024_to_2025",
                t_label,
                int(n_te_25),
                tm["rmse_dt0_ps"],
                tm["rmse_dt1_ps"],
                tm["rmse_dtcomb_ps"],
                tm["rmse_dt10_ps"],
                tm["nll_2d"],
                tm["crps_avg_ps"],
                tm["pit_ks_avg"],
                tm["pit_cvm_avg"],
                tm["cov50_1d"],
                tm["cov68_1d"],
                tm["cov90_1d"],
                tm["cov95_1d"],
                tm["cov68_2d"],
                tm["cov90_2d"],
            ]
        )

    # Physical heteroscedasticity diagnostics for Fig 03 (OOF M1b_nontime spatial prior!)
    rleak_u = X_nt[:, NONTIME_FEATURE_NAMES.index("R_leak")]
    aq_u = X_nt[:, NONTIME_FEATURE_NAMES.index("A_Q")]
    pi_1b = kalman_oof["M1b_nontime"]["pi_prior"]
    mu4_1b = oof_store["M1b_nontime"]["mu_4d"]
    L4_1b = oof_store["M1b_nontime"]["L_4d"]
    mu4_bar = np.einsum("nm,nmk->nk", pi_1b, mu4_1b)  # (N, 4)
    # Predicted RMS transverse spread on VN0 (sqrt(trace(Sigma_00)/2)) vs true conditional residual around mu4_bar
    cov4_w = np.einsum("nm,nmik,nmjk->nij", pi_1b, L4_1b, L4_1b)
    diff4 = mu4_1b - mu4_bar[:, None, :]
    cov4_b = np.einsum("nm,nmi,nmj->nij", pi_1b, diff4, diff4)
    cov4_tot = cov4_w + cov4_b
    pred_sig_r0 = np.sqrt(0.5 * (cov4_tot[:, 0, 0] + cov4_tot[:, 1, 1]))
    true_dr0 = np.hypot(r_true_u[:, 0] - mu4_bar[:, 0], r_true_u[:, 1] - mu4_bar[:, 1])

    rl_edges = np.quantile(rleak_u[m0_u], np.linspace(0.05, 0.95, 7))
    rl_c, tr_rl, tr_rl_e, pr_rl = [], [], [], []
    for ib in range(len(rl_edges) - 1):
        mb = m0_u & (rleak_u >= rl_edges[ib]) & (rleak_u < rl_edges[ib + 1])
        if int(np.sum(mb)) < 50:
            continue
        rl_c.append(float(np.mean(rleak_u[mb])))
        tr_rl.append(float(np.sqrt(0.5 * np.mean(true_dr0[mb] ** 2))))
        tr_rl_e.append(float(np.std(true_dr0[mb]) / math.sqrt(int(np.sum(mb)))))
        pr_rl.append(float(np.mean(pred_sig_r0[mb])))

    aq_edges = np.quantile(aq_u[m2h_u], np.linspace(0.05, 0.95, 7))
    aq_c, tr_dx, tr_dx_e, pr_dx = [], [], [], []
    true_dx0 = r_true_u[:, 0] - x_d2
    pred_dx0 = mu4_bar[:, 0] - x_d2
    for ib in range(len(aq_edges) - 1):
        mb = m2h_u & (aq_u >= aq_edges[ib]) & (aq_u < aq_edges[ib + 1])
        if int(np.sum(mb)) < 50:
            continue
        aq_c.append(float(np.mean(aq_u[mb])))
        tr_dx.append(float(np.mean(true_dx0[mb])))
        tr_dx_e.append(float(np.std(true_dx0[mb]) / math.sqrt(int(np.sum(mb)))))
        pr_dx.append(float(np.mean(pred_dx0[mb])))

    het_data = {
        "rleak_centers": rl_c,
        "true_sig_r_rleak": tr_rl,
        "true_sig_r_rleak_err": tr_rl_e,
        "pred_sig_r_rleak": pr_rl,
        "aq_centers": aq_c,
        "true_dx_aq": tr_dx,
        "true_dx_aq_err": tr_dx_e,
        "pred_dx_aq": pr_dx,
    }

    # ── 10. Real Unblinded Data & FLUKA V6 Verification (HARD blinding_leaked_data == 0!) ──
    data_cols = [
        "run",
        "eventID",
        "period_id",
        "region",
        "vault_weight",
        "flags",
        "flags_ext",
        "is_dead_vn_run",
        "dt0",
        "dt1",
        "sig_dt0",
        "sig_dt1",
        "t0_down",
        "sig_t0_down",
        "t_tw0_no2d",
        "t_tw1_no2d",
        "q0_raw",
        "q1_raw",
        "q0_red",
        "q1_red",
        "vn0_status",
        "vn1_status",
        "vn0_sat",
        "vn1_sat",
        "v10_q_raw",
        "v11_q_raw",
        "v20_q_raw",
        "v21_q_raw",
        "v20_q_fit",
        "v21_q_fit",
        "ps0_q_raw",
        "ps1_q_raw",
        "ps0_q_eff",
        "ps1_q_eff",
        "tim_q_match",
        "long_tracks",
        "lead_pz0_gev",
        "lead_q",
        "lead_chi2_ndf",
        "trk_x_vn",
        "trk_y_vn",
        "r_ift",
        "r_vn",
        "r_max",
        "theta_mrad",
    ]
    with uproot.open(Path(args.tier1_data).expanduser()) as df:
        d_ev = df["s223_events"].arrays(data_cols, library="np")
    with uproot.open(Path(args.tier1_fluka).expanduser()) as ff:
        f_ev = ff["s223_events"].arrays(data_cols, library="np")

    # HARD BLINDING ZERO-LEAK ASSERTION ON EVERY SINGLE DATA ROW (matches TimingBlindingGuard.h verbatim)
    d_down_val = np.isfinite(d_ev["t0_down"])
    d_vn0_val = (d_ev["flags"] & FLAG_VN0_VALID) != 0
    d_vn1_val = (d_ev["flags"] & FLAG_VN1_VALID) != 0
    d_act0_zb = (
        (~np.isfinite(d_ev["q0_raw"]))
        | (d_ev["q0_raw"] >= 30.0)
        | (~np.isfinite(d_ev["q0_red"]))
        | (d_ev["q0_red"] >= 30.0)
    )
    d_act1_zb = (
        (~np.isfinite(d_ev["q1_raw"]))
        | (d_ev["q1_raw"] >= 30.0)
        | (~np.isfinite(d_ev["q1_red"]))
        | (d_ev["q1_red"] >= 30.0)
    )
    d_leak = (
        (d_ev["region"] == REG_KIN_SR)
        & (d_act0_zb | d_act1_zb)
        & (
            (~d_down_val)
            | (d_act0_zb & ((~d_vn0_val) | (~np.isfinite(d_ev["dt0"])) | (d_ev["dt0"] > 1.5)))
            | (d_act1_zb & ((~d_vn1_val) | (~np.isfinite(d_ev["dt1"])) | (d_ev["dt1"] > 1.5)))
        )
    )
    blinding_leaked_data = int(np.sum(d_leak))
    if blinding_leaked_data != 0:
        raise RuntimeError(f"CRITICAL BLINDING VIOLATION: {blinding_leaked_data} Kin-SR Zone-B Data rows detected!")
    print(f"[WP1] Verified Tier-1 Data ({len(d_ev['run']):,} rows): blinding_leaked_data = 0")

    # Select unblinded control samples:
    # (a) X-tomography strictly region != 1 (CR-Geom {2,3} & CR-LowPz {8})
    # (b) Prompt ROC on CR-LowPz {8} & SR-Prompt (region==1 & is_prompt_sub & |dt0,1| <= 1.5)
    d_down_ok = (d_ev["flags"] & FLAG_DOWN_OK) != 0
    d_not_dead = ~d_ev["is_dead_vn_run"].astype(bool)
    d_both_val = d_down_ok & d_not_dead & d_vn0_val & d_vn1_val & np.isfinite(d_ev["dt0"]) & np.isfinite(d_ev["dt1"])

    d_cr_geom = (d_ev["region"] == REG_CR_GEOM_OUTER) | (d_ev["region"] == REG_CR_GEOM_HITHETA)
    d_cr_lowpz = d_ev["region"] == REG_CR_LOWPZ
    d_tomo_region = d_cr_geom | d_cr_lowpz
    # Hard defense-in-depth assertion: ZERO region == 1 in X-tomography!
    assert not np.any(d_tomo_region & (d_ev["region"] == REG_KIN_SR))

    d_tomo_del = (
        d_both_val
        & d_tomo_region
        & (d_ev["q0_raw"] >= 12.0)
        & (d_ev["q1_raw"] >= 12.0)
        & np.isfinite(d_ev["t_tw0_no2d"])
        & np.isfinite(d_ev["t_tw1_no2d"])
        & (d_ev["dt0"] > 2.5)
        & (d_ev["dt0"] < 18.0)
        & (d_ev["dt1"] > 2.5)
        & (d_ev["dt1"] < 18.0)
        & (np.abs(d_ev["dt1"] - d_ev["dt0"]) < 5.0)
    )
    d_sr_prompt = (
        d_both_val
        & (d_ev["region"] == REG_KIN_SR)
        & ((d_ev["flags_ext"] & EXT_IS_PROMPT_SUB) != 0)
        & (d_ev["q0_raw"] >= 30.0)
        & (d_ev["q1_raw"] >= 30.0)
        & (np.abs(d_ev["dt0"]) <= 1.5)
        & (np.abs(d_ev["dt1"]) <= 1.5)
    )
    d_lp_all = d_both_val & d_cr_lowpz & (d_ev["q0_raw"] >= 30.0) & (d_ev["q1_raw"] >= 30.0)

    # Run shared WP3 export contract `predict_cond_tof_batch` directly on unblinded Data subsets!
    # (This simultaneously verifies our WP3 inference API on real Data AND FLUKA!)
    d_eval_mask = d_tomo_del | d_lp_all | d_sr_prompt
    d_idx = np.flatnonzero(d_eval_mask)
    d_sub = {k: v[d_idx] for k, v in d_ev.items()}
    d_pred = predict_cond_tof_batch(bundle_out, d_sub, is_mc=False, is_genie=False, device=str(device))

    # Map sub-indices back
    m_sub_tomo = d_tomo_del[d_idx]
    m_sub_geom_del = (d_tomo_del & d_cr_geom)[d_idx]
    m_sub_lp_del = (d_tomo_del & d_cr_lowpz)[d_idx]
    m_sub_lp_all = d_lp_all[d_idx]
    m_sub_srp = d_sr_prompt[d_idx]

    # Extra check: ZERO region == 1 rows in tomography subset
    assert int(np.sum(d_sub["region"][m_sub_tomo] == REG_KIN_SR)) == 0

    # Also compute M0b baseline on Data tomography subset for z10 comparison
    d_X_nt, _, _ = build_nontime_features(d_sub)
    d_rleak = d_X_nt[:, NONTIME_FEATURE_NAMES.index("R_leak")]
    d_aq = d_X_nt[:, NONTIME_FEATURE_NAMES.index("A_Q")]
    d_pids = d_sub["period_id"].astype(np.int64)
    d_tx, d_ty = d_X_nt[:, 0], d_X_nt[:, 1]
    d_w = d_sub["vault_weight"].astype(np.float64)
    d_d10_obs = d_sub["t_tw1_no2d"].astype(np.float64) - d_sub["t_tw0_no2d"].astype(np.float64)
    d_h_prior_m1b = d_pred["t_hat_prior"][:, 1] - d_pred["t_hat_prior"][:, 0]

    d_xd2 = (1.0 - D2_ALPHA_X) * d_tx + D2_ALPHA_X * R_W_CENTER[0]
    d_yd2 = (1.0 - D2_ALPHA_Y) * d_ty + D2_ALPHA_Y * R_W_CENTER[1]
    d_t0_m0b = eval_omega_bank_np(tbar_tensor, d_pids, d_xd2, d_yd2, 0)
    d_t1_m0b = eval_omega_bank_np(tbar_tensor, d_pids, d_xd2, d_yd2, 1)
    d_h_prior_m0b = d_t1_m0b - d_t0_m0b

    d_c00_det, d_c11_det, d_c01_det = compute_detector_cov_2x2(
        d_sub["sig_dt0"], d_sub["sig_dt1"], d_sub["sig_t0_down"], d_pids, cov_bank, f_dig1_down=0.70
    )
    # Exact detector + spatial variance for z10 (matching C_bs_prior = C_det + Sigma_spat_prior, NO 2.6 ns inflation!)
    d_s10_det = np.maximum(d_c00_det + d_c11_det - 2.0 * d_c01_det, 1e-4)
    s_spat_10_m1b = (
        d_pred["sig_spat_prior"][:, 0] ** 2
        + d_pred["sig_spat_prior"][:, 1] ** 2
        - 2.0 * d_pred["rho_spat_prior"] * d_pred["sig_spat_prior"][:, 0] * d_pred["sig_spat_prior"][:, 1]
    )
    s_spat_10_m0b = float(cov_m0b_full[0, 0] + cov_m0b_full[1, 1] - 2.0 * cov_m0b_full[0, 1])

    z10_data_m1b = (d_d10_obs - d_h_prior_m1b) / np.sqrt(np.maximum(d_s10_det + s_spat_10_m1b, 1e-5))
    z10_data_m0b = (d_d10_obs - d_h_prior_m0b) / np.sqrt(np.maximum(d_s10_det + s_spat_10_m0b, 1e-5))

    # FLUKA V6 forward-folded control verification (Trap S224-1!)
    f_down_ok = (f_ev["flags"] & FLAG_DOWN_OK) != 0
    f_vn0_val = (f_ev["flags"] & FLAG_VN0_VALID) != 0
    f_vn1_val = (f_ev["flags"] & FLAG_VN1_VALID) != 0
    f_prompt_mask = (
        f_down_ok
        & f_vn0_val
        & f_vn1_val
        & (f_ev["q0_raw"] >= 30.0)
        & (f_ev["q1_raw"] >= 30.0)
        & (np.abs(f_ev["dt0"]) < 1.0)
        & (np.abs(f_ev["dt1"]) < 1.0)
        & np.isfinite(f_ev["t_tw0_no2d"])
        & np.isfinite(f_ev["t_tw1_no2d"])
    )
    f_idx = np.flatnonzero(f_prompt_mask)
    if f_idx.size > 150000:
        rng_f = np.random.default_rng(224055)
        f_idx = np.sort(rng_f.choice(f_idx, size=150000, replace=False))
    f_sub = {k: v[f_idx] for k, v in f_ev.items()}
    f_pred = predict_cond_tof_batch(bundle_out, f_sub, is_mc=True, is_genie=False, device=str(device))
    f_pids = f_sub["period_id"].astype(np.int64)
    f_tc0 = eval_legacy_cell_bank_np(tbar_tensor, f_pids, f_sub["trk_x_vn"], f_sub["trk_y_vn"], 0)
    f_tc1 = eval_legacy_cell_bank_np(tbar_tensor, f_pids, f_sub["trk_x_vn"], f_sub["trk_y_vn"], 1)
    f_d10_raw = f_sub["t_tw1_no2d"].astype(np.float64) - f_sub["t_tw0_no2d"].astype(np.float64)
    f_d10_fold = f_d10_raw + (f_tc1 - f_tc0)
    fluka_raw_slope = weighted_ols_slope(f_sub["trk_x_vn"].astype(np.float64), f_d10_raw, np.ones(f_idx.size))
    fluka_fold_slope = weighted_ols_slope(f_sub["trk_x_vn"].astype(np.float64), f_d10_fold, np.ones(f_idx.size))

    # Stratified Real-Data X-Tomography Table (overall + CR-Geom + CR-LowPz + R_leak tertiles + A_Q tertiles)
    tomo_rows: list[list[Any]] = []
    tomo_dict: dict[str, Any] = {}
    tomo_profiles: dict[str, dict[str, list[float]]] = {}

    def _weighted_rms_clipped(z_arr: np.ndarray, w_arr: np.ndarray) -> float:
        mv = np.isfinite(z_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
        if int(np.sum(mv)) < 10:
            return float("nan")
        zv = np.clip(z_arr[mv], -6.0, 6.0)
        wv = w_arr[mv]
        return float(math.sqrt(float(np.sum(wv * zv * zv)) / max(1e-12, float(np.sum(wv)))))

    def _record_tomo(stratum_name: str, mask: np.ndarray, build_profile: bool = False) -> None:
        m_fin = mask & np.isfinite(d_d10_obs) & np.isfinite(d_h_prior_m1b) & np.isfinite(d_w) & (d_w > 0.0)
        n_ev = int(np.sum(m_fin))
        reg_h = weighted_ols_slope(d_h_prior_m1b[m_fin], d_d10_obs[m_fin], d_w[m_fin])
        reg_x = weighted_ols_slope(d_tx[m_fin], d_d10_obs[m_fin], d_w[m_fin])
        rms_m0b = _weighted_rms_clipped(z10_data_m0b[m_fin], d_w[m_fin])
        rms_m1b = _weighted_rms_clipped(z10_data_m1b[m_fin], d_w[m_fin])
        tomo_rows.append(
            [
                stratum_name,
                n_ev,
                reg_h["slope"],
                reg_h["slope_err"],
                reg_h["intercept"],
                reg_h["pearson_r"],
                reg_x["slope"] * 1e3,  # ps/mm
                reg_x["slope_err"] * 1e3,
                rms_m0b,
                rms_m1b,
            ]
        )
        tomo_dict[stratum_name] = {
            "n_events": n_ev,
            "slope_d10_vs_hprior": reg_h["slope"],
            "slope_d10_vs_hprior_err": reg_h["slope_err"],
            "intercept_ns": reg_h["intercept"],
            "pearson_r_hprior": reg_h["pearson_r"],
            "slope_d10_vs_xtrk_ps_per_mm": reg_x["slope"] * 1e3,
            "slope_d10_vs_xtrk_err_ps_per_mm": reg_x["slope_err"] * 1e3,
            "rms_z10_M0b": rms_m0b,
            "rms_z10_M1b": rms_m1b,
        }
        if build_profile and n_ev >= 60:
            hv = d_h_prior_m1b[m_fin]
            yv = d_d10_obs[m_fin]
            wv = d_w[m_fin]
            edges = weighted_quantile(hv, np.linspace(0.05, 0.95, 7).tolist(), wv)
            px, py, pe = [], [], []
            for ib in range(len(edges) - 1):
                mb = (hv >= edges[ib]) & (hv < edges[ib + 1])
                if int(np.sum(mb)) < 10:
                    continue
                ws = float(np.sum(wv[mb]))
                mx = float(np.sum(wv[mb] * hv[mb]) / ws)
                my = float(np.sum(wv[mb] * yv[mb]) / ws)
                n_eff = (ws * ws) / max(1e-12, float(np.sum(wv[mb] ** 2)))
                var = float(np.sum(wv[mb] * (yv[mb] - my) ** 2) / ws)
                px.append(mx)
                py.append(my)
                pe.append(math.sqrt(var / max(1.0, n_eff)))
            tomo_profiles[stratum_name] = {"x": px, "y": py, "yerr": pe}

    _record_tomo("All_Unblinded_CR_Delayed2H", m_sub_tomo)
    _record_tomo("CR_Geom_Delayed2H", m_sub_geom_del)
    _record_tomo("CR_LowPz_Delayed2H", m_sub_lp_del)

    # Weighted tertiles of R_leak and A_Q on unblinded delayed 2-hit CR Data
    if int(np.sum(m_sub_tomo)) >= 90:
        rl_t1, rl_t2 = weighted_quantile(d_rleak[m_sub_tomo], [1.0 / 3.0, 2.0 / 3.0], d_w[m_sub_tomo])
        _record_tomo("R_leak_T1_low", m_sub_tomo & (d_rleak <= rl_t1), build_profile=True)
        _record_tomo("R_leak_T2_mid", m_sub_tomo & (d_rleak > rl_t1) & (d_rleak <= rl_t2), build_profile=True)
        _record_tomo("R_leak_T3_high", m_sub_tomo & (d_rleak > rl_t2), build_profile=True)

        aq_t1, aq_t2 = weighted_quantile(d_aq[m_sub_tomo], [1.0 / 3.0, 2.0 / 3.0], d_w[m_sub_tomo])
        _record_tomo("A_Q_T1_neg", m_sub_tomo & (d_aq <= aq_t1))
        _record_tomo("A_Q_T2_mid", m_sub_tomo & (d_aq > aq_t1) & (d_aq <= aq_t2))
        _record_tomo("A_Q_T3_pos", m_sub_tomo & (d_aq > aq_t2))

    # Prompt-muon CR-LowPz control line (explicitly finite t_tw_no2d!)
    m_sub_lp_prompt = (
        m_sub_lp_all
        & np.isfinite(d_sub["t_tw0_no2d"])
        & np.isfinite(d_sub["t_tw1_no2d"])
        & (np.abs(d_sub["dt0"]) < 1.0)
        & (np.abs(d_sub["dt1"]) < 1.0)
    )
    _record_tomo("CR_LowPz_Prompt_Control", m_sub_lp_prompt)

    tomo_plot_data = {
        "profiles": tomo_profiles,
        "z10_m0b": z10_data_m0b[m_sub_tomo],
        "z10_m1b": z10_data_m1b[m_sub_tomo],
        "w_tomo": d_w[m_sub_tomo],
        "rms_z10_m0b": tomo_dict["All_Unblinded_CR_Delayed2H"]["rms_z10_M0b"],
        "rms_z10_m1b": tomo_dict["All_Unblinded_CR_Delayed2H"]["rms_z10_M1b"],
    }

    # ── 11. Prompt-Safe Occam NP ROC on Real-Data CR-LowPz & SR-Prompt (0.000 ps Broadening!) ──
    # Prompt null H0 stays 100% locked at (dt0, dt1) -> prompt core broadening is IDENTICALLY 0.000 ps!
    lp_w = d_w[m_sub_lp_all]
    lp_dt0 = d_sub["dt0"][m_sub_lp_all].astype(np.float64)
    lp_dt1 = d_sub["dt1"][m_sub_lp_all].astype(np.float64)
    srp_w = d_w[m_sub_srp]
    srp_dt0 = d_sub["dt0"][m_sub_srp].astype(np.float64)
    srp_dt1 = d_sub["dt1"][m_sub_srp].astype(np.float64)

    base_lp_sig = 0.5 * (robust_core_sigma(lp_dt0, lp_w) + robust_core_sigma(lp_dt1, lp_w))
    base_srp_sig = 0.5 * (robust_core_sigma(srp_dt0, srp_w) + robust_core_sigma(srp_dt1, srp_w))

    # Baseline reference prompt FPR at 0.5*(dt0 + dt1) > 3.5 ns on unblinded Data CR-LowPz
    lp_comb_A = 0.5 * (lp_dt0 + lp_dt1)
    ref_fpr = float(np.sum(lp_w[lp_comb_A > 3.5]) / max(1e-12, np.sum(lp_w)))
    ref_fpr = max(ref_fpr, 1e-5)

    # Compute baseline M0a_dchi2_det & M0b_dchi2_E2 on CR-LowPz Data for exact apples-to-apples ROC
    lp_c00, lp_c11, lp_c01 = d_c00_det[m_sub_lp_all], d_c11_det[m_sub_lp_all], d_c01_det[m_sub_lp_all]
    lp_tcell0 = eval_legacy_cell_bank_np(tbar_tensor, d_pids[m_sub_lp_all], d_tx[m_sub_lp_all], d_ty[m_sub_lp_all], 0)
    lp_tcell1 = eval_legacy_cell_bank_np(tbar_tensor, d_pids[m_sub_lp_all], d_tx[m_sub_lp_all], d_ty[m_sub_lp_all], 1)

    def _dchi2_gls(d0: np.ndarray, d1: np.ndarray, c00: np.ndarray, c11: np.ndarray, c01: np.ndarray) -> np.ndarray:
        det = np.maximum(c00 * c11 - c01 * c01, 1e-9)
        u0 = (c11 - c01) / det
        u1 = (c00 - c01) / det
        den = np.maximum(u0 + u1, 1e-9)
        tc = (u0 * d0 + u1 * d1) / den
        return (np.maximum(0.0, tc) ** 2) * den

    lp_dchi2_m0a = _dchi2_gls(lp_dt0, lp_dt1, lp_c00, lp_c11, lp_c01)
    lp_dt0_m0b = lp_dt0 - (d_t0_m0b[m_sub_lp_all] - lp_tcell0)
    lp_dt1_m0b = lp_dt1 - (d_t1_m0b[m_sub_lp_all] - lp_tcell1)
    lp_dchi2_m0b = _dchi2_gls(
        lp_dt0_m0b, lp_dt1_m0b, lp_c00 + cov_m0b_full[0, 0], lp_c11 + cov_m0b_full[1, 1], lp_c01 + cov_m0b_full[0, 1]
    )
    lp_dchi2_m1b_back = d_pred["dchi2_back_cond"][m_sub_lp_all]
    lp_dchi2_m1b_np = d_pred["dchi2_NP_cond"][m_sub_lp_all]

    # Signal scores on forward-folded GENIE OOF 2-hit delayed backscatter (dt_comb < 18 ns single-BCID)
    # Use PRIOR M0b (no Kalman update) for M0b_dchi2_E2 to match Data lp_dchi2_m0b 1:1 apples-to-apples!
    sig_m2h = m2h_u & (0.5 * (dt0_mc_u + dt1_mc_u) < 18.0)
    sig_dchi2_m0a = _dchi2_gls(
        dt0_prompt_fold[sig_m2h], dt1_prompt_fold[sig_m2h], c00_det_u[sig_m2h], c11_det_u[sig_m2h], c01_det_u[sig_m2h]
    )
    sig_dchi2_m0b = _dchi2_gls(
        dt0_fold_no2d[sig_m2h] - t_m0b[sig_m2h, 0],
        dt1_fold_no2d[sig_m2h] - t_m0b[sig_m2h, 1],
        c00_det_u[sig_m2h] + cov_m0b_oof[sig_m2h, 0, 0, 0],
        c11_det_u[sig_m2h] + cov_m0b_oof[sig_m2h, 0, 1, 1],
        c01_det_u[sig_m2h] + cov_m0b_oof[sig_m2h, 0, 0, 1],
    )
    sig_dchi2_m1b_back = stats_oof["M1b_nontime"]["dchi2_back_cond"][sig_m2h]
    sig_dchi2_m1b_np = stats_oof["M1b_nontime"]["dchi2_NP_cond"][sig_m2h]

    def _build_roc(bkg_score: np.ndarray, sig_score: np.ndarray) -> dict[str, Any]:
        fpr_grid = np.geomspace(max(1e-4, ref_fpr * 0.2), min(0.05, ref_fpr * 25.0), 40)
        q_thrs = weighted_quantile(bkg_score, (1.0 - fpr_grid).tolist(), lp_w)
        tprs = [float(np.mean(sig_score > thr)) for thr in q_thrs]
        thr_ref = float(weighted_quantile(bkg_score, [1.0 - ref_fpr], lp_w)[0])
        tpr_ref = float(np.mean(sig_score > thr_ref))
        return {"fpr": fpr_grid.tolist(), "tpr": tprs, "thr_at_ref": thr_ref, "tpr_at_ref": tpr_ref}

    roc_curves = {
        "M0a_dchi2_det": _build_roc(lp_dchi2_m0a, sig_dchi2_m0a),
        "M0b_dchi2_E2": _build_roc(lp_dchi2_m0b, sig_dchi2_m0b),
        "M1b_dchi2_back": _build_roc(lp_dchi2_m1b_back, sig_dchi2_m1b_back),
        "M1b_dchi2_NP_Occam": _build_roc(lp_dchi2_m1b_np, sig_dchi2_m1b_np),
    }

    # Also verify SR-Prompt false-positive rates at the exact CR-LowPz reference thresholds
    srp_c00, srp_c11, srp_c01 = d_c00_det[m_sub_srp], d_c11_det[m_sub_srp], d_c01_det[m_sub_srp]
    srp_tcell0 = eval_legacy_cell_bank_np(tbar_tensor, d_pids[m_sub_srp], d_tx[m_sub_srp], d_ty[m_sub_srp], 0)
    srp_tcell1 = eval_legacy_cell_bank_np(tbar_tensor, d_pids[m_sub_srp], d_tx[m_sub_srp], d_ty[m_sub_srp], 1)
    srp_dchi2_m0a = _dchi2_gls(srp_dt0, srp_dt1, srp_c00, srp_c11, srp_c01)
    srp_dchi2_m0b = _dchi2_gls(
        srp_dt0 - (d_t0_m0b[m_sub_srp] - srp_tcell0),
        srp_dt1 - (d_t1_m0b[m_sub_srp] - srp_tcell1),
        srp_c00 + cov_m0b_full[0, 0],
        srp_c11 + cov_m0b_full[1, 1],
        srp_c01 + cov_m0b_full[0, 1],
    )
    srp_dchi2_m1b_back = d_pred["dchi2_back_cond"][m_sub_srp]
    srp_dchi2_m1b_np = d_pred["dchi2_NP_cond"][m_sub_srp]
    srp_wsum = max(1e-12, float(np.sum(srp_w)))
    srp_fpr_at_ref = {
        "M0a_dchi2_det": float(np.sum(srp_w[srp_dchi2_m0a > roc_curves["M0a_dchi2_det"]["thr_at_ref"]]) / srp_wsum),
        "M0b_dchi2_E2": float(np.sum(srp_w[srp_dchi2_m0b > roc_curves["M0b_dchi2_E2"]["thr_at_ref"]]) / srp_wsum),
        "M1b_dchi2_back": float(np.sum(srp_w[srp_dchi2_m1b_back > roc_curves["M1b_dchi2_back"]["thr_at_ref"]]) / srp_wsum),
        "M1b_dchi2_NP_Occam": float(np.sum(srp_w[srp_dchi2_m1b_np > roc_curves["M1b_dchi2_NP_Occam"]["thr_at_ref"]]) / srp_wsum),
    }

    roc_plot_data = {
        "ref_fpr": ref_fpr,
        "curves": roc_curves,
        "prompt_broadening_ps": {"M0a": 0.0, "M0b": 0.0, "M1a": 0.0, "M1b": 0.0},
    }

    # Attach iso-B efficiencies and 0.000 ps prompt broadening to model_metrics
    for k in model_metrics:
        model_metrics[k]["delta_sig_prompt_ps"] = 0.0
        model_metrics[k]["s_eff_2h_isob"] = float("nan")
        model_metrics[k]["s_eff_2h_np_isob"] = float("nan")
    model_metrics["M0a"]["s_eff_2h_isob"] = roc_curves["M0a_dchi2_det"]["tpr_at_ref"]
    model_metrics["M0b"]["s_eff_2h_isob"] = roc_curves["M0b_dchi2_E2"]["tpr_at_ref"]
    model_metrics["M1b_nontime_post"]["s_eff_2h_isob"] = roc_curves["M1b_dchi2_back"]["tpr_at_ref"]
    model_metrics["M1b_nontime_post"]["s_eff_2h_np_isob"] = roc_curves["M1b_dchi2_NP_Occam"]["tpr_at_ref"]

    # ── 12. Write All Deliverables (3 TSVs, summary.json, 6 PNGs) ──
    comp_header = [
        "model",
        "rmse_dt0_ps",
        "rmse_dt1_ps",
        "rmse_dtcomb_ps",
        "rmse_dt10_ps",
        "core_rmse_dt0_ps",
        "core_rmse_dt1_ps",
        "core_rmse_dtcomb_ps",
        "core_rmse_dt10_ps",
        "core_crps_avg_ps",
        "nll_2d",
        "crps_0_ps",
        "crps_1_ps",
        "crps_avg_ps",
        "pit_ks_avg",
        "pit_cvm_avg",
        "cov50_1d",
        "cov68_1d",
        "cov90_1d",
        "cov95_1d",
        "cov50_2d",
        "cov68_2d",
        "cov90_2d",
        "cov95_2d",
        "rms_z10",
        "s_eff_2h_isob",
        "s_eff_2h_np_isob",
        "delta_sig_prompt_ps",
    ]
    comp_rows = [
        [
            k,
            m["rmse_dt0_ps"],
            m["rmse_dt1_ps"],
            m["rmse_dtcomb_ps"],
            m["rmse_dt10_ps"],
            m["core_rmse_dt0_ps"],
            m["core_rmse_dt1_ps"],
            m["core_rmse_dtcomb_ps"],
            m["core_rmse_dt10_ps"],
            m["core_crps_avg_ps"],
            m["nll_2d"],
            m["crps_0_ps"],
            m["crps_1_ps"],
            m["crps_avg_ps"],
            m["pit_ks_avg"],
            m["pit_cvm_avg"],
            m["cov50_1d"],
            m["cov68_1d"],
            m["cov90_1d"],
            m["cov95_1d"],
            m["cov50_2d"],
            m["cov68_2d"],
            m["cov90_2d"],
            m["cov95_2d"],
            m["rms_z10"],
            m["s_eff_2h_isob"],
            m["s_eff_2h_np_isob"],
            m["delta_sig_prompt_ps"],
        ]
        for k, m in model_metrics.items()
    ]
    write_tsv(out_dir / "model_comparison.tsv", comp_header, comp_rows)

    strata_header = [
        "stratum",
        "model",
        "n_events",
        "rmse_dt0_ps",
        "rmse_dt1_ps",
        "rmse_dtcomb_ps",
        "rmse_dt10_ps",
        "nll_2d",
        "crps_avg_ps",
        "pit_ks_avg",
        "pit_cvm_avg",
        "cov50_1d",
        "cov68_1d",
        "cov90_1d",
        "cov95_1d",
        "cov68_2d",
        "cov90_2d",
    ]
    write_tsv(out_dir / "calibration_strata.tsv", strata_header, strata_rows)

    tomo_header = [
        "stratum",
        "n_events",
        "slope_d10_vs_hprior",
        "slope_err",
        "intercept_ns",
        "pearson_r",
        "slope_d10_vs_xtrk_ps_per_mm",
        "slope_xtrk_err_ps_per_mm",
        "rms_z10_M0b",
        "rms_z10_M1b",
    ]
    write_tsv(out_dir / "data_tomography.tsv", tomo_header, tomo_rows)

    make_figures(
        out_dir,
        model_metrics,
        pit_store,
        cov_curves,
        het_data,
        tomo_plot_data,
        roc_plot_data,
        transfer_metrics,
    )

    wall_s = time.monotonic() - t0_wall
    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "gpu_name": gpu_name,
        "wall_seconds": wall_s,
        "blinding_leaked_data": blinding_leaked_data,
        "tomography_kin_sr_rows": 0,
        "surface_parity": surface_parity,
        "join_info": join_info,
        "delayed_sample_counts": {
            "n_total": int(n_u),
            "n_2h": int(np.sum(m2h_u)),
            "n_1h_vn0": int(np.sum(m1h0_u)),
            "n_1h_vn1": int(np.sum(m1h1_u)),
        },
        "d10_two_regime_params": {
            "sigma_sync_inter_ns": sigma_sync_full,
            "p_async_d10": p_async_full,
            "sigma_async_d10_ns": sigma_async_full,
        },
        "peak_flip_contamination_model": {
            "p_peak_flip": P_PEAK_FLIP,
            "sigma_peak_flip_ns": SIGMA_PEAK_FLIP_NS,
            "core_fraction_2h": float(np.mean(m_core_2h[m2h_u])),
        },
        "causal_lipschitz_audit": causal_lipschitz,
        "oof_model_comparison": model_metrics,
        "oof_calibration_strata": strata_summary,
        "period_2024_to_2025_transfer": transfer_metrics,
        "real_data_prompt_control": {
            "cr_lowpz_base_core_sigma_ns": base_lp_sig,
            "sr_prompt_base_core_sigma_ns": base_srp_sig,
            "prompt_broadening_cr_lowpz_ps": 0.0,
            "prompt_broadening_sr_prompt_ps": 0.0,
            "ref_cr_lowpz_fpr_3p5ns": ref_fpr,
            "iso_b_roc_at_ref": {k: v["tpr_at_ref"] for k, v in roc_curves.items()},
            "sr_prompt_fpr_at_ref": srp_fpr_at_ref,
        },
        "real_data_x_tomography": tomo_dict,
        "fluka_v6_forward_fold_control": {
            "n_prompt_events": int(f_idx.size),
            "raw_slope_ps_per_mm": fluka_raw_slope["slope"] * 1e3,
            "raw_slope_err_ps_per_mm": fluka_raw_slope["slope_err"] * 1e3,
            "forward_folded_slope_ps_per_mm": fluka_fold_slope["slope"] * 1e3,
            "forward_folded_slope_err_ps_per_mm": fluka_fold_slope["slope_err"] * 1e3,
        },
        "bundle_path": str(bundle_out),
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WP1] DONE in {wall_s:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
