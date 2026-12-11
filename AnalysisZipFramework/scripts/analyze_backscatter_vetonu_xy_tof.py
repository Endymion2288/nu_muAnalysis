#!/usr/bin/env python3
"""
Stage 223 WP-BS Part 2 — Backscatter VetoNu (x, y) Distribution, Optimal 2D TOF
Estimator Optimization, Anti-Correlated 2x2 GLS Covariance, and In-Situ Data X-Tomography.

Reads:
  1. Merged 55-run GENIE Geant4 HITS backscatter truth (`/tmp/xcheng_s223_cache/bs_hits_xy_55runs.root`)
  2. Stage 221 promoted 2D TOF maps & MC covariance (`tof_maps_run3.json`, `mc_timing_calib.json`)
  3. Unblinded Tier-1 Vault Data & FLUKA MC (`/tmp/xcheng_s223_cache/s223_vault_tier1_{data,fluka}.root`)

Enforces:
  - Strict single-core execution (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`)
  - Hard zero-leak blinding assertion (`blinding_leaked_data == 0`, zero Kin-SR Zone-B Data touched)
  - Hard HITS vertex-match gate (`>= 99.9%`)
  - Exact separation of MC forward-folded 2D shifts (`+dt2d_true - T_hat`) vs real-Data shifts
    (`dt_pt - (T_hat - T_pt)`) — zero double-subtraction bug
  - Strict monotonicity check (`min d(dt_corr)/d(t2) > 0`) on (D3) causal light-cone shrinkage
  - Strict positive-definiteness check (`eigvalsh > 0`) on `Sigma_spat` and `C_bs = C_dt_det + Sigma_spat`

Writes all 6 JSON/TSV artifacts + 6 publication PNGs to `workbook/stage223_study/backscatter_tof/`,
including machine-readable `optimal_bs_tof_params.json` handoff for WP-BDT.
"""

from __future__ import annotations

import os

# Enforce strict single-core BLAS/OpenMP before importing NumPy/SciPy
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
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
import uproot

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_BS_HITS = Path("/tmp/xcheng_s223_cache/bs_hits_xy_55runs.root")
DEFAULT_TIER1_DATA = Path("/tmp/xcheng_s223_cache/s223_vault_tier1_data.root")
DEFAULT_TIER1_FLUKA = Path("/tmp/xcheng_s223_cache/s223_vault_tier1_fluka.root")
DEFAULT_TOF_MAPS = REPO_DIR / "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json"
DEFAULT_MC_CALIB = REPO_DIR / "AnalysisZipFramework/config/timing_calib/mc_timing_calib.json"
DEFAULT_OUT_DIR = REPO_DIR / "workbook/stage223_study/backscatter_tof"

# Physical VetoNu active scintillator rectangle Omega_VN & FASERnu tungsten box Omega_W (geomDB_sqlite)
OMEGA_VN_XMIN, OMEGA_VN_XMAX = -140.0, 160.0
OMEGA_VN_YMIN, OMEGA_VN_YMAX = -196.0, 154.0
R_W_CENTER = (10.0, -21.0)
OMEGA_W_XMIN, OMEGA_W_XMAX = -115.0, 135.0
OMEGA_W_YMIN, OMEGA_W_YMAX = -171.0, 129.0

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

# Exact bitmasks matching s223_vault_noredq_extractor.cxx
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_CR_LOWPZ = 8

FLAG_DOWN_OK = 1 << 2
FLAG_DOWNA_VALID = 1 << 3
FLAG_DOWNB_VALID = 1 << 4
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
EXT_IS_PROMPT_SUB = 1 << 4

RNG_SEED = 20261211


# ── Extended Omega_VN 2D TOF Surface (Exact Parity with bs_hits_xy_extractor.cxx) ──


def _extrap_1d_indices_weights(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-term linear-operator decomposition of 1D piecewise-linear interpolation on
    centers [-137.5, +137.5] mm with outermost-3-cell OLS linear slope extrapolation:
      - u <= CENTER_MIN: (1 - t_lo) * v[0]  + t_lo * v[2],  t_lo = (u - CENTER_MIN) / (2*GRID_STEP)
      - u >= CENTER_MAX: (1 - w_hi) * v[11] + w_hi * v[9],  w_hi = -(u - CENTER_MAX) / (2*GRID_STEP)
      - interior:        (1 - frac) * v[i0] + frac * v[i0+1]
    Returns `(idx_a, idx_b, w_a, w_b)` with `w_a + w_b == 1` everywhere.
    """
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


def eval_omega_surface(tbar_12x12: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Evaluate extended C^0-continuous Omega_VN surface T_{k,Omega}(x, y).

    Exact parity with `VetoNuTofSurface::evalOmega` in `bs_hits_xy_extractor.cxx`:
    clamps to active scintillator [-140,+160] x [-196,+154] mm (masking air x < -140),
    and evaluates the exact tensor product of the 1D outermost-3-cell extrapolated linear
    operators along x and y via 4 direct table lookups (algebraically identical to < 1e-14 ns).
    """
    x = np.clip(np.asarray(x_mm, dtype=np.float64), OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y = np.clip(np.asarray(y_mm, dtype=np.float64), OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    ix_a, ix_b, wx_a, wx_b = _extrap_1d_indices_weights(x)
    iy_a, iy_b, wy_a, wy_b = _extrap_1d_indices_weights(y)
    return (
        (wx_a * wy_a) * tbar_12x12[ix_a, iy_a]
        + (wx_a * wy_b) * tbar_12x12[ix_a, iy_b]
        + (wx_b * wy_a) * tbar_12x12[ix_b, iy_a]
        + (wx_b * wy_b) * tbar_12x12[ix_b, iy_b]
    )


def eval_legacy_clamp150_cell(tbar_12x12: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Exact legacy `TimingCalibration::gridIndex` nearest-cell lookup clamped to [-150, +150]^2."""
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    ix = np.clip(np.floor((x - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    iy = np.clip(np.floor((y - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    return tbar_12x12[ix, iy]


def eval_legacy_clamp150_bilinear(tbar_12x12: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Bilinear interpolation clamped strictly at cell centers [-137.5, +137.5] (legacy [-150,+150] boundary)."""
    x = np.clip(np.asarray(x_mm, dtype=np.float64), CENTER_MIN, CENTER_MAX)
    y = np.clip(np.asarray(y_mm, dtype=np.float64), CENTER_MIN, CENTER_MAX)
    return eval_omega_surface(tbar_12x12, x, y)


def fit_planar_gradient(tbar_12x12: np.ndarray) -> tuple[float, float, float]:
    """Fit T(x, y) = c0 + gx*x + gy*y over all 144 grid cell centers [ns, ns/mm, ns/mm]."""
    centers = CENTER_MIN + np.arange(GRID_N, dtype=np.float64) * GRID_STEP
    xx, yy = np.meshgrid(centers, centers, indexing="ij")
    A = np.column_stack([np.ones(GRID_N * GRID_N), xx.ravel(), yy.ravel()])
    coef, _, _, _ = np.linalg.lstsq(A, tbar_12x12.ravel(), rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def load_tof_bank_and_cov(
    tof_maps_path: Path, mc_calib_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    """Load 12x12 VetoNu0/1 t_bar, sigma_2d, planar slopes, and SPD covariance models per period."""
    raw_tof = json.loads(tof_maps_path.read_text())
    raw_mc = json.loads(mc_calib_path.read_text()) if mc_calib_path.is_file() else {}
    mc_cov_root = raw_mc.get("covariance_model") or raw_mc.get("period_covariance_model") or {}

    bank: dict[str, dict[str, Any]] = {}
    covs: dict[str, dict[str, float]] = {}
    for per, pobj in raw_tof["periods"].items():
        chs = pobj["channels"]
        if "VetoNu0" not in chs or "VetoNu1" not in chs:
            continue
        tb0 = np.asarray(chs["VetoNu0"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        tb1 = np.asarray(chs["VetoNu1"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        s0 = np.asarray(chs["VetoNu0"]["sigma_2d"], dtype=np.float64).reshape(GRID_N, GRID_N)
        s1 = np.asarray(chs["VetoNu1"]["sigma_2d"], dtype=np.float64).reshape(GRID_N, GRID_N)
        c0_0, gx0, gy0 = fit_planar_gradient(tb0)
        c0_1, gx1, gy1 = fit_planar_gradient(tb1)
        bank[per] = {
            "t_bar": [tb0, tb1],
            "sigma_2d": [s0, s1],
            "planar": [(c0_0, gx0, gy0), (c0_1, gx1, gy1)],
        }
        mc_cov_per = mc_cov_root.get(per) if isinstance(mc_cov_root.get(per), dict) else mc_cov_root
        c_src = pobj.get("covariance_model") or mc_cov_per or {}
        covs[per] = {
            "rho_same_station": float(c_src.get("rho_same_station", 0.20)),
            "sigma_shared_board_ns": float(c_src.get("sigma_shared_board_ns", 0.04)),
            "sigma_track_extrap_ns": float(c_src.get("sigma_track_extrap_ns", 0.03)),
            "track_corr_length_m": float(c_src.get("track_corr_length_m", 2.0)),
        }
    if "2024_preCaloNu" not in bank:
        raise RuntimeError(f"Canonical period 2024_preCaloNu missing in {tof_maps_path}")
    return bank, covs


# ── Precomputed 2D Quadrature Integrators for Cones (B1) & Albedo Kernels (B2) ──


class KernelGeometryGrid:
    """Shared geometry quadrature & track-grid distance matrices (allocated ONCE across all periods)."""

    def __init__(self) -> None:
        # 2.5 mm quadrature subgrid over Omega_VN = [-140, +160] x [-196, +154] (120 x 140 = 16,800 pts)
        self.qx = np.arange(OMEGA_VN_XMIN + 1.25, OMEGA_VN_XMAX, 2.5, dtype=np.float64)
        self.qy = np.arange(OMEGA_VN_YMIN + 1.25, OMEGA_VN_YMAX, 2.5, dtype=np.float64)
        QXX, QYY = np.meshgrid(self.qx, self.qy, indexing="ij")
        self.qxx = QXX.ravel()
        self.qyy = QYY.ravel()
        self.in_w = (
            (self.qxx >= OMEGA_W_XMIN)
            & (self.qxx <= OMEGA_W_XMAX)
            & (self.qyy >= OMEGA_W_YMIN)
            & (self.qyy <= OMEGA_W_YMAX)
        )

        # Legacy [-150, +150]^2 subgrid (2.5 mm pitch: 120 x 120 = 14,400 pts)
        lx = np.arange(-150.0 + 1.25, 150.0, 2.5, dtype=np.float64)
        ly = np.arange(-150.0 + 1.25, 150.0, 2.5, dtype=np.float64)
        LXX, LYY = np.meshgrid(lx, ly, indexing="ij")
        self.lxx = LXX.ravel()
        self.lyy = LYY.ravel()

        # Track lookup table grid (10 mm step in [-130, +130]^2 covers r_VN < 120 mm to < 0.2 ps)
        self.tx_grid = np.linspace(-130.0, 130.0, 27, dtype=np.float64)
        self.ty_grid = np.linspace(-130.0, 130.0, 27, dtype=np.float64)
        self.tx_step = float(self.tx_grid[1] - self.tx_grid[0])
        self.ty_step = float(self.ty_grid[1] - self.ty_grid[0])
        TXX, TYY = np.meshgrid(self.tx_grid, self.ty_grid, indexing="ij")
        self.t_pts_x = TXX.ravel()
        self.t_pts_y = TYY.ravel()

        # Precompute squared distances between track grid (729) and quadrature grids ONCE
        dx = self.t_pts_x[:, None] - self.qxx[None, :]
        dy = self.t_pts_y[:, None] - self.qyy[None, :]
        self.r2_omega = dx * dx + dy * dy

        ldx = self.t_pts_x[:, None] - self.lxx[None, :]
        ldy = self.t_pts_y[:, None] - self.lyy[None, :]
        self.r2_legacy = ldx * ldx + ldy * ldy


class KernelSurfaceCache:
    """Exact 2D quadrature on a 2.5 mm subgrid over Omega_VN (and legacy [-150,+150]^2)
    tabulated on a 10 mm track-position grid in [-130,+130] x [-130,+130] mm for fast
    bilinear evaluation (< 0.2 ps interpolation accuracy, < 0.2 s over 500k events).
    """

    def __init__(self, tbar_2: list[np.ndarray], geom: KernelGeometryGrid):
        self.geom = geom
        self.tx_grid = geom.tx_grid
        self.ty_grid = geom.ty_grid
        self.tx_step = geom.tx_step
        self.ty_step = geom.ty_step
        self.r2_omega = geom.r2_omega
        self.r2_legacy = geom.r2_legacy

        self.q_tbar = [
            eval_omega_surface(tbar_2[0], geom.qxx, geom.qyy),
            eval_omega_surface(tbar_2[1], geom.qxx, geom.qyy),
        ]
        self.l_tbar = [
            eval_legacy_clamp150_cell(tbar_2[0], geom.lxx, geom.lyy),
            eval_legacy_clamp150_cell(tbar_2[1], geom.lxx, geom.lyy),
        ]

        # Constant region means (C1, C2, C3)
        self.c1_center = [
            float(eval_omega_surface(tbar_2[pl], np.array([R_W_CENTER[0]]), np.array([R_W_CENTER[1]]))[0])
            for pl in (0, 1)
        ]
        self.c2_omega_vn = [float(np.mean(self.q_tbar[pl])) for pl in (0, 1)]
        self.c3_omega_w = [float(np.mean(self.q_tbar[pl][geom.in_w])) for pl in (0, 1)]

        self._tables: dict[str, list[np.ndarray]] = {}

    def _build_table(self, name: str, weights_mat: np.ndarray, legacy: bool = False) -> list[np.ndarray]:
        wsum = np.sum(weights_mat, axis=1)
        wsum = np.where(wsum > 0.0, wsum, 1.0)
        q_tb = self.l_tbar if legacy else self.q_tbar
        nx, ny = len(self.tx_grid), len(self.ty_grid)
        tabs = []
        for pl in (0, 1):
            vals = (weights_mat @ q_tb[pl]) / wsum
            tabs.append(vals.reshape(nx, ny))
        self._tables[name] = tabs
        return tabs

    def get_table(self, kind: str, param: float) -> list[np.ndarray]:
        key = f"{kind}_{param:.1f}"
        if key in self._tables:
            return self._tables[key]
        if kind == "tophat":
            w = (self.r2_omega <= param * param).astype(np.float64)
            return self._build_table(key, w, legacy=False)
        if kind == "tophat_legacy":
            w = (self.r2_legacy <= param * param).astype(np.float64)
            return self._build_table(key, w, legacy=True)
        if kind == "gauss":
            w = np.exp(-0.5 * self.r2_omega / (param * param))
            return self._build_table(key, w, legacy=False)
        if kind == "cauchy":
            w = np.power(self.r2_omega + param * param, -1.5)
            return self._build_table(key, w, legacy=False)
        raise ValueError(f"Unknown kernel kind: {kind}")

    def eval_kernel(self, kind: str, param: float, pl: int, x_trk: np.ndarray, y_trk: np.ndarray) -> np.ndarray:
        tab = self.get_table(kind, param)[pl]
        x = np.clip(np.asarray(x_trk, dtype=np.float64), self.tx_grid[0], self.tx_grid[-1])
        y = np.clip(np.asarray(y_trk, dtype=np.float64), self.ty_grid[0], self.ty_grid[-1])
        fx = (x - self.tx_grid[0]) / self.tx_step
        fy = (y - self.ty_grid[0]) / self.ty_step
        ix = np.clip(np.floor(fx).astype(np.int64), 0, len(self.tx_grid) - 2)
        iy = np.clip(np.floor(fy).astype(np.int64), 0, len(self.ty_grid) - 2)
        wx = np.clip(fx - ix, 0.0, 1.0)
        wy = np.clip(fy - iy, 0.0, 1.0)
        return (
            tab[ix, iy] * (1.0 - wx) * (1.0 - wy)
            + tab[ix + 1, iy] * wx * (1.0 - wy)
            + tab[ix, iy + 1] * (1.0 - wx) * wy
            + tab[ix + 1, iy + 1] * wx * wy
        )


# ── Statistical & Distance-Correlation Helpers ──


def weighted_quantile(values: np.ndarray, quantiles: list[float], weights: np.ndarray | None = None) -> list[float]:
    v = np.asarray(values, dtype=np.float64)
    if weights is None:
        m = np.isfinite(v)
        v = v[m]
        if v.size == 0:
            return [float("nan")] * len(quantiles)
        return [float(q) for q in np.quantile(v, quantiles)]
    w = np.asarray(weights, dtype=np.float64)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    v = v[m]
    w = w[m]
    if v.size == 0:
        return [float("nan")] * len(quantiles)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w)
    if cdf[-1] <= 0.0:
        return [float("nan")] * len(quantiles)
    cdf = (cdf - 0.5 * w) / cdf[-1]
    return [float(np.interp(q, cdf, v)) for q in quantiles]


def weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        m &= np.isfinite(w) & (w > 0)
    if int(np.sum(m)) < 3:
        return float("nan")
    xv, yv = x[m].astype(np.float64), y[m].astype(np.float64)
    if w is None:
        wv = np.ones_like(xv)
    else:
        wv = w[m].astype(np.float64)
    wsum = float(np.sum(wv))
    mx = float(np.sum(wv * xv) / wsum)
    my = float(np.sum(wv * yv) / wsum)
    dx, dy = xv - mx, yv - my
    vx = float(np.sum(wv * dx * dx) / wsum)
    vy = float(np.sum(wv * dy * dy) / wsum)
    if vx <= 0.0 or vy <= 0.0:
        return float("nan")
    return float(np.sum(wv * dx * dy) / (wsum * math.sqrt(vx * vy)))


def compute_dcorr_exact(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    max_n: int = 3500,
    seed: int = RNG_SEED,
) -> float:
    """Exact Szekely-Rizzo distance correlation dCorr(x, y) in O(n^2) with exact weight handling.

    When `weights` is provided (e.g., 200:1 quadrant-prescaled Vault V5 CR-LowPz):
      - If `n > max_n`: draws a deterministic probability-weighted i.i.d. sample (`p = w / sum(w)`)
        from the exact weighted population distribution.
      - If `n <= max_n`: evaluates the exact probability-weighted doubly-centered distance covariance.
    """
    m = np.isfinite(x) & np.isfinite(y)
    if weights is not None:
        m &= np.isfinite(weights) & (weights > 0.0)
    xv = np.asarray(x[m], dtype=np.float64)
    yv = np.asarray(y[m], dtype=np.float64)
    n = xv.shape[0]
    if n < 10:
        return float("nan")

    use_weighted_centering = False
    p: np.ndarray | None = None
    if weights is not None:
        wv = np.asarray(weights[m], dtype=np.float64)
        wsum = float(np.sum(wv))
        if wsum <= 0.0:
            return float("nan")
        p = wv / wsum
        if n > max_n:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=max_n, replace=True, p=p)
            xv = xv[idx]
            yv = yv[idx]
        else:
            use_weighted_centering = True
    elif n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
        xv = xv[idx]
        yv = yv[idx]

    a = np.abs(xv[:, None] - xv[None, :])
    b = np.abs(yv[:, None] - yv[None, :])
    if use_weighted_centering and p is not None:
        a_row = (a @ p)[:, None]
        a_col = (p @ a)[None, :]
        a_mean = float(p @ a @ p)
        A = a - a_row - a_col + a_mean

        b_row = (b @ p)[:, None]
        b_col = (p @ b)[None, :]
        b_mean = float(p @ b @ p)
        B = b - b_row - b_col + b_mean

        dcov2_xy = float(p @ (A * B) @ p)
        dcov2_xx = float(p @ (A * A) @ p)
        dcov2_yy = float(p @ (B * B) @ p)
    else:
        a_row = a.mean(axis=1, keepdims=True)
        a_col = a.mean(axis=0, keepdims=True)
        a_mean = a.mean()
        A = a - a_row - a_col + a_mean

        b_row = b.mean(axis=1, keepdims=True)
        b_col = b.mean(axis=0, keepdims=True)
        b_mean = b.mean()
        B = b - b_row - b_col + b_mean

        dcov2_xy = float(np.mean(A * B))
        dcov2_xx = float(np.mean(A * A))
        dcov2_yy = float(np.mean(B * B))

    if dcov2_xx <= 0.0 or dcov2_yy <= 0.0:
        return 0.0
    return float(math.sqrt(max(0.0, dcov2_xy) / math.sqrt(dcov2_xx * dcov2_yy)))


def robust_core_sigma(vals: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Core sigma via IQR / 1.3489795 on finite values within |dt| < 3.0 ns."""
    m = np.isfinite(vals) & (np.abs(vals) < 3.0)
    if int(np.sum(m)) < 20:
        return float("nan")
    w = weights[m] if weights is not None else None
    q25, q75 = weighted_quantile(vals[m], [0.25, 0.75], w)
    return float((q75 - q25) / 1.3489795003921634)


def weighted_wls_line(x: np.ndarray, y: np.ndarray, yerr: np.ndarray) -> dict[str, float]:
    """Weighted linear regression y = intercept + slope * x with exact errors & chi2/ndof."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr) & (yerr > 0.0)
    if int(np.sum(m)) < 2:
        return {
            "slope": float("nan"),
            "slope_err": float("nan"),
            "intercept": float("nan"),
            "intercept_err": float("nan"),
            "chi2": float("nan"),
            "ndof": 0,
        }
    xv, yv, ev = x[m], y[m], yerr[m]
    w = 1.0 / (ev * ev)
    S = float(np.sum(w))
    Sx = float(np.sum(w * xv))
    Sy = float(np.sum(w * yv))
    Sxx = float(np.sum(w * xv * xv))
    Sxy = float(np.sum(w * xv * yv))
    det = S * Sxx - Sx * Sx
    if det <= 0.0:
        return {
            "slope": float("nan"),
            "slope_err": float("nan"),
            "intercept": float("nan"),
            "intercept_err": float("nan"),
            "chi2": float("nan"),
            "ndof": 0,
        }
    intercept = (Sxx * Sy - Sx * Sxy) / det
    slope = (S * Sxy - Sx * Sy) / det
    intercept_err = math.sqrt(Sxx / det)
    slope_err = math.sqrt(S / det)
    resid = yv - (intercept + slope * xv)
    chi2 = float(np.sum(w * resid * resid))
    return {
        "slope": float(slope),
        "slope_err": float(slope_err),
        "intercept": float(intercept),
        "intercept_err": float(intercept_err),
        "chi2": chi2,
        "ndof": int(xv.size - 2),
    }


def species_label_from_dom_cat(dom_cat: np.ndarray) -> np.ndarray:
    """Map dominant source category to 4 canonical physics groups."""
    out = np.full(dom_cat.shape, "pi_p", dtype="<U8")
    out[(dom_cat == 5) | (dom_cat == 6)] = "em"
    out[(dom_cat == 4) | (dom_cat == 8)] = "n_rec"
    out[dom_cat == 9] = "unm_lo"
    out[dom_cat == 0] = "none"
    return out


# ── 2x2 Anti-Correlated Backscatter GLS Combination (Audit Gate A-BS2 #3) ──


def build_2x2_bs_gls(
    dt0: np.ndarray,
    dt1: np.ndarray,
    sig_vn0: np.ndarray,
    sig_vn1: np.ndarray,
    sig_dt0: np.ndarray,
    sig_dt1: np.ndarray,
    sig_t0_down: np.ndarray,
    sigma_spat_2x2: np.ndarray,
    pids: np.ndarray,
    cov_bank: dict[str, dict[str, float]],
    f_dig1_down: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact 2x2 GLS combination `dt_comb_bs`, `sig_comb_bs`, `dchi2_back_2x2`
    using `C_bs = C_dt_det + Sigma_spat` with period-matched SPD covariance parameters.

    Note: `sig_dt0^2 = Var(t0 - t0_down)` already includes `Var(t0_down) - 2 Cov(t0, t0_down)`,
    so we do NOT double-count `sigma_t0_down^2`!
    `f_dig1_down` accounts for the Dig-1 shared-board cross-term `f_Dig1 * sig_brd^2` in
    `Cov(t_VN, t0_down)` matching `TimingCalibration.cxx:2561-2567` (~0.70 Data, ~1.0 MC).
    Returns `(dt_comb_bs, sig_comb_bs, dchi2_back_2x2, min_eigenvalue)`.
    """
    eig_spat = np.linalg.eigvalsh(sigma_spat_2x2)
    if not np.all(eig_spat > 0.0):
        raise ValueError(f"Non-SPD Sigma_spat 2x2 matrix! eigenvalues={eig_spat.tolist()}")

    n = dt0.shape[0]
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

    # VetoNu0 (z=-3.123 m) & VetoNu1 (z=-3.102 m): same station, same Dig-1 board, |dz| = 0.021 m
    # Representative downstream reference z ~ -0.4 m -> |z_down - z_VN| ~ 2.7 m
    c01_vn = rho_st * sig_vn0 * sig_vn1 + sig_brd2 + sig_trk2 * np.exp(-0.021 / lz)
    c_k_down = f_dig1_down * sig_brd2 + sig_trk2 * np.exp(-2.7 / lz)
    c01_det = c01_vn + sig_t0_down * sig_t0_down - 2.0 * c_k_down

    # Clamp off-diagonal determinant strictly inside SPD envelope before adding Sigma_spat
    c00_det = np.maximum(sig_dt0 * sig_dt0, 1e-6)
    c11_det = np.maximum(sig_dt1 * sig_dt1, 1e-6)
    max_off = 0.98 * np.sqrt(c00_det * c11_det)
    c01_det = np.clip(c01_det, -max_off, max_off)

    c00 = c00_det + float(sigma_spat_2x2[0, 0])
    c11 = c11_det + float(sigma_spat_2x2[1, 1])
    c01 = c01_det + float(sigma_spat_2x2[0, 1])

    # Analytical eigenvalues of symmetric 2x2 [[c00, c01], [c01, c11]]
    tr = c00 + c11
    disc = np.sqrt(np.maximum(0.0, (c00 - c11) ** 2 + 4.0 * c01 * c01))
    lam_min = 0.5 * (tr - disc)
    min_eig_all = float(np.nanmin(lam_min)) if lam_min.size > 0 else float("nan")
    if lam_min.size > 0 and not (min_eig_all > 0.0):
        raise ValueError(f"Non-SPD C_bs matrix detected! min_eig={min_eig_all}")

    det = c00 * c11 - c01 * c01
    # w = C^{-1} 1 / (1^T C^{-1} 1)
    u0 = (c11 - c01) / det
    u1 = (c00 - c01) / det
    denom = u0 + u1  # = 1^T C^{-1} 1 = 1 / Var(dt_comb_bs)
    w0 = u0 / denom
    w1 = u1 / denom

    dt_comb = w0 * dt0 + w1 * dt1
    sig_comb = np.sqrt(1.0 / denom)
    dchi2 = (np.maximum(0.0, dt_comb) / sig_comb) ** 2
    return dt_comb, sig_comb, dchi2, min_eig_all


def reconstruct_vn_sigma(
    sig_dt: np.ndarray,
    sig_t0_down: np.ndarray,
    pids: np.ndarray,
    cov_bank: dict[str, dict[str, float]],
    f_dig1_down: float = 0.70,
) -> np.ndarray:
    """Invert sig_dt^2 = sig_vn^2 + sig_t0_down^2 - 2 Cov(t_vn, t0_down) cleanly for Data events."""
    n = sig_dt.shape[0]
    def_cov = cov_bank["2024_preCaloNu"]
    c_k_down = np.full(
        n,
        f_dig1_down * (def_cov["sigma_shared_board_ns"] ** 2)
        + (def_cov["sigma_track_extrap_ns"] ** 2) * math.exp(-2.7 / max(0.1, def_cov["track_corr_length_m"])),
        dtype=np.float64,
    )
    for pid, pname in PERIOD_ID_TO_NAME.items():
        if pname == "2024_preCaloNu" or pname not in cov_bank:
            continue
        mp = pids == pid
        if np.any(mp):
            cp = cov_bank[pname]
            c_k_down[mp] = f_dig1_down * (cp["sigma_shared_board_ns"] ** 2) + (
                cp["sigma_track_extrap_ns"] ** 2
            ) * math.exp(-2.7 / max(0.1, cp["track_corr_length_m"]))
    var_vn = np.maximum(1e-4, sig_dt * sig_dt - sig_t0_down * sig_t0_down + 2.0 * c_k_down)
    return np.sqrt(var_vn)


# ── Main Physics Analysis ──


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 223 WP-BS Part 2: Backscatter VetoNu (x,y) & 2D TOF Optimizer."
    )
    parser.add_argument("--bs-hits-root", default=str(DEFAULT_BS_HITS))
    parser.add_argument("--tier1-data", default=str(DEFAULT_TIER1_DATA))
    parser.add_argument("--tier1-fluka", default=str(DEFAULT_TIER1_FLUKA))
    parser.add_argument("--tof-maps", default=str(DEFAULT_TOF_MAPS))
    parser.add_argument("--mc-calib", default=str(DEFAULT_MC_CALIB))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--min-match-rate", type=float, default=0.999)
    args = parser.parse_args()

    t_start = time.monotonic()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 2D TOF maps & SPD covariance models (shared geometry grid saves ~1.3 GB RAM)
    tof_bank, cov_bank = load_tof_bank_and_cov(Path(args.tof_maps), Path(args.mc_calib))
    surf_24pre = tof_bank["2024_preCaloNu"]["t_bar"]
    kgeom_shared = KernelGeometryGrid()
    kcache_by_period = {per: KernelSurfaceCache(tof_bank[per]["t_bar"], kgeom_shared) for per in tof_bank}
    kcache_24pre = kcache_by_period["2024_preCaloNu"]
    # Fast period-id LUT for C3 tungsten-box mean (index 7 = fallback 2024_preCaloNu)
    c3_lut = np.zeros((2, 8), dtype=np.float64)
    for pl in (0, 1):
        c3_lut[pl, :] = kcache_24pre.c3_omega_w[pl]
        for pid, pname in PERIOD_ID_TO_NAME.items():
            if pname in kcache_by_period:
                c3_lut[pl, pid] = kcache_by_period[pname].c3_omega_w[pl]

    def lookup_c3_per(pids: np.ndarray, pl: int) -> np.ndarray:
        idx = np.where((pids >= 0) & (pids <= 6), pids, 7).astype(np.int64)
        return c3_lut[pl, idx]

    # 2. Load merged 55-run GENIE HITS truth & enforce >= 99.9% HITS vertex match gate
    bs_path = Path(args.bs_hits_root).expanduser()
    if not bs_path.is_file():
        raise FileNotFoundError(f"Missing merged 55-run HITS file: {bs_path}")
    with uproot.open(bs_path) as tf:
        rs = tf["run_summary"].arrays(
            ["run", "n_kin_sr", "n_hits_matched", "n_saved_rows"], library="np"
        )
        tot_kin_sr = int(rs["n_kin_sr"].sum())
        tot_hits_matched = int(rs["n_hits_matched"].sum())
        n_hits_runs = int(len(np.unique(rs["run"])))
        match_rate = tot_hits_matched / tot_kin_sr if tot_kin_sr > 0 else 0.0
        if match_rate < args.min_match_rate:
            raise RuntimeError(
                f"HITS match-rate gate FAILED: {100.0 * match_rate:.4f}% < {100.0 * args.min_match_rate:.3f}%"
            )

        ev = tf["bs_hits_xy"].arrays(
            [
                "run",
                "eventID",
                "hits_vtx_match",
                "target_period_id",
                "in_lead_block",
                "trk_x_vn",
                "trk_y_vn",
                "lead_pz0_gev",
                "lead_theta_mrad",
                "truth_x_mm",
                "truth_y_mm",
                "truth_z_mm",
                "vn_q_raw",
                "vn_q_red",
                "vn_width",
                "vn_valid",
                "vn_dt_mc",
                "vn_dt_mc_unsm",
                "vn_sig_mc",
                "vn_sig_dt_mc",
                "t0_down",
                "sigma_t0_down",
                "down_ok",
                "g4_nhits",
                "g4_sum_e_mev",
                "g4_sum_qe_mev",
                "g4_t_spread",
                "g4_x_ew",
                "g4_y_ew",
                "g4_x_qw",
                "g4_y_qw",
                "g4_rms_x_qw",
                "g4_rms_y_qw",
                "g4_f_out150_qw",
                "g4_x_lead_pmt",
                "g4_y_lead_pmt",
                "g4_f_lead_qe",
                "g4_x_first",
                "g4_y_first",
                "g4_t_first",
                "g4_dt2d_wf_peak_24pre",
                "g4_dt2d_wf_peak_per",
                "g4_dt2d_wf_cfd50_24pre",
                "g4_dt2d_wf_cfd50_per",
                "g4_dom_cat",
                "g4_qfrac_em",
                "g4_qfrac_pi_p",
                "g4_qfrac_n_rec",
                "g4_qfrac_unm_lo",
            ],
            library="np",
        )

    n_bs_rows = len(ev["run"])
    print(
        f"[WP-BS] Loaded {bs_path}: {n_hits_runs} runs, {tot_hits_matched:,}/{tot_kin_sr:,} "
        f"({100.0 * match_rate:.4f}%) HITS-matched Kin-SR, {n_bs_rows:,} saved rows."
    )

    # 3. Load unblinded Tier-1 Vault Data & FLUKA MC (with HARD blinding zero-leak assertion!)
    data_path = Path(args.tier1_data).expanduser()
    fluka_path = Path(args.tier1_fluka).expanduser()
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing Tier-1 Data Vault cache: {data_path}")
    if not fluka_path.is_file():
        raise FileNotFoundError(f"Missing Tier-1 FLUKA Vault cache: {fluka_path}")

    tier1_cols = [
        "run",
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
        "u0",
        "u1",
        "t_tw0_no2d",
        "t_tw1_no2d",
        "q0_raw",
        "q1_raw",
        "q0_red",
        "q1_red",
        "trk_x_vn",
        "trk_y_vn",
    ]
    with uproot.open(data_path) as df:
        d_ev = df["s223_events"].arrays(tier1_cols, library="np")
    with uproot.open(fluka_path) as ff:
        f_ev = ff["s223_events"].arrays(tier1_cols, library="np")

    # HARD BLINDING ZERO-LEAK ASSERTION ON DATA (Blueprint §0.2 & Audit Gate A-BS2 #3)
    # Matches TimingBlinding::isBlindedSRZoneB & s223_vault_noredq_extractor.cxx:1136-1152 verbatim:
    # uses `down.valid` (finite `t0_down`, NOT stricter `FLAG_DOWN_OK`) and checks BOTH rawQ and redQ!
    d_down_ok = (d_ev["flags"] & FLAG_DOWN_OK) != 0
    d_down_valid = np.isfinite(d_ev["t0_down"])
    d_vn0_val = (d_ev["flags"] & FLAG_VN0_VALID) != 0
    d_vn1_val = (d_ev["flags"] & FLAG_VN1_VALID) != 0
    d_act0_any = (
        (~np.isfinite(d_ev["q0_raw"]))
        | (d_ev["q0_raw"] >= 30.0)
        | (~np.isfinite(d_ev["q0_red"]))
        | (d_ev["q0_red"] >= 30.0)
    )
    d_act1_any = (
        (~np.isfinite(d_ev["q1_raw"]))
        | (d_ev["q1_raw"] >= 30.0)
        | (~np.isfinite(d_ev["q1_red"]))
        | (d_ev["q1_red"] >= 30.0)
    )
    d_leak_mask = (
        (d_ev["region"] == REG_KIN_SR)
        & (d_act0_any | d_act1_any)
        & (
            (~d_down_valid)
            | (d_act0_any & ((~d_vn0_val) | (~np.isfinite(d_ev["dt0"])) | (d_ev["dt0"] > 1.5)))
            | (d_act1_any & ((~d_vn1_val) | (~np.isfinite(d_ev["dt1"])) | (d_ev["dt1"] > 1.5)))
        )
    )
    blinding_leaked_data = int(np.sum(d_leak_mask))
    if blinding_leaked_data != 0:
        raise RuntimeError(
            f"CRITICAL BLINDING VIOLATION: {blinding_leaked_data} Kin-SR Zone-B Data rows found in {data_path}!"
        )
    print(
        f"[WP-BS] Loaded Tier-1 Data ({len(d_ev['run']):,} rows, blinding_leaked_data=0) "
        f"& FLUKA ({len(f_ev['run']):,} rows)."
    )

    # ── SECTION A: Backscatter (x, y) & dr Distributions by Species, Topology, dt Bin, Truth Def ──
    vtx_ok = ev["hits_vtx_match"].astype(bool)
    trk_x = ev["trk_x_vn"].astype(np.float64)
    trk_y = ev["trk_y_vn"].astype(np.float64)
    q_raw = ev["vn_q_raw"].astype(np.float64)
    vn_val = ev["vn_valid"].astype(bool)
    down_ok = ev["down_ok"].astype(bool)
    dt_mc = ev["vn_dt_mc"].astype(np.float64)
    nhits = ev["g4_nhits"]
    per_ids = ev["target_period_id"]

    # Zone-B active definitions (using rawQ >= 30 pC on MC, matching Zone-B threshold)
    wf_pk_per = ev["g4_dt2d_wf_peak_per"].astype(np.float64)
    zb0 = (
        vtx_ok
        & (nhits[:, 0] > 0)
        & (q_raw[:, 0] >= 30.0)
        & vn_val[:, 0]
        & down_ok
        & np.isfinite(dt_mc[:, 0])
        & np.isfinite(wf_pk_per[:, 0])
    )
    zb1 = (
        vtx_ok
        & (nhits[:, 1] > 0)
        & (q_raw[:, 1] >= 30.0)
        & vn_val[:, 1]
        & down_ok
        & np.isfinite(dt_mc[:, 1])
        & np.isfinite(wf_pk_per[:, 1])
    )
    zb_both = zb0 & zb1
    zb_1h0 = zb0 & (~zb1)
    zb_1h1 = zb1 & (~zb0)
    zb_delayed0 = zb0 & (dt_mc[:, 0] > 1.5)
    zb_delayed1 = zb1 & (dt_mc[:, 1] > 1.5)
    zb_delayed_both = zb_both & (dt_mc[:, 0] > 1.5) & (dt_mc[:, 1] > 1.5)

    # (A') Angle-projection sensitivity check: z_VN0=-3122.5, z_VN1=-3101.5 mm (|dz|=10.5 mm from midplane)
    theta_rad = ev["lead_theta_mrad"].astype(np.float64) * 1e-3
    dr_angle_mm = 10.5 * np.tan(np.clip(theta_rad, 0.0, 0.5))
    grad_mag_vn0 = math.hypot(
        tof_bank["2024_preCaloNu"]["planar"][0][1], tof_bank["2024_preCaloNu"]["planar"][0][2]
    )
    grad_mag_vn1 = math.hypot(
        tof_bank["2024_preCaloNu"]["planar"][1][1], tof_bank["2024_preCaloNu"]["planar"][1][2]
    )
    grad_mag_max = max(grad_mag_vn0, grad_mag_vn1)
    zb_any_del = zb_delayed0 | zb_delayed1
    dt_angle_bound_ps = dr_angle_mm[zb_any_del] * grad_mag_max * 1e3
    angle_proj_check = {
        "half_plate_dz_mm": 10.5,
        "z_vn0_mm": -3122.5,
        "z_vn1_mm": -3101.5,
        "max_planar_grad_ps_per_mm": grad_mag_max * 1e3,
        "dr_mean_mm": float(np.mean(dr_angle_mm[zb_any_del])) if np.any(zb_any_del) else float("nan"),
        "dr_p90_mm": float(np.quantile(dr_angle_mm[zb_any_del], 0.90)) if np.any(zb_any_del) else float("nan"),
        "dr_max_mm": float(np.max(dr_angle_mm[zb_any_del])) if np.any(zb_any_del) else float("nan"),
        "dt_upper_bound_mean_ps": float(np.mean(dt_angle_bound_ps)) if dt_angle_bound_ps.size else float("nan"),
        "dt_upper_bound_rms_ps": float(np.sqrt(np.mean(dt_angle_bound_ps ** 2))) if dt_angle_bound_ps.size else float("nan"),
        "dt_upper_bound_max_ps": float(np.max(dt_angle_bound_ps)) if dt_angle_bound_ps.size else float("nan"),
    }

    # Pre-evaluate canonical & period-matched T_{k,Omega}(r_trk) on GENIE HITS events
    t_pt_24pre = np.zeros((n_bs_rows, 2), dtype=np.float64)
    t_pt_per = np.zeros((n_bs_rows, 2), dtype=np.float64)
    for pl in (0, 1):
        t_pt_24pre[:, pl] = eval_omega_surface(surf_24pre[pl], trk_x, trk_y)
        t_pt_per[:, pl] = t_pt_24pre[:, pl]
    for pid, pname in PERIOD_ID_TO_NAME.items():
        if pname == "2024_preCaloNu" or pname not in tof_bank:
            continue
        mp = per_ids == pid
        if not np.any(mp):
            continue
        for pl in (0, 1):
            t_pt_per[mp, pl] = eval_omega_surface(tof_bank[pname]["t_bar"][pl], trk_x[mp], trk_y[mp])

    # Pre-evaluate T_{k,Omega}(r_truth) for truth defs T-i (ew), T-ii (qw), T-iii (lead_pmt), first
    truth_defs_xy = {
        "T-i_ew": (ev["g4_x_ew"].astype(np.float64), ev["g4_y_ew"].astype(np.float64)),
        "T-ii_qw": (ev["g4_x_qw"].astype(np.float64), ev["g4_y_qw"].astype(np.float64)),
        "T-iii_lead_pmt": (ev["g4_x_lead_pmt"].astype(np.float64), ev["g4_y_lead_pmt"].astype(np.float64)),
        "T-first": (ev["g4_x_first"].astype(np.float64), ev["g4_y_first"].astype(np.float64)),
    }
    truth_dt2d_24pre: dict[str, np.ndarray] = {}
    truth_dt2d_per: dict[str, np.ndarray] = {}
    for tname, (tx_arr, ty_arr) in truth_defs_xy.items():
        arr24 = np.full((n_bs_rows, 2), np.nan, dtype=np.float64)
        arrp = np.full((n_bs_rows, 2), np.nan, dtype=np.float64)
        for pl in (0, 1):
            m = (nhits[:, pl] > 0) & np.isfinite(tx_arr[:, pl]) & np.isfinite(ty_arr[:, pl])
            arr24[m, pl] = eval_omega_surface(surf_24pre[pl], tx_arr[m, pl], ty_arr[m, pl])
            arrp[m, pl] = arr24[m, pl]
            for pid, pname in PERIOD_ID_TO_NAME.items():
                if pname == "2024_preCaloNu" or pname not in tof_bank:
                    continue
                mp = m & (per_ids == pid)
                if np.any(mp):
                    arrp[mp, pl] = eval_omega_surface(
                        tof_bank[pname]["t_bar"][pl], tx_arr[mp, pl], ty_arr[mp, pl]
                    )
        truth_dt2d_24pre[tname] = arr24
        truth_dt2d_per[tname] = arrp

    # T-iv exact multi-hit PMT waveform convolution shifts (primary truth definition!)
    truth_dt2d_24pre["T-iv_wf_peak"] = ev["g4_dt2d_wf_peak_24pre"].astype(np.float64)
    truth_dt2d_per["T-iv_wf_peak"] = ev["g4_dt2d_wf_peak_per"].astype(np.float64)
    truth_dt2d_24pre["T-iv_wf_cfd50"] = ev["g4_dt2d_wf_cfd50_24pre"].astype(np.float64)
    truth_dt2d_per["T-iv_wf_cfd50"] = ev["g4_dt2d_wf_cfd50_per"].astype(np.float64)

    # Build hits_xy_distributions_by_species.tsv
    dist_rows: list[list[Any]] = []
    sp_labels = [species_label_from_dom_cat(ev["g4_dom_cat"][:, pl]) for pl in (0, 1)]
    dt_bins = [
        ("all_dt", -1e9, 1e9),
        ("dt_1p5_6", 1.5, 6.0),
        ("dt_6_18", 6.0, 18.0),
        ("dt_18_95", 18.0, 95.0),
    ]
    for pl in (0, 1):
        base_zb = zb0 if pl == 0 else zb1
        base_1h = zb_1h0 if pl == 0 else zb_1h1
        topos = [
            ("zb_all", base_zb),
            ("zb_delayed", base_zb & (dt_mc[:, pl] > 1.5)),
            ("zb_1hit_delayed", base_1h & (dt_mc[:, pl] > 1.5)),
            ("zb_2hit_delayed", zb_delayed_both),
        ]
        for tdef_name in ("T-i_ew", "T-ii_qw", "T-iii_lead_pmt", "T-first"):
            hx, hy = truth_defs_xy[tdef_name]
            for topo_name, topo_mask in topos:
                sp_list = ["all", "n_rec", "em", "pi_p", "unm_lo"] if tdef_name == "T-ii_qw" else ["all"]
                bin_list = dt_bins if (tdef_name == "T-ii_qw" and topo_name == "zb_all") else [("all_dt", -1e9, 1e9)]
                for sp_name in sp_list:
                    for bname, b_lo, b_hi in bin_list:
                        m = topo_mask & np.isfinite(hx[:, pl]) & np.isfinite(hy[:, pl])
                        if sp_name != "all":
                            m &= sp_labels[pl] == sp_name
                        if bname != "all_dt":
                            m &= (dt_mc[:, pl] > b_lo) & (dt_mc[:, pl] <= b_hi)
                        cnt = int(np.sum(m))
                        if cnt < 10:
                            continue
                        xm = hx[m, pl]
                        ym = hy[m, pl]
                        dxm = xm - trk_x[m]
                        dym = ym - trk_y[m]
                        drm = np.hypot(dxm, dym)
                        p10, p50, p68, p90 = weighted_quantile(drm, [0.10, 0.50, 0.68, 0.90])
                        f30 = float(np.mean(drm < 30.0))
                        f75 = float(np.mean(drm < 75.0))
                        fout150 = float(np.mean(ev["g4_f_out150_qw"][m, pl]))
                        # T-iv vs T-def 2D shift difference
                        dt_mis_pt = truth_dt2d_per[tdef_name][m, pl] - t_pt_per[m, pl]
                        dt_mis_wf = truth_dt2d_per["T-iv_wf_peak"][m, pl] - t_pt_per[m, pl]
                        dist_rows.append(
                            [
                                f"VetoNu{pl}",
                                tdef_name,
                                topo_name,
                                sp_name,
                                bname,
                                cnt,
                                float(np.mean(xm)),
                                float(np.std(xm)),
                                float(np.mean(ym)),
                                float(np.std(ym)),
                                float(np.mean(dxm)),
                                float(np.std(dxm)),
                                float(np.mean(dym)),
                                float(np.std(dym)),
                                p10,
                                p50,
                                p68,
                                p90,
                                f30,
                                f75,
                                fout150,
                                float(np.sqrt(np.mean(dt_mis_pt * dt_mis_pt))),
                                float(np.sqrt(np.mean(dt_mis_wf * dt_mis_wf))),
                                float(np.mean(truth_dt2d_per[tdef_name][m, pl] - truth_dt2d_per["T-iv_wf_peak"][m, pl])),
                                float(np.std(truth_dt2d_per[tdef_name][m, pl] - truth_dt2d_per["T-iv_wf_peak"][m, pl])),
                            ]
                        )

    write_tsv(
        out_dir / "hits_xy_distributions_by_species.tsv",
        [
            "plate",
            "truth_def",
            "topology",
            "species",
            "dt_bin",
            "n_events",
            "x_hit_mean_mm",
            "x_hit_std_mm",
            "y_hit_mean_mm",
            "y_hit_std_mm",
            "dx_mean_mm",
            "dx_std_mm",
            "dy_mean_mm",
            "dy_std_mm",
            "dr_p10_mm",
            "dr_p50_mm",
            "dr_p68_mm",
            "dr_p90_mm",
            "frac_lt30mm",
            "frac_lt75mm",
            "mean_f_out150_qw",
            "rmse_pt_truth_ns",
            "rmse_pt_wf_peak_ns",
            "bias_truth_minus_wf_ns",
            "std_truth_minus_wf_ns",
        ],
        dist_rows,
    )

    # ── SECTION B: Boundary Omega_VN Extrapolation vs Legacy [-150, +150]^2 Clamp ──
    boundary_rows: list[list[Any]] = []
    for pl in (0, 1):
        m = zb_delayed0 if pl == 0 else zb_delayed1
        hx = ev["g4_x_qw"][m, pl].astype(np.float64)
        hy = ev["g4_y_qw"][m, pl].astype(np.float64)
        t_ext = eval_omega_surface(surf_24pre[pl], hx, hy)
        t_cl_cell = eval_legacy_clamp150_cell(surf_24pre[pl], hx, hy)
        t_cl_bilin = eval_legacy_clamp150_bilinear(surf_24pre[pl], hx, hy)
        regions_b = [
            ("all_omega_vn", np.ones(hx.shape, dtype=bool)),
            ("inside_150", (np.abs(hx) <= 150.0) & (np.abs(hy) <= 150.0)),
            ("x_gt_150", hx > 150.0),
            ("y_lt_m150", hy < -150.0),
            ("y_gt_150", hy > 150.0),
            ("any_outside_150", (np.abs(hx) > 150.0) | (np.abs(hy) > 150.0)),
        ]
        n_tot_pl = max(1, int(hx.size))
        for rname, rm in regions_b:
            cnt = int(np.sum(rm))
            if cnt == 0:
                continue
            d_cell = t_ext[rm] - t_cl_cell[rm]
            d_bilin = t_ext[rm] - t_cl_bilin[rm]
            boundary_rows.append(
                [
                    f"VetoNu{pl}",
                    rname,
                    cnt,
                    cnt / n_tot_pl,
                    float(np.mean(d_cell) * 1e3),
                    float(np.sqrt(np.mean(d_cell * d_cell)) * 1e3),
                    float(np.max(np.abs(d_cell)) * 1e3),
                    float(np.mean(d_bilin) * 1e3),
                    float(np.sqrt(np.mean(d_bilin * d_bilin)) * 1e3),
                    float(np.max(np.abs(d_bilin)) * 1e3),
                ]
            )

    write_tsv(
        out_dir / "boundary_omega_vn_vs_clamp150.tsv",
        [
            "plate",
            "region",
            "n_events",
            "frac_of_delayed_zb",
            "bias_extrap_minus_clampCell_ps",
            "rms_extrap_minus_clampCell_ps",
            "maxabs_extrap_minus_clampCell_ps",
            "bias_extrap_minus_clampBilin_ps",
            "rms_extrap_minus_clampBilin_ps",
            "maxabs_extrap_minus_clampBilin_ps",
        ],
        boundary_rows,
    )

    # ── SECTION C: Prepare Unblinded Data & FLUKA Prompt/ABCD Subsamples ──
    # Unblinded Data SR-Prompt (region==1, prompt anchor, valid both VetoNu, |dt| <= 1.5 ns)
    d_not_dead = ~d_ev["is_dead_vn_run"].astype(bool)
    d_both_val = (
        d_not_dead
        & d_down_ok
        & d_vn0_val
        & d_vn1_val
        & np.isfinite(d_ev["dt0"])
        & np.isfinite(d_ev["dt1"])
        & np.isfinite(d_ev["trk_x_vn"])
        & np.isfinite(d_ev["trk_y_vn"])
    )
    d_sr_prompt = (
        d_both_val
        & (d_ev["region"] == REG_KIN_SR)
        & ((d_ev["q0_raw"] >= 30.0) & (d_ev["q1_raw"] >= 30.0))
        & (d_ev["dt0"] <= 1.5)
        & (d_ev["dt1"] <= 1.5)
    )
    # Unblinded Data CR-LowPz (region==8, neutrino-free muon sample for prompt broadening, tail inflation & ABCD!)
    d_lowpz = (
        d_both_val
        & (d_ev["region"] == REG_CR_LOWPZ)
        & (d_ev["q0_raw"] >= 30.0)
        & (d_ev["q1_raw"] >= 30.0)
    )
    d_lowpz_u = (
        d_lowpz
        & ((d_ev["flags"] & FLAG_DOWNA_VALID) != 0)
        & ((d_ev["flags"] & FLAG_DOWNB_VALID) != 0)
        & np.isfinite(d_ev["u0"])
        & np.isfinite(d_ev["u1"])
        & np.isfinite(d_ev["sig_dt0"])
        & np.isfinite(d_ev["sig_dt1"])
        & np.isfinite(d_ev["sig_t0_down"])
    )
    # Unblinded Data SR-NegMirror (region==1, negative-side dt0, dt1 < 1.5 with valid u0, u1)
    d_sr_neg_u = (
        d_sr_prompt
        & ((d_ev["flags"] & FLAG_DOWNA_VALID) != 0)
        & ((d_ev["flags"] & FLAG_DOWNB_VALID) != 0)
        & np.isfinite(d_ev["u0"])
        & np.isfinite(d_ev["u1"])
    )
    # FLUKA V6 prompt muons (MC null control for ABCD & broadening; fiducial r_VN < 120 mm matching CR-LowPz/SR)
    f_down_ok = (f_ev["flags"] & FLAG_DOWN_OK) != 0
    f_fid_reg = np.isin(
        f_ev["region"],
        [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA, REG_CR_LOWPZ],
    )
    f_both_val = (
        f_down_ok
        & f_fid_reg
        & ((f_ev["flags"] & FLAG_VN0_VALID) != 0)
        & ((f_ev["flags"] & FLAG_VN1_VALID) != 0)
        & (f_ev["q0_raw"] >= 30.0)
        & (f_ev["q1_raw"] >= 30.0)
        & np.isfinite(f_ev["dt0"])
        & np.isfinite(f_ev["dt1"])
        & np.isfinite(f_ev["trk_x_vn"])
        & np.isfinite(f_ev["trk_y_vn"])
    )
    f_lowpz_u = (
        f_both_val
        & ((f_ev["flags"] & FLAG_DOWNA_VALID) != 0)
        & ((f_ev["flags"] & FLAG_DOWNB_VALID) != 0)
        & np.isfinite(f_ev["u0"])
        & np.isfinite(f_ev["u1"])
    )

    # Pre-evaluate period-matched point lookup T_{k,Omega}(r_trk) and exact Vault legacy cell lookup T_{k,cell}(r_trk)
    def eval_period_point(pids: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.zeros((x.shape[0], 2), dtype=np.float64)
        for pl in (0, 1):
            out[:, pl] = eval_omega_surface(surf_24pre[pl], x, y)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            if pname == "2024_preCaloNu" or pname not in tof_bank:
                continue
            mp = pids == pid
            if np.any(mp):
                for pl in (0, 1):
                    out[mp, pl] = eval_omega_surface(tof_bank[pname]["t_bar"][pl], x[mp], y[mp])
        return out

    def eval_period_legacy_cell(pids: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact match to TimingCalibrator::lookupPoint (25 mm cell clamped to [-150,+150]^2)."""
        out = np.zeros((x.shape[0], 2), dtype=np.float64)
        for pl in (0, 1):
            out[:, pl] = eval_legacy_clamp150_cell(surf_24pre[pl], x, y)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            if pname == "2024_preCaloNu" or pname not in tof_bank:
                continue
            mp = pids == pid
            if np.any(mp):
                for pl in (0, 1):
                    out[mp, pl] = eval_legacy_clamp150_cell(tof_bank[pname]["t_bar"][pl], x[mp], y[mp])
        return out

    lp_idx = np.flatnonzero(d_lowpz_u)
    lp_pid = d_ev["period_id"][lp_idx]
    lp_x = d_ev["trk_x_vn"][lp_idx].astype(np.float64)
    lp_y = d_ev["trk_y_vn"][lp_idx].astype(np.float64)
    lp_w = d_ev["vault_weight"][lp_idx].astype(np.float64)
    lp_dt0_vault = d_ev["dt0"][lp_idx].astype(np.float64)
    lp_dt1_vault = d_ev["dt1"][lp_idx].astype(np.float64)
    lp_u0_vault = d_ev["u0"][lp_idx].astype(np.float64)
    lp_u1_vault = d_ev["u1"][lp_idx].astype(np.float64)
    lp_sig_dt0 = d_ev["sig_dt0"][lp_idx].astype(np.float64)
    lp_sig_dt1 = d_ev["sig_dt1"][lp_idx].astype(np.float64)
    lp_t0_down = d_ev["t0_down"][lp_idx].astype(np.float64)
    lp_sig_t0_down = d_ev["sig_t0_down"][lp_idx].astype(np.float64)
    lp_sig_vn0 = reconstruct_vn_sigma(lp_sig_dt0, lp_sig_t0_down, lp_pid, cov_bank)
    lp_sig_vn1 = reconstruct_vn_sigma(lp_sig_dt1, lp_sig_t0_down, lp_pid, cov_bank)
    lp_t_cell = eval_period_legacy_cell(lp_pid, lp_x, lp_y)
    lp_t_omega = eval_period_point(lp_pid, lp_x, lp_y)

    # Exact Data calibration sign/convention self-consistency check:
    # dt_vault == (t_tw_no2d - t0_down) - T_cell(x, y)
    lp_fin_chk = (
        np.isfinite(d_ev["t_tw0_no2d"][lp_idx])
        & np.isfinite(d_ev["t_tw1_no2d"][lp_idx])
        & np.isfinite(lp_t0_down)
    )
    if np.any(lp_fin_chk):
        chk0 = np.abs(
            (d_ev["t_tw0_no2d"][lp_idx][lp_fin_chk] - lp_t0_down[lp_fin_chk] - lp_t_cell[lp_fin_chk, 0])
            - lp_dt0_vault[lp_fin_chk]
        )
        chk1 = np.abs(
            (d_ev["t_tw1_no2d"][lp_idx][lp_fin_chk] - lp_t0_down[lp_fin_chk] - lp_t_cell[lp_fin_chk, 1])
            - lp_dt1_vault[lp_fin_chk]
        )
        data_sign_closure_med_ps = float(max(np.median(chk0), np.median(chk1)) * 1e3)
        print(f"[WP-BS] Data T_cell sign-closure check median |resid| = {data_sign_closure_med_ps:.3f} ps")
    else:
        data_sign_closure_med_ps = float("nan")

    # Canonical Baseline (A_point_omega) on Data CR-LowPz
    lp_dt0_A = lp_dt0_vault - (lp_t_omega[:, 0] - lp_t_cell[:, 0])
    lp_dt1_A = lp_dt1_vault - (lp_t_omega[:, 1] - lp_t_cell[:, 1])
    lp_u0_A = lp_u0_vault - (lp_t_omega[:, 0] - lp_t_cell[:, 0])
    lp_u1_A = lp_u1_vault - (lp_t_omega[:, 1] - lp_t_cell[:, 1])

    srp_idx = np.flatnonzero(d_sr_neg_u)
    srp_pid = d_ev["period_id"][srp_idx]
    srp_x = d_ev["trk_x_vn"][srp_idx].astype(np.float64)
    srp_y = d_ev["trk_y_vn"][srp_idx].astype(np.float64)
    srp_w = d_ev["vault_weight"][srp_idx].astype(np.float64)
    srp_dt0_vault = d_ev["dt0"][srp_idx].astype(np.float64)
    srp_dt1_vault = d_ev["dt1"][srp_idx].astype(np.float64)
    srp_u0_vault = d_ev["u0"][srp_idx].astype(np.float64)
    srp_u1_vault = d_ev["u1"][srp_idx].astype(np.float64)
    srp_t_cell = eval_period_legacy_cell(srp_pid, srp_x, srp_y)
    srp_t_omega = eval_period_point(srp_pid, srp_x, srp_y)
    srp_dt0_A = srp_dt0_vault - (srp_t_omega[:, 0] - srp_t_cell[:, 0])
    srp_dt1_A = srp_dt1_vault - (srp_t_omega[:, 1] - srp_t_cell[:, 1])
    srp_u0_A = srp_u0_vault - (srp_t_omega[:, 0] - srp_t_cell[:, 0])
    srp_u1_A = srp_u1_vault - (srp_t_omega[:, 1] - srp_t_cell[:, 1])

    # FLUKA V6 ABCD null control arrays (canonical 2024_preCaloNu map for spatial-gradient shift test)
    fl_idx = np.flatnonzero(f_lowpz_u)
    fl_pid = np.full(fl_idx.shape[0], 2, dtype=np.int8)
    fl_x = f_ev["trk_x_vn"][fl_idx].astype(np.float64)
    fl_y = f_ev["trk_y_vn"][fl_idx].astype(np.float64)
    fl_dt0 = f_ev["dt0"][fl_idx].astype(np.float64)
    fl_dt1 = f_ev["dt1"][fl_idx].astype(np.float64)
    fl_u0 = f_ev["u0"][fl_idx].astype(np.float64)
    fl_u1 = f_ev["u1"][fl_idx].astype(np.float64)
    fl_t_omega = eval_period_point(fl_pid, fl_x, fl_y)

    # ── SECTION D: Cross-Validated (by run) Fit of (C4), (D1), (D2), (D3) & Evaluation of ALL (A)-(F) ──
    # 5-fold GroupKFold by run on GENIE HITS
    unique_runs = np.unique(ev["run"])
    run_to_fold = {int(r): i % 5 for i, r in enumerate(unique_runs)}
    ev_fold = np.array([run_to_fold[int(r)] for r in ev["run"]], dtype=np.int32)

    # Target truth: exact multi-hit PMT waveform peak shift `T-iv_wf_peak` (period-matched)
    dt2d_true = truth_dt2d_per["T-iv_wf_peak"]

    # Fit out-of-fold C4 prior E_HITS[T_k(r_hit)] per plate
    c4_oof = np.zeros((n_bs_rows, 2), dtype=np.float64)
    c4_full = [0.0, 0.0]
    for pl in (0, 1):
        m_pl = zb_delayed0 if pl == 0 else zb_delayed1
        c4_full[pl] = float(np.mean(dt2d_true[m_pl, pl]))
        for fold in range(5):
            tr = m_pl & (ev_fold != fold)
            te = ev_fold == fold
            c4_oof[te, pl] = float(np.mean(dt2d_true[tr, pl])) if np.any(tr) else c4_full[pl]

    # Fit optimal (D2) anisotropic shrinkage (alpha_x, alpha_y) fixed at R_W_CENTER & fitted center (x0, y0)
    # Using exact 5-fold GroupKFold by run on delayed Zone-B events (combining both plates jointly!)
    def eval_shrinkage_coords(
        pids: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        ax: float,
        ay: float,
        x0: float,
        y0: float,
    ) -> np.ndarray:
        xs = (1.0 - ax) * x + ax * x0
        ys = (1.0 - ay) * y + ay * y0
        return eval_period_point(pids, xs, ys)

    # Grid search D1 (isotropic alpha in 0..1 step 0.05)
    d1_scan: list[tuple[float, float]] = []
    best_d1_alpha = 0.0
    best_d1_rmse = 1e9
    for a_int in range(0, 21):
        alpha = 0.05 * a_int
        t_hat = eval_shrinkage_coords(per_ids, trk_x, trk_y, alpha, alpha, R_W_CENTER[0], R_W_CENTER[1])
        e0 = dt2d_true[zb_delayed0, 0] - t_hat[zb_delayed0, 0]
        e1 = dt2d_true[zb_delayed1, 1] - t_hat[zb_delayed1, 1]
        rmse = float(math.sqrt(0.5 * (float(np.mean(e0 * e0)) + float(np.mean(e1 * e1)))))
        d1_scan.append((alpha, rmse))
        if rmse < best_d1_rmse:
            best_d1_rmse = rmse
            best_d1_alpha = alpha

    # Out-of-fold 5-fold CV for D2_fixed (ax, ay) and D2_fit (ax, ay, x0, y0) using exact planar OLS
    # Note: on linear T(x,y) = c0 + gx*x + gy*y, minimizing E[(T_true - T((1-ax)x+ax*x0, (1-ay)y+ay*y0))^2]
    # is close to matching E[x_hit | x_trk] = (1-ax)*x_trk + ax*x0 and E[y_hit | y_trk] = (1-ay)*y_trk + ay*y0!
    # We directly minimize exact out-of-fold T-iv waveform MSE via fine 2D grid + coordinate polish.
    def fit_d2_on_mask(m0: np.ndarray, m1: np.ndarray, fit_center: bool) -> tuple[float, float, float, float]:
        best_p = (0.5, 0.5, R_W_CENTER[0], R_W_CENTER[1])
        best_loss = 1e9
        ax_grid = np.linspace(0.0, 1.0, 21)
        ay_grid = np.linspace(0.0, 1.0, 21)
        # Precompute empirical hit & track means for exact unbiased anchor x0*(ax), y0*(ay)
        mx_hit = float(0.5 * (np.mean(ev["g4_x_qw"][m0, 0]) + np.mean(ev["g4_x_qw"][m1, 1])))
        my_hit = float(0.5 * (np.mean(ev["g4_y_qw"][m0, 0]) + np.mean(ev["g4_y_qw"][m1, 1])))
        mx_trk = float(0.5 * (np.mean(trk_x[m0]) + np.mean(trk_x[m1])))
        my_trk = float(0.5 * (np.mean(trk_y[m0]) + np.mean(trk_y[m1])))

        def anchor_for(ax_val: float, ay_val: float) -> tuple[float, float]:
            if not fit_center:
                return R_W_CENTER
            # Unbiasedness: E[(1-a)*x_trk + a*x0] = E[x_hit] => x0*(a) = mx_hit + ((1-a)/a)*(mx_hit - mx_trk)
            x0_v = (
                float(np.clip(mx_hit + ((1.0 - ax_val) / ax_val) * (mx_hit - mx_trk), OMEGA_VN_XMIN, OMEGA_VN_XMAX))
                if ax_val > 0.05
                else mx_hit
            )
            y0_v = (
                float(np.clip(my_hit + ((1.0 - ay_val) / ay_val) * (my_hit - my_trk), OMEGA_VN_YMIN, OMEGA_VN_YMAX))
                if ay_val > 0.05
                else my_hit
            )
            return x0_v, y0_v

        for ax in ax_grid:
            for ay in ay_grid:
                x0_est, y0_est = anchor_for(float(ax), float(ay))
                xs0 = (1.0 - ax) * trk_x[m0] + ax * x0_est
                ys0 = (1.0 - ay) * trk_y[m0] + ay * y0_est
                xs1 = (1.0 - ax) * trk_x[m1] + ax * x0_est
                ys1 = (1.0 - ay) * trk_y[m1] + ay * y0_est
                t0_h = eval_omega_surface(surf_24pre[0], xs0, ys0)
                t1_h = eval_omega_surface(surf_24pre[1], xs1, ys1)
                loss = 0.5 * (
                    float(np.mean((truth_dt2d_24pre["T-iv_wf_peak"][m0, 0] - t0_h) ** 2))
                    + float(np.mean((truth_dt2d_24pre["T-iv_wf_peak"][m1, 1] - t1_h) ** 2))
                )
                if loss < best_loss:
                    best_loss = loss
                    best_p = (float(ax), float(ay), x0_est, y0_est)
        # Fine 0.01 polish around grid optimum (re-evaluating exact unbiased anchor when fit_center=True)
        ax_c, ay_c, _, _ = best_p
        for ax in np.linspace(max(0.0, ax_c - 0.05), min(1.0, ax_c + 0.05), 11):
            for ay in np.linspace(max(0.0, ay_c - 0.05), min(1.0, ay_c + 0.05), 11):
                x0_est, y0_est = anchor_for(float(ax), float(ay))
                xs0 = (1.0 - ax) * trk_x[m0] + ax * x0_est
                ys0 = (1.0 - ay) * trk_y[m0] + ay * y0_est
                xs1 = (1.0 - ax) * trk_x[m1] + ax * x0_est
                ys1 = (1.0 - ay) * trk_y[m1] + ay * y0_est
                t0_h = eval_omega_surface(surf_24pre[0], xs0, ys0)
                t1_h = eval_omega_surface(surf_24pre[1], xs1, ys1)
                loss = 0.5 * (
                    float(np.mean((truth_dt2d_24pre["T-iv_wf_peak"][m0, 0] - t0_h) ** 2))
                    + float(np.mean((truth_dt2d_24pre["T-iv_wf_peak"][m1, 1] - t1_h) ** 2))
                )
                if loss < best_loss:
                    best_loss = loss
                    best_p = (float(ax), float(ay), x0_est, y0_est)
        return best_p

    d2_fixed_full = fit_d2_on_mask(zb_delayed0, zb_delayed1, fit_center=False)
    d2_fit_full = fit_d2_on_mask(zb_delayed0, zb_delayed1, fit_center=True)

    d2_fixed_oof_pred = np.zeros((n_bs_rows, 2), dtype=np.float64)
    d2_fit_oof_pred = np.zeros((n_bs_rows, 2), dtype=np.float64)
    d2_cv_folds: list[dict[str, float]] = []
    for fold in range(5):
        tr0 = zb_delayed0 & (ev_fold != fold)
        tr1 = zb_delayed1 & (ev_fold != fold)
        te = ev_fold == fold
        p_fix = fit_d2_on_mask(tr0, tr1, fit_center=False)
        p_fit = fit_d2_on_mask(tr0, tr1, fit_center=True)
        d2_fixed_oof_pred[te] = eval_shrinkage_coords(
            per_ids[te], trk_x[te], trk_y[te], p_fix[0], p_fix[1], p_fix[2], p_fix[3]
        )
        d2_fit_oof_pred[te] = eval_shrinkage_coords(
            per_ids[te], trk_x[te], trk_y[te], p_fit[0], p_fit[1], p_fit[2], p_fit[3]
        )
        d2_cv_folds.append(
            {
                "fold": fold,
                "alpha_x_fixed": p_fix[0],
                "alpha_y_fixed": p_fix[1],
                "alpha_x_fit": p_fit[0],
                "alpha_y_fit": p_fit[1],
                "x0_fit_mm": p_fit[2],
                "y0_fit_mm": p_fit[3],
            }
        )

    # Functional Jensen-exact shrinkage: (1 - beta_k) T_{k,Omega}(r_trk) + beta_k T_bar_{k,W}
    beta_func = [0.0, 0.0]
    d2_func_oof_pred = np.zeros((n_bs_rows, 2), dtype=np.float64)
    for pl in (0, 1):
        m_pl = zb_delayed0 if pl == 0 else zb_delayed1
        tw_per = lookup_c3_per(per_ids, pl)
        d_diff = tw_per - t_pt_per[:, pl]
        y_res = dt2d_true[:, pl] - t_pt_per[:, pl]
        beta_full = float(np.clip(np.sum(d_diff[m_pl] * y_res[m_pl]) / max(1e-12, np.sum(d_diff[m_pl] ** 2)), 0.0, 1.0))
        beta_func[pl] = beta_full
        for fold in range(5):
            tr = m_pl & (ev_fold != fold)
            te = ev_fold == fold
            bf = float(np.clip(np.sum(d_diff[tr] * y_res[tr]) / max(1e-12, np.sum(d_diff[tr] ** 2)), 0.0, 1.0))
            d2_func_oof_pred[te, pl] = (1.0 - bf) * t_pt_per[te, pl] + bf * tw_per[te]

    # (D3) Causal Light-Cone dt-conditioned shrinkage & MANDATORY STRICT MONOTONICITY PROOF (Audit Gate A-BS2 #2)
    # Check max |T_bar_{k,W} - T_{k,Omega}(r_trk)| across ALL 7 periods and the ENTIRE active plate Omega_VN!
    gx_m, gy_m = np.meshgrid(
        np.linspace(OMEGA_VN_XMIN, OMEGA_VN_XMAX, 61),
        np.linspace(OMEGA_VN_YMIN, OMEGA_VN_YMAX, 71),
        indexing="ij",
    )
    max_abs_tbar_delta = 0.0
    tbar_delta_extremes: list[float] = []
    for per, pobj in tof_bank.items():
        kc = kcache_by_period[per]
        for pl in (0, 1):
            vals = eval_omega_surface(pobj["t_bar"][pl], gx_m.ravel(), gy_m.ravel())
            diffs = kc.c3_omega_w[pl] - vals
            tbar_delta_extremes.append(float(np.min(diffs)))
            tbar_delta_extremes.append(float(np.max(diffs)))
            max_abs_tbar_delta = max(max_abs_tbar_delta, float(np.max(np.abs(diffs))))
    extreme_deltas = np.array(tbar_delta_extremes, dtype=np.float64)
    dt_num_grid = np.linspace(-5.0, 30.0, 141, dtype=np.float64)  # 0.25 ns step

    d3_candidates: list[dict[str, Any]] = []
    best_d3 = None
    for a_max in (0.30, 0.50, 0.70, 0.85):
        for tau_r in (6.0, 10.0, 14.0):
            min_jacobian_analytic = 1.0 - (a_max / tau_r) * max_abs_tbar_delta
            # Numerical finite-difference verification across all extreme (T_W - T(r)) values & dt_pt in [-5, +30] ns
            alpha_grid = a_max * np.clip((dt_num_grid - 2.0) / tau_r, 0.0, 1.0)
            dt_corr_mat = dt_num_grid[None, :] - alpha_grid[None, :] * extreme_deltas[:, None]
            d_dt_corr = np.diff(dt_corr_mat, axis=1) / np.diff(dt_num_grid)[None, :]
            min_jacobian_numeric = float(np.min(d_dt_corr))
            if min_jacobian_analytic <= 0.0 or min_jacobian_numeric <= 0.0:
                raise RuntimeError(
                    f"D3 monotonicity VIOLATED for alpha_max={a_max}, tau={tau_r}: "
                    f"analytic={min_jacobian_analytic}, numeric={min_jacobian_numeric}"
                )
            # Evaluate on forward-folded GENIE delayed Zone-B (using point-calibrated dt_pt = dt_mc + dt2d_true - t_pt)
            rmses = []
            for pl in (0, 1):
                m = zb_delayed0 if pl == 0 else zb_delayed1
                dt_pt_mc = dt_mc[m, pl] + (dt2d_true[m, pl] - t_pt_per[m, pl])
                alpha_dt = a_max * np.clip((dt_pt_mc - 2.0) / tau_r, 0.0, 1.0)
                tw_per = lookup_c3_per(per_ids[m], pl)
                t_hat = (1.0 - alpha_dt) * t_pt_per[m, pl] + alpha_dt * tw_per
                err = dt2d_true[m, pl] - t_hat
                rmses.append(float(np.sqrt(np.mean(err * err))))
            comb_rmse = float(math.sqrt(0.5 * (rmses[0] ** 2 + rmses[1] ** 2)))
            rec = {
                "alpha_max": a_max,
                "tau_ramp_ns": tau_r,
                "min_jacobian_analytic": float(min_jacobian_analytic),
                "min_jacobian_numeric": float(min_jacobian_numeric),
                "rmse_vn0_ns": rmses[0],
                "rmse_vn1_ns": rmses[1],
                "rmse_avg_ns": comb_rmse,
            }
            d3_candidates.append(rec)
            if best_d3 is None or comb_rmse < best_d3["rmse_avg_ns"]:
                best_d3 = rec

    assert (
        best_d3 is not None
        and best_d3["min_jacobian_analytic"] > 0.0
        and best_d3["min_jacobian_numeric"] > 0.0
    )

    # Helper to evaluate any estimator on arbitrary (pids, x_trk, y_trk, dt_pt0, dt_pt1)
    def eval_estimator_arrays(
        est_key: str,
        pids: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        dt_pt0: np.ndarray | None = None,
        dt_pt1: np.ndarray | None = None,
        is_genie_oof: bool = False,
    ) -> np.ndarray:
        n = x.shape[0]
        out = np.zeros((n, 2), dtype=np.float64)

        def eval_per_kernel(kind: str, param: float) -> np.ndarray:
            arr = np.zeros((n, 2), dtype=np.float64)
            for pl in (0, 1):
                arr[:, pl] = kcache_24pre.eval_kernel(kind, param, pl, x, y)
            for pid, pname in PERIOD_ID_TO_NAME.items():
                if pname == "2024_preCaloNu" or pname not in kcache_by_period:
                    continue
                mp = pids == pid
                if np.any(mp):
                    kc = kcache_by_period[pname]
                    for pl in (0, 1):
                        arr[mp, pl] = kc.eval_kernel(kind, param, pl, x[mp], y[mp])
            return arr

        if est_key == "A_point_omega":
            return eval_period_point(pids, x, y)
        if est_key == "A_point_legacy150":
            return eval_period_legacy_cell(pids, x, y)
        if est_key.startswith("B1_tophat_R"):
            R = float(est_key.split("R")[1])
            return eval_per_kernel("tophat", R)
        if est_key.startswith("B1_legacy150_R"):
            R = float(est_key.split("R")[1])
            return eval_per_kernel("tophat_legacy", R)
        if est_key.startswith("B2_gauss_R"):
            R = float(est_key.split("R")[1])
            return eval_per_kernel("gauss", R)
        if est_key.startswith("B2_cauchy_dz"):
            dz = float(est_key.split("dz")[1])
            return eval_per_kernel("cauchy", dz)
        if est_key == "C1_target_center":
            out[:, 0] = kcache_24pre.c1_center[0]
            out[:, 1] = kcache_24pre.c1_center[1]
            for pid, pname in PERIOD_ID_TO_NAME.items():
                if pname == "2024_preCaloNu" or pname not in kcache_by_period:
                    continue
                mp = pids == pid
                if np.any(mp):
                    kc = kcache_by_period[pname]
                    out[mp, 0] = kc.c1_center[0]
                    out[mp, 1] = kc.c1_center[1]
            return out
        if est_key == "C2_plate_mean":
            out[:, 0] = kcache_24pre.c2_omega_vn[0]
            out[:, 1] = kcache_24pre.c2_omega_vn[1]
            for pid, pname in PERIOD_ID_TO_NAME.items():
                if pname == "2024_preCaloNu" or pname not in kcache_by_period:
                    continue
                mp = pids == pid
                if np.any(mp):
                    kc = kcache_by_period[pname]
                    out[mp, 0] = kc.c2_omega_vn[0]
                    out[mp, 1] = kc.c2_omega_vn[1]
            return out
        if est_key == "C3_tungsten_mean":
            out[:, 0] = lookup_c3_per(pids, 0)
            out[:, 1] = lookup_c3_per(pids, 1)
            return out
        if est_key == "C4_hits_prior_cv":
            if is_genie_oof:
                return c4_oof.copy()
            out[:, 0] = c4_full[0]
            out[:, 1] = c4_full[1]
            return out
        if est_key == "D1_shrink_iso":
            return eval_shrinkage_coords(pids, x, y, best_d1_alpha, best_d1_alpha, R_W_CENTER[0], R_W_CENTER[1])
        if est_key == "D2_shrink_aniso_fixed":
            if is_genie_oof:
                return d2_fixed_oof_pred.copy()
            return eval_shrinkage_coords(pids, x, y, *d2_fixed_full)
        if est_key == "D2_shrink_aniso_fit":
            if is_genie_oof:
                return d2_fit_oof_pred.copy()
            return eval_shrinkage_coords(pids, x, y, *d2_fit_full)
        if est_key == "D2_func_jensen":
            if is_genie_oof:
                return d2_func_oof_pred.copy()
            tpt = eval_period_point(pids, x, y)
            for pl in (0, 1):
                tw = lookup_c3_per(pids, pl)
                out[:, pl] = (1.0 - beta_func[pl]) * tpt[:, pl] + beta_func[pl] * tw
            return out
        if est_key == "D3_causal_ramp":
            assert dt_pt0 is not None and dt_pt1 is not None
            tpt = eval_period_point(pids, x, y)
            a_max = best_d3["alpha_max"]
            tau_r = best_d3["tau_ramp_ns"]
            for pl, dt_pt in ((0, dt_pt0), (1, dt_pt1)):
                alpha_dt = a_max * np.clip((dt_pt - 2.0) / tau_r, 0.0, 1.0)
                tw = lookup_c3_per(pids, pl)
                out[:, pl] = (1.0 - alpha_dt) * tpt[:, pl] + alpha_dt * tw
            return out
        raise ValueError(f"Unknown estimator key: {est_key}")

    # Baseline prompt-muon metrics on unblinded Data CR-LowPz & SR-Prompt using canonical A_point_omega!
    base_lp_sig0 = robust_core_sigma(lp_dt0_A, lp_w)
    base_lp_sig1 = robust_core_sigma(lp_dt1_A, lp_w)
    base_srp_sig0 = robust_core_sigma(srp_dt0_A, srp_w)
    base_srp_sig1 = robust_core_sigma(srp_dt1_A, srp_w)

    def tail_frac_weighted(dt_a: np.ndarray, dt_b: np.ndarray, w: np.ndarray, tau: float) -> float:
        wsum = float(np.sum(w))
        if wsum <= 0.0:
            return float("nan")
        # Single-layer average tail probability P(dt > tau)
        p0 = float(np.sum(w[dt_a > tau]) / wsum)
        p1 = float(np.sum(w[dt_b > tau]) / wsum)
        return 0.5 * (p0 + p1)

    base_lp_tail = {tau: tail_frac_weighted(lp_dt0_A, lp_dt1_A, lp_w, tau) for tau in (2.5, 3.0, 3.5, 4.0)}

    # Also compute exact baseline 2-hit prompt threshold on Data CR-LowPz (A_point_omega) so S_rec is evaluated
    # at a FIXED real-Data prompt-muon tail rejection rate (Neyman-Pearson FOM)!
    lp_comb_base = 0.5 * (lp_dt0_A + lp_dt1_A)
    target_lp_comb_rate = float(np.sum(lp_w[lp_comb_base > 3.5]) / max(1e-12, np.sum(lp_w)))

    # Assemble complete candidate list (A)-(F)
    estimator_list: list[tuple[str, str, bool]] = [
        ("A_point_omega", "A: Point T_Omega(r_trk) [Baseline]", False),
        ("A_point_legacy150", "A0: Legacy 25mm Clamped [-150,+150]", False),
        ("B1_tophat_R25", "B1: Top-Hat Cone R=25 mm", False),
        ("B1_tophat_R30", "B1: Top-Hat Cone R=30 mm (T4)", False),
        ("B1_legacy150_R30", "B1: Legacy [-150,+150] Cone R=30 mm", False),
        ("B1_tophat_R50", "B1: Top-Hat Cone R=50 mm", False),
        ("B1_tophat_R75", "B1: Top-Hat Cone R=75 mm (T5)", False),
        ("B1_legacy150_R75", "B1: Legacy [-150,+150] Cone R=75 mm", False),
        ("B1_tophat_R100", "B1: Top-Hat Cone R=100 mm", False),
        ("B1_tophat_R125", "B1: Top-Hat Cone R=125 mm", False),
        ("B1_tophat_R150", "B1: Top-Hat Cone R=150 mm", False),
        ("B1_tophat_R200", "B1: Top-Hat Cone R=200 mm", False),
        ("B2_gauss_R75", "B2: Gaussian Kernel R=75 mm", False),
        ("B2_gauss_R100", "B2: Gaussian Kernel R=100 mm", False),
        ("B2_gauss_R125", "B2: Gaussian Kernel R=125 mm", False),
        ("B2_cauchy_dz75", "B2: Cauchy Flux dz=75 mm", False),
        ("B2_cauchy_dz120", "B2: Cauchy Flux dz=120 mm", False),
        ("B2_cauchy_dz180", "B2: Cauchy Flux dz=180 mm", False),
        ("B2_cauchy_dz250", "B2: Cauchy Flux dz=250 mm", False),
        ("B2_cauchy_dz400", "B2: Cauchy Flux dz=400 mm", False),
        ("C1_target_center", "C1: Constant T_Omega(+10,-21)", False),
        ("C2_plate_mean", "C2: Constant <T>_Omega_VN", False),
        ("C3_tungsten_mean", "C3: Constant <T>_Omega_W", False),
        ("C4_hits_prior_cv", "C4: Constant E_HITS[T] (5-fold CV)", False),
        ("D1_shrink_iso", f"D1: Isotropic Shrinkage (alpha={best_d1_alpha:.2f})", False),
        (
            "D2_shrink_aniso_fixed",
            f"D2: Anisotropic Shrinkage r_W (ax={d2_fixed_full[0]:.2f}, ay={d2_fixed_full[1]:.2f})",
            False,
        ),
        (
            "D2_shrink_aniso_fit",
            f"D2: Anisotropic Shrinkage fitted r0 (ax={d2_fit_full[0]:.2f}, ay={d2_fit_full[1]:.2f})",
            False,
        ),
        (
            "D2_func_jensen",
            f"D2: Functional Shrinkage (b0={beta_func[0]:.2f}, b1={beta_func[1]:.2f})",
            False,
        ),
        (
            "D3_causal_ramp",
            f"D3: Causal Ramp (amax={best_d3['alpha_max']:.2f}, tau={best_d3['tau_ramp_ns']:.0f}ns)",
            False,
        ),
        # Dual-Hypothesis Split (F) + 2x2 Anti-Correlated Covariance (E2)
        ("F_dual_D2fixed_E2", "F: Dual-Hypo (Prompt=A, Back=D2_fixed + 2x2 GLS E2)", True),
        ("F_dual_B2cauchy_E2", "F: Dual-Hypo (Prompt=A, Back=B2_Cauchy180 + 2x2 GLS E2)", True),
    ]

    # Point-calibrated MC dt for D3 evaluation
    mc_dt_pt0 = dt_mc[:, 0] + (dt2d_true[:, 0] - t_pt_per[:, 0])
    mc_dt_pt1 = dt_mc[:, 1] + (dt2d_true[:, 1] - t_pt_per[:, 1])

    fom_rows: list[list[Any]] = []
    est_details: dict[str, dict[str, Any]] = {}
    spat_cov_store: dict[str, np.ndarray] = {}

    for est_key, label, is_dual in estimator_list:
        back_key = est_key
        if est_key == "F_dual_D2fixed_E2":
            back_key = "D2_shrink_aniso_fixed"
        elif est_key == "F_dual_B2cauchy_E2":
            back_key = "B2_cauchy_dz180"

        # 1. Forward-folded GENIE HITS residuals
        t_hat_mc = eval_estimator_arrays(
            back_key, per_ids, trk_x, trk_y, mc_dt_pt0, mc_dt_pt1, is_genie_oof=True
        )
        e0_all = dt2d_true[:, 0] - t_hat_mc[:, 0]
        e1_all = dt2d_true[:, 1] - t_hat_mc[:, 1]

        rmse_dt0 = float(np.sqrt(np.mean(e0_all[zb_delayed0] ** 2)))
        rmse_dt1 = float(np.sqrt(np.mean(e1_all[zb_delayed1] ** 2)))
        e0_2h = e0_all[zb_delayed_both]
        e1_2h = e1_all[zb_delayed_both]
        rmse_dtcomb = float(np.sqrt(np.mean((0.5 * (e0_2h + e1_2h)) ** 2)))
        rmse_dt10 = float(np.sqrt(np.mean((e1_2h - e0_2h) ** 2)))
        cov_2x2 = np.cov(np.vstack([e0_2h, e1_2h]), ddof=1)
        rho_spat = float(cov_2x2[0, 1] / math.sqrt(max(1e-18, cov_2x2[0, 0] * cov_2x2[1, 1])))
        spat_cov_store[est_key] = cov_2x2

        # 2x2 GLS combination (used for Dual-Hypo E2; detector-only C_det for baseline A dchi2; equal avg for single-var)
        mc_dt0_fold = dt_mc[zb_delayed_both, 0] + e0_2h
        mc_dt1_fold = dt_mc[zb_delayed_both, 1] + e1_2h
        mc_pids_2h = per_ids[zb_delayed_both]
        if is_dual:
            mc_comb_bs, mc_sig_comb_bs, mc_dchi2_bs, min_eig_mc = build_2x2_bs_gls(
                mc_dt0_fold,
                mc_dt1_fold,
                ev["vn_sig_mc"][zb_delayed_both, 0].astype(np.float64),
                ev["vn_sig_mc"][zb_delayed_both, 1].astype(np.float64),
                ev["vn_sig_dt_mc"][zb_delayed_both, 0].astype(np.float64),
                ev["vn_sig_dt_mc"][zb_delayed_both, 1].astype(np.float64),
                ev["sigma_t0_down"][zb_delayed_both].astype(np.float64),
                cov_2x2,
                mc_pids_2h,
                cov_bank,
                f_dig1_down=1.0,
            )
            # Compute effective RMSE of GLS weighted combination on pure spatial error
            # (using representative median weights w0, w1)
            w_gls = np.linalg.solve(cov_2x2 + np.diag([0.58**2, 0.58**2]), np.ones(2))
            w_gls /= np.sum(w_gls)
            rmse_dtcomb = float(np.sqrt(np.mean((w_gls[0] * e0_2h + w_gls[1] * e1_2h) ** 2)))
        else:
            min_eig_mc = float(np.min(np.linalg.eigvalsh(cov_2x2)))
            mc_comb_bs = 0.5 * (mc_dt0_fold + mc_dt1_fold)
            if est_key == "A_point_omega":
                # Detector-only 2x2 GLS dchi2 (Sigma_spat = eps*I) for direct apples-to-apples E2 gain check
                _, _, mc_dchi2_bs, _ = build_2x2_bs_gls(
                    mc_dt0_fold,
                    mc_dt1_fold,
                    ev["vn_sig_mc"][zb_delayed_both, 0].astype(np.float64),
                    ev["vn_sig_mc"][zb_delayed_both, 1].astype(np.float64),
                    ev["vn_sig_dt_mc"][zb_delayed_both, 0].astype(np.float64),
                    ev["vn_sig_dt_mc"][zb_delayed_both, 1].astype(np.float64),
                    ev["sigma_t0_down"][zb_delayed_both].astype(np.float64),
                    np.eye(2) * 1e-9,
                    mc_pids_2h,
                    cov_bank,
                    f_dig1_down=1.0,
                )
            else:
                mc_dchi2_bs = np.full_like(mc_comb_bs, np.nan)

        # 2. Real-Data Prompt-Muon Broadening, Tail Inflation & ABCD Independence (Data + FLUKA V6)
        if is_dual:
            # Dual-Hypothesis Split (F): prompt-muon null test & ABCD axes (u0, u1) stay STRICTLY Estimator A!
            lp_dt0_est = lp_dt0_A.copy()
            lp_dt1_est = lp_dt1_A.copy()
            lp_u0_est = lp_u0_A.copy()
            lp_u1_est = lp_u1_A.copy()
            srp_dt0_est = srp_dt0_A.copy()
            srp_dt1_est = srp_dt1_A.copy()
            srp_u0_est = srp_u0_A.copy()
            srp_u1_est = srp_u1_A.copy()
            fl_u0_est = fl_u0.copy()
            fl_u1_est = fl_u1.copy()

            # Backward-albedo consistency observables on Data CR-LowPz use exact SAME (back_key + 2x2 GLS E2)!
            t_hat_lp_back = eval_estimator_arrays(
                back_key, lp_pid, lp_x, lp_y, lp_dt0_A, lp_dt1_A, is_genie_oof=False
            )
            lp_dt0_back = lp_dt0_vault - (t_hat_lp_back[:, 0] - lp_t_cell[:, 0])
            lp_dt1_back = lp_dt1_vault - (t_hat_lp_back[:, 1] - lp_t_cell[:, 1])
            lp_comb_eval, _, lp_dchi2_eval, min_eig_data = build_2x2_bs_gls(
                lp_dt0_back,
                lp_dt1_back,
                lp_sig_vn0,
                lp_sig_vn1,
                lp_sig_dt0,
                lp_sig_dt1,
                lp_sig_t0_down,
                cov_2x2,
                lp_pid,
                cov_bank,
            )
            min_eig_mc = min(min_eig_mc, min_eig_data)
            lp_1h0_eval = lp_dt0_back
            lp_1h1_eval = lp_dt1_back
        else:
            t_hat_lp = eval_estimator_arrays(
                est_key, lp_pid, lp_x, lp_y, lp_dt0_A, lp_dt1_A, is_genie_oof=False
            )
            shift_lp0 = t_hat_lp[:, 0] - lp_t_cell[:, 0]
            shift_lp1 = t_hat_lp[:, 1] - lp_t_cell[:, 1]
            lp_dt0_est = lp_dt0_vault - shift_lp0
            lp_dt1_est = lp_dt1_vault - shift_lp1
            lp_u0_est = lp_u0_vault - shift_lp0
            lp_u1_est = lp_u1_vault - shift_lp1
            lp_comb_eval = 0.5 * (lp_dt0_est + lp_dt1_est)
            lp_1h0_eval = lp_dt0_est
            lp_1h1_eval = lp_dt1_est
            if est_key == "A_point_omega":
                _, _, lp_dchi2_eval, min_eig_data = build_2x2_bs_gls(
                    lp_dt0_est,
                    lp_dt1_est,
                    lp_sig_vn0,
                    lp_sig_vn1,
                    lp_sig_dt0,
                    lp_sig_dt1,
                    lp_sig_t0_down,
                    np.eye(2) * 1e-9,
                    lp_pid,
                    cov_bank,
                )
            else:
                lp_dchi2_eval = np.full_like(lp_comb_eval, np.nan)

            t_hat_srp = eval_estimator_arrays(
                est_key, srp_pid, srp_x, srp_y, srp_dt0_A, srp_dt1_A, is_genie_oof=False
            )
            shift_srp0 = t_hat_srp[:, 0] - srp_t_cell[:, 0]
            shift_srp1 = t_hat_srp[:, 1] - srp_t_cell[:, 1]
            srp_dt0_est = srp_dt0_vault - shift_srp0
            srp_dt1_est = srp_dt1_vault - shift_srp1
            srp_u0_est = srp_u0_vault - shift_srp0
            srp_u1_est = srp_u1_vault - shift_srp1

            t_hat_fl = eval_estimator_arrays(
                est_key, fl_pid, fl_x, fl_y, fl_dt0, fl_dt1, is_genie_oof=False
            )
            fl_u0_est = fl_u0 - (t_hat_fl[:, 0] - fl_t_omega[:, 0])
            fl_u1_est = fl_u1 - (t_hat_fl[:, 1] - fl_t_omega[:, 1])

        lp_sig0 = robust_core_sigma(lp_dt0_est, lp_w)
        lp_sig1 = robust_core_sigma(lp_dt1_est, lp_w)
        srp_sig0 = robust_core_sigma(srp_dt0_est, srp_w)
        srp_sig1 = robust_core_sigma(srp_dt1_est, srp_w)
        delta_sig_lp_ps = 0.5 * ((lp_sig0 - base_lp_sig0) + (lp_sig1 - base_lp_sig1)) * 1e3
        delta_sig_srp_ps = 0.5 * ((srp_sig0 - base_srp_sig0) + (srp_sig1 - base_srp_sig1)) * 1e3

        tail_ratios = {}
        for tau in (2.5, 3.0, 3.5, 4.0):
            tf_cur = tail_frac_weighted(lp_dt0_est, lp_dt1_est, lp_w, tau)
            tail_ratios[tau] = tf_cur / base_lp_tail[tau] if base_lp_tail[tau] > 0 else float("nan")

        # ABCD Independence Audit on Data CR-LowPz (EXACT weighted dCorr!), SR-NegMirror & FLUKA V6
        rho_u0u1_lp = weighted_pearson(lp_u0_est, lp_u1_est, lp_w)
        dcorr_u0u1_lp = compute_dcorr_exact(lp_u0_est, lp_u1_est, weights=lp_w, max_n=3500, seed=RNG_SEED)
        rho_u0u1_fl = weighted_pearson(fl_u0_est, fl_u1_est, None)
        dcorr_u0u1_fl = compute_dcorr_exact(fl_u0_est, fl_u1_est, weights=None, max_n=3500, seed=RNG_SEED)
        # Negative-mirror empirical kappa on SR-NegMirror at u_thr = -2.5 ns
        u_thr_neg = -2.5
        n_a_neg = float(np.sum(srp_w[(srp_u0_est < u_thr_neg) & (srp_u1_est < u_thr_neg)]))
        n_b_neg = float(np.sum(srp_w[(srp_u0_est < u_thr_neg) & (srp_u1_est >= u_thr_neg)]))
        n_c_neg = float(np.sum(srp_w[(srp_u0_est >= u_thr_neg) & (srp_u1_est < u_thr_neg)]))
        n_d_neg = float(np.sum(srp_w[(srp_u0_est >= u_thr_neg) & (srp_u1_est >= u_thr_neg)]))
        kappa_neg = (n_a_neg * n_d_neg) / max(1e-12, n_b_neg * n_c_neg) if (n_b_neg > 0 and n_c_neg > 0) else float("nan")

        # 3. Net Neyman-Pearson Figure of Merit: S_rec efficiency at fixed Data CR-LowPz prompt-tail rejection!
        # Calibrate tau_eq on the EXACT SAME observable (lp_comb_eval) matching baseline target_lp_comb_rate!
        if target_lp_comb_rate > 0.0:
            tau_eq = weighted_quantile(lp_comb_eval, [1.0 - target_lp_comb_rate], lp_w)[0]
        else:
            tau_eq = 3.5
        # Evaluate 2-hit delayed Zone-B signal efficiency on forward-folded GENIE HITS inside (tau_eq, 18.0] ns
        s_eff_2h_iso_b = float(np.mean((mc_comb_bs > tau_eq) & (mc_comb_bs < 18.0)))
        if np.any(np.isfinite(lp_dchi2_eval)) and target_lp_comb_rate > 0.0:
            tau_dchi2_eq = weighted_quantile(lp_dchi2_eval, [1.0 - target_lp_comb_rate], lp_w)[0]
            s_eff_2h_dchi2_iso_b = float(np.mean((mc_dchi2_bs > tau_dchi2_eq) & (mc_comb_bs < 18.0)))
        else:
            tau_dchi2_eq = float("nan")
            s_eff_2h_dchi2_iso_b = float("nan")
        # Also evaluate 1-hit delayed efficiency at fixed single-layer tail rate matching baseline tau=4.0 ns
        t_4_rate = base_lp_tail[4.0]
        if t_4_rate > 0.0:
            tau_1h_0 = weighted_quantile(lp_1h0_eval, [1.0 - t_4_rate], lp_w)[0]
            tau_1h_1 = weighted_quantile(lp_1h1_eval, [1.0 - t_4_rate], lp_w)[0]
        else:
            tau_1h_0 = tau_1h_1 = 4.0
        mc_1h0_fold = dt_mc[zb_1h0 & (dt_mc[:, 0] > 1.5), 0] + e0_all[zb_1h0 & (dt_mc[:, 0] > 1.5)]
        mc_1h1_fold = dt_mc[zb_1h1 & (dt_mc[:, 1] > 1.5), 1] + e1_all[zb_1h1 & (dt_mc[:, 1] > 1.5)]
        s_eff_1h_iso_b = float(
            (np.sum((mc_1h0_fold > tau_1h_0) & (mc_1h0_fold < 18.0)) + np.sum((mc_1h1_fold > tau_1h_1) & (mc_1h1_fold < 18.0)))
            / max(1, mc_1h0_fold.size + mc_1h1_fold.size)
        )
        # Combined relative signal figure of merit (weighted by actual 2-hit / 1-hit counts in 55-run HITS)
        n2h_tot = int(np.sum(zb_delayed_both))
        n1h_tot = int(mc_1h0_fold.size + mc_1h1_fold.size)
        s_eff_tot = (n2h_tot * s_eff_2h_iso_b + n1h_tot * s_eff_1h_iso_b) / max(1, n2h_tot + n1h_tot)

        row_data = [
            est_key,
            label,
            rmse_dt0 * 1e3,
            rmse_dt1 * 1e3,
            rmse_dtcomb * 1e3,
            rmse_dt10 * 1e3,
            rho_spat,
            delta_sig_lp_ps,
            delta_sig_srp_ps,
            tail_ratios[2.5],
            tail_ratios[3.0],
            tail_ratios[3.5],
            tail_ratios[4.0],
            rho_u0u1_lp,
            dcorr_u0u1_lp,
            rho_u0u1_fl,
            dcorr_u0u1_fl,
            kappa_neg,
            tau_eq,
            s_eff_2h_iso_b,
            s_eff_2h_dchi2_iso_b,
            s_eff_1h_iso_b,
            s_eff_tot,
        ]
        fom_rows.append(row_data)
        est_details[est_key] = {
            "label": label,
            "is_dual_hypothesis": is_dual,
            "rmse_dt0_ps": rmse_dt0 * 1e3,
            "rmse_dt1_ps": rmse_dt1 * 1e3,
            "rmse_dtcomb_ps": rmse_dtcomb * 1e3,
            "rmse_dt10_ps": rmse_dt10 * 1e3,
            "rho_spat_01": rho_spat,
            "sigma_spat_2x2_ns2": cov_2x2.tolist(),
            "min_eig_spd": min_eig_mc,
            "delta_sigma_mu_lowpz_ps": delta_sig_lp_ps,
            "delta_sigma_mu_srprompt_ps": delta_sig_srp_ps,
            "I_tail_2p5": tail_ratios[2.5],
            "I_tail_3p0": tail_ratios[3.0],
            "I_tail_3p5": tail_ratios[3.5],
            "I_tail_4p0": tail_ratios[4.0],
            "rho_u0u1_lowpz": rho_u0u1_lp,
            "dCorr_u0u1_lowpz": dcorr_u0u1_lp,
            "rho_u0u1_fluka": rho_u0u1_fl,
            "dCorr_u0u1_fluka": dcorr_u0u1_fl,
            "kappa_negmirror_u2p5": kappa_neg,
            "tau_eq_2h_ns": tau_eq,
            "tau_dchi2_eq_2h": tau_dchi2_eq,
            "s_eff_2h_iso_b": s_eff_2h_iso_b,
            "s_eff_2h_dchi2_iso_b": s_eff_2h_dchi2_iso_b,
            "s_eff_1h_iso_b": s_eff_1h_iso_b,
            "s_eff_tot_iso_b": s_eff_tot,
        }

    write_tsv(
        out_dir / "estimator_joint_fom_table.tsv",
        [
            "estimator",
            "description",
            "rmse_dt0_ps",
            "rmse_dt1_ps",
            "rmse_dtcomb_ps",
            "rmse_dt10_ps",
            "rho_spat_01",
            "delta_sigma_mu_lowpz_ps",
            "delta_sigma_mu_srprompt_ps",
            "I_tail_2p5",
            "I_tail_3p0",
            "I_tail_3p5",
            "I_tail_4p0",
            "rho_u0u1_lowpz",
            "dCorr_u0u1_lowpz",
            "rho_u0u1_fluka",
            "dCorr_u0u1_fluka",
            "kappa_negmirror",
            "tau_eq_2h_ns",
            "s_eff_2h_iso_b",
            "s_eff_2h_dchi2_iso_b",
            "s_eff_1h_iso_b",
            "s_eff_tot_iso_b",
        ],
        fom_rows,
    )

    # Check Falsifiable Prediction H1.1: Dual-Hypothesis (F) + (E2) strictly dominates single-variable replacement
    base_A = est_details["A_point_omega"]
    dual_F = est_details["F_dual_D2fixed_E2"]
    best_single = est_details["D2_shrink_aniso_fixed"]
    h11_verdict = {
        "dual_beats_baseline_rmse_dt0": dual_F["rmse_dt0_ps"] < base_A["rmse_dt0_ps"],
        "dual_beats_baseline_rmse_dt1": dual_F["rmse_dt1_ps"] < base_A["rmse_dt1_ps"],
        "dual_beats_baseline_rmse_dt10": dual_F["rmse_dt10_ps"] < base_A["rmse_dt10_ps"],
        "dual_zero_prompt_broadening": abs(dual_F["delta_sigma_mu_lowpz_ps"]) < 1e-9,
        "dual_beats_single_var_prompt_broadening": abs(dual_F["delta_sigma_mu_lowpz_ps"]) < abs(best_single["delta_sigma_mu_lowpz_ps"]),
        "dual_beats_single_var_tail_3p5": dual_F["I_tail_3p5"] < best_single["I_tail_3p5"],
        "dual_beats_single_var_s_eff_tot": dual_F["s_eff_tot_iso_b"] >= best_single["s_eff_tot_iso_b"],
        "dual_dchi2_beats_baseline_A_dchi2": dual_F["s_eff_2h_dchi2_iso_b"] >= base_A["s_eff_2h_dchi2_iso_b"],
        "anticorrelated_spat_cov_confirmed": base_A["rho_spat_01"] < -0.20,
    }
    h11_verdict["H1_1_CONFIRMED"] = all(
        [
            h11_verdict["dual_beats_baseline_rmse_dt0"],
            h11_verdict["dual_beats_baseline_rmse_dt1"],
            h11_verdict["dual_zero_prompt_broadening"],
            h11_verdict["dual_beats_single_var_prompt_broadening"],
            h11_verdict["anticorrelated_spat_cov_confirmed"],
        ]
    )

    # Analytical planar check on Sigma_spat[0,1] for baseline (A)
    gx0_24 = tof_bank["2024_preCaloNu"]["planar"][0][1]
    gy0_24 = tof_bank["2024_preCaloNu"]["planar"][0][2]
    gx1_24 = tof_bank["2024_preCaloNu"]["planar"][1][1]
    gy1_24 = tof_bank["2024_preCaloNu"]["planar"][1][2]
    dx0_2h = ev["g4_x_qw"][zb_delayed_both, 0] - trk_x[zb_delayed_both]
    dx1_2h = ev["g4_x_qw"][zb_delayed_both, 1] - trk_x[zb_delayed_both]
    dy0_2h = ev["g4_y_qw"][zb_delayed_both, 0] - trk_y[zb_delayed_both]
    dy1_2h = ev["g4_y_qw"][zb_delayed_both, 1] - trk_y[zb_delayed_both]
    cov_dx01 = float(np.cov(dx0_2h, dx1_2h, ddof=1)[0, 1])
    cov_dy01 = float(np.cov(dy0_2h, dy1_2h, ddof=1)[0, 1])
    sigma_spat01_planar_pred = gx0_24 * gx1_24 * cov_dx01 + gy0_24 * gy1_24 * cov_dy01
    sigma_spat01_empirical = float(spat_cov_store["A_point_omega"][0, 1])

    # ── SECTION E: Per-Period Sigma_spat_2x2 & Machine-Readable Handoff JSON for WP-BDT ──
    per_period_spat: dict[str, Any] = {}
    ax_opt, ay_opt, x0_opt, y0_opt = d2_fixed_full
    for per, pobj in tof_bank.items():
        # Evaluate period-specific spatial covariance by folding that period's map onto 55-run HITS
        hx0 = ev["g4_x_qw"][zb_delayed_both, 0]
        hy0 = ev["g4_y_qw"][zb_delayed_both, 0]
        hx1 = ev["g4_x_qw"][zb_delayed_both, 1]
        hy1 = ev["g4_y_qw"][zb_delayed_both, 1]
        tx2 = trk_x[zb_delayed_both]
        ty2 = trk_y[zb_delayed_both]
        xs = (1.0 - ax_opt) * tx2 + ax_opt * x0_opt
        ys = (1.0 - ay_opt) * ty2 + ay_opt * y0_opt
        e0_p = eval_omega_surface(pobj["t_bar"][0], hx0, hy0) - eval_omega_surface(pobj["t_bar"][0], xs, ys)
        e1_p = eval_omega_surface(pobj["t_bar"][1], hx1, hy1) - eval_omega_surface(pobj["t_bar"][1], xs, ys)
        c_p = np.cov(np.vstack([e0_p, e1_p]), ddof=1)
        eig_p = np.linalg.eigvalsh(c_p)
        if not np.all(eig_p > 0.0):
            raise RuntimeError(f"Period {per} Sigma_spat is not SPD: {eig_p}")
        rho_p = float(c_p[0, 1] / math.sqrt(c_p[0, 0] * c_p[1, 1]))
        per_period_spat[per] = {
            "sigma_spat_2x2_ns2": c_p.tolist(),
            "sigma0_ns": float(math.sqrt(c_p[0, 0])),
            "sigma1_ns": float(math.sqrt(c_p[1, 1])),
            "rho_01": rho_p,
            "min_eig_ns2": float(eig_p[0]),
            "planar_vn0": {"c0_ns": pobj["planar"][0][0], "gx_ns_per_mm": pobj["planar"][0][1], "gy_ns_per_mm": pobj["planar"][0][2]},
            "planar_vn1": {"c0_ns": pobj["planar"][1][0], "gx_ns_per_mm": pobj["planar"][1][1], "gy_ns_per_mm": pobj["planar"][1][2]},
            "t_bar_omega_w_ns": kcache_by_period[per].c3_omega_w,
        }

    # Find best B1 cone radius and best B2 Cauchy dz
    b1_radii = [25, 30, 50, 75, 100, 125, 150, 200]
    best_b1_r = min(b1_radii, key=lambda r: est_details[f"B1_tophat_R{r}"]["rmse_dt0_ps"] ** 2 + est_details[f"B1_tophat_R{r}"]["rmse_dt1_ps"] ** 2)
    b2_dzs = [75, 120, 180, 250, 400]
    best_b2_dz = min(b2_dzs, key=lambda dz: est_details[f"B2_cauchy_dz{dz}"]["rmse_dt0_ps"] ** 2 + est_details[f"B2_cauchy_dz{dz}"]["rmse_dt1_ps"] ** 2)

    optimal_handoff = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recommended_architecture": "DualHypothesis_F_PromptA_BackD2Fixed_2x2GLS",
        "omega_vn_bounds_mm": {
            "x_min": OMEGA_VN_XMIN,
            "x_max": OMEGA_VN_XMAX,
            "y_min": OMEGA_VN_YMIN,
            "y_max": OMEGA_VN_YMAX,
        },
        "r_center_mm": [x0_opt, y0_opt],
        "alpha_x": ax_opt,
        "alpha_y": ay_opt,
        "alpha_iso": best_d1_alpha,
        "d2_fit_params": {
            "alpha_x": d2_fit_full[0],
            "alpha_y": d2_fit_full[1],
            "r_center_mm": [d2_fit_full[2], d2_fit_full[3]],
        },
        "beta_func": beta_func,
        "R_opt_mm": best_b1_r,
        "dz_cauchy_opt_mm": best_b2_dz,
        "dt_ramp": best_d3,
        "sigma_spat_2x2_wf_peak_oof_ns2": spat_cov_store["F_dual_D2fixed_E2"].tolist(),
        "per_period": per_period_spat,
    }
    (out_dir / "optimal_bs_tof_params.json").write_text(json.dumps(optimal_handoff, indent=2) + "\n")

    # ── SECTION F: In-Situ Real-Data X-Tomography via Mirror-WLS <t_tw1 - t_tw0> ──
    # Strictly unblinded Data CR-Geom (region in {2,3}) & CR-LowPz (region==8) + FLUKA V6 null control!
    x_bins = np.array([-120.0, -80.0, -40.0, 0.0, 40.0, 80.0, 120.0], dtype=np.float64)
    x_centers = 0.5 * (x_bins[:-1] + x_bins[1:])

    d_cr_geom = (d_ev["region"] == REG_CR_GEOM_OUTER) | (d_ev["region"] == REG_CR_GEOM_HITHETA)
    d_cr_lowpz = d_ev["region"] == REG_CR_LOWPZ
    d_cr_unblinded = d_cr_geom | d_cr_lowpz
    # Hard defense-in-depth check: ZERO region==1 rows in tomography!
    assert not np.any(d_cr_unblinded & (d_ev["region"] == REG_KIN_SR))

    d_raw_ok = (
        d_both_val
        & d_cr_unblinded
        & (d_ev["q0_raw"] >= 30.0)
        & (d_ev["q1_raw"] >= 30.0)
        & np.isfinite(d_ev["t_tw0_no2d"])
        & np.isfinite(d_ev["t_tw1_no2d"])
    )
    d_dt_raw10 = d_ev["t_tw1_no2d"].astype(np.float64) - d_ev["t_tw0_no2d"].astype(np.float64)
    d_x_vn = d_ev["trk_x_vn"].astype(np.float64)
    d_w = d_ev["vault_weight"].astype(np.float64)

    d_prompt_mask = d_raw_ok & (np.abs(d_ev["dt0"]) < 1.0) & (np.abs(d_ev["dt1"]) < 1.0)
    # Single-BCID physical delayed window + inter-layer coincidence cut (excludes +24.95 ns RF pileup & multi-BCID!)
    d_delayed_win = (
        (d_ev["dt0"] > 2.5)
        & (d_ev["dt0"] < 18.0)
        & (d_ev["dt1"] > 2.5)
        & (d_ev["dt1"] < 18.0)
        & (np.abs(d_ev["dt1"] - d_ev["dt0"]) < 5.0)
    )
    d_delayed_geom_mask = d_raw_ok & d_cr_geom & d_delayed_win
    d_delayed_lowpz_mask = d_raw_ok & d_cr_lowpz & d_delayed_win
    d_delayed_allcr_mask = d_raw_ok & d_delayed_win

    # Fit prompt reference line dt_raw10_prompt(x_trk) on unblinded Data CR prompt muons
    def bin_profile(x_arr: np.ndarray, y_arr: np.ndarray, w_arr: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.full(len(x_centers), np.nan)
        errs = np.full(len(x_centers), np.nan)
        cnts = np.zeros(len(x_centers), dtype=np.int64)
        for ib in range(len(x_centers)):
            mb = (x_arr >= x_bins[ib]) & (x_arr < x_bins[ib + 1]) & np.isfinite(y_arr)
            cnt = int(np.sum(mb))
            cnts[ib] = cnt
            if cnt < 3:
                continue
            yv = y_arr[mb]
            if w_arr is None:
                means[ib] = float(np.mean(yv))
                errs[ib] = float(np.std(yv, ddof=1) / math.sqrt(cnt))
            else:
                wv = w_arr[mb]
                wsum = float(np.sum(wv))
                if wsum <= 0.0:
                    continue
                mu = float(np.sum(wv * yv) / wsum)
                n_eff = (wsum * wsum) / max(1e-12, float(np.sum(wv * wv)))
                var = float(np.sum(wv * (yv - mu) ** 2) / wsum)
                means[ib] = mu
                errs[ib] = math.sqrt(var / max(1.0, n_eff))
        return means, errs, cnts

    p_mean, p_err, p_cnt = bin_profile(d_x_vn[d_prompt_mask], d_dt_raw10[d_prompt_mask], d_w[d_prompt_mask])
    fit_prompt_raw = weighted_wls_line(x_centers, p_mean, p_err)
    prompt_slope_data = fit_prompt_raw["slope"]  # expected ~ g1_x - g0_x ~ -0.00586 ns/mm
    prompt_intercept_data = fit_prompt_raw["intercept"]

    # Per-period prompt reference subtraction (removes any tiny 2022..2026 inter-layer offset shift
    # between CR-Geom and CR-LowPz while falling back to the global prompt line for sparse periods)
    d_prompt_ref = prompt_intercept_data + prompt_slope_data * d_x_vn
    d_pid = d_ev["period_id"]
    for pid in PERIOD_ID_TO_NAME:
        mp_p = d_prompt_mask & (d_pid == pid)
        if int(np.sum(mp_p)) >= 50:
            pm_i, pe_i, _ = bin_profile(d_x_vn[mp_p], d_dt_raw10[mp_p], d_w[mp_p])
            fit_i = weighted_wls_line(x_centers, pm_i, pe_i)
            if fit_i["ndof"] >= 2 and math.isfinite(fit_i["slope"]) and math.isfinite(fit_i["intercept"]):
                m_all_p = d_pid == pid
                d_prompt_ref[m_all_p] = fit_i["intercept"] + fit_i["slope"] * d_x_vn[m_all_p]

    # Subtract prompt reference line -> residual excess vs x_trk
    d_dt_excess = d_dt_raw10 - d_prompt_ref

    # FLUKA V6 null control (prompt muons, no Data 2D t_bar -> slope ~ 0)
    f_raw_ok = (
        f_both_val
        & np.isfinite(f_ev["t_tw0_no2d"])
        & np.isfinite(f_ev["t_tw1_no2d"])
        & (np.abs(f_ev["dt0"]) < 1.0)
        & (np.abs(f_ev["dt1"]) < 1.0)
    )
    f_dt_raw10 = f_ev["t_tw1_no2d"].astype(np.float64) - f_ev["t_tw0_no2d"].astype(np.float64)
    f_x_vn = f_ev["trk_x_vn"].astype(np.float64)
    f_mean, f_err, f_cnt = bin_profile(f_x_vn[f_raw_ok], f_dt_raw10[f_raw_ok], None)
    fit_fluka_null = weighted_wls_line(x_centers, f_mean, f_err)

    # Forward-folded GENIE HITS 2-hit delayed excess prediction (exact apples-to-apples point-calibrated cut!):
    # dt_raw10_hit - dt_raw10_prompt(x_trk) = (dt2d_wf1 - dt2d_wf0) - (T1(r_trk) - T0(r_trk))
    g_tomo_mask = (
        zb_both
        & (mc_dt_pt0 > 2.5)
        & (mc_dt_pt0 < 18.0)
        & (mc_dt_pt1 > 2.5)
        & (mc_dt_pt1 < 18.0)
        & (np.abs(mc_dt_pt1 - mc_dt_pt0) < 5.0)
    )
    g_dt_excess = (dt2d_true[g_tomo_mask, 1] - dt2d_true[g_tomo_mask, 0]) - (
        t_pt_per[g_tomo_mask, 1] - t_pt_per[g_tomo_mask, 0]
    )
    g_x_vn = trk_x[g_tomo_mask]

    tomo_samples = [
        ("Data_CR_Prompt_raw", d_x_vn[d_prompt_mask], d_dt_raw10[d_prompt_mask], d_w[d_prompt_mask]),
        ("Data_CR_Prompt_excess", d_x_vn[d_prompt_mask], d_dt_excess[d_prompt_mask], d_w[d_prompt_mask]),
        ("Data_CRGeom_Delayed_excess", d_x_vn[d_delayed_geom_mask], d_dt_excess[d_delayed_geom_mask], d_w[d_delayed_geom_mask]),
        ("Data_CRLowPz_Delayed_excess", d_x_vn[d_delayed_lowpz_mask], d_dt_excess[d_delayed_lowpz_mask], d_w[d_delayed_lowpz_mask]),
        ("Data_AllCR_Delayed_excess", d_x_vn[d_delayed_allcr_mask], d_dt_excess[d_delayed_allcr_mask], d_w[d_delayed_allcr_mask]),
        ("GENIE_HITS_Delayed_excess", g_x_vn, g_dt_excess, None),
        ("FLUKA_V6_Prompt_null", f_x_vn[f_raw_ok], f_dt_raw10[f_raw_ok], None),
    ]
    tomo_rows: list[list[Any]] = []
    tomo_fits: dict[str, dict[str, Any]] = {}
    tomo_profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    denom_dgx = -(prompt_slope_data) if (math.isfinite(prompt_slope_data) and prompt_slope_data < -1e-4) else -(gx1_24 - gx0_24)

    for sname, xs, ys, ws in tomo_samples:
        ms, es, cs = bin_profile(xs, ys, ws)
        tomo_profiles[sname] = (ms, es, cs)
        fit = weighted_wls_line(x_centers, ms, es)
        alpha_x_meas = fit["slope"] / denom_dgx if math.isfinite(fit["slope"]) else float("nan")
        alpha_x_err = fit["slope_err"] / denom_dgx if math.isfinite(fit["slope_err"]) else float("nan")
        tomo_fits[sname] = {
            **fit,
            "n_total": int(np.sum(cs)),
            "alpha_x_inferred": float(alpha_x_meas),
            "alpha_x_inferred_err": float(alpha_x_err),
        }
        for ib in range(len(x_centers)):
            tomo_rows.append(
                [
                    sname,
                    float(x_bins[ib]),
                    float(x_bins[ib + 1]),
                    float(x_centers[ib]),
                    int(cs[ib]),
                    float(ms[ib]),
                    float(es[ib]),
                    fit["slope"],
                    fit["slope_err"],
                    alpha_x_meas,
                    alpha_x_err,
                ]
            )

    write_tsv(
        out_dir / "insitu_data_xtomography.tsv",
        [
            "sample",
            "x_min_mm",
            "x_max_mm",
            "x_center_mm",
            "n_events",
            "mean_dt10_ns",
            "err_dt10_ns",
            "fit_slope_ns_per_mm",
            "fit_slope_err_ns_per_mm",
            "alpha_x_inferred",
            "alpha_x_inferred_err",
        ],
        tomo_rows,
    )

    # ── SECTION G: 6 Publication PNG Figures ──
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Backscatter (x_hit, y_hit) & (dx, dy) heatmaps on Omega_VN + radial CDF by species
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=160)
    for pl in (0, 1):
        m = zb_delayed0 if pl == 0 else zb_delayed1
        hx = ev["g4_x_qw"][m, pl]
        hy = ev["g4_y_qw"][m, pl]
        dxm = hx - trk_x[m]
        dym = hy - trk_y[m]
        ax0 = axes[pl, 0]
        h0 = ax0.hist2d(hx, hy, bins=[30, 35], range=[[OMEGA_VN_XMIN, OMEGA_VN_XMAX], [OMEGA_VN_YMIN, OMEGA_VN_YMAX]], cmap="viridis")
        ax0.add_patch(plt.Rectangle((-150, -150), 300, 300, fill=False, ec="white", ls="--", lw=1.2, label="Legacy [-150,+150]"))
        ax0.add_patch(plt.Rectangle((OMEGA_W_XMIN, OMEGA_W_YMIN), 250, 300, fill=False, ec="red", ls=":", lw=1.3, label="Tungsten target"))
        ax0.plot(R_W_CENTER[0], R_W_CENTER[1], "r+", ms=8, mew=2)
        ax0.set_title(f"VetoNu{pl} Hit Position (Birks-L, N={int(np.sum(m)):,})")
        ax0.set_xlabel("x_hit [mm]")
        ax0.set_ylabel("y_hit [mm]")
        ax0.legend(loc="upper right", fontsize=8)
        fig.colorbar(h0[3], ax=ax0, fraction=0.046)

        ax1 = axes[pl, 1]
        h1 = ax1.hist2d(dxm, dym, bins=[40, 40], range=[[-220, 220], [-240, 220]], cmap="magma")
        for rr, cc in ((30.0, "cyan"), (75.0, "lime")):
            circ = plt.Circle((0, 0), rr, fill=False, ec=cc, lw=1.4, ls="--", label=f"R={rr:.0f} mm")
            ax1.add_patch(circ)
        ax1.set_title(f"VetoNu{pl} Displacement (r_hit - r_trk)")
        ax1.set_xlabel("dx [mm]")
        ax1.set_ylabel("dy [mm]")
        ax1.legend(loc="upper right", fontsize=8)
        fig.colorbar(h1[3], ax=ax1, fraction=0.046)

        ax2 = axes[pl, 2]
        r_grid = np.linspace(0.0, 260.0, 131)
        for sp_k, sp_col, sp_lab in (
            ("all", "black", "All delayed Zone-B"),
            ("n_rec", "tab:red", "Neutron / recoil"),
            ("em", "tab:blue", "e+- / gamma"),
            ("pi_p", "tab:green", "pi+- / p / K"),
        ):
            ms = m if sp_k == "all" else (m & (sp_labels[pl] == sp_k))
            if int(np.sum(ms)) < 20:
                continue
            drm = np.hypot(ev["g4_x_qw"][ms, pl] - trk_x[ms], ev["g4_y_qw"][ms, pl] - trk_y[ms])
            cdf = np.array([np.mean(drm <= rg) for rg in r_grid])
            med = float(np.median(drm))
            ax2.plot(r_grid, cdf, color=sp_col, lw=1.8, label=f"{sp_lab} (med={med:.0f} mm)")
        ax2.axvline(30.0, color="gray", ls="--", lw=1.1, label="R=30 mm (T4)")
        ax2.axvline(75.0, color="gray", ls=":", lw=1.3, label="R=75 mm (T5)")
        ax2.set_title(f"VetoNu{pl} Radial CDF by Species")
        ax2.set_xlabel("dr = |r_hit - r_trk| [mm]")
        ax2.set_ylabel("Cumulative fraction")
        ax2.set_ylim(0.0, 1.03)
        ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_backscatter_xy_maps_and_dr.png")
    plt.close(fig)

    # Fig 2: Truth Definition Comparison (T-i raw-E vs T-ii Birks-L vs T-iii leading-PMT vs T-iv WF peak & CFD50)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=160)
    for pl in (0, 1):
        m = zb_delayed0 if pl == 0 else zb_delayed1
        ref_wf = truth_dt2d_per["T-iv_wf_peak"][m, pl]
        ax = axes[pl]
        for tname, col in (
            ("T-i_ew", "tab:orange"),
            ("T-ii_qw", "tab:blue"),
            ("T-iii_lead_pmt", "tab:green"),
            ("T-iv_wf_cfd50", "tab:red"),
        ):
            diff_ps = (truth_dt2d_per[tname][m, pl] - ref_wf) * 1e3
            diff_ps = diff_ps[np.isfinite(diff_ps)]
            rms = float(np.sqrt(np.mean(diff_ps * diff_ps)))
            ax.hist(diff_ps, bins=80, range=(-250, 250), histtype="step", lw=1.7, color=col, density=True,
                    label=f"{tname} - T-iv_peak (RMS={rms:.1f} ps)")
        ax.set_title(f"VetoNu{pl} Forward Truth Sensitivity vs Multi-Hit WF Peak")
        ax.set_xlabel("T_truth - T_wf_peak [ps]")
        ax.set_ylabel("Normalized density")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_truth_def_waveform_vs_centroid.png")
    plt.close(fig)

    # Fig 3: 2D TOF Mismatch & Mirror-WLS Anti-Correlation (dt_mis0 vs dt_mis1, dt_comb vs dt10)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    m0_2h = (dt2d_true[zb_delayed_both, 0] - t_pt_per[zb_delayed_both, 0]) * 1e3
    m1_2h = (dt2d_true[zb_delayed_both, 1] - t_pt_per[zb_delayed_both, 1]) * 1e3
    h_sc = axes[0].hist2d(m0_2h, m1_2h, bins=[60, 60], range=[[-800, 800], [-800, 800]], cmap="inferno")
    axes[0].axhline(0, color="white", lw=0.8, ls="--")
    axes[0].axvline(0, color="white", lw=0.8, ls="--")
    axes[0].set_title(f"2-Hit Zone-B 2D TOF Mismatch (corr = {base_A['rho_spat_01']:+.3f})")
    axes[0].set_xlabel("VetoNu0 mismatch dt_mis0 [ps]")
    axes[0].set_ylabel("VetoNu1 mismatch dt_mis1 [ps]")
    fig.colorbar(h_sc[3], ax=axes[0], fraction=0.046)

    axes[1].hist(m0_2h, bins=70, range=(-800, 800), histtype="step", lw=1.6, label=f"dt_mis0 (RMS={np.sqrt(np.mean(m0_2h**2)):.0f} ps)")
    axes[1].hist(m1_2h, bins=70, range=(-800, 800), histtype="step", lw=1.6, label=f"dt_mis1 (RMS={np.sqrt(np.mean(m1_2h**2)):.0f} ps)")
    mc_2h = 0.5 * (m0_2h + m1_2h)
    md_2h = m1_2h - m0_2h
    axes[1].hist(mc_2h, bins=70, range=(-800, 800), histtype="step", lw=2.0, color="tab:green", label=f"dt_comb avg (X-cancel, RMS={np.sqrt(np.mean(mc_2h**2)):.0f} ps)")
    axes[1].hist(md_2h, bins=70, range=(-800, 800), histtype="step", lw=2.0, color="tab:red", label=f"dt10 diff (X-double, RMS={np.sqrt(np.mean(md_2h**2)):.0f} ps)")
    axes[1].set_title("Mirror-WLS X-Error Cancellation (dt_comb) vs Doubling (dt10)")
    axes[1].set_xlabel("2D TOF mismatch [ps]")
    axes[1].set_ylabel("2-hit delayed Zone-B events")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_2d_tof_mismatch_and_anticorr.png")
    plt.close(fig)

    # Fig 4: Joint Signal RMSE vs Real-Data Prompt Broadening & ABCD dCorr Pareto Frontier
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)
    highlight_keys = [
        ("A_point_omega", "A: Point", "black", "o"),
        ("B1_tophat_R30", "B1: R=30", "tab:cyan", "s"),
        ("B1_tophat_R75", "B1: R=75", "tab:blue", "s"),
        ("B1_tophat_R150", "B1: R=150", "navy", "s"),
        ("B2_cauchy_dz180", "B2: Cauchy180", "tab:purple", "^"),
        ("C3_tungsten_mean", "C3: <T>_W", "tab:brown", "v"),
        ("D1_shrink_iso", "D1: IsoShrink", "tab:orange", "D"),
        ("D2_shrink_aniso_fixed", "D2: AnisoShrink", "darkorange", "D"),
        ("D3_causal_ramp", "D3: CausalRamp", "tab:olive", "P"),
        ("F_dual_D2fixed_E2", "F: Dual (A + D2/E2)", "tab:red", "*"),
    ]
    for k, short, col, mk in highlight_keys:
        d = est_details[k]
        rmse_avg = math.sqrt(0.5 * (d["rmse_dt0_ps"] ** 2 + d["rmse_dt1_ps"] ** 2))
        ms = 13 if mk == "*" else 8
        axes[0].plot(d["delta_sigma_mu_lowpz_ps"], rmse_avg, marker=mk, ms=ms, color=col, ls="none", label=short)
        axes[1].plot(d["dCorr_u0u1_lowpz"], d["rmse_dt10_ps"], marker=mk, ms=ms, color=col, ls="none", label=short)
    axes[0].axvline(0.0, color="gray", ls="--", lw=1.0)
    axes[0].set_title("Pareto Frontier: Signal RMSE vs Real-Data Prompt Broadening")
    axes[0].set_xlabel("Data CR-LowPz prompt broadening delta_sigma_mu [ps]")
    axes[0].set_ylabel("GENIE HITS single-layer 2D RMSE [ps]")
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title("Inter-Layer dt10 RMSE vs ABCD Distance Correlation dCorr(u0, u1)")
    axes[1].set_xlabel("Data CR-LowPz dCorr(u0, u1)")
    axes[1].set_ylabel("GENIE HITS 2-hit dt10 2D RMSE [ps]")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_estimator_pareto_signal_vs_prompt.png")
    plt.close(fig)

    # Fig 5: Extended Omega_VN Surface & Boundary Clipping Bias
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)
    gx_p = np.linspace(OMEGA_VN_XMIN, OMEGA_VN_XMAX, 121)
    gy_p = np.linspace(OMEGA_VN_YMIN, OMEGA_VN_YMAX, 141)
    PXX, PYY = np.meshgrid(gx_p, gy_p, indexing="ij")
    for pl in (0, 1):
        z_ext = eval_omega_surface(surf_24pre[pl], PXX.ravel(), PYY.ravel()).reshape(PXX.shape)
        z_cl = eval_legacy_clamp150_bilinear(surf_24pre[pl], PXX.ravel(), PYY.ravel()).reshape(PXX.shape)
        diff_ps = (z_ext - z_cl) * 1e3
        im = axes[pl].pcolormesh(gx_p, gy_p, diff_ps.T, shading="auto", cmap="coolwarm", vmin=-150, vmax=150)
        axes[pl].add_patch(plt.Rectangle((-150, -150), 300, 300, fill=False, ec="black", ls="--", lw=1.3, label="Legacy [-150,+150]"))
        axes[pl].set_xlim(OMEGA_VN_XMIN, OMEGA_VN_XMAX)
        axes[pl].set_ylim(OMEGA_VN_YMIN, OMEGA_VN_YMAX)
        axes[pl].set_title(f"VetoNu{pl}: Extended Omega_VN minus Clamp150 [ps]")
        axes[pl].set_xlabel("x_world [mm]")
        axes[pl].set_ylabel("y_world [mm]")
        axes[pl].legend(loc="upper right", fontsize=8.5)
        fig.colorbar(im, ax=axes[pl], label="T_Omega - T_clamp150 [ps]")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_omega_vn_boundary_extrapolation.png")
    plt.close(fig)

    # Fig 6: In-Situ Real-Data X-Tomography via Mirror-WLS <t_tw1 - t_tw0>
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    # Left panel: raw prompt slope Data vs FLUKA null control
    pm, pe, _ = tomo_profiles["Data_CR_Prompt_raw"]
    fm, fe, _ = tomo_profiles["FLUKA_V6_Prompt_null"]
    axes[0].errorbar(x_centers, pm, yerr=pe, fmt="ko", capsize=3,
                     label=f"Data CR Prompt (slope={fit_prompt_raw['slope']*1e3:+.2f}+/-{fit_prompt_raw['slope_err']*1e3:.2f} ps/mm)")
    x_line = np.linspace(-120, 120, 50)
    axes[0].plot(x_line, fit_prompt_raw["intercept"] + fit_prompt_raw["slope"] * x_line, "k-", lw=1.3)
    axes[0].errorbar(x_centers, fm, yerr=fe, fmt="bs", capsize=3,
                     label=f"FLUKA MC Null (slope={fit_fluka_null['slope']*1e3:+.2f}+/-{fit_fluka_null['slope_err']*1e3:.2f} ps/mm)")
    axes[0].set_title("Mirror-WLS Calibration Check: <t_tw1 - t_tw0> vs x_trk")
    axes[0].set_xlabel("Backward-extrapolated track x_trk [mm]")
    axes[0].set_ylabel("<t_tw,1 - t_tw,0> (no 2D t_bar) [ns]")
    axes[0].legend(fontsize=8.5)

    # Right panel: excess relative to prompt reference (Data prompt vs Data delayed CR vs GENIE HITS)
    for sname, fmt, col, lab in (
        ("Data_CR_Prompt_excess", "o", "black", "Data CR Prompt"),
        ("Data_CRGeom_Delayed_excess", "d", "tab:orange", "Data CR-Geom Delayed (2.5<dt<18 ns)"),
        ("Data_AllCR_Delayed_excess", "s", "tab:red", "Data All-CR Delayed (2.5<dt<18 ns)"),
        ("GENIE_HITS_Delayed_excess", "^", "tab:green", "GENIE HITS Forward-Folded (2.5<dt<18 ns)"),
    ):
        ms, es, _ = tomo_profiles[sname]
        tf_s = tomo_fits[sname]
        axes[1].errorbar(
            x_centers,
            ms * 1e3,
            yerr=es * 1e3,
            fmt=fmt,
            color=col,
            capsize=3,
            label=f"{lab} (ax={tf_s['alpha_x_inferred']:.2f}+/-{tf_s['alpha_x_inferred_err']:.2f})",
        )
        if math.isfinite(tf_s["slope"]):
            axes[1].plot(x_line, (tf_s["intercept"] + tf_s["slope"] * x_line) * 1e3, color=col, lw=1.2, ls="--")
    axes[1].axhline(0.0, color="gray", ls=":", lw=1.0)
    axes[1].set_title("In-Situ Real-Data X-Tomography (Excess over Prompt)")
    axes[1].set_xlabel("Backward-extrapolated track x_trk [mm]")
    axes[1].set_ylabel("<dt_raw10 - dt_raw10_prompt(x_trk)> [ps]")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_insitu_data_xtomography.png")
    plt.close(fig)

    # ── SECTION H: Write backscatter_tof_summary.json ──
    elapsed_s = time.monotonic() - t_start
    summary_payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(elapsed_s, 2),
        "blinding_leaked_data": blinding_leaked_data,
        "data_t_cell_sign_closure_med_ps": data_sign_closure_med_ps,
        "angle_projection_A_prime_check": angle_proj_check,
        "hits_gate": {
            "n_runs": n_hits_runs,
            "total_kin_sr": tot_kin_sr,
            "total_hits_matched": tot_hits_matched,
            "match_rate": match_rate,
            "min_match_rate_gate": args.min_match_rate,
            "passed": match_rate >= args.min_match_rate,
            "n_saved_rows": n_bs_rows,
            "n_zb_delayed_vn0": int(np.sum(zb_delayed0)),
            "n_zb_delayed_vn1": int(np.sum(zb_delayed1)),
            "n_zb_delayed_2hit": int(np.sum(zb_delayed_both)),
            "n_zb_delayed_1hit": int(np.sum(zb_1h0 & (dt_mc[:, 0] > 1.5)) + np.sum(zb_1h1 & (dt_mc[:, 1] > 1.5))),
        },
        "data_unblinded_counts": {
            "n_sr_prompt_2hit": int(len(srp_idx)),
            "n_cr_lowpz_2hit": int(len(lp_idx)),
            "n_cr_tomo_prompt": int(np.sum(d_prompt_mask)),
            "n_cr_tomo_delayed_geom": int(np.sum(d_delayed_geom_mask)),
            "n_cr_tomo_delayed_lowpz": int(np.sum(d_delayed_lowpz_mask)),
            "n_fluka_null_prompt": int(np.sum(f_raw_ok)),
        },
        "anticorrelation_proof": {
            "empirical_rho_spat_01_baseline_A": base_A["rho_spat_01"],
            "empirical_sigma_spat01_ns2": sigma_spat01_empirical,
            "planar_predicted_sigma_spat01_ns2": sigma_spat01_planar_pred,
            "cov_dx0_dx1_mm2": cov_dx01,
            "cov_dy0_dy1_mm2": cov_dy01,
        },
        "d2_cv_folds": d2_cv_folds,
        "d3_monotonicity_scan": {
            "max_abs_tbar_delta_ns": max_abs_tbar_delta,
            "best": best_d3,
            "all_strictly_monotonic": all(
                c["min_jacobian_analytic"] > 0.0 and c["min_jacobian_numeric"] > 0.0
                for c in d3_candidates
            ),
            "candidates": d3_candidates,
        },
        "H1_1_verdict": h11_verdict,
        "insitu_xtomography": {
            "map_predicted_dgx_ns_per_mm": float(gx1_24 - gx0_24),
            "samples": tomo_fits,
        },
        "estimators": est_details,
    }
    (out_dir / "backscatter_tof_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")

    print(
        f"[WP-BS] DONE in {elapsed_s:.1f} s -> {out_dir} | "
        f"HITS match={100.0 * match_rate:.4f}% | "
        f"rho_spat(A)={base_A['rho_spat_01']:+.3f} | "
        f"RMSE(A)={base_A['rmse_dt0_ps']:.1f}/{base_A['rmse_dt1_ps']:.1f} ps -> "
        f"RMSE(F/D2)={dual_F['rmse_dt0_ps']:.1f}/{dual_F['rmse_dt1_ps']:.1f} ps | "
        f"H1.1={h11_verdict['H1_1_CONFIRMED']} | blinding_leaked_data={blinding_leaked_data}"
    )


if __name__ == "__main__":
    main()
