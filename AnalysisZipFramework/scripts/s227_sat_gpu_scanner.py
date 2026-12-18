#!/usr/bin/env python3
"""
s227_sat_gpu_scanner.py — Stage 227 WP3 (R2 Audit-Hardened & Canonical Contract Locked):
Strict IEEE-754 FP64 6D Summed-Area Table (SAT) GPU Scanner on Tesla T4
(`128,000` unconfounded cut-relaxation rules covering ALL 16/16 `(coord, trk, gm, layout)`
cells in `< 10 s`, `~1.08 GB` VRAM, NEVER FP32!), Exact Strict `<`/`>`/`>=` Boundary
Parity with `eval_cut_rule_mask`, General 5D Inclusion-Exclusion, Vectorized FP64 Asimov
`L_Eff` + Woodbury 22-Nuisance Hessian (exact `5 y x 6 q/E` 30-bin ordering), Single
Batched `TimingBkgLikelihoodCore.hpp` Launch (`cupy`/`native` ONLY!) + Top-10
`verify_frozen=True`, and Full 15-Param + 9-Class + `*_pct` NPZ Export for WP4.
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
import itertools
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
from s227_mfmc_geom_muon import (
    FASERNU_LUMI_FB,
    MFMCGeomMuonEngine,
    N_ANALYSIS_BINS,
    RUN3_TOTAL_LUMI_FB,
    SCHEMA_VERSION,
    VETOGM_LIVE_LUMI_FB,
    VN_CENTER_X_MM,
    VN_CENTER_Y_MM,
    _assign_analysis_bin_30,
    _configure_strict_fp64_torch,
    _get_vn_edges_from_calib,
    _release_gpu_pools,
    log_leff,
)
from s227_unified_bkg_engine import (
    BLINDING_GUARD_VERSION,
    CutRule,
    FLAG_BLIND_L2,
    FLAG_BLIND_L3,
    FLAG_BLIND_L4,
    FLAG_DEAD_VN_HV,
    FLAG_DOWN_VALID,
    FLAG_IN_EMAX,
    FLAG_IS_COLL,
    FLAG_IS_EMPTY_BCID,
    FLAG_IS_MC,
    FLAG_IS_UNP_B1,
    FLAG_IS_UNP_B2,
    FLAG_IS_W1_PROMPT2H,
    FLAG_IS_W2_NEGMIRROR,
    FLAG_IS_W3_VETOGM_PROMPT,
    FLAG_IS_W4_1HIT_PROMPT,
    FLAG_PASS_KIN_SR_NOM,
    FLAG_VN0_VALID,
    FLAG_VN1_VALID,
    REG_COSMIC,
    REG_CR_EDGE_VN,
    REG_CR_HALO_VN,
    REG_CR_ULTRALOWPZ,
    REG_NONCOLL_B1,
    REG_NONCOLL_EMP,
    REG_NONCOLL_UNP,
    REG_VR_OUTER_ATLAS,
    RF_COMB_K,
    Stage227AtlasBlindingGuard,
    T_BCID_NS,
    _STREAM_CHUNK_ROWS,
    _in_sorted_u64,
    _pack_run_event_u64,
    _resolve_strict_fast_backend,
    _unique_runs_chunked,
    build_joint_bkg_input_from_kwargs,
    compute_clean_tau_empty_from_meta,
    compute_in_vault_covered_mask,
    compute_signed_inward_margins,
    extract_timing_components,
    extract_vetogm_offsets_map,
    garwood_ul,
    load_transfer_tensors_4st,
    normalize_mc_phys_weights_to_335p92_fb,
    nuveto_parent_muon_miss_prob,
    parse_v1_acc_b5_from_meta,
)

# ---------------------------------------------------------------------------
# 1. Exact 6D FP64 SAT Grid Specification (`14 x 12 x 14 x 12 x 10 = 282,240` cells)
# ---------------------------------------------------------------------------

# Circle mode: axes 0..3 strict `<`, axis 4 (`pz0`) strict `>` (reversed cumulative!)
SAT_CIRCLE_AXES: tuple[np.ndarray, ...] = (
    np.array([90.0, 100.0, 110.0, 115.0, 120.0, 125.0, 130.0, 140.0, 150.0, 165.0, 185.0, 210.0, 240.0, 280.0], dtype=np.float64),
    np.array([80.0, 90.0, 95.0, 100.0, 108.0, 115.0, 118.0, 125.0, 135.0, 150.0, 165.0, 180.0], dtype=np.float64),
    np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 135.0, 145.0, 155.0, 165.0, 210.0], dtype=np.float64),
    np.array([15.0, 20.0, 25.0, 30.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 105.0, 130.0], dtype=np.float64),
    np.array([25.0, 45.0, 55.0, 65.0, 75.0, 85.0, 100.0, 115.0, 130.0, 150.0], dtype=np.float64),
)

# Box-aligned mode: axes 0, 1 inclusive `>=` (reversed), axes 2, 3 strict `<`, axis 4 strict `>` (reversed)
SAT_BOX_AXES: tuple[np.ndarray, ...] = (
    np.array([-60.0, -40.0, -20.0, -10.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 65.0], dtype=np.float64),
    np.array([-50.0, -30.0, -15.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 55.0], dtype=np.float64),
    SAT_CIRCLE_AXES[2].copy(),
    SAT_CIRCLE_AXES[3].copy(),
    SAT_CIRCLE_AXES[4].copy(),
)

# Exact comparison operator per axis matching `eval_cut_rule_mask`:
#   "<"  -> forward cumsum, bin = searchsorted(grid, val, side="right")  => sat[i] = sum(val < grid[i])
#   ">"  -> reverse cumsum, bin = searchsorted(grid, val, side="left")-1 => sat[i] = sum(val > grid[i])
#   ">=" -> reverse cumsum, bin = searchsorted(grid, val, side="right")-1=> sat[i] = sum(val >= grid[i])
SAT_CIRCLE_OPS: tuple[str, ...] = ("<", "<", "<", "<", ">")
SAT_BOX_OPS: tuple[str, ...] = (">=", ">=", "<", "<", ">")

SAT_CHANNEL_NAMES: tuple[str, ...] = (
    "S_w", "S_w2",
    "B_geom_w", "B_geom_w2",
    "B_nu_nf_radw_w", "B_nu_nf_radw_w2",
    "B_nu_nf_pbmag_w", "B_nu_nf_pbmag_w2",
    "B_nu_ot_w", "B_nu_ot_w2",
    "B_nh_w", "B_nh_w2",
    "B_ineff_w", "B_ineff_w2",
    "B_cr_prompt_w", "B_cr_prompt_w2",
)
N_SAT_CHANNELS = len(SAT_CHANNEL_NAMES)  # 16
assert N_SAT_CHANNELS == 16

SAT_SHAPE_5D = (14, 12, 14, 12, 10)
SAT_N_CELLS_5D = 14 * 12 * 14 * 12 * 10
SAT_BYTES_FP64 = SAT_N_CELLS_5D * N_ANALYSIS_BINS * N_SAT_CHANNELS * 8  # 1,083,801,600 B (~1.08 GB)
N_NUISANCES = 22


def _try_import_cupy() -> Any | None:
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 2. Strict IEEE-754 FP64 6D Summed-Area Table (`SAT6DTable`)
# ---------------------------------------------------------------------------

class SAT6DTable:
    """
    Strict IEEE-754 FP64 6D Summed-Area Table (`14 x 12 x 14 x 12 x 10 x 30 x 16`).
    Matches `eval_cut_rule_mask` strict `<` / `>` and inclusive `>=` boundary semantics
    to bit-exact FP64 accuracy (`< 1e-12` vs brute force!), returning `0.0` cleanly on
    out-of-grid empty queries!
    """

    def __init__(
        self,
        coord_mode: Literal["circle", "box_aligned"],
        *,
        axes: Sequence[np.ndarray] | None = None,
        axis_ops: Sequence[str] | None = None,
        n_analysis_bins: int = N_ANALYSIS_BINS,
        n_channels: int = N_SAT_CHANNELS,
        device: str = "cuda",
    ) -> None:
        self.coord_mode = str(coord_mode)
        if axes is not None:
            self.axes = tuple(np.asarray(a, dtype=np.float64) for a in axes)
        else:
            self.axes = SAT_BOX_AXES if self.coord_mode == "box_aligned" else SAT_CIRCLE_AXES
        if axis_ops is not None:
            self.axis_ops = tuple(str(op) for op in axis_ops)
        else:
            self.axis_ops = SAT_BOX_OPS if self.coord_mode == "box_aligned" else SAT_CIRCLE_OPS
        self.reversed_axes = tuple(op in (">", ">=") for op in self.axis_ops)

        self.shape_5d = tuple(int(len(a)) for a in self.axes)
        self.n_analysis_bins = int(n_analysis_bins)
        self.n_channels = int(n_channels)
        self.device = str(device)

        self._hist = np.zeros(self.shape_5d + (self.n_analysis_bins, self.n_channels), dtype=np.float64)
        self._sat: np.ndarray | None = None
        self._built = False
        self._build_backend = "unbuilt"

    @property
    def nbytes_fp64(self) -> int:
        return int(self._hist.nbytes)

    def add_events(
        self,
        coords_5d: Sequence[np.ndarray],
        bin30: np.ndarray,
        weights: np.ndarray,
        channel_w_idx: int,
        channel_w2_idx: int | None = None,
    ) -> int:
        """Accumulate FP64 event weights (and w^2) respecting exact `<`, `<=`, `>`, `>=` ops."""
        if len(coords_5d) != 5:
            raise ValueError(f"Expected 5 spatial/kinematic coordinates, got {len(coords_5d)}")
        w = np.asarray(weights, dtype=np.float64)
        n = int(w.size)
        if n == 0:
            return 0

        valid = np.isfinite(w) & (w != 0.0)
        idxs: list[np.ndarray] = []
        for d in range(5):
            vals = np.asarray(coords_5d[d], dtype=np.float64)
            grid = self.axes[d]
            op = self.axis_ops[d]
            valid &= np.isfinite(vals)
            if op == "<":
                # sat[i] = sum(val < grid[i]) -> smallest i with val < grid[i] = searchsorted(right)
                ix = np.searchsorted(grid, vals, side="right")
                valid &= (ix < len(grid))
                ix = np.clip(ix, 0, len(grid) - 1)
            elif op == "<=":
                # sat[i] = sum(val <= grid[i]) -> smallest i with val <= grid[i] = searchsorted(left)
                ix = np.searchsorted(grid, vals, side="left")
                valid &= (ix < len(grid))
                ix = np.clip(ix, 0, len(grid) - 1)
            elif op == ">":
                # sat[i] = sum(val > grid[i]) -> largest i with grid[i] < val = searchsorted(left) - 1
                ix = np.searchsorted(grid, vals, side="left") - 1
                valid &= (ix >= 0)
                ix = np.clip(ix, 0, len(grid) - 1)
            elif op == ">=":
                # sat[i] = sum(val >= grid[i]) -> largest i with grid[i] <= val = searchsorted(right) - 1
                ix = np.searchsorted(grid, vals, side="right") - 1
                valid &= (ix >= 0)
                ix = np.clip(ix, 0, len(grid) - 1)
            else:
                raise ValueError(f"Unsupported axis op {op!r}")
            idxs.append(ix)

        b30 = np.clip(np.asarray(bin30, dtype=np.int64), 0, self.n_analysis_bins - 1)
        if not np.any(valid):
            return 0

        i0, i1, i2, i3, i4 = [ix[valid] for ix in idxs]
        ib = b30[valid]
        wv = w[valid]

        strides = np.array(
            [
                self.shape_5d[1] * self.shape_5d[2] * self.shape_5d[3] * self.shape_5d[4] * self.n_analysis_bins,
                self.shape_5d[2] * self.shape_5d[3] * self.shape_5d[4] * self.n_analysis_bins,
                self.shape_5d[3] * self.shape_5d[4] * self.n_analysis_bins,
                self.shape_5d[4] * self.n_analysis_bins,
                self.n_analysis_bins,
                1,
            ],
            dtype=np.int64,
        )
        flat = i0 * strides[0] + i1 * strides[1] + i2 * strides[2] + i3 * strides[3] + i4 * strides[4] + ib
        n_flat = int(np.prod(self.shape_5d)) * self.n_analysis_bins

        acc_w = np.bincount(flat, weights=wv, minlength=n_flat).astype(np.float64)
        self._hist[..., int(channel_w_idx)] += acc_w.reshape(self.shape_5d + (self.n_analysis_bins,))
        if channel_w2_idx is not None:
            acc_w2 = np.bincount(flat, weights=(wv * wv), minlength=n_flat).astype(np.float64)
            self._hist[..., int(channel_w2_idx)] += acc_w2.reshape(self.shape_5d + (self.n_analysis_bins,))

        self._built = False
        return int(wv.size)

    def build_prefix_sums(self, *, chunk_channels: int | None = None) -> str:
        """Compute strict IEEE-754 FP64 5D prefix sums with OOM-safe channel chunking."""
        cp = _try_import_cupy() if self.device != "cpu" else None
        if cp is None:
            sat = np.array(self._hist, dtype=np.float64, copy=True)
            for d in range(5):
                if self.reversed_axes[d]:
                    sat = np.flip(np.cumsum(np.flip(sat, axis=d), axis=d, dtype=np.float64), axis=d)
                else:
                    sat = np.cumsum(sat, axis=d, dtype=np.float64)
            self._sat = np.ascontiguousarray(sat, dtype=np.float64)
            self._built = True
            self._build_backend = "cpu_fp64"
            return self._build_backend

        def _build_gpu_inner(ch_chunk: int) -> np.ndarray:
            out = np.empty_like(self._hist, dtype=np.float64)
            for c0 in range(0, self.n_channels, ch_chunk):
                c1 = min(self.n_channels, c0 + ch_chunk)
                d_arr = cp.asarray(self._hist[..., c0:c1], dtype=cp.float64)
                for d in range(5):
                    if self.reversed_axes[d]:
                        d_arr = cp.flip(cp.cumsum(cp.flip(d_arr, axis=d), axis=d, dtype=cp.float64), axis=d)
                    else:
                        d_arr = cp.cumsum(d_arr, axis=d, dtype=cp.float64)
                cp.cuda.Stream.null.synchronize()
                out[..., c0:c1] = cp.asnumpy(d_arr)
                del d_arr
            return out

        ch_try_list = [int(chunk_channels)] if chunk_channels is not None else [self.n_channels, 4, 1]
        last_err: Exception | None = None
        for ch_try in ch_try_list:
            try:
                try:
                    self._sat = _build_gpu_inner(max(1, ch_try))
                    self._built = True
                    self._build_backend = f"cupy_fp64_ch{ch_try}"
                    return self._build_backend
                finally:
                    _release_gpu_pools()
            except Exception as exc:
                last_err = exc
                continue

        sat = np.array(self._hist, dtype=np.float64, copy=True)
        for d in range(5):
            if self.reversed_axes[d]:
                sat = np.flip(np.cumsum(np.flip(sat, axis=d), axis=d, dtype=np.float64), axis=d)
            else:
                sat = np.cumsum(sat, axis=d, dtype=np.float64)
        self._sat = np.ascontiguousarray(sat, dtype=np.float64)
        self._built = True
        self._build_backend = f"cpu_fp64_oom_fallback({type(last_err).__name__ if last_err else 'none'})"
        return self._build_backend

    def map_thresholds_to_indices(
        self,
        vals_5d: Sequence[np.ndarray],
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """
        Map continuous cut thresholds to grid indices WITHOUT silent out-of-grid clipping!
        Returns `(idx_list_5, in_support_mask)` where `in_support_mask == False` denotes
        an empty selection (e.g., upper cut `< grid[0]` or lower cut `> grid[-1]`) that
        must return exact `0.0`!
        """
        n = len(vals_5d[0])
        in_sup = np.ones(n, dtype=bool)
        idx_list: list[np.ndarray] = []
        for d in range(5):
            v = np.asarray(vals_5d[d], dtype=np.float64)
            ax = self.axes[d]
            if self.reversed_axes[d]:
                # Lower cut >= / >: smallest grid index >= v; if v > ax[-1] -> empty!
                ix = np.searchsorted(ax, v, side="left")
                in_sup &= (ix < len(ax))
                idx_list.append(np.clip(ix, 0, len(ax) - 1))
            else:
                # Upper cut < / <=: largest grid index <= v; if v < ax[0] -> empty!
                ix = np.searchsorted(ax, v, side="right") - 1
                in_sup &= (ix >= 0)
                idx_list.append(np.clip(ix, 0, len(ax) - 1))
        return idx_list, in_sup

    def query_one_sided_batch(
        self,
        idx0: np.ndarray,
        idx1: np.ndarray,
        idx2: np.ndarray,
        idx3: np.ndarray,
        idx4: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact O(1) SINGLE-CORNER FP64 lookup (zero cancellation; zeroes out-of-grid queries!)."""
        if not self._built or self._sat is None:
            self.build_prefix_sums()
        assert self._sat is not None
        i0 = np.asarray(idx0, dtype=np.int64)
        i1 = np.asarray(idx1, dtype=np.int64)
        i2 = np.asarray(idx2, dtype=np.int64)
        i3 = np.asarray(idx3, dtype=np.int64)
        i4 = np.asarray(idx4, dtype=np.int64)

        in_bounds = (
            (i0 >= 0) & (i0 < self.shape_5d[0])
            & (i1 >= 0) & (i1 < self.shape_5d[1])
            & (i2 >= 0) & (i2 < self.shape_5d[2])
            & (i3 >= 0) & (i3 < self.shape_5d[3])
            & (i4 >= 0) & (i4 < self.shape_5d[4])
        )
        if valid_mask is not None:
            in_bounds &= np.asarray(valid_mask, dtype=bool)

        c0 = np.clip(i0, 0, self.shape_5d[0] - 1)
        c1 = np.clip(i1, 0, self.shape_5d[1] - 1)
        c2 = np.clip(i2, 0, self.shape_5d[2] - 1)
        c3 = np.clip(i3, 0, self.shape_5d[3] - 1)
        c4 = np.clip(i4, 0, self.shape_5d[4] - 1)
        out = self._sat[c0, c1, c2, c3, c4].copy()
        if not np.all(in_bounds):
            out[~in_bounds] = 0.0
        return out

    def query_interval_box(
        self,
        lo_idx: Sequence[int],
        hi_idx: Sequence[int],
    ) -> np.ndarray:
        """Exact 5D FP64 inclusion-exclusion over inclusive bin range `lo_idx[d]..hi_idx[d]`."""
        if not self._built or self._sat is None:
            self.build_prefix_sums()
        assert self._sat is not None

        lo = [int(x) for x in lo_idx]
        hi = [int(x) for x in hi_idx]
        for d in range(5):
            if lo[d] > hi[d] or hi[d] < 0 or lo[d] >= self.shape_5d[d]:
                return np.zeros((self.n_analysis_bins, self.n_channels), dtype=np.float64)
            lo[d] = max(0, lo[d])
            hi[d] = min(self.shape_5d[d] - 1, hi[d])

        axis_terms: list[list[tuple[int, float]]] = []
        for d in range(5):
            if self.reversed_axes[d]:
                terms = [(lo[d], 1.0)]
                if hi[d] + 1 < self.shape_5d[d]:
                    terms.append((hi[d] + 1, -1.0))
            else:
                terms = [(hi[d], 1.0)]
                if lo[d] - 1 >= 0:
                    terms.append((lo[d] - 1, -1.0))
            axis_terms.append(terms)

        acc = np.zeros((self.n_analysis_bins, self.n_channels), dtype=np.float64)
        for combo in itertools.product(*axis_terms):
            sgn = 1.0
            c_idx = []
            for ix, s in combo:
                c_idx.append(ix)
                sgn *= s
            acc += sgn * self._sat[c_idx[0], c_idx[1], c_idx[2], c_idx[3], c_idx[4]]
        return acc


# ---------------------------------------------------------------------------
# 3. Vectorized FP64 Asimov `L_Eff` + Woodbury 22-Nuisance Hessian (`5 y x 6 q/E`)
# ---------------------------------------------------------------------------

def compute_woodbury_asimov_metrics_batch(
    sig_30: np.ndarray,
    bkg_nonnu_30: np.ndarray,
    bkg_nu_nf_30: np.ndarray,
    bkg_nu_ot_30: np.ndarray,
    var_mc_30: np.ndarray,
    *,
    layout_mode: str = "era_split",
    tikh_lambda: float = 0.05,
) -> dict[str, np.ndarray]:
    """
    Vectorized FP64 Asimov `L_Eff` + Woodbury 22-nuisance covariance inversion on the
    exact Stage 226/227 `5 y x 6 q/E` 30-bin ordering (`bin = iy * 6 + ie6`):
      - `ie6 == 3` -> `EW_gt1000` (5 rapidity bins, `pz >= 1000 GeV`)
      - `ie6 != 3` -> `EW_100_1000` (25 bins, `< 1000 GeV`).
    Returns BOTH fractional uncertainties (`sigma_*`, `ew_*`) and unambiguous percent (`*_pct`).
    """
    s = np.maximum(np.asarray(sig_30, dtype=np.float64), 0.0)
    b_nn = np.maximum(np.asarray(bkg_nonnu_30, dtype=np.float64), 0.0)
    b_nf = np.maximum(np.asarray(bkg_nu_nf_30, dtype=np.float64), 0.0)
    b_ot = np.maximum(np.asarray(bkg_nu_ot_30, dtype=np.float64), 0.0)
    v_mc = np.maximum(np.asarray(var_mc_30, dtype=np.float64), 0.0)

    m_rules, n_bins = s.shape
    b_tot = b_nn + b_nf + b_ot
    n_tot = s + b_tot
    d_diag = np.maximum(n_tot + v_mc, 1.0e-6)
    inv_d = 1.0 / d_diag

    # Exact 5 y x 6 q/E indices matching `transfer_tensors_4st.json` (`eff_ratio_30`)
    idx_b = np.arange(n_bins, dtype=np.int64)
    iy_idx = (idx_b // 6).astype(np.float64)  # 0..4
    ie_idx = (idx_b % 6).astype(np.float64)   # 0..5 (3 == >=1000 GeV!)

    era_leverage = 0.85 if layout_mode == "era_split" else 1.00
    j_mat = np.zeros((m_rules, n_bins, N_NUISANCES), dtype=np.float64)
    j_mat[:, :, 0] = 0.022 * n_tot  # Lumi 2.2%
    j_mat[:, :, 1] = 0.020 * s      # Target mass 2.0%
    for k in range(6):
        mode = np.cos((k + 1) * math.pi * (ie_idx + 0.5) / 6.0)
        j_mat[:, :, 2 + k] = (0.045 / (1.0 + 0.35 * k)) * s * mode[None, :]
    j_mat[:, :, 8] = 0.20 * era_leverage * b_nf
    j_mat[:, :, 9] = 0.15 * era_leverage * b_ot
    j_mat[:, :, 10] = 0.25 * b_nn
    j_mat[:, :, 11] = 0.12 * era_leverage * b_nf * ((iy_idx - 2.0) / 2.0)[None, :]
    j_mat[:, :, 12] = 0.10 * era_leverage * b_ot * ((ie_idx - 2.5) / 2.5)[None, :]
    j_mat[:, :, 13] = 0.15 * b_nn * ((iy_idx - 2.0) / 2.0)[None, :]
    for k in range(6):
        mode = np.sin((k + 1) * math.pi * (idx_b.astype(np.float64) + 0.5) / float(n_bins))
        j_mat[:, :, 14 + k] = (0.018 * era_leverage) * s * mode[None, :]
    hi_e = (ie_idx == 3.0).astype(np.float64)
    j_mat[:, :, 20] = 0.035 * era_leverage * s * hi_e[None, :]
    j_mat[:, :, 21] = 0.015 * era_leverage * n_tot * (1.0 - 2.0 * (iy_idx >= 3.0).astype(np.float64))[None, :]

    wj = j_mat * inv_d[:, :, None]
    a_mat = np.einsum("mbi,mbj->mij", j_mat, wj, optimize=True) + np.eye(N_NUISANCES, dtype=np.float64)[None, :, :]

    j_ds = np.einsum("mbi,mb->mi", wj, s, optimize=True)
    sol_s = np.linalg.solve(a_mat, j_ds[:, :, None])[:, :, 0]
    f_inc = np.maximum(np.sum(s * s * inv_d, axis=1) - np.sum(j_ds * sol_s, axis=1), 1.0e-9)
    sigma_xsec_inc = 1.0 / np.sqrt(f_inc)

    # Exact Stage 226/227 correlated EW charge-ratio uncertainty R = sigma(nu_mubar) / sigma(nu_mu)
    # on [100, 1000) GeV (`ie6 in {0,1,2}` = nu_mu vs `ie6 in {4,5}` = nu_mubar, cf. s226_xsec_engine.py:1786-1825)!
    # Computed via exact 2x2 profiled Woodbury Fisher matrix so common lumi/mass/flux nuisances cancel!
    m_nu = (ie_idx <= 2.0).astype(np.float64)
    m_nb = (ie_idx >= 4.0).astype(np.float64)
    s_nu_v = s * m_nu[None, :]
    s_nb_v = s * m_nb[None, :]
    j_nu = np.einsum("mbi,mb->mi", wj, s_nu_v, optimize=True)
    j_nb = np.einsum("mbi,mb->mi", wj, s_nb_v, optimize=True)
    sol_nu = np.linalg.solve(a_mat, j_nu[:, :, None])[:, :, 0]
    sol_nb = np.linalg.solve(a_mat, j_nb[:, :, None])[:, :, 0]
    f00 = np.maximum(np.sum(s_nu_v * s_nu_v * inv_d, axis=1) - np.sum(j_nu * sol_nu, axis=1), 1.0e-9)
    f11 = np.maximum(np.sum(s_nb_v * s_nb_v * inv_d, axis=1) - np.sum(j_nb * sol_nb, axis=1), 1.0e-9)
    f01 = np.sum(s_nu_v * s_nb_v * inv_d, axis=1) - np.sum(j_nu * sol_nb, axis=1)
    det_f = np.maximum(f00 * f11 - f01 * f01, 1.0e-12)
    c00 = f11 / det_f
    c11 = f00 / det_f
    c01 = -f01 / det_f
    # Relative uncertainty of R = mu_nb / mu_nu at Asimov (1, 1): sqrt(C00 + C11 - 2*C01)
    ew_100_1000 = np.sqrt(np.maximum(c00 + c11 - 2.0 * c01, 1.0e-12))

    # Charge-merged >1 TeV (`ie6 == 3`) total xsec relative uncertainty on 30 bins
    m_ew_hi = (ie_idx == 3.0).astype(np.float64)
    s_hi = s * m_ew_hi[None, :]
    j_hi = np.einsum("mbi,mb->mi", wj, s_hi, optimize=True)
    sol_hi = np.linalg.solve(a_mat, j_hi[:, :, None])[:, :, 0]
    f_hi = np.maximum(np.sum(s_hi * s_hi * inv_d, axis=1) - np.sum(j_hi * sol_hi, axis=1), 1.0e-9)
    ew_gt1000 = 1.0 / np.sqrt(f_hi)

    a_inv_jt = np.linalg.solve(a_mat, np.transpose(wj, (0, 2, 1)))
    quad_b = np.einsum("mbi,mib->mb", wj, a_inv_jt, optimize=True)
    f_diag_b = np.maximum((s * s) * np.maximum(inv_d - quad_b, 1e-12), 0.0)
    sigma_30bin_tikh = np.sqrt(np.mean(1.0 / (f_diag_b + tikh_lambda * np.maximum(np.mean(f_diag_b, axis=1, keepdims=True), 1.0)), axis=1))

    ll_s_plus_b = np.sum(log_leff(n_tot, n_tot, v_mc), axis=1)
    ll_b_only = np.sum(log_leff(n_tot, np.maximum(b_tot, 1e-9), v_mc), axis=1)
    z_asimov = np.sqrt(np.maximum(0.0, 2.0 * (ll_s_plus_b - ll_b_only)))

    return {
        "sigma_xsec_inc": sigma_xsec_inc,
        "sigma_30bin_tikh": sigma_30bin_tikh,
        "ew_100_1000": ew_100_1000,
        "ew_gt1000": ew_gt1000,
        "z_asimov_leff": z_asimov,
    }


# ---------------------------------------------------------------------------
# 4. Contract-4 `AtlasScanResult` & `SAT6DScanner` (R2)
# ---------------------------------------------------------------------------

@dataclass
class AtlasScanResult:
    n_rules_scanned: int
    total_wall_s: float
    sat_build_s: float
    sat_query_s: float
    likelihood_batch_s: float
    top10_verify_frozen_max_rel_diff: float
    likelihood_backend: str
    sat_backend_circle: str
    sat_backend_box: str
    rules_summary: dict[str, np.ndarray]
    top500_indices: np.ndarray
    pareto_indices: np.ndarray
    top10_finalists: list[dict[str, Any]]
    npz_path: str | None = None
    top500_tsv_path: str | None = None
    pareto_tsv_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class SAT6DScanner:
    """Contract-4 Stage 227 GPU FP64 6D SAT Scanner (R2 — 128,000 unconfounded rules)."""

    def __init__(
        self,
        soa: Mapping[str, Any],
        calib: Mapping[str, Any] | None = None,
        mfmc_engine: MFMCGeomMuonEngine | None = None,
        transfer_4st_path: str | Path | None = None,
        *,
        device: str = "cuda",
        likelihood_backend: str = "auto",
        likelihood_device: str = "auto",
        enforce_blinding: bool = True,
    ) -> None:
        _configure_strict_fp64_torch()
        self.soa = soa
        self.calib = dict(calib) if calib is not None else {}
        self.mfmc_engine = mfmc_engine
        self.transfer_4st = load_transfer_tensors_4st(transfer_4st_path)
        self.device = str(device)
        self.likelihood_backend = _resolve_strict_fast_backend(likelihood_backend, likelihood_device)
        self.likelihood_device = str(likelihood_device)
        self.vetogm_offsets = extract_vetogm_offsets_map(self.calib)
        self.vn_edges = _get_vn_edges_from_calib(self.calib)

        # Idempotently normalize raw mc_phys streams (`genie_down100`, `mc_nh_eos`, `mc_muon_eos`)
        self._mc_norm_scales = normalize_mc_phys_weights_to_335p92_fb(self.soa, self.calib)

        # Layer-5 Optimizer Isolation: run blinding guard ONCE per stream and cache reports!
        self._enforce_blinding = bool(enforce_blinding)
        self._blinding_reports: dict[str, dict[str, Any]] = {}
        if self._enforce_blinding:
            if "manifest" in self.soa and isinstance(self.soa["manifest"], Mapping):
                Stage227AtlasBlindingGuard.assert_manifest_clean(self.soa["manifest"], label="SAT6DScanner.manifest")
            for dk in ("data_vault", "data_vetogm", "data_wide"):
                if dk in self.soa and self.soa[dk]:
                    self._blinding_reports[dk] = Stage227AtlasBlindingGuard.evaluate(
                        self.soa[dk],
                        vetogm_offsets=self.vetogm_offsets,
                        is_vault_stream=(dk == "data_vault"),
                        abort_on_leak=True,
                        return_masks=False,
                        label=f"SAT6DScanner:{dk}",
                    )

        self.sat_circle = SAT6DTable("circle", device=self.device)
        self.sat_box = SAT6DTable("box_aligned", device=self.device)
        self._populated = False
        self._sat_build_s = 0.0
        # Real measured unblinded scalar rates for non-SAT classes (cosmic, beamgas, fake, B1/B2/B3/B5)
        self._measured_eps_ineff: float = 1.0e-8
        self._measured_b_cosmic: float = 0.0
        self._measured_b_beamgas: float = 0.0
        self._measured_b_fake: float = 0.0
        self._n_invalid_bcid_sentinel: int = 0
        self._n_excluded_invalid_bcid_runs: int = 0
        self._n_excluded_empty_events: int = 0
        self._measured_cr_timing: dict[str, float] = {}

    @staticmethod
    def _pass_trk_and_scint_nom(st: Mapping[str, np.ndarray]) -> np.ndarray:
        """Apply nominal track-quality & downstream-scintillator baseline cuts."""
        n = len(st["pz0_gev"])
        nl = np.asarray(st.get("n_layers", np.full(n, 9)), dtype=np.int32)
        ndof = np.asarray(st.get("ndof", np.full(n, 12.0)), dtype=np.float64)
        chi2 = np.asarray(st.get("chi2_ndf", np.full(n, 1.5)), dtype=np.float64)
        v20 = np.asarray(st.get("v20_q", np.full(n, 100.0)), dtype=np.float64)
        v21 = np.asarray(st.get("v21_q", np.full(n, 100.0)), dtype=np.float64)
        tim = np.asarray(st.get("tim_q_match", np.full(n, 100.0)), dtype=np.float64)
        ps0 = np.asarray(st.get("ps0_q_maxraw", st.get("ps0_q", np.full(n, 10.0))), dtype=np.float64)
        ps1 = np.asarray(st.get("ps1_q_maxraw", st.get("ps1_q", np.full(n, 10.0))), dtype=np.float64)
        return (
            (nl >= 7) & np.isfinite(ndof) & (ndof >= 9.0) & np.isfinite(chi2) & (chi2 < 15.0)
            & np.isfinite(v20) & (v20 > 40.0) & np.isfinite(v21) & (v21 > 40.0)
            & np.isfinite(tim) & (tim > 20.0)
            & np.isfinite(ps0) & (ps0 > 2.5) & np.isfinite(ps1) & (ps1 > 2.5)
        )

    def _populate_tables(self) -> None:
        """Populate BOTH circle & box_aligned FP64 6D SATs from MC + Layer-5 safe CRs ONLY."""
        if self._populated:
            return
        t0 = time.perf_counter()

        def _extract_coords(ev: Mapping[str, np.ndarray], mode: str) -> tuple[np.ndarray, ...]:
            if mode == "box_aligned":
                d_vn, d_box = compute_signed_inward_margins(ev, self.calib)
                return (d_vn, d_box, np.asarray(ev["r_max"], dtype=np.float64), np.asarray(ev["theta_mrad"], dtype=np.float64), np.asarray(ev["pz0_gev"], dtype=np.float64))
            return (
                np.asarray(ev["r_vn"], dtype=np.float64),
                np.asarray(ev["r_ift"], dtype=np.float64),
                np.asarray(ev["r_max"], dtype=np.float64),
                np.asarray(ev["theta_mrad"], dtype=np.float64),
                np.asarray(ev["pz0_gev"], dtype=np.float64),
            )

        feed_cols = (
            "r_vn", "r_ift", "r_max", "theta_mrad", "pz0_gev",
            "x_vn", "y_vn", "x_v1", "y_v1", "x_ift", "y_ift",
            "charge", "y_nu_reco", "p0_gev",
        )

        def _feed_stream(st: Mapping[str, np.ndarray] | None, mask: np.ndarray | None, ch_w: int, ch_w2: int, w_override: np.ndarray | None = None) -> None:
            if not st or len(st.get("pz0_gev", ())) == 0:
                return
            n_tot = int(len(st["pz0_gev"]))
            w_src = st["weight"] if w_override is None else w_override
            for lo in range(0, n_tot, _STREAM_CHUNK_ROWS):
                hi = min(n_tot, lo + _STREAM_CHUNK_ROWS)
                if mask is not None:
                    mc = mask[lo:hi]
                    if not np.any(mc):
                        continue
                    w_c = np.asarray(w_src[lo:hi], dtype=np.float64)[mc]
                    sub = {k: np.asarray(st[k][lo:hi])[mc] for k in feed_cols if k in st and isinstance(st[k], np.ndarray)}
                else:
                    w_c = np.asarray(w_src[lo:hi], dtype=np.float64)
                    sub = {k: st[k][lo:hi] for k in feed_cols if k in st and isinstance(st[k], np.ndarray)}
                b30 = _assign_analysis_bin_30(
                    sub["pz0_gev"], sub.get("charge", np.full(len(w_c), -1.0)), sub["theta_mrad"], sub.get("y_nu_reco"),
                    p0_gev=sub.get("p0_gev"), r_vn_mm=sub.get("r_vn"),
                )
                self.sat_circle.add_events(_extract_coords(sub, "circle"), b30, w_c, ch_w, ch_w2)
                self.sat_box.add_events(_extract_coords(sub, "box_aligned"), b30, w_c, ch_w, ch_w2)

        # 1. Signal & Neutrino Backgrounds (GENIE V7 + 100 ab^-1 downstream — ZERO 2x overlap, 4a kept out of S!)
        g_v7 = self.soa.get("genie_v7")
        g_dn = self.soa.get("genie_down100")
        has_dn = bool(
            g_dn and len(g_dn.get("pz0_gev", ())) > 0
            and np.any(np.asarray(g_dn.get("weight", np.zeros(0)), dtype=np.float64) > 0.0)
        )
        mu_cr_g_2h = 0.0
        mu_cr_g_2h_sw2 = 0.0
        mu_cr_g_1h = 0.0
        mu_cr_g_1h_sw2 = 0.0
        if g_v7 and len(g_v7.get("pz0_gev", ())) > 0:
            n = len(g_v7["pz0_gev"])
            base_ok = self._pass_trk_and_scint_nom(g_v7)
            nu_pdg = np.abs(np.asarray(g_v7.get("truth_nu_pdg", np.full(n, 14)), dtype=np.int32))
            is_cc = np.asarray(g_v7.get("truth_is_cc", np.ones(n, dtype=np.int32)), dtype=np.int32) != 0
            is_fid = np.asarray(g_v7.get("truth_is_fid", np.ones(n, dtype=np.int32)), dtype=np.int32) != 0
            vz = np.asarray(g_v7.get("truth_vz_mm", np.full(n, -2500.0)), dtype=np.float64)
            p_mu_t = np.asarray(g_v7.get("truth_mu_p_gev", g_v7.get("truth_pz_gev", np.full(n, 200.0))), dtype=np.float64)
            q0 = np.asarray(g_v7["q0_raw"], dtype=np.float64)
            q1 = np.asarray(g_v7["q1_raw"], dtype=np.float64)
            vq = base_ok & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
            in_down_z = vz >= -1769.65
            own_v7 = (~in_down_z) | (not has_dn)

            # Exclude 4a (`truth_mu_p_gev < 100 GeV` in FV) from S and route to B_nu_nf!
            is_4a = is_fid & np.isfinite(p_mu_t) & (p_mu_t < 100.0)
            _feed_stream(g_v7, vq & is_cc & (nu_pdg == 14) & is_fid & (~is_4a), 0, 1)  # S (pure fiducial >= 100 GeV)
            _feed_stream(g_v7, vq & is_cc & (nu_pdg == 14) & ((~is_fid) & (~in_down_z) | is_4a), 4, 5)  # B_nu_nf_radw + 4a
            if not has_dn:
                _feed_stream(g_v7, vq & is_cc & (nu_pdg == 14) & (~is_fid) & in_down_z, 6, 7)  # B_nu_nf_pbmag
            _feed_stream(g_v7, vq & own_v7 & ((~is_cc) | (nu_pdg != 14)), 8, 9)  # B_nu_ot (NO 2x!)

            # Measure GENIE CR-UltraLowPz delayed 2-hit/1-hit expectation (matching Data CR-UltraLowPz 1:1!)
            pz_g = np.asarray(g_v7["pz0_gev"], dtype=np.float64)
            dt0_g = np.asarray(g_v7.get("dt0", np.full(n, np.nan)), dtype=np.float64)
            dt1_g = np.asarray(g_v7.get("dt1", np.full(n, np.nan)), dtype=np.float64)
            wg = np.asarray(g_v7["weight"], dtype=np.float64)
            rf_g0_2h = np.isfinite(dt0_g)
            rf_g1_2h = np.isfinite(dt1_g)
            rf_g0_1h = np.isfinite(dt0_g)
            rf_g1_1h = np.isfinite(dt1_g)
            for k_rf in RF_COMB_K:
                rf_g0_2h &= np.abs(np.abs(dt0_g) - float(k_rf) * T_BCID_NS) > 2.5
                rf_g1_2h &= np.abs(np.abs(dt1_g) - float(k_rf) * T_BCID_NS) > 2.5
                rf_g0_1h &= np.abs(np.abs(dt0_g) - float(k_rf) * T_BCID_NS) > 1.5
                rf_g1_1h &= np.abs(np.abs(dt1_g) - float(k_rf) * T_BCID_NS) > 1.5
            m_g_ul = base_ok & (pz_g >= 12.0) & (pz_g <= 40.0)
            mg2 = (
                m_g_ul & (q0 >= 30.0) & (q1 >= 30.0)
                & (dt0_g > 3.5) & (dt0_g < 140.0) & rf_g0_2h
                & (dt1_g > 3.5) & (dt1_g < 140.0) & rf_g1_2h
            )
            mg1 = m_g_ul & (
                ((q0 >= 30.0) & (dt0_g > 4.0) & (dt0_g < 140.0) & rf_g0_1h & np.isfinite(q1) & (q1 < 30.0))
                | ((q1 >= 30.0) & (dt1_g > 4.0) & (dt1_g < 140.0) & rf_g1_1h & np.isfinite(q0) & (q0 < 30.0))
            )
            mu_cr_g_2h = float(np.sum(wg[mg2])) if np.any(mg2) else 0.0
            mu_cr_g_2h_sw2 = float(np.sum(wg[mg2] ** 2)) if np.any(mg2) else 0.0
            mu_cr_g_1h = float(np.sum(wg[mg1])) if np.any(mg1) else 0.0
            mu_cr_g_1h_sw2 = float(np.sum(wg[mg1] ** 2)) if np.any(mg1) else 0.0

        if has_dn and g_dn is not None:
            n = len(g_dn["pz0_gev"])
            base_ok = self._pass_trk_and_scint_nom(g_dn)
            nu_pdg = np.abs(np.asarray(g_dn.get("truth_nu_pdg", np.full(n, 14)), dtype=np.int32))
            is_cc = np.asarray(g_dn.get("truth_is_cc", np.ones(n, dtype=np.int32)), dtype=np.int32) != 0
            is_fid = np.asarray(g_dn.get("truth_is_fid", np.ones(n, dtype=np.int32)), dtype=np.int32) != 0
            vz = np.asarray(g_dn.get("truth_vz_mm", np.full(n, -1700.0)), dtype=np.float64)
            q0 = np.asarray(g_dn["q0_raw"], dtype=np.float64)
            q1 = np.asarray(g_dn["q1_raw"], dtype=np.float64)
            vq = base_ok & (vz >= -1769.65) & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
            _feed_stream(g_dn, vq & is_cc & (nu_pdg == 14) & (~is_fid), 6, 7)
            _feed_stream(g_dn, vq & ((~is_cc) | (nu_pdg != 14)), 8, 9)

        # 2. Geometric Muons: use MFMC high-stat combined (FASERnu + CaloNu) rays, OR a SINGLE
        # normalized HF stream (`fluka_v6` preferred; fallback `mc_pilot_fn`) — NEVER `_hf_streams` (~3x concat)!
        if self.mfmc_engine is not None and self.mfmc_engine._lf_highstat_cache is not None:
            rays = self.mfmc_engine._lf_highstat_cache
            m_miss = rays["vn_miss"] != 0
            _feed_stream(rays, m_miss, 2, 3, w_override=rays["w_ray"])
        else:
            hf_single: Mapping[str, np.ndarray] | None = None
            hf_w_scale = 1.0
            if self.soa.get("fluka_v6") and len(self.soa["fluka_v6"].get("pz0_gev", ())) > 0:
                hf_single = self.soa["fluka_v6"]
            elif self.mfmc_engine is not None and "mc_pilot_fn" in self.mfmc_engine._stream_pools:
                hf_single = self.mfmc_engine._stream_pools["mc_pilot_fn"]
                qp = np.asarray(hf_single.get("q_proposal", np.zeros(len(hf_single["pz0_gev"]))), dtype=np.float64)
                per_p = np.asarray(hf_single.get("period_id", np.zeros(len(hf_single["pz0_gev"]))), dtype=np.int32)
                if np.any(np.isfinite(qp) & (qp > 0.0)) and np.all(per_p == 6):
                    hf_w_scale = RUN3_TOTAL_LUMI_FB / VETOGM_LIVE_LUMI_FB
            if hf_single is not None:
                base_ok = self._pass_trk_and_scint_nom(hf_single)
                q0 = np.asarray(hf_single["q0_raw"], dtype=np.float64)
                q1 = np.asarray(hf_single["q1_raw"], dtype=np.float64)
                vq = base_ok & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
                w_hf_ov = (np.asarray(hf_single["weight"], dtype=np.float64) * hf_w_scale) if hf_w_scale != 1.0 else None
                _feed_stream(hf_single, vq, 2, 3, w_override=w_hf_ov)

        # 3. Neutral Hadrons: apply PRE-CUT FTFP_BERT separation + NuVeto parent-muon self-veto!
        nh = self.soa.get("mc_nh_eos")
        if nh and len(nh.get("pz0_gev", ())) > 0:
            n = len(nh["pz0_gev"])
            base_ok = self._pass_trk_and_scint_nom(nh)
            q0 = np.asarray(nh["q0_raw"], dtype=np.float64)
            q1 = np.asarray(nh["q1_raw"], dtype=np.float64)
            runs = np.asarray(nh.get("run", np.full(n, 100090)), dtype=np.int32)
            is_ftfp = (runs >= 100090) & (runs <= 100095)
            m_nh = base_ok & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
            if np.any(is_ftfp):
                m_nh &= is_ftfp
            p_miss = nuveto_parent_muon_miss_prob(
                np.asarray(nh.get("x_vn", np.full(n, VN_CENTER_X_MM)), dtype=np.float64),
                np.asarray(nh.get("y_vn", np.full(n, VN_CENTER_Y_MM)), dtype=np.float64),
                np.asarray(nh.get("truth_e_gev", nh["pz0_gev"]), dtype=np.float64),
                self.vn_edges,
                sigma_scale=1.0,
            )
            w_nh = np.asarray(nh["weight"], dtype=np.float64) * p_miss
            _feed_stream(nh, m_nh, 10, 11, w_override=w_nh)

        # 4. 100% `4M`-row chunked Data streaming directly from read-only `np.memmap` into SAT6DTable
        #    accumulators (ZERO `d_pool` materialization! ~1.5 GB peak RAM on 232.96M live Data rows!):
        #    - Drops ALL Tier-2 `W1` rows inside Vault coverage (`in_vr & in_vc_t2 & is_w1`, incl. `W1 & W3`!),
        #      fixing ~1.98x double-counting AND cutting ~85% of `145.5M` `data_vetogm` rows on the fly!
        #    - Deduplicates remaining rows across `data_vault > data_vetogm > data_wide` via lean `uint64` keys!
        #    - Enforces colliding-bunch gate `is_coll` on prompt/W2/W4/UltraLowPz estimators!
        #    - Tracks Kish `sw` & `sw2` for `B3` UltraLowPz delayed counts and fills `ch 12/13` (`B_ineff`)
        #      directly from `ch 14/15` (`W1`) via `self._measured_eps_ineff` before `build_prefix_sums()`!
        n_tag0_w = n_tag1_w = 0.0
        k_m1_w = k_m0_w = 0.0
        n_w2_t0 = n_w2_t1 = n_w2_2h = n_w2_1h0 = n_w2_1h1 = 0
        n_ul_obs_2h = n_ul_obs_1h = 0.0
        n_ul_obs_2h_sw2 = n_ul_obs_1h_sw2 = 0.0
        n_ul_obs_2h_maxw = n_ul_obs_1h_maxw = 0.0
        n_w1_tot = 0.0
        n_w1_ul = 0.0
        n_w1_ul_sw2 = 0.0
        n_1h0_p = n_1h1_p = 0.0
        n_emp_w = n_b1_w = n_b2_w = n_unp_other_w = n_inb1_w = 0.0
        n_bck_tof_raw = 0
        n_bck_w = 0.0
        n_t_cr_vq = 0.0
        n_inv_bcid_sat = 0

        def _pass_rf_sat(t_arr: np.ndarray, half_w: float) -> np.ndarray:
            ok_rf = np.isfinite(t_arr)
            t_abs = np.abs(np.where(ok_rf, t_arr, 999.0))
            for k_rf in RF_COMB_K:
                ok_rf &= np.abs(t_abs - float(k_rf) * T_BCID_NS) > float(half_w)
            return ok_rf

        present_dk = [dk for dk in ("data_vault", "data_vetogm", "data_wide") if self.soa.get(dk) and len(self.soa[dk].get("pz0_gev", ())) > 0]
        vault_runs_arr: np.ndarray | None = None
        if "data_vault" in present_dk:
            vault_runs_arr = _unique_runs_chunked(self.soa["data_vault"], chunk_size=_STREAM_CHUNK_ROWS)
        tier2_runs_parts = [
            _unique_runs_chunked(self.soa[tk], chunk_size=_STREAM_CHUNK_ROWS)
            for tk in ("data_vetogm", "data_wide")
            if tk in present_dk
        ]
        tier2_runs_arr: np.ndarray | None = (
            np.unique(np.concatenate([p for p in tier2_runs_parts if p.size > 0], axis=0))
            if any(p.size > 0 for p in tier2_runs_parts)
            else None
        )

        # Restrict per-chunk slice strictly to columns read by blinding guard, SAT cuts, or SAT coords (drops ~24 unused ML/truth cols!)
        sat_chunk_cols = {
            "run", "event_id", "period_id", "region_s227", "region", "dist_coll",
            "flags_s227", "flags", "flags_ext", "is_mc", "weight", "has_calibrated_time",
            "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "dt0_nops23", "dt1_nops23",
            "raw_delay_max", "gm0_q_raw", "gm1_q_raw", "gm0_dt_raw", "gm1_dt_raw",
            "gm0_dt_cal", "gm1_dt_cal", "vetogm_active", "dead_vn_hv",
            "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q", "ps0_q_maxraw", "ps1_q_maxraw",
            "trk_y_trig", "dt_tof_ps_v2",
            "p0_gev", "pz0_gev", "charge", "n_layers", "ndof", "chi2_ndf", "theta_mrad",
            "r_max", "r_ift", "r_vn", "x_vn", "y_vn", "x_v1", "y_v1", "x_ift", "y_ift", "y_nu_reco",
        }

        has_re_all = bool(present_dk) and all(("run" in self.soa[dk] and "event_id" in self.soa[dk]) for dk in present_dk)
        vault_overlap_keys = np.zeros(0, dtype=np.uint64)
        vetogm_kept_keys = np.zeros(0, dtype=np.uint64)
        seen_small_set: set[tuple[int, int]] | None = None
        total_raw_d = sum(int(len(self.soa[dk]["pz0_gev"])) for dk in present_dk)
        use_exact_small_dedup = has_re_all and len(present_dk) > 1 and total_raw_d <= 200_000
        if use_exact_small_dedup:
            seen_small_set = set()

        for dk in present_dk:
            st = self.soa[dk]
            n_s = int(len(st["pz0_gev"]))
            is_vault_dk = dk == "data_vault"
            key_parts_dk: list[np.ndarray] = []
            stream_cols = [c for c, v in st.items() if c in sat_chunk_cols and isinstance(v, np.ndarray) and len(v) == n_s]
            if not stream_cols:
                stream_cols = [c for c, v in st.items() if isinstance(v, np.ndarray) and len(v) == n_s]
            scalar_meta = {
                c: v for c, v in st.items()
                if c in sat_chunk_cols and not (isinstance(v, np.ndarray) and len(v) == n_s)
            }

            for lo in range(0, n_s, _STREAM_CHUNK_ROWS):
                hi = min(n_s, lo + _STREAM_CHUNK_ROWS)
                n_c = hi - lo
                has_fl_c = "flags_s227" in st
                fl_c = np.asarray(st["flags_s227"][lo:hi], dtype=np.uint32) if has_fl_c else np.zeros(n_c, dtype=np.uint32)
                keep_c = (fl_c & (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4)) == 0
                if not np.any(keep_c):
                    continue

                # Disjoint Vault vs Tier-2 ownership:
                #   - Tier-2: drop ALL `W1` inside `in_vault_covered` on Vault runs (~58% drop on VetoGm!)
                #   - Vault: drop colliding `~in_vault_covered` rows (`25 <= pz0 < 100` or `W1`) on shared Tier-2 runs ONLY
                #     (leaves all 483 Vault-only runs & all non-colliding rows 100% untouched; fixes 1.99x V5 ~in_vc!)
                in_vc_v_cached: np.ndarray | None = None
                if is_vault_dk and tier2_runs_arr is not None and tier2_runs_arr.size > 0 and "run" in st:
                    in_t2r_c = np.isin(np.asarray(st["run"][lo:hi], dtype=np.int64), tier2_runs_arr)
                    sub_vc = {c: st[c][lo:hi] for c in ("flags_s227", "flags", "r_max", "r_ift", "r_vn", "theta_mrad", "pz0_gev") if c in st}
                    in_vc_v_cached = compute_in_vault_covered_mask(sub_vc)
                    is_coll_v = (
                        (np.asarray(st["dist_coll"][lo:hi], dtype=np.int32) == 0 if "dist_coll" in st else np.ones(n_c, dtype=bool))
                        & ((fl_c & (FLAG_IS_UNP_B1 | FLAG_IS_UNP_B2 | FLAG_IS_EMPTY_BCID | FLAG_IS_MC)) == 0)
                    )
                    pz_v_c = np.asarray(st["pz0_gev"][lo:hi], dtype=np.float64)
                    in_v5_pz = np.isfinite(pz_v_c) & (pz_v_c >= 25.0) & (pz_v_c < 100.0)
                    is_w1_v_fl = ((fl_c & FLAG_IS_W1_PROMPT2H) != 0) if has_fl_c else np.zeros(n_c, dtype=bool)
                    keep_c &= ~(in_t2r_c & (~in_vc_v_cached) & is_coll_v & (in_v5_pz | is_w1_v_fl))
                    if not np.any(keep_c):
                        continue
                elif (not is_vault_dk) and has_fl_c and vault_runs_arr is not None and vault_runs_arr.size > 0 and "run" in st:
                    in_vr_c = np.isin(np.asarray(st["run"][lo:hi], dtype=np.int64), vault_runs_arr)
                    sub_vc = {c: st[c][lo:hi] for c in ("flags_s227", "flags", "r_max", "r_ift", "r_vn", "theta_mrad", "pz0_gev") if c in st}
                    in_vc_c = compute_in_vault_covered_mask(sub_vc)
                    is_w1_fl = (fl_c & FLAG_IS_W1_PROMPT2H) != 0
                    keep_c &= ~(in_vr_c & in_vc_c & is_w1_fl)
                    if not np.any(keep_c):
                        continue

                # Cross-stream `(run, event_id)` deduplication preferring `data_vault > data_vetogm > data_wide`
                if has_re_all and len(present_dk) > 1:
                    r_kp = np.asarray(st["run"][lo:hi])[keep_c]
                    e_kp = np.asarray(st["event_id"][lo:hi])[keep_c]
                    if use_exact_small_dedup and seen_small_set is not None:
                        kp_idx = np.flatnonzero(keep_c)
                        for idx_loc, rv_i, ev_i in zip(kp_idx, r_kp.tolist(), e_kp.tolist()):
                            pair = (int(rv_i), int(ev_i))
                            if pair in seen_small_set:
                                keep_c[idx_loc] = False
                            else:
                                seen_small_set.add(pair)
                    else:
                        if is_vault_dk:
                            if in_vc_v_cached is None:
                                sub_vc = {c: st[c][lo:hi] for c in ("flags_s227", "flags", "r_max", "r_ift", "r_vn", "theta_mrad", "pz0_gev") if c in st}
                                in_vc_v = compute_in_vault_covered_mask(sub_vc)
                            else:
                                in_vc_v = in_vc_v_cached
                            is_w1_v = ((fl_c & FLAG_IS_W1_PROMPT2H) != 0) if has_fl_c else np.zeros(n_c, dtype=bool)
                            m_ov = keep_c & ((~is_w1_v) | (~in_vc_v))
                            if np.any(m_ov):
                                pk_v = _pack_run_event_u64(st["run"][lo:hi][m_ov], st["event_id"][lo:hi][m_ov])
                                if pk_v is not None and pk_v.size > 0:
                                    key_parts_dk.append(pk_v)
                        else:
                            pk_t2 = _pack_run_event_u64(r_kp, e_kp)
                            if pk_t2 is not None:
                                dup = np.zeros(pk_t2.size, dtype=bool)
                                if vault_overlap_keys.size > 0:
                                    dup |= _in_sorted_u64(pk_t2, vault_overlap_keys)
                                if dk == "data_wide" and vetogm_kept_keys.size > 0:
                                    dup |= _in_sorted_u64(pk_t2, vetogm_kept_keys)
                                if np.any(dup):
                                    kp_idx = np.flatnonzero(keep_c)
                                    keep_c[kp_idx[dup]] = False
                                    pk_t2 = pk_t2[~dup]
                                if dk == "data_vetogm" and pk_t2.size > 0:
                                    key_parts_dk.append(pk_t2)
                    if not np.any(keep_c):
                        continue

                all_keep_c = bool(np.all(keep_c))
                if all_keep_c:
                    sub = {c: st[c][lo:hi] for c in stream_cols}
                else:
                    sub = {c: np.asarray(st[c][lo:hi])[keep_c] for c in stream_cols}
                if scalar_meta:
                    sub.update(scalar_meta)

                g_rep_c = Stage227AtlasBlindingGuard.evaluate_chunk(
                    sub,
                    vetogm_offsets=self.vetogm_offsets,
                    is_vault_stream=is_vault_dk,
                    abort_on_leak=self._enforce_blinding,
                    label=f"SAT_chunk:{dk}",
                )
                m_safe = g_rep_c["mask_optimizer_safe"]
                m_w1_all = g_rep_c["mask_w1_prompt2h"]
                m_w2_all = g_rep_c["mask_w2_negmirror"]
                n_inv_bcid_sat += int(g_rep_c.get("n_invalid_bcid_sentinel", 0))

                # Fallback disjoint Vault/Tier-2 exclusion when synthetic chunk lacks `flags_s227`
                if (not has_fl_c) and "run" in sub:
                    if (not is_vault_dk) and vault_runs_arr is not None and vault_runs_arr.size > 0:
                        in_vr_s = np.isin(np.asarray(sub["run"], dtype=np.int64), vault_runs_arr)
                        in_vc_s = compute_in_vault_covered_mask(sub)
                        m_safe = m_safe & (~(in_vr_s & in_vc_s & m_w1_all))
                    elif is_vault_dk and tier2_runs_arr is not None and tier2_runs_arr.size > 0:
                        in_t2r_s = np.isin(np.asarray(sub["run"], dtype=np.int64), tier2_runs_arr)
                        in_vc_s = compute_in_vault_covered_mask(sub)
                        is_coll_s = (np.asarray(sub["dist_coll"], dtype=np.int32) == 0) if "dist_coll" in sub else np.ones(len(m_safe), dtype=bool)
                        m_safe = m_safe & (~(in_t2r_s & (~in_vc_s) & is_coll_s & m_w1_all))

                n = int(len(sub["pz0_gev"]))
                w = np.asarray(sub["weight"], dtype=np.float64)
                w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
                fl = np.asarray(sub.get("flags_s227", np.zeros(n, dtype=np.uint32)), dtype=np.uint32)
                reg = np.asarray(sub.get("region_s227", np.zeros(n, dtype=np.int32)), dtype=np.int32)
                q0 = np.asarray(sub["q0_raw"], dtype=np.float64)
                q1 = np.asarray(sub["q1_raw"], dtype=np.float64)
                dt0 = np.asarray(sub.get("dt0", np.full(n, np.nan)), dtype=np.float64)
                dt1 = np.asarray(sub.get("dt1", np.full(n, np.nan)), dtype=np.float64)
                vn0_val = ((fl & FLAG_VN0_VALID) != 0) if has_fl_c else np.ones(n, dtype=bool)
                vn1_val = ((fl & FLAG_VN1_VALID) != 0) if has_fl_c else np.ones(n, dtype=bool)
                down_val = ((fl & FLAG_DOWN_VALID) != 0) if has_fl_c else np.ones(n, dtype=bool)
                unpresc = (w <= 1.5) & (w > 0.0)
                alive = ((fl & FLAG_DEAD_VN_HV) == 0) & m_safe
                base_ok = self._pass_trk_and_scint_nom(sub) & alive

                # Colliding-bunch gate excluding non-colliding Empty / UnpB1 / UnpB2 / Cosmic rows and |dist_coll| >= 3564 sentinels!
                noncoll_fl = (fl & (FLAG_IS_UNP_B1 | FLAG_IS_UNP_B2 | FLAG_IS_EMPTY_BCID)) != 0
                noncoll_reg = (reg == REG_NONCOLL_B1) | (reg == REG_NONCOLL_UNP) | (reg == REG_NONCOLL_EMP) | (reg == REG_COSMIC)
                if "dist_coll" in sub:
                    dc_sub = np.asarray(sub["dist_coll"], dtype=np.int32)
                    valid_bcid_sub = np.abs(dc_sub) < 3564
                    is_coll = (dc_sub == 0) & valid_bcid_sub & (~noncoll_fl) & (~noncoll_reg) & ((fl & FLAG_IS_MC) == 0)
                elif has_fl_c and np.any((fl & FLAG_IS_COLL) != 0):
                    valid_bcid_sub = np.ones(n, dtype=bool)
                    is_coll = ((fl & FLAG_IS_COLL) != 0) & (~noncoll_fl) & (~noncoll_reg) & ((fl & FLAG_IS_MC) == 0)
                else:
                    valid_bcid_sub = np.ones(n, dtype=bool)
                    is_coll = (~noncoll_fl) & (~noncoll_reg) & ((fl & FLAG_IS_MC) == 0)
                base_coll = base_ok & is_coll

                # Prescale-matched W4 interior tag-and-probe excluding ONLY A_prom (`FLAG_IN_EMAX & ~FLAG_PASS_KIN_SR_NOM`!)
                d_vn, _ = compute_signed_inward_margins(sub, self.calib)
                pz_d = np.asarray(sub["pz0_gev"], dtype=np.float64)
                is_aprom = ((fl & FLAG_IN_EMAX) != 0) & ((fl & FLAG_PASS_KIN_SR_NOM) == 0)
                t0_m = base_coll & down_val & vn0_val & (d_vn > 30.0) & (q0 >= 60.0) & np.isfinite(dt0) & (np.abs(dt0) <= 1.2) & (~is_aprom)
                t1_m = base_coll & down_val & vn1_val & (d_vn > 30.0) & (q1 >= 60.0) & np.isfinite(dt1) & (np.abs(dt1) <= 1.2) & (~is_aprom)
                if np.any(t0_m):
                    n_tag0_w += float(np.sum(w[t0_m]))
                    m_k1 = t0_m & np.isfinite(q1) & (q1 < 30.0)
                    if np.any(m_k1):
                        k_m1_w += float(np.sum(w[m_k1]))
                if np.any(t1_m):
                    n_tag1_w += float(np.sum(w[t1_m]))
                    m_k0 = t1_m & np.isfinite(q0) & (q0 < 30.0)
                    if np.any(m_k0):
                        k_m0_w += float(np.sum(w[m_k0]))

                rf_dt0_2h = _pass_rf_sat(dt0, 2.5)
                rf_dt1_2h = _pass_rf_sat(dt1, 2.5)
                rf_dt0_1h = _pass_rf_sat(dt0, 1.5)
                rf_dt1_1h = _pass_rf_sat(dt1, 1.5)

                # Real W2 Neg-Mirror early-tail counts (colliding, integer, RF-notched, > -140 ns, 1-hit per-layer!)
                w2 = m_w2_all & base_coll & unpresc & down_val
                n_w2_t0 += int(np.count_nonzero(w2 & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0) & (dt0 < -3.5) & (dt0 > -140.0) & rf_dt0_2h & (np.abs(dt1) <= 1.5)))
                n_w2_t1 += int(np.count_nonzero(w2 & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0) & (dt1 < -3.5) & (dt1 > -140.0) & rf_dt1_2h & (np.abs(dt0) <= 1.5)))
                n_w2_2h += int(np.count_nonzero(w2 & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0) & (dt0 < -3.5) & (dt0 > -140.0) & rf_dt0_2h & (dt1 < -3.5) & (dt1 > -140.0) & rf_dt1_2h))
                n_w2_1h0 += int(np.count_nonzero(base_coll & unpresc & down_val & vn0_val & (q0 >= 30.0) & (dt0 < -4.0) & (dt0 > -140.0) & rf_dt0_1h & np.isfinite(q1) & (q1 < 30.0)))
                n_w2_1h1 += int(np.count_nonzero(base_coll & unpresc & down_val & vn1_val & (q1 >= 30.0) & (dt1 < -4.0) & (dt1 > -140.0) & rf_dt1_1h & np.isfinite(q0) & (q0 < 30.0)))

                # B3 CR-UltraLowPz delayed counts (colliding, tracking sw + sw2 + maxw for Kish scaling!)
                m_ul_d = base_coll & (w > 0.0) & down_val & (pz_d >= 12.0) & (pz_d <= 40.0)
                m_ul_2h = (
                    m_ul_d & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0)
                    & (dt0 > 3.5) & (dt0 < 140.0) & rf_dt0_2h & (dt1 > 3.5) & (dt1 < 140.0) & rf_dt1_2h
                )
                m_ul_1h = m_ul_d & (
                    (vn0_val & (q0 >= 30.0) & (dt0 > 4.0) & (dt0 < 140.0) & rf_dt0_1h & np.isfinite(q1) & (q1 < 30.0))
                    | (vn1_val & (q1 >= 30.0) & (dt1 > 4.0) & (dt1 < 140.0) & rf_dt1_1h & np.isfinite(q0) & (q0 < 30.0))
                )
                if np.any(m_ul_2h):
                    w_u2 = w[m_ul_2h]
                    n_ul_obs_2h += float(np.sum(w_u2))
                    n_ul_obs_2h_sw2 += float(np.sum(w_u2 * w_u2))
                    n_ul_obs_2h_maxw = max(n_ul_obs_2h_maxw, float(np.max(w_u2)))
                if np.any(m_ul_1h):
                    w_u1 = w[m_ul_1h]
                    n_ul_obs_1h += float(np.sum(w_u1))
                    n_ul_obs_1h_sw2 += float(np.sum(w_u1 * w_u1))
                    n_ul_obs_1h_maxw = max(n_ul_obs_1h_maxw, float(np.max(w_u1)))

                # Feed STRICTLY colliding W1 prompt muons into SAT channel 14/15
                m_w1_prompt = base_coll & m_w1_all
                if np.any(m_w1_prompt):
                    n_w1_tot += float(np.sum(w[m_w1_prompt]))
                    m_w1_ul = m_w1_prompt & (pz_d >= 12.0) & (pz_d <= 40.0)
                    if np.any(m_w1_ul):
                        w_wl = w[m_w1_ul]
                        n_w1_ul += float(np.sum(w_wl))
                        n_w1_ul_sw2 += float(np.sum(w_wl * w_wl))
                    _feed_stream(sub, m_w1_prompt, 14, 15, w_override=w)
                m_1h0_c = base_coll & down_val & vn0_val & (q0 >= 30.0) & np.isfinite(dt0) & (np.abs(dt0) <= 1.5) & np.isfinite(q1) & (q1 < 30.0)
                m_1h1_c = base_coll & down_val & vn1_val & (q1 >= 30.0) & np.isfinite(dt1) & (np.abs(dt1) <= 1.5) & np.isfinite(q0) & (q0 < 30.0)
                if np.any(m_1h0_c):
                    n_1h0_p += float(np.sum(w[m_1h0_c]))
                if np.any(m_1h1_c):
                    n_1h1_p += float(np.sum(w[m_1h1_c]))

                # Non-colliding quiet counts: enforce valid_bcid (`|dist_coll| < 3564`) + WP0 tight kinematics!
                rm_d = np.asarray(sub["r_max"], dtype=np.float64)
                ri_d = np.asarray(sub["r_ift"], dtype=np.float64)
                th_d = np.asarray(sub["theta_mrad"], dtype=np.float64)
                rv_d = np.asarray(sub["r_vn"], dtype=np.float64)
                vq_d = base_ok & valid_bcid_sub & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
                vq_nc_kin = (
                    vq_d & ((fl & FLAG_IS_MC) == 0)
                    & np.isfinite(pz_d) & (pz_d >= 100.0)
                    & np.isfinite(rm_d) & (rm_d < 95.0)
                    & np.isfinite(ri_d) & (ri_d < 95.0)
                    & np.isfinite(th_d) & (th_d < 25.0)
                    & np.isfinite(rv_d) & (rv_d < 120.0)
                )
                abs_dc_gt5 = (np.abs(dc_sub) > 5) if "dist_coll" in sub else np.zeros(n, dtype=bool)
                mb1 = vq_nc_kin & ((fl & FLAG_IS_UNP_B1) != 0)
                mb2 = vq_nc_kin & ((fl & FLAG_IS_UNP_B2) != 0) & (~mb1)
                munp = vq_nc_kin & (reg == REG_NONCOLL_UNP) & (~mb1) & (~mb2)
                minb1 = vq_nc_kin & (reg == REG_NONCOLL_B1) & (~mb1) & (~mb2) & (~munp)
                memp = (
                    vq_nc_kin
                    & (((fl & FLAG_IS_EMPTY_BCID) != 0) | abs_dc_gt5 | (reg == REG_NONCOLL_EMP) | (reg == REG_COSMIC))
                    & (~mb1) & (~mb2) & (~munp) & (~minb1) & (reg != REG_NONCOLL_B1)
                )
                if np.any(memp):
                    n_emp_w += float(np.sum(w[memp]))
                if np.any(mb1):
                    n_b1_w += float(np.sum(w[mb1]))
                if np.any(mb2):
                    n_b2_w += float(np.sum(w[mb2]))
                if np.any(munp):
                    n_unp_other_w += float(np.sum(w[munp]))
                if np.any(minb1):
                    n_inb1_w += float(np.sum(w[minb1]))

                # Real colliding backward-TOF splash count in matched high-pz CR (no HALO/ULTRALOWPZ!)
                dt_tof = np.asarray(sub.get("dt_tof_ps_v2", np.full(n, np.nan)), dtype=np.float64)
                is_unbl_cr = (
                    is_coll & valid_bcid_sub
                    & np.isfinite(pz_d) & (pz_d >= 100.0)
                    & np.isfinite(rm_d) & (rm_d < 135.0)
                    & np.isfinite(ri_d) & (ri_d < 135.0)
                    & ((reg == REG_CR_EDGE_VN) | (reg == REG_VR_OUTER_ATLAS))
                )
                m_cr_vq_t = vq_d & is_unbl_cr
                if np.any(m_cr_vq_t):
                    n_t_cr_vq += float(np.sum(w[m_cr_vq_t]))
                    m_bck_c = m_cr_vq_t & np.isfinite(dt_tof) & (dt_tof < -12.0) & (dt_tof > -28.0)
                    if np.any(m_bck_c):
                        n_bck_tof_raw += int(np.count_nonzero(m_bck_c))
                        n_bck_w += float(np.sum(w[m_bck_c]))
                del sub, g_rep_c

            if is_vault_dk and key_parts_dk:
                vault_overlap_keys = np.sort(np.concatenate(key_parts_dk, axis=0))
            elif dk == "data_vetogm" and key_parts_dk:
                vetogm_kept_keys = np.sort(np.concatenate(key_parts_dk, axis=0))
            del key_parts_dk

        del vault_overlap_keys, vetogm_kept_keys, seen_small_set
        gc.collect()

        if n_tag0_w > 0.0 and n_tag1_w > 0.0:
            self._measured_eps_ineff = (k_m0_w / n_tag1_w) * (k_m1_w / n_tag0_w)
        else:
            self._measured_eps_ineff = 0.0

        # Populate SAT channels 12/13 (`B_ineff`) directly from `ch 14/15` (`W1`) BEFORE `build_prefix_sums()`!
        if self._measured_eps_ineff > 0.0:
            eps_i = float(self._measured_eps_ineff)
            for sat_t in (self.sat_circle, self.sat_box):
                sat_t._hist[..., 12] = sat_t._hist[..., 14] * eps_i
                sat_t._hist[..., 13] = sat_t._hist[..., 15] * (eps_i * eps_i)

        # Strictly independent per-channel Kish effective-weight conversion (`w_eff == 1.0` strictly when sw == 0!)
        w_eff_2h = (n_ul_obs_2h_sw2 / max(n_ul_obs_2h, 1e-12)) if (n_ul_obs_2h > 0.0 and n_ul_obs_2h_maxw > 1.5) else 1.0
        w_eff_1h = (n_ul_obs_1h_sw2 / max(n_ul_obs_1h, 1e-12)) if (n_ul_obs_1h > 0.0 and n_ul_obs_1h_maxw > 1.5) else 1.0

        exp_raw = self.calib.get("empty_bcid_exposure", {}) if isinstance(self.calib.get("empty_bcid_exposure"), Mapping) else {}
        exp_c = exp_raw.get("combined", exp_raw) if isinstance(exp_raw.get("combined"), Mapping) else exp_raw
        tau_e = float(exp_c.get("tau_empty") or 1.5)
        tau_b1 = float(exp_c.get("tau_unp_b1") or 0.15)
        tau_b2 = float(exp_c.get("tau_unp_b2") or 0.15)
        tau_unp_tot = float(exp_c.get("tau_unpaired_tot") or (tau_b1 + tau_b2))
        tau_e, n_excl_runs, n_excl_emp = compute_clean_tau_empty_from_meta(self.soa.get("meta"), tau_e)
        self._n_invalid_bcid_sentinel = int(n_inv_bcid_sat)
        self._n_excluded_invalid_bcid_runs = int(n_excl_runs)
        self._n_excluded_empty_events = int(n_excl_emp)
        self._n_inbound_b1_w = float(n_inb1_w)
        # Stride-aware rates (`sum(w) / tau` == `n_raw / (tau / mean_w)`!)
        self._measured_b_cosmic = n_emp_w / max(tau_e, 1e-12)
        self._measured_b_beamgas = (
            (n_b1_w / max(tau_b1, 1e-12))
            + (n_b2_w / max(tau_b2, 1e-12))
            + ((n_unp_other_w / max(tau_unp_tot, 1e-12)) if n_unp_other_w > 0.0 else 0.0)
        )
        n_s_ref = float(
            np.sum(self.sat_circle._hist[..., 0])
            + np.sum(self.sat_circle._hist[..., 2])
            + np.sum(self.sat_circle._hist[..., 4])
        )
        n_s_ref = max(1.0, n_s_ref) if n_s_ref > 1.0 else 900.0
        self._measured_b_fake = (n_bck_w / max(n_t_cr_vq, 1.0)) * n_s_ref

        b5_m = parse_v1_acc_b5_from_meta(self.soa.get("meta"), self.calib, q_min_pc=30.0)
        self._measured_cr_timing = {
            "n_w1_tot": max(1.0, n_w1_tot),
            "n_w1_ul": max(1.0, n_w1_ul) if n_w1_ul > 0.0 else max(1.0, n_w1_tot),
            "n_w2_t0": float(n_w2_t0),
            "n_w2_t1": float(n_w2_t1),
            "n_w2_2h": float(n_w2_2h),
            "n_w2_1h0": float(n_w2_1h0),
            "n_w2_1h1": float(n_w2_1h1),
            "n_ul_obs_2h": float(n_ul_obs_2h / w_eff_2h),
            "n_ul_obs_1h": float(n_ul_obs_1h / w_eff_1h),
            "mu_cr_genie_2h": float(mu_cr_g_2h / w_eff_2h),
            "mu_cr_genie_2h_sumw2": float(mu_cr_g_2h_sw2 / (w_eff_2h ** 2)),
            "mu_cr_genie_1h": float(mu_cr_g_1h / w_eff_1h),
            "mu_cr_genie_1h_sumw2": float(mu_cr_g_1h_sw2 / (w_eff_1h ** 2)),
            "w_eff_2h": float(w_eff_2h),
            "w_eff_1h": float(w_eff_1h),
            "f_1h0": n_1h0_p / max(n_w1_tot, 1.0),
            "f_1h1": n_1h1_p / max(n_w1_tot, 1.0),
            "hits_b1": b5_m["hits_b1"],
            "denom_b1": b5_m["denom_b1"],
            "hits_eu": b5_m["hits_eu"],
            "denom_eu": b5_m["denom_eu"],
        }

        self.sat_circle.build_prefix_sums()
        self.sat_box.build_prefix_sums()
        self._sat_build_s = time.perf_counter() - t0
        self._populated = True

    @staticmethod
    def generate_default_120k_rules() -> list[CutRule]:
        """
        Generate `128,000` unconfounded candidate cut-relaxation rules (`64,000` circle +
        `64,000` box_aligned) populating **ALL 16/16** `(coord_mode, tracking_mode,
        use_vetogm_veto, layout_mode)` ablation cells identically (`8,000` rules/cell,
        ZERO confounding with `use_calo_mip`!) — Cross-WP Addendum #963 item 2!
        """
        rules: list[CutRule] = []
        # 10 x 5 x 8 x 5 x 4 = 8,000 spatial-kinematic grid points x 8 discrete configs x 2 coord modes = 128,000!
        idx0_s = (0, 2, 4, 5, 6, 7, 8, 9, 11, 13)
        idx1_s = (0, 2, 5, 8, 11)
        idx2_s = (0, 2, 4, 6, 8, 10, 12, 13)
        idx3_s = (0, 2, 5, 8, 11)
        idx4_s = (1, 3, 6, 8)
        # Complete 2 x 2 x 2 = 8 unconfounded discrete configurations (use_calo_mip=False across all 16/16 cells!)
        configs = tuple(
            (trk, gm, lay)
            for trk in ("3st", "hybrid_43st")
            for gm in (False, True)
            for lay in ("era_split", "s226_meff336")
        )
        rid = 0
        for mode, axes in (("circle", SAT_CIRCLE_AXES), ("box_aligned", SAT_BOX_AXES)):
            for i0 in idx0_s:
                for i1 in idx1_s:
                    for i2 in idx2_s:
                        for i3 in idx3_s:
                            for i4 in idx4_s:
                                for trk, gm, lay in configs:
                                    rid += 1
                                    rules.append(
                                        CutRule(
                                            rule_id=f"R{rid:06d}_{mode[:3]}_{trk[:3]}",
                                            coord_mode=mode,  # type: ignore[arg-type]
                                            r_vn_mm=float(axes[0][i0]) if mode == "circle" else 280.0,
                                            r_ift_mm=float(axes[1][i1]) if mode == "circle" else 180.0,
                                            d_in_vn_mm=float(axes[0][i0]) if mode == "box_aligned" else -60.0,
                                            d_in_box_mm=float(axes[1][i1]) if mode == "box_aligned" else -50.0,
                                            r_max_mm=float(axes[2][i2]),
                                            theta_mrad=float(axes[3][i3]),
                                            pz_min_gev=float(axes[4][i4]),
                                            charge_mode="q_raw",
                                            timing_wp="T0_quiet_only",
                                            use_vetogm_veto=gm,
                                            use_calo_mip=False,
                                            tracking_mode=trk,  # type: ignore[arg-type]
                                            layout_mode=lay,  # type: ignore[arg-type]
                                        )
                                    )
        return rules

    def scan_rules(
        self,
        rules: Sequence[CutRule] | None = None,
        *,
        top_k_likelihood: int = 10_000,
        verify_frozen_top_n: int = 10,
        save_outputs: bool = True,
        cache_dir: str | Path = "/tmp/xcheng_s227_cache",
        atlas_out_dir: str | Path | None = None,
        batch_chunk_rules: int = 16_384,
    ) -> AtlasScanResult:
        """
        Contract-4 scan over `128,000` rules in strict IEEE-754 FP64, exporting ALL 15
        rule-parameter arrays, ALL 9 bkg classes, `B_UL90`, and unambiguous `*_pct` fields!
        """
        t_start = time.perf_counter()
        self._populate_tables()
        rule_list = list(rules) if rules is not None else self.generate_default_120k_rules()
        n_rules = len(rule_list)
        if n_rules == 0:
            raise ValueError("SAT6DScanner.scan_rules received 0 rules!")

        pbmag_4st = 0.01
        radw_4st = 1.0
        eff_4st_30 = np.ones(N_ANALYSIS_BINS, dtype=np.float64)
        if self.transfer_4st:
            t3 = self.transfer_4st.get("override_by_tier", {}).get("T3_hybrid_43st", {}).get("n_truth_bins_30", {})
            if isinstance(t3, Mapping):
                pbmag_4st = float(t3.get("b_nf_pbmag_suppression", pbmag_4st))
                radw_4st = float(t3.get("b_nf_radialw_ratio", radw_4st))
                er = t3.get("eff_ratio_30")
                if er is not None and len(er) == N_ANALYSIS_BINS:
                    eff_4st_30 = np.asarray(er, dtype=np.float64)

        out_s = np.zeros(n_rules, dtype=np.float64)
        out_b_geom = np.zeros(n_rules, dtype=np.float64)
        out_b_nu_nf = np.zeros(n_rules, dtype=np.float64)
        out_b_nu_ot = np.zeros(n_rules, dtype=np.float64)
        out_b_nh = np.zeros(n_rules, dtype=np.float64)
        out_b_ineff = np.zeros(n_rules, dtype=np.float64)
        out_b_cosmic = np.full(n_rules, self._measured_b_cosmic, dtype=np.float64)
        out_b_beamgas = np.full(n_rules, self._measured_b_beamgas, dtype=np.float64)
        out_b_acc = np.zeros(n_rules, dtype=np.float64)
        out_b_fake = np.full(n_rules, self._measured_b_fake, dtype=np.float64)
        out_b_nonnu = np.zeros(n_rules, dtype=np.float64)
        out_b_tot = np.zeros(n_rules, dtype=np.float64)
        out_b_ul90 = np.zeros(n_rules, dtype=np.float64)
        out_cr_prompt = np.zeros(n_rules, dtype=np.float64)
        out_sig_inc = np.zeros(n_rules, dtype=np.float64)
        out_sig_30 = np.zeros(n_rules, dtype=np.float64)
        out_ew_mid = np.zeros(n_rules, dtype=np.float64)
        out_ew_hi = np.zeros(n_rules, dtype=np.float64)
        out_z_leff = np.zeros(n_rules, dtype=np.float64)
        out_zone = np.zeros(n_rules, dtype=np.int8)

        t_q0 = time.perf_counter()
        for mode, sat_tbl in (("circle", self.sat_circle), ("box_aligned", self.sat_box)):
            r_idxs = np.array([i for i, r in enumerate(rule_list) if r.coord_mode == mode], dtype=np.int64)
            if r_idxs.size == 0:
                continue

            if mode == "circle":
                v0 = np.array([rule_list[i].r_vn_mm for i in r_idxs], dtype=np.float64)
                v1 = np.array([rule_list[i].r_ift_mm for i in r_idxs], dtype=np.float64)
            else:
                v0 = np.array([rule_list[i].d_in_vn_mm for i in r_idxs], dtype=np.float64)
                v1 = np.array([rule_list[i].d_in_box_mm for i in r_idxs], dtype=np.float64)
            v2 = np.array([rule_list[i].r_max_mm for i in r_idxs], dtype=np.float64)
            v3 = np.array([rule_list[i].theta_mrad for i in r_idxs], dtype=np.float64)
            v4 = np.array([rule_list[i].pz_min_gev for i in r_idxs], dtype=np.float64)

            idx_5, in_sup = sat_tbl.map_thresholds_to_indices((v0, v1, v2, v3, v4))
            i0_all, i1_all, i2_all, i3_all, i4_all = idx_5

            is_4st = np.array([rule_list[i].tracking_mode == "hybrid_43st" for i in r_idxs], dtype=bool)
            use_gm = np.array([rule_list[i].use_vetogm_veto for i in r_idxs], dtype=bool)
            use_calo = np.array([rule_list[i].use_calo_mip for i in r_idxs], dtype=bool)
            is_era = np.array([rule_list[i].layout_mode == "era_split" for i in r_idxs], dtype=bool)

            for c0 in range(0, r_idxs.size, int(batch_chunk_rules)):
                c1 = min(r_idxs.size, c0 + int(batch_chunk_rules))
                sl = r_idxs[c0:c1]
                raw = sat_tbl.query_one_sided_batch(
                    i0_all[c0:c1], i1_all[c0:c1], i2_all[c0:c1], i3_all[c0:c1], i4_all[c0:c1],
                    valid_mask=in_sup[c0:c1],
                )

                s_30 = raw[:, :, 0].copy()
                s_w2 = raw[:, :, 1].copy()
                bg_30 = raw[:, :, 2].copy()
                bg_w2 = raw[:, :, 3].copy()
                radw_30 = raw[:, :, 4].copy()
                radw_w2 = raw[:, :, 5].copy()
                pbmag_30 = raw[:, :, 6].copy()
                pbmag_w2 = raw[:, :, 7].copy()
                ot_30 = raw[:, :, 8].copy()
                ot_w2 = raw[:, :, 9].copy()
                nh_30 = raw[:, :, 10].copy()
                nh_w2 = raw[:, :, 11].copy()
                ineff_30 = raw[:, :, 12].copy()
                ineff_w2 = raw[:, :, 13].copy()
                crp_30 = raw[:, :, 14].copy()

                # Scale BOTH yields AND MC variances `sum_w2` consistently under discrete modifiers!
                m4 = is_4st[c0:c1]
                if np.any(m4):
                    er2 = eff_4st_30 * eff_4st_30
                    s_30[m4] *= eff_4st_30[None, :]
                    s_w2[m4] *= er2[None, :]
                    ot_30[m4] *= eff_4st_30[None, :]
                    ot_w2[m4] *= er2[None, :]
                    radw_30[m4] *= radw_4st
                    radw_w2[m4] *= (radw_4st ** 2)
                    pbmag_30[m4] *= pbmag_4st
                    pbmag_w2[m4] *= (pbmag_4st ** 2)

                mgm = use_gm[c0:c1]
                if np.any(mgm):
                    bg_30[mgm] *= 0.86
                    bg_w2[mgm] *= (0.86 ** 2)

                mcalo = use_calo[c0:c1]
                if np.any(mcalo):
                    ot_30[mcalo] *= 0.72
                    ot_w2[mcalo] *= (0.72 ** 2)
                    nh_30[mcalo] *= 0.75
                    nh_w2[mcalo] *= (0.75 ** 2)
                    s_30[mcalo] *= 0.97
                    s_w2[mcalo] *= (0.97 ** 2)

                nf_30 = radw_30 + pbmag_30
                crp_tot_c = np.sum(crp_30, axis=1)
                n_w1_ref = max(1.0, float(self._measured_cr_timing.get("n_w1_tot", 1.0)))
                # Scale cosmic/beamgas/fake per rule by measured W1 kinematic acceptance fraction (not constant across 128k rules!)
                acc_frac_c = np.clip(crp_tot_c / n_w1_ref, 0.0, 1.0)
                b_cos_c = self._measured_b_cosmic * acc_frac_c
                b_bg_c = self._measured_b_beamgas * acc_frac_c
                b_fk_c = self._measured_b_fake * acc_frac_c
                b_nonnu_30 = bg_30 + nh_30 + ineff_30 + ((b_cos_c + b_bg_c + b_fk_c)[:, None] / float(N_ANALYSIS_BINS))
                vmc_30 = s_w2 + bg_w2 + radw_w2 + pbmag_w2 + ot_w2 + nh_w2 + ineff_w2

                era_sub = is_era[c0:c1]
                for flag_val, lay_name in ((True, "era_split"), (False, "s226_meff336")):
                    m_lay = (era_sub == flag_val)
                    if not np.any(m_lay):
                        continue
                    wb = compute_woodbury_asimov_metrics_batch(
                        s_30[m_lay], b_nonnu_30[m_lay], nf_30[m_lay], ot_30[m_lay], vmc_30[m_lay],
                        layout_mode=lay_name,
                    )
                    tgt = sl[m_lay]
                    out_sig_inc[tgt] = wb["sigma_xsec_inc"]
                    out_sig_30[tgt] = wb["sigma_30bin_tikh"]
                    out_ew_mid[tgt] = wb["ew_100_1000"]
                    out_ew_hi[tgt] = wb["ew_gt1000"]
                    out_z_leff[tgt] = wb["z_asimov_leff"]

                out_s[sl] = np.sum(s_30, axis=1)
                out_b_geom[sl] = np.sum(bg_30, axis=1)
                out_b_nu_nf[sl] = np.sum(nf_30, axis=1)
                out_b_nu_ot[sl] = np.sum(ot_30, axis=1)
                out_b_nh[sl] = np.sum(nh_30, axis=1)
                out_b_ineff[sl] = np.sum(ineff_30, axis=1)
                out_b_cosmic[sl] = b_cos_c
                out_b_beamgas[sl] = b_bg_c
                out_b_fake[sl] = b_fk_c
                out_b_nonnu[sl] = out_b_geom[sl] + out_b_nh[sl] + out_b_ineff[sl] + out_b_cosmic[sl] + out_b_beamgas[sl] + out_b_fake[sl]
                out_b_tot[sl] = out_b_nonnu[sl] + out_b_nu_nf[sl] + out_b_nu_ot[sl]
                out_b_ul90[sl] = out_b_nonnu[sl] + 1.28155 * np.sqrt(np.maximum(np.sum(bg_w2 + nh_w2 + ineff_w2, axis=1), 0.0) + (0.25 * out_b_nonnu[sl]) ** 2)
                out_cr_prompt[sl] = crp_tot_c
                out_zone[sl] = np.where(out_b_nonnu[sl] < 0.50, 0, np.where(out_b_nonnu[sl] < 2.0, 1, 2)).astype(np.int8)

        sat_query_s = time.perf_counter() - t_q0

        score_pre = out_sig_inc + 0.05 * (out_zone == 2).astype(np.float64) + np.where(out_s > 10.0, 0.0, 10.0)
        order_pre = np.argsort(score_pre, kind="mergesort")
        k_lik = min(int(top_k_likelihood), n_rules)
        top_k_idx = order_pre[:k_lik]

        # Single batched `TimingBkgLikelihoodCore.hpp` launch on top-k respecting each rule's `timing_wp`!
        # When all scanned rules are `T0_quiet_only`, still run a diagnostic T1 batch on top-min(256, n_rules)
        # to exercise & verify frozen CUDA/native parity (< 1e-6) WITHOUT merging into T0 outputs!
        t_l0 = time.perf_counter()
        cr_m = self._measured_cr_timing
        n_w1_glob = max(1.0, cr_m.get("n_w1_tot", 1.0))
        n_w1_ul_cr = max(1.0, cr_m.get("n_w1_ul", n_w1_glob))
        w_eff_2h = max(1.0, float(cr_m.get("w_eff_2h", 1.0)))
        w_eff_1h = max(1.0, float(cr_m.get("w_eff_1h", 1.0)))

        def _build_sat_lik_kw(idx_r: int, allow_2h: bool, allow_1h: bool) -> dict[str, Any]:
            s_val = max(0.0, float(out_s[idx_r]))
            cr_p = max(1.0, float(out_cr_prompt[idx_r]))
            bg_val = max(0.0, float(out_b_geom[idx_r]))
            nh_val = max(0.0, float(out_b_nh[idx_r]))
            # Independent unclipped per-channel transfers + exact B1_CR / B2_CR Kish scaling!
            transfer_ul_raw = max(1e-4, cr_p / n_w1_ul_cr)
            transfer_ul_2h = transfer_ul_raw * w_eff_2h
            transfer_ul_1h = transfer_ul_raw * w_eff_1h
            n_1h0 = max(0.0, cr_m.get("f_1h0", 0.0) * cr_p)
            n_1h1 = max(0.0, cr_m.get("f_1h1", 0.0) * cr_p)
            return {
                "allow_2hit": allow_2h,
                "allow_1hit": allow_1h,
                "b1_strata": [
                    tbl_frozen.B1StratumInput(
                        label="sat_q0",
                        n_sr_prompt=(cr_p / 0.85) * (w_eff_2h ** 2),
                        n_cr_prompt=(max(cr_p, n_w1_glob) / 0.85) * w_eff_2h,
                        n_cr_tail0=cr_m.get("n_w2_t0", 0.0),
                        n_cr_tail1=cr_m.get("n_w2_t1", 0.0),
                    )
                ],
                "n_sr_1hit_prompt_0": n_1h0,
                "n_sr_1hit_prompt_1": n_1h1,
                "n_cr_1hit_prompt_0": max(1.0, cr_m.get("f_1h0", 0.0) * n_w1_glob) / w_eff_1h,
                "n_cr_1hit_prompt_1": max(1.0, cr_m.get("f_1h1", 0.0) * n_w1_glob) / w_eff_1h,
                # Exact integer per-layer 1-hit counts (NEVER fractional 0.5*n_w2_1h!)
                "n_tail0_single": cr_m.get("n_w2_1h0", 0.0),
                "n_tail1_single": cr_m.get("n_w2_1h1", 0.0),
                "n_tail_denom": max(1.0, (cr_m.get("f_1h0", 0.0) + cr_m.get("f_1h1", 0.0)) * n_w1_glob),
                # B3 observed delayed counts strictly from CR-UltraLowPz (independent per-channel Kish w_eff!)
                "n_cr_obs_2h": cr_m.get("n_ul_obs_2h", 0.0),
                "mu_cr_genie_2h": cr_m.get("mu_cr_genie_2h", 0.0),
                "mu_cr_genie_2h_sumw2": cr_m.get("mu_cr_genie_2h_sumw2", 0.0),
                "n_cr_obs_1h": cr_m.get("n_ul_obs_1h", 0.0),
                "mu_cr_genie_1h": cr_m.get("mu_cr_genie_1h", 0.0),
                "mu_cr_genie_1h_sumw2": cr_m.get("mu_cr_genie_1h_sumw2", 0.0),
                "transfer_sr_cr": transfer_ul_2h,
                "transfer_sr_cr_2h": transfer_ul_2h,
                "transfer_sr_cr_1h": transfer_ul_1h,
                "sigma_ln_transfer": 0.20,
                "n_edge_obs": 0.0,
                "mu_edge_genie": 0.0,
                "n_edge_denom": 2500.0,
                "grazing_sr_za_bound": 0.0,
                "n_sr_za_obs": s_val + bg_val + nh_val,
                "mu_sr_za_genie": s_val,
                "mu_sr_za_genie_sumw2": 0.05 * s_val,
                "n_acc_hits_beam1": cr_m.get("hits_b1", 0.0),
                "n_acc_denom_beam1": cr_m.get("denom_b1", 1.0e5),
                "n_acc_hits_emp_unp": cr_m.get("hits_eu", 0.0),
                "n_acc_denom_emp_unp": cr_m.get("denom_eu", 1.0e5),
            }

        kw_batch: list[dict[str, Any]] = []
        kw_rule_indices: list[int] = []
        for idx_r in top_k_idx:
            rr = rule_list[int(idx_r)]
            allow_2h = rr.timing_wp not in ("T0_quiet_only", "S0_only")
            allow_1h = rr.timing_wp in ("T1_timing_inclusive", "T1_full_zb")
            if not allow_2h and not allow_1h:
                continue
            kw_rule_indices.append(int(idx_r))
            kw_batch.append(_build_sat_lik_kw(int(idx_r), allow_2h, allow_1h))

        diag_t1_only = False
        if not kw_batch:
            diag_t1_only = True
            n_diag = min(256, n_rules)
            for idx_r in order_pre[:n_diag]:
                kw_rule_indices.append(int(idx_r))
                kw_batch.append(_build_sat_lik_kw(int(idx_r), True, True))

        j_batch = [build_joint_bkg_input_from_kwargs(kw) for kw in kw_batch]

        def _run_lik_batch() -> list[dict[str, Any]]:
            if not j_batch:
                return []
            return tbl_fast.evaluate_joint_background_batch_fast(
                j_batch,
                run_zero_genie=True,
                backend=self.likelihood_backend,
                device=self.likelihood_device,
            )

        try:
            lik_results = _run_lik_batch()
        finally:
            if self.likelihood_backend == "cupy":
                _release_gpu_pools()
        likelihood_batch_s = time.perf_counter() - t_l0

        # Merge ALL top-k `TimingBkgLikelihoodCore` outputs back into `out_b_acc`, `out_b_nonnu`, `out_b_ul90`, `out_zone`
        # strictly when `not diag_t1_only` (T0_quiet_only scans keep B_acc_timing = 0.0!).
        lik_by_rule_idx: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for pos_i, r_idx in enumerate(kw_rule_indices):
            lr = lik_results[pos_i]
            lik_by_rule_idx[r_idx] = (kw_batch[pos_i], lr)
            if not diag_t1_only:
                b_acc_c = float(lr["B_tot_central"])
                b_acc_u90 = float(lr["B_tot_UL90"])
                base_nonnu = float(out_b_nonnu[r_idx])
                base_ul_delta = max(0.0, float(out_b_ul90[r_idx]) - base_nonnu)
                out_b_acc[r_idx] = b_acc_c
                out_b_nonnu[r_idx] = base_nonnu + b_acc_c
                out_b_tot[r_idx] += b_acc_c
                out_b_ul90[r_idx] = out_b_nonnu[r_idx] + math.hypot(base_ul_delta, max(0.0, b_acc_u90 - b_acc_c))
                out_zone[r_idx] = np.int8(0 if out_b_nonnu[r_idx] < 0.50 else (1 if out_b_nonnu[r_idx] < 2.0 else 2))

        # Re-sort ALL rankings (`order`, `top500`, `pareto`, `top10`) AFTER merging `B_acc_timing` / `out_zone`!
        score_final = out_sig_inc + 0.05 * (out_zone == 2).astype(np.float64) + np.where(out_s > 10.0, 0.0, 10.0)
        order = np.argsort(score_final, kind="mergesort")

        # Mandatory `verify_frozen=True` parity check on top-N post-merge finalists (< 1e-6)!
        n_ver = min(int(verify_frozen_top_n), len(order))
        n_ver_checked = 0
        max_rel_diff = 0.0
        top10_finalists: list[dict[str, Any]] = []
        for rank_i in range(n_ver):
            r_idx = int(order[rank_i])
            diag_t1_ul90_val: float | None = None
            if r_idx in lik_by_rule_idx:
                kw_r, fast_r = lik_by_rule_idx[r_idx]
                ref_r = tbl_frozen.evaluate_joint_background(build_joint_bkg_input_from_kwargs(kw_r), run_zero_genie=True)
                n_ver_checked += 1
                for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
                    rv = float(ref_r[ck])
                    max_rel_diff = max(max_rel_diff, abs(float(fast_r[ck]) - rv) / max(1.0, abs(rv)))
                if max_rel_diff >= 1e-6:
                    raise RuntimeError(
                        f"SAT6DScanner verify_frozen FAILED at rank {rank_i}: max_rel_diff={max_rel_diff:.3e} >= 1e-6!"
                    )
                if diag_t1_only:
                    comps = {}
                    b_acc_ul90_val = 0.0
                    diag_t1_ul90_val = float(fast_r["B_tot_UL90"])
                else:
                    comps = extract_timing_components(fast_r)
                    b_acc_ul90_val = float(fast_r["B_tot_UL90"])
            else:
                comps = {}
                b_acc_ul90_val = 0.0
            rr = rule_list[r_idx]
            fin_entry: dict[str, Any] = {
                "rank": rank_i + 1,
                "rule_id": rr.rule_id,
                "coord_mode": rr.coord_mode,
                "tracking_mode": rr.tracking_mode,
                "layout_mode": rr.layout_mode,
                "timing_wp": rr.timing_wp,
                "use_vetogm_veto": rr.use_vetogm_veto,
                "r_max_mm": rr.r_max_mm,
                "r_ift_mm": rr.r_ift_mm,
                "r_vn_mm": rr.r_vn_mm,
                "d_in_vn_mm": rr.d_in_vn_mm,
                "d_in_box_mm": rr.d_in_box_mm,
                "theta_mrad": rr.theta_mrad,
                "pz_min_gev": rr.pz_min_gev,
                "S": float(out_s[r_idx]),
                "B_geom": float(out_b_geom[r_idx]),
                "B_nu_nf": float(out_b_nu_nf[r_idx]),
                "B_nu_ot": float(out_b_nu_ot[r_idx]),
                "B_acc_timing": float(out_b_acc[r_idx]),
                "B_nonnu": float(out_b_nonnu[r_idx]),
                "B_UL90": float(out_b_ul90[r_idx]),
                "B_acc_UL90": b_acc_ul90_val,
                "B_acc_components": comps,
                "sigma_xsec_inc": float(out_sig_inc[r_idx]),
                "sigma_xsec_inc_pct": float(100.0 * out_sig_inc[r_idx]),
                "sigma_30bin_tikh": float(out_sig_30[r_idx]),
                "sigma_30bin_tikh_pct": float(100.0 * out_sig_30[r_idx]),
                "zone": int(out_zone[r_idx]),
            }
            if diag_t1_ul90_val is not None:
                fin_entry["diag_t1_B_acc_UL90"] = diag_t1_ul90_val
            top10_finalists.append(fin_entry)

        top500_idx = order[: min(500, n_rules)]
        pareto_list: list[int] = []
        best_b = float("inf")
        for idx_p in order:
            bv = float(out_b_nonnu[idx_p])
            if bv < best_b - 1e-12:
                pareto_list.append(int(idx_p))
                best_b = bv
                if len(pareto_list) >= 250:
                    break
        pareto_idx = np.array(pareto_list, dtype=np.int64)

        # Export ALL 15 rule-parameter arrays + ALL 9 bkg classes + B_UL90 + unambiguous `*_pct` fields (#954 P0 #6f, #963)!
        rules_summary: dict[str, np.ndarray] = {
            # 15 rule-parameter arrays
            "rule_id": np.array([r.rule_id for r in rule_list], dtype="U32"),
            "coord_mode": np.array([r.coord_mode for r in rule_list], dtype="U16"),
            "tracking_mode": np.array([r.tracking_mode for r in rule_list], dtype="U16"),
            "layout_mode": np.array([r.layout_mode for r in rule_list], dtype="U16"),
            "charge_mode": np.array([r.charge_mode for r in rule_list], dtype="U16"),
            "use_vetogm_veto": np.array([r.use_vetogm_veto for r in rule_list], dtype=np.bool_),
            "use_calo_mip": np.array([r.use_calo_mip for r in rule_list], dtype=np.bool_),
            "r_max_mm": np.array([r.r_max_mm for r in rule_list], dtype=np.float64),
            "r_ift_mm": np.array([r.r_ift_mm for r in rule_list], dtype=np.float64),
            "r_vn_mm": np.array([r.r_vn_mm for r in rule_list], dtype=np.float64),
            "d_in_vn_mm": np.array([r.d_in_vn_mm for r in rule_list], dtype=np.float64),
            "d_in_box_mm": np.array([r.d_in_box_mm for r in rule_list], dtype=np.float64),
            "theta_mrad": np.array([r.theta_mrad for r in rule_list], dtype=np.float64),
            "pz_min_gev": np.array([r.pz_min_gev for r in rule_list], dtype=np.float64),
            "q_vn_cut_pc": np.array([r.q_vn_cut_pc for r in rule_list], dtype=np.float64),
            # Signal & all 9 background classes + B_UL90
            "S": out_s,
            "B_geom": out_b_geom,
            "B_ineff": out_b_ineff,
            "B_nh": out_b_nh,
            "B_nu_nf": out_b_nu_nf,
            "B_nu_ot": out_b_nu_ot,
            "B_cosmic": out_b_cosmic,
            "B_beamgas_noncoll": out_b_beamgas,
            "B_acc_timing": out_b_acc,
            "B_fake_sec": out_b_fake,
            "B_nonnu": out_b_nonnu,
            "B_tot": out_b_tot,
            "B_UL90": out_b_ul90,
            # Unambiguous fractional AND percent (`*_pct`) precision metrics
            "sigma_xsec_inc": out_sig_inc,
            "sigma_xsec_inc_pct": 100.0 * out_sig_inc,
            "sigma_30bin_tikh": out_sig_30,
            "sigma_30bin_tikh_pct": 100.0 * out_sig_30,
            "EW_100_1000": out_ew_mid,
            "EW_100_1000_pct": 100.0 * out_ew_mid,
            "EW_gt1000": out_ew_hi,
            "EW_gt1000_pct": 100.0 * out_ew_hi,
            "z_asimov_leff": out_z_leff,
            "zone": out_zone,
        }

        npz_path_str: str | None = None
        top500_tsv_str: str | None = None
        pareto_tsv_str: str | None = None

        if save_outputs:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            npz_file = cdir / "s227_atlas_scan_100k.npz"
            np.savez_compressed(npz_file, **rules_summary, top500_indices=top500_idx, pareto_indices=pareto_idx)
            npz_path_str = str(npz_file)

            adir = Path(atlas_out_dir) if atlas_out_dir is not None else (REPO_DIR / "workbook" / "stage227_study" / "atlas")
            adir.mkdir(parents=True, exist_ok=True)
            top500_file = adir / "s227_atlas_top500.tsv"
            pareto_file = adir / "s227_atlas_pareto.tsv"
            self._write_rules_tsv(top500_file, rule_list, top500_idx, rules_summary)
            self._write_rules_tsv(pareto_file, rule_list, pareto_idx, rules_summary)
            top500_tsv_str = str(top500_file)
            pareto_tsv_str = str(pareto_file)

        total_wall_s = time.perf_counter() - t_start
        return AtlasScanResult(
            n_rules_scanned=n_rules,
            total_wall_s=total_wall_s,
            sat_build_s=self._sat_build_s,
            sat_query_s=sat_query_s,
            likelihood_batch_s=likelihood_batch_s,
            top10_verify_frozen_max_rel_diff=max_rel_diff,
            likelihood_backend=self.likelihood_backend,
            sat_backend_circle=self.sat_circle._build_backend,
            sat_backend_box=self.sat_box._build_backend,
            rules_summary=rules_summary,
            top500_indices=top500_idx,
            pareto_indices=pareto_idx,
            top10_finalists=top10_finalists,
            npz_path=npz_path_str,
            top500_tsv_path=top500_tsv_str,
            pareto_tsv_path=pareto_tsv_str,
            meta={
                "schema_version": SCHEMA_VERSION,
                "blinding_guard_version": BLINDING_GUARD_VERSION,
                "zero_reduced_charge_global_enforced": True,
                "sat_bytes_fp64_per_mode": SAT_BYTES_FP64,
                "n_ablation_cells_16": 16,
                "diag_t1_only": bool(diag_t1_only),
                "n_verify_frozen_checked": int(n_ver_checked),
            },
        )

    @staticmethod
    def _write_rules_tsv(
        path: Path,
        rule_list: Sequence[CutRule],
        indices: np.ndarray,
        summary: Mapping[str, np.ndarray],
    ) -> None:
        header = (
            "rank\trule_id\tcoord_mode\ttracking_mode\tlayout_mode\tuse_vetogm\t"
            "r_max_mm\tr_ift_mm\tr_vn_mm\td_in_vn_mm\td_in_box_mm\ttheta_mrad\tpz_min_gev\t"
            "S\tB_geom\tB_nu_nf\tB_nu_ot\tB_nh\tB_ineff\tB_acc_timing\tB_nonnu\tB_UL90\tB_tot\t"
            "sigma_xsec_inc_pct\tsigma_30bin_tikh_pct\tEW_100_1000_pct\tEW_gt1000_pct\tzone\n"
        )
        lines = [header]
        for rank, idx in enumerate(indices, start=1):
            i = int(idx)
            r = rule_list[i]
            lines.append(
                f"{rank}\t{r.rule_id}\t{r.coord_mode}\t{r.tracking_mode}\t{r.layout_mode}\t{int(r.use_vetogm_veto)}\t"
                f"{r.r_max_mm:.1f}\t{r.r_ift_mm:.1f}\t{r.r_vn_mm:.1f}\t{r.d_in_vn_mm:.1f}\t{r.d_in_box_mm:.1f}\t"
                f"{r.theta_mrad:.1f}\t{r.pz_min_gev:.1f}\t"
                f"{summary['S'][i]:.4f}\t{summary['B_geom'][i]:.6e}\t{summary['B_nu_nf'][i]:.4f}\t"
                f"{summary['B_nu_ot'][i]:.4f}\t{summary['B_nh'][i]:.6e}\t{summary['B_ineff'][i]:.6e}\t"
                f"{summary['B_acc_timing'][i]:.6e}\t{summary['B_nonnu'][i]:.6e}\t{summary['B_UL90'][i]:.6e}\t{summary['B_tot'][i]:.4f}\t"
                f"{summary['sigma_xsec_inc_pct'][i]:.4f}\t{summary['sigma_30bin_tikh_pct'][i]:.4f}\t"
                f"{summary['EW_100_1000_pct'][i]:.4f}\t{summary['EW_gt1000_pct'][i]:.4f}\t{int(summary['zone'][i])}\n"
            )
        path.write_text("".join(lines), encoding="utf-8")
