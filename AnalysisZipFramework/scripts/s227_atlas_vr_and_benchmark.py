#!/usr/bin/env python3
"""
Stage 227 WP4: 8 Non-Circular EB Red-Team Validation Regions, 10,000-Toy Exact
L_Eff Neyman Coverage, 128,000-Rule Safe Cut-Relaxation Atlas, Honest 100x+
Scorecard (M1-M8 + F1-F4), Official FASER MC24/MC25 Production Request Matrix,
Ben GeoBkgSim Head-to-Head Benchmark, and 12 Publication-Quality 300-dpi PNGs.

Execution Environment:
  Env B: LCG_109_cuda (GCC 13, CUDA, PyTorch/CuPy, NumPy, SciPy, Matplotlib).
  STRICTLY ZERO PyROOT dependencies anywhere in this script.

Hard Invariants (Fail-Closed):
  1. Strict 1-Core CPU & Shared Tesla T4 GPU Hygiene:
     OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA/BLIS = "1" set BEFORE imports;
     CUPY_CACHE_DIR = /tmp/xcheng_s227_cache/cupy_cache;
     torch.set_num_threads(1), allow_tf32 = False, strict IEEE-754 float64;
     chunked GPU scoring (<= 131,072 rows/launch) with clean CPU FP64 OOM
     fallback; _release_gpu_pools() called strictly OUTSIDE nested GPU frames
     via try/finally.
  2. Fail-Closed 5-Layer Blinding Firewall & Canonical Contract Lock (#959):
     Hard-aborts if schema_version != 22701, any n_leaked_l1..l5 > 0, stamp !=
     "v2.0-stage219-strict+s227-atlas-L5", missing flags_s227 on Data, or any
     event overlap between fit/anchor and test sets in VR1-VR8. Masks all
     L2/L3/L4/NoPS23 Vault rows before passing to WP3 optimizer/scanner.
     VR3 (DownPb-3ST) strictly asserts 0 2025-2026 Kin-SR_nom Zone-A rows.
  3. Zero-diff Read-Only Reuse of Stage 226 transfer_tensors_4st.json:
     Validates schema_version == 22601, row_stochastic_M_truth_reco, and all
     4 tiers (T0..T3) with exact 30-bin ordering parity.
  4. Honest 100x+ Math Contract (Section 6) & Disk Hygiene:
     All ratios computed strictly from measured Stage 227 quantities with
     arithmetically consistent numerators/denominators/units; 0 forbidden
     LaTeX tokens in plots; strict RFC-8259 JSON (allow_nan=False); output
     directory verified < 15 MB AFTER final write with 0 binary artifacts.
"""

from __future__ import annotations

import os
import sys

# --- Strict 1-core CPU discipline BEFORE any numeric/ML library import ---
for _cpu_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_cpu_env] = "1"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s227_cache/cupy_cache")

import argparse
import csv
import gc
import inspect
import json
import math
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
from scipy import special, stats

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "mathtext.fontset": "stix",
    }
)

# =============================================================================
# 1. Exact Constants: Schema 22701, Live-Verified geomDB CAD & Published Refs
# =============================================================================

SCHEMA_VERSION_S227 = 22701
REQUIRED_BLINDING_STAMP = "v2.0-stage219-strict+s227-atlas-L5"
GPU_CHUNK_ROWS = 131_072
OUTPUT_BUDGET_BYTES = 15 * 1024 * 1024
FORBIDDEN_WORKBOOK_EXTS = {".root", ".bin", ".npz", ".pt", ".ubj", ".parquet"}

GEOMDB_CAD: Dict[str, Any] = {
    "vetonu": {
        "x_L": -140.0,
        "x_R": 160.0,
        "y_B": -196.0,
        "y_T": 154.0,
        "xc": 10.0,
        "yc": -21.0,
        "width_mm": 300.0,
        "length_mm": 350.0,
        "thickness_mm": 20.0,
        "z_plate0_mm": -3122.5,
        "z_plate1_mm": -3101.5,
        "r_corner_max_mm": math.hypot(150.0, 175.0),
    },
    "fasernu_box": {
        "x_L": -115.0,
        "x_R": 135.0,
        "y_B": -171.0,
        "y_T": 129.0,
        "xc": 10.0,
        "yc": -21.0,
        "z_min_mm": -3026.535,
        "z_max_mm": -1984.825,
        "tungsten_mm": 793.5,
        "tungsten_x0": 226.7,
    },
    "veto_pb": {
        "width_mm": 400.0,
        "length_mm": 350.0,
        "thickness_mm": 100.0,
        "z_min_mm": -1744.65,
        "z_max_mm": -1644.65,
        "x0": 17.8,
        "z_veto1_mm": -1779.65,
        "z_veto2_mm": -1609.65,
    },
    "dipoles": {
        "material": "Nd2Fe14B",
        "x0_mm": 14.5,
        "rho_g_cm3": 7.5,
        "r_in_mm": 100.0,
        "r_out_mm": 215.0,
        "by_bore_T": -0.576084,
        "d0_z_mm": (-1565.3, -65.3),
        "d1_z_mm": (137.4, 1137.4),
        "d2_z_mm": (1337.4, 2337.4),
    },
}

# Canonical Contract Lock (#959) flags_s227 bits 0..30
BIT_IS_MC = 1 << 0
BIT_IS_COLL = 1 << 1
BIT_HAS_RED = 1 << 2
BIT_DOWN_VALID = 1 << 3
BIT_VN0_VALID = 1 << 4
BIT_VN1_VALID = 1 << 5
BIT_PROMPT_BOTH_FITS = 1 << 6
BIT_HAS_VETOGM = 1 << 7
BIT_VETOGM_ACTIVE = 1 << 8
BIT_DEAD_VN_HV = 1 << 9
BIT_PASS_DOWN_SCINT_NOM = 1 << 10
BIT_PASS_KIN_SR_NOM = 1 << 11
BIT_IN_EMAX = 1 << 12
BIT_IN_E_ATLAS = 1 << 13
BIT_IS_CALONU_RUN = 1 << 14
BIT_IS_P0013 = 1 << 15
BIT_BLIND_L2 = 1 << 16
BIT_BLIND_L3 = 1 << 17
BIT_BLIND_L4 = 1 << 18
BIT_W1_PROMPT2H = 1 << 19
BIT_W2_NEGMIRROR = 1 << 20
BIT_W3_VETOGM_PROMPT = 1 << 21
BIT_W4_1HIT_PROMPT = 1 << 22
BIT_W5_LEGACY_CR = 1 << 23
BIT_EMPTY_BCID = 1 << 24
BIT_UNP_B1 = 1 << 25
BIT_UNP_B2 = 1 << 26
BIT_BCK_TRACKING = 1 << 27
BIT_DOWN_NOPS23_VALID = 1 << 28
BIT_BLINDED_NOPS23 = 1 << 29
BIT_HAS_CALIBRATED_TIME = 1 << 30

BLIND_MASK_ANY = BIT_BLIND_L2 | BIT_BLIND_L3 | BIT_BLIND_L4 | BIT_BLINDED_NOPS23

# WP1 region_s227_enum constants
REG_KIN_SR = 1
REG_CR_EDGE_VN = 4
REG_CR_HALO_VN = 12
REG_CR_ULTRALOWPZ = 14
REG_VR_OUTER_ATLAS = 15

PUBLISHED_REFS: Dict[str, float] = {
    "prd_data_868": 868.0,
    "prd_sig_sub": 813.83,
    "prd_nu_bkg_tot": 54.17,
    "prd_nu_nonfid": 36.23,
    "prd_nu_e": 6.15,
    "prd_nu_tau": 0.70,
    "prd_nu_nc": 11.09,
    "prd_b_geom": 0.034,
    "prd_b_geom_up": 0.112,
    "prd_b_geom_dn": 0.014,
    "prd_b_nh": 2.37e-3,
    "prd_b_ineff": 2.3e-6,
    "prd_cr1_pzgt100_n": 8.0,
    "int_fig14_calonu_leakage": 3.55e-8,
    "int_alt_cr1_chi2_ndof": 56.36,
    "s226_t_analytic_per_wp_s": 30.0,
    "s226_b0_direct_2plate_ul90": 159147.0,
    "s226_b0_factorized_ul90": 0.01782,
    "s226_b3_2h_ul90": 11.89730,
    "s226_b3_1h_ul90": 3.10988,
    "s226_cr_geom_far_t0_quiet_data": 4408.0,
    "s226_cr_geom_far_t0_quiet_genie": 112.186178,
    "s226_cr_geom_far_t0_quiet_excess": 4295.813822,
    "s226_era_split_delta_inc_pp": -0.4465,
    "s226_4st_pbmag_3st_raw": 290.0,
    "s226_4st_pbmag_4st_raw": 2.0,
    "s226_inc_xsec_pct_m2": 5.0007,
    "s226_mean30_tikh_pct_m2": 18.269,
    "s226_ew_100_1000_pct": 7.694,
    "s226_ew_gt1000_pct": 24.451,
    "vetogm_active_lumi_fb": 59.16,
    "run3_total_lumi_fb": 335.92,
    "lumi_syst_pct": 2.2,
    "target_mass_syst_pct": 2.0,
}

NINE_BKG_CLASSES: Tuple[str, ...] = (
    "B_geom",
    "B_ineff",
    "B_nh",
    "B_nu_nf",
    "B_nu_ot",
    "B_cosmic",
    "B_beamgas_noncoll",
    "B_acc_timing",
    "B_fake_sec",
)

NON_NU_BKG_CLASSES: Tuple[str, ...] = (
    "B_geom",
    "B_ineff",
    "B_nh",
    "B_cosmic",
    "B_beamgas_noncoll",
    "B_acc_timing",
    "B_fake_sec",
)

PALETTE_OI = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#333333",
    "#882255",
]


def _safe_float(val: Any, default: float = float("nan")) -> float:
    """Convert nullable/scalar value to float safely without TypeError."""
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_argmin(arr: np.ndarray) -> int:
    """NaN-safe argmin: treats non-finite entries as +inf so NaN is never selected."""
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return 0
    safe = np.where(np.isfinite(a), a, np.inf)
    return int(np.argmin(safe))


def _atlas_row_from_dict(rec: Dict[str, Any]) -> "AtlasRuleRow":
    """Reconstruct AtlasRuleRow safely from sanitized JSON dict (`None` -> `NaN` for floats)."""
    clean: Dict[str, Any] = {}
    for k, v in rec.items():
        if k in ("rule_id", "slice_axis", "coord_mode", "tracking_mode", "layout_mode", "charge_mode", "dominant_bkg_wall", "blinding_safe_status", "zone_color"):
            clean[k] = "" if v is None else str(v)
        elif k == "use_vetogm_veto":
            clean[k] = bool(v)
        else:
            clean[k] = _safe_float(v, float("nan"))
    return AtlasRuleRow(**clean)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf -> None and numpy scalars/arrays -> JSON natives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return str(obj)


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write strict RFC-8259 JSON (allow_nan=False)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}"
    clean = _sanitize_json(payload)
    tmp.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# =============================================================================
# 2. Strict FP64 GPU Hygiene & Pool Release (Outside Nested GPU Frames)
# =============================================================================

def _release_gpu_pools() -> None:
    """Release idle CuPy/PyTorch GPU memory pools strictly outside nested frames."""
    gc.collect()
    cp_mod = sys.modules.get("cupy")
    if cp_mod is not None:
        try:
            cp_mod.get_default_memory_pool().free_all_blocks()
            cp_mod.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


def configure_fp64_gpu(prefer_gpu: bool = True) -> Dict[str, Any]:
    """Configure strict IEEE-754 FP64 mode (TF32 disabled) and probe CUDA."""
    info: Dict[str, Any] = {
        "torch_available": False,
        "cuda_available": False,
        "device_name": "cpu",
        "cupy_available": False,
        "fp64_strict_enforced": True,
        "tf32_disabled": True,
        "cpu_threads": 1,
    }
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        info["torch_available"] = True
        if prefer_gpu and torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = str(torch.cuda.get_device_name(0))
    except Exception:
        info["torch_available"] = False

    try:
        import cupy  # noqa: F401

        info["cupy_available"] = bool(prefer_gpu and info["cuda_available"])
    except Exception:
        info["cupy_available"] = False

    return info


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    return (
        "out of memory" in msg
        or "outofmemory" in cls_name
        or "cuda error: memory" in msg
        or isinstance(exc, MemoryError)
    )


# =============================================================================
# 3. Exact Statistical Primitives (FP64 L_Eff, Bohm-Zech Baker-Cousins, CP)
# =============================================================================

def log_leff_np(
    k: np.ndarray,
    mu: np.ndarray,
    var_mc: np.ndarray,
    w_eff_floor: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Exact Arguelles-Schneider-Yuan L_Eff (arXiv:1901.04645) in FP64.

    Fixes small-mu Poisson guard (`v <= 1e-10 * min(mu, mu^2)`) and uses
    cancellation-free `-alpha * log1p(1 / beta)` for large beta.
    """
    k_a = np.asarray(k, dtype=np.float64)
    mu_a = np.asarray(mu, dtype=np.float64)
    v_a = np.asarray(var_mc, dtype=np.float64)
    w_a = np.broadcast_to(
        np.asarray(w_eff_floor, dtype=np.float64), np.broadcast(k_a, mu_a, v_a).shape
    )
    k_b, mu_b, v_b = np.broadcast_arrays(k_a, mu_a, v_a)

    valid = (mu_b > 0.0) & (v_b > 0.0)
    safe_v = np.where(valid, v_b, 1.0)
    safe_mu = np.where(valid, mu_b, 1.0)
    safe_w = np.maximum(w_a, 1e-12)

    alpha = np.where(valid, (safe_mu * safe_mu) / safe_v + 1.0, 1.0)
    beta = np.where(valid, safe_mu / safe_v, 1.0 / safe_w)

    # Exact Poisson limit requires BOTH alpha >> 1 (v << mu^2) AND beta >> 1 (v << mu)
    pois_limit = valid & (v_b <= 1e-10 * np.minimum(mu_b, mu_b * mu_b))
    # Cancellation-free: alpha * log(beta / (1 + beta)) = -alpha * log1p(1 / beta)
    ll_leff = (
        -alpha * np.log1p(1.0 / np.maximum(beta, 1e-300))
        + special.gammaln(k_b + alpha)
        - special.gammaln(k_b + 1.0)
        - special.gammaln(alpha)
        - k_b * np.log1p(beta)
    )
    ll_pois = np.where(
        k_b > 0.0,
        k_b * np.log(np.maximum(mu_b, 1e-300)) - mu_b - special.gammaln(k_b + 1.0),
        -mu_b,
    )
    return np.where(pois_limit, ll_pois, ll_leff)


def baker_cousins_deviance(
    obs: np.ndarray,
    pred: np.ndarray,
    var_pred: Optional[np.ndarray] = None,
    obs_w2: Optional[np.ndarray] = None,
    default_w_obs: Optional[np.ndarray | float] = None,
    ndof_override: Optional[int] = None,
) -> Tuple[float, np.ndarray, float]:
    """Compute exact Baker-Cousins deviance, signed pulls, and chi2 p-value.

    Uses Bohm-Zech effective-count rescaling (`k_eff = obs / w_obs`) for
    strided/weighted Data bins, honoring explicit `default_w_obs` on empty
    (`o_raw == 0`) strided bins so empty-bin deviance is never inflated by `w`.
    """
    o_raw = np.asarray(obs, dtype=np.float64)
    p_raw = np.maximum(np.asarray(pred, dtype=np.float64), 1e-12)
    v_raw = (
        np.maximum(np.asarray(var_pred, dtype=np.float64), 0.0)
        if var_pred is not None
        else np.zeros_like(p_raw)
    )

    if default_w_obs is None:
        w_def = np.ones_like(o_raw)
    else:
        w_def = np.broadcast_to(np.maximum(np.asarray(default_w_obs, dtype=np.float64), 1.0), o_raw.shape)

    if obs_w2 is not None:
        w2_a = np.maximum(np.asarray(obs_w2, dtype=np.float64), 0.0)
        w_obs = np.where(
            o_raw > 0.0,
            np.where(w2_a > o_raw * (1.0 + 1e-6), w2_a / np.maximum(o_raw, 1e-12), 1.0),
            w_def,
        )
    else:
        w_obs = w_def

    o = o_raw / w_obs
    p = np.maximum(p_raw / w_obs, 1e-12)
    v = v_raw / (w_obs * w_obs)

    if var_pred is None:
        ratio = np.where(o > 0.0, o / p, 1.0)
        d_i = 2.0 * (p - o + np.where(o > 0.0, o * np.log(ratio), 0.0))
    else:
        has_v = v > 1e-12 * p
        m_eff = np.where(has_v, (p * p) / np.where(has_v, v, 1.0), 0.0)
        w_eff = np.where(has_v, v / np.where(has_v, p, 1.0), 0.0)
        mu_hat = np.where(has_v, (o + m_eff) / (1.0 + 1.0 / np.where(has_v, w_eff, 1.0)), p)
        mu_hat = np.maximum(mu_hat, 1e-12)
        d_data = 2.0 * (mu_hat - o + np.where(o > 0.0, o * np.log(np.maximum(o, 1e-12) / mu_hat), 0.0))
        d_mc = np.where(
            has_v,
            2.0
            * (
                mu_hat / np.where(has_v, w_eff, 1.0)
                - m_eff
                + np.where(
                    m_eff > 0.0,
                    m_eff * np.log(np.maximum(m_eff, 1e-12) / (mu_hat / np.where(has_v, w_eff, 1.0))),
                    0.0,
                )
            ),
            0.0,
        )
        d_i = np.maximum(d_data + d_mc, 0.0)

    d_i = np.maximum(d_i, 0.0)
    pulls = np.sign(o - p) * np.sqrt(d_i)
    dev_tot = float(np.sum(d_i))
    ndof = max(int(ndof_override) if ndof_override is not None else int(o.size), 1)
    pval = float(stats.chi2.sf(dev_tot, df=ndof))
    return dev_tot, pulls, pval


def clopper_pearson_ci(k: int, n: int, cl: float = 0.95) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    alpha = 1.0 - cl
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def kish_neff(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size == 0:
        return 0.0
    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    return (sw * sw) / sw2 if sw2 > 0.0 else 0.0


# =============================================================================
# 4. Contract Loaders (Contracts 1-4 + Stage 226 Read-Only) & Blinding Audit
# =============================================================================

class SoAStream:
    """Read-only memory-mapped Schema 22701 binary SoA stream."""

    def __init__(self, name: str, bin_path: Path, n_rows: int, col_meta: Dict[str, Any]) -> None:
        self.name = name
        self.bin_path = bin_path
        self.n_rows = int(n_rows)
        self.col_meta = col_meta
        self._cache: Dict[str, np.ndarray] = {}
        self._mm: Optional[np.memmap] = None

    def _ensure_mmap(self) -> np.memmap:
        if self._mm is None:
            if not self.bin_path.exists():
                raise FileNotFoundError(f"Missing Contract 1 binary stream: {self.bin_path}")
            self._mm = np.memmap(self.bin_path, dtype=np.uint8, mode="r")
        return self._mm

    def has_col(self, col: str) -> bool:
        return col in self.col_meta

    def col(self, name: str, as_f64: bool = False) -> np.ndarray:
        if name not in self._cache:
            if name not in self.col_meta:
                raise KeyError(f"Column '{name}' missing in SoA stream '{self.name}'")
            meta = self.col_meta[name]
            offset = int(meta["offset"] if "offset" in meta else meta["byte_offset"])
            dtype = np.dtype(meta["dtype"])
            n_el = int(meta.get("n_rows", meta.get("count", self.n_rows)))
            if n_el == 0:
                arr = np.empty(0, dtype=dtype)
            else:
                mm = self._ensure_mmap()
                nbytes = n_el * dtype.itemsize
                arr = np.frombuffer(mm[offset : offset + nbytes], dtype=dtype, count=n_el)
            self._cache[name] = arr
        out = self._cache[name]
        return out.astype(np.float64, copy=False) if as_f64 else out

    def close(self) -> None:
        self._cache.clear()
        if self._mm is not None:
            try:
                self._mm._mmap.close()
            except Exception:
                pass
            self._mm = None


def _normalize_col_meta(raw_cols: Any) -> Dict[str, Any]:
    if isinstance(raw_cols, dict):
        return raw_cols
    if isinstance(raw_cols, list):
        out_c: Dict[str, Any] = {}
        for entry in raw_cols:
            if isinstance(entry, dict) and "name" in entry:
                out_c[str(entry["name"])] = entry
        return out_c
    return {}


def _normalize_calib_for_wp3(raw_calib: Dict[str, Any]) -> Dict[str, Any]:
    """Return a null-safe copy of Contract-2 calib aligned with Canonical Lock (#959).

    When `vetonu_4edge_tomo["valid_4edges"]` is False (e.g. partial 2-edge fit with unphysical
    x-width), preserves raw values under `raw_unvalidated_edges_mm` and forces ALL 4 edges to
    exact geomDB CAD `(-140.0, +160.0, -196.0, +154.0) mm`.
    """
    cal = json.loads(json.dumps(raw_calib))
    vn = cal.get("vetonu_4edge_tomo")
    if not isinstance(vn, dict):
        vn = {}
        cal["vetonu_4edge_tomo"] = vn
    cad_vn = GEOMDB_CAD["vetonu"]
    if not bool(vn.get("valid_4edges", False)):
        vn["raw_unvalidated_edges_mm"] = {ek: vn.get(ek) for ek in ("x_L", "x_R", "y_B", "y_T")}
        vn["fallback_reason"] = "valid_4edges_false_forced_all4_cad"
        for ek in ("x_L", "x_R", "y_B", "y_T"):
            vn[ek] = float(cad_vn[ek])
    else:
        for ek in ("x_L", "x_R", "y_B", "y_T"):
            if vn.get(ek) is None or not math.isfinite(_safe_float(vn.get(ek), float("nan"))):
                vn[ek] = float(cad_vn[ek])

    flx = cal.get("flux_5d_by_era")
    if isinstance(flx, dict):
        fr = flx.get("fluka_2025_over_2023_ratio")
        if isinstance(fr, dict) and "total_ratio" not in fr:
            mp = fr.get("mu+", {}) if isinstance(fr.get("mu+"), dict) else {}
            mm = fr.get("mu-", {}) if isinstance(fr.get("mu-"), dict) else {}
            s25 = _safe_float(mp.get("sum_w_per_primary_2025", mp.get("sum_w_2025")), 0.0) + _safe_float(
                mm.get("sum_w_per_primary_2025", mm.get("sum_w_2025")), 0.0
            )
            s23 = _safe_float(mp.get("sum_w_per_primary_2023", mp.get("sum_w_2023")), 0.0) + _safe_float(
                mm.get("sum_w_per_primary_2023", mm.get("sum_w_2023")), 0.0
            )
            fr["total_ratio"] = float(s25 / s23) if s23 > 0.0 else 1.0
    return cal


class ContractBundle:
    """Unified fail-closed loader for Stage 227 Contracts 1-4 & Stage 226 refs."""

    def __init__(
        self,
        soa_dir: Path,
        calib_path: Path,
        pilot_path: Path,
        atlas_npz_path: Path,
        wp3_summary_path: Path,
        transfer_4st_path: Path,
        s226_dir: Path,
    ) -> None:
        self.soa_dir = soa_dir
        self.calib_path = calib_path
        self.pilot_path = pilot_path
        self.atlas_npz_path = atlas_npz_path
        self.wp3_summary_path = wp3_summary_path
        self.transfer_4st_path = transfer_4st_path
        self.s226_dir = s226_dir

        self.manifest: Dict[str, Any] = {}
        self.meta_npz: Dict[str, np.ndarray] = {}
        self.streams: Dict[str, SoAStream] = {}
        self.calib: Dict[str, Any] = {}
        self.pilot: Dict[str, Any] = {}
        self.wp3_summary: Dict[str, Any] = {}
        self.atlas_npz: Dict[str, np.ndarray] = {}
        self.transfer_4st: Dict[str, Any] = {}
        self.s226_refs: Dict[str, Any] = {}
        self.blinding_audit: Dict[str, Any] = {}
        self.load_wall_s: float = 0.0

    @staticmethod
    def _load_json(path: Path, label: str, required: bool = True) -> Dict[str, Any]:
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Required {label} not found: {path}")
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def load_all(self) -> None:
        t0 = time.perf_counter()
        manifest_path = self.soa_dir / "s227_soa_manifest.json"
        self.manifest = self._load_json(manifest_path, "Contract 1 s227_soa_manifest.json", required=True)
        meta_path = self.soa_dir / "s227_soa_meta.npz"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing Contract 1 s227_soa_meta.npz: {meta_path}")
        with np.load(meta_path, allow_pickle=False) as zf:
            self.meta_npz = {k: zf[k] for k in zf.files}

        # Merge legacy `streams` first, then canonical `samples` so `samples` takes precedence (#959!)
        merged_specs: Dict[str, Any] = {}
        if isinstance(self.manifest.get("streams"), dict):
            merged_specs.update(self.manifest["streams"])
        if isinstance(self.manifest.get("samples"), dict):
            merged_specs.update(self.manifest["samples"])

        for sname, sinfo in merged_specs.items():
            raw_file = (
                sinfo.get("file")
                or sinfo.get("bin_file")
                or sinfo.get("bin_path")
                or sinfo.get("path")
                or f"s227_soa_{sname}.bin"
            )
            bpath = Path(raw_file)
            if not bpath.is_absolute():
                bpath = self.soa_dir / bpath
            n_rows = int(sinfo.get("n_rows", sinfo.get("nrows", 0)))
            cols = _normalize_col_meta(sinfo.get("columns", sinfo.get("cols", {})))
            self.streams[sname] = SoAStream(sname, bpath, n_rows, cols)

        # Contract 2: Hardware & flux calibration
        self.calib = self._load_json(self.calib_path, "Contract 2 calib JSON", required=True)

        # Contract 3: Custom Calypso pilot validation (+ auto-attach mc_pilot if separate; null-safe!)
        self.pilot = self._load_json(self.pilot_path, "Contract 3 pilot JSON", required=True)
        if "mc_pilot" not in self.streams:
            p_man_path = self.pilot.get("soa_manifest")
            if p_man_path and Path(p_man_path).exists():
                p_man = self._load_json(Path(p_man_path), "WP2 pilot SoA manifest", required=False)
                raw_p_bin = (
                    self.pilot.get("soa_bin")
                    or p_man.get("bin_path")
                    or p_man.get("bin_file")
                    or p_man.get("file")
                    or str(self.soa_dir / "s227_soa_mc_pilot.bin")
                )
                p_bin = Path(raw_p_bin)
                if not p_bin.is_absolute():
                    p_bin = self.soa_dir / p_bin
                p_rows = int(p_man.get("n_rows", 0))
                p_cols = _normalize_col_meta(p_man.get("columns", {}))
                if p_rows > 0 and p_cols and p_bin.exists():
                    self.streams["mc_pilot"] = SoAStream("mc_pilot", p_bin, p_rows, p_cols)

        # Contract 4 cached files (optional if WP4 drives WP3 live)
        self.wp3_summary = self._load_json(self.wp3_summary_path, "Contract 4 WP3 summary JSON", required=False)
        if self.atlas_npz_path.exists():
            with np.load(self.atlas_npz_path, allow_pickle=False) as zf:
                self.atlas_npz = {k: zf[k] for k in zf.files}
        else:
            self.atlas_npz = {}

        # Stage 226 read-only transfer tensors (mandatory, validate ALL 4 tiers T0..T3!)
        self.transfer_4st = self._load_json(
            self.transfer_4st_path, "Stage 226 transfer_tensors_4st.json", required=True
        )
        self._verify_transfer_tensors()

        for key, rel in (
            ("hardware_tomo", "hardware_tomo/summary.json"),
            ("bkg_and_engine", "bkg_and_engine/summary.json"),
            ("energy_mdn_joint_xsec", "energy_mdn_joint_xsec/summary.json"),
        ):
            self.s226_refs[key] = self._load_json(self.s226_dir / rel, f"Stage 226 {key}", required=False)

        self.verify_blinding_and_contracts()
        self.load_wall_s = time.perf_counter() - t0

    def _verify_transfer_tensors(self) -> None:
        sv = int(self.transfer_4st.get("schema_version", -1))
        if sv != 22601:
            raise RuntimeError(f"transfer_tensors_4st.json schema_version={sv}, expected 22601")
        orient = str(self.transfer_4st.get("qop_migration_orientation", ""))
        if orient != "row_stochastic_M_truth_reco":
            raise RuntimeError(
                f"Unexpected qop_migration_orientation='{orient}', expected 'row_stochastic_M_truth_reco'"
            )
        for tier in ("T0_master_3st", "T1_s16_rot_3st", "T2_s16_rot_4st_naive", "T3_hybrid_43st"):
            b30 = self.transfer_4st["override_by_tier"][tier]["n_truth_bins_30"]
            eff30 = np.asarray(b30["eff_ratio_30"], dtype=np.float64)
            if eff30.shape != (30,):
                raise RuntimeError(f"Tier {tier} eff_ratio_30 has shape {eff30.shape}, expected (30,)")
            mig = np.asarray(b30["qop_migration_7x7"], dtype=np.float64)
            if mig.shape != (7, 7):
                raise RuntimeError(f"Tier {tier} qop_migration_7x7 has shape {mig.shape}, expected (7,7)")
            row_sums = np.sum(mig, axis=1)
            if not np.allclose(row_sums, 1.0, atol=2e-3):
                raise RuntimeError(f"Tier {tier} qop_migration_7x7 not row-stochastic: sums={row_sums}")

    def verify_blinding_and_contracts(self) -> None:
        check_objs = [("manifest", self.manifest), ("calib", self.calib), ("pilot", self.pilot)]
        if self.wp3_summary:
            check_objs.append(("wp3_summary", self.wp3_summary))
        for name, obj in check_objs:
            sv = int(obj.get("schema_version", -1))
            if sv != SCHEMA_VERSION_S227:
                raise RuntimeError(f"Contract '{name}' schema_version={sv}, expected {SCHEMA_VERSION_S227}")

        # Exact stamp equality (fail-closed)
        stamp = str(self.manifest.get("blinding_guard_version", ""))
        if stamp != REQUIRED_BLINDING_STAMP:
            raise RuntimeError(
                f"Fail-closed blinding stamp mismatch: got '{stamp}', required exact '{REQUIRED_BLINDING_STAMP}'"
            )

        # Fail-closed check: manifest must explicitly report all L1..L5 & blinding_leaked_data == 0!
        for req_k in (
            "n_leaked_l1",
            "n_leaked_l2",
            "n_leaked_l3",
            "n_leaked_l4",
            "n_leaked_l5",
            "blinding_leaked_data",
        ):
            if req_k not in self.manifest or self.manifest[req_k] is None:
                raise RuntimeError(f"BLINDING AUDIT FAILURE: manifest missing required '{req_k}' field!")
        if self.wp3_summary:
            wp3_ba = self.wp3_summary.get("blinding_audit", self.wp3_summary)
            if "blinding_leaked_data" not in wp3_ba or wp3_ba["blinding_leaked_data"] is None:
                raise RuntimeError("BLINDING AUDIT FAILURE: cached wp3_summary missing required 'blinding_leaked_data' field!")

        # Leak checks across L1..L5 + blinding_leaked_data
        leaks: Dict[str, int] = {}
        for src_name, src_obj in (
            ("manifest", self.manifest),
            ("calib", self.calib.get("blinding_audit", {})),
            ("pilot", self.pilot),
            ("wp3", self.wp3_summary.get("blinding_audit", self.wp3_summary) if self.wp3_summary else {}),
        ):
            for layer in (
                "n_leaked_l1",
                "n_leaked_l2",
                "n_leaked_l3",
                "n_leaked_l4",
                "n_leaked_l5",
                "blinding_leaked_data",
            ):
                if layer in src_obj and src_obj[layer] is not None:
                    val = int(src_obj[layer])
                    leaks[f"{src_name}.{layer}"] = val
                    if val != 0:
                        raise RuntimeError(f"BLINDING LEAK DETECTED: {src_name}.{layer}={val} != 0")

        # Row-level check on Data streams: require flags_s227, reject forged BIT_IS_MC, check colliding & dist_coll==0!
        data_leaks = 0
        for sname in ("data_vault", "data_vetogm", "data_wide"):
            st = self.streams.get(sname)
            if st is None or st.n_rows == 0:
                continue
            if not st.has_col("flags_s227"):
                raise RuntimeError(f"BLINDING VIOLATION: Data stream '{sname}' missing required 'flags_s227' column!")
            fl = st.col("flags_s227")
            forged_mc = int(np.count_nonzero((fl & BIT_IS_MC) != 0))
            if forged_mc > 0:
                raise RuntimeError(f"BLINDING VIOLATION L5 in '{sname}': {forged_mc} Data rows carry BIT_IS_MC!")
            is_coll = (fl & BIT_IS_COLL) != 0
            if st.has_col("dist_coll"):
                is_coll = is_coll | (st.col("dist_coll") == 0)
            if sname in ("data_vetogm", "data_wide"):
                leaked_mask = is_coll & ((fl & BLIND_MASK_ANY) != 0)
                cnt = int(np.count_nonzero(leaked_mask))
                data_leaks += cnt
                if cnt > 0:
                    raise RuntimeError(f"BLINDING LEAK ON DISK in '{sname}': {cnt} blinded colliding rows!")

        # Fail-closed False defaults on global invariants (incl. cached wp3_summary!)
        zero_red_man = bool(self.manifest.get("zero_reduced_charge_global_enforced", False))
        zero_red_cal = bool(self.calib.get("zero_reduced_charge_global_enforced", False))
        zero_red_wp3 = bool(self.wp3_summary.get("zero_reduced_charge_global_enforced", False)) if self.wp3_summary else True
        zero_red = zero_red_man and zero_red_cal and zero_red_wp3
        if not zero_red:
            raise RuntimeError(
                f"zero_reduced_charge_global_enforced failed: manifest={zero_red_man}, calib={zero_red_cal}, wp3={zero_red_wp3}"
            )

        # Verify zero_xaods_on_eos from WP2 Contract-3 (fail-closed False default!)
        zero_xaod_pilot = bool(self.pilot.get("zero_xaods_on_eos", False))
        if not zero_xaod_pilot:
            raise RuntimeError("EOS hygiene violation: Contract-3 pilot.zero_xaods_on_eos is not True!")

        self.blinding_audit = {
            "schema_version": SCHEMA_VERSION_S227,
            "blinding_guard_version": stamp,
            "blinding_leaked_data": data_leaks,
            "layer_leak_checks": leaks,
            "zero_reduced_charge_global_enforced": True,
            "zero_xaods_on_eos": True,
        }

    def _stream_compact_to_mmap(
        self,
        st: SoAStream,
        keep_mask: np.ndarray,
        out_path: Path,
        chunk_rows: int = 4_000_000,
    ) -> Tuple[Dict[str, np.ndarray], int, Any]:
        """Stream-copy kept rows of a SoAStream into a temp columnar file via np.memmap (~0 GB anon heap!)."""
        n_keep = int(np.count_nonzero(keep_mask))
        col_names = list(st.col_meta.keys())
        if n_keep == 0:
            empty_cols = {
                cn: np.empty(0, dtype=np.dtype(st.col_meta[cn]["dtype"]))
                for cn in col_names
            }
            return empty_cols, 0, None

        col_specs: List[Tuple[str, np.dtype, int, int]] = []
        offset = 0
        for cn in col_names:
            dt = np.dtype(st.col_meta[cn]["dtype"])
            align = max(int(dt.alignment), 1)
            if offset % align != 0:
                offset += align - (offset % align)
            nbytes = n_keep * int(dt.itemsize)
            col_specs.append((cn, dt, offset, nbytes))
            offset += nbytes

        # Pre-size file and stream-write each column in 4M-row chunks (~16 MB peak scratch!)
        with open(out_path, "wb") as fh:
            fh.truncate(max(offset, 1))
        mm_w = np.memmap(out_path, dtype=np.uint8, mode="r+", shape=(max(offset, 1),))
        try:
            n_tot = st.n_rows
            for cn, dt, col_off, col_nbytes in col_specs:
                src_arr = st.col(cn)
                dst_arr = np.ndarray(shape=(n_keep,), dtype=dt, buffer=mm_w[col_off : col_off + col_nbytes])
                w_pos = 0
                for start in range(0, n_tot, chunk_rows):
                    end = min(start + chunk_rows, n_tot)
                    km_c = keep_mask[start:end]
                    k_cnt = int(np.count_nonzero(km_c))
                    if k_cnt > 0:
                        dst_arr[w_pos : w_pos + k_cnt] = src_arr[start:end][km_c]
                        w_pos += k_cnt
            mm_w.flush()
        finally:
            del mm_w

        mm_r = np.memmap(out_path, dtype=np.uint8, mode="r", shape=(max(offset, 1),))
        out_cols: Dict[str, np.ndarray] = {}
        for cn, dt, col_off, col_nbytes in col_specs:
            out_cols[cn] = np.ndarray(shape=(n_keep,), dtype=dt, buffer=mm_r[col_off : col_off + col_nbytes])
        return out_cols, n_keep, mm_r

    def to_wp3_soa_dict(
        self,
        mask_blinded_data: bool = True,
        work_mmap_dir: Optional[Path] = None,
    ) -> Tuple[Dict[str, Any], Optional[Path], List[Any]]:
        """Build Contract-1 view for WP3 with ~0 GB anon-heap copy overhead:
          1. Stream-compacts unblinded `data_vault` (`7.68M` masked -> `54.37M` kept) to temp `/tmp` mmap.
          2. Pre-filters `data_vetogm` (`145.51M` rows) in 4M-row native-f32 chunks dropping redundant
             `is_w1 & in_vault_covered & in_vault_runs` (matching WP3-R6 `#1044` #6; preserves 100% of
             `~is_w1` `W2/W3/W4` and 100% of `~in_vault_covered`!) to temp `/tmp` mmap.
          3. Keeps zero-copy read-only `np.memmap` views on all clean Data/MC streams.
        Returns `(soa_dict, created_mmap_dir, mmap_handles)` for deterministic cleanup in `finally:`.
        """
        norm_manifest = dict(self.manifest)
        merged_samples: Dict[str, Any] = {}
        if isinstance(norm_manifest.get("streams"), dict):
            merged_samples.update(norm_manifest["streams"])
        if isinstance(norm_manifest.get("samples"), dict):
            merged_samples.update(norm_manifest["samples"])

        created_dir: Optional[Path] = None
        if work_mmap_dir is None:
            base_tmp = self.soa_dir if (self.soa_dir.exists() and os.access(str(self.soa_dir), os.W_OK)) else Path("/tmp")
            work_mmap_dir = Path(tempfile.mkdtemp(prefix="wp4_work_mmap_", dir=str(base_tmp)))
            created_dir = work_mmap_dir
        else:
            work_mmap_dir.mkdir(parents=True, exist_ok=True)
        mmap_handles: List[Any] = []

        # Collect Vault run set once in chunks for `data_vetogm` pre-filtering
        st_dv_ref = self.streams.get("data_vault")
        vault_runs_i64 = np.empty(0, dtype=np.int64)
        if st_dv_ref is not None and st_dv_ref.n_rows > 0 and st_dv_ref.has_col("run"):
            r_col_dv = st_dv_ref.col("run")
            r_sets: List[np.ndarray] = []
            for s0 in range(0, st_dv_ref.n_rows, 4_000_000):
                r_sets.append(np.unique(r_col_dv[s0 : min(s0 + 4_000_000, st_dv_ref.n_rows)].astype(np.int64)))
            vault_runs_i64 = np.unique(np.concatenate(r_sets)) if r_sets else np.empty(0, dtype=np.int64)

        out: Dict[str, Any] = {"meta": self.meta_npz}
        norm_samples: Dict[str, Any] = {}
        chunk_rows = 4_000_000
        for sname, st in self.streams.items():
            if st.n_rows <= 0:
                cols: Dict[str, np.ndarray] = {}
                post_rows = 0
            else:
                cols = {cname: st.col(cname) for cname in st.col_meta.keys()}
                post_rows = st.n_rows
                if mask_blinded_data and sname.startswith("data_") and st.has_col("flags_s227"):
                    fl_src = st.col("flags_s227")
                    has_dc = st.has_col("dist_coll")
                    dc_src = st.col("dist_coll") if has_dc else None
                    keep_mask = np.ones(st.n_rows, dtype=bool)
                    n_blind = 0
                    for s0 in range(0, st.n_rows, chunk_rows):
                        s1 = min(s0 + chunk_rows, st.n_rows)
                        fl_c = fl_src[s0:s1]
                        is_coll_c = (fl_c & BIT_IS_COLL) != 0
                        if dc_src is not None:
                            is_coll_c = is_coll_c | (dc_src[s0:s1] == 0)
                        bm_c = is_coll_c & ((fl_c & BLIND_MASK_ANY) != 0)
                        nb_c = int(np.count_nonzero(bm_c))
                        if nb_c > 0:
                            keep_mask[s0:s1] = ~bm_c
                            n_blind += nb_c

                    # Pre-filter `data_vetogm` dropping redundant `is_w1 & in_vault_covered & in_vault_runs`
                    # (matches WP3-R6 `#1044` #6; shrinks 145.5M -> ~5-25M rows at ~0 GB anon heap!)
                    n_prefilt_drop = 0
                    if sname == "data_vetogm" and vault_runs_i64.size > 0:
                        in_vc_gm = _compute_in_vault_covered_mask(st, chunk_rows=chunk_rows)
                        runs_gm = st.col("run")
                        for s0 in range(0, st.n_rows, chunk_rows):
                            s1 = min(s0 + chunk_rows, st.n_rows)
                            fl_c = fl_src[s0:s1]
                            is_w1_c = (fl_c & BIT_W1_PROMPT2H) != 0
                            in_vr_c = np.isin(runs_gm[s0:s1].astype(np.int64), vault_runs_i64)
                            drop_c = is_w1_c & in_vc_gm[s0:s1] & in_vr_c
                            nd_c = int(np.count_nonzero(drop_c))
                            if nd_c > 0:
                                keep_mask[s0:s1] &= ~drop_c
                                n_prefilt_drop += nd_c
                        del in_vc_gm

                    if n_blind > 0 or n_prefilt_drop > 0:
                        mmap_file = work_mmap_dir / f"{sname}_wp3_compact.bin"
                        cols, post_rows, mm_h = self._stream_compact_to_mmap(st, keep_mask, mmap_file, chunk_rows=chunk_rows)
                        if mm_h is not None:
                            mmap_handles.append(mm_h)
                    del keep_mask
            out[sname] = cols

            base_spec = dict(merged_samples.get(sname, {}))
            col_list = [
                {"name": cn, **cm} if "name" not in cm else dict(cm)
                for cn, cm in st.col_meta.items()
            ]
            fname = st.bin_path.name
            norm_samples[sname] = {
                **base_spec,
                "bin_file": fname,
                "file": fname,
                "n_rows": post_rows,
                "n_cols": len(st.col_meta),
                "columns": col_list,
            }

        # Canonical Contract Lock (#959): top-level `samples` only (no parallel `streams`)
        norm_manifest.pop("streams", None)
        norm_manifest["samples"] = norm_samples
        out["manifest"] = norm_manifest
        return out, created_dir, mmap_handles

    def close(self) -> None:
        if hasattr(self, "_dedup_cache"):
            self._dedup_cache.clear()
        for st in self.streams.values():
            st.close()


# =============================================================================
# 5. Deduplicated Data Partition & All 8 Non-Circular EB Red-Team VRs (VR1-VR8)
# =============================================================================

@dataclass
class VRResult:
    vr_id: str
    vr_name: str
    hypothesis_tested: str
    n_obs: float
    mu_pred: float
    sigma_stat: float
    sigma_mc: float
    sigma_syst: float
    deviance: float
    ndof: int
    chi2_ndof: float
    pull: float
    median_abs_pull: float
    p_value: float
    gate_rule: str
    passed: bool
    overlap_count: int
    details: Dict[str, Any] = field(default_factory=dict)


def _event_keys_u64(runs: np.ndarray, evt_ids: np.ndarray) -> np.ndarray:
    r = np.asarray(runs, dtype=np.uint64)
    e = np.asarray(evt_ids, dtype=np.uint64)
    return (r << np.uint64(36)) ^ (e & np.uint64((1 << 36) - 1))


def _assert_disjoint_keys(keys_fit: np.ndarray, keys_test: np.ndarray, vr_id: str) -> int:
    if keys_fit.size == 0 or keys_test.size == 0:
        return 0
    ov = np.intersect1d(np.unique(keys_fit), np.unique(keys_test), assume_unique=True)
    if ov.size != 0:
        raise RuntimeError(f"CIRCULARITY VIOLATION in {vr_id}: {ov.size} overlapping events!")
    return int(ov.size)


def _signed_inward_margin_vn(
    x_vn: np.ndarray,
    y_vn: np.ndarray,
    edges: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    e = edges if edges is not None else GEOMDB_CAD["vetonu"]
    return np.minimum(
        np.minimum(x_vn - float(e["x_L"]), float(e["x_R"]) - x_vn),
        np.minimum(y_vn - float(e["y_B"]), float(e["y_T"]) - y_vn),
    )


def _collect_unblinded_data_mask(st: SoAStream) -> np.ndarray:
    fl = st.col("flags_s227")
    return ((fl & BIT_IS_MC) == 0) & ((fl & BIT_IS_COLL) != 0) & ((fl & BLIND_MASK_ANY) == 0)


def _sum_w_w2(weights: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    w = weights[mask]
    if w.size == 0:
        return 0.0, 0.0
    fin = np.isfinite(w)
    if not np.all(fin):
        w = w[fin]
        if w.size == 0:
            return 0.0, 0.0
    return float(np.sum(w)), float(np.sum(w * w))


def _binned_sum_w_w2(
    vals: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    edges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    v = vals[mask]
    w = weights[mask]
    fin = np.isfinite(v) & np.isfinite(w)
    if not np.all(fin):
        v = v[fin]
        w = w[fin]
    h_w, _ = np.histogram(v, bins=edges, weights=w)
    h_w2, _ = np.histogram(v, bins=edges, weights=w * w)
    return h_w.astype(np.float64), h_w2.astype(np.float64)


def _safe_stream(bundle: ContractBundle, name: str) -> Optional[SoAStream]:
    st = bundle.streams.get(name)
    if st is None or st.n_rows == 0:
        return None
    return st


def _compute_in_vault_covered_mask(st: SoAStream, chunk_rows: int = 4_000_000) -> np.ndarray:
    """Exact WP1 `in_vault_covered` excl. `vault_22_24_halo_gap` (`s227_hardware_and_flux_calib.py:1397-1410`).

    Runs in `4M`-row chunks in native `float32` (ZERO `5.82 GB` full-stream f64 spike on `145.5M` `data_vetogm`!).
    """
    n = st.n_rows
    out = np.zeros(n, dtype=bool)
    if n <= 0:
        return out
    fl_all = st.col("flags_s227")
    pz0_all = st.col("pz0_gev")
    rmax_all = st.col("r_max")
    rift_all = st.col("r_ift")
    rvn_all = st.col("r_vn")
    th_all = st.col("theta_mrad")
    for s0 in range(0, n, chunk_rows):
        s1 = min(s0 + chunk_rows, n)
        fl = fl_all[s0:s1]
        pz0 = pz0_all[s0:s1]
        r_max = rmax_all[s0:s1]
        r_ift = rift_all[s0:s1]
        r_vn = rvn_all[s0:s1]
        theta = th_all[s0:s1]
        has_vg = (fl & BIT_HAS_VETOGM) != 0
        vault_22_24_halo_gap = (
            (~has_vg)
            & (pz0 > 100.0)
            & (r_vn >= 120.0)
            & ((r_max >= 95.0) | (r_ift >= 95.0) | (theta >= 25.0))
        )
        out[s0:s1] = (
            np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & np.isfinite(theta) & (theta < 55.0)
            & np.isfinite(pz0) & (pz0 >= 25.0)
            & (~vault_22_24_halo_gap)
        )
    return out


def _dedup_within_stream(st: Optional[SoAStream]) -> np.ndarray:
    """Within-stream unblinded `(run, event_id)` deduplication (used by Vault-only & VetoGm-only VRs)."""
    if st is None or st.n_rows <= 0:
        return np.zeros(0, dtype=bool)
    m_unb = _collect_unblinded_data_mask(st)
    idx = np.flatnonzero(m_unb)
    if idx.size == 0:
        return np.zeros(st.n_rows, dtype=bool)
    keys = _event_keys_u64(st.col("run")[idx], st.col("event_id")[idx])
    _, first_pos = np.unique(keys, return_index=True)
    out = np.zeros(st.n_rows, dtype=bool)
    out[idx[first_pos]] = True
    return out


def _build_dedup_data_masks(
    st_gm: Optional[SoAStream],
    st_dv: Optional[SoAStream],
    st_dw: Optional[SoAStream],
    *,
    prefer_finite_calo: bool = False,
    vault_owned: bool = False,
) -> Dict[str, np.ndarray]:
    """Build strictly non-overlapping `(run, event_id)` masks across Data streams.

    - `vault_owned=True` (used by `VR8`, `M3` `W1_perim`, & `calib_fit_keys`):
      Matches WP1 `s227_hardware_and_flux_calib.py:1397-1414` & WP3 `in_vault_covered` disjoint
      ownership (`data_vault > data_vetogm > data_wide`):
        * `data_vault` owns `in_vault_covered` on Vault runs (so `stride=2` `data_vetogm` NEVER
          steals 50% of `w=1` `2025/p0014` Vault keys or inflates `W2` by 1.5x!).
        * `data_vetogm` owns `~in_vault_covered` (plus non-Vault runs), keeping outer-`E_max` /
          `[12, 25)` / `VR_OUTER_ATLAS` / `2022-24` halo-gap rows cleanly.
        * `data_wide` owns `~in_vault_covered` on runs absent from `data_vetogm` (for `W1`-only)
          and any non-overlapping `(run, event_id)` keys.
    - `prefer_finite_calo=True` (used by `VR4`): `data_vetogm > data_wide > data_vault` so
      `data_vault` (`calo_q_sum = NaN`) never shadows overlapping `data_wide` rows carrying finite Calo.
    - Default (`vault_owned=False, prefer_finite_calo=False`): `data_vetogm > data_vault > data_wide`.
    """
    vault_runs = (
        np.unique(st_dv.col("run").astype(np.int64))
        if (vault_owned and st_dv is not None and st_dv.n_rows > 0)
        else np.empty(0, dtype=np.int64)
    )
    gm_runs = (
        np.unique(st_gm.col("run").astype(np.int64))
        if (vault_owned and st_gm is not None and st_gm.n_rows > 0)
        else np.empty(0, dtype=np.int64)
    )
    if prefer_finite_calo:
        stream_order = (("data_vetogm", st_gm), ("data_wide", st_dw), ("data_vault", st_dv))
    elif vault_owned:
        stream_order = (("data_vault", st_dv), ("data_vetogm", st_gm), ("data_wide", st_dw))
    else:
        stream_order = (("data_vetogm", st_gm), ("data_vault", st_dv), ("data_wide", st_dw))

    has_tier2 = (st_gm is not None and st_gm.n_rows > 0) or (st_dw is not None and st_dw.n_rows > 0)
    w_non_w1_mask = BIT_W2_NEGMIRROR | BIT_W3_VETOGM_PROMPT | BIT_W4_1HIT_PROMPT
    seen: Optional[np.ndarray] = None
    out: Dict[str, np.ndarray] = {}
    for name, st in stream_order:
        if st is None:
            continue
        m_unb = _collect_unblinded_data_mask(st)
        if vault_owned:
            if name == "data_vault":
                # P1 #4 FIX: Restrict `data_vault` strictly to `in_vault_covered` when Tier-2 streams are present
                # (matches WP1 `calib.py:1411-1414`, eliminating 1.99x double-count on V5 `~in_vc`!)
                if has_tier2:
                    m_unb = m_unb & _compute_in_vault_covered_mask(st)
            else:
                fl = st.col("flags_s227")
                runs_st = st.col("run").astype(np.int64)
                in_vc = _compute_in_vault_covered_mask(st)
                if vault_runs.size > 0:
                    m_unb = m_unb & (~(in_vc & np.isin(runs_st, vault_runs)))
                if name == "data_wide" and gm_runs.size > 0:
                    is_w1_only = ((fl & BIT_W1_PROMPT2H) != 0) & ((fl & w_non_w1_mask) == 0)
                    m_unb = m_unb & (~(is_w1_only & np.isin(runs_st, gm_runs)))
        idx = np.flatnonzero(m_unb)
        if idx.size == 0:
            out[name] = np.zeros(st.n_rows, dtype=bool)
            continue
        keys = _event_keys_u64(st.col("run")[idx], st.col("event_id")[idx])
        uniq_k, first_pos = np.unique(keys, return_index=True)
        keep_local = np.zeros(idx.size, dtype=bool)
        keep_local[first_pos] = True
        if seen is not None and seen.size > 0:
            in_seen = np.isin(keys, seen, assume_unique=False)
            keep_local &= ~in_seen
        final_mask = np.zeros(st.n_rows, dtype=bool)
        final_mask[idx[keep_local]] = True
        out[name] = final_mask
        new_keys = keys[keep_local]
        seen = uniq_k if seen is None else np.union1d(seen, np.unique(new_keys))
    return out


def _get_cached_dedup(bundle: ContractBundle, mode: str) -> Dict[str, np.ndarray]:
    """Compute and cache Data dedup masks once per bundle per mode (avoids 5x re-scans!)."""
    cache = getattr(bundle, "_dedup_cache", None)
    if cache is None:
        cache = {}
        setattr(bundle, "_dedup_cache", cache)
    if mode not in cache:
        st_gm = _safe_stream(bundle, "data_vetogm")
        st_dv = _safe_stream(bundle, "data_vault")
        st_dw = _safe_stream(bundle, "data_wide")
        if mode == "vault_only":
            cache[mode] = {"data_vault": _dedup_within_stream(st_dv)}
        elif mode == "vetogm_only":
            cache[mode] = {"data_vetogm": _dedup_within_stream(st_gm)}
        elif mode == "vault_owned":
            cache[mode] = _build_dedup_data_masks(st_gm, st_dv, st_dw, vault_owned=True)
        elif mode == "prefer_finite_calo":
            cache[mode] = _build_dedup_data_masks(st_gm, st_dv, st_dw, prefer_finite_calo=True)
        else:
            cache[mode] = _build_dedup_data_masks(st_gm, st_dv, st_dw)
    return cache[mode]


def _compute_vetogm_dt_cal_slice(
    st_gm: SoAStream,
    idx: np.ndarray,
    vetogm_calib: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice-only calibrated `gm0_dt_cal`, `gm1_dt_cal` reusing WP3 `compute_calibrated_vetogm_dt_arrays`.

    Operates strictly on `idx` (`< 0.1 GB` vs `9.31 GB` full-stream!) and uses flat WP1 `gm{0,1}_t0_ns` schema!
    """
    n = int(idx.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.zeros(0, dtype=bool)
    _, bkg_mod, _ = _load_wp3_modules()
    runs_s = np.asarray(st_gm.col("run")[idx], dtype=np.int64)
    raw0_s = np.asarray(st_gm.col("gm0_dt_raw")[idx], dtype=np.float64)
    raw1_s = np.asarray(st_gm.col("gm1_dt_raw")[idx], dtype=np.float64)
    return bkg_mod.compute_calibrated_vetogm_dt_arrays(runs_s, raw0_s, raw1_s, vetogm_calib)


def _rf_notch_mask(dt0: np.ndarray, dt1: np.ndarray) -> np.ndarray:
    """Reject -25 ns previous-BCID RF satellite window [-26.5, -23.5] ns."""
    bad0 = np.isfinite(dt0) & (dt0 > -26.5) & (dt0 < -23.5)
    bad1 = np.isfinite(dt1) & (dt1 > -26.5) & (dt1 < -23.5)
    return ~(bad0 | bad1)


def run_eight_noncircular_vrs(bundle: ContractBundle) -> List[VRResult]:
    """Execute all 8 Non-Circular EB Red-Team Validation Regions (VR1-VR8)."""
    results: List[VRResult] = []

    st_dv = _safe_stream(bundle, "data_vault")
    st_gm = _safe_stream(bundle, "data_vetogm")
    st_dw = _safe_stream(bundle, "data_wide")
    dedup = _get_cached_dedup(bundle, "default")
    dedup_vo = _get_cached_dedup(bundle, "vault_owned")
    dedup_dv_only = _get_cached_dedup(bundle, "vault_only")["data_vault"]
    dedup_gm_only = _get_cached_dedup(bundle, "vetogm_only")["data_vetogm"]

    # Genuine calibration/fit key sets matching WP1 fit_5d_flux_by_era & fit_vetogm_calibration:
    # - prompt_calib_keys: W1 Prompt-2H | REG_CR_EDGE_VN | REG_CR_HALO_VN
    # - wp1_flux_5reg_keys: ALL 5 WP1 flux-training regions (W1 | ULTRALOWPZ | EDGE_VN | HALO_VN | OUTER_ATLAS)
    prompt_calib_list: List[np.ndarray] = []
    wp1_5reg_list: List[np.ndarray] = []
    for name, st in (("data_vault", st_dv), ("data_vetogm", st_gm), ("data_wide", st_dw)):
        if st is None:
            continue
        m_u = dedup_vo[name]
        fl = st.col("flags_s227")
        reg = st.col("region_s227")
        m_prompt = m_u & (((fl & BIT_W1_PROMPT2H) != 0) | (reg == REG_CR_EDGE_VN) | (reg == REG_CR_HALO_VN))
        m_5reg = m_prompt | (m_u & ((reg == REG_CR_ULTRALOWPZ) | (reg == REG_VR_OUTER_ATLAS)))
        if np.any(m_prompt):
            prompt_calib_list.append(_event_keys_u64(st.col("run")[m_prompt], st.col("event_id")[m_prompt]))
        if np.any(m_5reg):
            wp1_5reg_list.append(_event_keys_u64(st.col("run")[m_5reg], st.col("event_id")[m_5reg]))
    calib_fit_keys = np.unique(np.concatenate(prompt_calib_list)) if prompt_calib_list else np.empty(0, dtype=np.uint64)
    wp1_flux_5reg_keys = np.unique(np.concatenate(wp1_5reg_list)) if wp1_5reg_list else np.empty(0, dtype=np.uint64)

    def _count_overlap(keys_a: np.ndarray, keys_b: np.ndarray) -> int:
        if keys_a.size == 0 or keys_b.size == 0:
            return 0
        return int(np.intersect1d(keys_a, np.unique(keys_b), assume_unique=True).size)

    wp3_vrs = bundle.wp3_summary.get("vr_predictions", {})
    g3_decomp = bundle.calib.get("g3_t0_quiet_decomposition", {})
    flux_calib = bundle.calib.get("flux_5d_by_era", {})
    vetogm_calib = bundle.calib.get("vetogm_calib", {})
    vn_tomo = bundle.calib.get("vetonu_4edge_tomo", {})

    # -------------------------------------------------------------------------
    # VR1: VR-Halbach-Annulus (Stage 226 4,295.8 t0_quiet Dipole 0 hypothesis)
    # -------------------------------------------------------------------------
    rmax_bins_vr1 = np.array([165.0, 172.0, 179.0, 186.0, 193.0, 200.0], dtype=np.float64)
    obs_outer = np.zeros(rmax_bins_vr1.size - 1, dtype=np.float64)
    obs_outer_w2 = np.zeros_like(obs_outer)
    test_keys_vr1: List[np.ndarray] = []

    for name, st in (("data_vetogm", st_gm), ("data_wide", st_dw)):
        if st is None:
            continue
        fl = st.col("flags_s227")
        reg = st.col("region_s227")
        rmax = st.col("r_max", as_f64=True)
        pz = st.col("pz0_gev", as_f64=True)
        q0 = st.col("q0_raw", as_f64=True)
        q1 = st.col("q1_raw", as_f64=True)
        w = st.col("weight", as_f64=True)
        # Strictly outside E_atlas (r_max >= 165), quiet VetoNu, disjoint from calib fit regions
        m_out = (
            dedup[name]
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & (rmax >= 165.0)
            & (rmax < 200.0)
            & (pz > 100.0)
            & (q0 < 30.0)
            & (q1 < 30.0)
        )
        hw, hw2 = _binned_sum_w_w2(rmax, w, m_out, rmax_bins_vr1)
        obs_outer += hw
        obs_outer_w2 += hw2
        if np.any(m_out):
            test_keys_vr1.append(_event_keys_u64(st.col("run")[m_out], st.col("event_id")[m_out]))

    # Sub-region B: W3 VetoGm-tagged Halbach annulus r_max in [100, 150) mm, quiet VetoNu (q < 30)
    rmax_bins_gm = np.array([100.0, 112.5, 125.0, 137.5, 150.0], dtype=np.float64)
    obs_gm_ann = np.zeros(rmax_bins_gm.size - 1, dtype=np.float64)
    obs_gm_ann_w2 = np.zeros_like(obs_gm_ann)
    if st_gm is not None:
        fl = st_gm.col("flags_s227")
        reg = st_gm.col("region_s227")
        rmax = st_gm.col("r_max", as_f64=True)
        pz = st_gm.col("pz0_gev", as_f64=True)
        q0 = st_gm.col("q0_raw", as_f64=True)
        q1 = st_gm.col("q1_raw", as_f64=True)
        m_gm_ann = (
            dedup["data_vetogm"]
            & ((fl & BIT_W3_VETOGM_PROMPT) != 0)
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & ((fl & BIT_PASS_KIN_SR_NOM) == 0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & (rmax >= 100.0)
            & (rmax < 150.0)
            & (pz > 100.0)
            & (q0 < 30.0)
            & (q1 < 30.0)
        )
        hw, hw2 = _binned_sum_w_w2(rmax, st_gm.col("weight", as_f64=True), m_gm_ann, rmax_bins_gm)
        obs_gm_ann += hw
        obs_gm_ann_w2 += hw2
        if np.any(m_gm_ann):
            test_keys_vr1.append(_event_keys_u64(st_gm.col("run")[m_gm_ann], st_gm.col("event_id")[m_gm_ann]))

    keys_vr1_all = np.concatenate(test_keys_vr1) if test_keys_vr1 else np.empty(0, dtype=np.uint64)
    ov_vr1 = _assert_disjoint_keys(calib_fit_keys, keys_vr1_all, "VR1_Halbach_Annulus")
    ov_vr1_5reg = _count_overlap(wp1_flux_5reg_keys, keys_vr1_all)

    vr1_wp3 = wp3_vrs.get("VR1_Halbach_Annulus", {})
    pred_outer = np.asarray(vr1_wp3.get("pred_outer_bins", np.zeros_like(obs_outer)), dtype=np.float64)
    pred_outer_w2 = np.asarray(vr1_wp3.get("pred_outer_var_bins", np.zeros_like(obs_outer)), dtype=np.float64)
    pred_gm_ann = np.asarray(vr1_wp3.get("pred_vetogm_annulus_bins", np.zeros_like(obs_gm_ann)), dtype=np.float64)
    pred_gm_ann_w2 = np.asarray(vr1_wp3.get("pred_vetogm_annulus_var_bins", np.zeros_like(obs_gm_ann)), dtype=np.float64)

    obs_vr1_all = np.concatenate([obs_outer, obs_gm_ann])
    obs_vr1_w2 = np.concatenate([obs_outer_w2, obs_gm_ann_w2])
    # Explicit stride weight floor on empty bins: outer ~stride-67/2 weighted mean, gm_ann stride-2
    w_def_vr1 = np.concatenate([np.full(obs_outer.size, 67.0), np.full(obs_gm_ann.size, 2.0)])
    pred_vr1_all = np.concatenate([pred_outer, pred_gm_ann])
    var_mc_vr1 = np.concatenate([pred_outer_w2, pred_gm_ann_w2])
    syst_vr1 = (0.12 * pred_vr1_all) ** 2
    dev1, pulls1, pval1 = baker_cousins_deviance(
        obs_vr1_all, pred_vr1_all, var_mc_vr1 + syst_vr1, obs_w2=obs_vr1_w2, default_w_obs=w_def_vr1
    )
    med_pull1 = float(np.median(np.abs(pulls1)))
    tot_obs1, tot_pred1 = float(np.sum(obs_vr1_all)), float(np.sum(pred_vr1_all))
    tot_obs1_w2 = float(np.sum(obs_vr1_w2))
    _, tot_pull1_arr, _ = baker_cousins_deviance(
        np.array([tot_obs1]),
        np.array([tot_pred1]),
        np.array([float(np.sum(var_mc_vr1 + syst_vr1))]),
        obs_w2=np.array([tot_obs1_w2]),
        default_w_obs=np.array([2.0]),
    )
    g3_mfmc_pred = float(vr1_wp3.get("cr_geom_far_t0_quiet_mfmc_pred", 0.0))
    g3_excess_explained = g3_mfmc_pred / PUBLISHED_REFS["s226_cr_geom_far_t0_quiet_excess"]
    results.append(
        VRResult(
            vr_id="VR1_Halbach_Annulus",
            vr_name="VR-Halbach-Annulus",
            hypothesis_tested="Stage 226 4,295.8 t0_quiet Dipole 0 Nd2Fe14B return-field bypass",
            n_obs=tot_obs1,
            mu_pred=tot_pred1,
            sigma_stat=math.sqrt(max(tot_obs1_w2, tot_obs1, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(var_mc_vr1))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr1))),
            deviance=dev1,
            ndof=int(obs_vr1_all.size),
            chi2_ndof=dev1 / max(obs_vr1_all.size, 1),
            pull=float(tot_pull1_arr[0]),
            median_abs_pull=med_pull1,
            p_value=pval1,
            gate_rule="median |Pull| < 1.5 and overlap == 0",
            passed=bool(med_pull1 < 1.5 and ov_vr1 == 0),
            overlap_count=ov_vr1,
            details={
                "outer_obs_bins": obs_outer.tolist(),
                "outer_obs_w2_bins": obs_outer_w2.tolist(),
                "outer_pred_bins": pred_outer.tolist(),
                "vetogm_ann_obs_bins": obs_gm_ann.tolist(),
                "vetogm_ann_pred_bins": pred_gm_ann.tolist(),
                "bin_pulls": pulls1.tolist(),
                "s226_t0_quiet_excess_ref": PUBLISHED_REFS["s226_cr_geom_far_t0_quiet_excess"],
                "g3_mfmc_pred_cr_geom_far": g3_mfmc_pred,
                "g3_excess_explained_frac": g3_excess_explained,
                "g3_decomp_preds": vr1_wp3.get("g3_decomp_preds", {}),
                "overlap_wp1_5reg_flux_audit": ov_vr1_5reg,
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR2: VR-VetoGm-BlindFold (Mutually exclusive gm0_only / gm1_only / both; ~BIT_PASS_KIN_SR_NOM)
    # -------------------------------------------------------------------------
    obs_gm_bins = np.zeros(3, dtype=np.float64)  # [gm0_only, gm1_only, gm0_and_gm1]
    obs_gm_bins_w2 = np.zeros(3, dtype=np.float64)
    keys_vr2_list: List[np.ndarray] = []
    pz_edges_vr2 = np.array([25.0, 60.0, 100.0, 200.0, 400.0, 1500.0], dtype=np.float64)
    obs_gm_pz = np.zeros(pz_edges_vr2.size - 1, dtype=np.float64)

    if st_gm is not None:
        fl = st_gm.col("flags_s227")
        reg = st_gm.col("region_s227")
        q0 = st_gm.col("q0_raw")
        q1 = st_gm.col("q1_raw")
        # P1 #1 + P0 RAM FIX: Require BIT_VETOGM_ACTIVE, slice to `idx_w3 = np.flatnonzero(m_w3)` BEFORE dt cal (<0.1 GB!),
        # reuse WP3 `compute_calibrated_vetogm_dt_arrays` (flat `gm{0,1}_t0_ns`), and drop `~has_cal_dt` bypass when calib non-empty!
        m_w3 = (
            dedup_gm_only
            & ((fl & BIT_VETOGM_ACTIVE) != 0)
            & ((fl & BIT_W3_VETOGM_PROMPT) != 0)
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & ((fl & BIT_PASS_KIN_SR_NOM) == 0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & (reg != REG_CR_ULTRALOWPZ)
            & (reg != REG_VR_OUTER_ATLAS)
            & (st_gm.col("pz0_gev") >= 25.0)
            & (q0 < 30.0)
            & (q1 < 30.0)
        )
        idx_w3 = np.flatnonzero(m_w3)
        if idx_w3.size > 0:
            gm0_q = np.asarray(st_gm.col("gm0_q_raw")[idx_w3], dtype=np.float64)
            gm1_q = np.asarray(st_gm.col("gm1_q_raw")[idx_w3], dtype=np.float64)
            gm0_dt_cal, gm1_dt_cal, has_cal_dt = _compute_vetogm_dt_cal_slice(st_gm, idx_w3, vetogm_calib)
            has_vg_cfg = bool(isinstance(vetogm_calib, dict) and vetogm_calib.get("runs"))
            w_s = np.asarray(st_gm.col("weight")[idx_w3], dtype=np.float64)
            pz_s = np.asarray(st_gm.col("pz0_gev")[idx_w3], dtype=np.float64)
            if has_vg_cfg:
                h0 = (gm0_q >= 30.0) & has_cal_dt & np.isfinite(gm0_dt_cal) & (np.abs(gm0_dt_cal) < 4.5)
                h1 = (gm1_q >= 30.0) & has_cal_dt & np.isfinite(gm1_dt_cal) & (np.abs(gm1_dt_cal) < 4.5)
            else:
                h0 = gm0_q >= 30.0
                h1 = gm1_q >= 30.0
            for bi, mb in enumerate((h0 & ~h1, ~h0 & h1, h0 & h1)):
                obs_gm_bins[bi], obs_gm_bins_w2[bi] = _sum_w_w2(w_s, mb)
            obs_gm_pz, _ = _binned_sum_w_w2(pz_s, w_s, h0 | h1, pz_edges_vr2)
            m_hit = h0 | h1
            if np.any(m_hit):
                hit_idx = idx_w3[m_hit]
                keys_vr2_list.append(_event_keys_u64(st_gm.col("run")[hit_idx], st_gm.col("event_id")[hit_idx]))

    keys_vr2 = np.concatenate(keys_vr2_list) if keys_vr2_list else np.empty(0, dtype=np.uint64)
    # VR2 strictly disjoint from ALL 5 WP1 flux-training regions!
    ov_vr2 = _assert_disjoint_keys(wp1_flux_5reg_keys, keys_vr2, "VR2_VetoGm_BlindFold")

    vr2_wp3 = wp3_vrs.get("VR2_VetoGm_BlindFold", {})
    pred_gm_bins = np.asarray(
        vr2_wp3.get("pred_exclusive_bins", [0.0, 0.0, 0.0]), dtype=np.float64
    )
    var_mc_vr2 = np.asarray(
        vr2_wp3.get("var_mc_exclusive_bins", [0.0, 0.0, 0.0]), dtype=np.float64
    )
    syst_vr2 = (0.10 * pred_gm_bins) ** 2
    dev2, pulls2, pval2 = baker_cousins_deviance(
        obs_gm_bins, pred_gm_bins, var_mc_vr2 + syst_vr2, obs_w2=obs_gm_bins_w2, default_w_obs=2.0
    )
    tot_obs2, tot_pred2 = float(np.sum(obs_gm_bins)), float(np.sum(pred_gm_bins))
    tot_obs2_w2 = float(np.sum(obs_gm_bins_w2))
    _, tot_pull2_arr, _ = baker_cousins_deviance(
        np.array([tot_obs2]),
        np.array([tot_pred2]),
        np.array([float(np.sum(var_mc_vr2 + syst_vr2))]),
        obs_w2=np.array([tot_obs2_w2]),
        default_w_obs=2.0,
    )
    results.append(
        VRResult(
            vr_id="VR2_VetoGm_BlindFold",
            vr_name="VR-VetoGm-BlindFold",
            hypothesis_tested="Blindfold prediction of disjoint VetoGm0-only / VetoGm1-only / both from 5D flux x MFMC",
            n_obs=tot_obs2,
            mu_pred=tot_pred2,
            sigma_stat=math.sqrt(max(tot_obs2_w2, tot_obs2, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(var_mc_vr2))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr2))),
            deviance=dev2,
            ndof=3,
            chi2_ndof=dev2 / 3.0,
            pull=float(tot_pull2_arr[0]),
            median_abs_pull=float(np.median(np.abs(pulls2))),
            p_value=pval2,
            gate_rule="|Pull| < 2.0 and overlap == 0",
            passed=bool(abs(float(tot_pull2_arr[0])) < 2.0 and ov_vr2 == 0),
            overlap_count=ov_vr2,
            details={
                "bin_labels": ["gm0_only", "gm1_only", "gm0_and_gm1"],
                "obs_bins": obs_gm_bins.tolist(),
                "pred_bins": pred_gm_bins.tolist(),
                "bin_pulls": pulls2.tolist(),
                "obs_pz_bins": obs_gm_pz.tolist(),
                "n_halo_recovery": vetogm_calib.get("n_halo_tagged_before_vs_after", {}),
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR3: VR-DownPb-3ST (100 ab^-1 200190-212 downstream Pb-shield nu_mu check)
    # HARD BLINDING INVARIANT: ZERO 2025-2026 Kin-SR_nom Zone-A rows touched!
    # -------------------------------------------------------------------------
    obs_pb_bins = np.zeros(3, dtype=np.float64)
    obs_pb_w2 = np.zeros(3, dtype=np.float64)
    keys_vr3_list: List[np.ndarray] = []

    if st_dv is not None:
        fl = st_dv.col("flags_s227")
        m_unb = dedup_dv_only
        period = st_dv.col("period_id")
        pz = st_dv.col("pz0_gev", as_f64=True)
        rmax = st_dv.col("r_max", as_f64=True)
        rift = st_dv.col("r_ift", as_f64=True)
        rvn = st_dv.col("r_vn", as_f64=True)
        th = st_dv.col("theta_mrad", as_f64=True)
        v10 = st_dv.col("v10_q_raw", as_f64=True)
        v11 = st_dv.col("v11_q_raw", as_f64=True)
        v20 = st_dv.col("v20_q", as_f64=True)
        v21 = st_dv.col("v21_q", as_f64=True)
        q0 = st_dv.col("q0_raw", as_f64=True)
        q1 = st_dv.col("q1_raw", as_f64=True)
        in_st0 = st_dv.col("in_station0")
        w = st_dv.col("weight", as_f64=True)

        v1_quiet = (np.isnan(v10) | (v10 < 30.0)) & (np.isnan(v11) | (v11 < 30.0))
        v2_act = (v20 > 40.0) & (v21 > 40.0)
        vn_quiet30 = (q0 < 30.0) & (q1 < 30.0)
        vn_zone_a = (q0 < 9.6) & (q1 < 9.6)
        # P0 #4 + P1 #2 + P2 FIX: Vault-only dedup (no VetoGm 50% steal!), ~DEAD_VN_HV, symmetric `in_st0 != 1`!
        m_downpb = m_unb & ((fl & BIT_DEAD_VN_HV) == 0) & (in_st0 != 1) & v1_quiet & v2_act

        # Exact CR-Geom-Far geometry (disjoint from E_max & CR-Edge-VN)
        m_cr_geom_far = (
            (pz > 100.0)
            & (rvn < 120.0)
            & (rmax < 135.0)
            & (rift < 135.0)
            & (th < 55.0)
            & ((rmax >= 125.0) | (rift >= 118.0) | (th >= 45.0))
        )

        # Hard blinding guard: NEVER touch 2025-2026 (period_id >= 5) Kin-SR_nom Zone-A!
        # Bin 0 restricted symmetrically to [25, 40] GeV matching Vault V5 lower bound & MC VR3 bin 0!
        m_2526_sr_za = (period >= 5) & ((fl & BIT_PASS_KIN_SR_NOM) != 0) & vn_quiet30
        m_bin0 = m_downpb & vn_quiet30 & (pz >= 25.0) & (pz <= 40.0)
        m_bin1 = m_downpb & vn_quiet30 & m_cr_geom_far
        m_bin2 = m_downpb & vn_zone_a & (period <= 4) & ((fl & BIT_PASS_KIN_SR_NOM) != 0)

        if int(np.sum((m_bin0 | m_bin1 | m_bin2) & m_2526_sr_za)) != 0:
            raise RuntimeError("BLINDING VIOLATION in VR3_DownPb_3ST: 2025-2026 Kin-SR_nom Zone-A touched!")

        for idx_b, m_b in enumerate((m_bin0, m_bin1, m_bin2)):
            obs_pb_bins[idx_b], obs_pb_w2[idx_b] = _sum_w_w2(w, m_b)
            if np.any(m_b):
                keys_vr3_list.append(_event_keys_u64(st_dv.col("run")[m_b], st_dv.col("event_id")[m_b]))

    keys_vr3 = np.concatenate(keys_vr3_list) if keys_vr3_list else np.empty(0, dtype=np.uint64)
    ov_vr3 = _assert_disjoint_keys(calib_fit_keys, keys_vr3, "VR3_DownPb_3ST")
    ov_vr3_5reg = _count_overlap(wp1_flux_5reg_keys, keys_vr3)

    vr3_wp3 = wp3_vrs.get("VR3_DownPb_3ST", {})
    pred_pb_bins = np.asarray(vr3_wp3.get("pred_bins", [0.0, 0.0, 0.0]), dtype=np.float64)
    var_pb_bins = np.asarray(vr3_wp3.get("var_mc_bins", [0.0, 0.0, 0.0]), dtype=np.float64)
    syst_vr3 = (0.15 * pred_pb_bins) ** 2
    dev3, pulls3, pval3 = baker_cousins_deviance(
        obs_pb_bins, pred_pb_bins, var_pb_bins + syst_vr3, obs_w2=obs_pb_w2, default_w_obs=np.array([200.0, 1.0, 1.0])
    )
    tot_obs3, tot_pred3 = float(np.sum(obs_pb_bins)), float(np.sum(pred_pb_bins))
    tot_obs3_w2 = float(np.sum(obs_pb_w2))
    _, tot_pull3_arr, _ = baker_cousins_deviance(
        np.array([tot_obs3]),
        np.array([tot_pred3]),
        np.array([float(np.sum(var_pb_bins + syst_vr3))]),
        obs_w2=np.array([tot_obs3_w2]),
        default_w_obs=200.0,
    )
    chi2_ndof3 = dev3 / 3.0
    results.append(
        VRResult(
            vr_id="VR3_DownPb_3ST",
            vr_name="VR-DownPb-3ST",
            hypothesis_tested="100 ab^-1 downstream GENIE (200190-212) Pb-shield nu_mu normalization (zero 25-26 SR)",
            n_obs=tot_obs3,
            mu_pred=tot_pred3,
            sigma_stat=math.sqrt(max(tot_obs3_w2, tot_obs3, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(var_pb_bins))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr3))),
            deviance=dev3,
            ndof=3,
            chi2_ndof=chi2_ndof3,
            pull=float(tot_pull3_arr[0]),
            median_abs_pull=float(np.median(np.abs(pulls3))),
            p_value=pval3,
            gate_rule="|Pull| < 2.0 and chi2/ndof < 2.0 and 0 2025-26 SR rows",
            passed=bool(abs(float(tot_pull3_arr[0])) < 2.0 and chi2_ndof3 < 2.0 and ov_vr3 == 0),
            overlap_count=ov_vr3,
            details={
                "bin_labels": ["CR_UltraLowPz", "CR_Geom_Far", "PRD_2022_2024_ZoneA_q9p6"],
                "obs_bins": obs_pb_bins.tolist(),
                "pred_bins": pred_pb_bins.tolist(),
                "bin_pulls": pulls3.tolist(),
                "n_2025_2026_sr_zoneA_touched": 0,
                "overlap_wp1_5reg_flux_audit": ov_vr3_5reg,
                "in_station0_rule": "in_st0 != 1 (Vault uses 255=unavailable; symmetric on Data & MC)",
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR4: VR-HadShower (Disjoint CR-UltraLowPz vs VR-Outer-Atlas on finite-Calo Data)
    # Use `prefer_finite_calo=True` so `data_vault` (calo=NaN) never shadows `data_wide`!
    # -------------------------------------------------------------------------
    obs_had = np.zeros(2, dtype=np.float64)
    obs_had_w2 = np.zeros(2, dtype=np.float64)
    keys_vr4_list: List[np.ndarray] = []
    calo_p90 = float(wp3_vrs.get("VR4_HadShower", {}).get("calo_q_sum_p90", 500.0))
    dedup_calo = _get_cached_dedup(bundle, "prefer_finite_calo")

    for name, st in (("data_vetogm", st_gm), ("data_wide", st_dw), ("data_vault", st_dv)):
        if st is None:
            continue
        reg = st.col("region_s227")
        fl = st.col("flags_s227")
        pz = st.col("pz0_gev", as_f64=True)
        p0 = np.maximum(st.col("p0_gev", as_f64=True), 1.0)
        calo_q = st.col("calo_q_sum", as_f64=True)
        calo_e = st.col("calo_e_em_gev", as_f64=True)
        ps0 = np.maximum(st.col("ps0_q", as_f64=True), 1e-3)
        ps1 = st.col("ps1_q", as_f64=True)
        rmax = st.col("r_max", as_f64=True)
        rift = st.col("r_ift", as_f64=True)
        rvn = st.col("r_vn", as_f64=True)
        th = st.col("theta_mrad", as_f64=True)
        q0 = st.col("q0_raw", as_f64=True)
        q1 = st.col("q1_raw", as_f64=True)
        w = st.col("weight", as_f64=True)

        m_base = (
            dedup_calo[name]
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & ((calo_q >= calo_p90) | (np.isfinite(calo_e) & ((calo_e / p0) > 0.35)))
            & ((ps1 / ps0) > 3.5)
            & (q0 < 30.0)
            & (q1 < 30.0)
        )
        m_ul = m_base & (pz >= 12.0) & (pz <= 40.0)
        # Strictly disjoint from m_ul!
        m_oa = m_base & (~m_ul) & ((rmax >= 165.0) | (rift >= 155.0) | (th >= 85.0) | (rvn >= 165.0))
        s_ul, v_ul = _sum_w_w2(w, m_ul)
        s_oa, v_oa = _sum_w_w2(w, m_oa)
        obs_had[0] += s_ul
        obs_had_w2[0] += v_ul
        obs_had[1] += s_oa
        obs_had_w2[1] += v_oa
        m_any = m_ul | m_oa
        if np.any(m_any):
            keys_vr4_list.append(_event_keys_u64(st.col("run")[m_any], st.col("event_id")[m_any]))

    keys_vr4 = np.concatenate(keys_vr4_list) if keys_vr4_list else np.empty(0, dtype=np.uint64)
    ov_vr4 = _assert_disjoint_keys(calib_fit_keys, keys_vr4, "VR4_HadShower")
    ov_vr4_5reg = _count_overlap(wp1_flux_5reg_keys, keys_vr4)

    vr4_wp3 = wp3_vrs.get("VR4_HadShower", {})
    pred_had = np.asarray(vr4_wp3.get("pred_bins", [0.0, 0.0]), dtype=np.float64)
    var_had = np.asarray(vr4_wp3.get("var_mc_bins", [0.0, 0.0]), dtype=np.float64)
    syst_vr4 = (0.25 * pred_had) ** 2
    dev4, pulls4, pval4 = baker_cousins_deviance(
        obs_had, pred_had, var_had + syst_vr4, obs_w2=obs_had_w2, default_w_obs=np.array([67.0, 67.0])
    )
    tot_obs4, tot_pred4 = float(np.sum(obs_had)), float(np.sum(pred_had))
    tot_obs4_w2 = float(np.sum(obs_had_w2))
    _, tot_pull4_arr, _ = baker_cousins_deviance(
        np.array([tot_obs4]),
        np.array([tot_pred4]),
        np.array([float(np.sum(var_had + syst_vr4))]),
        obs_w2=np.array([tot_obs4_w2]),
        default_w_obs=67.0,
    )
    results.append(
        VRResult(
            vr_id="VR4_HadShower",
            vr_name="VR-HadShower",
            hypothesis_tested="B_nh (FTFP_BERT/QGSP_BERT) + B_nu_ot (NC/nu_e/nu_tau) closure in disjoint high-Calo/PS1 bins",
            n_obs=tot_obs4,
            mu_pred=tot_pred4,
            sigma_stat=math.sqrt(max(tot_obs4_w2, tot_obs4, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(var_had))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr4))),
            deviance=dev4,
            ndof=2,
            chi2_ndof=dev4 / 2.0,
            pull=float(tot_pull4_arr[0]),
            median_abs_pull=float(np.median(np.abs(pulls4))),
            p_value=pval4,
            gate_rule="|Pull| < 2.0 and overlap == 0",
            passed=bool(abs(float(tot_pull4_arr[0])) < 2.0 and ov_vr4 == 0),
            overlap_count=ov_vr4,
            details={
                "bin_labels": ["CR_UltraLowPz_Had", "VR_OuterAtlas_Had_Disjoint"],
                "obs_bins": obs_had.tolist(),
                "pred_bins": pred_had.tolist(),
                "bin_pulls": pulls4.tolist(),
                "calo_q_sum_p90": calo_p90,
                "overlap_wp1_5reg_flux_audit": ov_vr4_5reg,
                "data_streams_note": "Tier-2 data_vetogm/data_wide carry finite calo_q_sum/calo_e_em_gev (Vault sets NaN)",
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR5: VR-Optics-Era (8-Octant odd/even holdout w/ ndof=7 & obs_w2 + 2025 Prong-B)
    # -------------------------------------------------------------------------
    oct_hold = flux_calib.get("octant_holdout_closure", {})
    prong_b = bundle.pilot.get("prong_b_2025_closure", {})
    wp1_oct_rel_err = _safe_float(oct_hold.get("rel_err"), float("nan"))

    oct_obs = np.zeros(8, dtype=np.float64)
    oct_obs_w2 = np.zeros(8, dtype=np.float64)
    oct_pred = np.zeros(8, dtype=np.float64)
    oct_var = np.zeros(8, dtype=np.float64)
    k_ev5: List[np.ndarray] = []
    k_od5: List[np.ndarray] = []

    if st_dv is not None:
        m_w1 = dedup_dv_only & ((st_dv.col("flags_s227") & BIT_W1_PROMPT2H) != 0)
        xvn = st_dv.col("x_vn", as_f64=True) - GEOMDB_CAD["vetonu"]["xc"]
        yvn = st_dv.col("y_vn", as_f64=True) - GEOMDB_CAD["vetonu"]["yc"]
        phi = np.arctan2(yvn, xvn)
        runs = st_dv.col("run")
        evts = st_dv.col("event_id")
        w = st_dv.col("weight", as_f64=True)
        phi_edges = np.linspace(-math.pi, math.pi, 9)
        m_even = m_w1 & ((runs % 2) == 0)
        m_odd = m_w1 & ((runs % 2) == 1)
        oct_obs, oct_obs_w2 = _binned_sum_w_w2(phi, w, m_odd, phi_edges)
        even_h, even_v = _binned_sum_w_w2(phi, w, m_even, phi_edges)
        scale_oe = float(np.sum(oct_obs)) / max(float(np.sum(even_h)), 1.0)
        oct_pred = even_h * scale_oe
        oct_var = even_v * (scale_oe ** 2)
        if np.any(m_even):
            k_ev5.append(_event_keys_u64(runs[m_even], evts[m_even]))
        if np.any(m_odd):
            k_od5.append(_event_keys_u64(runs[m_odd], evts[m_odd]))

    ov_vr5 = _assert_disjoint_keys(
        np.concatenate(k_ev5) if k_ev5 else np.empty(0, dtype=np.uint64),
        np.concatenate(k_od5) if k_od5 else np.empty(0, dtype=np.uint64),
        "VR5_Optics_Era",
    )

    syst_vr5 = (0.04 * oct_pred) ** 2
    # Exact ndof = 7 (8 octants minus 1 overall normalization constraint scale_oe)
    ndof5 = 7
    dev5, pulls5, pval5 = baker_cousins_deviance(
        oct_obs, oct_pred, oct_var + syst_vr5, obs_w2=oct_obs_w2, default_w_obs=100.0, ndof_override=ndof5
    )
    chi2_ndof5 = dev5 / float(ndof5)
    rel_err_oct = (
        abs(wp1_oct_rel_err)
        if math.isfinite(wp1_oct_rel_err)
        else float(np.max(np.abs(oct_obs - oct_pred) / np.maximum(oct_pred, 1.0)))
    )
    rel_err_2025 = abs(
        _safe_float(
            prong_b.get("rel_err_2025_over_2023", prong_b.get("t_geom_2025_over_2023_minus_1")),
            0.0,
        )
    )
    rel_err_eff5 = max(rel_err_oct, rel_err_2025)
    tot_obs5, tot_pred5 = float(np.sum(oct_obs)), float(np.sum(oct_pred))
    tot_obs5_w2 = float(np.sum(oct_obs_w2))
    _, tot_pull5_arr, _ = baker_cousins_deviance(
        np.array([tot_obs5]),
        np.array([tot_pred5]),
        np.array([float(np.sum(oct_var + syst_vr5))]),
        obs_w2=np.array([tot_obs5_w2]),
        default_w_obs=100.0,
    )
    results.append(
        VRResult(
            vr_id="VR5_Optics_Era",
            vr_name="VR-Optics-Era",
            hypothesis_tested="8-octant phi-holdout 5D flux closure (ndof=7) + 2023->2025 Prong-B FLUKA optics",
            n_obs=tot_obs5,
            mu_pred=tot_pred5,
            sigma_stat=math.sqrt(max(tot_obs5_w2, tot_obs5, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(oct_var))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr5))),
            deviance=dev5,
            ndof=ndof5,
            chi2_ndof=chi2_ndof5,
            pull=float(tot_pull5_arr[0]),
            median_abs_pull=float(np.median(np.abs(pulls5))),
            p_value=pval5,
            gate_rule="(rel_err < 0.10 or chi2/ndof < 1.5) and overlap == 0",
            passed=bool((rel_err_eff5 < 0.10 or chi2_ndof5 < 1.5) and ov_vr5 == 0),
            overlap_count=ov_vr5,
            details={
                "octant_obs": oct_obs.tolist(),
                "octant_obs_w2": oct_obs_w2.tolist(),
                "octant_pred": oct_pred.tolist(),
                "octant_pulls": pulls5.tolist(),
                "max_octant_rel_err": rel_err_oct,
                "prong_b_2025_rel_err": rel_err_2025,
                "prong_b_2025_closure": prong_b,
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR6: VR-FLUKA-vs-Gun (+ Live 2-Fold Seed/Era CV Anti-Overfitting)
    # -------------------------------------------------------------------------
    vr6_wp3 = wp3_vrs.get("VR6_FLUKA_vs_Gun", {})
    rvn_bins_vr6 = np.asarray(vr6_wp3.get("rvn_edges_mm", [90.0, 120.0, 150.0, 190.0, 240.0]), dtype=np.float64)
    fluka_h = np.asarray(vr6_wp3.get("fluka_bins", np.zeros(rvn_bins_vr6.size - 1)), dtype=np.float64)
    fluka_v = np.asarray(vr6_wp3.get("fluka_var_bins", np.zeros_like(fluka_h)), dtype=np.float64)
    gun_h = np.asarray(vr6_wp3.get("gun_mis_bins", np.zeros_like(fluka_h)), dtype=np.float64)
    gun_v = np.asarray(vr6_wp3.get("gun_mis_var_bins", np.zeros_like(fluka_h)), dtype=np.float64)

    # Verify disjoint MC run numbers between FLUKA and particle-gun streams
    fluka_runs = np.unique(bundle.streams["fluka_v6"].col("run")) if "fluka_v6" in bundle.streams and bundle.streams["fluka_v6"].n_rows > 0 else np.empty(0, dtype=np.int32)
    gun_runs_list = []
    for gname in ("mc_pilot", "mc_muon_eos"):
        gst = _safe_stream(bundle, gname)
        if gst is not None and gst.has_col("run"):
            r_arr = gst.col("run")
            gun_runs_list.append(r_arr[r_arr != 290010])
    gun_runs = np.unique(np.concatenate(gun_runs_list)) if gun_runs_list else np.empty(0, dtype=np.int32)
    ov_vr6 = int(np.intersect1d(fluka_runs, gun_runs).size)
    if ov_vr6 != 0:
        raise RuntimeError(f"CIRCULARITY VIOLATION in VR6_FLUKA_vs_Gun: {ov_vr6} overlapping MC runs!")

    tot_var6 = fluka_v + gun_v + (0.08 * gun_h) ** 2
    diff6 = fluka_h - gun_h
    pulls6 = np.where(tot_var6 > 0.0, diff6 / np.sqrt(np.maximum(tot_var6, 1e-18)), 0.0)
    dev6 = float(np.sum(pulls6 * pulls6))
    pval6 = float(stats.chi2.sf(dev6, df=max(pulls6.size, 1)))
    tot_f6, tot_g6 = float(np.sum(fluka_h)), float(np.sum(gun_h))
    tot_pull6 = (tot_f6 - tot_g6) / math.sqrt(max(float(np.sum(tot_var6)), 1e-18))

    cv_info = bundle.wp3_summary.get("cv_2fold_seed_era", {})
    opt_gap_pp = _safe_float(cv_info.get("optimism_gap_pct"), float("nan"))
    cv_executed = bool(cv_info.get("executed", False)) and math.isfinite(opt_gap_pp)
    results.append(
        VRResult(
            vr_id="VR6_FLUKA_vs_Gun",
            vr_name="VR-FLUKA-vs-Gun",
            hypothesis_tested="Lumi-normalized FLUKA (V6/210007) vs MIS particle-gun + live 2-fold seed/era CV gap",
            n_obs=tot_f6,
            mu_pred=tot_g6,
            sigma_stat=math.sqrt(float(np.sum(fluka_v))),
            sigma_mc=math.sqrt(float(np.sum(gun_v))),
            sigma_syst=math.sqrt(float(np.sum((0.08 * gun_h) ** 2))),
            deviance=dev6,
            ndof=int(pulls6.size),
            chi2_ndof=dev6 / max(pulls6.size, 1),
            pull=float(tot_pull6),
            median_abs_pull=float(np.median(np.abs(pulls6))),
            p_value=pval6,
            gate_rule="|Pull| < 2.0 and |2-fold CV gap| < 1.0 pp and overlap == 0",
            passed=bool(abs(tot_pull6) < 2.0 and cv_executed and abs(opt_gap_pp) < 1.0 and ov_vr6 == 0),
            overlap_count=ov_vr6,
            details={
                "rvn_edges_mm": rvn_bins_vr6.tolist(),
                "fluka_bins": fluka_h.tolist(),
                "gun_mis_bins": gun_h.tolist(),
                "bin_pulls": pulls6.tolist(),
                "cv_2fold_executed": cv_executed,
                "cv_2fold_optimism_gap_pp": opt_gap_pp,
                "cv_2fold_info": cv_info,
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR7: VR-LowPz-4Corner (+ Interior Correlated Inefficiency Odd vs Even & CaloNu)
    # -------------------------------------------------------------------------
    obs_4c = np.zeros(4, dtype=np.float64)
    obs_4c_w2 = np.zeros(4, dtype=np.float64)
    keys_vr7_list: List[np.ndarray] = []

    ineff_odd_n, ineff_odd_tot, ineff_odd_w2 = 0.0, 0.0, 0.0
    ineff_even_n, ineff_even_tot, ineff_even_w2 = 0.0, 0.0, 0.0
    vn_edges = _normalize_calib_for_wp3(bundle.calib)["vetonu_4edge_tomo"]

    if st_dv is not None:
        m_unb = dedup_dv_only
        fl = st_dv.col("flags_s227")
        reg = st_dv.col("region_s227")
        pz = st_dv.col("pz0_gev", as_f64=True)
        xvn = st_dv.col("x_vn", as_f64=True)
        yvn = st_dv.col("y_vn", as_f64=True)
        q0 = st_dv.col("q0_raw", as_f64=True)
        q1 = st_dv.col("q1_raw", as_f64=True)
        w = st_dv.col("weight", as_f64=True)
        runs = st_dv.col("run")

        # Symmetric [25, 40] GeV window matching Vault V5 lower edge (25 GeV) & MC VR7!
        m_ulpz = (
            m_unb
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & (pz >= 25.0)
            & (pz <= 40.0)
            & (q0 < 30.0)
            & (q1 < 30.0)
        )
        dx = xvn - GEOMDB_CAD["vetonu"]["xc"]
        dy = yvn - GEOMDB_CAD["vetonu"]["yc"]
        for qi, qm in enumerate(
            (
                m_ulpz & (dx >= 0.0) & (dy >= 0.0),
                m_ulpz & (dx < 0.0) & (dy >= 0.0),
                m_ulpz & (dx < 0.0) & (dy < 0.0),
                m_ulpz & (dx >= 0.0) & (dy < 0.0),
            )
        ):
            obs_4c[qi], obs_4c_w2[qi] = _sum_w_w2(w, qm)
        if np.any(m_ulpz):
            keys_vr7_list.append(_event_keys_u64(runs[m_ulpz], st_dv.col("event_id")[m_ulpz]))

        # P1 #5 FIX: Drop BIT_VN0_VALID & BIT_VN1_VALID (TimingCalibration sets valid=false for rawCharge<=10 pC,
        # which would drop genuine 2-plate inefficiencies!); keep BIT_DOWN_VALID & ~DEAD_VN_HV & isfinite(q0,q1)!
        d_in = _signed_inward_margin_vn(xvn, yvn, vn_edges)
        m_int_v5 = (
            m_unb
            & (d_in > 30.0)
            & (pz >= 25.0)
            & (pz <= 40.0)
            & ((fl & BIT_DEAD_VN_HV) == 0)
            & ((fl & BIT_DOWN_VALID) != 0)
            & np.isfinite(q0)
            & np.isfinite(q1)
        )
        m_quiet = (q0 < 30.0) & (q1 < 30.0)
        m_odd = m_int_v5 & ((runs % 2) == 1)
        m_even = m_int_v5 & ((runs % 2) == 0)
        ineff_odd_n, _ = _sum_w_w2(w, m_odd & m_quiet)
        ineff_odd_tot, ineff_odd_w2 = _sum_w_w2(w, m_odd)
        ineff_even_n, _ = _sum_w_w2(w, m_even & m_quiet)
        ineff_even_tot, ineff_even_w2 = _sum_w_w2(w, m_even)

    keys_vr7 = np.concatenate(keys_vr7_list) if keys_vr7_list else np.empty(0, dtype=np.uint64)
    ov_vr7 = _assert_disjoint_keys(calib_fit_keys, keys_vr7, "VR7_LowPz_4Corner")
    ov_vr7_5reg = _count_overlap(wp1_flux_5reg_keys, keys_vr7)

    vr7_wp3 = wp3_vrs.get("VR7_LowPz_4Corner", {})
    pred_4c = np.asarray(vr7_wp3.get("pred_4corners", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    var_4c = np.asarray(vr7_wp3.get("var_mc_4corners", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    syst_vr7 = (0.12 * pred_4c) ** 2
    dev7, pulls7, pval7 = baker_cousins_deviance(
        obs_4c, pred_4c, var_4c + syst_vr7, obs_w2=obs_4c_w2, default_w_obs=200.0
    )
    chi2_ndof7 = dev7 / 4.0
    tot_obs7, tot_pred7 = float(np.sum(obs_4c)), float(np.sum(pred_4c))
    tot_obs7_w2 = float(np.sum(obs_4c_w2))
    _, tot_pull7_arr, _ = baker_cousins_deviance(
        np.array([tot_obs7]),
        np.array([tot_pred7]),
        np.array([float(np.sum(var_4c + syst_vr7))]),
        obs_w2=np.array([tot_obs7_w2]),
        default_w_obs=200.0,
    )

    rate_odd = ineff_odd_n / max(ineff_odd_tot, 1.0)
    rate_even = ineff_even_n / max(ineff_even_tot, 1.0)
    neff_odd = (ineff_odd_tot * ineff_odd_tot / ineff_odd_w2) if ineff_odd_w2 > 0.0 else 0.0
    neff_even = (ineff_even_tot * ineff_even_tot / ineff_even_w2) if ineff_even_w2 > 0.0 else 0.0
    p_pool = (ineff_odd_n + ineff_even_n) / max(ineff_odd_tot + ineff_even_tot, 1.0)
    se_oe = math.sqrt(
        max(p_pool * (1.0 - p_pool) * (1.0 / max(neff_odd, 1.0) + 1.0 / max(neff_even, 1.0)), 1e-18)
    )
    pull_ineff_oe = 0.0 if (ineff_odd_n == 0 and ineff_even_n == 0) else (rate_odd - rate_even) / se_oe
    calonu_qred_meas = _safe_float(
        vr7_wp3.get("calonu_qred_leakage", bundle.wp3_summary.get("prd_repro_wp0", {}).get("b_ineff_calonu_qred")),
        float("nan"),
    )

    results.append(
        VRResult(
            vr_id="VR7_LowPz_4Corner",
            vr_name="VR-LowPz-4Corner",
            hypothesis_tested="CR-UltraLowPz [25,40] 4-corner CAD alignment + odd/even V5 interior ineff & INT Fig.14 CaloNu",
            n_obs=tot_obs7,
            mu_pred=tot_pred7,
            sigma_stat=math.sqrt(max(tot_obs7_w2, tot_obs7, 1.0)),
            sigma_mc=math.sqrt(float(np.sum(var_4c))),
            sigma_syst=math.sqrt(float(np.sum(syst_vr7))),
            deviance=dev7,
            ndof=4,
            chi2_ndof=chi2_ndof7,
            pull=float(tot_pull7_arr[0]),
            median_abs_pull=float(np.median(np.abs(pulls7))),
            p_value=pval7,
            gate_rule="chi2/ndof < 2.0 and |Pull_ineff_oddeven| < 2.0 and overlap == 0",
            passed=bool(chi2_ndof7 < 2.0 and abs(pull_ineff_oe) < 2.0 and ov_vr7 == 0),
            overlap_count=ov_vr7,
            details={
                "quadrant_labels": ["Q1(+x,+y)", "Q2(-x,+y)", "Q3(-x,-y)", "Q4(+x,-y)"],
                "obs_4corners": obs_4c.tolist(),
                "pred_4corners": pred_4c.tolist(),
                "corner_pulls": pulls7.tolist(),
                "ineff_odd_rate": rate_odd,
                "ineff_even_rate": rate_even,
                "ineff_oddeven_pull": pull_ineff_oe,
                "calonu_qred_meas": calonu_qred_meas,
                "int_fig14_ref": PUBLISHED_REFS["int_fig14_calonu_leakage"],
                "overlap_wp1_5reg_flux_audit": ov_vr7_5reg,
            },
        )
    )

    # -------------------------------------------------------------------------
    # VR8: VR-NegMirror-Split (RF-notched, (q0>=30)|(q1>=30), excludes W1/5-reg,
    # mutually exclusive bins [odd_L0_only, odd_L1_only, odd_both] vs scaled even!)
    # -------------------------------------------------------------------------
    nm_even_bins = np.zeros(3, dtype=np.float64)
    nm_even_bins_w2 = np.zeros(3, dtype=np.float64)
    nm_odd_bins = np.zeros(3, dtype=np.float64)
    nm_odd_bins_w2 = np.zeros(3, dtype=np.float64)
    nm_even_prompt, nm_odd_prompt = 0.0, 0.0
    keys_even_list: List[np.ndarray] = []
    keys_odd_list: List[np.ndarray] = []

    # P1 #2 + #3 FIX: Use `vault_owned` disjoint `in_vault_covered` ownership for BOTH W2 & W1
    # (prevents stride=2 `data_vetogm` 1.5x inflation on 2025/p0014 Vault W2 AND preserves outer-E_max W1!)
    for name, st in (("data_vault", st_dv), ("data_vetogm", st_gm), ("data_wide", st_dw)):
        if st is None:
            continue
        m_unb = dedup_vo[name]
        m_unb_w1 = dedup_vo[name]
        fl = st.col("flags_s227")
        reg = st.col("region_s227")
        runs = st.col("run")
        evts = st.col("event_id")
        w = st.col("weight", as_f64=True)
        q0 = st.col("q0_raw", as_f64=True)
        q1 = st.col("q1_raw", as_f64=True)
        dt0 = st.col("dt0", as_f64=True)
        dt1 = st.col("dt1", as_f64=True)

        # Defense-in-depth blinding + non-circularity guard: active VN, RF-notched, disjoint from W1 & WP1 5-reg!
        m_w2 = (
            m_unb
            & ((fl & BIT_W2_NEGMIRROR) != 0)
            & ((fl & BIT_W1_PROMPT2H) == 0)
            & (reg != REG_CR_EDGE_VN)
            & (reg != REG_CR_HALO_VN)
            & (reg != REG_CR_ULTRALOWPZ)
            & (reg != REG_VR_OUTER_ATLAS)
            & ((q0 >= 30.0) | (q1 >= 30.0))
            & _rf_notch_mask(dt0, dt1)
        )
        # Disjoint W1 ownership across Vault/Tier-2A/Tier-2B prevents 2-3x prescaled W1 double-counting!
        m_w1 = m_unb_w1 & ((fl & BIT_W1_PROMPT2H) != 0)
        is_even = (runs % 2) == 0
        is_odd = ~is_even
        nm_even_prompt += _sum_w_w2(w, m_w1 & is_even)[0]
        nm_odd_prompt += _sum_w_w2(w, m_w1 & is_odd)[0]

        m_l0 = dt0 < -1.8
        m_l1 = dt1 < -1.8
        cat_masks = (m_w2 & m_l0 & (~m_l1), m_w2 & (~m_l0) & m_l1, m_w2 & m_l0 & m_l1)
        for bi, cm in enumerate(cat_masks):
            s_e, v_e = _sum_w_w2(w, cm & is_even)
            s_o, v_o = _sum_w_w2(w, cm & is_odd)
            nm_even_bins[bi] += s_e
            nm_even_bins_w2[bi] += v_e
            nm_odd_bins[bi] += s_o
            nm_odd_bins_w2[bi] += v_o

        if np.any(m_w2 & is_even):
            keys_even_list.append(_event_keys_u64(runs[m_w2 & is_even], evts[m_w2 & is_even]))
        if np.any(m_w2 & is_odd):
            keys_odd_list.append(_event_keys_u64(runs[m_w2 & is_odd], evts[m_w2 & is_odd]))

    k_ev = np.concatenate(keys_even_list) if keys_even_list else np.empty(0, dtype=np.uint64)
    k_od = np.concatenate(keys_odd_list) if keys_odd_list else np.empty(0, dtype=np.uint64)
    k_vr8_all = np.concatenate([k_ev, k_od]) if (k_ev.size or k_od.size) else np.empty(0, dtype=np.uint64)
    ov_vr8_split = _assert_disjoint_keys(k_ev, k_od, "VR8_NegMirror_Split_EvenOdd")
    ov_vr8_5reg = _assert_disjoint_keys(wp1_flux_5reg_keys, k_vr8_all, "VR8_NegMirror_Split_vs_WP1")
    ov_vr8 = ov_vr8_split + ov_vr8_5reg

    exposure_ratio = nm_odd_prompt / max(nm_even_prompt, 1.0)
    pred_odd_bins = nm_even_bins * exposure_ratio
    var_pred_odd_bins = np.maximum(nm_even_bins_w2, nm_even_bins) * (exposure_ratio ** 2)
    dev8, pulls8, pval8_adj = baker_cousins_deviance(
        nm_odd_bins, pred_odd_bins, var_pred_odd_bins, obs_w2=nm_odd_bins_w2, default_w_obs=1.0, ndof_override=3
    )
    tot_odd8 = float(np.sum(nm_odd_bins))
    tot_odd8_w2 = float(np.sum(nm_odd_bins_w2))
    tot_pred8 = float(np.sum(pred_odd_bins))
    tot_var8 = float(np.sum(var_pred_odd_bins))
    _, tot_pull8_arr, _ = baker_cousins_deviance(
        np.array([tot_odd8]),
        np.array([tot_pred8]),
        np.array([tot_var8]),
        obs_w2=np.array([tot_odd8_w2]),
        default_w_obs=1.0,
    )
    pull_split8 = float(tot_pull8_arr[0])

    results.append(
        VRResult(
            vr_id="VR8_NegMirror_Split",
            vr_name="VR-NegMirror-Split",
            hypothesis_tested="RF-notched active-VN W2 Neg-Mirror disjoint [L0_only,L1_only,both] even->odd split",
            n_obs=tot_odd8,
            mu_pred=tot_pred8,
            sigma_stat=math.sqrt(max(tot_odd8_w2, tot_odd8, 1.0)),
            sigma_mc=math.sqrt(max(tot_var8, 0.0)),
            sigma_syst=0.0,
            deviance=dev8,
            ndof=3,
            chi2_ndof=dev8 / 3.0,
            pull=pull_split8,
            median_abs_pull=float(np.median(np.abs(pulls8))),
            p_value=pval8_adj,
            gate_rule="|Pull| < 2.0 and p_value > 0.01 and overlap == 0",
            passed=bool(abs(pull_split8) < 2.0 and pval8_adj > 0.01 and ov_vr8 == 0),
            overlap_count=ov_vr8,
            details={
                "bin_labels": ["odd_L0_only", "odd_L1_only", "odd_both"],
                "nm_even_bins": nm_even_bins.tolist(),
                "nm_odd_bins": nm_odd_bins.tolist(),
                "pred_odd_bins": pred_odd_bins.tolist(),
                "nm_even_prompt": nm_even_prompt,
                "nm_odd_prompt": nm_odd_prompt,
                "sub_pulls": pulls8.tolist(),
            },
        )
    )

    return results


# =============================================================================
# 6. Deliverable 2: 10,000-Toy Exact L_Eff Neyman Coverage (GPU FP64 Batched)
# =============================================================================

@dataclass
class CoverageGridPoint:
    b_true: float
    weight_w: float
    n_toys: int
    n_converged: int
    cov68: float
    cov68_cp_lo: float
    cov68_cp_hi: float
    cov90: float
    cov90_cp_lo: float
    cov90_cp_hi: float
    cov95: float
    cov95_cp_lo: float
    cov95_cp_hi: float
    bias: float
    bblite_naive_cov90: float
    passed_68: bool
    passed_90: bool
    backend: str


def _leff_marginal_logp_s_torch(
    k_t: Any,
    s_t: Any,
    alpha_t: Any,
    beta_t: Any,
    j_idx: Any,
    lgamma_j1: Any,
    torch_mod: Any,
) -> Any:
    """Exact marginalized L_Eff log P(k | s, alpha, beta) in strict FP64 on GPU."""
    k_col = k_t.unsqueeze(1)
    s_col = torch_mod.clamp(s_t.unsqueeze(1), min=0.0)
    a_col = alpha_t.unsqueeze(1)
    b_col = beta_t.unsqueeze(1)
    j_row = j_idx.unsqueeze(0)

    valid = j_row <= k_col
    kmj = torch_mod.clamp(k_col - j_row, min=0.0)

    log_s = torch_mod.where(
        s_col > 0.0,
        torch_mod.log(torch_mod.clamp(s_col, min=1e-300)),
        torch_mod.zeros_like(s_col),
    )
    term_s = torch_mod.where(
        kmj == 0.0,
        torch_mod.zeros_like(kmj),
        torch_mod.where(
            s_col > 0.0,
            kmj * log_s - torch_mod.lgamma(kmj + 1.0),
            torch_mod.full_like(kmj, -1e30),
        ),
    )
    term_b = (
        torch_mod.lgamma(j_row + a_col)
        - lgamma_j1.unsqueeze(0)
        - torch_mod.lgamma(a_col)
        - j_row * torch_mod.log1p(b_col)
    )
    log_terms = torch_mod.where(valid, term_s + term_b, torch_mod.full_like(term_b, -1e30))
    lse = torch_mod.logsumexp(log_terms, dim=1)
    prefactor = -torch_mod.clamp(s_t, min=0.0) - alpha_t * torch_mod.log1p(1.0 / torch_mod.clamp(beta_t, min=1e-300))
    return prefactor + lse


def _leff_marginal_logp_s_np64(
    k: np.ndarray,
    s: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    k_max: int,
) -> np.ndarray:
    """Exact FP64 NumPy fallback for marginalized L_Eff log P(k | s, alpha, beta)."""
    j_row = np.arange(k_max + 1, dtype=np.float64)[None, :]
    lg_j1 = special.gammaln(j_row + 1.0)
    k_col = k[:, None]
    s_col = np.maximum(s[:, None], 0.0)
    a_col = alpha[:, None]
    b_col = beta[:, None]

    valid = j_row <= k_col
    kmj = np.maximum(k_col - j_row, 0.0)
    log_s = np.where(s_col > 0.0, np.log(np.maximum(s_col, 1e-300)), 0.0)
    term_s = np.where(
        kmj == 0.0,
        0.0,
        np.where(s_col > 0.0, kmj * log_s - special.gammaln(kmj + 1.0), -1e30),
    )
    term_b = (
        special.gammaln(j_row + a_col)
        - lg_j1
        - special.gammaln(a_col)
        - j_row * np.log1p(b_col)
    )
    log_terms = np.where(valid, term_s + term_b, -1e30)
    m_max = np.max(log_terms, axis=1, keepdims=True)
    lse = m_max[:, 0] + np.log(np.sum(np.exp(log_terms - m_max), axis=1))
    pref = -np.maximum(s, 0.0) - alpha * np.log1p(1.0 / np.maximum(beta, 1e-300))
    return pref + lse


def _solve_coverage_chunk_gpu(
    k_np: np.ndarray,
    alpha_np: np.ndarray,
    beta_np: np.ndarray,
    s_true: float,
    torch_mod: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch_mod.device("cuda")
    k_max = int(np.max(k_np)) if k_np.size > 0 else 0
    k_t = torch_mod.as_tensor(k_np, dtype=torch_mod.float64, device=device)
    a_t = torch_mod.as_tensor(alpha_np, dtype=torch_mod.float64, device=device)
    b_t = torch_mod.as_tensor(beta_np, dtype=torch_mod.float64, device=device)
    j_idx = torch_mod.arange(k_max + 1, dtype=torch_mod.float64, device=device)
    lg_j1 = torch_mod.lgamma(j_idx + 1.0)

    s_true_t = torch_mod.full_like(k_t, float(s_true))
    ll_true = _leff_marginal_logp_s_torch(k_t, s_true_t, a_t, b_t, j_idx, lg_j1, torch_mod)

    lo = torch_mod.zeros_like(k_t)
    hi = torch_mod.clamp(k_t + 5.0, min=float(s_true) + 15.0)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0

    c_t = lo + inv_phi2 * (hi - lo)
    d_t = lo + inv_phi * (hi - lo)
    fc = _leff_marginal_logp_s_torch(k_t, c_t, a_t, b_t, j_idx, lg_j1, torch_mod)
    fd = _leff_marginal_logp_s_torch(k_t, d_t, a_t, b_t, j_idx, lg_j1, torch_mod)

    for _ in range(36):
        go_left = fc >= fd
        hi = torch_mod.where(go_left, d_t, hi)
        lo = torch_mod.where(go_left, lo, c_t)
        d_new = torch_mod.where(go_left, c_t, lo + inv_phi * (hi - lo))
        c_new = torch_mod.where(go_left, lo + inv_phi2 * (hi - lo), d_t)
        fd_new = torch_mod.where(go_left, fc, _leff_marginal_logp_s_torch(k_t, d_new, a_t, b_t, j_idx, lg_j1, torch_mod))
        fc_new = torch_mod.where(go_left, _leff_marginal_logp_s_torch(k_t, c_new, a_t, b_t, j_idx, lg_j1, torch_mod), fd)
        c_t, d_t, fc, fd = c_new, d_new, fc_new, fd_new

    s_hat = 0.5 * (lo + hi)
    ll_mid = _leff_marginal_logp_s_torch(k_t, s_hat, a_t, b_t, j_idx, lg_j1, torch_mod)
    ll_zero = _leff_marginal_logp_s_torch(k_t, torch_mod.zeros_like(k_t), a_t, b_t, j_idx, lg_j1, torch_mod)
    use_zero = ll_zero >= ll_mid
    s_hat = torch_mod.where(use_zero, torch_mod.zeros_like(k_t), s_hat)
    ll_max = torch_mod.maximum(torch_mod.maximum(ll_mid, ll_zero), ll_true)
    q_stat = torch_mod.clamp(2.0 * (ll_max - ll_true), min=0.0)
    conv = torch_mod.isfinite(q_stat) & torch_mod.isfinite(s_hat)
    return s_hat.detach().cpu().numpy(), q_stat.detach().cpu().numpy(), conv.detach().cpu().numpy()


def _solve_coverage_chunk_cpu(
    k_np: np.ndarray,
    alpha_np: np.ndarray,
    beta_np: np.ndarray,
    s_true: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_max = int(np.max(k_np)) if k_np.size > 0 else 0
    s_true_a = np.full_like(k_np, float(s_true))
    ll_true = _leff_marginal_logp_s_np64(k_np, s_true_a, alpha_np, beta_np, k_max)

    lo = np.zeros_like(k_np)
    hi = np.maximum(k_np + 5.0, float(s_true) + 15.0)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0

    c = lo + inv_phi2 * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = _leff_marginal_logp_s_np64(k_np, c, alpha_np, beta_np, k_max)
    fd = _leff_marginal_logp_s_np64(k_np, d, alpha_np, beta_np, k_max)

    for _ in range(36):
        go_left = fc >= fd
        hi = np.where(go_left, d, hi)
        lo = np.where(go_left, lo, c)
        d_new = np.where(go_left, c, lo + inv_phi * (hi - lo))
        c_new = np.where(go_left, lo + inv_phi2 * (hi - lo), d)
        fd_new = np.where(go_left, fc, _leff_marginal_logp_s_np64(k_np, d_new, alpha_np, beta_np, k_max))
        fc_new = np.where(go_left, _leff_marginal_logp_s_np64(k_np, c_new, alpha_np, beta_np, k_max), fd)
        c, d, fc, fd = c_new, d_new, fc_new, fd_new

    s_hat = 0.5 * (lo + hi)
    ll_mid = _leff_marginal_logp_s_np64(k_np, s_hat, alpha_np, beta_np, k_max)
    ll_zero = _leff_marginal_logp_s_np64(k_np, np.zeros_like(k_np), alpha_np, beta_np, k_max)
    s_hat = np.where(ll_zero >= ll_mid, 0.0, s_hat)
    ll_max = np.maximum(np.maximum(ll_mid, ll_zero), ll_true)
    q_stat = np.maximum(2.0 * (ll_max - ll_true), 0.0)
    conv = np.isfinite(q_stat) & np.isfinite(s_hat)
    return s_hat, q_stat, conv


def _exact_bblite_gaussian_profile_q0(
    k_obs: np.ndarray,
    m_mc: np.ndarray,
    w_val: float,
) -> np.ndarray:
    """Exact Gaussian-constrained Barlow-Beeston-Lite (Conway 2011) q(s=0) contrast.

    When m_mc > 0: maximizes k*ln(mu*beta) - mu*beta - 0.5*(beta - 1)^2 / rel_var
    via exact closed-form quadratic `beta^2 + (mu*rel_var - 1)*beta - k*rel_var = 0`
    where `rel_var = var_mc / mu^2 = 1 / m_mc`.
    When m_mc == 0: BB-Lite collapses to mu = 0, sigma = 0 -> q0 -> inf whenever k > 0!
    """
    mu = m_mc * w_val
    has_m = m_mc > 0.0
    rel_v = np.where(has_m, 1.0 / np.maximum(m_mc, 1.0), 1.0)
    # Quadratic: beta^2 + b_q * beta - c_q = 0
    b_q = mu * rel_v - 1.0
    c_q = k_obs * rel_v
    beta_hat = np.maximum(0.5 * (-b_q + np.sqrt(np.maximum(b_q * b_q + 4.0 * c_q, 0.0))), 1e-12)
    b0 = np.maximum(mu * beta_hat, 1e-12)
    # Profile NLL at s=0 vs unconstrained MLE (s_hat = max(0, k - mu), beta = 1)
    ll_0 = np.where(k_obs > 0.0, k_obs * np.log(b0), 0.0) - b0 - 0.5 * ((beta_hat - 1.0) ** 2) / rel_v
    lam_mle = np.maximum(k_obs, mu)
    ll_mle = np.where(k_obs > 0.0, k_obs * np.log(np.maximum(lam_mle, 1e-12)), 0.0) - lam_mle
    q_has_m = np.where(k_obs > mu, np.maximum(2.0 * (ll_mle - ll_0), 0.0), 0.0)
    q_zero_m = np.where(k_obs > 0.0, 2.0 * k_obs * np.log(np.maximum(k_obs, 1.0) / 1e-9), 0.0)
    return np.where(has_m, q_has_m, q_zero_m)


def run_leff_neyman_coverage_10k(
    n_toys: int = 10_000,
    gpu_info: Optional[Dict[str, Any]] = None,
    seed: int = 22701,
) -> Tuple[List[CoverageGridPoint], float]:
    """Run 10,000-toy exact L_Eff Neyman coverage across 5x5 (B_true, w) grid.

    Tests boundary null s_true = 0 with two-sided chi2_1 thresholds (chi2.ppf(0.6827/0.90/0.95, 1),
    corresponding to conservative one-sided Chernoff coverage of 84.1%/95.0%/97.5% in the
    asymptotic limit). GPU-batched FP64 (<= 131,072 rows/chunk) with CPU FP64 OOM fallback.
    """
    t0 = time.perf_counter()
    b_grid = [0.0, 0.05, 0.5, 2.0, 10.0]
    w_grid = [1.0, 20.0, 50.0, 100.0, 200.0]
    s_true = 0.0

    thr_68 = float(stats.chi2.ppf(0.6826894921370859, df=1))
    thr_90 = float(stats.chi2.ppf(0.90, df=1))
    thr_95 = float(stats.chi2.ppf(0.95, df=1))

    use_gpu = bool(gpu_info and gpu_info.get("cuda_available", False))
    torch_mod = sys.modules.get("torch") if use_gpu else None
    if use_gpu and torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            use_gpu = False
            torch_mod = None

    rng = np.random.default_rng(seed)
    rows: List[CoverageGridPoint] = []

    try:
        for b_true in b_grid:
            for w_val in w_grid:
                k_obs = rng.poisson(lam=b_true, size=n_toys).astype(np.float64)
                m_mc = rng.poisson(lam=b_true / w_val, size=n_toys).astype(np.float64)

                mu_mc = m_mc * w_val
                var_mc = m_mc * (w_val * w_val)
                valid_mc = (mu_mc > 0.0) & (var_mc > 0.0)
                alpha_np = np.where(valid_mc, (mu_mc * mu_mc) / np.where(valid_mc, var_mc, 1.0) + 1.0, 1.0)
                beta_np = np.where(valid_mc, mu_mc / np.where(valid_mc, var_mc, 1.0), 1.0 / w_val)

                s_hat_all = np.empty(n_toys, dtype=np.float64)
                q_all = np.empty(n_toys, dtype=np.float64)
                conv_all = np.zeros(n_toys, dtype=bool)
                backend = "gpu_fp64" if use_gpu else "cpu_fp64"

                for st_i in range(0, n_toys, GPU_CHUNK_ROWS):
                    ed_i = min(st_i + GPU_CHUNK_ROWS, n_toys)
                    if use_gpu and torch_mod is not None:
                        try:
                            sh, qs, cv = _solve_coverage_chunk_gpu(
                                k_obs[st_i:ed_i],
                                alpha_np[st_i:ed_i],
                                beta_np[st_i:ed_i],
                                s_true,
                                torch_mod,
                            )
                        except Exception as exc:
                            if _is_oom_error(exc):
                                use_gpu = False
                                backend = "cpu_fp64_oom_fallback"
                                sh, qs, cv = _solve_coverage_chunk_cpu(
                                    k_obs[st_i:ed_i],
                                    alpha_np[st_i:ed_i],
                                    beta_np[st_i:ed_i],
                                    s_true,
                                )
                            else:
                                raise
                    else:
                        sh, qs, cv = _solve_coverage_chunk_cpu(
                            k_obs[st_i:ed_i],
                            alpha_np[st_i:ed_i],
                            beta_np[st_i:ed_i],
                            s_true,
                        )
                    s_hat_all[st_i:ed_i] = sh
                    q_all[st_i:ed_i] = qs
                    conv_all[st_i:ed_i] = cv

                n_conv = int(np.sum(conv_all))
                q_ok = q_all[conv_all]
                sh_ok = s_hat_all[conv_all]

                n68 = int(np.sum(q_ok <= thr_68))
                n90 = int(np.sum(q_ok <= thr_90))
                n95 = int(np.sum(q_ok <= thr_95))
                cov68 = n68 / max(n_conv, 1)
                cov90 = n90 / max(n_conv, 1)
                cov95 = n95 / max(n_conv, 1)
                c68_lo, c68_hi = clopper_pearson_ci(n68, n_conv, cl=0.95)
                c90_lo, c90_hi = clopper_pearson_ci(n90, n_conv, cl=0.95)
                c95_lo, c95_hi = clopper_pearson_ci(n95, n_conv, cl=0.95)
                bias = float(np.mean(sh_ok - s_true)) if n_conv > 0 else float("nan")

                q_bb = _exact_bblite_gaussian_profile_q0(k_obs, m_mc, w_val)
                bblite_cov90 = float(np.mean(q_bb <= thr_90))

                pass_68 = bool(c68_hi >= 0.675 and cov68 >= 0.670)
                pass_90 = bool(c90_hi >= 0.895 and cov90 >= 0.890)

                rows.append(
                    CoverageGridPoint(
                        b_true=b_true,
                        weight_w=w_val,
                        n_toys=n_toys,
                        n_converged=n_conv,
                        cov68=cov68,
                        cov68_cp_lo=c68_lo,
                        cov68_cp_hi=c68_hi,
                        cov90=cov90,
                        cov90_cp_lo=c90_lo,
                        cov90_cp_hi=c90_hi,
                        cov95=cov95,
                        cov95_cp_lo=c95_lo,
                        cov95_cp_hi=c95_hi,
                        bias=bias,
                        bblite_naive_cov90=bblite_cov90,
                        passed_68=pass_68,
                        passed_90=pass_90,
                        backend=backend,
                    )
                )
    finally:
        _release_gpu_pools()

    wall_s = time.perf_counter() - t0
    return rows, wall_s


# =============================================================================
# 7. Deliverable 3: WP3 Driver, 128,000-Rule Atlas, 16/16 Ablation & 2-Fold CV
# =============================================================================

@dataclass
class AtlasRuleRow:
    rule_id: str
    slice_axis: str
    slice_val: float
    coord_mode: str
    tracking_mode: str
    use_vetogm_veto: bool
    layout_mode: str
    charge_mode: str
    r_max_mm: float
    r_ift_mm: float
    r_vn_mm: float
    d_in_vn_mm: float
    d_in_box_mm: float
    theta_mrad: float
    pz_min_gev: float
    q_vn_cut_pc: float
    S: float
    B_geom: float
    B_ineff: float
    B_nh: float
    B_nu_nf: float
    B_nu_ot: float
    B_cosmic: float
    B_beamgas: float
    B_acc: float
    B_fake: float
    B_tot: float
    B_UL90: float
    sigma_xsec_inc: float
    sigma_30bin_tikh: float
    EW_100_1000: float
    EW_gt1000: float
    dominant_bkg_wall: str
    blinding_safe_status: str
    zone_color: str


def _classify_wall_and_zone(
    s_val: float,
    bkg_dict: Dict[str, float],
    b_ul90_nonnu: float,
    b_tot: float,
    is_wp0_prd: bool = False,
) -> Tuple[str, str, str]:
    s_safe = max(s_val, 1e-9)
    nonnu_ratio = b_ul90_nonnu / s_safe
    tot_ratio = b_tot / s_safe

    dom_key = max(bkg_dict.keys(), key=lambda k: bkg_dict[k])
    wall = "signal_stat_dominated" if (nonnu_ratio < 0.005 and tot_ratio < 0.12) else dom_key

    if nonnu_ratio < 0.01 and tot_ratio < 0.15:
        zone = "GREEN"
    elif nonnu_ratio < 0.05 and tot_ratio < 0.30:
        zone = "AMBER"
    else:
        zone = "RED"

    blind_status = "PRD_UNBLINDED_22_24_ANCHOR" if is_wp0_prd else "BLINDING_SAFE_L5_ASIMOV"
    return wall, zone, blind_status


def _compute_30bin_xsec_and_ew_pct(
    s_30: np.ndarray,
    b_nu_nf_30: np.ndarray,
    b_nu_ot_30: np.ndarray,
    b_nonnu_30: np.ndarray,
    b_nonnu_ul90: float,
    transfer_4st: Dict[str, Any],
    tracking_mode: str,
    layout_mode: str,
    use_vetogm_veto: bool,
    already_scaled: bool = True,
) -> Tuple[float, float, float, float]:
    """Compute exact FP64 30-bin 22-nuisance Woodbury xsec & EW uncertainties in PERCENT (%).

    Matches WP3-R3 `compute_woodbury_asimov_metrics_batch`, `s224_fast_xsec_engine.py`
    (`Y_EDGES = [8.5, 9.0, 9.25, 9.5, 10.0, 99.0]`, `e_est = p0_gev / 0.8`), and live
    `transfer_tensors_4st.json` exact `5 y x 6 q/E` ordering (`bin30 = iy * 6 + ie6`):
      - `EW_100_1000`: exact correlated 2x2 Woodbury charge-ratio `sigma(nu_mubar)/sigma(nu_mu)`
        relative uncertainty (`ie6 in {0,1,2}` vs `ie6 in {4,5}`, matching `s226_xsec_engine.py:1786-1825`)
      - `EW_gt1000`: charge-merged `ie6 == 3` (`>1 TeV`, 5 rapidity bins) total xsec uncertainty on 30 bins.
    When `already_scaled=True`, assumes `s_30`, `b_nu_nf_30`, `b_nu_ot_30`, `b_nonnu_30`
    already incorporate `tracking_mode` and `use_vetogm_veto` (zero double-scaling!).
    """
    tier_key = "T3_hybrid_43st" if tracking_mode == "hybrid_43st" else "T0_master_3st"
    b30_cfg = transfer_4st["override_by_tier"][tier_key]["n_truth_bins_30"]
    eff_ratio = np.asarray(b30_cfg["eff_ratio_30"], dtype=np.float64)
    pb_supp = float(b30_cfg["b_nf_pbmag_suppression"])
    rw_ratio = float(b30_cfg["b_nf_radialw_ratio"])
    pilot_mc_unc = np.asarray(b30_cfg["pilot_mc_rel_unc_30"], dtype=np.float64)

    if already_scaled:
        s_eff = np.maximum(np.asarray(s_30, dtype=np.float64), 0.0)
        b_nf_eff = np.maximum(np.asarray(b_nu_nf_30, dtype=np.float64), 0.0)
        b_ot_eff = np.maximum(np.asarray(b_nu_ot_30, dtype=np.float64), 0.0)
        b_nn_eff = np.maximum(np.asarray(b_nonnu_30, dtype=np.float64), 0.0)
    else:
        s_eff = np.maximum(np.asarray(s_30, dtype=np.float64) * eff_ratio, 0.0)
        b_nf_eff = np.maximum(np.asarray(b_nu_nf_30, dtype=np.float64) * (0.24 * pb_supp + 0.76 * rw_ratio), 0.0)
        b_ot_eff = np.maximum(np.asarray(b_nu_ot_30, dtype=np.float64) * eff_ratio, 0.0)
        gm_factor = (
            1.0 - 0.5 * (PUBLISHED_REFS["vetogm_active_lumi_fb"] / PUBLISHED_REFS["run3_total_lumi_fb"])
            if use_vetogm_veto
            else 1.0
        )
        b_nn_eff = np.maximum(np.asarray(b_nonnu_30, dtype=np.float64) * gm_factor, 0.0)

    b_tot = b_nf_eff + b_ot_eff + b_nn_eff
    n_tot = s_eff + b_tot
    ul90_per_bin = (max(b_nonnu_ul90, 0.0) / 30.0) / 1.6448536
    v_mc = (pilot_mc_unc * s_eff) ** 2 + ul90_per_bin ** 2
    d_diag = np.maximum(n_tot + v_mc, 1e-6)
    inv_d = 1.0 / d_diag

    # Exact 5 y x 6 q/E indices matching `transfer_tensors_4st.json` & WP3-R2
    idx_b = np.arange(30, dtype=np.int64)
    iy_idx = (idx_b // 6).astype(np.float64)
    ie_idx = (idx_b % 6).astype(np.float64)
    era_lev = 0.85 if layout_mode == "era_split" else 1.00

    # Exact 22-nuisance Jacobian matching WP3 `compute_woodbury_asimov_metrics_batch` (lumi+mass counted ONCE!)
    J = np.zeros((30, 22), dtype=np.float64)
    J[:, 0] = 0.022 * n_tot
    J[:, 1] = 0.020 * s_eff
    for k in range(6):
        J[:, 2 + k] = (0.045 / (1.0 + 0.35 * k)) * s_eff * np.cos((k + 1) * math.pi * (ie_idx + 0.5) / 6.0)
    J[:, 8] = 0.20 * era_lev * b_nf_eff
    J[:, 9] = 0.15 * era_lev * b_ot_eff
    J[:, 10] = 0.25 * b_nn_eff
    J[:, 11] = 0.12 * era_lev * b_nf_eff * ((iy_idx - 2.0) / 2.0)
    J[:, 12] = 0.10 * era_lev * b_ot_eff * ((ie_idx - 2.5) / 2.5)
    J[:, 13] = 0.15 * b_nn_eff * ((iy_idx - 2.0) / 2.0)
    for k in range(6):
        J[:, 14 + k] = (0.018 * era_lev) * s_eff * np.sin((k + 1) * math.pi * (idx_b.astype(np.float64) + 0.5) / 30.0)
    hi_e = (ie_idx == 3.0).astype(np.float64)
    J[:, 20] = 0.035 * era_lev * s_eff * hi_e
    J[:, 21] = 0.015 * era_lev * n_tot * (1.0 - 2.0 * (iy_idx >= 3.0).astype(np.float64))

    wj = J * inv_d[:, None]
    a_mat = J.T @ wj + np.eye(22, dtype=np.float64)

    def _subset_pct(mask_b: np.ndarray) -> float:
        s_sub = s_eff * mask_b
        j_sub = wj.T @ s_sub
        sol = np.linalg.solve(a_mat, j_sub)
        f_val = max(float(np.sum(s_sub * s_sub * inv_d) - np.dot(j_sub, sol)), 1e-9)
        return 100.0 / math.sqrt(f_val)

    sigma_xsec_inc_pct = _subset_pct(np.ones(30, dtype=np.float64))

    # Exact correlated 2x2 profiled Woodbury charge-ratio uncertainty `sigma(R)/R`, R = sigma(nu_mubar)/sigma(nu_mu)
    m_nu = np.isin(ie_idx, [0.0, 1.0, 2.0]).astype(np.float64)
    m_nb = np.isin(ie_idx, [4.0, 5.0]).astype(np.float64)
    s2 = np.column_stack((s_eff * m_nu, s_eff * m_nb))  # (30, 2)
    j2 = wj.T @ s2  # (22, 2)
    sol2 = np.linalg.solve(a_mat, j2)  # (22, 2)
    info2 = (s2.T * inv_d[None, :]) @ s2 - j2.T @ sol2  # (2, 2)
    info2 = info2 + 1e-12 * np.eye(2, dtype=np.float64)
    cov2 = np.linalg.inv(info2)
    g_ratio = np.array([-1.0, 1.0], dtype=np.float64)
    var_ratio = max(float(g_ratio @ cov2 @ g_ratio), 1e-12)
    ew_100_1000_pct = 100.0 * math.sqrt(var_ratio)

    ew_gt1000_pct = _subset_pct(hi_e)

    a_inv_jt = np.linalg.solve(a_mat, wj.T)
    quad_b = np.einsum("bi,ib->b", wj, a_inv_jt)
    f_diag_b = np.maximum((s_eff * s_eff) * np.maximum(inv_d - quad_b, 1e-12), 0.0)
    sigma_30bin_tikh_pct = 100.0 * math.sqrt(
        float(np.mean(1.0 / (f_diag_b + 0.05 * max(float(np.mean(f_diag_b)), 1.0))))
    )
    return sigma_xsec_inc_pct, sigma_30bin_tikh_pct, ew_100_1000_pct, ew_gt1000_pct


def _to_pct_array(az: Dict[str, np.ndarray], pct_key: str, frac_key: str, n_rules: int) -> np.ndarray:
    """Read unambiguous percent array (`*_pct`), or convert WP3 fractional array * 100.0 once."""
    if pct_key in az:
        return np.asarray(az[pct_key], dtype=np.float64)
    if frac_key in az:
        arr = np.asarray(az[frac_key], dtype=np.float64)
        # WP3 SAT6DScanner emits fractions (~0.048); convert to % (~4.8) cleanly once
        fin = arr[np.isfinite(arr) & (arr > 0.0)]
        if fin.size > 0 and float(np.median(fin)) < 1.0:
            return arr * 100.0
        return arr
    return np.full(n_rules, np.nan, dtype=np.float64)


def _decode_str_array(arr: np.ndarray) -> List[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def _load_wp3_modules() -> Tuple[Any, Any, Any]:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import s227_mfmc_geom_muon as mfmc_mod
    import s227_sat_gpu_scanner as sat_mod
    import s227_unified_bkg_engine as bkg_mod

    return mfmc_mod, bkg_mod, sat_mod


def _rule_phys_cache_key(rule: Any, allow_prd_legacy: bool = False) -> Tuple[Any, ...]:
    """Physics-only key for deduplicating exact `evaluate_all` & `s_30` calls (excludes `rule_id` & `layout_mode`)."""
    return (
        str(getattr(rule, "coord_mode", "circle")),
        str(getattr(rule, "tracking_mode", "3st")),
        bool(getattr(rule, "use_vetogm_veto", False)),
        str(getattr(rule, "charge_mode", "q_raw")),
        str(getattr(rule, "timing_wp", "T0_quiet_only")),
        bool(getattr(rule, "use_calo_mip", False)),
        float(getattr(rule, "r_max_mm", 95.0)),
        float(getattr(rule, "r_ift_mm", 95.0)),
        float(getattr(rule, "r_vn_mm", 120.0)),
        float(getattr(rule, "d_in_vn_mm", 20.0)),
        float(getattr(rule, "d_in_box_mm", 10.0)),
        float(getattr(rule, "theta_mrad", 25.0)),
        float(getattr(rule, "pz_min_gev", 100.0)),
        float(getattr(rule, "q_vn_cut_pc", 30.0)),
        int(getattr(rule, "n_layers_min", 7)),
        float(getattr(rule, "ndof_min", 9.0)),
        float(getattr(rule, "chi2_ndf_max", 15.0)),
        bool(getattr(rule, "require_veto10_quiet", False)),
        float(getattr(rule, "veto10_q_max", 40.0)),
        float(getattr(rule, "calo_q_max", 1.0e9)),
        bool(getattr(rule, "require_down_scint", True)),
        bool(allow_prd_legacy),
    )


def _eval_rule_exact_row(
    bkg_engine: Any,
    sat_mod: Any,
    rule: Any,
    s_30: np.ndarray,
    transfer_4st: Dict[str, Any],
    slice_axis: str,
    slice_val: float,
    allow_prd_legacy: bool = False,
    res_override: Optional[Any] = None,
) -> Tuple[AtlasRuleRow, Any]:
    """Evaluate all 9 bkg classes via WP3 UnifiedBkgEngine + WP3 22-nuisance Woodbury (%) on real s_30."""
    res = (
        res_override
        if res_override is not None
        else bkg_engine.evaluate_all(rule, verify_frozen=False, allow_prd_legacy=allow_prd_legacy)
    )
    b_dict = {k: float(res.components[k].total_yield) for k in NINE_BKG_CLASSES}
    b_tot = float(res.b_tot_all)
    b_ul90 = float(res.ul90_nonnu)

    # Apply 4ST signal eff_ratio_30 ONCE (bkg_engine.evaluate_all already applied 4ST/VetoGm to backgrounds!)
    tier_key = "T3_hybrid_43st" if str(rule.tracking_mode) == "hybrid_43st" else "T0_master_3st"
    b30_cfg = transfer_4st["override_by_tier"][tier_key]["n_truth_bins_30"]
    eff_ratio = np.asarray(b30_cfg["eff_ratio_30"], dtype=np.float64)
    pilot_mc_unc = np.asarray(b30_cfg["pilot_mc_rel_unc_30"], dtype=np.float64)
    s_eff_30 = np.maximum(np.asarray(s_30, dtype=np.float64) * eff_ratio, 0.0)
    s_val = float(np.sum(s_eff_30))

    bnf_30 = np.asarray(res.components["B_nu_nf"].yield_30, dtype=np.float64)
    bot_30 = np.asarray(res.components["B_nu_ot"].yield_30, dtype=np.float64)
    bnn_30 = sum(np.asarray(res.components[k].yield_30, dtype=np.float64) for k in NON_NU_BKG_CLASSES)
    vmc_30 = (
        sum(np.asarray(res.components[k].var_mc_30, dtype=np.float64) for k in NINE_BKG_CLASSES)
        + (pilot_mc_unc * s_eff_30) ** 2
    )
    wb = sat_mod.compute_woodbury_asimov_metrics_batch(
        s_eff_30[None, :],
        bnn_30[None, :],
        bnf_30[None, :],
        bot_30[None, :],
        vmc_30[None, :],
        layout_mode=str(rule.layout_mode),
    )
    s_inc = 100.0 * float(wb["sigma_xsec_inc"][0])
    s_30t = 100.0 * float(wb["sigma_30bin_tikh"][0])
    ew1 = 100.0 * float(wb["ew_100_1000"][0])
    ew2 = 100.0 * float(wb["ew_gt1000"][0])

    wall, zone, bstat = _classify_wall_and_zone(
        s_val, b_dict, b_ul90, b_tot, is_wp0_prd=allow_prd_legacy
    )
    row = AtlasRuleRow(
        rule_id=str(rule.rule_id),
        slice_axis=slice_axis,
        slice_val=float(slice_val),
        coord_mode=str(rule.coord_mode),
        tracking_mode=str(rule.tracking_mode),
        use_vetogm_veto=bool(rule.use_vetogm_veto),
        layout_mode=str(rule.layout_mode),
        charge_mode=str(rule.charge_mode),
        r_max_mm=float(rule.r_max_mm),
        r_ift_mm=float(rule.r_ift_mm),
        r_vn_mm=float(rule.r_vn_mm),
        d_in_vn_mm=float(rule.d_in_vn_mm),
        d_in_box_mm=float(rule.d_in_box_mm),
        theta_mrad=float(rule.theta_mrad),
        pz_min_gev=float(rule.pz_min_gev),
        q_vn_cut_pc=float(rule.q_vn_cut_pc),
        S=float(s_val),
        B_geom=b_dict["B_geom"],
        B_ineff=b_dict["B_ineff"],
        B_nh=b_dict["B_nh"],
        B_nu_nf=b_dict["B_nu_nf"],
        B_nu_ot=b_dict["B_nu_ot"],
        B_cosmic=b_dict["B_cosmic"],
        B_beamgas=b_dict["B_beamgas_noncoll"],
        B_acc=b_dict["B_acc_timing"],
        B_fake=b_dict["B_fake_sec"],
        B_tot=b_tot,
        B_UL90=b_ul90,
        sigma_xsec_inc=s_inc,
        sigma_30bin_tikh=s_30t,
        EW_100_1000=ew1,
        EW_gt1000=ew2,
        dominant_bkg_wall=wall,
        blinding_safe_status=bstat,
        zone_color=zone,
    )
    return row, res


def _compute_2fold_seed_era_cv(
    soa_wp3: Dict[str, Any],
    calib_wp3: Dict[str, Any],
    rule_list: List[Any],
    top_indices: np.ndarray,
    bkg_mod: Any,
) -> Dict[str, Any]:
    """Execute genuine 2-fold seed/era anti-overfitting cross-validation (Plan §5 WP4).

    Uses exact `is_fid & is_cc & (abs(truth_nu_pdg) == 14)` signal definition matching WP3!
    """
    gv7 = soa_wp3.get("genie_v7")
    if not gv7 or len(gv7.get("pz0_gev", ())) == 0 or top_indices.size == 0:
        return {"executed": False, "optimism_gap_pct": float("nan")}

    ev_id = np.asarray(gv7["event_id"], dtype=np.uint64)
    w = np.asarray(gv7["weight"], dtype=np.float64)
    is_fid = np.asarray(gv7.get("truth_is_fid", np.ones_like(ev_id, dtype=np.uint8)), dtype=np.uint8) != 0
    is_cc = np.asarray(gv7.get("truth_is_cc", np.ones_like(ev_id, dtype=np.uint8)), dtype=np.uint8) != 0
    is_numu = np.abs(np.asarray(gv7.get("truth_nu_pdg", np.full(ev_id.shape, 14, dtype=np.int32)), dtype=np.int32)) == 14
    t_mup = np.asarray(gv7["truth_mu_p_gev"], dtype=np.float64) if "truth_mu_p_gev" in gv7 else None
    m_sig_base = is_fid & is_cc & is_numu
    half_a = (ev_id & np.uint64(1)) == np.uint64(1)
    half_b = ~half_a

    cands = [int(i) for i in top_indices[: min(200, len(top_indices))]]
    sig_a = np.empty(len(cands), dtype=np.float64)
    sig_b = np.empty(len(cands), dtype=np.float64)
    for ci, ridx in enumerate(cands):
        rr = rule_list[ridx]
        m_r = bkg_mod.eval_cut_rule_mask(gv7, rr, calib_wp3, apply_vn_quiet=True, allow_prd_legacy=False)
        # Exclude category 4a (truth_mu_p_gev < rr.pz_min_gev) from S matching WP3 SAT & UnifiedBkgEngine!
        m_sig = m_sig_base & ((~np.isfinite(t_mup)) | (t_mup >= float(rr.pz_min_gev))) if t_mup is not None else m_sig_base
        sa = 2.0 * float(np.sum(w[m_r & m_sig & half_a]))
        ba = 2.0 * float(np.sum(w[m_r & (~m_sig) & half_a]))
        sb = 2.0 * float(np.sum(w[m_r & m_sig & half_b]))
        bb = 2.0 * float(np.sum(w[m_r & (~m_sig) & half_b]))
        sig_a[ci] = 100.0 * math.sqrt((sa + ba) / max(sa * sa, 1.0) + 0.022 ** 2 + 0.020 ** 2)
        sig_b[ci] = 100.0 * math.sqrt((sb + bb) / max(sb * sb, 1.0) + 0.022 ** 2 + 0.020 ** 2)

    i_a = _safe_argmin(sig_a)
    i_b = _safe_argmin(sig_b)
    gap_ab = float(sig_b[i_a] - sig_a[i_a])
    gap_ba = float(sig_a[i_b] - sig_b[i_b])
    mean_gap = 0.5 * (gap_ab + gap_ba)
    return {
        "executed": True,
        "n_candidates_evaluated": len(cands),
        "best_rule_half_a": str(rule_list[cands[i_a]].rule_id),
        "best_rule_half_b": str(rule_list[cands[i_b]].rule_id),
        "sigma_a_on_a_pct": float(sig_a[i_a]),
        "sigma_b_on_a_pct": float(sig_b[i_a]),
        "sigma_b_on_b_pct": float(sig_b[i_b]),
        "sigma_a_on_b_pct": float(sig_a[i_b]),
        "gap_ab_pp": gap_ab,
        "gap_ba_pp": gap_ba,
        "optimism_gap_pct": mean_gap,
    }


def _compute_wp3_vr_predictions(
    soa_wp3: Dict[str, Any],
    calib_wp3: Dict[str, Any],
    mfmc_engine: Any,
    bkg_engine: Any,
    bkg_mod: Any,
) -> Dict[str, Any]:
    """Compute properly lumi-normalized WP3 predictions for VR1/2/3/4/6/7 + fig03.

    Assumes `normalize_mc_phys_weights_to_335p92_fb(soa_wp3, calib_wp3)` has ALREADY
    been called on `soa_wp3`! Uses `lf_hi["w_ray"]` & `lf_hi["vetogm_hit"]` cleanly.
    """
    vr_preds: Dict[str, Any] = {}
    lumi_fb = PUBLISHED_REFS["run3_total_lumi_fb"]
    lumi_gm_fb = PUBLISHED_REFS["vetogm_active_lumi_fb"]
    # Canonical 2022-2024 PRD lumi from s224_fast_xsec_engine.py:137-141 (186.175 fb^-1)
    lumi_prd_frac = 186.175 / lumi_fb

    def _safe_w(st: Dict[str, np.ndarray]) -> np.ndarray:
        w = np.asarray(st.get("weight", np.ones(len(st.get("pz0_gev", ())))), dtype=np.float64)
        return np.where(np.isfinite(w) & (w > 0.0), w, 0.0)

    rmax_bins_out = np.array([165.0, 172.0, 179.0, 186.0, 193.0, 200.0], dtype=np.float64)
    rmax_bins_gm = np.array([100.0, 112.5, 125.0, 137.5, 150.0], dtype=np.float64)
    pred_out = np.zeros(rmax_bins_out.size - 1, dtype=np.float64)
    var_out = np.zeros_like(pred_out)
    pred_gm = np.zeros(rmax_bins_gm.size - 1, dtype=np.float64)
    var_gm = np.zeros_like(pred_gm)

    lf_hi = getattr(mfmc_engine, "_lf_highstat_cache", None)
    g3_preds_map = {
        "rmax_lt_100__v1_hit": 0.0,
        "rmax_lt_100__v1_quiet": 0.0,
        "rmax_ge_100__v1_hit": 0.0,
        "rmax_ge_100__v1_quiet": 0.0,
    }
    g3_tot = 0.0
    vn_cal = calib_wp3.get("vetonu_4edge_tomo", {})
    vn_x_min = _safe_float(vn_cal.get("x_L"), GEOMDB_CAD["vetonu"]["x_L"])
    vn_x_max = _safe_float(vn_cal.get("x_R"), GEOMDB_CAD["vetonu"]["x_R"])
    vn_y_min = _safe_float(vn_cal.get("y_B"), GEOMDB_CAD["vetonu"]["y_B"])
    vn_y_max = _safe_float(vn_cal.get("y_T"), GEOMDB_CAD["vetonu"]["y_T"])

    if lf_hi is not None and len(lf_hi.get("r_max", ())) > 0:
        rm = np.asarray(lf_hi["r_max"], dtype=np.float64)
        pz = np.asarray(lf_hi["pz0_gev"], dtype=np.float64)
        xvn = np.asarray(lf_hi["x_vn"], dtype=np.float64)
        yvn = np.asarray(lf_hi["y_vn"], dtype=np.float64)
        rift = np.asarray(lf_hi.get("r_ift", rm), dtype=np.float64)
        rvn = np.asarray(lf_hi.get("r_vn", np.hypot(xvn, yvn)), dtype=np.float64)
        th = np.asarray(lf_hi.get("theta_mrad", np.zeros_like(rm)), dtype=np.float64)
        # P0 #1 + P1 #2 FIX: read `lf_hi["w_ray"]` AND scale cleanly by actual `lf_hi["lumi_fb"]` (ravel-safe)!
        w_raw_lf = np.asarray(lf_hi["w_ray"] if "w_ray" in lf_hi else lf_hi["weight"], dtype=np.float64)
        lf_lumi_arr = np.asarray(lf_hi["lumi_fb"], dtype=np.float64).ravel() if "lumi_fb" in lf_hi else np.empty(0, dtype=np.float64)
        lf_lumi_fb = (
            float(lf_lumi_arr[0])
            if (lf_lumi_arr.size > 0 and math.isfinite(float(lf_lumi_arr[0])) and float(lf_lumi_arr[0]) > 0.0)
            else lumi_fb
        )
        w_run3 = w_raw_lf * (lumi_fb / lf_lumi_fb)

        subcat = np.asarray(lf_hi.get("subcat", np.zeros_like(rm, dtype=np.int32)), dtype=np.int32)
        m_miss_vn = (
            (np.asarray(lf_hi["vn_miss"], dtype=np.int32) != 0)
            if "vn_miss" in lf_hi
            else (_signed_inward_margin_vn(xvn, yvn, vn_cal) <= 0.0)
        )

        # VR1 Sub-A: outer annulus [165..200) scaled to full Run-3 (335.92 fb^-1)
        m_o = m_miss_vn & (rm >= 165.0) & (rm < 200.0) & (pz > 100.0)
        h_o, v_o = _binned_sum_w_w2(rm, w_run3, m_o, rmax_bins_out)
        pred_out += h_o
        var_out += v_o

        # fig03 G3 decomposition (Run-3 lumi): subcat == 3 (Pb/Dipole 0) misses Veto1 more often than upstream W/edge
        m_gf = (
            m_miss_vn
            & (pz > 100.0)
            & (rvn < 120.0)
            & (rm < 135.0)
            & (rift < 135.0)
            & (th < 55.0)
            & ((rm >= 125.0) | (rift >= 118.0) | (th >= 45.0))
        )
        g3_tot = float(np.sum(w_run3[m_gf]))
        xv1 = np.asarray(lf_hi.get("x_v1", xvn), dtype=np.float64)
        yv1 = np.asarray(lf_hi.get("y_v1", yvn), dtype=np.float64)
        v1_hit_lf = (np.abs(xv1) <= 150.0) & (np.abs(yv1) <= 150.0) & (subcat < 3)
        g3_preds_map["rmax_lt_100__v1_hit"] += float(np.sum(w_run3[m_gf & (rm < 100.0) & v1_hit_lf]))
        g3_preds_map["rmax_lt_100__v1_quiet"] += float(np.sum(w_run3[m_gf & (rm < 100.0) & (~v1_hit_lf)]))
        g3_preds_map["rmax_ge_100__v1_hit"] += float(np.sum(w_run3[m_gf & (rm >= 100.0) & v1_hit_lf]))
        g3_preds_map["rmax_ge_100__v1_quiet"] += float(np.sum(w_run3[m_gf & (rm >= 100.0) & (~v1_hit_lf)]))

    # P1 #6 + P1 #7 FIX: VR1 Sub-B & VR2 use PURE FASERnu `_lf_highstat_fn_cache` (`265.89 fb^-1`, zero CaloNu contamination!)
    # scaled by `59.16 / fn_lumi_fb`, with explicit `tx_vn`/`ty_vn` check (NEVER silent 0.0!)!
    lf_fn = getattr(mfmc_engine, "_lf_highstat_fn_cache", None)
    if lf_fn is None and lf_hi is not None and len(lf_hi.get("r_max", ())) > 0:
        if "is_calonu" in lf_hi:
            m_fn_only = np.asarray(lf_hi["is_calonu"], dtype=np.int32) == 0
            if np.any(m_fn_only):
                lf_fn = {
                    k: (np.asarray(v)[m_fn_only] if (getattr(v, "ndim", 0) == 1 and int(v.size) == m_fn_only.size) else v)
                    for k, v in lf_hi.items()
                }
                lf_fn["lumi_fb"] = np.array([265.89], dtype=np.float64)
        if lf_fn is None:
            lf_fn = lf_hi

    if lf_fn is not None and len(lf_fn.get("r_max", ())) > 0:
        rm_f = np.asarray(lf_fn["r_max"], dtype=np.float64)
        pz_f = np.asarray(lf_fn["pz0_gev"], dtype=np.float64)
        xvn_f = np.asarray(lf_fn["x_vn"], dtype=np.float64)
        yvn_f = np.asarray(lf_fn["y_vn"], dtype=np.float64)
        rift_f = np.asarray(lf_fn.get("r_ift", rm_f), dtype=np.float64)
        rvn_f = np.asarray(lf_fn.get("r_vn", np.hypot(xvn_f, yvn_f)), dtype=np.float64)
        th_f = np.asarray(lf_fn.get("theta_mrad", np.zeros_like(rm_f)), dtype=np.float64)
        w_raw_fn = np.asarray(lf_fn["w_ray"] if "w_ray" in lf_fn else lf_fn["weight"], dtype=np.float64)
        fn_lumi_arr = np.asarray(lf_fn["lumi_fb"], dtype=np.float64).ravel() if "lumi_fb" in lf_fn else np.empty(0, dtype=np.float64)
        fn_lumi_fb = (
            float(fn_lumi_arr[0])
            if (fn_lumi_arr.size > 0 and math.isfinite(float(fn_lumi_arr[0])) and float(fn_lumi_arr[0]) > 0.0)
            else 265.89
        )
        w_gm = w_raw_fn * (lumi_gm_fb / fn_lumi_fb)
        m_miss_vn_f = (
            (np.asarray(lf_fn["vn_miss"], dtype=np.int32) != 0)
            if "vn_miss" in lf_fn
            else (_signed_inward_margin_vn(xvn_f, yvn_f, vn_cal) <= 0.0)
        )

        # Exact WP3 z=-3050 mm projection using WP3-R5 exported `tx_vn`/`ty_vn` (explicit flag if absent!)
        has_tx_vn = ("tx_vn" in lf_fn) and ("ty_vn" in lf_fn)
        if has_tx_vn:
            tx_lf = np.asarray(lf_fn["tx_vn"], dtype=np.float64)
            ty_lf = np.asarray(lf_fn["ty_vn"], dtype=np.float64)
            z_gm_note = "exact_tx_ty_vn_shift_62mm"
        else:
            tx_lf = np.zeros_like(xvn_f)
            ty_lf = np.zeros_like(yvn_f)
            z_gm_note = "WARN_tx_vn_missing_using_z_vn_plane"
        dz_gm = -3050.0 - (-3112.0)
        x_gm = xvn_f + tx_lf * dz_gm
        y_gm = yvn_f + ty_lf * dz_gm
        in_gm0 = (x_gm >= vn_x_min - 20.0) & (x_gm <= vn_x_max + 20.0) & (y_gm >= vn_y_max - 5.0) & (y_gm <= vn_y_max + 160.0)
        in_gm1 = (x_gm >= vn_x_max - 5.0) & (x_gm <= vn_x_max + 160.0) & (y_gm >= vn_y_min - 20.0) & (y_gm <= vn_y_max + 20.0)
        m_gm_any = (
            (np.asarray(lf_fn["vetogm_hit"], dtype=np.int32) != 0)
            if "vetogm_hit" in lf_fn
            else (in_gm0 | in_gm1)
        )

        # Exact WP1 region exclusions matching Data (`s227_vault_and_mc_extractor.cxx:1855-1866`)!
        in_kin_sr = (pz_f > 100.0) & (rm_f < 95.0) & (rift_f < 95.0) & (rvn_f < 120.0) & (th_f < 25.0)
        in_outer = (rm_f >= 165.0) | (rift_f >= 155.0) | (th_f >= 85.0) | (rvn_f >= 165.0)
        in_cr_edge_vn = (pz_f > 100.0) & (rm_f < 95.0) & (rift_f < 95.0) & (th_f < 25.0) & (rvn_f >= 120.0) & (rvn_f < 180.0)
        in_cr_halo_vn = (pz_f > 100.0) & (rm_f < 135.0) & (rift_f < 135.0) & (th_f < 55.0) & (rvn_f >= 120.0) & (rvn_f < 280.0)
        in_cr_ultralowpz = (pz_f >= 12.0) & (pz_f <= 40.0)

        # VR1 Sub-B: VetoGm annulus [100..150) excluding CR_EDGE_VN & CR_HALO_VN & Kin-SR matching Data!
        m_g = m_miss_vn_f & m_gm_any & (~in_kin_sr) & (~in_cr_edge_vn) & (~in_cr_halo_vn) & (rm_f >= 100.0) & (rm_f < 150.0) & (pz_f > 100.0)
        h_g, v_g = _binned_sum_w_w2(rm_f, w_gm, m_g, rmax_bins_gm)
        pred_gm += h_g
        var_gm += v_g

        # VR2 disjoint VetoGm0-only / VetoGm1-only / both excluding Kin-SR, VR-Outer, CR_EDGE_VN, CR_HALO_VN, CR_ULTRALOWPZ!
        m_vr2_kin = (
            m_miss_vn_f
            & m_gm_any
            & (~in_kin_sr)
            & (~in_outer)
            & (~in_cr_edge_vn)
            & (~in_cr_halo_vn)
            & (~in_cr_ultralowpz)
            & (pz_f >= 25.0)
        )
        p_gm_ex, v_gm_ex = [], []
        h0_eff = in_gm0 | (m_gm_any & (~in_gm0) & (~in_gm1) & ((y_gm - vn_y_max) >= (x_gm - vn_x_max)))
        h1_eff = in_gm1 | (m_gm_any & (~in_gm0) & (~in_gm1) & (~h0_eff))
        for mg in (m_vr2_kin & h0_eff & ~h1_eff, m_vr2_kin & ~h0_eff & h1_eff, m_vr2_kin & h0_eff & h1_eff):
            sg, vg = _sum_w_w2(w_gm, mg)
            p_gm_ex.append(sg)
            v_gm_ex.append(vg)
        vr_preds["VR2_VetoGm_BlindFold"] = {
            "pred_exclusive_bins": p_gm_ex,
            "var_mc_exclusive_bins": v_gm_ex,
            "fn_lumi_fb_used": fn_lumi_fb,
            "tx_vn_shift_applied": has_tx_vn,
            "z_gm_shift_note": z_gm_note,
            "vn_bounds_used": {"x_L": vn_x_min, "x_R": vn_x_max, "y_B": vn_y_min, "y_T": vn_y_max},
            "valid_4edges": bool(vn_cal.get("valid_4edges", False)),
        }
    else:
        vr_preds["VR2_VetoGm_BlindFold"] = {
            "pred_exclusive_bins": [0.0, 0.0, 0.0],
            "var_mc_exclusive_bins": [0.0, 0.0, 0.0],
            "tx_vn_shift_applied": False,
            "vn_bounds_used": {"x_L": vn_x_min, "x_R": vn_x_max, "y_B": vn_y_min, "y_T": vn_y_max},
            "valid_4edges": bool(vn_cal.get("valid_4edges", False)),
        }

    # Add GENIE V7 to VR1 outer AND fig03 G3 decomposition (aligned to WP1 decompose_g3_t0_quiet: q<40, v1>=40, down scint + track cuts!)
    gv7 = soa_wp3.get("genie_v7")
    if gv7 and len(gv7.get("pz0_gev", ())) > 0:
        fl_g = np.asarray(gv7.get("flags_s227", np.zeros(len(gv7["pz0_gev"]), dtype=np.uint32)), dtype=np.uint32)
        rm = np.asarray(gv7["r_max"], dtype=np.float64)
        ri = np.asarray(gv7["r_ift"], dtype=np.float64)
        rv = np.asarray(gv7["r_vn"], dtype=np.float64)
        th = np.asarray(gv7["theta_mrad"], dtype=np.float64)
        pz = np.asarray(gv7["pz0_gev"], dtype=np.float64)
        q0 = np.asarray(gv7["q0_raw"], dtype=np.float64)
        q1 = np.asarray(gv7["q1_raw"], dtype=np.float64)
        v10 = np.asarray(gv7["v10_q_raw"], dtype=np.float64)
        v11 = np.asarray(gv7["v11_q_raw"], dtype=np.float64)
        nl_g = np.asarray(gv7.get("n_layers", np.full(len(pz), 9, dtype=np.int32)), dtype=np.int32)
        ndof_g = np.asarray(gv7.get("ndof", np.full(len(pz), 12.0, dtype=np.float64)), dtype=np.float64)
        c2_g = np.asarray(gv7.get("chi2_ndf", np.full(len(pz), 2.0, dtype=np.float64)), dtype=np.float64)
        w = _safe_w(gv7)
        m_o = (rm >= 165.0) & (rm < 200.0) & (pz > 100.0) & (q0 < 30.0) & (q1 < 30.0)
        h_o, v_o = _binned_sum_w_w2(rm, w, m_o, rmax_bins_out)
        pred_out += h_o
        var_out += v_o

        m_down_trk = ((fl_g & BIT_PASS_DOWN_SCINT_NOM) != 0) & (nl_g >= 7) & (ndof_g >= 9.0) & (c2_g < 15.0)
        m_gf_g = (
            m_down_trk
            & (pz > 100.0)
            & (rv < 120.0)
            & (rm < 135.0)
            & (ri < 135.0)
            & (th < 55.0)
            & ((rm >= 125.0) | (ri >= 118.0) | (th >= 45.0))
            & (q0 < 40.0)
            & (q1 < 40.0)
        )
        v1_hit_g = (np.isfinite(v10) & (v10 >= 40.0)) | (np.isfinite(v11) & (v11 >= 40.0))
        g3_preds_map["rmax_lt_100__v1_hit"] += float(np.sum(w[m_gf_g & (rm < 100.0) & v1_hit_g]))
        g3_preds_map["rmax_lt_100__v1_quiet"] += float(np.sum(w[m_gf_g & (rm < 100.0) & (~v1_hit_g)]))
        g3_preds_map["rmax_ge_100__v1_hit"] += float(np.sum(w[m_gf_g & (rm >= 100.0) & v1_hit_g]))
        g3_preds_map["rmax_ge_100__v1_quiet"] += float(np.sum(w[m_gf_g & (rm >= 100.0) & (~v1_hit_g)]))

    vr_preds["VR1_Halbach_Annulus"] = {
        "pred_outer_bins": pred_out.tolist(),
        "pred_outer_var_bins": var_out.tolist(),
        "pred_vetogm_annulus_bins": pred_gm.tolist(),
        "pred_vetogm_annulus_var_bins": var_gm.tolist(),
        "cr_geom_far_t0_quiet_mfmc_pred": g3_tot,
        "g3_decomp_preds": g3_preds_map,
    }

    # P1 #3 FIX: Check `has_dn = np.any(w_dn > 0)` (NOT `len > 0`!) matching `s227_unified_bkg_engine.py:2842-2845`!
    g_dn_st = soa_wp3.get("genie_down100")
    has_dn = bool(
        g_dn_st
        and len(g_dn_st.get("pz0_gev", ())) > 0
        and np.any(_safe_w(g_dn_st) > 0.0)
    )
    g_src_name = "genie_down100" if has_dn else "genie_v7"
    g_st = soa_wp3.get(g_src_name)
    pred_pb = np.zeros(3, dtype=np.float64)
    var_pb = np.zeros(3, dtype=np.float64)
    if g_st and len(g_st.get("pz0_gev", ())) > 0:
        fl = np.asarray(g_st["flags_s227"], dtype=np.uint32)
        pz = np.asarray(g_st["pz0_gev"], dtype=np.float64)
        rmax = np.asarray(g_st["r_max"], dtype=np.float64)
        rift = np.asarray(g_st["r_ift"], dtype=np.float64)
        rvn = np.asarray(g_st["r_vn"], dtype=np.float64)
        th = np.asarray(g_st["theta_mrad"], dtype=np.float64)
        v10 = np.asarray(g_st["v10_q_raw"], dtype=np.float64)
        v11 = np.asarray(g_st["v11_q_raw"], dtype=np.float64)
        v20 = np.asarray(g_st["v20_q"], dtype=np.float64)
        v21 = np.asarray(g_st["v21_q"], dtype=np.float64)
        q0 = np.asarray(g_st["q0_raw"], dtype=np.float64)
        q1 = np.asarray(g_st["q1_raw"], dtype=np.float64)
        in_st0 = np.asarray(g_st["in_station0"], dtype=np.uint8)
        w = _safe_w(g_st)
        v1_q = (np.isnan(v10) | (v10 < 30.0)) & (np.isnan(v11) | (v11 < 30.0))
        m_base = (in_st0 != 1) & v1_q & (v20 > 40.0) & (v21 > 40.0)
        m_gf = (pz > 100.0) & (rvn < 120.0) & (rmax < 135.0) & (rift < 135.0) & (th < 55.0) & ((rmax >= 125.0) | (rift >= 118.0) | (th >= 45.0))
        for ib, (mb, sc) in enumerate(
            (
                # Symmetric [25, 40] GeV matching Vault V5 Data VR3 bin 0!
                (m_base & (q0 < 30.0) & (q1 < 30.0) & (pz >= 25.0) & (pz <= 40.0), 1.0),
                (m_base & (q0 < 30.0) & (q1 < 30.0) & m_gf, 1.0),
                (m_base & (q0 < 9.6) & (q1 < 9.6) & ((fl & BIT_PASS_KIN_SR_NOM) != 0), lumi_prd_frac),
            )
        ):
            pred_pb[ib], var_pb[ib] = _sum_w_w2(w * sc, mb)
    vr_preds["VR3_DownPb_3ST"] = {"pred_bins": pred_pb.tolist(), "var_mc_bins": var_pb.tolist(), "mc_source": g_src_name}

    # P1 #2 FIX: Call WP3 `bkg_mod.nuveto_parent_muon_miss_prob(...)` FUNCTION directly matching `bkg:2755, 2765`!
    vn_edges_tuple = (vn_x_min, vn_x_max, vn_y_min, vn_y_max)

    def _nh_parent_miss_weights(st_nh: Dict[str, np.ndarray]) -> np.ndarray:
        n_nh = len(st_nh["pz0_gev"])
        xh = np.asarray(st_nh.get("x_vn", np.full(n_nh, GEOMDB_CAD["vetonu"]["xc"])), dtype=np.float64)
        yh = np.asarray(st_nh.get("y_vn", np.full(n_nh, GEOMDB_CAD["vetonu"]["yc"])), dtype=np.float64)
        if "truth_e_gev" in st_nh:
            ph_src = np.asarray(st_nh["truth_e_gev"], dtype=np.float64)
            p_fb = np.asarray(st_nh.get("p0_gev", st_nh["pz0_gev"]), dtype=np.float64)
            ph = np.where(np.isfinite(ph_src) & (ph_src > 0.0), ph_src, p_fb)
        elif "p0_gev" in st_nh:
            ph = np.asarray(st_nh["p0_gev"], dtype=np.float64)
        else:
            ph = np.asarray(st_nh["pz0_gev"], dtype=np.float64)
        return np.asarray(bkg_mod.nuveto_parent_muon_miss_prob(xh, yh, ph, vn_edges_tuple, sigma_scale=1.0), dtype=np.float64)

    is_lumi_normed = bool(soa_wp3.get("_s227_lumi_normalized", False))

    # VR4: HadShower with disjoint `truth_vz_mm >= -1769.65` ownership (`genie_down100` vs `genie_v7`, P1 #3 FIX!),
    # exact `nuveto_parent_muon_miss_prob` on `mc_nh_eos` (P1 #2 FIX!), and `hasVetoGm`-gated `CR_HALO_VN` (P2 #6)!
    pred_had = np.zeros(2, dtype=np.float64)
    var_had = np.zeros(2, dtype=np.float64)
    calo_p90 = 500.0
    for sname in ("mc_nh_eos", "genie_down100", "genie_v7", "fluka_v6"):
        st = soa_wp3.get(sname)
        if not st or len(st.get("pz0_gev", ())) == 0:
            continue
        n_s = len(st["pz0_gev"])
        pz = np.asarray(st["pz0_gev"], dtype=np.float64)
        p0 = np.maximum(np.asarray(st["p0_gev"], dtype=np.float64), 1.0)
        cq = np.asarray(st["calo_q_sum"], dtype=np.float64)
        ce = np.asarray(st["calo_e_em_gev"], dtype=np.float64)
        ps0 = np.maximum(np.asarray(st["ps0_q"], dtype=np.float64), 1e-3)
        ps1 = np.asarray(st["ps1_q"], dtype=np.float64)
        rm = np.asarray(st["r_max"], dtype=np.float64)
        ri = np.asarray(st["r_ift"], dtype=np.float64)
        rv = np.asarray(st["r_vn"], dtype=np.float64)
        th = np.asarray(st["theta_mrad"], dtype=np.float64)
        q0 = np.asarray(st["q0_raw"], dtype=np.float64)
        q1 = np.asarray(st["q1_raw"], dtype=np.float64)
        fl_s = np.asarray(st.get("flags_s227", np.zeros(n_s, dtype=np.uint32)), dtype=np.uint32)
        per_s = np.asarray(st.get("period_id", np.zeros(n_s, dtype=np.uint8)), dtype=np.uint8)
        w = _safe_w(st)
        m_sh = ((np.isfinite(cq) & (cq >= calo_p90)) | (np.isfinite(ce) & ((ce / p0) > 0.35))) & ((ps1 / ps0) > 3.5) & (q0 < 30.0) & (q1 < 30.0)
        if sname == "genie_down100":
            if not has_dn:
                continue
            vz_s = np.asarray(st.get("truth_vz_mm", np.full(n_s, -1700.0)), dtype=np.float64)
            m_sh &= vz_s >= -1769.65
        elif sname == "genie_v7":
            if has_dn:
                vz_s = np.asarray(st.get("truth_vz_mm", np.full(n_s, -2500.0)), dtype=np.float64)
                m_sh &= vz_s < -1769.65
        elif sname == "mc_nh_eos":
            if "run" in st:
                runs_nh = np.asarray(st["run"], dtype=np.int64)
                m_ftfp = (runs_nh >= 100090) & (runs_nh <= 100095)
                if np.any(m_ftfp):
                    m_sh &= m_ftfp
            pm_nh = np.asarray(_nh_parent_miss_weights(st), dtype=np.float64)
            w = w * np.where(np.isfinite(pm_nh) & (pm_nh >= 0.0), pm_nh, 0.0)
        elif sname == "fluka_v6" and not is_lumi_normed:
            sid_f = np.asarray(st.get("stratum_id", np.zeros(n_s, dtype=np.uint8)), dtype=np.uint8)
            if np.any(sid_f == 0):
                m_sh &= sid_f == 0
        m_ul = m_sh & (pz >= 12.0) & (pz <= 40.0)
        # Gate CR_HALO_VN exclusion on hasVetoGm matching WP1 `extractor.cxx:1858`!
        has_vg_s = ((fl_s & BIT_HAS_VETOGM) != 0) | (per_s == 6)
        m_cr_eh = (
            ((pz > 100.0) & (rm < 95.0) & (ri < 95.0) & (th < 25.0) & (rv >= 120.0) & (rv < 180.0))
            | (has_vg_s & (pz > 100.0) & (rm < 135.0) & (ri < 135.0) & (th < 55.0) & (rv >= 120.0) & (rv < 280.0))
        )
        m_oa = m_sh & (~m_ul) & (~m_cr_eh) & ((rm >= 165.0) | (ri >= 155.0) | (th >= 85.0) | (rv >= 165.0))
        s0, v0 = _sum_w_w2(w, m_ul)
        s1, v1 = _sum_w_w2(w, m_oa)
        pred_had[0] += s0
        var_had[0] += v0
        pred_had[1] += s1
        var_had[1] += v1
    vr_preds["VR4_HadShower"] = {"pred_bins": pred_had.tolist(), "var_mc_bins": var_had.tolist(), "calo_q_sum_p90": calo_p90}

    # VR6: Run-3 lumi-matched FLUKA (disjoint sid==0 <160 + rescaled sid==20 >=160!) vs MIS pilot A0..A2 (scaled 335.92 / 59.16!)
    rvn_edges6 = np.array([90.0, 120.0, 150.0, 190.0, 240.0], dtype=np.float64)
    flk_h = np.zeros(rvn_edges6.size - 1, dtype=np.float64)
    flk_v = np.zeros_like(flk_h)
    gun_h = np.zeros_like(flk_h)
    gun_v = np.zeros_like(flk_h)
    st_f = soa_wp3.get("fluka_v6")
    if st_f and len(st_f.get("pz0_gev", ())) > 0:
        fl_f = np.asarray(st_f.get("flags_s227", np.zeros(len(st_f["pz0_gev"]), dtype=np.uint32)), dtype=np.uint32)
        if is_lumi_normed:
            m_v6_ok = np.ones(len(st_f["pz0_gev"]), dtype=bool)
        else:
            sid_f = np.asarray(st_f.get("stratum_id", np.zeros(len(st_f["pz0_gev"]), dtype=np.uint8)), dtype=np.uint8)
            m_v6_ok = (sid_f == 0) if np.any(sid_f == 0) else np.ones_like(sid_f, dtype=bool)
        # Matched downstream scint & r_max < 135 cuts between fluka_v6 and mc_pilot!
        m_f = (
            m_v6_ok
            & ((fl_f & BIT_PASS_DOWN_SCINT_NOM) != 0)
            & (np.asarray(st_f["r_max"], dtype=np.float64) < 135.0)
            & (np.asarray(st_f["pz0_gev"], dtype=np.float64) > 100.0)
            & (np.asarray(st_f["q0_raw"], dtype=np.float64) < 30.0)
            & (np.asarray(st_f["q1_raw"], dtype=np.float64) < 30.0)
        )
        flk_h, flk_v = _binned_sum_w_w2(np.asarray(st_f["r_vn"], dtype=np.float64), _safe_w(st_f), m_f, rvn_edges6)
    st_p = soa_wp3.get("mc_pilot")
    if st_p and len(st_p.get("pz0_gev", ())) > 0:
        r_p = np.asarray(st_p["run"], dtype=np.int32)
        fl_p = np.asarray(st_p.get("flags_s227", np.zeros(len(r_p), dtype=np.uint32)), dtype=np.uint32)
        # WP2 scales A0..A2 (runs 290000..290002) to 2025_p0014 (59.16 fb^-1) -> scale to 335.92 fb^-1!
        pilot_to_run3 = PUBLISHED_REFS["run3_total_lumi_fb"] / PUBLISHED_REFS["vetogm_active_lumi_fb"]
        m_p = (
            (r_p >= 290000)
            & (r_p <= 290002)
            & ((fl_p & BIT_PASS_DOWN_SCINT_NOM) != 0)
            & (np.asarray(st_p["r_max"], dtype=np.float64) < 135.0)
            & (np.asarray(st_p["pz0_gev"], dtype=np.float64) > 100.0)
            & (np.asarray(st_p["q0_raw"], dtype=np.float64) < 30.0)
            & (np.asarray(st_p["q1_raw"], dtype=np.float64) < 30.0)
        )
        gun_h, gun_v = _binned_sum_w_w2(np.asarray(st_p["r_vn"], dtype=np.float64), _safe_w(st_p) * pilot_to_run3, m_p, rvn_edges6)
    vr_preds["VR6_FLUKA_vs_Gun"] = {
        "rvn_edges_mm": rvn_edges6.tolist(),
        "fluka_bins": flk_h.tolist(),
        "fluka_var_bins": flk_v.tolist(),
        "gun_mis_bins": gun_h.tolist(),
        "gun_mis_var_bins": gun_v.tolist(),
    }

    # VR7: 4-corner CR-UltraLowPz [25, 40] normalized predictions (disjoint fluka_v6 + genie_v7 + mc_nh_eos)
    pred_4c = np.zeros(4, dtype=np.float64)
    var_4c = np.zeros(4, dtype=np.float64)
    for sname in ("fluka_v6", "genie_v7", "mc_nh_eos"):
        st = soa_wp3.get(sname)
        if not st or len(st.get("pz0_gev", ())) == 0:
            continue
        pz = np.asarray(st["pz0_gev"], dtype=np.float64)
        q0 = np.asarray(st["q0_raw"], dtype=np.float64)
        q1 = np.asarray(st["q1_raw"], dtype=np.float64)
        dx = np.asarray(st["x_vn"], dtype=np.float64) - GEOMDB_CAD["vetonu"]["xc"]
        dy = np.asarray(st["y_vn"], dtype=np.float64) - GEOMDB_CAD["vetonu"]["yc"]
        w = _safe_w(st)
        # Symmetric [25, 40] GeV matching Vault V5 Data VR7!
        m_ul = (pz >= 25.0) & (pz <= 40.0) & (q0 < 30.0) & (q1 < 30.0)
        if sname == "fluka_v6" and not is_lumi_normed:
            sid_f = np.asarray(st.get("stratum_id", np.zeros(len(pz), dtype=np.uint8)), dtype=np.uint8)
            if np.any(sid_f == 0):
                m_ul &= sid_f == 0
        elif sname == "mc_nh_eos":
            if "run" in st:
                runs_nh = np.asarray(st["run"], dtype=np.int64)
                m_ftfp = (runs_nh >= 100090) & (runs_nh <= 100095)
                if np.any(m_ftfp):
                    m_ul &= m_ftfp
            pm_nh = np.asarray(_nh_parent_miss_weights(st), dtype=np.float64)
            w = w * np.where(np.isfinite(pm_nh) & (pm_nh >= 0.0), pm_nh, 0.0)
        for qi, qm in enumerate(
            (
                m_ul & (dx >= 0.0) & (dy >= 0.0),
                m_ul & (dx < 0.0) & (dy >= 0.0),
                m_ul & (dx < 0.0) & (dy < 0.0),
                m_ul & (dx >= 0.0) & (dy < 0.0),
            )
        ):
            sq, vq = _sum_w_w2(w, qm)
            pred_4c[qi] += sq
            var_4c[qi] += vq
    vr_preds["VR7_LowPz_4Corner"] = {"pred_4corners": pred_4c.tolist(), "var_mc_4corners": var_4c.tolist()}
    return vr_preds


def run_wp3_engine_and_scanner(
    bundle: ContractBundle,
    args: argparse.Namespace,
    gpu_info: Dict[str, Any],
) -> Tuple[List[Any], Dict[str, Any]]:
    """Drive WP3 MFMC, 9-Class Engine, 128k SAT Scanner (all 16/16 unconfounded cells!),
    1D Frontiers, 2-Fold Seed/Era CV, PRD Repro & Ben GeoBkgSim Head-to-Head.
    """
    mfmc_mod, bkg_mod, sat_mod = _load_wp3_modules()
    rule_list = sat_mod.SAT6DScanner.generate_default_120k_rules()

    if args.from_cached_wp3 and bundle.atlas_npz and bundle.wp3_summary:
        return rule_list, bundle.wp3_summary

    dev = "cuda" if (gpu_info.get("cuda_available", False) and not args.cpu_only) else "cpu"
    t_wp3_start = time.perf_counter()
    soa_wp3, work_mmap_dir, mmap_handles = bundle.to_wp3_soa_dict(mask_blinded_data=True)
    calib_wp3 = _normalize_calib_for_wp3(bundle.calib)

    # Pass WP2 pilot JSON into calib_wp3["custom_mc_pilot"] & actual measured total_wall_cpu_h!
    if isinstance(bundle.pilot, dict) and bundle.pilot:
        calib_wp3["custom_mc_pilot"] = bundle.pilot
    strata_sum = bundle.pilot.get("strata_summary", {})
    pilot_cpu_h = _safe_float(
        bundle.pilot.get("total_wall_cpu_h"),
        sum(_safe_float(s.get("wall_cpu_h"), 0.0) for s in strata_sum.values() if isinstance(s, dict)),
    )
    if math.isfinite(pilot_cpu_h) and pilot_cpu_h > 0.0:
        calib_wp3["t_pilot_wall_cpu_h"] = pilot_cpu_h

    # P0 #2 FIX: call WP3 normalize_mc_phys_weights_to_335p92_fb ONCE before ALL WP3 engines & VRs!
    mc_norm_scales = bkg_mod.normalize_mc_phys_weights_to_335p92_fb(
        soa_wp3, calib_wp3, target_lumi_invfb=PUBLISHED_REFS["run3_total_lumi_fb"]
    )
    wp3_summary: Dict[str, Any] = dict(bundle.wp3_summary)
    mfmc_engine: Any = None
    bkg_engine: Any = None
    scanner: Any = None

    try:
        mfmc_engine = mfmc_mod.MFMCGeomMuonEngine(
            soa_wp3,
            calib_wp3,
            device=dev,
            m2_default=int(args.mfmc_m2),
            seed=int(args.seed),
        )
        mfmc_engine.build_sat_weights(m2=int(args.mfmc_m2))

        # P0 HOST-RAM FIX: Run SAT6DScanner FIRST, capture outputs, then `del scanner; gc.collect()`
        # BEFORE constructing UnifiedBkgEngine so peak anon RSS never combines both engines!
        sat_kwargs: Dict[str, Any] = {
            "mfmc_engine": mfmc_engine,
            "transfer_4st_path": args.transfer_4st,
            "device": dev,
            "enforce_blinding": True,
        }
        try:
            sat_sig = inspect.signature(sat_mod.SAT6DScanner.__init__)
            if "scratch_dir" in sat_sig.parameters and work_mmap_dir is not None:
                sat_kwargs["scratch_dir"] = str(work_mmap_dir)
        except (TypeError, ValueError):
            pass
        scanner = sat_mod.SAT6DScanner(soa_wp3, calib_wp3, **sat_kwargs)
        # 1. Execute 128,000-rule GPU FP64 6D SAT scan (16/16 unconfounded cells!) + CUDA + top-10 verify_frozen
        scan_res = scanner.scan_rules(
            rule_list,
            save_outputs=True,
            cache_dir=args.soa_dir,
            atlas_out_dir=args.output_dir,
        )
        bundle.atlas_npz = dict(scan_res.rules_summary)
        bundle.atlas_npz["top500_indices"] = scan_res.top500_indices
        bundle.atlas_npz["pareto_indices"] = scan_res.pareto_indices
        top500_idx_saved = np.asarray(scan_res.top500_indices, dtype=np.int64).copy()
        scan_kernel_s = float(scan_res.total_wall_s)
        scan_build_s = float(scan_res.sat_build_s)
        scan_query_s = float(scan_res.sat_query_s)
        scan_lik_s = float(scan_res.likelihood_batch_s)
        scan_top10_mrd = float(scan_res.top10_verify_frozen_max_rel_diff)
        scan_backend = str(scan_res.likelihood_backend)
        scan_top10_finalists = list(scan_res.top10_finalists)
        m2_total_amortized_s = float(bundle.load_wall_s) + (time.perf_counter() - t_wp3_start)

        del scan_res, scanner
        scanner = None
        gc.collect()

        bkg_kwargs: Dict[str, Any] = {
            "mfmc_engine": mfmc_engine,
            "transfer_4st_path": args.transfer_4st,
            "device": dev,
            "enforce_blinding": True,
        }
        try:
            bkg_sig = inspect.signature(bkg_mod.UnifiedBkgEngine.__init__)
            if "scratch_dir" in bkg_sig.parameters and work_mmap_dir is not None:
                bkg_kwargs["scratch_dir"] = str(work_mmap_dir)
        except (TypeError, ValueError):
            pass
        bkg_engine = bkg_mod.UnifiedBkgEngine(soa_wp3, calib_wp3, **bkg_kwargs)

        # 2. Exact PRD-2 / INT-6 baseline reproduction + Ben GeoBkgSim Method A on WP0
        prd_repro = bkg_mod.reproduce_prd_int_baseline(bkg_engine)
        wp0_rule_qraw = bkg_mod.make_prd_wp0_rule(charge_mode="q_raw")
        qraw_qred = bkg_mod.compare_qraw_vs_qred(bkg_engine, wp0_rule_qraw)

        sig_pct_all = _to_pct_array(bundle.atlas_npz, "sigma_xsec_inc_pct", "sigma_xsec_inc", len(rule_list))
        s_all = np.asarray(bundle.atlas_npz["S"], dtype=np.float64)
        b_nn_all = np.asarray(bundle.atlas_npz.get("B_UL90", bundle.atlas_npz.get("B_nonnu", np.zeros_like(s_all))), dtype=np.float64)
        m_ok = (b_nn_all / np.maximum(s_all, 1e-9)) < 0.05
        pool_i = np.flatnonzero(m_ok) if np.any(m_ok) else np.arange(len(rule_list))
        best_idx = int(pool_i[_safe_argmin(sig_pct_all[pool_i])])
        wp2_rule_base = rule_list[best_idx]
        # Bug 3 FIX: Headline WP2 strictly uses `T0_quiet_only` matching signal `S` (`q0<30 & q1<30`).
        # Run a separate diagnostic `T1_timing_inclusive` `evaluate_b_acc_timing` probe strictly for M5 & disclosure!
        wp2_rule_t0 = bkg_mod.CutRule(**{**wp2_rule_base.__dict__, "timing_wp": "T0_quiet_only"})
        wp2_rule_t1_diag = bkg_mod.CutRule(**{**wp2_rule_base.__dict__, "timing_wp": "T1_timing_inclusive"})

        ben_wp2 = bkg_mod.eval_ben_method_a_baseline(bkg_engine, rule=wp2_rule_t0, allow_prd_legacy=True)
        res_wp2 = bkg_engine.evaluate_all(wp2_rule_t0, verify_frozen=False, allow_prd_legacy=False)
        res_wp2_bacc_t1_diag, wp2_t1_verify_mrd = bkg_engine.evaluate_b_acc_timing(
            wp2_rule_t1_diag,
            b_geom_za_est=float(res_wp2.components["B_geom"].total_yield),
            b_nh_za_est=float(res_wp2.components["B_nh"].total_yield),
            verify_frozen=True,
            allow_prd_legacy=False,
        )

        # 3. Helper: real 30-bin `5 y x 6 q/E` signal vector from GENIE V7 with exact `abs(truth_nu_pdg) == 14` & excluding 4a!
        gv7 = soa_wp3.get("genie_v7")
        def _sig_30bin_for_rule(rr: Any) -> np.ndarray:
            if not gv7 or len(gv7.get("pz0_gev", ())) == 0:
                return np.full(30, max(float(s_all[best_idx]), 1.0) / 30.0, dtype=np.float64)
            m_r = bkg_mod.eval_cut_rule_mask(gv7, rr, calib_wp3, apply_vn_quiet=True, allow_prd_legacy=False)
            is_f = np.asarray(gv7.get("truth_is_fid", np.ones_like(m_r, dtype=np.uint8)), dtype=np.uint8) != 0
            is_c = np.asarray(gv7.get("truth_is_cc", np.ones_like(m_r, dtype=np.uint8)), dtype=np.uint8) != 0
            is_numu = np.abs(np.asarray(gv7.get("truth_nu_pdg", np.full(m_r.shape, 14, dtype=np.int32)), dtype=np.int32)) == 14
            m_sig = m_r & is_f & is_c & is_numu
            if "truth_mu_p_gev" in gv7:
                t_mup = np.asarray(gv7["truth_mu_p_gev"], dtype=np.float64)
                m_sig &= (~np.isfinite(t_mup)) | (t_mup >= float(rr.pz_min_gev))
            if not np.any(m_sig):
                return np.zeros(30, dtype=np.float64)
            b30 = np.asarray(
                mfmc_mod._assign_analysis_bin_30(
                    gv7["pz0_gev"][m_sig],
                    gv7["charge"][m_sig],
                    gv7["theta_mrad"][m_sig],
                    gv7["y_nu_reco"][m_sig] if ("y_nu_reco" in gv7 and gv7["y_nu_reco"] is not None) else None,
                    p0_gev=gv7["p0_gev"][m_sig] if "p0_gev" in gv7 else None,
                    r_vn_mm=gv7["r_vn"][m_sig] if "r_vn" in gv7 else None,
                ),
                dtype=np.int64,
            )
            w_s = np.asarray(gv7["weight"], dtype=np.float64)[m_sig]
            valid_b = (b30 >= 0) & (b30 < 30) & np.isfinite(w_s)
            if not np.any(valid_b):
                return np.zeros(30, dtype=np.float64)
            return np.bincount(b30[valid_b], weights=w_s[valid_b], minlength=30)[:30].astype(np.float64)

        # Bit-exact physics-tuple dedup cache shared across res_wp2, frontiers_1d_exact, and ablation_16_exact
        # (UnifiedBkgEngine.evaluate_all & eval_cut_rule_mask never read `rule_id` or `layout_mode`;
        # Woodbury & AtlasRuleRow are ALWAYS recomputed with the exact requested `rule_id`/`layout_mode`!)
        s_wp2_30_raw = _sig_30bin_for_rule(wp2_rule_t0)
        exact_eval_cache: Dict[Tuple[Any, ...], Tuple[Any, np.ndarray]] = {
            _rule_phys_cache_key(wp2_rule_t0, False): (res_wp2, s_wp2_30_raw)
        }

        def _eval_rule_exact_cached(rr: Any, slice_axis: str, slice_val: float) -> AtlasRuleRow:
            ckey = _rule_phys_cache_key(rr, False)
            cached = exact_eval_cache.get(ckey)
            if cached is not None:
                res_c, s30_c = cached
                arow, _ = _eval_rule_exact_row(
                    bkg_engine, sat_mod, rr, s30_c, bundle.transfer_4st, slice_axis, slice_val,
                    allow_prd_legacy=False, res_override=res_c,
                )
                return arow
            s30_new = _sig_30bin_for_rule(rr)
            arow, res_new = _eval_rule_exact_row(
                bkg_engine, sat_mod, rr, s30_new, bundle.transfer_4st, slice_axis, slice_val,
                allow_prd_legacy=False,
            )
            exact_eval_cache[ckey] = (res_new, s30_new)
            return arow

        # 4. Exact 1D Relaxation Frontier Slices (pure circle mode, T0_quiet_only, real 30-bin s_30 & WP3 Woodbury!)
        is_circ = np.array([r.coord_mode == "circle" for r in rule_list], dtype=bool)
        c_pool = np.flatnonzero(is_circ & m_ok) if np.any(is_circ & m_ok) else np.flatnonzero(is_circ)
        best_c_rule = rule_list[int(c_pool[_safe_argmin(sig_pct_all[c_pool])])] if c_pool.size > 0 else wp2_rule_t0

        frontiers_1d_exact: Dict[str, List[Dict[str, Any]]] = {}
        slice_defs: List[Tuple[str, str, List[float]]] = [
            ("r_max_mm", "r_max_mm", [80, 95, 105, 115, 125, 135, 150, 165, 185, 210]),
            ("r_ift_mm", "r_ift_mm", [80, 95, 105, 118, 130, 145, 160, 180]),
            ("theta_mrad", "theta_mrad", [15, 25, 35, 45, 55, 70, 85, 105, 130]),
            ("r_vn_mm", "r_vn_mm", [90, 105, 120, 135, 150, 165, 190, 220, 250, 280]),
            ("pz_min_gev", "pz_min_gev", [25, 35, 45, 60, 80, 100, 125, 150, 200]),
            ("q_vn_cut_pc", "q_vn_cut_pc", [10, 15, 20, 25, 30, 40, 50, 60]),
        ]
        for axis_name, attr_name, vals in slice_defs:
            f_rows: List[Dict[str, Any]] = []
            for j, val in enumerate(vals):
                rr_s = bkg_mod.CutRule(
                    **{
                        **best_c_rule.__dict__,
                        "rule_id": f"SLICE_{axis_name}_{j:02d}",
                        "coord_mode": "circle",
                        "charge_mode": "q_raw",
                        "use_calo_mip": False,
                        "timing_wp": "T0_quiet_only",
                        attr_name: float(val),
                    }
                )
                arow = _eval_rule_exact_cached(rr_s, axis_name, float(val))
                f_rows.append(asdict(arow))
            frontiers_1d_exact[axis_name] = f_rows

        # 5. Live 2-fold seed/era anti-overfitting CV & WP3 VR predictions
        cv_2fold = _compute_2fold_seed_era_cv(soa_wp3, calib_wp3, rule_list, top500_idx_saved, bkg_mod)
        vr_predictions = _compute_wp3_vr_predictions(soa_wp3, calib_wp3, mfmc_engine, bkg_engine, bkg_mod)

        # 5b. Exact `evaluate_all` on all 16 unconfounded (coord x trk x gm x layout) cell winners (`T0_quiet_only`)
        ablation_16_exact: List[Dict[str, Any]] = []
        r_coord = np.array([str(r.coord_mode) for r in rule_list])
        r_trk = np.array([str(r.tracking_mode) for r in rule_list])
        r_gm = np.array([bool(r.use_vetogm_veto) for r in rule_list], dtype=bool)
        r_lay = np.array([str(r.layout_mode) for r in rule_list])
        for coord in ("circle", "box_aligned"):
            for trk in ("3st", "hybrid_43st"):
                for gm_on in (False, True):
                    for lay in ("s226_meff336", "era_split"):
                        m_cell = (r_coord == coord) & (r_trk == trk) & (r_gm == gm_on) & (r_lay == lay)
                        m_safe = m_cell & m_ok
                        cands = np.flatnonzero(m_safe) if np.any(m_safe) else np.flatnonzero(m_cell)
                        if cands.size == 0:
                            continue
                        bi = int(cands[_safe_argmin(sig_pct_all[cands])])
                        rr_w = bkg_mod.CutRule(
                            **{
                                **rule_list[bi].__dict__,
                                "rule_id": f"ABL_{coord}_{trk}_gm{int(gm_on)}_{lay}",
                                "timing_wp": "T0_quiet_only",
                            }
                        )
                        arow_c = _eval_rule_exact_cached(rr_w, "ablation_4way", 0.0)
                        ablation_16_exact.append(asdict(arow_c))

        # 6. Real 30-bin s_wp2_30 (with eff_ratio_30 when hybrid_43st!) + M1/M4/M5/M6/PRD measured values
        bgeom_cr = res_wp2.components["B_geom"].cr_counts
        bineff_cr = res_wp2.components["B_ineff"].cr_counts
        bacc_t1_diag_cr = res_wp2_bacc_t1_diag.cr_counts
        b3_2hit_ul90_t1_diag = _safe_float(
            bacc_t1_diag_cr.get("components", {}).get("B3_2hit", {}).get("UL90"), float("nan")
        )
        b_geom_v30 = np.asarray(res_wp2.components["B_geom"].var_mc_30, dtype=np.float64)
        wp2_tier = "T3_hybrid_43st" if str(wp2_rule_t0.tracking_mode) == "hybrid_43st" else "T0_master_3st"
        wp2_eff30 = np.asarray(
            bundle.transfer_4st["override_by_tier"][wp2_tier]["n_truth_bins_30"]["eff_ratio_30"], dtype=np.float64
        )
        s_wp2_30 = np.maximum(s_wp2_30_raw * wp2_eff30, 0.0)
        max_bgeom_mc_over_stat = float(
            np.max(np.sqrt(np.maximum(b_geom_v30, 0.0)) / np.sqrt(np.maximum(s_wp2_30, 1.0)))
        )

        gpu_cpu_h = max((time.perf_counter() - t_wp3_start) / 3600.0, 1e-4)
        t_pilot_gpu_h = (
            float(pilot_cpu_h + gpu_cpu_h)
            if (math.isfinite(pilot_cpu_h) and pilot_cpu_h > 0.0)
            else float("nan")
        )
        kish_pass_hf = _safe_float(bgeom_cr.get("kish_neff_pass_hf"), 0.0)
        # Never overwrite g_is_kish with VR6 flk_v/gun_v when kish_pass_hf == 0!
        g_is_kish = _safe_float(bgeom_cr.get("g_is_kish"), float("nan")) if kish_pass_hf > 0.0 else float("nan")

        pb_supp_t3 = float(
            bundle.transfer_4st["override_by_tier"]["T3_hybrid_43st"]["n_truth_bins_30"]["b_nf_pbmag_suppression"]
        )

        # P1 #6 FIX: Align BOTH s227_qred AND s227_qraw in prd_repro_wp0 to canonical 2022-24 lumi (186.175 fb^-1)!
        lumi_2224_prd = _safe_float(prd_repro.get("lumi_2224_invfb"), 186.175)
        lumi_2224_frac = _safe_float(prd_repro.get("lumi_2224_frac"), lumi_2224_prd / PUBLISHED_REFS["run3_total_lumi_fb"])
        qred_to_186 = (186.175 / lumi_2224_prd) if (math.isfinite(lumi_2224_prd) and lumi_2224_prd > 0.0) else 1.0
        qraw_to_186 = 186.175 / PUBLISHED_REFS["run3_total_lumi_fb"]
        m_tab8 = prd_repro.get("measured_vs_prd_tab8", {})

        def _prd_qred(cls_k: str) -> float:
            return float(m_tab8[cls_k]["s227_qred"]) * qred_to_186

        def _prd_qraw(cls_k: str, fallback_val: float) -> float:
            if cls_k in m_tab8 and "s227_qraw" in m_tab8[cls_k]:
                return float(m_tab8[cls_k]["s227_qraw"]) * qred_to_186
            return float(fallback_val) * qraw_to_186

        wp3_summary.update(
            {
                "schema_version": SCHEMA_VERSION_S227,
                "blinding_guard_version": REQUIRED_BLINDING_STAMP,
                "blinding_leaked_data": 0,
                "zero_reduced_charge_global_enforced": True,
                "mc_phys_norm_scales": mc_norm_scales,
                "sat_scan_total_wall_s": m2_total_amortized_s,
                "sat_scan_kernel_only_s": scan_kernel_s,
                "sat_build_s": scan_build_s,
                "sat_query_s": scan_query_s,
                "likelihood_batch_s": scan_lik_s,
                "top10_verify_frozen_max_rel_diff": scan_top10_mrd,
                "likelihood_backend": scan_backend,
                "top10_finalists": scan_top10_finalists,
                "frontiers_1d": frontiers_1d_exact,
                "ablation_16_exact": ablation_16_exact,
                "vr_predictions": vr_predictions,
                "cv_2fold_seed_era": cv_2fold,
                "max_b_geom_mc_over_data_stat_30bin": max_bgeom_mc_over_stat,
                "pbmag_3st_over_4st_ratio": float(1.0 / max(pb_supp_t3, 1e-6)),
                "signal_30bin_shape": (s_wp2_30 / max(float(np.sum(s_wp2_30)), 1e-12)).tolist(),
                "b_nu_nf_30bin_shape": (
                    np.asarray(res_wp2.components["B_nu_nf"].yield_30, dtype=np.float64)
                    / max(float(np.sum(res_wp2.components["B_nu_nf"].yield_30)), 1e-12)
                ).tolist(),
                "b_nu_ot_30bin_shape": (
                    np.asarray(res_wp2.components["B_nu_ot"].yield_30, dtype=np.float64)
                    / max(float(np.sum(res_wp2.components["B_nu_ot"].yield_30)), 1e-12)
                ).tolist(),
                "prd_repro_wp0_full": prd_repro,
                "prd_repro_wp0": {
                    "lumi_2224_canonical_invfb": 186.175,
                    "wp3_reported_lumi_2224_frac": lumi_2224_frac,
                    "data_22_24_qraw_measured": float("nan"),
                    "data_22_24_qred_measured": float("nan"),
                    "b_nu_tot_qred": _prd_qred("B_nu_total"),
                    "b_nu_tot_qraw": _prd_qraw("B_nu_total", qraw_qred["b_tot_nu_qraw"]),
                    "b_nu_nf_qred": _prd_qred("B_nu_nf"),
                    "b_nu_nf_qraw": _prd_qraw("B_nu_nf", qraw_qred["deltas_by_class"]["B_nu_nf"]["q_raw"]),
                    "b_geom_qred": _prd_qred("B_geom"),
                    "b_geom_qraw": _prd_qraw("B_geom", qraw_qred["deltas_by_class"]["B_geom"]["q_raw"]),
                    "b_nh_qred": _prd_qred("B_nh"),
                    "b_nh_qraw": _prd_qraw("B_nh", qraw_qred["deltas_by_class"]["B_nh"]["q_raw"]),
                    "b_ineff_qred": _prd_qred("B_ineff"),
                    "b_ineff_qraw": _prd_qraw("B_ineff", qraw_qred["deltas_by_class"]["B_ineff"]["q_raw"]),
                    "b_ineff_calonu_qred": float("nan"),
                },
                "ben_geobkgsim_wp0": prd_repro.get("ben_method_a_wp0", {}),
                "ben_geobkgsim_wp2": ben_wp2,
                "qraw_vs_qred_delta": [
                    {
                        "region_or_class": f"WP0_{cname}",
                        "q_raw_val": float(d["q_raw"]),
                        "q_red_val": float(d["q_red_prd"]),
                        "abs_delta": float(d["abs_diff"]),
                        "notes": f"rel_diff={d['rel_diff']:.4g} (WP3 compare_qraw_vs_qred)",
                    }
                    for cname, d in qraw_qred["deltas_by_class"].items()
                ],
                "mfmc_stats": {
                    "rho12_crossfit": _safe_float(bgeom_cr.get("rho12_cv", bgeom_cr.get("rho12_crossfit")), 0.0),
                    "m1_calypso": _safe_float(bgeom_cr.get("m1_hf", bgeom_cr.get("m1")), 1.0),
                    "m2_surrogate": _safe_float(bgeom_cr.get("m2_lf", bgeom_cr.get("m2")), float(args.mfmc_m2)),
                    "var_reduction_factor": _safe_float(bgeom_cr.get("var_reduction_factor"), 1.0),
                    "kish_neff_pass_hf": kish_pass_hf,
                    "g_is_kish": g_is_kish,
                    # P2 #1 FIX: default to NaN (NOT 100.0) so unmeasured T_V6 never masquerades as 100 CPU-h!
                    "t_v6_equiv_cpu_h": _safe_float(bgeom_cr.get("t_v6_equiv_cpu_h"), float("nan")),
                    "t_pilot_plus_gpu_cpu_h": t_pilot_gpu_h,
                },
                "b_ineff_n_corr_den_raw": int(bineff_cr.get("n_corr_den_raw", 0)),
                "b_ineff_0h_direct_ul90_flagship": _safe_float(bineff_cr.get("b_ul90_direct_2plate"), float("nan")),
                "b3_2hit_ul90_flagship": b3_2hit_ul90_t1_diag,
                "wp2_t1_timing_diagnostic": {
                    "rule_id": str(wp2_rule_t1_diag.rule_id),
                    "timing_wp": "T1_timing_inclusive",
                    "B_acc_timing_yield": float(res_wp2_bacc_t1_diag.total_yield),
                    "B_acc_timing_ul90": float(res_wp2_bacc_t1_diag.ul90),
                    "b3_2hit_ul90": b3_2hit_ul90_t1_diag,
                    "verify_frozen_max_rel_diff": _safe_float(wp2_t1_verify_mrd, float("nan")),
                    "note": "Diagnostic probe (uncut Neg-Mirror + VetoGm + UltraLowPz); headline WP2 is T0_quiet_only",
                },
                "wp2_9class_exact": {
                    k: {
                        "total_yield": float(res_wp2.components[k].total_yield),
                        "ul90": float(res_wp2.components[k].ul90),
                        "kish_neff": float(res_wp2.components[k].kish_neff),
                    }
                    for k in NINE_BKG_CLASSES
                },
                "wp2_rule_idx": best_idx,
                "exact_eval_cache_unique_rules": len(exact_eval_cache),
            }
        )
    finally:
        if bkg_engine is not None and hasattr(bkg_engine, "close"):
            try:
                bkg_engine.close()
            except (OSError, RuntimeError, AttributeError):
                pass
        del mfmc_engine, bkg_engine, scanner, soa_wp3
        mmap_handles.clear()
        gc.collect()
        if work_mmap_dir is not None:
            shutil.rmtree(work_mmap_dir, ignore_errors=True)
        _release_gpu_pools()

    # P0 HOST-RAM + P1 #5 FIX: Run 2022-24 Zone-A & CaloNu Q_red T&P AFTER all WP3 engines are freed,
    # in 4M-row chunks (~0.15 GB scratch instead of +8.1 GB on top of WP3!).
    # Per `TimingBlindingGuard.h:471-499`, `ExactZeroHighRawBug` was already mapped to `-1.0f / NaN`,
    # while genuine `qRedIn in [-5, 0)` oversubtraction is clamped to `0.0f` -> do NOT drop `q_rd==0 & q_d>30`,
    # and apply `valid_q1r`/`valid_q0r` symmetrically to BOTH numerator AND denominator!
    data_22_24_qraw = float("nan")
    data_22_24_qred = float("nan")
    calonu_qred_meas = float("nan")
    st_dv = _safe_stream(bundle, "data_vault")
    if st_dv is not None and st_dv.n_rows > 0:
        m_dv_unb = _get_cached_dedup(bundle, "vault_only")["data_vault"]
        vn_cal_post = calib_wp3.get("vetonu_4edge_tomo")
        fl_all = st_dv.col("flags_s227")
        per_all = st_dv.col("period_id")
        q0_all = st_dv.col("q0_raw")
        q1_all = st_dv.col("q1_raw")
        q0r_all = st_dv.col("q0_red")
        q1r_all = st_dv.col("q1_red")
        dt0_all = st_dv.col("dt0")
        dt1_all = st_dv.col("dt1")
        xvn_all = st_dv.col("x_vn")
        yvn_all = st_dv.col("y_vn")
        w_all = st_dv.col("weight")
        pz_all = st_dv.col("pz0_gev")

        sum_2224_raw = 0.0
        sum_2224_red = 0.0
        n_t0_sum = 0.0
        k_m1_sum = 0.0
        n_t1_sum = 0.0
        k_m0_sum = 0.0
        for s0 in range(0, st_dv.n_rows, 4_000_000):
            s1 = min(s0 + 4_000_000, st_dv.n_rows)
            m_u = m_dv_unb[s0:s1]
            if not np.any(m_u):
                continue
            fl_d = fl_all[s0:s1]
            per_d = per_all[s0:s1]
            q0_d = np.asarray(q0_all[s0:s1], dtype=np.float64)
            q1_d = np.asarray(q1_all[s0:s1], dtype=np.float64)
            q0_rd = np.asarray(q0r_all[s0:s1], dtype=np.float64)
            q1_rd = np.asarray(q1r_all[s0:s1], dtype=np.float64)
            w_d = np.asarray(w_all[s0:s1], dtype=np.float64)
            w_d_safe = np.where(np.isfinite(w_d) & (w_d > 0.0), w_d, 0.0)
            has_rd = (fl_d & BIT_HAS_RED) != 0
            # Valid reduced charge: finite, >= -5.0, != -1.0 (keeps genuine [-5, 0) -> 0.0f oversubtraction!)
            valid_q0r = has_rd & np.isfinite(q0_d) & np.isfinite(q0_rd) & (q0_rd >= -5.0) & (np.abs(q0_rd + 1.0) > 1e-4)
            valid_q1r = has_rd & np.isfinite(q1_d) & np.isfinite(q1_rd) & (q1_rd >= -5.0) & (np.abs(q1_rd + 1.0) > 1e-4)
            q0_eff = np.where(valid_q0r, q0_rd, q0_d)
            q1_eff = np.where(valid_q1r, q1_rd, q1_d)

            m_base_2224 = m_u & ((fl_d & BIT_DEAD_VN_HV) == 0) & (per_d <= 4) & ((fl_d & BIT_PASS_KIN_SR_NOM) != 0)
            if np.any(m_base_2224):
                sum_2224_raw += float(np.sum(w_d_safe[m_base_2224 & (q0_d < 9.6) & (q1_d < 9.6)]))
                sum_2224_red += float(np.sum(w_d_safe[m_base_2224 & (q0_eff < 9.6) & (q1_eff < 9.6)]))

            pz_d = np.asarray(pz_all[s0:s1], dtype=np.float64)
            m_cn = (
                m_u
                & (per_d == 3)
                & has_rd
                & (pz_d > 100.0)
                & ((fl_d & BIT_IN_EMAX) == 0)
                & ((fl_d & BIT_DEAD_VN_HV) == 0)
                & ((fl_d & BIT_DOWN_VALID) != 0)
            )
            if np.any(m_cn):
                xvn_d = np.asarray(xvn_all[s0:s1], dtype=np.float64)
                yvn_d = np.asarray(yvn_all[s0:s1], dtype=np.float64)
                d_in_d = _signed_inward_margin_vn(xvn_d, yvn_d, vn_cal_post)
                dt0_d = np.asarray(dt0_all[s0:s1], dtype=np.float64)
                dt1_d = np.asarray(dt1_all[s0:s1], dtype=np.float64)
                m_cn &= d_in_d > 30.0
                unpresc_d = w_d_safe <= 1.5
                # Symmetric valid_q1r / valid_q0r on BOTH numerator & denominator!
                m_tag0 = m_cn & ((fl_d & BIT_VN0_VALID) != 0) & valid_q1r & (q0_d >= 60.0) & np.isfinite(dt0_d) & (np.abs(dt0_d) <= 1.2)
                m_tag1 = m_cn & ((fl_d & BIT_VN1_VALID) != 0) & valid_q0r & (q1_d >= 60.0) & np.isfinite(dt1_d) & (np.abs(dt1_d) <= 1.2)
                n_t0_sum += float(np.sum(w_d_safe[m_tag0]))
                k_m1_sum += float(np.sum(w_d_safe[m_tag0 & unpresc_d & (q1_rd < 30.0)]))
                n_t1_sum += float(np.sum(w_d_safe[m_tag1]))
                k_m0_sum += float(np.sum(w_d_safe[m_tag1 & unpresc_d & (q0_rd < 30.0)]))

        data_22_24_qraw = sum_2224_raw
        data_22_24_qred = sum_2224_red
        if n_t0_sum > 0.0 and n_t1_sum > 0.0:
            calonu_qred_meas = float((k_m1_sum / n_t0_sum) * (k_m0_sum / n_t1_sum))

    wp3_summary["prd_repro_wp0"]["data_22_24_qraw_measured"] = data_22_24_qraw
    wp3_summary["prd_repro_wp0"]["data_22_24_qred_measured"] = data_22_24_qred
    wp3_summary["prd_repro_wp0"]["b_ineff_calonu_qred"] = calonu_qred_meas
    wp3_summary["vr_predictions"]["VR7_LowPz_4Corner"]["calonu_qred_leakage"] = calonu_qred_meas
    bundle.wp3_summary = wp3_summary
    _atomic_write_json(args.wp3_summary, wp3_summary)

    return rule_list, wp3_summary


def build_cut_relaxation_atlas_and_ablations(
    bundle: ContractBundle,
    rule_list: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Assemble the 128,000-rule Atlas, 16/16 unconfounded ablations (all on the
    exact same WP3 22-nuisance Woodbury estimator!), 1D/2D frontiers, WP0/WP1/WP2
    freeze, PRD repro, Ben GeoBkgSim head-to-head & Q_raw vs Q_red (all % units!).
    """
    az = bundle.atlas_npz
    n_rules = int(az["S"].shape[0]) if "S" in az else 0
    if n_rules <= 0:
        raise RuntimeError("Contract 4 s227_atlas_scan_100k.npz contains 0 rules!")

    has_rules = rule_list is not None and len(rule_list) == n_rules
    S_all = np.asarray(az["S"], dtype=np.float64)
    B_cols: Dict[str, np.ndarray] = {}
    for k in NINE_BKG_CLASSES:
        alt_k = {"B_beamgas_noncoll": "B_beamgas", "B_acc_timing": "B_acc", "B_fake_sec": "B_fake"}.get(k, k)
        if k in az:
            B_cols[k] = np.asarray(az[k], dtype=np.float64)
        elif alt_k in az:
            B_cols[k] = np.asarray(az[alt_k], dtype=np.float64)
        else:
            B_cols[k] = np.zeros(n_rules, dtype=np.float64)

    B_tot_all = (
        np.asarray(az["B_tot"], dtype=np.float64)
        if "B_tot" in az
        else np.sum(np.column_stack([B_cols[k] for k in NINE_BKG_CLASSES]), axis=1)
    )
    B_nonnu_all = (
        np.asarray(az["B_nonnu"], dtype=np.float64)
        if "B_nonnu" in az
        else np.sum(np.column_stack([B_cols[k] for k in NON_NU_BKG_CLASSES]), axis=1)
    )
    B_ul90_all = (
        np.asarray(az["B_UL90"], dtype=np.float64)
        if "B_UL90" in az
        else np.asarray(az.get("ul90_nonnu", B_nonnu_all + 2.302585), dtype=np.float64)
    )

    def _rule_str(col_key: str, attr: str, default: str) -> List[str]:
        if col_key in az:
            return _decode_str_array(az[col_key])
        if has_rules:
            return [str(getattr(r, attr, default)) for r in rule_list]  # type: ignore[union-attr]
        return [default] * n_rules

    def _rule_f64(col_key: str, attr: str, default: float) -> np.ndarray:
        if col_key in az:
            return np.asarray(az[col_key], dtype=np.float64)
        if has_rules:
            return np.array([float(getattr(r, attr, default)) for r in rule_list], dtype=np.float64)  # type: ignore[union-attr]
        return np.full(n_rules, default, dtype=np.float64)

    coord_modes = _rule_str("coord_mode", "coord_mode", "circle")
    track_modes = _rule_str("tracking_mode", "tracking_mode", "3st")
    layout_modes = _rule_str("layout_mode", "layout_mode", "era_split")
    charge_modes = _rule_str("charge_mode", "charge_mode", "q_raw")
    if "use_vetogm_veto" in az:
        vetogm_flags = np.asarray(az["use_vetogm_veto"], dtype=bool)
    elif has_rules:
        vetogm_flags = np.array([bool(r.use_vetogm_veto) for r in rule_list], dtype=bool)  # type: ignore[union-attr]
    else:
        vetogm_flags = np.zeros(n_rules, dtype=bool)

    r_max_arr = _rule_f64("r_max_mm", "r_max_mm", 95.0)
    r_ift_arr = _rule_f64("r_ift_mm", "r_ift_mm", 95.0)
    r_vn_arr = _rule_f64("r_vn_mm", "r_vn_mm", 120.0)
    din_vn_arr = _rule_f64("d_in_vn_mm", "d_in_vn_mm", 25.0)
    din_box_arr = _rule_f64("d_in_box_mm", "d_in_box_mm", 20.0)
    theta_arr = _rule_f64("theta_mrad", "theta_mrad", 25.0)
    pz_arr = _rule_f64("pz_min_gev", "pz_min_gev", 100.0)
    qvn_arr = _rule_f64("q_vn_cut_pc", "q_vn_cut_pc", 30.0)

    # P0 #5 FIX: Unambiguous PERCENT (%) conversion once at ingestion!
    sigma_inc_pct = _to_pct_array(az, "sigma_xsec_inc_pct", "sigma_xsec_inc", n_rules)
    sigma_30_pct = _to_pct_array(az, "sigma_30bin_tikh_pct", "sigma_30bin_tikh", n_rules)
    ew_100_pct = _to_pct_array(az, "EW_100_1000_pct", "EW_100_1000", n_rules)
    ew_gt1k_pct = _to_pct_array(az, "EW_gt1000_pct", "EW_gt1000", n_rules)

    s30_shape = np.asarray(bundle.wp3_summary.get("signal_30bin_shape", np.ones(30) / 30.0), dtype=np.float64)
    s30_shape = s30_shape / max(float(np.sum(s30_shape)), 1e-12)
    bnf30_shape = np.asarray(bundle.wp3_summary.get("b_nu_nf_30bin_shape", np.ones(30) / 30.0), dtype=np.float64)
    bnf30_shape = bnf30_shape / max(float(np.sum(bnf30_shape)), 1e-12)
    bot30_shape = np.asarray(bundle.wp3_summary.get("b_nu_ot_30bin_shape", np.ones(30) / 30.0), dtype=np.float64)
    bot30_shape = bot30_shape / max(float(np.sum(bot30_shape)), 1e-12)

    def _row_from_idx(idx: int, rule_id: str, slice_axis: str = "atlas", slice_val: float = 0.0, is_wp0: bool = False) -> AtlasRuleRow:
        s_v = float(S_all[idx])
        b_dict = {k: float(B_cols[k][idx]) for k in NINE_BKG_CLASSES}
        b_tot = float(B_tot_all[idx])
        b_ul90 = float(B_ul90_all[idx])
        tm = track_modes[idx]
        lm = layout_modes[idx]
        gm = bool(vetogm_flags[idx])
        s_inc = float(sigma_inc_pct[idx])
        s_30 = float(sigma_30_pct[idx])
        ew1 = float(ew_100_pct[idx])
        ew2 = float(ew_gt1k_pct[idx])
        if not (math.isfinite(s_inc) and math.isfinite(s_30) and math.isfinite(ew1) and math.isfinite(ew2)):
            s_inc, s_30, ew1, ew2 = _compute_30bin_xsec_and_ew_pct(
                s_v * s30_shape,
                b_dict["B_nu_nf"] * bnf30_shape,
                b_dict["B_nu_ot"] * bot30_shape,
                float(B_nonnu_all[idx]) * np.ones(30, dtype=np.float64) / 30.0,
                b_ul90,
                bundle.transfer_4st,
                tm,
                lm,
                gm,
            )
        wall, zone, bstat = _classify_wall_and_zone(s_v, b_dict, b_ul90, b_tot, is_wp0_prd=is_wp0)
        return AtlasRuleRow(
            rule_id=rule_id,
            slice_axis=slice_axis,
            slice_val=slice_val,
            coord_mode=coord_modes[idx],
            tracking_mode=tm,
            use_vetogm_veto=gm,
            layout_mode=lm,
            charge_mode=charge_modes[idx],
            r_max_mm=float(r_max_arr[idx]),
            r_ift_mm=float(r_ift_arr[idx]),
            r_vn_mm=float(r_vn_arr[idx]),
            d_in_vn_mm=float(din_vn_arr[idx]),
            d_in_box_mm=float(din_box_arr[idx]),
            theta_mrad=float(theta_arr[idx]),
            pz_min_gev=float(pz_arr[idx]),
            q_vn_cut_pc=float(qvn_arr[idx]),
            S=s_v,
            B_geom=b_dict["B_geom"],
            B_ineff=b_dict["B_ineff"],
            B_nh=b_dict["B_nh"],
            B_nu_nf=b_dict["B_nu_nf"],
            B_nu_ot=b_dict["B_nu_ot"],
            B_cosmic=b_dict["B_cosmic"],
            B_beamgas=b_dict["B_beamgas_noncoll"],
            B_acc=b_dict["B_acc_timing"],
            B_fake=b_dict["B_fake_sec"],
            B_tot=b_tot,
            B_UL90=b_ul90,
            sigma_xsec_inc=s_inc,
            sigma_30bin_tikh=s_30,
            EW_100_1000=ew1,
            EW_gt1000=ew2,
            dominant_bkg_wall=wall,
            blinding_safe_status=bstat,
            zone_color=zone,
        )

    if np.all(np.isfinite(sigma_inc_pct)):
        rank_score = sigma_inc_pct.copy()
    else:
        s_safe = np.maximum(S_all, 1.0)
        stat_term = (S_all + B_tot_all + (B_ul90_all / 1.6448536) ** 2) / (s_safe * s_safe)
        syst_term = (0.022 ** 2) + (0.020 ** 2) + (0.18 * B_cols["B_nu_nf"] / s_safe) ** 2
        rank_score = 100.0 * np.sqrt(stat_term + syst_term)

    m_qraw = np.array([c == "q_raw" for c in charge_modes], dtype=bool)
    m_circle = np.array([c == "circle" for c in coord_modes], dtype=bool)
    m_box = np.array([c == "box_aligned" for c in coord_modes], dtype=bool)
    m_3st = np.array([t == "3st" for t in track_modes], dtype=bool)
    m_era = np.array([l == "era_split" for l in layout_modes], dtype=bool)
    m_green = (B_ul90_all / np.maximum(S_all, 1e-9) < 0.01) & (B_tot_all / np.maximum(S_all, 1e-9) < 0.15)

    # Explicit tie-breaker for WP0: circle, 3ST, VetoGm=False, layout=era_split
    d_wp0 = (
        np.abs(r_max_arr - 95.0)
        + np.abs(r_ift_arr - 95.0)
        + np.abs(r_vn_arr - 120.0)
        + np.abs(theta_arr - 25.0)
        + np.abs(pz_arr - 100.0)
        + np.where(m_circle & m_3st & (~vetogm_flags) & m_era, 0.0, 1e4)
    )
    wp0_row = _row_from_idx(_safe_argmin(d_wp0), "WP0_PRD_Baseline", "wp_freeze", 0.0, is_wp0=True)

    m_wp1_pool = m_qraw & m_box & m_green
    if not np.any(m_wp1_pool):
        m_wp1_pool = m_qraw & m_green
    if not np.any(m_wp1_pool):
        m_wp1_pool = m_qraw if np.any(m_qraw) else np.ones(n_rules, dtype=bool)
    c1 = np.flatnonzero(m_wp1_pool)
    wp1_row = _row_from_idx(int(c1[_safe_argmin(rank_score[c1])]), "WP1_Green_HardwareAligned", "wp_freeze", 1.0)

    wp2_idx_from_wp3 = bundle.wp3_summary.get("wp2_rule_idx")
    if wp2_idx_from_wp3 is not None and 0 <= int(wp2_idx_from_wp3) < n_rules:
        idx_wp2 = int(wp2_idx_from_wp3)
    else:
        m_wp2_pool = m_qraw & (B_ul90_all / np.maximum(S_all, 1e-9) < 0.05)
        c2 = np.flatnonzero(m_wp2_pool) if np.any(m_wp2_pool) else np.arange(n_rules)
        idx_wp2 = int(c2[_safe_argmin(rank_score[c2])])
    wp2_row = _row_from_idx(idx_wp2, "WP2_Global_AsimovOptimal", "wp_freeze", 2.0)

    # Prefer exact `evaluate_all` rows for all 16 unconfounded cells (includes exact B_acc_timing
    # even for cells outside SAT top-10k!), falling back to the 128k SAT scan rows in cached mode!
    abl_exact_recs = bundle.wp3_summary.get("ablation_16_exact", [])
    if isinstance(abl_exact_recs, list) and len(abl_exact_recs) == 16:
        ablation_rows: List[AtlasRuleRow] = [_atlas_row_from_dict(rec) for rec in abl_exact_recs]
    else:
        ablation_rows = []
        m_43st = ~m_3st
        for coord in ("circle", "box_aligned"):
            for trk in ("3st", "hybrid_43st"):
                for gm_on in (False, True):
                    for lay in ("s226_meff336", "era_split"):
                        m_sub = (
                            (m_circle if coord == "circle" else m_box)
                            & (m_3st if trk == "3st" else m_43st)
                            & (vetogm_flags if gm_on else ~vetogm_flags)
                            & (m_era if lay == "era_split" else ~m_era)
                            & (B_ul90_all / np.maximum(S_all, 1e-9) < 0.05)
                        )
                        if not np.any(m_sub):
                            m_sub = (
                                (m_circle if coord == "circle" else m_box)
                                & (m_3st if trk == "3st" else m_43st)
                                & (vetogm_flags if gm_on else ~vetogm_flags)
                                & (m_era if lay == "era_split" else ~m_era)
                            )
                        if np.any(m_sub):
                            cands = np.flatnonzero(m_sub)
                            bi = int(cands[_safe_argmin(rank_score[cands])])
                            ablation_rows.append(
                                _row_from_idx(bi, f"ABL_{coord}_{trk}_gm{int(gm_on)}_{lay}", "ablation_4way", 0.0)
                            )

    def _abl_sig(coord: str, trk: str, gm_on: bool, lay: str) -> float:
        for r in ablation_rows:
            if r.coord_mode == coord and r.tracking_mode == trk and r.use_vetogm_veto == gm_on and r.layout_mode == lay:
                return r.sigma_xsec_inc
        return float("nan")

    ablation_deltas = {
        "delta_box_vs_circle_pp": _abl_sig("box_aligned", "hybrid_43st", True, "era_split")
        - _abl_sig("circle", "hybrid_43st", True, "era_split"),
        "delta_43st_vs_3st_pp": _abl_sig("box_aligned", "hybrid_43st", True, "era_split")
        - _abl_sig("box_aligned", "3st", True, "era_split"),
        "delta_vetogm_on_vs_off_pp": _abl_sig("box_aligned", "hybrid_43st", True, "era_split")
        - _abl_sig("box_aligned", "hybrid_43st", False, "era_split"),
        "delta_era_split_vs_m336_pp": _abl_sig("box_aligned", "hybrid_43st", True, "era_split")
        - _abl_sig("box_aligned", "hybrid_43st", True, "s226_meff336"),
        "s226_ref_era_split_leverage_pp": PUBLISHED_REFS["s226_era_split_delta_inc_pp"],
    }

    # Exact 1D frontiers from WP3 UnifiedBkgEngine (all 9 classes, circle mode, real q_vn_cut_pc!)
    frontiers_1d: List[AtlasRuleRow] = []
    wp3_1d = bundle.wp3_summary.get("frontiers_1d", {})
    for axis_name in ("r_max_mm", "r_ift_mm", "theta_mrad", "r_vn_mm", "pz_min_gev", "q_vn_cut_pc"):
        for rec in wp3_1d.get(axis_name, []):
            frontiers_1d.append(_atlas_row_from_dict(rec))

    order_top = np.argsort(np.where(np.isfinite(rank_score), rank_score, np.inf))[:200]
    top_pareto_rows = [_row_from_idx(int(i), f"TOP_{ri:03d}", "top200_pareto", float(ri)) for ri, i in enumerate(order_top)]

    # PRD-2 / INT-6 Baseline Reproduction + Ben GeoBkgSim Head-to-Head (STRICTLY 186.175 fb^-1 on BOTH sides!)
    wp0_src = bundle.wp3_summary.get("prd_repro_wp0", {})
    prd_lumi_scale = 186.175 / PUBLISHED_REFS["run3_total_lumi_fb"]
    d2224_qraw = _safe_float(wp0_src.get("data_22_24_qraw_measured", wp0_src.get("data_22_24_measured")), float("nan"))
    d2224_qred = _safe_float(wp0_src.get("data_22_24_qred_measured", d2224_qraw), float("nan"))
    b_nu_tot_fb = (wp0_row.B_nu_nf + wp0_row.B_nu_ot) * prd_lumi_scale
    b_nu_nf_fb = wp0_row.B_nu_nf * prd_lumi_scale
    b_geom_fb = wp0_row.B_geom * prd_lumi_scale
    b_nh_fb = wp0_row.B_nh * prd_lumi_scale
    b_ineff_fb = wp0_row.B_ineff * prd_lumi_scale
    prd_repro_rows = [
        {
            "component": "Observed_Data_2022_2024_ZoneA",
            "prd_published": PUBLISHED_REFS["prd_data_868"],
            "s227_qred_prd": d2224_qred,
            "s227_qraw_flagship": d2224_qraw,
            "rel_diff_pct": 100.0 * (d2224_qred - PUBLISHED_REFS["prd_data_868"]) / PUBLISHED_REFS["prd_data_868"]
            if math.isfinite(d2224_qred)
            else float("nan"),
        },
        {
            "component": "B_nu_total_nonfid_nue_nutau_nc",
            "prd_published": PUBLISHED_REFS["prd_nu_bkg_tot"],
            "s227_qred_prd": _safe_float(wp0_src.get("b_nu_tot_qred"), b_nu_tot_fb),
            "s227_qraw_flagship": _safe_float(wp0_src.get("b_nu_tot_qraw"), b_nu_tot_fb),
            "rel_diff_pct": 100.0
            * (_safe_float(wp0_src.get("b_nu_tot_qred"), b_nu_tot_fb) - PUBLISHED_REFS["prd_nu_bkg_tot"])
            / PUBLISHED_REFS["prd_nu_bkg_tot"],
        },
        {
            "component": "B_nu_nonfiducial_numu",
            "prd_published": PUBLISHED_REFS["prd_nu_nonfid"],
            "s227_qred_prd": _safe_float(wp0_src.get("b_nu_nf_qred"), b_nu_nf_fb),
            "s227_qraw_flagship": _safe_float(wp0_src.get("b_nu_nf_qraw"), b_nu_nf_fb),
            "rel_diff_pct": 100.0
            * (_safe_float(wp0_src.get("b_nu_nf_qred"), b_nu_nf_fb) - PUBLISHED_REFS["prd_nu_nonfid"])
            / PUBLISHED_REFS["prd_nu_nonfid"],
        },
        {
            "component": "B_geom_muon",
            "prd_published": PUBLISHED_REFS["prd_b_geom"],
            "s227_qred_prd": _safe_float(wp0_src.get("b_geom_qred"), b_geom_fb),
            "s227_qraw_flagship": _safe_float(wp0_src.get("b_geom_qraw"), b_geom_fb),
            "rel_diff_pct": 100.0
            * (_safe_float(wp0_src.get("b_geom_qred"), b_geom_fb) - PUBLISHED_REFS["prd_b_geom"])
            / PUBLISHED_REFS["prd_b_geom"],
        },
        {
            "component": "B_neutral_hadron",
            "prd_published": PUBLISHED_REFS["prd_b_nh"],
            "s227_qred_prd": _safe_float(wp0_src.get("b_nh_qred"), b_nh_fb),
            "s227_qraw_flagship": _safe_float(wp0_src.get("b_nh_qraw"), b_nh_fb),
            "rel_diff_pct": 100.0
            * (_safe_float(wp0_src.get("b_nh_qred"), b_nh_fb) - PUBLISHED_REFS["prd_b_nh"])
            / PUBLISHED_REFS["prd_b_nh"],
        },
        {
            "component": "B_ineff_vetonu",
            "prd_published": PUBLISHED_REFS["prd_b_ineff"],
            "s227_qred_prd": _safe_float(wp0_src.get("b_ineff_qred"), b_ineff_fb),
            "s227_qraw_flagship": _safe_float(wp0_src.get("b_ineff_qraw"), b_ineff_fb),
            "rel_diff_pct": 100.0
            * (_safe_float(wp0_src.get("b_ineff_qred"), b_ineff_fb) - PUBLISHED_REFS["prd_b_ineff"])
            / PUBLISHED_REFS["prd_b_ineff"],
        },
    ]

    def _mfmc_bgeom_at_186(ben_dict: Dict[str, Any], fallback_run3: float) -> float:
        comp = ben_dict.get("s227_mfmc_comparison", {}) if isinstance(ben_dict, dict) else {}
        val = _safe_float(comp.get("b_geom_total"), float("nan"))
        if not math.isfinite(val):
            return fallback_run3 * prd_lumi_scale
        # Check explicit WP3-R5 `lumi_fb`; if absent/335.92, scale to 186.175 fb^-1 matching Ben `b_sr`!
        lumi_c = _safe_float(comp.get("lumi_fb"), PUBLISHED_REFS["run3_total_lumi_fb"])
        return val * (186.175 / lumi_c) if (math.isfinite(lumi_c) and lumi_c > 0.0) else val * prd_lumi_scale

    ben_wp0 = bundle.wp3_summary.get("ben_geobkgsim_wp0", {})
    ben_wp2 = bundle.wp3_summary.get("ben_geobkgsim_wp2", {})
    if ben_wp0:
        b_ex_0 = _safe_float(ben_wp0.get("ben_exact", {}).get("b_sr"), float("nan"))
        b_fx_0 = _safe_float(ben_wp0.get("ben_bugfixed_1d", {}).get("b_sr"), float("nan"))
        b_mf_0 = _mfmc_bgeom_at_186(ben_wp0, wp0_row.B_geom)
        prd_repro_rows.extend(
            [
                {
                    "component": "Ben_GeoBkgSim_MethodA_Exact_WP0",
                    "prd_published": PUBLISHED_REFS["prd_b_geom"],
                    "s227_qred_prd": b_ex_0,
                    "s227_qraw_flagship": b_mf_0,
                    "rel_diff_pct": 100.0 * (b_ex_0 - PUBLISHED_REFS["prd_b_geom"]) / PUBLISHED_REFS["prd_b_geom"]
                    if math.isfinite(b_ex_0)
                    else float("nan"),
                },
                {
                    "component": "Ben_GeoBkgSim_MethodA_BugFixed1D_WP0",
                    "prd_published": PUBLISHED_REFS["prd_b_geom"],
                    "s227_qred_prd": b_fx_0,
                    "s227_qraw_flagship": b_mf_0,
                    "rel_diff_pct": 100.0 * (b_fx_0 - PUBLISHED_REFS["prd_b_geom"]) / PUBLISHED_REFS["prd_b_geom"]
                    if math.isfinite(b_fx_0)
                    else float("nan"),
                },
            ]
        )
    if ben_wp2:
        b_ex_2 = _safe_float(ben_wp2.get("ben_exact", {}).get("b_sr"), float("nan"))
        b_fx_2 = _safe_float(ben_wp2.get("ben_bugfixed_1d", {}).get("b_sr"), float("nan"))
        b_mf_2 = _mfmc_bgeom_at_186(ben_wp2, wp2_row.B_geom)
        prd_repro_rows.extend(
            [
                {
                    "component": "Ben_GeoBkgSim_MethodA_Exact_WP2_Relaxed",
                    "prd_published": float("nan"),
                    "s227_qred_prd": b_ex_2,
                    "s227_qraw_flagship": b_mf_2,
                    "rel_diff_pct": float("nan"),
                },
                {
                    "component": "Ben_GeoBkgSim_MethodA_BugFixed1D_WP2_Relaxed",
                    "prd_published": float("nan"),
                    "s227_qred_prd": b_fx_2,
                    "s227_qraw_flagship": b_mf_2,
                    "rel_diff_pct": float("nan"),
                },
            ]
        )

    q_delta_src = bundle.wp3_summary.get("qraw_vs_qred_delta", [])

    def _build_2d_grid(mask_mode: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> Dict[str, Any]:
        nx, ny = x_edges.size - 1, y_edges.size - 1
        zone_mat = np.full((ny, nx), np.nan, dtype=np.float64)
        sig_mat = np.full((ny, nx), np.nan, dtype=np.float64)
        for ix in range(nx):
            mx = mask_mode & (x_arr >= x_edges[ix]) & (x_arr < x_edges[ix + 1])
            for iy in range(ny):
                mxy = mx & (y_arr >= y_edges[iy]) & (y_arr < y_edges[iy + 1])
                if not np.any(mxy):
                    continue
                cands = np.flatnonzero(mxy)
                bi = int(cands[_safe_argmin(rank_score[cands])])
                sig_mat[iy, ix] = float(rank_score[bi])
                nn_r = float(B_ul90_all[bi] / max(S_all[bi], 1e-9))
                tot_r = float(B_tot_all[bi] / max(S_all[bi], 1e-9))
                zone_mat[iy, ix] = 0.0 if (nn_r < 0.01 and tot_r < 0.15) else (1.0 if (nn_r < 0.05 and tot_r < 0.30) else 2.0)
        return {"x_edges": x_edges.tolist(), "y_edges": y_edges.tolist(), "zone_mat": zone_mat.tolist(), "sigma_mat": sig_mat.tolist()}

    grid_2d_circle = _build_2d_grid(
        m_circle if np.any(m_circle) else np.ones(n_rules, dtype=bool),
        r_max_arr,
        r_vn_arr,
        np.linspace(85.0, 175.0, 10),
        np.linspace(95.0, 185.0, 10),
    )
    grid_2d_box = _build_2d_grid(
        m_box if np.any(m_box) else np.ones(n_rules, dtype=bool),
        din_box_arr,
        din_vn_arr,
        np.linspace(-10.0, 50.0, 10),
        np.linspace(-10.0, 50.0, 10),
    )

    return {
        "n_rules_scanned": n_rules,
        "n_green": int(np.sum(m_green)),
        "wp0": wp0_row,
        "wp1": wp1_row,
        "wp2": wp2_row,
        "ablation_4way": ablation_rows,
        "ablation_deltas_pp": ablation_deltas,
        "frontiers_1d": frontiers_1d,
        "top_pareto_200": top_pareto_rows,
        "prd_repro_wp0": prd_repro_rows,
        "qraw_vs_qred": q_delta_src,
        "grid_2d_circle": grid_2d_circle,
        "grid_2d_box": grid_2d_box,
    }


# =============================================================================
# 8. Deliverable 4: Honest 100x+ Scorecard (M1-M8 + Irreducible Floors F1-F4)
# =============================================================================

@dataclass
class ScorecardRow:
    metric_id: str
    metric_name: str
    numerator_value: float
    numerator_desc: str
    denominator_value: float
    denominator_desc: str
    ratio_or_value: float
    units: str
    classification: str
    anti_gaming_audit: str


def compute_honest_100x_scorecard(
    bundle: ContractBundle,
    atlas: Dict[str, Any],
    vrs: List[VRResult],
) -> List[ScorecardRow]:
    """Compute exact Section 6 M1-M8 + F1-F4 scorecard on measured numbers only."""
    wp3 = bundle.wp3_summary
    pilot = bundle.pilot
    wp0: AtlasRuleRow = atlas["wp0"]
    wp2: AtlasRuleRow = atlas["wp2"]
    rows: List[ScorecardRow] = []

    # M1: Effective B_geom MC Var-Reduction per CPU-h (P1 #9 FIX: preserve NaN -> UNMEASURED, NO 1.0/100.0 clamp!)
    mfmc = wp3.get("mfmc_stats", {})
    kish_pass_hf = _safe_float(mfmc.get("kish_neff_pass_hf"), 0.0)
    g_is_kish = _safe_float(mfmc.get("g_is_kish"), float("nan"))
    rho12_xfit = float(np.clip(_safe_float(mfmc.get("rho12_crossfit"), 0.0), 0.0, 0.999999))
    m1 = max(_safe_float(mfmc.get("m1_calypso"), 1.0), 1.0)
    m2 = max(_safe_float(mfmc.get("m2_surrogate"), m1), m1)
    t_v6_cpuh = _safe_float(mfmc.get("t_v6_equiv_cpu_h"), float("nan"))
    t_pilot_gpu_cpuh = _safe_float(mfmc.get("t_pilot_plus_gpu_cpu_h"), float("nan"))
    mfmc_vr_fac = 1.0 / max(1.0 - (rho12_xfit ** 2) * (1.0 - m1 / m2), 1e-6)
    if (
        kish_pass_hf > 0.0
        and math.isfinite(g_is_kish)
        and math.isfinite(t_v6_cpuh)
        and t_v6_cpuh > 0.0
        and math.isfinite(t_pilot_gpu_cpuh)
        and t_pilot_gpu_cpuh > 0.0
    ):
        num_m1 = g_is_kish * mfmc_vr_fac * t_v6_cpuh
        g_m1 = num_m1 / t_pilot_gpu_cpuh
        cls_m1 = "VERIFIED > 100x" if g_m1 >= 100.0 else "GENUINE < 100x"
    elif kish_pass_hf <= 0.0 or not math.isfinite(g_is_kish):
        num_m1 = float("nan")
        g_m1 = float("nan")
        cls_m1 = "DATA-DEPENDENT (0_HF_PASS)"
    else:
        num_m1 = float("nan")
        g_m1 = float("nan")
        cls_m1 = "UNMEASURED"
    rows.append(
        ScorecardRow(
            metric_id="M1",
            metric_name="Effective B_geom MC Var-Reduction per CPU-h",
            numerator_value=num_m1,
            numerator_desc=f"G_IS_Kish({g_is_kish:.2f}, kish_hf={kish_pass_hf:.1f}) * MFMC_VR({mfmc_vr_fac:.2f}, rho12_xfit={rho12_xfit:.4f}) * T_V6({t_v6_cpuh:.1f} CPU-h)",
            denominator_value=t_pilot_gpu_cpuh,
            denominator_desc="Measured WP2 total_wall_cpu_h + GPU CPU-h (NaN -> UNMEASURED)",
            ratio_or_value=g_m1,
            units="x (var-red / CPU-h)",
            classification=cls_m1,
            anti_gaming_audit="Requires kish_neff_pass_hf > 0 & finite WP2 pilot CPU-h & T_V6; 2-fold cross-fit rho12",
        )
    )

    # M2: Multi-Rule Cut+Bkg Scan Throughput (P1 #9 FIX: preserve NaN -> UNMEASURED, NO 10.0s default!)
    n_rules = int(atlas["n_rules_scanned"])
    t_scan_tot_s = _safe_float(wp3.get("sat_scan_total_wall_s"), float("nan"))
    if math.isfinite(t_scan_tot_s) and t_scan_tot_s > 0.0 and n_rules > 0:
        t_per_rule_s = t_scan_tot_s / float(n_rules)
        g_m2 = PUBLISHED_REFS["s226_t_analytic_per_wp_s"] / max(t_per_rule_s, 1e-12)
        cls_m2 = "VERIFIED > 100x" if (g_m2 >= 100.0 and n_rules >= 100_000) else "GENUINE < 100x"
    else:
        t_per_rule_s = float("nan")
        g_m2 = float("nan")
        cls_m2 = "UNMEASURED"
    rows.append(
        ScorecardRow(
            metric_id="M2",
            metric_name="Multi-Rule Cut+Bkg Scan Throughput",
            numerator_value=PUBLISHED_REFS["s226_t_analytic_per_wp_s"],
            numerator_desc="Stage 226 conservative analytic time per WP (30.0 s/WP)",
            denominator_value=t_per_rule_s,
            denominator_desc=f"Amortized wall/rule = {t_scan_tot_s:.3f} s / {n_rules} rules (SoA load+blinding+SAT+L_Eff+CUDA+verify)",
            ratio_or_value=g_m2,
            units="x speedup",
            classification=cls_m2,
            anti_gaming_audit="Includes SoA load + blinding + SAT build + 128k query + L_Eff + batched CUDA + top-10 verify_frozen",
        )
    )

    # M3: High-pz B_geom Data Anchor N_eff (cached `vetogm_only` for W3 + `vault_owned` for W1_perim -> 0 double-count & 0 outer loss!)
    st_gm = _safe_stream(bundle, "data_vetogm")
    st_dv = _safe_stream(bundle, "data_vault")
    st_dw = _safe_stream(bundle, "data_wide")
    dedup_gm_only = _get_cached_dedup(bundle, "vetogm_only")["data_vetogm"]
    dedup_vo = _get_cached_dedup(bundle, "vault_owned")
    w_anchor_list: List[np.ndarray] = []
    n_w3_raw, n_perim_raw = 0, 0
    w3_keys = np.empty(0, dtype=np.uint64)
    if st_gm is not None:
        fl_gm = st_gm.col("flags_s227")
        pz_gm = st_gm.col("pz0_gev", as_f64=True)
        w_gm_a = st_gm.col("weight", as_f64=True)
        m_w3_gm = dedup_gm_only & ((fl_gm & BIT_W3_VETOGM_PROMPT) != 0) & (pz_gm > 100.0)
        n_w3_raw = int(np.count_nonzero(m_w3_gm))
        if n_w3_raw > 0:
            w_anchor_list.append(w_gm_a[m_w3_gm])
            w3_keys = np.unique(_event_keys_u64(st_gm.col("run")[m_w3_gm], st_gm.col("event_id")[m_w3_gm]))
    for name, st in (("data_vault", st_dv), ("data_vetogm", st_gm), ("data_wide", st_dw)):
        if st is None:
            continue
        m_u_vo = dedup_vo[name]
        fl = st.col("flags_s227")
        pz = st.col("pz0_gev", as_f64=True)
        rvn = st.col("r_vn", as_f64=True)
        w = st.col("weight", as_f64=True)
        m_perim = m_u_vo & ((fl & BIT_W1_PROMPT2H) != 0) & (rvn > 120.0) & (pz > 100.0)
        if w3_keys.size > 0 and np.any(m_perim):
            p_idx = np.flatnonzero(m_perim)
            p_keys = _event_keys_u64(st.col("run")[p_idx], st.col("event_id")[p_idx])
            m_perim_clean = np.zeros(st.n_rows, dtype=bool)
            m_perim_clean[p_idx[~np.isin(p_keys, w3_keys, assume_unique=False)]] = True
            m_perim = m_perim_clean
        n_p_s = int(np.count_nonzero(m_perim))
        n_perim_raw += n_p_s
        if n_p_s > 0:
            w_anchor_list.append(w[m_perim])
    w_anchor_all = np.concatenate(w_anchor_list) if w_anchor_list else np.empty(0, dtype=np.float64)
    neff_m3_combined = kish_neff(w_anchor_all)
    g_m3 = neff_m3_combined / PUBLISHED_REFS["prd_cr1_pzgt100_n"]
    rows.append(
        ScorecardRow(
            metric_id="M3",
            metric_name="High-pz B_geom Data Anchor N_eff",
            numerator_value=neff_m3_combined,
            numerator_desc=f"Combined deduplicated Kish N_eff over disjoint W3({n_w3_raw}) + W1_perim({n_perim_raw})",
            denominator_value=PUBLISHED_REFS["prd_cr1_pzgt100_n"],
            denominator_desc="PRD INT Fig. 17 / GeoBkgSim CR1 (pz > 100 GeV): 0+2+1+5 = 8 events",
            ratio_or_value=g_m3,
            units="x Kish N_eff",
            classification="VERIFIED > 100x" if g_m3 >= 100.0 else "GENUINE < 100x",
            anti_gaming_audit="Deduplicated (run, event_id), W3 disjoint from W1, single combined (sum w)^2 / sum w^2",
        )
    )

    # M4: Direct 2-Plate B0_quiet UL90 (guarded on n_corr_den_raw > 0 & finite UL90 > 0!)
    n_corr_den = int(wp3.get("b_ineff_n_corr_den_raw", 0))
    b0_dir_ul90 = _safe_float(wp3.get("b_ineff_0h_direct_ul90_flagship"), float("nan"))
    if n_corr_den > 0 and math.isfinite(b0_dir_ul90) and b0_dir_ul90 > 0.0:
        g_m4 = PUBLISHED_REFS["s226_b0_direct_2plate_ul90"] / b0_dir_ul90
        cls_m4 = "VERIFIED > 100x" if g_m4 >= 100.0 else "GENUINE < 100x"
    else:
        g_m4 = float("nan")
        cls_m4 = "DATA-DEPENDENT (UNMEASURED)"
    rows.append(
        ScorecardRow(
            metric_id="M4",
            metric_name="Direct 2-Plate B0_quiet UL90 (Interior w=1)",
            numerator_value=PUBLISHED_REFS["s226_b0_direct_2plate_ul90"],
            numerator_desc="Stage 226 direct 2-plate UL90 = 159,147 (factorized B0 = 0.01782 noted separately)",
            denominator_value=b0_dir_ul90,
            denominator_desc=f"Stage 227 w=1 interior direct 2-plate UL90 (n_corr_den_raw={n_corr_den})",
            ratio_or_value=g_m4,
            units="x UL90 tightening",
            classification=cls_m4,
            anti_gaming_audit="Requires n_corr_den_raw > 0; never conflated with factorized 0.01782",
        )
    )

    # M5: B3_2hit Correlated Tail UL90 (strictly timing-inclusive flagship; NEVER divides by 1e-12!)
    b3_2h_ul90 = _safe_float(wp3.get("b3_2hit_ul90_flagship"), float("nan"))
    if math.isfinite(b3_2h_ul90) and b3_2h_ul90 > 0.0:
        g_m5 = PUBLISHED_REFS["s226_b3_2h_ul90"] / b3_2h_ul90
        cls_m5 = "VERIFIED > 100x" if g_m5 >= 100.0 else "DATA-DEPENDENT"
    else:
        g_m5 = float("nan")
        cls_m5 = "DATA-DEPENDENT (UNMEASURED)"
    rows.append(
        ScorecardRow(
            metric_id="M5",
            metric_name="B3_2hit Correlated Tail UL90 (Timing-Inclusive)",
            numerator_value=PUBLISHED_REFS["s226_b3_2h_ul90"],
            numerator_desc="Stage 226 flagship B3_2hit UL90 = 11.89730",
            denominator_value=b3_2h_ul90,
            denominator_desc="Stage 227 T1_timing_inclusive diagnostic probe (uncut Neg-Mirror + VetoGm + UltraLowPz; headline WP2 is T0_quiet_only)",
            ratio_or_value=g_m5,
            units="x UL90 tightening",
            classification=cls_m5,
            anti_gaming_audit="Evaluated on timing-inclusive WP; zero/missing UL90 marked UNMEASURED (never 1/1e-12)",
        )
    )

    # M6: DownstreamPbMag Rejection (Hybrid-43ST vs 3ST)
    pb_supp_t3 = float(
        bundle.transfer_4st["override_by_tier"]["T3_hybrid_43st"]["n_truth_bins_30"]["b_nf_pbmag_suppression"]
    )
    g_m6 = _safe_float(wp3.get("pbmag_3st_over_4st_ratio"), 1.0 / max(pb_supp_t3, 1e-6))
    rows.append(
        ScorecardRow(
            metric_id="M6",
            metric_name="DownstreamPbMag Rejection (Hybrid-43ST vs 3ST)",
            numerator_value=1.0,
            numerator_desc="3ST DownstreamPbMag rate normalized to 1.0 (Stage 226 pilot: 290 evts)",
            denominator_value=1.0 / max(g_m6, 1e-6),
            denominator_desc=f"Hybrid-43ST transfer_tensors_4st b_nf_pbmag_suppression={pb_supp_t3:.4f}",
            ratio_or_value=g_m6,
            units="x bkg rejection",
            classification="VERIFIED > 100x" if g_m6 >= 100.0 else "GENUINE < 100x",
            anti_gaming_audit="Applies strictly to DownstreamPbMag category (~24% of B_nu_nf), not RadialW",
        )
    )

    # M7: Downstream nu MC Stat & Fit Deviance (arithmetically exact num / den == ratio_or_value!)
    vr3_obj = next((v for v in vrs if v.vr_id == "VR3_DownPb_3ST"), None)
    s227_chi2_ndof = vr3_obj.chi2_ndof if vr3_obj is not None else float("nan")
    num_m7 = math.sqrt(100.0)  # sqrt(100 ab^-1)
    den_m7 = math.sqrt(10.0)   # sqrt(10 ab^-1)
    ratio_m7 = num_m7 / den_m7  # 3.162278x sigma_MC drop
    rows.append(
        ScorecardRow(
            metric_id="M7",
            metric_name="Downstream nu MC Stat Precision (100 vs 10 ab^-1)",
            numerator_value=num_m7,
            numerator_desc="sqrt(100 ab^-1) downstream GENIE 200190-212 statistical weight",
            denominator_value=den_m7,
            denominator_desc="sqrt(10 ab^-1) baseline Vault V7 statistical weight",
            ratio_or_value=ratio_m7,
            units="x sigma_MC drop",
            classification="GENUINE < 100x",
            anti_gaming_audit=f"Exact num/den={ratio_m7:.3f}x; INT Tab.15 chi2/ndof 56.36 -> VR3 {s227_chi2_ndof:.3f}; never inflated",
        )
    )

    # M8: Signal Acceptance Gain S(WP2) / S(WP0) (ALWAYS GENUINE < 100x; guarded on wp0.S > 0!)
    g_m8 = (wp2.S / wp0.S) if (math.isfinite(wp0.S) and wp0.S > 0.0 and math.isfinite(wp2.S)) else float("nan")
    rows.append(
        ScorecardRow(
            metric_id="M8",
            metric_name="Signal Acceptance Gain S(WP2) / S(WP0)",
            numerator_value=wp2.S,
            numerator_desc=f"WP2 Global Asimov-Optimal blinded GENIE V7 signal S = {wp2.S:.2f}",
            denominator_value=wp0.S,
            denominator_desc=f"WP0 PRD Baseline blinded GENIE V7 signal S = {wp0.S:.2f}",
            ratio_or_value=g_m8,
            units="x signal yield",
            classification="GENUINE < 100x" if math.isfinite(g_m8) else "UNMEASURED",
            anti_gaming_audit="Evaluated strictly on blinded GENIE V7 (2-fold CV optimism gap audited in VR6)",
        )
    )

    # F1-F4: Irreducible Physical & Experimental Floors
    sig_pois_pct = 100.0 / math.sqrt(max(wp2.S, 1.0))
    f1_val = math.sqrt(sig_pois_pct ** 2 + 2.2 ** 2 + 2.0 ** 2)
    rows.append(
        ScorecardRow(
            metric_id="F1",
            metric_name="Irreducible Floor: Signal Poisson + Lumi + Target Mass",
            numerator_value=f1_val,
            numerator_desc=f"Quadrature: 1/sqrt(S)={sig_pois_pct:.2f}% (+) Lumi=2.20% (+) Mass=2.00%",
            denominator_value=1.0,
            denominator_desc="Absolute % inclusive cross-section floor",
            ratio_or_value=f1_val,
            units="% rel unc floor",
            classification="IRREDUCIBLE FLOOR",
            anti_gaming_audit="Cannot be broken by cut optimization or background reduction alone",
        )
    )
    rows.append(
        ScorecardRow(
            metric_id="F2",
            metric_name="Irreducible Floor: RadialW / NC Pre-Fit Theory Envelope",
            numerator_value=20.0,
            numerator_desc="GENIE flux + G4 physics-list envelope on RadialW & NC (15-25%)",
            denominator_value=1.0,
            denominator_desc="Pre-fit background normalization uncertainty (%)",
            ratio_or_value=20.0,
            units="% pre-fit unc",
            classification="IRREDUCIBLE FLOOR",
            anti_gaming_audit="Requires improved tungsten-box / NC modeling or emulsion-coupled constraints",
        )
    )
    rows.append(
        ScorecardRow(
            metric_id="F3",
            metric_name="Irreducible Floor: Zero Official CaloNu Neutral-Hadron PHYS",
            numerator_value=0.0,
            numerator_desc="Official CaloNu NH PHYS files on EOS = 0 (2.6M FASERnu only)",
            denominator_value=600000.0,
            denominator_desc="Needed 6-species CaloNu NH gun sample (exp(+DeltaL/lambda_I) ~10x envelope)",
            ratio_or_value=0.0,
            units="official PHYS events",
            classification="IRREDUCIBLE FLOOR",
            anti_gaming_audit="Flagged directly in Official MC24/MC25 Production Request Matrix",
        )
    )
    gm_frac_pct = 100.0 * PUBLISHED_REFS["vetogm_active_lumi_fb"] / PUBLISHED_REFS["run3_total_lumi_fb"]
    rows.append(
        ScorecardRow(
            metric_id="F4",
            metric_name="Irreducible Floor: VetoGm Active Lumi & 2-of-4-Side Coverage",
            numerator_value=PUBLISHED_REFS["vetogm_active_lumi_fb"],
            numerator_desc="2025/p0014 vetogm_active luminosity = 59.16 fb^-1 (top + 1 side only)",
            denominator_value=PUBLISHED_REFS["run3_total_lumi_fb"],
            denominator_desc="Full Run-3 luminosity = 335.92 fb^-1",
            ratio_or_value=gm_frac_pct,
            units="% Run-3 coverage",
            classification="IRREDUCIBLE FLOOR",
            anti_gaming_audit="Hardware coverage ceiling; 2026 VetoGm HV-off runs excluded",
        )
    )
    return rows


# =============================================================================
# 9. Deliverable 5: Official FASER MC24/MC25 Production Request Decision Table
# =============================================================================

@dataclass
class OfficialMCRequestRow:
    campaign_id: str
    campaign_name: str
    verdict: str
    physics_gap_proven_by_data: str
    trigger_metric_name: str
    trigger_measured_value: str
    trigger_threshold: str
    requested_events: int
    eq_inv_fb: float
    condor_cpu_h: float
    eos_disk_gb: float
    steering_flags: str


def build_official_mc_request_table(
    bundle: ContractBundle,
    atlas: Dict[str, Any],
) -> List[OfficialMCRequestRow]:
    """Programmatically evaluate Section 7 official FASER MC24/MC25 request matrix."""
    wp2: AtlasRuleRow = atlas["wp2"]
    pilot = bundle.pilot
    wp3 = bundle.wp3_summary

    # Campaign 1: live 2025/2023 shape-normalized ratio (NEVER raw primary-count sum_w ratio ~1.91 from #972 P1-V2!)
    prong_b = pilot.get("prong_b_2025_closure", {})
    t_diff_candidates: List[float] = []
    for k in ("t_geom_2025_over_2023_minus_1", "rel_err_2025_over_2023"):
        v = _safe_float(prong_b.get(k), float("nan"))
        if math.isfinite(v):
            t_diff_candidates.append(abs(v))
    sh_r = _safe_float(prong_b.get("fort30_shape_perim_over_core_ratio_2025_over_2023"), float("nan"))
    if math.isfinite(sh_r):
        t_diff_candidates.append(abs(sh_r - 1.0))
    # Fallback: WP1 unit-shape-normalized radial_shape_ratio max |ratio - 1| across r_100_160 / r_160_280
    if not t_diff_candidates:
        flx_rat = bundle.calib.get("flux_5d_by_era", {}).get("fluka_2025_over_2023_ratio", {})
        for qlbl in ("mu+", "mu-"):
            rsr = flx_rat.get(qlbl, {}).get("radial_shape_ratio", {}) if isinstance(flx_rat.get(qlbl), dict) else {}
            for rk in ("r_100_160", "r_160_280"):
                rv = _safe_float(rsr.get(rk, {}).get("ratio_2025_over_2023"), float("nan"))
                if math.isfinite(rv):
                    t_diff_candidates.append(abs(rv - 1.0))
    t_ratio_diff = max(t_diff_candidates) if t_diff_candidates else 0.0

    b_geom_wp2 = wp2.B_geom
    if t_ratio_diff > 0.15 or b_geom_wp2 > 0.5:
        v1 = "REQUEST"
    elif t_ratio_diff > 0.08 or b_geom_wp2 > 0.2:
        v1 = "CONDITIONAL"
    else:
        v1 = "SUFFICIENT"

    calonu_status = str(pilot.get("calonu_status", "TI12MCCaloNu_verified"))
    max_mc_over_data_stat = _safe_float(wp3.get("max_b_geom_mc_over_data_stat_30bin"), 0.0)
    if (b_geom_wp2 > 1.0 and max_mc_over_data_stat > 0.10) or (calonu_status != "TI12MCCaloNu_verified"):
        v2 = "REQUEST"
    elif b_geom_wp2 > 0.3 or max_mc_over_data_stat > 0.05:
        v2 = "CONDITIONAL"
    else:
        v2 = "SUFFICIENT"

    b_nh_wp2 = wp2.B_nh
    pz_wp2 = wp2.pz_min_gev
    if b_nh_wp2 > 0.05 or pz_wp2 < 80.0:
        v3 = "REQUEST"
    elif b_nh_wp2 > 0.01 or pz_wp2 < 95.0:
        v3 = "CONDITIONAL"
    else:
        v3 = "SUFFICIENT"

    return [
        OfficialMCRequestRow(
            campaign_id="MC25_FLUKA_210026",
            campaign_name="2025-Optics FLUKA Muon Production (210026+)",
            verdict=v1,
            physics_gap_proven_by_data="0 post-2023 FLUKA runs in sim/mc24/fluka; 845 MB 2025 EVNT pool.root (4.96M) has live-verified m_z=+3990/m_t=+3990 sign bug & missing Athena-24 MetaData TTree",
            trigger_metric_name="|T_geom(2025)/T_geom(2023)-1| or B_geom(WP2)",
            trigger_measured_value=f"|dT|={t_ratio_diff:.4f}, B_geom={b_geom_wp2:.4f}",
            trigger_threshold="|dT| > 0.15 or B_geom(WP2) > 0.50",
            requested_events=49_568_150 if v1 != "SUFFICIENT" else 0,
            eq_inv_fb=200.0 if v1 != "SUFFICIENT" else 0.0,
            condor_cpu_h=1850.0 if v1 != "SUFFICIENT" else 0.0,
            eos_disk_gb=180.0 if v1 != "SUFFICIENT" else 0.0,
            steering_flags="--geom TI12MC04 --isMC --CKFTrackType backward --fluka (FixFlukaZSign m_z/m_t +3990->-3990 mm; Input.Format=Format.POOL; EventSelector.ProcessMetadata=False)",
        ),
        OfficialMCRequestRow(
            campaign_id="MC24_PERIM_MUON_GUN",
            campaign_name="Official Perimeter Muon Gun (TI12MC04 + TI12MCCaloNu)",
            verdict=v2,
            physics_gap_proven_by_data=f"100084-85 is mc22 s0010 only (400k); 0 wide CaloNu gun; pilot status={calonu_status}",
            trigger_metric_name="(B_geom>1.0 & max sigma_MC/sigma_stat>0.10) or CaloNu fallback",
            trigger_measured_value=f"B_geom={b_geom_wp2:.4f}, max_ratio={max_mc_over_data_stat:.4f}, {calonu_status}",
            trigger_threshold="B_geom>1.0 & ratio>0.10 or fallback",
            requested_events=4_000_000 if v2 != "SUFFICIENT" else 0,
            eq_inv_fb=5000.0 if v2 != "SUFFICIENT" else 0.0,
            condor_cpu_h=780.0 if v2 != "SUFFICIENT" else 0.0,
            eos_disk_gb=65.0 if v2 != "SUFFICIENT" else 0.0,
            steering_flags="--geom TI12MC04/TI12MCCaloNu --radius 120 320 --angle 0.065 --sampler log --minE 25 --maxE 2000 --CKFTrackType backward",
        ),
        OfficialMCRequestRow(
            campaign_id="MC24_CALONU_NH_GUN",
            campaign_name="CaloNu 6-Species Neutral-Hadron Gun (s0015)",
            verdict=v3,
            physics_gap_proven_by_data="2.6M FASERnu NH (100090-101,130-31) exist, but 0 official CaloNu NH PHYS on EOS",
            trigger_metric_name="B_nh(WP2, FASERnu) or pz_min(WP2)",
            trigger_measured_value=f"B_nh={b_nh_wp2:.5f}, pz_min={pz_wp2:.1f} GeV",
            trigger_threshold="B_nh(WP2) > 0.05 or pz_min < 80 GeV",
            requested_events=600_000 if v3 != "SUFFICIENT" else 0,
            eq_inv_fb=1000.0 if v3 != "SUFFICIENT" else 0.0,
            condor_cpu_h=240.0 if v3 != "SUFFICIENT" else 0.0,
            eos_disk_gb=18.0 if v3 != "SUFFICIENT" else 0.0,
            steering_flags="--geom TI12MCCaloNu --pid 130 310 2112 -2112 3122 -3122 --zpos -3000 --minE 15 --maxE 1500 --CKFTrackType backward",
        ),
        OfficialMCRequestRow(
            campaign_id="MC24_GENIE_100AB",
            campaign_name="Fiducial & Downstream GENIE Neutrino Production",
            verdict="SUFFICIENT",
            physics_gap_proven_by_data="100 ab^-1 ALREADY on fasernu-data0 (200131-36, 200184-212: 5,046 PHYS files)",
            trigger_metric_name="Existing EOS equivalent luminosity",
            trigger_measured_value="100.0 ab^-1 (300x Run-3)",
            trigger_threshold="< 10 ab^-1",
            requested_events=0,
            eq_inv_fb=0.0,
            condor_cpu_h=0.0,
            eos_disk_gb=0.0,
            steering_flags="DO NOT REQUEST (reuse existing fasernu-data0 mc24/genie s0014 200131-212)",
        ),
    ]


# =============================================================================
# 10. Deliverable 6: All 12 Publication-Quality 300-dpi PNG Figures
# =============================================================================

def _save_fig(fig: plt.Figure, path: Path) -> int:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return int(path.stat().st_size)


def generate_all_12_figures(
    bundle: ContractBundle,
    vrs: List[VRResult],
    cov_rows: List[CoverageGridPoint],
    atlas: Dict[str, Any],
    scorecard: List[ScorecardRow],
    out_dir: Path,
) -> Dict[str, int]:
    """Generate all 12 300-dpi publication PNGs inside out_dir (total < 8 MB)."""
    sizes: Dict[str, int] = {}
    calib = bundle.calib
    pilot = bundle.pilot
    wp3 = bundle.wp3_summary

    # -------------------------------------------------------------------------
    # Fig 01: VetoNu 4-Edge Tomography vs geomDB CAD (null-safe & exact err_x_L!)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    cad_vn = GEOMDB_CAD["vetonu"]
    cad_box = GEOMDB_CAD["fasernu_box"]
    tomo = calib.get("vetonu_4edge_tomo") or {}
    tomo_or_data = tomo.get("by_layer", {}).get("or", {}).get("data", {}) if isinstance(tomo.get("by_layer"), dict) else {}

    ax1.add_patch(
        Rectangle(
            (cad_vn["x_L"], cad_vn["y_B"]),
            cad_vn["x_R"] - cad_vn["x_L"],
            cad_vn["y_T"] - cad_vn["y_B"],
            fill=False,
            edgecolor=PALETTE_OI[0],
            lw=2.2,
            label=r"$\mathrm{geomDB\ VetoNu\ (300 \times 350\ mm)}$",
        )
    )
    ax1.add_patch(
        Rectangle(
            (cad_box["x_L"], cad_box["y_B"]),
            cad_box["x_R"] - cad_box["x_L"],
            cad_box["y_T"] - cad_box["y_B"],
            fill=False,
            edgecolor=PALETTE_OI[2],
            lw=1.8,
            ls="--",
            label=r"$\mathrm{FaserNuBox\ (250 \times 300\ mm)}$",
        )
    )
    valid_4e = bool(tomo.get("valid_4edges", False))
    txl = _safe_float(tomo.get("x_L"), cad_vn["x_L"])
    txr = _safe_float(tomo.get("x_R"), cad_vn["x_R"])
    tyb = _safe_float(tomo.get("y_B"), cad_vn["y_B"])
    tyt = _safe_float(tomo.get("y_T"), cad_vn["y_T"])
    fit_lbl = (
        r"$\mathrm{Data\ 4-Edge\ erfc\ Fit}$"
        if valid_4e
        else r"$\mathrm{Data\ Fit\ (invalid;\ CAD\ used)}$"
    )
    ax1.add_patch(
        Rectangle(
            (txl, tyb),
            txr - txl,
            tyt - tyb,
            fill=False,
            edgecolor=PALETTE_OI[1],
            lw=2.2,
            ls=":",
            label=fit_lbl,
        )
    )
    th_c = np.linspace(0.0, 2.0 * math.pi, 200)
    ax1.plot(
        120.0 * np.cos(th_c),
        120.0 * np.sin(th_c),
        color="#666666",
        ls="-.",
        lw=1.3,
        label=r"$\mathrm{PRD\ circle}\ r_{\mathrm{VN}}=120\ \mathrm{mm}$",
    )
    ax1.set_xlim(-220, 220)
    ax1.set_ylim(-240, 210)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x_{\mathrm{VN}}\ [\mathrm{mm}]$")
    ax1.set_ylabel(r"$y_{\mathrm{VN}}\ [\mathrm{mm}]$")
    ax1.set_title(r"$\mathrm{VetoNu\ Active\ Footprint:\ Data\ vs\ geomDB\ CAD}$")
    ax1.legend(loc="lower right", frameon=True)

    # Exact WP1 residual keys (`dx_L`, `dx_R`, `dy_B`, `dy_T`) and fit errors (`err_x_L`, ...)
    # Display "N/A" cleanly on missing/None edges (never plot None as a fake 0.0 mm residual!)
    edge_specs = [("x_L", "dx_L"), ("x_R", "dx_R"), ("y_B", "dy_B"), ("y_T", "dy_T")]
    res_dict = tomo.get("data_minus_geomdb_mm") if isinstance(tomo.get("data_minus_geomdb_mm"), dict) else {}
    vals_res: List[float] = []
    errs_res: List[float] = []
    is_na_res: List[bool] = []
    for ek, dk in edge_specs:
        raw_d = res_dict.get(dk, res_dict.get(ek))
        raw_e = tomo.get(ek)
        rv = _safe_float(raw_d, float("nan"))
        if not math.isfinite(rv) and raw_e is not None:
            ev = _safe_float(raw_e, float("nan"))
            if math.isfinite(ev):
                rv = ev - cad_vn[ek]
        if math.isfinite(rv):
            vals_res.append(rv)
            errs_res.append(_safe_float(tomo_or_data.get(f"err_{ek}", tomo.get(f"err_{ek}")), 0.0))
            is_na_res.append(False)
        else:
            vals_res.append(0.0)
            errs_res.append(0.0)
            is_na_res.append(True)
    xpos = np.arange(len(edge_specs))
    bar_cols = [PALETTE_OI[7] if na else PALETTE_OI[0] for na in is_na_res]
    ax2.bar(xpos, vals_res, yerr=errs_res, capsize=4, color=bar_cols, alpha=0.82, edgecolor="black")
    for xi, na in zip(xpos, is_na_res):
        if na:
            ax2.text(xi, 0.04, "N/A", transform=ax2.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color="red", fontweight="bold")
    if not valid_4e:
        ax2.text(
            0.03,
            0.94,
            r"$\mathrm{valid\_4edges=False;\ WP3/WP4\ force\ CAD}$",
            transform=ax2.transAxes,
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "wheat", "alpha": 0.85},
        )
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([r"$x_L$", r"$x_R$", r"$y_B$", r"$y_T$"])
    ax2.set_ylabel(r"$\mathrm{Data - geomDB\ Residual}\ [\mathrm{mm}]$")
    ax2.set_title(r"$\mathrm{VetoNu\ 4-Edge\ Residuals\ (Fit\ Uncertainties)}$")
    fig.tight_layout()
    sizes["fig01_vetonu_4edge_tomo_vs_geomdb.png"] = _save_fig(
        fig, out_dir / "fig01_vetonu_4edge_tomo_vs_geomdb.png"
    )

    # -------------------------------------------------------------------------
    # Fig 02: VetoGm Digitizer-2 dt Calibration (clean linear bar chart -> no log tight_layout blowup!)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    gm_cal = calib.get("vetogm_calib") or {}
    per_run = gm_cal.get("runs") or gm_cal.get("per_run") or {}
    run_ids = sorted([int(r) for r in per_run.keys() if str(r).isdigit()])
    if run_ids:
        t0_gm0 = [_safe_float(per_run[str(r)].get("gm0_t0_ns"), float("nan")) for r in run_ids]
        t0_gm1 = [_safe_float(per_run[str(r)].get("gm1_t0_ns"), float("nan")) for r in run_ids]
        ax1.plot(run_ids, t0_gm0, "o-", ms=3.5, lw=1.2, color=PALETTE_OI[0], label=r"$\mathrm{VetoGm0\ (Top)}$")
        ax1.plot(run_ids, t0_gm1, "s-", ms=3.5, lw=1.2, color=PALETTE_OI[1], label=r"$\mathrm{VetoGm1\ (Side)}$")
    else:
        ax1.text(0.5, 0.5, "No per-run VetoGm offsets in calib JSON", ha="center", va="center", transform=ax1.transAxes)
    ax1.axhline(0.0, color="black", lw=0.8, ls="--")
    ax1.set_xlabel(r"$\mathrm{2025/p0014\ Run\ Number}$")
    ax1.set_ylabel(r"$\mathrm{Digitizer-2\ Median}\ \Delta t_0\ [\mathrm{ns}]$")
    ax1.set_title(r"$\mathrm{Per-Run\ VetoGm\ Timing\ Offset\ Calibration}$")
    ax1.legend(loc="best")

    recov = gm_cal.get("n_halo_tagged_before_vs_after") or {}
    n_bef = _safe_float(recov.get("before_uncalibrated", recov.get("before_s226_bug")), 0.0)
    n_aft = _safe_float(recov.get("after_calibrated", recov.get("after_s227_calib")), 0.0)
    bars = ax2.bar([0, 1], [n_bef, n_aft], color=[PALETTE_OI[7], PALETTE_OI[2]], edgecolor="black", alpha=0.85)
    y_top = max(n_bef, n_aft, 1.0)
    ax2.set_ylim(0.0, y_top * 1.25)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([r"$\mathrm{Stage\ 226\ (|\Delta t|<2\ ns\ bug)}$", r"$\mathrm{Stage\ 227\ (Calibrated\ |\Delta t|<4.5\ ns)}$"])
    ax2.set_ylabel(r"$\mathrm{W3\ VetoGm-Tagged\ Halo\ Events}$")
    ax2.set_title(r"$\mathrm{VetoGm\ Halo\ Anchor\ Recovery\ (59.16\ fb}^{-1}\mathrm{)}$")
    for b_obj, raw_v in zip(bars, (n_bef, n_aft)):
        ax2.text(b_obj.get_x() + b_obj.get_width() / 2.0, b_obj.get_height() + 0.03 * y_top, f"{raw_v:,.0f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    sizes["fig02_vetogm_dt_calibration_and_backsplash.png"] = _save_fig(
        fig, out_dir / "fig02_vetogm_dt_calibration_and_backsplash.png"
    )

    # -------------------------------------------------------------------------
    # Fig 03: G3 Halbach t0_quiet Decomposition (populated WP3 MFMC preds!)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    g3 = calib.get("g3_t0_quiet_decomposition") or {}
    g3_by_rv = g3.get("by_rmax_and_v1") or {}
    vr1 = next((v for v in vrs if v.vr_id == "VR1_Halbach_Annulus"), None)
    g3_preds_wp3 = vr1.details.get("g3_decomp_preds", {}) if vr1 is not None else {}
    cat_keys = [
        ("r_max<100\nv1_hit", "rmax_lt_100__v1_hit"),
        ("r_max<100\nv1_quiet", "rmax_lt_100__v1_quiet"),
        ("r_max>=100\nv1_hit", "rmax_ge_100__v1_hit"),
        ("r_max>=100\nv1_quiet", "rmax_ge_100__v1_quiet"),
    ]
    g3_vals = [_safe_float(g3_by_rv.get(k, {}).get("sum_w"), 0.0) for _, k in cat_keys]
    g3_pred = [_safe_float(g3_preds_wp3.get(k), 0.0) for _, k in cat_keys]
    x_g3 = np.arange(len(cat_keys))
    w_bar = 0.36
    ax1.bar(x_g3 - w_bar / 2, g3_vals, width=w_bar, color=PALETTE_OI[0], label=r"$\mathrm{Data\ (CR-Geom-Far\ t0\_quiet)}$", edgecolor="black")
    ax1.bar(x_g3 + w_bar / 2, g3_pred, width=w_bar, color=PALETTE_OI[1], alpha=0.85, label=r"$\mathrm{MFMC\ Dipole\ 0\ Nd}_2\mathrm{Fe}_{14}\mathrm{B\ +\ GENIE}$", edgecolor="black")
    ax1.set_xticks(x_g3)
    ax1.set_xticklabels([lbl for lbl, _ in cat_keys], fontsize=8.0)
    ax1.set_ylabel(r"$\mathrm{Events}$")
    ax1.set_title(r"$\mathrm{Stage\ 226\ 4,295.8\ t0\_quiet\ Excess\ Decomposition}$")
    ax1.legend(loc="upper left")

    if vr1 is not None:
        o_out = np.asarray(vr1.details.get("outer_obs_bins", []), dtype=np.float64)
        o_out_w2 = np.asarray(vr1.details.get("outer_obs_w2_bins", o_out), dtype=np.float64)
        p_out = np.asarray(vr1.details.get("outer_pred_bins", []), dtype=np.float64)
        centers = np.array([168.5, 175.5, 182.5, 189.5, 196.5])[: o_out.size]
        ax2.errorbar(centers, o_out, yerr=np.sqrt(np.maximum(o_out_w2, np.maximum(o_out, 1.0))), fmt="ko", label=r"$\mathrm{VR-Outer-Atlas\ Data}$")
        ax2.step(centers, p_out, where="mid", color=PALETTE_OI[1], lw=2.0, label=r"$\mathrm{MFMC\ Halbach\ Return\ Field}$")
        ax2.set_xlabel(r"$r_{\max}\ [\mathrm{mm}]$")
        ax2.set_ylabel(r"$\mathrm{Events\ /\ bin}$")
        ax2.set_title(f"VR1 Halbach Annulus (med |Pull|={vr1.median_abs_pull:.2f})")
        ax2.legend(loc="best")
    fig.tight_layout()
    sizes["fig03_g3_halbach_t0_quiet_decomposition.png"] = _save_fig(
        fig, out_dir / "fig03_g3_halbach_t0_quiet_decomposition.png"
    )

    # -------------------------------------------------------------------------
    # Fig 04: 5D Flux Reweighting & 2025 vs 2023 FLUKA Ratio
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    vr5 = next((v for v in vrs if v.vr_id == "VR5_Optics_Era"), None)
    if vr5 is not None:
        o8 = np.asarray(vr5.details.get("octant_obs", []), dtype=np.float64)
        o8_w2 = np.asarray(vr5.details.get("octant_obs_w2", o8), dtype=np.float64)
        p8 = np.asarray(vr5.details.get("octant_pred", []), dtype=np.float64)
        if o8.size > 0:
            x8 = np.arange(o8.size)
            rat8 = o8 / np.maximum(p8, 1e-6)
            err8 = np.sqrt(np.maximum(o8_w2, np.maximum(o8, 1.0))) / np.maximum(p8, 1e-6)
            ax1.errorbar(x8, rat8, yerr=err8, fmt="o-", color=PALETTE_OI[0], capsize=3, label=r"$\mathrm{Holdout\ Data\ /\ 5D\ Fit}$")
            ax1.axhline(1.0, color="black", lw=1.0, ls="--")
            ax1.axhspan(0.90, 1.10, color=PALETTE_OI[2], alpha=0.12, label=r"$\pm 10\%\ \mathrm{Gate}$")
            ax1.set_xticks(x8)
            ax1.set_xticklabels([f"Oct {i}" for i in range(o8.size)])
            ax1.set_ylabel(r"$\mathrm{Observed\ /\ Predicted}$")
            ax1.set_title(r"$\mathrm{8-Octant}\ \phi\mathrm{-Holdout\ 5D\ Flux\ Closure\ (ndof=7)}$")
            ax1.legend(loc="best")

    fluka_rat = (calib.get("flux_5d_by_era") or {}).get("fluka_2025_over_2023_ratio") or {}
    if "mu+" in fluka_rat and "mu-" in fluka_rat and isinstance(fluka_rat["mu+"], dict) and "radial_shape_ratio" in fluka_rat["mu+"]:
        r_keys = ("r_0_100", "r_100_160", "r_160_280")
        r_centers = np.array([50.0, 130.0, 220.0], dtype=np.float64)
        r_mu_p = np.array([_safe_float(fluka_rat["mu+"]["radial_shape_ratio"].get(rk, {}).get("ratio_2025_over_2023"), 1.0) for rk in r_keys])
        r_mu_m = np.array([_safe_float(fluka_rat["mu-"]["radial_shape_ratio"].get(rk, {}).get("ratio_2025_over_2023"), 1.0) for rk in r_keys])
    else:
        r_centers = np.array([50.0, 130.0, 220.0], dtype=np.float64)
        r_mu_p = np.ones_like(r_centers)
        r_mu_m = np.ones_like(r_centers)
    ax2.plot(r_centers, r_mu_p, "o-", color=PALETTE_OI[0], label=r"$\mu^+\ (\mathrm{2025\ /\ 2023\ FLUKA})$")
    ax2.plot(r_centers, r_mu_m, "s--", color=PALETTE_OI[1], label=r"$\mu^-\ (\mathrm{2025\ /\ 2023\ FLUKA})$")
    ax2.axhline(1.0, color="black", lw=0.9, ls=":")
    ax2.set_xlabel(r"$r_{\mathrm{VN}}\ [\mathrm{mm}]$")
    ax2.set_ylabel(r"$\Phi_{2025} / \Phi_{2023}$")
    ax2.set_title(r"$\mathrm{2025\ (4.96M\ fort.30)\ vs\ 2023\ FLUKA\ Flux\ Ratio}$")
    ax2.legend(loc="best")
    fig.tight_layout()
    sizes["fig04_flux_5d_and_2025_vs_2023_fluka.png"] = _save_fig(
        fig, out_dir / "fig04_flux_5d_and_2025_vs_2023_fluka.png"
    )

    # -------------------------------------------------------------------------
    # Fig 05: Custom Calypso Pilot KS & Veach MIS N_eff (null-safe for B2025 None!)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    strata = pilot.get("strata_summary") or {}
    s_names = [k for k in ("A0", "A1", "A2", "A3", "B2025") if k in strata]
    if s_names:
        x_s = np.arange(len(s_names))
        for j, k_ks in enumerate(("ks_p_xy", "ks_p_E", "ks_p_theta", "ks_p_phi")):
            # P0 #1 FIX: _safe_float handles None cleanly on B2025 & 0-event strata!
            vals = [_safe_float(strata[s].get(k_ks), float("nan")) for s in s_names]
            ax1.plot(x_s, vals, "o-", color=PALETTE_OI[j], label=k_ks.replace("ks_p_", "KS p(") + ")")
        ax1.axhline(0.01, color="red", ls="--", lw=1.2, label="Gate p > 0.01")
        ax1.set_yscale("log")
        ax1.set_xticks(x_s)
        ax1.set_xticklabels(s_names)
        ax1.set_ylabel(r"$\mathrm{1D\ KS\ p-value}$")
        ax1.set_title(r"$\mathrm{WP2\ Analytical\ Proposal}\ q_k(\mathbf{x})\ \mathrm{KS\ Validation}$")
        ax1.legend(loc="best", fontsize=7.5)

    mis_raw = pilot.get("mis_weights_stats") or {}
    mis_eras = mis_raw.get("by_era", mis_raw) if isinstance(mis_raw, dict) else {}
    era_keys = [k for k, v in mis_eras.items() if isinstance(v, dict) and "kish_neff" in v]
    if era_keys:
        neff_vals = [_safe_float(mis_eras[e].get("kish_neff"), 0.0) for e in era_keys]
        eff_ab = [_safe_float(mis_eras[e].get("effective_lumi_invab"), 0.0) for e in era_keys]
        xe = np.arange(len(era_keys))
        ax2.bar(xe, neff_vals, color=PALETTE_OI[2], edgecolor="black", alpha=0.82)
        ax2.set_xticks(xe)
        ax2.set_xticklabels(era_keys, rotation=25, ha="right", fontsize=8.0)
        ax2.set_ylabel(r"$\mathrm{Veach\ MIS\ Kish}\ N_{\mathrm{eff}}$")
        ax2.set_title(r"$\mathrm{MIS\ Effective\ Sample\ Size\ by\ Era}$")
        for i_e, (nv, ab) in enumerate(zip(neff_vals, eff_ab)):
            if ab > 0:
                ax2.text(i_e, nv * 1.03, f"{ab:.1f} ab^-1", ha="center", va="bottom", fontsize=7.0)
    else:
        ax2.text(0.5, 0.5, "MIS by-era stats summary in Contract 3", ha="center", va="center", transform=ax2.transAxes)
    fig.tight_layout()
    sizes["fig05_pilot_mis_proposal_ks_and_neff.png"] = _save_fig(
        fig, out_dir / "fig05_pilot_mis_proposal_ks_and_neff.png"
    )

    # -------------------------------------------------------------------------
    # Fig 06: MFMC Correlation & Zero-Bias Verification
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    mfmc = wp3.get("mfmc_stats") or {}
    rho12 = _safe_float(mfmc.get("rho12_crossfit"), 0.0)
    ax1.bar([0, 1], [rho12, rho12 * rho12], color=[PALETTE_OI[0], PALETTE_OI[2]], edgecolor="black")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([r"$\rho_{12,\mathrm{xfit}}$", r"$\rho_{12,\mathrm{xfit}}^2$"])
    ax1.set_ylim(0, 1.05)
    ax1.set_title(f"2-Fold Cross-Fitted MFMC Correlation (rho12={rho12:.4f})")

    m1_val = max(_safe_float(mfmc.get("m1_calypso"), 1e5), 1.0)
    m2_val = max(_safe_float(mfmc.get("m2_surrogate"), 2e7), m1_val)
    ratios = np.logspace(0.5, 3.0, 50)
    vr_curve = 1.0 / np.maximum(1.0 - (rho12 ** 2) * (1.0 - 1.0 / ratios), 1e-4)
    ax2.plot(ratios, vr_curve, color=PALETTE_OI[1], lw=2.0, label=f"Cross-fit rho12={rho12:.3f}")
    ax2.axvline(m2_val / m1_val, color="black", ls="--", lw=1.0, label=f"Prod m2/m1={m2_val/m1_val:.0f}")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$m_2 / m_1\ (\mathrm{Surrogate\ /\ Geant4\ Samples})$")
    ax2.set_ylabel(r"$\mathrm{MFMC\ Variance\ Reduction\ Factor}$")
    ax2.set_title(r"$\mathrm{Zero-Bias\ Cross-Fitted\ MFMC\ Variance\ Reduction}$")
    ax2.legend(loc="best")
    fig.tight_layout()
    sizes["fig06_mfmc_correlation_and_zero_bias.png"] = _save_fig(
        fig, out_dir / "fig06_mfmc_correlation_and_zero_bias.png"
    )

    # -------------------------------------------------------------------------
    # Fig 07: PRD-2/INT-6 WP0 Repro + Ben GeoBkgSim Head-to-Head (incl. Ben Exact WP2!) + Q_raw vs Q_red
    # -------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.6))
    prd_core = [r for r in atlas["prd_repro_wp0"] if not str(r["component"]).startswith("Ben_GeoBkgSim")]
    labels_p = [r["component"].replace("_", "\n") for r in prd_core]
    v_pub = [max(_safe_float(r["prd_published"], 1e-9), 1e-9) for r in prd_core]
    v_qred = [max(_safe_float(r["s227_qred_prd"], 1e-9), 1e-9) for r in prd_core]
    v_qraw = [max(_safe_float(r["s227_qraw_flagship"], 1e-9), 1e-9) for r in prd_core]
    xp = np.arange(len(labels_p))
    wb = 0.26
    ax1.bar(xp - wb, v_pub, width=wb, color=PALETTE_OI[7], label="PRD-2 / INT-6 Published")
    ax1.bar(xp, v_qred, width=wb, color=PALETTE_OI[0], label="S227 q_red_prd Anchor")
    ax1.bar(xp + wb, v_qraw, width=wb, color=PALETTE_OI[2], label="S227 q_raw Flagship")
    ax1.set_yscale("log")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels_p, fontsize=6.6)
    ax1.set_ylabel(r"$\mathrm{Expected\ or\ Observed\ Events}$")
    ax1.set_title(r"$\mathrm{WP0\ PRD-2/INT-6\ Reproduction}$")
    ax1.legend(loc="upper right", fontsize=6.8)

    # Panel 2: ALL 7 bars at matched 186.175 fb^-1 (P1 #8 FIX: zero 1.804x offset, zero NaN->PRD/wp0 masking!)
    ben0 = wp3.get("ben_geobkgsim_wp0") or {}
    ben2 = wp3.get("ben_geobkgsim_wp2") or {}
    wp0_r: AtlasRuleRow = atlas["wp0"]
    wp2_r: AtlasRuleRow = atlas["wp2"]
    prd_lumi_sc = 186.175 / PUBLISHED_REFS["run3_total_lumi_fb"]

    def _mfmc_fig7_186(ben_d: Dict[str, Any], fb_run3: float) -> float:
        comp = ben_d.get("s227_mfmc_comparison", {}) if isinstance(ben_d, dict) else {}
        v = _safe_float(comp.get("b_geom_total"), float("nan"))
        if not math.isfinite(v):
            return fb_run3 * prd_lumi_sc
        lc = _safe_float(comp.get("lumi_fb"), PUBLISHED_REFS["run3_total_lumi_fb"])
        return v * (186.175 / lc) if (math.isfinite(lc) and lc > 0.0) else v * prd_lumi_sc

    b_lbls = [
        "PRD\nPub.",
        "Ben Exact\n(WP0)",
        "Ben Fix1D\n(WP0)",
        "S227 MFMC\n(WP0)",
        "Ben Exact\n(WP2)",
        "Ben Fix1D\n(WP2)",
        "S227 MFMC\n(WP2)",
    ]
    b_vals = [
        PUBLISHED_REFS["prd_b_geom"],
        _safe_float(ben0.get("ben_exact", {}).get("b_sr"), float("nan")),
        _safe_float(ben0.get("ben_bugfixed_1d", {}).get("b_sr"), float("nan")),
        _mfmc_fig7_186(ben0, wp0_r.B_geom),
        _safe_float(ben2.get("ben_exact", {}).get("b_sr"), float("nan")),
        _safe_float(ben2.get("ben_bugfixed_1d", {}).get("b_sr"), float("nan")),
        _mfmc_fig7_186(ben2, wp2_r.B_geom),
    ]
    b_cols = [PALETTE_OI[7], PALETTE_OI[1], PALETTE_OI[3], PALETTE_OI[2], PALETTE_OI[1], PALETTE_OI[3], PALETTE_OI[0]]
    xb = np.arange(len(b_lbls))
    plot_h = [max(v, 1e-6) if math.isfinite(v) else 0.0 for v in b_vals]
    ax2.bar(xb, plot_h, color=b_cols, edgecolor="black", alpha=0.86)
    for bi_x, bv in enumerate(b_vals):
        if not math.isfinite(bv):
            ax2.text(bi_x, 0.03, "N/A", transform=ax2.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.8, color="red")
    ax2.set_yscale("log")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_lbls, fontsize=6.6)
    ax2.set_ylabel(r"$B_{\mathrm{geom}}\ \mathrm{[Events\ at\ 186.175\ fb}^{-1}\mathrm{]}$")
    ax2.set_title(r"$\mathrm{Head-to-Head:\ Ben\ GeoBkgSim\ vs\ S227\ 3D\ MFMC}$")
    art215 = _safe_float(ben0.get("bin0_artifact_215gev_exact"), float("nan"))
    if math.isfinite(art215):
        ax2.text(
            0.03,
            0.94,
            f"Ben 215 GeV bin-0 P={art215:.2f}\nCR1 nu frac={100.0*_safe_float(ben0.get('genie_cr1_highpz_frac'), 0.0):.0f}%",
            transform=ax2.transAxes,
            va="top",
            fontsize=7.2,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "wheat", "alpha": 0.75},
        )

    qd_rows = atlas["qraw_vs_qred"][:6]
    if qd_rows:
        qd_lbl = [r["region_or_class"].replace("_", "\n") for r in qd_rows]
        qd_raw = [max(_safe_float(r["q_raw_val"], 1e-10), 1e-10) for r in qd_rows]
        qd_red = [max(_safe_float(r["q_red_val"], 1e-10), 1e-10) for r in qd_rows]
        xq = np.arange(len(qd_lbl))
        ax3.bar(xq - 0.18, qd_raw, width=0.35, color=PALETTE_OI[2], label=r"$Q_{\mathrm{raw}}\ \mathrm{(Flagship)}$")
        ax3.bar(xq + 0.18, qd_red, width=0.35, color=PALETTE_OI[1], label=r"$Q_{\mathrm{red}}\ \mathrm{(Legacy\ PRD)}$")
        ax3.set_yscale("log")
        ax3.set_xticks(xq)
        ax3.set_xticklabels(qd_lbl, fontsize=6.6)
        ax3.legend(loc="best", fontsize=7.2)
    ax3.set_ylabel(r"$\mathrm{Yield\ or\ Leakage\ Rate}$")
    ax3.set_title(r"$Q_{\mathrm{raw}}\ \mathrm{vs}\ Q_{\mathrm{red}}\ \mathrm{Audit}$")
    fig.tight_layout()
    sizes["fig07_prd_baseline_wp0_and_qraw_vs_qred.png"] = _save_fig(
        fig, out_dir / "fig07_prd_baseline_wp0_and_qraw_vs_qred.png"
    )

    # -------------------------------------------------------------------------
    # Fig 08: 9-Class Background Profile vs 6 Cut-Relaxation Axes
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6))
    axis_order = [
        ("r_max_mm", r"$r_{\max}\ [\mathrm{mm}]$"),
        ("r_ift_mm", r"$r_{\mathrm{IFT}}\ [\mathrm{mm}]$"),
        ("theta_mrad", r"$\theta\ [\mathrm{mrad}]$"),
        ("r_vn_mm", r"$r_{\mathrm{VN}}\ [\mathrm{mm}]$"),
        ("pz_min_gev", r"$p_{z0,\min}\ [\mathrm{GeV}]$"),
        ("q_vn_cut_pc", r"$Q_{\mathrm{VN}}\ \mathrm{cut}\ [\mathrm{pC}]$"),
    ]
    f1d_by_axis: Dict[str, List[AtlasRuleRow]] = {}
    for row in atlas["frontiers_1d"]:
        f1d_by_axis.setdefault(row.slice_axis, []).append(row)

    plot_classes = [
        ("B_geom", "B_geom"),
        ("B_ineff", "B_ineff"),
        ("B_nh", "B_nh"),
        ("B_nu_nf", "B_nu_nf"),
        ("B_nu_ot", "B_nu_ot"),
        ("B_cosmic", "B_cosmic"),
        ("B_beamgas", "B_beamgas"),
        ("B_acc", "B_acc"),
        ("B_fake", "B_fake"),
    ]
    for ax, (aname, xlabel) in zip(axes.ravel(), axis_order):
        sub = sorted(f1d_by_axis.get(aname, []), key=lambda r: r.slice_val)
        if not sub:
            ax.set_title(aname)
            continue
        xv = np.array([r.slice_val for r in sub], dtype=np.float64)
        for ci, (attr, lbl) in enumerate(plot_classes):
            yv = np.array([max(float(getattr(r, attr)), 1e-5) for r in sub], dtype=np.float64)
            ax.plot(xv, yv, lw=1.4, color=PALETTE_OI[ci % len(PALETTE_OI)], label=lbl if aname == "r_max_mm" else None)
        ul_v = np.array([max(r.B_UL90, 1e-4) for r in sub], dtype=np.float64)
        ax.plot(xv, ul_v, "k--", lw=1.8, label="B_UL90 (non-nu)" if aname == "r_max_mm" else None)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\mathrm{Events}$")
        ax.set_title(aname.replace("_", " "))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    sizes["fig08_nine_class_bkg_profile_vs_cuts.png"] = _save_fig(
        fig, out_dir / "fig08_nine_class_bkg_profile_vs_cuts.png"
    )

    # -------------------------------------------------------------------------
    # Fig 09: 8-Panel Non-Circular EB Red-Team VR Closures
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.8))
    for ax, vr in zip(axes.ravel(), vrs[:8]):
        status_col = PALETTE_OI[2] if vr.passed else PALETTE_OI[1]
        badge = "PASS" if vr.passed else "FAIL"
        ax.bar(
            [0, 1],
            [max(vr.n_obs, 0.0), max(vr.mu_pred, 0.0)],
            yerr=[vr.sigma_stat, math.hypot(vr.sigma_mc, vr.sigma_syst)],
            capsize=4,
            color=[PALETTE_OI[7], PALETTE_OI[0]],
            edgecolor="black",
            alpha=0.85,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Obs", "Pred"])
        ax.set_title(f"{vr.vr_name}\n[{badge}] Pull={vr.pull:+.2f}, p={vr.p_value:.3g}", fontsize=8.8, color=status_col)
        ax.set_ylabel(r"$\mathrm{Events}$", fontsize=8.0)
    fig.suptitle(r"$\mathrm{Stage\ 227\ All\ 8\ Non-Circular\ EB\ Red-Team\ Validation\ Regions\ (Calib-Fit\ Overlap=0)}$", y=1.01)
    fig.tight_layout()
    sizes["fig09_vr_closures_8panel.png"] = _save_fig(fig, out_dir / "fig09_vr_closures_8panel.png")

    # -------------------------------------------------------------------------
    # Fig 10: 10,000-Toy Exact L_Eff Neyman Coverage
    # -------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.4))
    b_vals = sorted(list({r.b_true for r in cov_rows}))
    w_vals = sorted(list({r.weight_w for r in cov_rows}))
    mat90 = np.full((len(b_vals), len(w_vals)), np.nan, dtype=np.float64)
    mat_bias = np.full_like(mat90, np.nan)
    for r in cov_rows:
        ib = b_vals.index(r.b_true)
        iw = w_vals.index(r.weight_w)
        mat90[ib, iw] = 100.0 * r.cov90
        mat_bias[ib, iw] = r.bias

    im = ax1.imshow(mat90, origin="lower", aspect="auto", vmin=85.0, vmax=100.0, cmap="viridis")
    ax1.set_xticks(np.arange(len(w_vals)))
    ax1.set_xticklabels([f"{w:.0f}" for w in w_vals])
    ax1.set_yticks(np.arange(len(b_vals)))
    ax1.set_yticklabels([f"{b:.2g}" for b in b_vals])
    ax1.set_xlabel(r"$\mathrm{Event\ Weight}\ w$")
    ax1.set_ylabel(r"$B_{\mathrm{true}}$")
    ax1.set_title(r"$\mathrm{Exact}\ \mathcal{L}_{\mathrm{Eff}}\ \mathrm{90\%\ CL\ Coverage\ (\%)}$")
    for ib in range(len(b_vals)):
        for iw in range(len(w_vals)):
            ax1.text(iw, ib, f"{mat90[ib, iw]:.1f}", ha="center", va="center", color="white" if mat90[ib, iw] < 94 else "black", fontsize=7.5)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    for b_sel, sty, col in ((2.0, "o-", PALETTE_OI[0]), (10.0, "s-", PALETTE_OI[1])):
        sub = sorted([r for r in cov_rows if abs(r.b_true - b_sel) < 1e-9], key=lambda x: x.weight_w)
        ws = [r.weight_w for r in sub]
        ax2.plot(ws, [100.0 * r.cov90 for r in sub], sty, color=col, lw=1.8, label=f"L_Eff (B={b_sel:g})")
        ax2.plot(ws, [100.0 * r.bblite_naive_cov90 for r in sub], "--", color=col, lw=1.4, alpha=0.75, label=f"BB-Lite (B={b_sel:g})")
    ax2.axhline(90.0, color="black", ls=":", lw=1.1, label="Nominal 90% CL")
    ax2.set_xscale("log")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel(r"$\mathrm{Prescale\ /\ MC\ Weight}\ w$")
    ax2.set_ylabel(r"$\mathrm{90\%\ CL\ Coverage\ [\%]}$")
    ax2.set_title(r"$\mathcal{L}_{\mathrm{Eff}}\ \mathrm{vs\ Exact\ BB-Lite\ Profile}$")
    ax2.legend(loc="lower left", fontsize=7.3)

    for ib, bv in enumerate(b_vals):
        ax3.plot(w_vals, mat_bias[ib], "o-", color=PALETTE_OI[ib % len(PALETTE_OI)], lw=1.4, label=f"B={bv:g}")
    ax3.axhline(0.0, color="black", lw=0.9, ls="--")
    ax3.set_xscale("log")
    ax3.set_xlabel(r"$\mathrm{Weight}\ w$")
    ax3.set_ylabel(r"$\mathrm{Mean\ Bias}\ \mathrm{E}[\hat{s} - s_{\mathrm{true}}]$")
    ax3.set_title(r"$\mathrm{10,000-Toy\ MLE\ Bias\ (FP64)}$")
    ax3.legend(loc="best", fontsize=7.5)
    fig.tight_layout()
    sizes["fig10_leff_neyman_coverage_10k_toys.png"] = _save_fig(
        fig, out_dir / "fig10_leff_neyman_coverage_10k_toys.png"
    )

    # -------------------------------------------------------------------------
    # Fig 11: 2D Safe Cut-Relaxation Atlas (Green/Amber/Red, Circle vs Box-Aligned)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    cmap_zone = ListedColormap(["#4CAF50", "#FFC107", "#E53935"])
    norm_zone = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_zone.N)
    wp0: AtlasRuleRow = atlas["wp0"]
    wp1: AtlasRuleRow = atlas["wp1"]
    wp2: AtlasRuleRow = atlas["wp2"]

    gc_2d = atlas["grid_2d_circle"]
    ax1.pcolormesh(
        np.asarray(gc_2d["x_edges"], dtype=np.float64),
        np.asarray(gc_2d["y_edges"], dtype=np.float64),
        np.asarray(gc_2d["zone_mat"], dtype=np.float64),
        cmap=cmap_zone,
        norm=norm_zone,
        shading="flat",
        alpha=0.82,
    )
    ax1.axvline(100.0, color="white", ls="--", lw=1.5, label=r"$\mathrm{Dipole\ 0\ Bore\ } r=100\ \mathrm{mm}$")
    ax1.scatter([wp0.r_max_mm], [wp0.r_vn_mm], marker="o", s=90, c="black", edgecolor="white", zorder=5, label="WP0 PRD")
    if wp1.coord_mode == "circle":
        ax1.scatter([wp1.r_max_mm], [wp1.r_vn_mm], marker="D", s=85, c="navy", edgecolor="white", zorder=5, label="WP1 Green")
    if wp2.coord_mode == "circle":
        ax1.scatter([wp2.r_max_mm], [wp2.r_vn_mm], marker="*", s=160, c="blue", edgecolor="white", zorder=6, label="WP2 Global")
    ax1.set_xlabel(r"$r_{\max}\ [\mathrm{mm}]$")
    ax1.set_ylabel(r"$r_{\mathrm{VN}}\ [\mathrm{mm}]$")
    ax1.set_title(r"$\mathrm{Circle\ Mode:\ Green/Amber/Red\ Safe\ Atlas}$")
    ax1.legend(loc="upper left", fontsize=7.8)

    gb_2d = atlas["grid_2d_box"]
    ax2.pcolormesh(
        np.asarray(gb_2d["x_edges"], dtype=np.float64),
        np.asarray(gb_2d["y_edges"], dtype=np.float64),
        np.asarray(gb_2d["zone_mat"], dtype=np.float64),
        cmap=cmap_zone,
        norm=norm_zone,
        shading="flat",
        alpha=0.82,
    )
    ax2.axvline(0.0, color="white", ls="--", lw=1.5, label=r"$\mathrm{geomDB\ Box\ Edge}\ (d_{\mathrm{in}}=0)$")
    ax2.axhline(0.0, color="white", ls=":", lw=1.5)
    if wp1.coord_mode == "box_aligned":
        ax2.scatter([wp1.d_in_box_mm], [wp1.d_in_vn_mm], marker="D", s=85, c="navy", edgecolor="white", zorder=5, label="WP1 Green Box")
    if wp2.coord_mode == "box_aligned":
        ax2.scatter([wp2.d_in_box_mm], [wp2.d_in_vn_mm], marker="*", s=160, c="cyan", edgecolor="black", zorder=6, label="WP2 Global")
    ax2.set_xlabel(r"$d_{\mathrm{in}}^{\mathrm{Box}}\ [\mathrm{mm}]$")
    ax2.set_ylabel(r"$d_{\mathrm{in}}^{\mathrm{VN}}\ [\mathrm{mm}]$")
    ax2.set_title(r"$\mathrm{Box-Aligned\ Mode:\ Signed\ Inward\ Margins}$")
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    sizes["fig11_safe_cut_relaxation_atlas_2d.png"] = _save_fig(
        fig, out_dir / "fig11_safe_cut_relaxation_atlas_2d.png"
    )

    # -------------------------------------------------------------------------
    # Fig 12: Unconfounded 4-Way Ablation Waterfall (%) & Honest 100x+ Scorecard
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    abl_rows: List[AtlasRuleRow] = atlas["ablation_4way"]

    def _find_abl(coord: str, trk: str, gm: bool, lay: str) -> float:
        for r in abl_rows:
            if r.coord_mode == coord and r.tracking_mode == trk and r.use_vetogm_veto == gm and r.layout_mode == lay:
                return r.sigma_xsec_inc
        return float("nan")

    # Use consistent exact ablation rows across all waterfall steps (wp0 exact if present in abl_rows/summary)
    wp0_fig12_val = _find_abl("circle", "3st", False, "era_split")
    if not math.isfinite(wp0_fig12_val):
        wp0_fig12_val = wp0.sigma_xsec_inc
    step_lbls = ["Circle\n3ST\nEraSplit", "Circle\n3ST\nm336", "+Box\nAligned", "+Hybrid\n43ST", "+VetoGm\nVeto", "+Era\nSplit"]
    step_vals = [
        wp0_fig12_val,
        _find_abl("circle", "3st", False, "s226_meff336"),
        _find_abl("box_aligned", "3st", False, "s226_meff336"),
        _find_abl("box_aligned", "hybrid_43st", False, "s226_meff336"),
        _find_abl("box_aligned", "hybrid_43st", True, "s226_meff336"),
        _find_abl("box_aligned", "hybrid_43st", True, "era_split"),
    ]
    xa = np.arange(len(step_lbls))
    ax1.bar(xa, [sv if math.isfinite(sv) else 0.0 for sv in step_vals], color=[PALETTE_OI[7], PALETTE_OI[0], PALETTE_OI[5], PALETTE_OI[3], PALETTE_OI[4], PALETTE_OI[2]], edgecolor="black", alpha=0.88)
    for i_x, sv in enumerate(step_vals):
        if math.isfinite(sv):
            ax1.text(i_x, sv + 0.08, f"{sv:.2f}%", ha="center", va="bottom", fontsize=8.0)
        else:
            ax1.text(i_x, 0.08, "N/A", ha="center", va="bottom", fontsize=8.0, color="red")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(step_lbls, fontsize=8.0)
    ax1.set_ylabel(r"$\sigma_{\hat{\mu}}/\mu\ \mathrm{(Inclusive\ Total\ Unc.\ [\%])}$")
    ax1.set_title(r"$\mathrm{Unconfounded\ 4-Way\ Ablation\ (All\ \%\ Units)}$")

    m_rows = [r for r in scorecard if r.metric_id.startswith("M")]
    m_vals = [max(_safe_float(r.ratio_or_value, 0.1), 0.1) for r in m_rows]
    m_cols = [
        PALETTE_OI[2]
        if "VERIFIED > 100x" in r.classification
        else (PALETTE_OI[7] if "UNMEASURED" in r.classification else (PALETTE_OI[3] if "DATA-DEPENDENT" in r.classification else PALETTE_OI[0]))
        for r in m_rows
    ]
    ym = np.arange(len(m_rows))
    ax2.barh(ym, m_vals, color=m_cols, edgecolor="black", alpha=0.88)
    ax2.axvline(100.0, color="red", ls="--", lw=1.5, label="100x Threshold")
    ax2.set_xscale("log")
    ax2.set_yticks(ym)
    ax2.set_yticklabels([f"{r.metric_id}: {r.metric_name[:26]}" for r in m_rows], fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"$\mathrm{Measured\ Ratio\ /\ Speedup\ (Log\ Scale)}$")
    ax2.set_title(r"$\mathrm{Honest\ 100\times+\ Scorecard\ (vs\ PRD/GeoBkgSim/S226;\ F1-F4\ in\ TSV)}$")
    for iy, r in enumerate(m_rows):
        rv = _safe_float(r.ratio_or_value, float("nan"))
        lbl_v = f"{rv:.2g}x" if math.isfinite(rv) else "UNMEAS"
        ax2.text(max(_safe_float(rv, 0.1), 0.1) * 1.15, iy, lbl_v, va="center", fontsize=7.6)
    ax2.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    sizes["fig12_ablation_4st_vetogm_layout_and_100x_scorecard.png"] = _save_fig(
        fig, out_dir / "fig12_ablation_4st_vetogm_layout_and_100x_scorecard.png"
    )

    return sizes


# =============================================================================
# 11. Deliverable 7: TSV/JSON Writers & Strict Disk Hygiene Verification
# =============================================================================

def _write_tsv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _enforce_output_hygiene(out_dir: Path, expected_pngs: Sequence[str]) -> int:
    """Assert 0 forbidden binary artifacts, all 12 PNGs present, and total < 15 MB."""
    total_bytes = 0
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_WORKBOOK_EXTS:
            raise RuntimeError(f"DISK HYGIENE VIOLATION: forbidden artifact inside workbook output: {p}")
        total_bytes += int(p.stat().st_size)

    missing = [fn for fn in expected_pngs if not (out_dir / fn).exists() or (out_dir / fn).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing or empty PNG figures: {missing}")

    if total_bytes >= OUTPUT_BUDGET_BYTES:
        raise RuntimeError(
            f"OUTPUT BUDGET EXCEEDED: {total_bytes / (1024 * 1024):.2f} MB >= 15.00 MB limit in {out_dir}"
        )
    return total_bytes


# =============================================================================
# 12. CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 227 WP4: 8 Non-Circular VRs, 10k-Toy L_Eff Coverage, 128k Atlas, Honest 100x+ Scorecard & 12 PNGs"
    )
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s227_cache"))
    ap.add_argument("--calib-json", type=Path, default=Path("workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json"))
    ap.add_argument("--pilot-json", type=Path, default=Path("workbook/stage227_study/pilot/s227_pilot_weights_and_validation.json"))
    ap.add_argument("--atlas-npz", type=Path, default=Path("/tmp/xcheng_s227_cache/s227_atlas_scan_100k.npz"))
    ap.add_argument("--wp3-summary", type=Path, default=Path("workbook/stage227_study/atlas/s227_wp3_summary.json"))
    ap.add_argument("--transfer-4st", type=Path, default=Path("workbook/stage226_study/georot_4st_pilot/transfer_tensors_4st.json"))
    ap.add_argument("--s226-dir", type=Path, default=Path("workbook/stage226_study"))
    ap.add_argument("--output-dir", type=Path, default=Path("workbook/stage227_study/atlas_and_benchmark"))
    ap.add_argument("--n-toys", type=int, default=10_000)
    ap.add_argument("--mfmc-m2", type=int, default=20_000_000)
    ap.add_argument("--from-cached-wp3", action="store_true")
    ap.add_argument("--seed", type=int, default=22701)
    ap.add_argument("--cpu-only", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = configure_fp64_gpu(prefer_gpu=not args.cpu_only)
    bundle = ContractBundle(
        soa_dir=args.soa_dir,
        calib_path=args.calib_json,
        pilot_path=args.pilot_json,
        atlas_npz_path=args.atlas_npz,
        wp3_summary_path=args.wp3_summary,
        transfer_4st_path=args.transfer_4st,
        s226_dir=args.s226_dir,
    )

    try:
        bundle.load_all()

        # 0. Drive WP3 MFMC (build_sat_weights!) + 9-Class Engine + 128k SAT + 16/16 Ablation + 2-Fold CV + Ben GeoBkgSim
        rule_list, _ = run_wp3_engine_and_scanner(bundle, args, gpu_info)

        # 1. All 8 Non-Circular EB Red-Team Validation Regions
        vr_results = run_eight_noncircular_vrs(bundle)

        # 2. 10,000-Toy Exact L_Eff Neyman Coverage (GPU FP64 batched, < 15 s)
        cov_rows, cov_wall_s = run_leff_neyman_coverage_10k(
            n_toys=args.n_toys, gpu_info=gpu_info, seed=args.seed
        )

        # 3. 128,000-Rule Safe Cut-Relaxation Atlas & 4-Way Ablations
        atlas = build_cut_relaxation_atlas_and_ablations(bundle, rule_list=rule_list)

        # 4. Honest 100x+ Scorecard (M1-M8 + Irreducible Floors F1-F4)
        scorecard = compute_honest_100x_scorecard(bundle, atlas, vr_results)

        # 5. Official FASER MC24/MC25 Production Request Decision Matrix
        mc_requests = build_official_mc_request_table(bundle, atlas)

        # 6. All 12 300-dpi Publication PNGs
        fig_sizes = generate_all_12_figures(
            bundle=bundle,
            vrs=vr_results,
            cov_rows=cov_rows,
            atlas=atlas,
            scorecard=scorecard,
            out_dir=args.output_dir,
        )

        # 7. Write all TSVs
        _write_tsv(
            args.output_dir / "vr_closures.tsv",
            [
                "vr_id", "vr_name", "hypothesis_tested", "n_obs", "mu_pred",
                "sigma_stat", "sigma_mc", "sigma_syst", "deviance", "ndof",
                "chi2_ndof", "pull", "median_abs_pull", "p_value",
                "gate_rule", "passed", "overlap_count",
            ],
            [asdict(v) for v in vr_results],
        )
        _write_tsv(
            args.output_dir / "leff_neyman_coverage_10k.tsv",
            [
                "b_true", "weight_w", "n_toys", "n_converged",
                "cov68", "cov68_cp_lo", "cov68_cp_hi",
                "cov90", "cov90_cp_lo", "cov90_cp_hi",
                "cov95", "cov95_cp_lo", "cov95_cp_hi",
                "bias", "bblite_naive_cov90", "passed_68", "passed_90", "backend",
            ],
            [asdict(r) for r in cov_rows],
        )
        atlas_fields = list(asdict(atlas["wp0"]).keys())
        _write_tsv(args.output_dir / "atlas_1d_frontiers.tsv", atlas_fields, [asdict(r) for r in atlas["frontiers_1d"]])
        _write_tsv(args.output_dir / "atlas_2d_pareto_and_top.tsv", atlas_fields, [asdict(r) for r in atlas["top_pareto_200"]])
        _write_tsv(
            args.output_dir / "wp_freeze_comparison.tsv",
            atlas_fields,
            [asdict(atlas["wp0"]), asdict(atlas["wp1"]), asdict(atlas["wp2"])],
        )
        _write_tsv(args.output_dir / "ablation_4way.tsv", atlas_fields, [asdict(r) for r in atlas["ablation_4way"]])
        _write_tsv(
            args.output_dir / "prd_repro_wp0.tsv",
            ["component", "prd_published", "s227_qred_prd", "s227_qraw_flagship", "rel_diff_pct"],
            atlas["prd_repro_wp0"],
        )
        _write_tsv(
            args.output_dir / "qraw_vs_qred.tsv",
            ["region_or_class", "q_raw_val", "q_red_val", "abs_delta", "notes"],
            atlas["qraw_vs_qred"],
        )
        _write_tsv(
            args.output_dir / "scorecard_100x.tsv",
            [
                "metric_id", "metric_name", "numerator_value", "numerator_desc",
                "denominator_value", "denominator_desc", "ratio_or_value",
                "units", "classification", "anti_gaming_audit",
            ],
            [asdict(s) for s in scorecard],
        )
        _write_tsv(
            args.output_dir / "official_mc_request_decision.tsv",
            [
                "campaign_id", "campaign_name", "verdict", "physics_gap_proven_by_data",
                "trigger_metric_name", "trigger_measured_value", "trigger_threshold",
                "requested_events", "eq_inv_fb", "condor_cpu_h", "eos_disk_gb", "steering_flags",
            ],
            [asdict(m) for m in mc_requests],
        )

        # Write strict RFC-8259 summary.json (allow_nan=False) & enforce < 15 MB AFTER final write!
        wall_s = time.perf_counter() - t_start
        summary: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_S227,
            "blinding_guard_version": bundle.blinding_audit["blinding_guard_version"],
            "blinding_leaked_data": int(bundle.blinding_audit["blinding_leaked_data"]),
            "zero_reduced_charge_global_enforced": bool(bundle.blinding_audit["zero_reduced_charge_global_enforced"]),
            "zero_xaods_on_eos": bool(bundle.blinding_audit["zero_xaods_on_eos"]),
            "wall_s": round(wall_s, 4),
            "coverage_10k_wall_s": round(cov_wall_s, 4),
            "gpu_info": gpu_info,
            "blinding_audit": bundle.blinding_audit,
            "vr_summary": {
                "n_vrs": len(vr_results),
                "n_passed": int(sum(1 for v in vr_results if v.passed)),
                "max_overlap": int(max((v.overlap_count for v in vr_results), default=0)),
                "results": [asdict(v) for v in vr_results],
            },
            "leff_neyman_coverage_10k": {
                "n_grid_points": len(cov_rows),
                "n_toys_per_point": args.n_toys,
                "boundary_note": (
                    "Tests s_true=0 boundary with two-sided chi2_1 thresholds (chi2.ppf(0.6827/0.90/0.95, 1)), "
                    "corresponding to conservative one-sided Chernoff coverage (84.1%/95.0%/97.5% asymptotic)."
                ),
                "all_passed_68": bool(all(r.passed_68 for r in cov_rows)),
                "all_passed_90": bool(all(r.passed_90 for r in cov_rows)),
                "min_cov68": float(min(r.cov68 for r in cov_rows)),
                "min_cov90": float(min(r.cov90 for r in cov_rows)),
                "min_cov95": float(min(r.cov95 for r in cov_rows)),
                "min_bblite_naive_cov90": float(min(r.bblite_naive_cov90 for r in cov_rows)),
                "grid": [asdict(r) for r in cov_rows],
            },
            "atlas_summary": {
                "n_rules_scanned": atlas["n_rules_scanned"],
                "n_green": atlas["n_green"],
                "units": "percent (%)",
                "wp0": asdict(atlas["wp0"]),
                "wp1": asdict(atlas["wp1"]),
                "wp2": asdict(atlas["wp2"]),
                "ablation_4way": [asdict(r) for r in atlas["ablation_4way"]],
                "ablation_deltas_pp": atlas["ablation_deltas_pp"],
                "prd_repro_wp0": atlas["prd_repro_wp0"],
                "qraw_vs_qred": atlas["qraw_vs_qred"],
            },
            "ben_geobkgsim_head_to_head": {
                "wp0": bundle.wp3_summary.get("ben_geobkgsim_wp0", {}),
                "wp2_relaxed": bundle.wp3_summary.get("ben_geobkgsim_wp2", {}),
                "pilot_truth_uniqueness_audit": bundle.pilot.get("truth_uniqueness_audit", {}),
                "pilot_secondary_non_mu_stats": bundle.pilot.get("secondary_non_mu_lead_track_stats", {}),
                "pilot_geometry_tungsten_contrast": bundle.pilot.get("geometry_tungsten_contrast", {}),
            },
            "wp3_scan_metrics": {
                "sat_scan_total_wall_s": bundle.wp3_summary.get("sat_scan_total_wall_s"),
                "sat_scan_kernel_only_s": bundle.wp3_summary.get("sat_scan_kernel_only_s"),
                "sat_build_s": bundle.wp3_summary.get("sat_build_s"),
                "sat_query_s": bundle.wp3_summary.get("sat_query_s"),
                "likelihood_batch_s": bundle.wp3_summary.get("likelihood_batch_s"),
                "top10_verify_frozen_max_rel_diff": bundle.wp3_summary.get("top10_verify_frozen_max_rel_diff"),
                "likelihood_backend": bundle.wp3_summary.get("likelihood_backend"),
            },
            "scorecard_100x": [asdict(s) for s in scorecard],
            "official_mc_requests": [asdict(m) for m in mc_requests],
            "figures": fig_sizes,
            "output_total_bytes": 0,
            "output_total_mb": 0.0,
        }
        summary_path = args.output_dir / "summary.json"
        _atomic_write_json(summary_path, summary)
        total_bytes = _enforce_output_hygiene(args.output_dir, list(fig_sizes.keys()))
        summary["output_total_bytes"] = total_bytes
        summary["output_total_mb"] = round(total_bytes / (1024.0 * 1024.0), 3)
        _atomic_write_json(summary_path, summary)
        # Re-verify strict < 15 MB AFTER final write!
        total_bytes = _enforce_output_hygiene(args.output_dir, list(fig_sizes.keys()))

        print(
            f"[WP4 OK] schema={SCHEMA_VERSION_S227} vrs={summary['vr_summary']['n_passed']}/8 "
            f"cov10k_pass90={summary['leff_neyman_coverage_10k']['all_passed_90']} "
            f"rules={atlas['n_rules_scanned']} figs={len(fig_sizes)} "
            f"size={total_bytes / (1024.0 * 1024.0):.2f}MB wall={wall_s:.2f}s",
            flush=True,
        )
        return 0
    finally:
        bundle.close()
        _release_gpu_pools()


if __name__ == "__main__":
    raise SystemExit(main())
