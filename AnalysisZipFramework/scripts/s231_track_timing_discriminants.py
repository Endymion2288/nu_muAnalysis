#!/usr/bin/env python3
"""
s231_track_timing_discriminants.py — Stage 231 Module 2 (Part 3/3)

Joint 4ST Track-Consistency + BS-TOF + Standard-Charge Discrimination,
Gate-2 5D-Optics-Matched Domain-Shift Audit & DCTR Envelope, Strictly 2-Fold
`uid64 % 2` OOF Glass-Box GA2M/EBM LLR vs Monotonic + Input-Jacobian-Penalized +
Double-ABCDisCo Router, Retrained `Vault-28 + St0` Flat-Prior 3-Normal MDN
(`PIT KS < 0.025`), and Module 2 -> Module 3 Contract Exporter
(`/tmp/xcheng_s231_cache/s231_scores_and_views.npz`).

Strict Engineering & Physics Invariants (Gate Sets A & C):
  1. Single-CPU-core pinned BEFORE imports (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`).
  2. Env B (`LCG_109_cuda`), ZERO ROOT/uproot imports, read-only `np.memmap` over `Schema 23101`.
  3. Shared Tesla T4 VRAM capped `<= 3.5 GiB`, strict IEEE-754 FP64 (`torch.float64`,
     `allow_tf32 = False`), `_release_gpu_pools()` called strictly in `finally:`
     OUTSIDE nested GPU helper frames.
  4. Strictly NoRedQ; `pmt_width` (VetoNu width) hard-quarantined from ALL cuts,
     GA2M, ABCDisCo, DCTR, and MDN models (audited ONLY in Gate 2).
  5. Fail-closed `2025-2026` SR blinding (`blinding_leaked_data_2526 == 0`);
     all Data CR training/auditing restricted strictly to unblinded non-blind CRs.
"""

from __future__ import annotations

import os

# Pin strictly 1 CPU thread BEFORE importing NumPy / SciPy / Torch / sklearn!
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
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s231_cache/cupy_cache")

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_pairing_and_timing_closure import (  # noqa: E402
    DEAD_VN_HV_RUNS,
    DEFAULT_OUT_DIR,
    DEFAULT_SOA_DIR,
    DEFAULT_SYNTH_DIR,
    EXCLUDED_RUN_8248,
    F231_BAD_BCID_3564,
    F231_DEAD_VN_HV,
    F231_IS_CR_LOWPZ_LT70,
    F231_IS_W1_PROMPT2H,
    F231_IS_W2_NEGMIRROR,
    MAX_DIST_COLL_VALID,
    PMT_V10,
    PMT_V11,
    PMT_V20,
    PMT_V21,
    PMT_VN0,
    PMT_VN1,
    SCHEMA_VERSION_S231,
    W_TGT_V1,
    W_TGT_VN,
    build_synthetic_s231_soa,
    compute_uid64_header_checksum,
    get_pmt_array,
    load_s231_soa_bundle,
    sanitize_extrap,
    write_json_atomic,
    write_tsv_atomic,
)
from s231_schemes_and_migration import (  # noqa: E402
    VectorizedFaserBField,
    compute_4st_track_consistency_observables,
    eval_noredq_timing_selection,
    evaluate_all_schemes,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Quarantined Features & GPU FP64 Hygiene Helpers
# ---------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)
MAX_VRAM_GIB = 3.5
MIN_FREE_VRAM_GIB = 1.2

HARD_QUARANTINED_WIDTH_FEATURES: tuple[str, ...] = (
    "VetoNu0_width",
    "VetoNu1_width",
    "pmt_width_0",
    "pmt_width_1",
)
HARD_QUARANTINED_SET: frozenset[str] = frozenset(HARD_QUARANTINED_WIDTH_FEATURES)

DISC_AUDIT_FEATURES: tuple[str, ...] = (
    "dchi2_ift",
    "D2_ift",
    "z_kink",
    "Z_ift",
    "delta_p10_4st",
    "N_ift_excess",
    "S_vtx",
    "R_v1_v2",
    "R_ps_v2",
    "tim_q_offhem_clean_4st",
    "dt_comb_bs_4st",
    "dchi2_back_2x2_4st",
    "rf_comb_dist_k6_4st",
    "q_max_mip_vn",
    # Audited ONLY in Gate 2 to prove automatic hard quarantine!
    "VetoNu0_width",
    "VetoNu1_width",
)

# Clean track-consistency + vertex-shower features for MonoABCDisCoNet
# (strictly excludes dt_VN / Q_VN_raw / r_vn so Double-ABCDisCo decorrelation is consistent!)
MONO_POS_FEATURES: tuple[str, ...] = (
    "S_vtx",
    "N_ift_excess",
)
MONO_NEG_FEATURES: tuple[str, ...] = (
    "D2_ift",
    "dchi2_ift",
    "z_kink",
    "delta_p10_4st",
)
FREE_ROUTER_FEATURES: tuple[str, ...] = (
    "R_v1_v2",
    "R_ps_v2",
    "tim_q_offhem_clean_4st",
)


def _release_gpu_pools() -> None:
    """Release Python/PyTorch/CuPy GPU memory pools without initializing CUDA on CPU runs."""
    gc.collect()
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_initialized():
            torch_mod.cuda.synchronize()
            torch_mod.cuda.empty_cache()
    except Exception:
        pass
    try:
        cp_mod = sys.modules.get("cupy")
        if cp_mod is not None:
            cp_mod.get_default_memory_pool().free_all_blocks()
            cp_mod.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def configure_torch_fp64_device(device_req: str = "auto") -> tuple[str, dict[str, Any]]:
    """
    Configure PyTorch for strict IEEE-754 FP64 (`torch.float64`, `allow_tf32 = False`,
    `set_num_threads(1)`) and enforce shared Tesla T4 VRAM <= 3.5 GiB cap.
    """
    import torch  # type: ignore

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    info: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "default_dtype": str(torch.get_default_dtype()),
        "allow_tf32": False,
        "device_selected": "cpu",
        "free_vram_gib": 0.0,
        "total_vram_gib": 0.0,
    }
    if device_req == "cpu" or not torch.cuda.is_available():
        return "cpu", info

    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gib = float(free_b) / (1024.0**3)
        total_gib = float(total_b) / (1024.0**3)
        info["free_vram_gib"] = round(free_gib, 3)
        info["total_vram_gib"] = round(total_gib, 3)
        if free_gib >= MIN_FREE_VRAM_GIB:
            cap_gib = min(MAX_VRAM_GIB, max(0.8, free_gib - 0.5))
            frac = float(np.clip(cap_gib / max(total_gib, 1.0), 0.05, MAX_VRAM_GIB / max(total_gib, 1.0)))
            if hasattr(torch.cuda, "set_per_process_memory_fraction"):
                torch.cuda.set_per_process_memory_fraction(frac, 0)
            info["vram_cap_gib"] = round(frac * total_gib, 3)
            info["device_selected"] = "cuda"
            return "cuda", info
    except Exception as exc:
        info["cuda_probe_warning"] = str(exc)
    return "cpu", info


# ---------------------------------------------------------------------------
# 2. Weighted Statistics & Exact Weighted Distance Correlation
# ---------------------------------------------------------------------------

def _clean_weights(w: np.ndarray) -> np.ndarray:
    a = np.asarray(w, dtype=np.float64)
    return np.where(np.isfinite(a) & (a > 0.0), a, 0.0)


def weighted_ks_1d(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    m1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0.0)
    m2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0.0)
    if int(np.count_nonzero(m1)) < 15 or int(np.count_nonzero(m2)) < 15:
        return float("nan")
    v1, wt1 = x1[m1].astype(np.float64), w1[m1].astype(np.float64)
    v2, wt2 = x2[m2].astype(np.float64), w2[m2].astype(np.float64)
    o1, o2 = np.argsort(v1), np.argsort(v2)
    v1, wt1 = v1[o1], wt1[o1] / np.sum(wt1)
    v2, wt2 = v2[o2], wt2[o2] / np.sum(wt2)
    grid = np.unique(np.concatenate([v1, v2]))
    c1 = np.cumsum(wt1)[np.clip(np.searchsorted(v1, grid, side="right") - 1, 0, v1.size - 1)]
    c1 = np.where(grid < v1[0], 0.0, c1)
    c2 = np.cumsum(wt2)[np.clip(np.searchsorted(v2, grid, side="right") - 1, 0, v2.size - 1)]
    c2 = np.where(grid < v2[0], 0.0, c2)
    return float(np.max(np.abs(c1 - c2)))


def weighted_1d_auc(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    m1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0.0)
    m2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0.0)
    if int(np.count_nonzero(m1)) < 20 or int(np.count_nonzero(m2)) < 20:
        return float("nan")
    y = np.concatenate([np.ones(int(np.count_nonzero(m1)), dtype=np.int8), np.zeros(int(np.count_nonzero(m2)), dtype=np.int8)])
    s = np.concatenate([x1[m1], x2[m2]])
    w = np.concatenate([w1[m1] / np.sum(w1[m1]), w2[m2] / np.sum(w2[m2])])
    try:
        return float(roc_auc_score(y, s, sample_weight=w))
    except Exception:
        return float("nan")


def compute_dcor_np64(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    max_n: int = 2500,
    seed: int = 23107,
) -> float:
    """
    Exact IEEE-754 FP64 unbiased U-statistic distance correlation R*_n(x, y) in [0, 1]
    (zero O(1/n) independence floor for both unweighted Székely-Rizzo 2014 AND non-uniform
    weighted prescaled Data CRs via exact O(n^2) distinct-4-tuple unbiased U-statistic!).
    For `n > max_n` with non-uniform weights, draws a weight-stratified duplicate-free
    subsample with exact Horvitz-Thompson inclusion-probability adjustment `w_adj = w * N_k / m_k`
    (preventing rare heavy-weight CR strata from dropping out or exploding Kish variance).
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if xv.ndim == 1:
        xv = xv[:, None]
    if yv.ndim == 1:
        yv = yv[:, None]
    ok = np.all(np.isfinite(xv), axis=1) & np.all(np.isfinite(yv), axis=1)
    wv_sel: np.ndarray | None = None
    if weights is not None:
        wv = np.asarray(weights, dtype=np.float64)
        ok &= np.isfinite(wv) & (wv > 0.0)
        xv, yv, wv_sel = xv[ok], yv[ok], wv[ok]
    else:
        xv, yv = xv[ok], yv[ok]

    n = xv.shape[0]
    if n < 20 or max_n < 4:
        return float("nan")
    if n > max_n:
        rng = np.random.default_rng(seed)
        if wv_sel is not None and not np.allclose(wv_sel, wv_sel[0], rtol=1.0e-9, atol=0.0):
            # Weight-stratified duplicate-free subsampling with exact HT inclusion-probability adjustment
            # `w_adj = w_i * (N_k / m_k)` — preserves 100% of rare heavy-weight strata (e.g. W1_2224 @ 83,333x)!
            log_w = np.log(wv_sel)
            edges = np.unique(
                np.concatenate([
                    np.quantile(log_w, np.linspace(0.0, 1.0, 9)),
                    np.linspace(float(np.min(log_w)), float(np.max(log_w)), 9),
                ])
            )
            if edges.size >= 3:
                strata_id = np.clip(np.searchsorted(edges[1:-1], log_w, side="right"), 0, edges.size - 2)
            elif edges.size == 2:
                strata_id = (log_w > 0.5 * (edges[0] + edges[1])).astype(np.int64)
            else:
                strata_id = np.zeros(n, dtype=np.int64)
            uniq_st = np.unique(strata_id)
            st_indices = [np.flatnonzero(strata_id == s_id) for s_id in uniq_st]
            st_wsum = np.array([float(np.sum(wv_sel[ix])) for ix in st_indices], dtype=np.float64)
            st_n = np.array([ix.size for ix in st_indices], dtype=np.int64)
            # Allocate draws proportionally to stratum weight sum, capped at N_k, ensuring >= 1 per non-empty stratum
            alloc = np.zeros(len(st_indices), dtype=np.int64)
            rem = int(max_n)
            for k_i in range(len(st_indices)):
                alloc[k_i] = min(1, int(st_n[k_i]))
            rem -= int(np.sum(alloc))
            for _ in range(len(st_indices) + 2):
                if rem <= 0:
                    break
                cap = st_n - alloc
                open_m = cap > 0
                if not np.any(open_m):
                    break
                w_open = np.where(open_m, st_wsum, 0.0)
                sw_o = float(np.sum(w_open))
                share = (w_open / sw_o) if sw_o > 0.0 else (open_m.astype(np.float64) / float(np.count_nonzero(open_m)))
                add = np.minimum(cap, np.floor(rem * share).astype(np.int64))
                if int(np.sum(add)) == 0:
                    # Distribute remaining units 1-by-1 to highest-weight open strata
                    order_o = np.argsort(-w_open)
                    for oi in order_o:
                        if rem <= 0:
                            break
                        if cap[oi] > 0:
                            alloc[oi] += 1
                            rem -= 1
                    break
                alloc += add
                rem -= int(np.sum(add))
            chosen_idx_list: list[np.ndarray] = []
            chosen_w_list: list[np.ndarray] = []
            for k_i, ix in enumerate(st_indices):
                mk = int(alloc[k_i])
                if mk <= 0:
                    continue
                pick = ix if mk >= ix.size else rng.choice(ix, size=mk, replace=False)
                chosen_idx_list.append(pick)
                chosen_w_list.append(wv_sel[pick] * (float(ix.size) / float(mk)))
            idx = np.concatenate(chosen_idx_list)
            xv, yv = xv[idx], yv[idx]
            wv_sel = np.concatenate(chosen_w_list)
        else:
            idx = rng.choice(n, size=max_n, replace=False)
            xv, yv = xv[idx], yv[idx]
            if wv_sel is not None:
                wv_sel = wv_sel[idx]
        n = xv.shape[0]
    if n < 4:
        return float("nan")

    p: np.ndarray | None = None
    if wv_sel is not None and wv_sel.size > 0 and not np.allclose(wv_sel, wv_sel[0], rtol=1.0e-9, atol=0.0):
        sw = float(np.sum(wv_sel))
        if sw <= 0.0:
            return float("nan")
        p = wv_sel / sw

    if p is not None:
        mu_y = np.sum(p[:, None] * yv, axis=0, keepdims=True)
        sd_y = np.sqrt(np.sum(p[:, None] * (yv - mu_y) ** 2, axis=0, keepdims=True))
    else:
        mu_y = np.mean(yv, axis=0, keepdims=True)
        sd_y = np.std(yv, axis=0, keepdims=True)
    yv = (yv - mu_y) / np.where(sd_y > 1.0e-9, sd_y, 1.0)

    a = np.linalg.norm(xv[:, None, :] - xv[None, :, :], axis=2)
    b = np.linalg.norm(yv[:, None, :] - yv[None, :, :], axis=2)
    if p is not None:
        # Exact O(n^2) distinct-4-tuple unbiased weighted U-statistic (identical to Székely-Rizzo 2014 Eq. 2.5 when p_i=1/n)
        p2 = p * p
        w2 = float(np.sum(p2))
        w3 = float(np.sum(p2 * p))
        w4 = float(np.sum(p2 * p2))
        d2 = 1.0 - w2
        d3 = 1.0 - 3.0 * w2 + 2.0 * w3
        d4 = 1.0 - 6.0 * w2 + 8.0 * w3 + 3.0 * w2 * w2 - 6.0 * w4
        if d2 <= 1.0e-12 or d3 <= 1.0e-12 or d4 <= 1.0e-12:
            return float("nan")
        ra = a @ p
        rb = b @ p
        ma = float(p @ ra)
        mb = float(p @ rb)

        def _w_udcov2(M1: np.ndarray, M2: np.ndarray, r1: np.ndarray, r2: np.ndarray, m1: float, m2: float) -> float:
            ab = M1 * M2
            r12 = r1 * r2
            t1 = float(p @ (ab @ p)) / d2
            t3 = (float(p @ r12) - float(p @ (ab @ p2))) / d3
            t2 = (m1 * m2 - 4.0 * float(p2 @ r12) + 2.0 * float(p2 @ (ab @ p2))) / d4
            return t1 + t2 - 2.0 * t3

        dcov2_xy = _w_udcov2(a, b, ra, rb, ma, mb)
        dcov2_xx = _w_udcov2(a, a, ra, ra, ma, ma)
        dcov2_yy = _w_udcov2(b, b, rb, rb, mb, mb)
    else:
        # Exact Székely-Rizzo (2014) U-centered matrices (A_ii = B_ii = 0)
        inv_nm2 = 1.0 / float(n - 2)
        inv_nm12 = 1.0 / float((n - 1) * (n - 2))
        ar = np.sum(a, axis=1)
        am = float(np.sum(ar))
        A = a - ar[:, None] * inv_nm2 - ar[None, :] * inv_nm2 + am * inv_nm12
        np.fill_diagonal(A, 0.0)

        br = np.sum(b, axis=1)
        bm = float(np.sum(br))
        B = b - br[:, None] * inv_nm2 - br[None, :] * inv_nm2 + bm * inv_nm12
        np.fill_diagonal(B, 0.0)

        inv_nm3 = 1.0 / float(n * (n - 3))
        dcov2_xy = float(np.sum(A * B)) * inv_nm3
        dcov2_xx = float(np.sum(A * A)) * inv_nm3
        dcov2_yy = float(np.sum(B * B)) * inv_nm3
    denom = math.sqrt(max(dcov2_xx, 0.0) * max(dcov2_yy, 0.0))
    if denom <= 1.0e-18:
        return 0.0
    return float(math.sqrt(max(0.0, min(1.0, dcov2_xy / denom))))


# ---------------------------------------------------------------------------
# 3. Vertex-Conditioned BS-TOF Rescue & Feature Matrix Builder
# ---------------------------------------------------------------------------

def compute_vertex_conditioned_bstof_rescue(
    cols: Mapping[str, np.ndarray],
    phys: Mapping[str, np.ndarray],
    *,
    is_data: bool = False,
) -> dict[str, np.ndarray]:
    """
    Smooth vertex-conditioned early-backscatter timing threshold gated on canonical
    `eval_noredq_timing_selection` active/clean status (preserving NaN in `q_max_mip_vn`):
      t2_min(Q_max, S_vtx, D2_ift) = 4.5 - 1.5 * g_vtx in [3.0, 4.5] ns
    Monotonic in -S_vtx, +D2_ift, +Q_max_mip; strictly NoRedQ; ZERO VetoNu_width!
    """
    tim4 = eval_noredq_timing_selection(cols, use_4st=True, is_data=is_data)
    q_max_mip = np.asarray(tim4["q_max_mip"], dtype=np.float64)  # Preserves NaN when inactive/missing!

    s_vtx = np.asarray(phys["S_vtx"], dtype=np.float64)
    d2 = np.asarray(phys["D2_ift"], dtype=np.float64)
    s_vtx_safe = np.where(np.isfinite(s_vtx), s_vtx, -10.0)
    d2_safe = np.where(np.isfinite(d2), d2, 100.0)
    qm_safe = np.where(np.isfinite(q_max_mip), q_max_mip, 10.0)

    g_vtx = (
        expit((s_vtx_safe - 1.5) / 0.6)
        * expit((12.0 - d2_safe) / 4.0)
        * expit((1.2 - qm_safe) / 0.35)
    )
    t2_min = 4.5 - 1.5 * g_vtx

    dt0 = np.asarray(cols["dt0_4st"], dtype=np.float64)
    dt1 = np.asarray(cols["dt1_4st"], dtype=np.float64)
    dt_bs = np.asarray(cols["dt_comb_bs_4st"], dtype=np.float64)
    rf_k6 = np.asarray(cols["rf_comb_dist_k6_4st"], dtype=np.float64)
    dchi2_bs = np.asarray(cols["dchi2_back_2x2_4st"], dtype=np.float64)
    down_ok = np.asarray(cols["down_guard_ok_4st"], dtype=np.uint8) != 0
    n_act = tim4["n_act"]
    both_late_2h = np.isfinite(dt0) & (dt0 > 1.8) & np.isfinite(dt1) & (dt1 > 1.8)

    rescue_2h = (
        (n_act == 2) & down_ok & tim4["clean_both"] & both_late_2h
        & np.isfinite(dt_bs) & (dt_bs > t2_min) & (dt_bs < 140.0)
        & np.isfinite(rf_k6) & (rf_k6 > 2.5)
        & np.isfinite(dchi2_bs) & (dchi2_bs > 0.0)
        & np.isfinite(q_max_mip) & (q_max_mip < 1.6)
    )
    rescue_pass = tim4["pass_t0_quiet"] | tim4["pass_t1_1hit"] | tim4["pass_t2_2hit"] | rescue_2h
    return {
        "q_max_mip_vn": q_max_mip,
        "t2_min_bstof_rescue": t2_min,
        "bstof_rescue_pass": rescue_pass,
    }


def build_discriminant_feature_dict(
    cols: Mapping[str, np.ndarray],
    phys: Mapping[str, np.ndarray],
    bstof: Mapping[str, np.ndarray],
    *,
    include_width_for_gate2_only: bool = False,
) -> dict[str, np.ndarray]:
    """Assemble clean physics + BS-TOF feature dictionary. Width exposed ONLY for Gate 2 audit!"""
    out: dict[str, np.ndarray] = {
        "dchi2_ift": np.asarray(phys["dchi2_ift"], dtype=np.float64),
        "D2_ift": np.asarray(phys["D2_ift"], dtype=np.float64),
        "z_kink": np.asarray(phys["z_kink"], dtype=np.float64),
        "Z_ift": np.asarray(phys["Z_ift"], dtype=np.float64),
        "delta_p10_4st": np.asarray(phys["delta_p10_4st"], dtype=np.float64),
        "N_ift_excess": np.asarray(phys["N_ift_excess"], dtype=np.float64),
        "S_vtx": np.asarray(phys["S_vtx"], dtype=np.float64),
        "R_v1_v2": np.asarray(phys["R_v1_v2"], dtype=np.float64),
        "R_ps_v2": np.asarray(phys["R_ps_v2"], dtype=np.float64),
        "tim_q_offhem_clean_4st": np.asarray(phys["tim_q_offhem_clean_4st"], dtype=np.float64),
        "dt_comb_bs_4st": np.asarray(cols["dt_comb_bs_4st"], dtype=np.float64),
        "dchi2_back_2x2_4st": np.asarray(cols["dchi2_back_2x2_4st"], dtype=np.float64),
        "rf_comb_dist_k6_4st": np.asarray(cols["rf_comb_dist_k6_4st"], dtype=np.float64),
        "q_max_mip_vn": np.asarray(bstof["q_max_mip_vn"], dtype=np.float64),
    }
    if include_width_for_gate2_only:
        pmt_w = get_pmt_array(cols, "pmt_width", 16).astype(np.float64)
        out["VetoNu0_width"] = pmt_w[:, PMT_VN0]
        out["VetoNu1_width"] = pmt_w[:, PMT_VN1]
    return out


# ---------------------------------------------------------------------------
# 4. Gate-2 5D-Optics-Matched CR-Prompt Domain-Shift Audit + Leak-Free DCTR
# ---------------------------------------------------------------------------

def _extract_5d_optics_raw(cols: Mapping[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Return raw (unimputed!) 5D incoming phase space `(x0, y0, tx0, ty0, ln p0)`."""
    x0 = sanitize_extrap(cols["t4_x0"][mask])
    y0 = sanitize_extrap(cols["t4_y0"][mask])
    px0 = np.asarray(cols["t4_px0"][mask], dtype=np.float64)
    py0 = np.asarray(cols["t4_py0"][mask], dtype=np.float64)
    pz0 = np.asarray(cols["t4_pz0"][mask], dtype=np.float64)
    p0 = np.asarray(cols["t4_p0"][mask], dtype=np.float64)
    pz_ok = np.isfinite(pz0) & (np.abs(pz0) > 1.0e-3)
    p_ok = np.isfinite(p0) & (p0 > 1.0e-3)
    tx0 = np.where(pz_ok, px0 / np.where(pz_ok, pz0, 1.0), np.nan)
    ty0 = np.where(pz_ok, py0 / np.where(pz_ok, pz0, 1.0), np.nan)
    lnp = np.where(p_ok, np.log(np.where(p_ok, p0, 1.0)), np.nan)
    return np.column_stack([x0, y0, tx0, ty0, lnp])


def _fit_transform_5d_optics(
    X_fit: np.ndarray,
    w_fit: np.ndarray,
    X_apply_list: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Fit 5D medians/(mu, sd) strictly on training fold and return standardized + quadratic views."""
    med = np.array([float(np.nanmedian(X_fit[:, j])) if np.any(np.isfinite(X_fit[:, j])) else 0.0 for j in range(5)])
    Xf = X_fit.copy()
    for j in range(5):
        Xf[~np.isfinite(Xf[:, j]), j] = med[j]
    if float(np.sum(w_fit)) > 0.0:
        mu = np.average(Xf, axis=0, weights=w_fit)
        sd = np.maximum(np.sqrt(np.average((Xf - mu) ** 2, axis=0, weights=w_fit)), 1.0e-6)
    else:
        mu = np.mean(Xf, axis=0)
        sd = np.maximum(np.std(Xf, axis=0), 1.0e-6)
    out = []
    for Xa in X_apply_list:
        A = Xa.copy()
        for j in range(5):
            A[~np.isfinite(A[:, j]), j] = med[j]
        Z = np.clip((A - mu) / sd, -5.0, 5.0)
        out.append(np.column_stack([Z, Z * Z]))
    return out


def _fit_optics_classifier_on_fold(
    Xd5_raw_tr: np.ndarray,
    wd_tr: np.ndarray,
    Xf5_raw_tr: np.ndarray,
    wf_tr: np.ndarray,
    Xf5_raw_targets: Sequence[np.ndarray],
    seed: int,
) -> list[np.ndarray]:
    """Fit 5D optics density ratio strictly on `!= fold` and return multiplicative weights on targets."""
    if float(np.sum(wd_tr)) <= 0.0 or float(np.sum(wf_tr)) <= 0.0:
        return [np.ones(t.shape[0], dtype=np.float64) for t in Xf5_raw_targets]
    mats = _fit_transform_5d_optics(Xd5_raw_tr, wd_tr, [Xd5_raw_tr, Xf5_raw_tr, *Xf5_raw_targets])
    Xd_q, Xf_q = mats[0], mats[1]
    X_tr = np.vstack([Xd_q, Xf_q])
    y_tr = np.concatenate([np.ones(Xd_q.shape[0], dtype=np.int32), np.zeros(Xf_q.shape[0], dtype=np.int32)])
    w_tr = np.concatenate([
        wd_tr / max(float(np.sum(wd_tr)), 1.0e-12),
        wf_tr / max(float(np.sum(wf_tr)), 1.0e-12),
    ])
    clf = LogisticRegression(C=0.5, max_iter=300, random_state=seed)
    clf.fit(X_tr, y_tr, sample_weight=w_tr * len(w_tr))
    out_mults = []
    for Xt_q in mats[2:]:
        p = np.clip(clf.predict_proba(Xt_q)[:, 1], 0.05, 0.95)
        out_mults.append(np.clip(p / (1.0 - p), 0.20, 5.0))
    return out_mults


def run_gate2_5d_optics_and_dctr(
    data_cols: Mapping[str, np.ndarray],
    fluka_cols: Mapping[str, np.ndarray],
    data_fdict_g2: Mapping[str, np.ndarray],
    fluka_fdict_g2: Mapping[str, np.ndarray],
    all_samples: Mapping[str, Mapping[str, np.ndarray]],
    all_fdicts_clean: Mapping[str, Mapping[str, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    Strictly leak-free Gate-2 5D-Optics-Matched Data vs FLUKA `CR-Prompt (W1)` Audit + DCTR:
      - Matching W1 Prompt-2H selection on BOTH Data (excl. 8248, dead HV, non-coll) AND FLUKA.
      - ALL 5D optics medians/(mu, sd), optics classifiers, and DCTR scalers fit strictly
        inside `for fold in (0, 1):` using ONLY `!= fold` (ZERO OOF leakage!).
      - Hard-quarantines VetoNu_width ALWAYS; marks NaN KS/AUC as `UNAVAILABLE` (never `CLEAN`).
    """
    runs_d = np.asarray(data_cols["run"], dtype=np.uint32)
    flags_d = np.asarray(data_cols["flags_s231"], dtype=np.uint32)
    dc64_d = np.asarray(data_cols["dist_coll"], dtype=np.int64)
    not_raw25_d = (
        (np.asarray(data_cols["stream_tag"], dtype=np.uint8) != np.uint8(3))
        if "stream_tag" in data_cols
        else np.ones(runs_d.size, dtype=bool)
    )
    w_d_all = _clean_weights(data_cols["sample_weight"])
    m_d = (
        not_raw25_d
        & (w_d_all > 0.0)
        & (runs_d != np.uint32(EXCLUDED_RUN_8248))
        & (dc64_d == 0) & (np.abs(dc64_d) < MAX_DIST_COLL_VALID)
        & ((flags_d & np.uint32(F231_BAD_BCID_3564 | F231_DEAD_VN_HV)) == 0)
        & (~np.isin(runs_d, list(DEAD_VN_HV_RUNS)))
        & ((flags_d & np.uint32(F231_IS_W1_PROMPT2H)) != 0)
        & (np.asarray(data_cols["t4_valid"], dtype=np.uint8) == 1)
    )

    # Matching W1 Prompt-2H selection on FLUKA MC (no LHC BCID table in MC -> dist_coll=999999 sentinel)!
    flags_f = np.asarray(fluka_cols["flags_s231"], dtype=np.uint32)
    pmt_qf = get_pmt_array(fluka_cols, "pmt_q_raw", 16).astype(np.float64)
    pmt_stf = get_pmt_array(fluka_cols, "pmt_status", 16).astype(np.int32)
    dt0_f = np.asarray(fluka_cols["dt0_4st"], dtype=np.float64)
    dt1_f = np.asarray(fluka_cols["dt1_4st"], dtype=np.float64)
    stf_ok = ((pmt_stf[:, PMT_VN0] == 0) | (pmt_stf[:, PMT_VN0] == 512)) & ((pmt_stf[:, PMT_VN1] == 0) | (pmt_stf[:, PMT_VN1] == 512))
    fluka_w1 = (
        stf_ok
        & np.isfinite(pmt_qf[:, PMT_VN0]) & (pmt_qf[:, PMT_VN0] >= 30.0)
        & np.isfinite(pmt_qf[:, PMT_VN1]) & (pmt_qf[:, PMT_VN1] >= 30.0)
        & np.isfinite(dt0_f) & (np.abs(dt0_f) <= 1.5)
        & np.isfinite(dt1_f) & (np.abs(dt1_f) <= 1.5)
    )
    m_f = (
        ((flags_f & np.uint32(F231_BAD_BCID_3564)) == 0)
        & (_clean_weights(fluka_cols["sample_weight"]) > 0.0)
        & (np.asarray(fluka_cols["t4_valid"], dtype=np.uint8) == 1)
        & fluka_w1
    )

    nd, nf = int(np.count_nonzero(m_d)), int(np.count_nonzero(m_f))
    if nd < 40 or nf < 40:
        raise RuntimeError(f"Insufficient W1 CR-Prompt events for Gate 2 audit: Data={nd}, FLUKA={nf}")

    Xd5_raw = _extract_5d_optics_raw(data_cols, m_d)
    Xf5_raw = _extract_5d_optics_raw(fluka_cols, m_f)
    wd_base = _clean_weights(data_cols["sample_weight"][m_d])
    wf_base = _clean_weights(fluka_cols["sample_weight"][m_f])
    fd_fold = (np.asarray(data_cols["uid64"][m_d], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
    ff_fold = (np.asarray(fluka_cols["uid64"][m_f], dtype=np.uint64) & np.uint64(1)).astype(np.int8)

    # Strictly leak-free 2-fold OOF 5D optics weights for Gate-2 audit AND separate fold-internal weights for DCTR!
    w_opt_mult_oof = np.ones(nf, dtype=np.float64)
    w_opt_mult_tr_by_fold: list[np.ndarray] = []
    for fold in (0, 1):
        tr_d = fd_fold != fold
        tr_f = ff_fold != fold
        te_f = ff_fold == fold
        if not (
            np.any(tr_d) and np.any(tr_f) and np.any(te_f)
            and float(np.sum(wd_base[tr_d])) > 0.0 and float(np.sum(wf_base[tr_f])) > 0.0
        ):
            w_opt_mult_tr_by_fold.append(np.ones(int(np.count_nonzero(tr_f)), dtype=np.float64))
            continue
        # Fit strictly on `!= fold`; evaluate on `te_f` (for OOF audit) AND `tr_f` (for fold-internal DCTR!)
        mult_te, mult_tr = _fit_optics_classifier_on_fold(
            Xd5_raw[tr_d], wd_base[tr_d], Xf5_raw[tr_f], wf_base[tr_f],
            [Xf5_raw[te_f], Xf5_raw[tr_f]], seed=2310 + fold,
        )
        w_opt_mult_oof[te_f] = mult_te
        w_opt_mult_tr_by_fold.append(mult_tr)

    w_opt_fluka = wf_base * w_opt_mult_oof
    w_opt_fluka = w_opt_fluka / max(float(np.mean(w_opt_fluka)), 1.0e-12)
    w_data_u = wd_base / max(float(np.mean(wd_base)), 1.0e-12)
    n_eff_opt = float((np.sum(w_opt_fluka) ** 2) / max(np.sum(w_opt_fluka**2), 1.0e-12))

    audit_rows: list[dict[str, Any]] = []
    quarantined: list[str] = list(HARD_QUARANTINED_WIDTH_FEATURES)
    unavailable: list[str] = []
    clean_feats: list[str] = []

    for feat in DISC_AUDIT_FEATURES:
        xd = np.asarray(data_fdict_g2[feat][m_d], dtype=np.float64)
        xf = np.asarray(fluka_fdict_g2[feat][m_f], dtype=np.float64)
        ks_val = weighted_ks_1d(xd, w_data_u, xf, w_opt_fluka)
        auc_val = weighted_1d_auc(xd, w_data_u, xf, w_opt_fluka)
        abs_auc_dev = abs(auc_val - 0.5) if math.isfinite(auc_val) else float("nan")

        reasons: list[str] = []
        if feat in HARD_QUARANTINED_SET:
            reasons.append("hard_quarantine_vetonu_width")
        if not (math.isfinite(ks_val) and math.isfinite(abs_auc_dev)):
            reasons.append("insufficient_finite_data_or_fluka")
        else:
            if ks_val >= 0.10:
                reasons.append(f"KS={ks_val:.4f}>=0.10")
            if abs_auc_dev >= 0.06:
                reasons.append(f"|AUC-0.5|={abs_auc_dev:.4f}>=0.06")

        if feat in HARD_QUARANTINED_SET:
            status = "QUARANTINED"
        elif not (math.isfinite(ks_val) and math.isfinite(abs_auc_dev)):
            status = "UNAVAILABLE"
            unavailable.append(feat)
            if feat not in quarantined:
                quarantined.append(feat)
        elif reasons:
            status = "QUARANTINED"
            if feat not in quarantined:
                quarantined.append(feat)
        else:
            status = "CLEAN"
            clean_feats.append(feat)

        audit_rows.append(
            {
                "feature": feat,
                "n_data_cr": int(np.count_nonzero(np.isfinite(xd))),
                "n_fluka_cr": int(np.count_nonzero(np.isfinite(xf))),
                "ks_5d_matched": ks_val,
                "auc_1d_5d_matched": auc_val,
                "abs_auc_minus_0p5": abs_auc_dev,
                "status": status,
                "reason": ";".join(reasons) if reasons else "pass",
            }
        )

    assert not (set(clean_feats) & HARD_QUARANTINED_SET), "Width feature leaked into clean_feats!"

    # DCTR excludes VetoNu timing AND q_max_mip_vn (pure track/shower consistency envelope!)
    dctr_exclude = {"dt_comb_bs_4st", "dchi2_back_2x2_4st", "rf_comb_dist_k6_4st", "q_max_mip_vn"} | HARD_QUARANTINED_SET
    dctr_feats = [f for f in clean_feats if f not in dctr_exclude]
    if not dctr_feats:
        dctr_out = {s: np.ones(int(len(c["uid64"])), dtype=np.float64) for s, c in all_samples.items()}
        summary = {
            "n_data_cr_prompt": nd, "n_fluka_cr_prompt": nf, "optics_5d_n_eff_fluka": n_eff_opt,
            "clean_features": clean_feats, "unavailable_features": unavailable,
            "gate2_quarantined_features": quarantined, "dctr_features": [],
            "dctr_fluka_cr_mean": 1.0, "dctr_fluka_cr_std": 0.0,
        }
        return summary, audit_rows, dctr_out

    def _raw_mat(fdict: Mapping[str, np.ndarray], mask: np.ndarray | None) -> np.ndarray:
        return np.column_stack([np.asarray(fdict[f] if mask is None else fdict[f][mask], dtype=np.float64) for f in dctr_feats])

    Xd_raw_c = _raw_mat(data_fdict_g2, m_d)
    Xf_raw_c = _raw_mat(fluka_fdict_g2, m_f)

    # Strictly leak-free 2-fold DCTR: scaler + fold-internal optics weights fit ONLY on `!= fold`!
    dctr_fold_bundle: list[tuple[LogisticRegression, np.ndarray, np.ndarray] | None] = []
    for fold in (0, 1):
        tr_d = fd_fold != fold
        tr_f = ff_fold != fold
        if (
            int(np.count_nonzero(tr_d)) < 5 or int(np.count_nonzero(tr_f)) < 5
            or float(np.sum(wd_base[tr_d])) <= 0.0 or float(np.sum(wf_base[tr_f])) <= 0.0
        ):
            dctr_fold_bundle.append(None)
            continue
        Xd_tr_r, Xf_tr_r = Xd_raw_c[tr_d], Xf_raw_c[tr_f]
        med_f = np.array([float(np.nanmedian(Xd_tr_r[:, j])) if np.any(np.isfinite(Xd_tr_r[:, j])) else 0.0 for j in range(len(dctr_feats))])
        sd_f = np.array([max(float(np.nanstd(Xd_tr_r[:, j])), 1.0e-4) if np.any(np.isfinite(Xd_tr_r[:, j])) else 1.0 for j in range(len(dctr_feats))])

        def _std_c(M: np.ndarray) -> np.ndarray:
            A = M.copy()
            for j in range(A.shape[1]):
                A[~np.isfinite(A[:, j]), j] = med_f[j]
            return np.clip((A - med_f) / sd_f, -6.0, 6.0)

        X_tr = np.vstack([_std_c(Xd_tr_r), _std_c(Xf_tr_r)])
        y_tr = np.concatenate([np.ones(Xd_tr_r.shape[0], dtype=np.int32), np.zeros(Xf_tr_r.shape[0], dtype=np.int32)])
        wf_tr_opt = wf_base[tr_f] * w_opt_mult_tr_by_fold[fold]
        w_tr = np.concatenate([
            wd_base[tr_d] / max(float(np.sum(wd_base[tr_d])), 1.0e-12),
            wf_tr_opt / max(float(np.sum(wf_tr_opt)), 1.0e-12),
        ])
        clf = LogisticRegression(C=0.25, max_iter=300, random_state=23100 + fold)
        clf.fit(X_tr, y_tr, sample_weight=w_tr * len(w_tr))
        dctr_fold_bundle.append((clf, med_f, sd_f))

    dctr_out: dict[str, np.ndarray] = {}
    for sname, cols in all_samples.items():
        ns = int(len(cols["uid64"]))
        if ns == 0:
            dctr_out[sname] = np.ones(0, dtype=np.float64)
            continue
        Xs_raw = _raw_mat(all_fdicts_clean[sname], None)

        def _pred_fold(fi: int, M: np.ndarray) -> np.ndarray:
            bundle_i = dctr_fold_bundle[fi]
            if bundle_i is None:
                return np.full(M.shape[0], 0.5, dtype=np.float64)
            clf_i, mf_i, sf_i = bundle_i
            A = M.copy()
            for j in range(A.shape[1]):
                A[~np.isfinite(A[:, j]), j] = mf_i[j]
            Z = np.clip((A - mf_i) / sf_i, -6.0, 6.0)
            return np.clip(clf_i.predict_proba(Z)[:, 1], 0.10, 0.90)

        if sname in ("data", "fluka"):
            f_s = (np.asarray(cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
            w_s = np.ones(ns, dtype=np.float64)
            for fold in (0, 1):
                mf_i = f_s == fold
                if np.any(mf_i):
                    p = _pred_fold(fold, Xs_raw[mf_i])
                    w_s[mf_i] = np.clip(p / (1.0 - p), 0.25, 4.0)
            dctr_out[sname] = w_s
        else:
            p_avg = 0.5 * (_pred_fold(0, Xs_raw) + _pred_fold(1, Xs_raw))
            dctr_out[sname] = np.clip(p_avg / (1.0 - p_avg), 0.25, 4.0)

    dctr_f_vals = dctr_out["fluka"][m_f]
    if float(np.sum(w_opt_fluka)) > 0.0:
        dctr_f_mean = float(np.average(dctr_f_vals, weights=w_opt_fluka))
        dctr_f_std = float(math.sqrt(np.average((dctr_f_vals - dctr_f_mean) ** 2, weights=w_opt_fluka)))
    else:
        dctr_f_mean = float(np.mean(dctr_f_vals))
        dctr_f_std = float(np.std(dctr_f_vals))

    summary = {
        "n_data_cr_prompt": nd,
        "n_fluka_cr_prompt": nf,
        "optics_5d_n_eff_fluka": n_eff_opt,
        "clean_features": clean_feats,
        "unavailable_features": unavailable,
        "gate2_quarantined_features": quarantined,
        "dctr_features": dctr_feats,
        "dctr_fluka_cr_mean": dctr_f_mean,
        "dctr_fluka_cr_std": dctr_f_std,
    }
    return summary, audit_rows, dctr_out


# ---------------------------------------------------------------------------
# 5. Benchmark (a): Data-CR-Anchored Factorized GA2M / EBM LLR (2-Fold OOF)
# ---------------------------------------------------------------------------

def _kish_neff(w: np.ndarray) -> float:
    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    return (sw * sw / sw2) if sw2 > 1.0e-18 else 0.0


def _fit_1d_log_density_ratio(
    x_sig: np.ndarray,
    w_sig: np.ndarray,
    x_bkg: np.ndarray,
    w_bkg: np.ndarray,
    *,
    n_bins: int = 24,
    smooth_alpha: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted quantile-binned 1D log-density ratio scaled by Kish N_eff & renormalized after 3-pt smoothing."""
    ms = np.isfinite(x_sig) & np.isfinite(w_sig) & (w_sig > 0.0)
    mb = np.isfinite(x_bkg) & np.isfinite(w_bkg) & (w_bkg > 0.0)
    xs, ws = x_sig[ms], w_sig[ms]
    xb, wb = x_bkg[mb], w_bkg[mb]
    if xs.size < 20 or xb.size < 20:
        return np.array([-1.0e9, 1.0e9]), np.array([0.0])
    comb = np.concatenate([xs, xb])
    edges = np.unique(np.quantile(comb, np.linspace(0.01, 0.99, n_bins + 1)))
    if edges.size < 3:
        return np.array([-1.0e9, 1.0e9]), np.array([0.0])
    edges[0], edges[-1] = -1.0e12, +1.0e12

    neff_s = _kish_neff(ws)
    neff_b = _kish_neff(wb)
    ws_n = ws * (neff_s / max(float(np.sum(ws)), 1.0e-12))
    wb_n = wb * (neff_b / max(float(np.sum(wb)), 1.0e-12))
    hs, _ = np.histogram(xs, bins=edges, weights=ws_n)
    hb, _ = np.histogram(xb, bins=edges, weights=wb_n)
    ps = (hs.astype(np.float64) + smooth_alpha) / (float(np.sum(hs)) + smooth_alpha * hs.size)
    pb = (hb.astype(np.float64) + smooth_alpha) / (float(np.sum(hb)) + smooth_alpha * hb.size)
    if ps.size >= 3:
        ps_s, pb_s = ps.copy(), pb.copy()
        ps_s[1:-1] = 0.25 * ps[:-2] + 0.50 * ps[1:-1] + 0.25 * ps[2:]
        pb_s[1:-1] = 0.25 * pb[:-2] + 0.50 * pb[1:-1] + 0.25 * pb[2:]
        # Exact PDF renormalization after boundary-preserving 3-pt smoothing!
        ps = ps_s / max(float(np.sum(ps_s)), 1.0e-15)
        pb = pb_s / max(float(np.sum(pb_s)), 1.0e-15)
    llr = np.clip(np.log(ps / pb), -4.0, 4.0)
    return edges, llr


def _eval_1d_llr(x: np.ndarray, edges: np.ndarray, llr_bins: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape[0], dtype=np.float64)
    fin = np.isfinite(x)
    if np.any(fin):
        bi = np.clip(np.searchsorted(edges, x[fin], side="right") - 1, 0, llr_bins.size - 1)
        out[fin] = llr_bins[bi]
    return out


def _fit_2d_interaction_residual(
    x1_s: np.ndarray,
    x2_s: np.ndarray,
    w_s: np.ndarray,
    x1_b: np.ndarray,
    x2_b: np.ndarray,
    w_b: np.ndarray,
    *,
    n_bins: int = 6,
    smooth_alpha: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-centered weighted 2D GA2M interaction residual scaled by Kish N_eff."""
    ms = np.isfinite(x1_s) & np.isfinite(x2_s) & np.isfinite(w_s) & (w_s > 0.0)
    mb = np.isfinite(x1_b) & np.isfinite(x2_b) & np.isfinite(w_b) & (w_b > 0.0)
    if int(np.count_nonzero(ms)) < 40 or int(np.count_nonzero(mb)) < 40:
        return np.array([-1e9, 1e9]), np.array([-1e9, 1e9]), np.zeros((1, 1))
    e1 = np.unique(np.quantile(np.concatenate([x1_s[ms], x1_b[mb]]), np.linspace(0.02, 0.98, n_bins + 1)))
    e2 = np.unique(np.quantile(np.concatenate([x2_s[ms], x2_b[mb]]), np.linspace(0.02, 0.98, n_bins + 1)))
    if e1.size < 3 or e2.size < 3:
        return np.array([-1e9, 1e9]), np.array([-1e9, 1e9]), np.zeros((1, 1))
    e1[0], e1[-1] = -1.0e12, +1.0e12
    e2[0], e2[-1] = -1.0e12, +1.0e12
    ws_n = w_s[ms] * (_kish_neff(w_s[ms]) / max(float(np.sum(w_s[ms])), 1.0e-12))
    wb_n = w_b[mb] * (_kish_neff(w_b[mb]) / max(float(np.sum(w_b[mb])), 1.0e-12))
    hs, _, _ = np.histogram2d(x1_s[ms], x2_s[ms], bins=[e1, e2], weights=ws_n)
    hb, _, _ = np.histogram2d(x1_b[mb], x2_b[mb], bins=[e1, e2], weights=wb_n)
    ps = (hs + smooth_alpha) / (np.sum(hs) + smooth_alpha * hs.size)
    pb = (hb + smooth_alpha) / (np.sum(hb) + smooth_alpha * hb.size)
    ps_ind = np.outer(np.sum(ps, axis=1), np.sum(ps, axis=0))
    pb_ind = np.outer(np.sum(pb, axis=1), np.sum(pb, axis=0))
    inter = np.clip(np.log((ps / np.maximum(ps_ind, 1e-12)) / (pb / np.maximum(pb_ind, 1e-12))), -2.0, 2.0)
    return e1, e2, inter


def _eval_2d_inter(x1: np.ndarray, x2: np.ndarray, e1: np.ndarray, e2: np.ndarray, mat: np.ndarray) -> np.ndarray:
    out = np.zeros(x1.shape[0], dtype=np.float64)
    fin = np.isfinite(x1) & np.isfinite(x2)
    if np.any(fin):
        i1 = np.clip(np.searchsorted(e1, x1[fin], side="right") - 1, 0, mat.shape[0] - 1)
        i2 = np.clip(np.searchsorted(e2, x2[fin], side="right") - 1, 0, mat.shape[1] - 1)
        out[fin] = mat[i1, i2]
    return out


def run_ga2m_llr_benchmark(
    all_samples: Mapping[str, Mapping[str, np.ndarray]],
    all_fdicts_clean: Mapping[str, Mapping[str, np.ndarray]],
    sig_mask_genie: np.ndarray,
    bkg_mask_data_cr: np.ndarray,
    ga2m_features: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Strictly 2-fold `uid64 % 2` OOF Factorized Data-CR-Anchored GA2M / EBM LLR."""
    assert not (set(ga2m_features) & HARD_QUARANTINED_SET), "Quarantined width feature in GA2M!"
    g_cols = all_samples["genie"]
    d_cols = all_samples["data"]
    gf_fold = (np.asarray(g_cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
    df_fold = (np.asarray(d_cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
    wg_all = _clean_weights(g_cols["sample_weight"])
    wd_all = _clean_weights(d_cols["sample_weight"])

    if len(ga2m_features) == 0:
        zeros = {s: np.zeros(int(len(c["uid64"])), dtype=np.float64) for s, c in all_samples.items()}
        return zeros, {"features": [], "pairs_2d": [], "oof_roc_auc": float("nan"), "note": "no_clean_features"}

    pairs_2d = (
        ("dt_comb_bs_4st", "q_max_mip_vn"),
        ("D2_ift", "S_vtx"),
        ("dchi2_ift", "N_ift_excess"),
    )
    active_pairs = [(a, b) for a, b in pairs_2d if a in ga2m_features and b in ga2m_features]

    fold_models: list[dict[str, Any]] = []
    for fold in (0, 1):
        ms = sig_mask_genie & (gf_fold != fold)
        mb = bkg_mask_data_cr & (df_fold != fold)
        m1d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for f in ga2m_features:
            m1d[f] = _fit_1d_log_density_ratio(
                all_fdicts_clean["genie"][f][ms], wg_all[ms],
                all_fdicts_clean["data"][f][mb], wd_all[mb],
            )
        m2d: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for fa, fb in active_pairs:
            m2d[(fa, fb)] = _fit_2d_interaction_residual(
                all_fdicts_clean["genie"][fa][ms], all_fdicts_clean["genie"][fb][ms], wg_all[ms],
                all_fdicts_clean["data"][fa][mb], all_fdicts_clean["data"][fb][mb], wd_all[mb],
            )
        fold_models.append({"m1d": m1d, "m2d": m2d})

    def _eval_model(mod: Mapping[str, Any], fdict: Mapping[str, np.ndarray], idx_mask: np.ndarray | None = None) -> np.ndarray:
        n_loc = int(np.count_nonzero(idx_mask)) if idx_mask is not None else len(next(iter(fdict.values())))
        acc = np.zeros(n_loc, dtype=np.float64)
        for f, (edges, llr_b) in mod["m1d"].items():
            arr = fdict[f] if idx_mask is None else fdict[f][idx_mask]
            acc += _eval_1d_llr(arr, edges, llr_b)
        for (fa, fb), (e1, e2, mat) in mod["m2d"].items():
            a1 = fdict[fa] if idx_mask is None else fdict[fa][idx_mask]
            a2 = fdict[fb] if idx_mask is None else fdict[fb][idx_mask]
            acc += 0.5 * _eval_2d_inter(a1, a2, e1, e2, mat)
        return np.clip(acc, -15.0, 15.0)

    scores: dict[str, np.ndarray] = {}
    for sname, cols in all_samples.items():
        ns = int(len(cols["uid64"]))
        if ns == 0:
            scores[sname] = np.zeros(0, dtype=np.float64)
            continue
        if sname in ("genie", "data"):
            f_s = (np.asarray(cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
            out = np.zeros(ns, dtype=np.float64)
            for fold in (0, 1):
                mf = f_s == fold
                if np.any(mf):
                    out[mf] = _eval_model(fold_models[fold], all_fdicts_clean[sname], mf)
            scores[sname] = out
        else:
            scores[sname] = 0.5 * (
                _eval_model(fold_models[0], all_fdicts_clean[sname])
                + _eval_model(fold_models[1], all_fdicts_clean[sname])
            )

    y_oof = np.concatenate([
        np.ones(int(np.count_nonzero(sig_mask_genie)), dtype=np.int8),
        np.zeros(int(np.count_nonzero(bkg_mask_data_cr)), dtype=np.int8),
    ])
    s_oof = np.concatenate([scores["genie"][sig_mask_genie], scores["data"][bkg_mask_data_cr]])
    w_oof = np.concatenate([
        wg_all[sig_mask_genie] / max(float(np.sum(wg_all[sig_mask_genie])), 1.0e-12),
        wd_all[bkg_mask_data_cr] / max(float(np.sum(wd_all[bkg_mask_data_cr])), 1.0e-12),
    ])
    sw_sig_g = float(np.sum(wg_all[sig_mask_genie]))
    sw_bkg_d = float(np.sum(wd_all[bkg_mask_data_cr]))
    if np.unique(y_oof).size == 2 and sw_sig_g > 0.0 and sw_bkg_d > 0.0:
        try:
            auc_oof = float(roc_auc_score(y_oof, s_oof, sample_weight=w_oof))
        except ValueError:
            auc_oof = float("nan")
    else:
        auc_oof = float("nan")
    return scores, {"features": list(ga2m_features), "pairs_2d": [list(p) for p in active_pairs], "oof_roc_auc": auc_oof}


# ---------------------------------------------------------------------------
# 6. Benchmark (b): Monotonic + Input-Jacobian-Penalized + Double-ABCDisCo (FP64)
# ---------------------------------------------------------------------------

def _torch_ucentered_dcor2_fp64(x: Any, y: Any) -> Any:
    """
    Exact differentiable Székely-Rizzo (2014) U-centered unbiased FP64 squared distance
    correlation R*^2_m(x, y) on uniform (PPS-drawn) mini-batch (zero O(1/m) independence bias!).
    """
    import torch  # type: ignore

    if x.ndim == 1:
        x = x.unsqueeze(1)
    if y.ndim == 1:
        y = y.unsqueeze(1)
    m = x.shape[0]
    if m < 4:
        return torch.zeros((), dtype=torch.float64, device=x.device)
    eye = torch.eye(m, dtype=torch.float64, device=x.device)
    off = 1.0 - eye

    dx = x.unsqueeze(1) - x.unsqueeze(0)
    a = torch.sqrt(torch.sum(dx * dx, dim=2) + 1.0e-12) * off
    dy = y.unsqueeze(1) - y.unsqueeze(0)
    b = torch.sqrt(torch.sum(dy * dy, dim=2) + 1.0e-12) * off

    inv_m2 = 1.0 / float(m - 2)
    inv_m12 = 1.0 / float((m - 1) * (m - 2))
    ar = a.sum(dim=1)
    am = ar.sum()
    A = (a - ar.unsqueeze(1) * inv_m2 - ar.unsqueeze(0) * inv_m2 + am * inv_m12) * off

    br = b.sum(dim=1)
    bm = br.sum()
    B = (b - br.unsqueeze(1) * inv_m2 - br.unsqueeze(0) * inv_m2 + bm * inv_m12) * off

    inv_m3 = 1.0 / float(m * (m - 3))
    dcov2_xy = (A * B).sum() * inv_m3
    dcov2_xx = (A * A).sum() * inv_m3
    dcov2_yy = (B * B).sum() * inv_m3
    denom = torch.sqrt(torch.clamp(dcov2_xx, min=1.0e-18) * torch.clamp(dcov2_yy, min=1.0e-18))
    return torch.clamp(dcov2_xy, min=0.0) / denom


def _train_eval_mono_abcdisco_fold_inner(
    X_pos_tr: np.ndarray,
    X_neg_tr: np.ndarray,
    X_free_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    r_vn_tr: np.ndarray,
    tq_vn_tr: np.ndarray,
    eval_inputs: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    device_str: str,
    seed: int,
    n_epochs: int = 35,
    batch_size: int = 512,
    lambda_jac: float = 2.5e-3,
    lambda_dcor_r: float = 25.0,
    lambda_dcor_tq: float = 25.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """
    Nested GPU helper frame using class-balanced PPS weighted mini-batch sampling
    (`half_b` signal + `half_b` background drawn with `p = w / sum(w)` -> unit batch
    weights, full `N_eff = half_b`, exact U-centered Székely-Rizzo dCor^2 penalty!).
    All GPU tensors go out of scope before `_release_gpu_pools()`.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    torch.manual_seed(seed)
    dev = torch.device(device_str)

    n_mono = X_pos_tr.shape[1] + X_neg_tr.shape[1]
    n_free = X_free_tr.shape[1]

    class MonoLinear(nn.Module):
        def __init__(self, d_in: int, d_out: int) -> None:
            super().__init__()
            # Seeded random symmetry-breaking init (prevents rank-1 neuron collapse!)
            raw_init = torch.randn((d_out, d_in), dtype=torch.float64) * 0.45 - 1.2
            b_init = torch.empty((d_out,), dtype=torch.float64).uniform_(-0.2, 0.2)
            self.raw_w = nn.Parameter(raw_init)
            self.b = nn.Parameter(b_init)

        def forward(self, x: Any) -> Any:
            return F.linear(x, F.softplus(self.raw_w), self.b)

    class MonoABCDisCoNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.has_mono = n_mono > 0
            self.has_free = n_free > 0
            if self.has_mono:
                self.m1 = MonoLinear(n_mono, 24)
                self.m2 = MonoLinear(24, 12)
                self.m3 = MonoLinear(12, 1)
            if self.has_free:
                self.f1 = nn.Linear(n_free, 16, dtype=torch.float64)
                self.f2 = nn.Linear(16, 1, dtype=torch.float64)

        def forward(self, xm: Any, xf: Any) -> Any:
            out = None
            if self.has_mono:
                hm = torch.tanh(self.m1(xm))
                hm = torch.tanh(self.m2(hm))
                out = self.m3(hm).squeeze(1)
            if self.has_free:
                hf = torch.tanh(self.f1(xf))
                fo = 0.35 * self.f2(hf).squeeze(1)
                out = fo if out is None else (out + fo)
            assert out is not None
            return out

    model = MonoABCDisCoNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=4.0e-3, weight_decay=1.0e-3)

    X_m_tr = np.hstack([X_pos_tr, -X_neg_tr]).astype(np.float64)
    xm_t = torch.as_tensor(X_m_tr, dtype=torch.float64, device=dev)
    xf_t = torch.as_tensor(X_free_tr, dtype=torch.float64, device=dev)
    y_t = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
    rv_t = torch.as_tensor(r_vn_tr, dtype=torch.float64, device=dev)
    tq_t = torch.as_tensor(tq_vn_tr, dtype=torch.float64, device=dev)

    # Class-balanced PPS sampling probabilities (`p_s = w_s/sum(w_s)`, `p_b = w_b/sum(w_b)`)
    sig_pool = np.flatnonzero((y_tr > 0.5) & (w_tr > 0.0))
    bkg_pool = np.flatnonzero((y_tr < 0.5) & (w_tr > 0.0))
    p_sig = w_tr[sig_pool] / float(np.sum(w_tr[sig_pool]))
    p_bkg = w_tr[bkg_pool] / float(np.sum(w_tr[bkg_pool]))

    rng = np.random.default_rng(seed)
    n_tr = X_m_tr.shape[0]
    half_b = max(32, batch_size // 2)
    steps_per_epoch = min(200, max(12, n_tr // batch_size))
    last_loss = float("nan")
    for _ep in range(n_epochs):
        model.train()
        for _step in range(steps_per_epoch):
            i_s = rng.choice(sig_pool, size=half_b, replace=True, p=p_sig)
            i_b = rng.choice(bkg_pool, size=half_b, replace=True, p=p_bkg)
            idx = np.concatenate([i_s, i_b])
            ib = torch.as_tensor(idx, dtype=torch.long, device=dev)
            xb_m = xm_t[ib].detach().clone().requires_grad_(n_mono > 0)
            xb_f = xf_t[ib].detach().clone().requires_grad_(n_free > 0)
            yb = y_t[ib]
            opt.zero_grad(set_to_none=True)
            logits = model(xb_m, xb_f)
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="mean")

            # Input-Jacobian L2 penalty on PPS-balanced batch (arXiv:1907.11674)
            req_in = tuple(t for t, fl in ((xb_m, n_mono > 0), (xb_f, n_free > 0)) if fl)
            grads = torch.autograd.grad(outputs=logits.sum(), inputs=req_in, create_graph=True, retain_graph=True)
            j2 = sum(torch.sum(g * g, dim=1) for g in grads)
            jac_pen = j2.mean()

            # Exact U-centered Double-ABCDisCo on the uniform PPS background half-batch (arXiv:2007.14400)
            probs_b = torch.sigmoid(logits[half_b:])
            ib_b = ib[half_b:]
            dcor_r = _torch_ucentered_dcor2_fp64(probs_b, rv_t[ib_b])
            dcor_tq = _torch_ucentered_dcor2_fp64(probs_b, tq_t[ib_b])
            dcor_loss = lambda_dcor_r * dcor_r + lambda_dcor_tq * dcor_tq

            loss = bce + lambda_jac * jac_pen + dcor_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            last_loss = float(loss.detach().cpu())

    model.eval()
    preds: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for key, (xp_e, xn_e, xf_e) in eval_inputs.items():
            ne = xp_e.shape[0]
            if ne == 0:
                preds[key] = np.zeros(0, dtype=np.float64)
                continue
            xm_e = np.hstack([xp_e, -xn_e]).astype(np.float64)
            out_e = np.empty(ne, dtype=np.float64)
            for st in range(0, ne, 32768):
                ed = min(ne, st + 32768)
                tm = torch.as_tensor(xm_e[st:ed], dtype=torch.float64, device=dev)
                tf = torch.as_tensor(xf_e[st:ed], dtype=torch.float64, device=dev)
                out_e[st:ed] = torch.sigmoid(model(tm, tf)).detach().cpu().numpy()
            preds[key] = out_e

    return preds, {"final_train_loss": last_loss}


def run_mono_abcdisco_benchmark(
    all_samples: Mapping[str, Mapping[str, np.ndarray]],
    all_fdicts_clean: Mapping[str, Mapping[str, np.ndarray]],
    sig_mask_genie: np.ndarray,
    bkg_mask_data_cr: np.ndarray,
    *,
    gate2_quarantined: Sequence[str] = (),
    device_str: str,
    seed: int = 23111,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Strictly 2-fold `uid64 % 2` OOF Monotonic + Input-Jacobian-Penalized + Double-ABCDisCo
    track-consistency router in strict IEEE-754 FP64 (NEVER re-admits quarantined features!).
    Calls `_release_gpu_pools()` strictly in `finally:` outside nested GPU helper frame.
    """
    q_block = HARD_QUARANTINED_SET | set(gate2_quarantined)
    pos_f = [f for f in MONO_POS_FEATURES if f not in q_block]
    neg_f = [f for f in MONO_NEG_FEATURES if f not in q_block]
    free_f = [f for f in FREE_ROUTER_FEATURES if f not in q_block]
    all_f = pos_f + neg_f + free_f
    assert not (set(all_f) & q_block)

    if len(all_f) == 0:
        half = {s: np.full(int(len(c["uid64"])), 0.5, dtype=np.float64) for s, c in all_samples.items()}
        return half, {
            "mono_pos_features": [], "mono_neg_features": [], "free_features": [],
            "oof_roc_auc": float("nan"), "bkg_cr_dcor_r_vn": 0.0, "bkg_cr_dcor_dt_vn": 0.0,
            "bkg_cr_dcor_q_vn_raw": 0.0, "bkg_cr_dcor_dt_q_2d": 0.0,
            "dcor_gate_all_pass": False, "note": "all_candidate_features_quarantined",
        }

    g_cols = all_samples["genie"]
    d_cols = all_samples["data"]
    gf_fold = (np.asarray(g_cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
    df_fold = (np.asarray(d_cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
    wg_all = _clean_weights(g_cols["sample_weight"])
    wd_all = _clean_weights(d_cols["sample_weight"])

    def _decor_targets(cols: Mapping[str, np.ndarray], fdict: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        rvn = np.hypot(sanitize_extrap(cols["t4_x_vn"]), sanitize_extrap(cols["t4_y_vn"]))
        rvn = np.where(np.isfinite(rvn), rvn, 50.0)
        dt = np.where(np.isfinite(fdict["dt_comb_bs_4st"]), fdict["dt_comb_bs_4st"], 0.0)
        pmt_q = get_pmt_array(cols, "pmt_q_raw", 16).astype(np.float64)
        qraw = np.fmax(
            np.where(np.isfinite(pmt_q[:, PMT_VN0]), pmt_q[:, PMT_VN0], np.nan),
            np.where(np.isfinite(pmt_q[:, PMT_VN1]), pmt_q[:, PMT_VN1], np.nan),
        )
        qraw = np.where(np.isfinite(qraw), qraw, 0.0)
        return rvn, np.column_stack([dt, qraw])

    rvn_g, tq_g = _decor_targets(g_cols, all_fdicts_clean["genie"])
    rvn_d, tq_d = _decor_targets(d_cols, all_fdicts_clean["data"])

    def _build_split_blocks(
        fdict: Mapping[str, np.ndarray],
        stats: Mapping[str, tuple[float, float]],
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def _blk(flist: Sequence[str]) -> np.ndarray:
            if not flist:
                n_loc = int(np.count_nonzero(mask)) if mask is not None else len(next(iter(fdict.values())))
                return np.zeros((n_loc, 0), dtype=np.float64)
            cols_l = []
            for f in flist:
                arr = np.asarray(fdict[f] if mask is None else fdict[f][mask], dtype=np.float64)
                med, sd = stats[f]
                arr = np.where(np.isfinite(arr), arr, med)
                cols_l.append(np.clip((arr - med) / sd, -6.0, 6.0))
            return np.column_stack(cols_l)

        return _blk(pos_f), _blk(neg_f), _blk(free_f)

    scores: dict[str, np.ndarray] = {s: np.zeros(int(len(c["uid64"])), dtype=np.float64) for s, c in all_samples.items()}
    fold_losses: list[float] = []

    for fold in (0, 1):
        ms_tr = sig_mask_genie & (gf_fold != fold)
        mb_tr = bkg_mask_data_cr & (df_fold != fold)
        n_pos_sig = int(np.count_nonzero(ms_tr & (wg_all > 0.0)))
        n_pos_bkg = int(np.count_nonzero(mb_tr & (wd_all > 0.0)))
        if n_pos_sig < 16 or n_pos_bkg < 16:
            raise RuntimeError(
                f"Insufficient positive-weight MonoABCDisCo training rows in fold {fold}: "
                f"n_sig={n_pos_sig}, n_bkg={n_pos_bkg}"
            )

        ws_tr = wg_all[ms_tr] / max(float(np.sum(wg_all[ms_tr])), 1.0e-12)
        wb_tr = wd_all[mb_tr] / max(float(np.sum(wd_all[mb_tr])), 1.0e-12)
        w_tr = np.concatenate([ws_tr, wb_tr]) * float(ws_tr.size + wb_tr.size) * 0.5

        # Weighted standardization strictly inside training fold
        stats: dict[str, tuple[float, float]] = {}
        for f in all_f:
            comb = np.concatenate([all_fdicts_clean["genie"][f][ms_tr], all_fdicts_clean["data"][f][mb_tr]])
            fin = np.isfinite(comb)
            if np.any(fin) and float(np.sum(w_tr[fin])) > 0.0:
                mu_f = float(np.average(comb[fin], weights=w_tr[fin]))
                sd_f = max(float(math.sqrt(np.average((comb[fin] - mu_f) ** 2, weights=w_tr[fin]))), 1.0e-4)
            elif np.any(fin):
                mu_f = float(np.mean(comb[fin]))
                sd_f = max(float(np.std(comb[fin])), 1.0e-4)
            else:
                mu_f, sd_f = 0.0, 1.0
            stats[f] = (mu_f, sd_f)

        xp_s, xn_s, xf_s = _build_split_blocks(all_fdicts_clean["genie"], stats, ms_tr)
        xp_b, xn_b, xf_b = _build_split_blocks(all_fdicts_clean["data"], stats, mb_tr)

        X_pos_tr = np.vstack([xp_s, xp_b])
        X_neg_tr = np.vstack([xn_s, xn_b])
        X_free_tr = np.vstack([xf_s, xf_b])
        y_tr = np.concatenate([np.ones(xp_s.shape[0], dtype=np.float64), np.zeros(xp_b.shape[0], dtype=np.float64)])

        # Standardize & clip [-6, 6] decorrelation targets STRICTLY on background CR rows
        # (prevents W2 -140 ns outliers from landing at -280 sigma in distance matrix!)
        rv_b = rvn_d[mb_tr]
        tq_b = tq_d[mb_tr]
        if float(np.sum(wb_tr)) > 0.0:
            mu_rv = float(np.average(rv_b, weights=wb_tr))
            sd_rv = max(float(math.sqrt(np.average((rv_b - mu_rv) ** 2, weights=wb_tr))), 1.0e-4)
            mu_tq = np.average(tq_b, axis=0, weights=wb_tr)
            sd_tq = np.maximum(np.sqrt(np.average((tq_b - mu_tq) ** 2, axis=0, weights=wb_tr)), 1.0e-4)
        else:
            mu_rv = float(np.mean(rv_b))
            sd_rv = max(float(np.std(rv_b)), 1.0e-4)
            mu_tq = np.mean(tq_b, axis=0)
            sd_tq = np.maximum(np.std(tq_b, axis=0), 1.0e-4)
        rv_tr = np.clip((np.concatenate([rvn_g[ms_tr], rv_b]) - mu_rv) / sd_rv, -6.0, 6.0)
        tq_tr = np.clip((np.vstack([tq_g[ms_tr], tq_b]) - mu_tq[None, :]) / sd_tq[None, :], -6.0, 6.0)

        eval_inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for sname, cols in all_samples.items():
            if int(len(cols["uid64"])) == 0:
                continue
            if sname in ("genie", "data"):
                f_s = (np.asarray(cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
                eval_inputs[sname] = _build_split_blocks(all_fdicts_clean[sname], stats, f_s == fold)
            else:
                eval_inputs[sname] = _build_split_blocks(all_fdicts_clean[sname], stats, None)

        oom_fallback = False
        try:
            preds, f_diag = _train_eval_mono_abcdisco_fold_inner(
                X_pos_tr, X_neg_tr, X_free_tr, y_tr, w_tr, rv_tr, tq_tr, eval_inputs,
                device_str=device_str, seed=seed + 101 * fold,
            )
            fold_losses.append(f_diag["final_train_loss"])
        except RuntimeError as exc:
            if device_str == "cuda" and "out of memory" in str(exc).lower():
                oom_fallback = True
            else:
                raise
        finally:
            # Strictly OUTSIDE nested GPU helper frame (also clears exception frame tensors)!
            _release_gpu_pools()

        if oom_fallback:
            preds, f_diag = _train_eval_mono_abcdisco_fold_inner(
                X_pos_tr, X_neg_tr, X_free_tr, y_tr, w_tr, rv_tr, tq_tr, eval_inputs,
                device_str="cpu", seed=seed + 101 * fold,
            )
            fold_losses.append(f_diag["final_train_loss"])

        for sname, p_arr in preds.items():
            if sname in ("genie", "data"):
                f_s = (np.asarray(all_samples[sname]["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)
                scores[sname][f_s == fold] = p_arr
            else:
                scores[sname] += 0.5 * p_arr

    y_oof = np.concatenate([
        np.ones(int(np.count_nonzero(sig_mask_genie)), dtype=np.int8),
        np.zeros(int(np.count_nonzero(bkg_mask_data_cr)), dtype=np.int8),
    ])
    s_oof = np.concatenate([scores["genie"][sig_mask_genie], scores["data"][bkg_mask_data_cr]])
    w_oof = np.concatenate([
        wg_all[sig_mask_genie] / max(float(np.sum(wg_all[sig_mask_genie])), 1.0e-12),
        wd_all[bkg_mask_data_cr] / max(float(np.sum(wd_all[bkg_mask_data_cr])), 1.0e-12),
    ])
    sw_sig_m = float(np.sum(wg_all[sig_mask_genie]))
    sw_bkg_m = float(np.sum(wd_all[bkg_mask_data_cr]))
    if np.unique(y_oof).size == 2 and sw_sig_m > 0.0 and sw_bkg_m > 0.0:
        try:
            auc_oof = float(roc_auc_score(y_oof, s_oof, sample_weight=w_oof))
        except ValueError:
            auc_oof = float("nan")
    else:
        auc_oof = float("nan")

    s_bkg_oof = scores["data"][bkg_mask_data_cr]
    w_bkg_oof = wd_all[bkg_mask_data_cr]
    dcor_r_vn = compute_dcor_np64(s_bkg_oof, rvn_d[bkg_mask_data_cr], weights=w_bkg_oof)
    dcor_dt_vn = compute_dcor_np64(s_bkg_oof, tq_d[bkg_mask_data_cr, 0], weights=w_bkg_oof)
    dcor_q_vn = compute_dcor_np64(s_bkg_oof, tq_d[bkg_mask_data_cr, 1], weights=w_bkg_oof)
    dcor_dt_q_2d = compute_dcor_np64(s_bkg_oof, tq_d[bkg_mask_data_cr], weights=w_bkg_oof)
    n_eff_bkg_dcor = _kish_neff(w_bkg_oof)

    # Per-CR OOF decorrelation audit (`W1`, `W2`, `CR-LowPz`) so rare high-leverage CRs (e.g. W2) are explicitly audited!
    fl_d_all = np.asarray(d_cols["flags_s231"], dtype=np.uint32)
    per_cr_dcor: dict[str, dict[str, Any]] = {}
    for cr_name, cr_bit in (
        ("W1_Prompt2H", F231_IS_W1_PROMPT2H),
        ("W2_NegMirror", F231_IS_W2_NEGMIRROR),
        ("CR_LowPz", F231_IS_CR_LOWPZ_LT70),
    ):
        m_cr = bkg_mask_data_cr & ((fl_d_all & np.uint32(cr_bit)) != 0)
        n_cr = int(np.count_nonzero(m_cr))
        if n_cr >= 20:
            s_cr, w_cr = scores["data"][m_cr], wd_all[m_cr]
            per_cr_dcor[cr_name] = {
                "n_rows": n_cr,
                "kish_n_eff": _kish_neff(w_cr),
                "dcor_r_vn": compute_dcor_np64(s_cr, rvn_d[m_cr], weights=w_cr),
                "dcor_dt_q_2d": compute_dcor_np64(s_cr, tq_d[m_cr], weights=w_cr),
            }
        else:
            per_cr_dcor[cr_name] = {"n_rows": n_cr, "kish_n_eff": 0.0, "dcor_r_vn": float("nan"), "dcor_dt_q_2d": float("nan")}

    diag = {
        "mono_pos_features": pos_f,
        "mono_neg_features": neg_f,
        "free_features": free_f,
        "oof_roc_auc": auc_oof,
        "bkg_cr_kish_n_eff": n_eff_bkg_dcor,
        "bkg_cr_dcor_r_vn": dcor_r_vn,
        "bkg_cr_dcor_dt_vn": dcor_dt_vn,
        "bkg_cr_dcor_q_vn_raw": dcor_q_vn,
        "bkg_cr_dcor_dt_q_2d": dcor_dt_q_2d,
        "per_cr_dcor": per_cr_dcor,
        "dcor_gate_lt_0p02_r_vn": bool(math.isfinite(dcor_r_vn) and dcor_r_vn < 0.02),
        "dcor_gate_lt_0p02_dt_vn": bool(math.isfinite(dcor_dt_vn) and dcor_dt_vn < 0.02),
        "dcor_gate_lt_0p02_q_vn": bool(math.isfinite(dcor_q_vn) and dcor_q_vn < 0.02),
        "dcor_gate_lt_0p02_dt_q_2d": bool(math.isfinite(dcor_dt_q_2d) and dcor_dt_q_2d < 0.02),
        "dcor_gate_all_pass": bool(
            math.isfinite(dcor_r_vn) and dcor_r_vn < 0.02
            and math.isfinite(dcor_dt_vn) and dcor_dt_vn < 0.02
            and math.isfinite(dcor_q_vn) and dcor_q_vn < 0.02
            and math.isfinite(dcor_dt_q_2d) and dcor_dt_q_2d < 0.02
        ),
        "fold_final_losses": fold_losses,
    }
    return scores, diag


# ---------------------------------------------------------------------------
# 7. Benchmark (c): Retrained `Vault-28 + St0` Flat-Prior 3-Normal MDN (FP64)
# ---------------------------------------------------------------------------

def _build_vault28_plus_st0_features(
    cols: Mapping[str, np.ndarray],
    phys: Mapping[str, np.ndarray],
    *,
    is_data: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Build clean `Vault-28 + St0` feature matrix (strictly NoRedQ, ZERO VetoNu_width!),
    falling back seamlessly to `t3` kinematics when `t4_valid == 0` (3ST-only tracks).
    """
    v4 = np.asarray(cols["t4_valid"], dtype=np.uint8) == 1

    def _pick(k4: str, k3: str, extrap: bool = False) -> np.ndarray:
        a4 = sanitize_extrap(cols[k4]) if extrap else np.asarray(cols[k4], dtype=np.float64)
        a3 = sanitize_extrap(cols[k3]) if extrap else np.asarray(cols[k3], dtype=np.float64)
        return np.where(v4, a4, a3)

    p0 = np.maximum(_pick("t4_p0", "t3_p0"), 1.0)
    px0 = _pick("t4_px0", "t3_px0")
    py0 = _pick("t4_py0", "t3_py0")
    pz0 = np.maximum(_pick("t4_pz0", "t3_pz0"), 1.0)
    q = _pick("t4_charge", "t3_charge")
    c2 = _pick("t4_chi2", "t3_chi2")
    nd = np.maximum(_pick("t4_ndof", "t3_ndof"), 1.0)
    nl = _pick("t4_n_layers", "t3_n_layers")
    lt = _pick("t4_long_tracks", "t3_long_tracks")
    tx0, ty0 = px0 / pz0, py0 / pz0
    th_mrad = 1000.0 * np.hypot(tx0, ty0)
    r_max = _pick("t4_r_max_s123", "t3_r_max_s123", extrap=True)
    x0, y0 = sanitize_extrap(cols["t4_x0"]), sanitize_extrap(cols["t4_y0"])
    xv2_3, yv2_3 = sanitize_extrap(cols["t3_x_v2"]), sanitize_extrap(cols["t3_y_v2"])
    r_ift_true = np.where(v4, np.hypot(x0, y0), np.hypot(xv2_3, yv2_3))
    xvn, yvn = _pick("t4_x_vn", "t3_x_vn", extrap=True), _pick("t4_y_vn", "t3_y_vn", extrap=True)
    xv1, yv1 = _pick("t4_x_v1", "t3_x_v1", extrap=True), _pick("t4_y_v1", "t3_y_v1", extrap=True)
    r_vn = np.hypot(xvn, yvn)
    r_tgt = np.hypot(W_TGT_V1 * xv1 + W_TGT_VN * xvn, W_TGT_V1 * yv1 + W_TGT_VN * yvn)

    pmt_raw = get_pmt_array(cols, "pmt_q_raw", 16).astype(np.float64)
    pmt_fit = get_pmt_array(cols, "pmt_q_fit", 16).astype(np.float64)
    v1_sc = 62.0 if is_data else 65.0
    v2_sc = 90.0 if is_data else 95.0
    ps_sc = 18.0
    v1_m = np.maximum(np.fmax(pmt_raw[:, PMT_V10], pmt_raw[:, PMT_V11]), 0.0) / v1_sc
    v20_m = np.maximum(pmt_fit[:, PMT_V20], 0.0) / v2_sc
    v21_m = np.maximum(pmt_fit[:, PMT_V21], 0.0) / v2_sc
    ps0_m = np.maximum(np.asarray(cols["ps0_q_eff"], dtype=np.float64), 0.0) / ps_sc
    ps1_m = np.maximum(np.asarray(cols["ps1_q_eff"], dtype=np.float64), 0.0) / ps_sc

    feats: list[tuple[str, np.ndarray]] = [
        ("log_pz0", np.log(pz0)),
        ("lead_q", q),
        ("q_over_p0", q / p0),
        ("tx0", tx0),
        ("ty0", ty0),
        ("theta_mrad", np.log1p(np.maximum(th_mrad, 0.0))),
        ("chi2_ndf", np.log1p(np.maximum(c2 / nd, 0.0))),
        ("ndof", np.log1p(nd)),
        ("n_layers", nl),
        ("long_tracks", np.log1p(np.maximum(lt, 0.0))),
        ("r_max_s123", r_max),
        ("r_ift_true", r_ift_true),
        ("r_vn", r_vn),
        ("r_tgt", r_tgt),
        ("log1p_v1_mip", np.log1p(np.where(np.isfinite(v1_m), v1_m, 0.0))),
        ("log1p_v20_mip", np.log1p(np.where(np.isfinite(v20_m), v20_m, 0.0))),
        ("log1p_v21_mip", np.log1p(np.where(np.isfinite(v21_m), v21_m, 0.0))),
        ("log1p_ps0_mip", np.log1p(np.where(np.isfinite(ps0_m), ps0_m, 0.0))),
        ("log1p_ps1_mip", np.log1p(np.where(np.isfinite(ps1_m), ps1_m, 0.0))),
        ("R_v1_v2", np.asarray(phys["R_v1_v2"], dtype=np.float64)),
        ("R_ps_v2", np.asarray(phys["R_ps_v2"], dtype=np.float64)),
        ("log1p_tim_offhem_clean_4st", np.log1p(np.maximum(np.asarray(phys["tim_q_offhem_clean_4st"], dtype=np.float64), 0.0))),
        ("n_hits_st0", np.asarray(phys["n_hits_st0"], dtype=np.float64)),
        ("n_planes_st0", np.asarray(phys["n_planes_st0"], dtype=np.float64)),
        ("dchi2_ift", np.arcsinh(np.where(np.isfinite(phys["dchi2_ift"]), phys["dchi2_ift"], 0.0))),
        ("D2_ift", np.log1p(np.maximum(np.where(np.isfinite(phys["D2_ift"]), phys["D2_ift"], 0.0), 0.0))),
        ("N_ift_excess", np.log1p(np.maximum(np.where(np.isfinite(phys["N_ift_excess"]), phys["N_ift_excess"], 0.0), 0.0))),
        ("S_vtx", np.asarray(phys["S_vtx"], dtype=np.float64)),
        ("S_q_4st", np.log1p(np.maximum(np.where(np.isfinite(phys["S_q_4st"]), phys["S_q_4st"], 0.0), 0.0))),
    ]
    names = [k for k, _ in feats]
    assert not (set(names) & HARD_QUARANTINED_SET), "Quarantined width feature in MDN!"
    X = np.column_stack([v for _, v in feats])
    anchor_lnE = np.log(pz0 / 0.8)
    return X, names, anchor_lnE, pz0, q


def _decode_mdn_heads_np64(
    raw_heads: np.ndarray,
    anchor_lnE: np.ndarray,
    *,
    b_cal: float = 0.0,
    t_cal: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw `(N, 9)` 3-Normal residual MDN heads with exact `F.softplus` parity."""
    logits = raw_heads[:, :3] - np.max(raw_heads[:, :3], axis=1, keepdims=True)
    exp_l = np.exp(logits)
    pi = exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1.0e-15)
    mu = anchor_lnE[:, None] + raw_heads[:, 3:6] + float(b_cal)
    sig_raw = 0.05 + np.logaddexp(0.0, raw_heads[:, 6:9])  # Exact F.softplus(x) without clip distortion!
    sig = np.maximum(sig_raw * float(t_cal), 0.02)
    return pi, mu, sig


def _fit_stage99_calibration(
    val_heads: np.ndarray,
    y_lnE_val: np.ndarray,
    anchor_val: np.ndarray,
    w_val: np.ndarray,
) -> tuple[float, float]:
    half_log2pi = 0.5 * math.log(2.0 * math.pi)
    wn = w_val / max(float(np.sum(w_val)), 1.0e-12)

    def _obj(par: np.ndarray) -> float:
        b_c = float(par[0])
        t_c = math.exp(float(par[1]))
        pi, mu, sig = _decode_mdn_heads_np64(val_heads, anchor_val, b_cal=b_c, t_cal=t_c)
        lp = np.log(np.maximum(pi, 1.0e-15))
        comp = lp - 0.5 * ((y_lnE_val[:, None] - mu) / sig) ** 2 - np.log(sig) - half_log2pi
        m = np.max(comp, axis=1)
        ll = m + np.log(np.sum(np.exp(comp - m[:, None]), axis=1))
        return float(-np.sum(wn * ll))

    res = minimize(_obj, np.array([0.0, 0.0]), method="Nelder-Mead", options={"maxiter": 250})
    if res.success and np.all(np.isfinite(res.x)):
        return float(np.clip(res.x[0], -0.5, 0.5)), float(np.clip(math.exp(float(res.x[1])), 0.5, 2.5))
    return 0.0, 1.0


def _decode_mdn_observables_np64(
    pi: np.ndarray,
    mu: np.ndarray,
    sig: np.ndarray,
    pz0_gev: np.ndarray,
    lead_q: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact analytic FP64 erfc 7-class probabilities, Bjorken inelasticity `y_hat`, `sigma_lnE`, `H_pi`."""
    n = pi.shape[0]
    ln300, ln600, ln1000 = math.log(300.0), math.log(600.0), math.log(1000.0)

    def _cdf(u: np.ndarray) -> np.ndarray:
        z = (u[:, None] - mu) / (SQRT2 * sig)
        return np.sum(pi * (0.5 * erfc(-z)), axis=1)

    f300 = np.clip(_cdf(np.full(n, ln300)), 0.0, 1.0)
    f600 = np.clip(np.maximum(_cdf(np.full(n, ln600)), f300), 0.0, 1.0)
    f1000 = np.clip(np.maximum(_cdf(np.full(n, ln1000)), f600), 0.0, 1.0)

    lo_0 = np.min(mu - 6.0 * sig, axis=1)
    hi_0 = np.max(mu + 6.0 * sig, axis=1)
    qs = []
    for ql in (0.16, 0.50, 0.84):
        lo, hi = lo_0.copy(), hi_0.copy()
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            cm = _cdf(mid)
            lo = np.where(cm < ql, mid, lo)
            hi = np.where(cm >= ql, mid, hi)
        qs.append(0.5 * (lo + hi))
    q16, q50, q84 = qs

    is_neg = lead_q < 0.0
    p7 = np.zeros((n, 7), dtype=np.float64)
    p7[is_neg, 0] = f300[is_neg]
    p7[is_neg, 1] = np.maximum(0.0, f600[is_neg] - f300[is_neg])
    p7[is_neg, 2] = np.maximum(0.0, f1000[is_neg] - f600[is_neg])
    p7[is_neg, 3] = np.maximum(0.0, 1.0 - f1000[is_neg])
    pos = ~is_neg
    p7[pos, 6] = f300[pos]
    p7[pos, 5] = np.maximum(0.0, f1000[pos] - f300[pos])
    p7[pos, 4] = np.maximum(0.0, 1.0 - f1000[pos])
    p7 = p7 / np.maximum(np.sum(p7, axis=1, keepdims=True), 1.0e-15)

    h_pi = -np.sum(p7 * np.log(np.maximum(p7, 1.0e-15)), axis=1)
    e_hat = np.exp(np.clip(q50, math.log(25.0), math.log(50000.0)))
    pz_s = np.maximum(pz0_gev, 1.0)
    y_hat = np.clip(1.0 - pz_s / np.maximum(e_hat, pz_s), 0.0, 0.999)
    sig_lne = np.maximum(0.5 * (q84 - q16), 1.0e-4)
    return {"y_hat": y_hat, "sigma_lnE": sig_lne, "H_pi": h_pi}


def _train_eval_mdn_fold_inner(
    X_tr_raw_imp: np.ndarray,
    med: np.ndarray,
    sd: np.ndarray,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va_std: np.ndarray,
    y_va: np.ndarray,
    a_va: np.ndarray,
    w_va: np.ndarray,
    eval_X_std: Mapping[str, np.ndarray],
    scint_col_idx: Sequence[int],
    *,
    device_str: str,
    seed: int,
    max_epochs: int = 80,
    patience: int = 15,
    batch_size: int = 512,
) -> tuple[dict[str, np.ndarray], float, float]:
    """
    Nested FP64 PyTorch MDN helper frame applying exact multiplicative ±20% scintillator
    augmentation `log1p(s * expm1(x_raw))` in unstandardized space before `(X - med) / sd`.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    torch.manual_seed(seed)
    dev = torch.device(device_str)
    d_in = X_tr_raw_imp.shape[1]

    class ResidualMDN3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, 64, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(64, 64, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(64, 32, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(32, 9, dtype=torch.float64),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x)

    model = ResidualMDN3().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-4)
    half_log2pi = 0.5 * math.log(2.0 * math.pi)

    def _nll(v_out: Any, yt: Any, at: Any, wt: Any) -> Any:
        lp = torch.log_softmax(v_out[:, :3], dim=1)
        mu = v_out[:, 3:6]
        sig = 0.05 + F.softplus(v_out[:, 6:9])
        r = (yt - at).unsqueeze(1)
        ll = torch.logsumexp(lp - 0.5 * ((r - mu) / sig) ** 2 - torch.log(sig) - half_log2pi, dim=1)
        return -(wt * ll).sum() / torch.clamp(wt.sum(), min=1.0e-9)

    yt_t = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
    at_t = torch.as_tensor(a_tr, dtype=torch.float64, device=dev)
    wt_t = torch.as_tensor(w_tr / max(float(np.mean(w_tr)), 1.0e-12), dtype=torch.float64, device=dev)

    xv_t = torch.as_tensor(X_va_std, dtype=torch.float64, device=dev)
    yv_t = torch.as_tensor(y_va, dtype=torch.float64, device=dev)
    av_t = torch.as_tensor(a_va, dtype=torch.float64, device=dev)
    wv_t = torch.as_tensor(w_va / max(float(np.mean(w_va)), 1.0e-12), dtype=torch.float64, device=dev)

    rng = np.random.default_rng(seed)
    n_tr = X_tr_raw_imp.shape[0]
    best_val = float("inf")
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sc_idx = np.asarray(scint_col_idx, dtype=np.int64)
    q_scint_raw = np.expm1(np.maximum(X_tr_raw_imp[:, sc_idx], 0.0)) if sc_idx.size > 0 else np.zeros((n_tr, 0))

    for ep in range(1, max_epochs + 1):
        X_ep_raw = X_tr_raw_imp.copy()
        if sc_idx.size > 0:
            # Exact ±20% coherent multiplicative scintillator-scale augmentation on raw MIP charge!
            s_aug = rng.uniform(0.80, 1.20, size=(n_tr, 1))
            X_ep_raw[:, sc_idx] = np.log1p(np.maximum(s_aug * q_scint_raw, 0.0))
        X_ep_std = np.clip((X_ep_raw - med[None, :]) / sd[None, :], -6.0, 6.0)
        xt_t = torch.as_tensor(X_ep_std, dtype=torch.float64, device=dev)
        perm = rng.permutation(n_tr)
        model.train()
        for st in range(0, n_tr, batch_size):
            ib = torch.as_tensor(perm[st : st + batch_size], dtype=torch.long, device=dev)
            opt.zero_grad(set_to_none=True)
            loss = _nll(model(xt_t[ib]), yt_t[ib], at_t[ib], wt_t[ib])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        del xt_t

        if ep % 2 == 0 or ep == max_epochs:
            model.eval()
            with torch.no_grad():
                vl = float(_nll(model(xv_t), yv_t, av_t, wv_t).detach().cpu())
            if math.isfinite(vl) and vl < best_val - 1.0e-5:
                best_val = vl
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif ep - best_ep >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_heads = model(xv_t).detach().cpu().numpy().astype(np.float64)
    b_cal, t_cal = _fit_stage99_calibration(val_heads, y_va, a_va, w_va)

    raw_heads_out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for key, Xe in eval_X_std.items():
            ne = Xe.shape[0]
            if ne == 0:
                raw_heads_out[key] = np.zeros((0, 9), dtype=np.float64)
                continue
            out_h = np.empty((ne, 9), dtype=np.float64)
            for st in range(0, ne, 32768):
                ed = min(ne, st + 32768)
                xb = torch.as_tensor(Xe[st:ed], dtype=torch.float64, device=dev)
                out_h[st:ed] = model(xb).detach().cpu().numpy()
            raw_heads_out[key] = out_h

    return raw_heads_out, b_cal, t_cal


def _weighted_pit_ks_and_cov(pit_u: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Exact weighted PIT KS statistic vs Uniform(0,1) + weighted 68%/90% coverage."""
    m = np.isfinite(pit_u) & np.isfinite(weights) & (weights > 0.0)
    if int(np.count_nonzero(m)) < 20:
        return float("nan"), float("nan"), float("nan")
    u = np.clip(pit_u[m], 0.0, 1.0)
    w = weights[m] / np.sum(weights[m])
    order = np.argsort(u)
    us, ws = u[order], w[order]
    cdf_hi = np.cumsum(ws)
    cdf_lo = cdf_hi - ws
    ks = float(max(np.max(np.abs(cdf_hi - us)), np.max(np.abs(cdf_lo - us))))
    cov68 = float(np.sum(w[(u >= 0.158655) & (u <= 0.841345)]))
    cov90 = float(np.sum(w[(u >= 0.05) & (u <= 0.95)]))
    return ks, cov68, cov90


def run_vault28_st0_flat_mdn(
    all_samples: Mapping[str, Mapping[str, np.ndarray]],
    all_phys: Mapping[str, Mapping[str, np.ndarray]],
    *,
    device_str: str,
    seed: int = 23129,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """
    Retrained `Vault-28 + St0` Flat-Prior 3-Normal Residual MDN (strictly leak-free
    2-fold `uid64 % 2` OOF in IEEE-754 FP64, flat-prior weighted `PIT KS < 0.025`).
    """
    raw_blocks: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
    for sname, cols in all_samples.items():
        if int(len(cols["uid64"])) == 0:
            continue
        raw_blocks[sname] = _build_vault28_plus_st0_features(cols, all_phys[sname], is_data=(sname == "data"))

    g_cols = all_samples["genie"]
    Xg_raw, feat_names, ag_all, pzg_all, qg_all = raw_blocks["genie"]
    scint_idx = [i for i, fn in enumerate(feat_names) if fn.startswith("log1p_v") or fn.startswith("log1p_ps") or fn.startswith("log1p_tim")]

    e_true = np.asarray(g_cols["truth_E_nu_gev"], dtype=np.float64)
    gcls = np.asarray(g_cols["genie_class_2comp"], dtype=np.uint8)
    sk_g = np.asarray(g_cols["sample_kind"], dtype=np.uint8)
    flags_g = np.asarray(g_cols["flags_s231"], dtype=np.uint32)
    has_trk = (np.asarray(g_cols["t4_valid"], dtype=np.uint8) == 1) | (np.asarray(g_cols["t3_valid"], dtype=np.uint8) == 1)
    w_g_nom = _clean_weights(g_cols["sample_weight"])
    # Strictly nominal signal GENIE (`sample_kind in {1, 2}` with positive normalized weight -> excludes zeroed partial hs100)!
    # MC has no LHC BCID table (dist_coll = 999999 sentinel); mirror S231NoRedQBlindingGuard.h:358.
    m_tr_all = (
        np.isin(sk_g, [1, 2])
        & (w_g_nom > 0.0)
        & ((flags_g & np.uint32(F231_BAD_BCID_3564)) == 0)
        & (gcls == 1) & has_trk & np.isfinite(e_true) & (e_true >= 80.0) & np.isfinite(ag_all)
    )
    y_lnE_all = np.where(m_tr_all, np.log(np.maximum(e_true, 1.0)), np.nan)
    gf_fold = (np.asarray(g_cols["uid64"], dtype=np.uint64) & np.uint64(1)).astype(np.int8)

    n_g = Xg_raw.shape[0]
    oof_pi_g = np.zeros((n_g, 3), dtype=np.float64)
    oof_mu_g = np.zeros((n_g, 3), dtype=np.float64)
    oof_sig_g = np.ones((n_g, 3), dtype=np.float64)
    oof_w_flat = np.zeros(n_g, dtype=np.float64)
    non_g_pi: dict[str, list[np.ndarray]] = {s: [] for s in raw_blocks if s != "genie"}
    non_g_mu: dict[str, list[np.ndarray]] = {s: [] for s in raw_blocks if s != "genie"}
    non_g_sig: dict[str, list[np.ndarray]] = {s: [] for s in raw_blocks if s != "genie"}
    cal_params: list[dict[str, float]] = []

    for fold in (0, 1):
        tr_full = np.flatnonzero(m_tr_all & (gf_fold != fold))
        if tr_full.size < 30:
            raise RuntimeError(f"Insufficient GENIE training rows for MDN fold {fold}: {tr_full.size}")
        rng_sp = np.random.default_rng(seed + 37 * fold)
        perm_f = rng_sp.permutation(tr_full.size)
        n_va = min(max(40, int(0.20 * tr_full.size)), max(1, tr_full.size // 3))
        va_idx = tr_full[perm_f[:n_va]]
        tr_idx = tr_full[perm_f[n_va:]]

        # Fit flat-ln(E_nu) density histogram STRICTLY inside training fold (zero OOF leakage!)
        # Quantile-clamped [q0.5%, q99.5%] grid + positive-bin floor prevents empty tail-bin weight blow-up!
        y_tr_full = y_lnE_all[tr_full]
        q_lo, q_hi = np.quantile(y_tr_full, [0.005, 0.995])
        if not (math.isfinite(float(q_lo)) and math.isfinite(float(q_hi)) and q_hi > q_lo + 1.0e-6):
            q_lo, q_hi = float(np.min(y_tr_full)), float(np.max(y_tr_full)) + 1.0e-3
        edges_e = np.linspace(float(q_lo), float(q_hi), 25)
        hist_e, _ = np.histogram(np.clip(y_tr_full, float(q_lo), float(q_hi)), bins=edges_e, weights=w_g_nom[tr_full])
        pos_h = hist_e[hist_e > 0.0]
        h_floor = max(1.0e-12, 0.05 * float(np.median(pos_h))) if pos_h.size > 0 else 1.0e-12

        def _flat_w(idx_arr: np.ndarray) -> np.ndarray:
            bi = np.clip(np.searchsorted(edges_e, y_lnE_all[idx_arr], side="right") - 1, 0, 23)
            return w_g_nom[idx_arr] / np.maximum(hist_e[bi].astype(np.float64), h_floor)

        w_tr_f = _flat_w(tr_idx)
        w_va_f = _flat_w(va_idx)

        # Fit standardization strictly on tr_idx
        med = np.array([float(np.nanmedian(Xg_raw[tr_idx, j])) if np.any(np.isfinite(Xg_raw[tr_idx, j])) else 0.0 for j in range(Xg_raw.shape[1])])
        sd = np.array([max(float(np.nanstd(Xg_raw[tr_idx, j])), 1.0e-4) if np.any(np.isfinite(Xg_raw[tr_idx, j])) else 1.0 for j in range(Xg_raw.shape[1])])

        def _impute_raw(X_in: np.ndarray) -> np.ndarray:
            out = X_in.copy()
            for j in range(out.shape[1]):
                bad = ~np.isfinite(out[:, j])
                if np.any(bad):
                    out[bad, j] = med[j]
            return out

        def _std_from_raw(X_in: np.ndarray) -> np.ndarray:
            return np.clip((_impute_raw(X_in) - med[None, :]) / sd[None, :], -6.0, 6.0)

        X_tr_raw_imp = _impute_raw(Xg_raw[tr_idx])
        X_va_std = _std_from_raw(Xg_raw[va_idx])
        eval_X_std: dict[str, np.ndarray] = {"genie": _std_from_raw(Xg_raw[gf_fold == fold])}
        for sname in raw_blocks:
            if sname != "genie":
                eval_X_std[sname] = _std_from_raw(raw_blocks[sname][0])

        oom_fallback = False
        try:
            raw_heads, b_cal, t_cal = _train_eval_mdn_fold_inner(
                X_tr_raw_imp, med, sd, y_lnE_all[tr_idx], ag_all[tr_idx], w_tr_f,
                X_va_std, y_lnE_all[va_idx], ag_all[va_idx], w_va_f,
                eval_X_std, scint_idx, device_str=device_str, seed=seed + 131 * fold,
            )
            cal_params.append({"fold": float(fold), "b_cal": b_cal, "t_cal": t_cal})
        except RuntimeError as exc:
            if device_str == "cuda" and "out of memory" in str(exc).lower():
                oom_fallback = True
            else:
                raise
        finally:
            # Strictly OUTSIDE nested GPU helper frame!
            _release_gpu_pools()

        if oom_fallback:
            raw_heads, b_cal, t_cal = _train_eval_mdn_fold_inner(
                X_tr_raw_imp, med, sd, y_lnE_all[tr_idx], ag_all[tr_idx], w_tr_f,
                X_va_std, y_lnE_all[va_idx], ag_all[va_idx], w_va_f,
                eval_X_std, scint_idx, device_str="cpu", seed=seed + 131 * fold,
            )
            cal_params.append({"fold": float(fold), "b_cal": b_cal, "t_cal": t_cal})

        mg_te = gf_fold == fold
        pi_g, mu_g, sig_g = _decode_mdn_heads_np64(raw_heads["genie"], ag_all[mg_te], b_cal=b_cal, t_cal=t_cal)
        oof_pi_g[mg_te], oof_mu_g[mg_te], oof_sig_g[mg_te] = pi_g, mu_g, sig_g
        te_valid_idx = np.flatnonzero(m_tr_all & mg_te)
        if te_valid_idx.size > 0:
            oof_w_flat[te_valid_idx] = _flat_w(te_valid_idx)

        for sname in non_g_pi:
            pi_s, mu_s, sig_s = _decode_mdn_heads_np64(raw_heads[sname], raw_blocks[sname][2], b_cal=b_cal, t_cal=t_cal)
            non_g_pi[sname].append(0.5 * pi_s)
            non_g_mu[sname].append(mu_s)
            non_g_sig[sname].append(sig_s)

    mdn_obs: dict[str, dict[str, np.ndarray]] = {}
    mdn_obs["genie"] = _decode_mdn_observables_np64(oof_pi_g, oof_mu_g, oof_sig_g, pzg_all, qg_all)
    for sname in non_g_pi:
        mdn_obs[sname] = _decode_mdn_observables_np64(
            np.hstack(non_g_pi[sname]), np.hstack(non_g_mu[sname]), np.hstack(non_g_sig[sname]),
            raw_blocks[sname][3], raw_blocks[sname][4],
        )
    for sname in all_samples:
        if sname not in mdn_obs:
            mdn_obs[sname] = {"y_hat": np.zeros(0, dtype=np.float64), "sigma_lnE": np.zeros(0, dtype=np.float64), "H_pi": np.zeros(0, dtype=np.float64)}

    # Flat-prior weighted OOF PIT KS & coverage (plus unweighted diagnostic!)
    z_pit = (y_lnE_all[m_tr_all, None] - oof_mu_g[m_tr_all]) / (SQRT2 * oof_sig_g[m_tr_all])
    pit_u = np.clip(np.sum(oof_pi_g[m_tr_all] * (0.5 * erfc(-z_pit)), axis=1), 0.0, 1.0)
    pit_ks, cov68, cov90 = _weighted_pit_ks_and_cov(pit_u, oof_w_flat[m_tr_all])
    pit_ks_unw, _, _ = _weighted_pit_ks_and_cov(pit_u, np.ones_like(pit_u))

    diag = {
        "n_features": len(feat_names),
        "features": feat_names,
        "n_genie_oof": int(pit_u.size),
        "pit_ks": pit_ks,
        "pit_ks_unweighted_diag": pit_ks_unw,
        "pit_ks_gate_lt_0p025": bool(math.isfinite(pit_ks) and pit_ks < 0.025),
        "cov68": cov68,
        "cov90": cov90,
        "stage99_calibration": cal_params,
    }
    return mdn_obs, diag


# ---------------------------------------------------------------------------
# 8. Module 2 -> Module 3 Contract Exporter & CLI Entry Point
# ---------------------------------------------------------------------------

def export_module2_to_module3_npz(
    npz_path: Path,
    schema_audit: Mapping[str, Any],
    all_samples: Mapping[str, Mapping[str, np.ndarray]],
    all_phys: Mapping[str, Mapping[str, np.ndarray]],
    all_bstof: Mapping[str, Mapping[str, np.ndarray]],
    all_evals: Mapping[str, Mapping[str, Any]],
    ga2m_scores: Mapping[str, np.ndarray],
    abcdisco_scores: Mapping[str, np.ndarray],
    mdn_obs: Mapping[str, Mapping[str, np.ndarray]],
    dctr_w: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """
    Export `/tmp/xcheng_s231_cache/s231_scores_and_views.npz` strictly matching
    `arch_plan_stage231.md §3.3` and the locked Module 2 -> Module 3 contract.
    Fails closed if `schema_audit["blinding_leaked_data_2526"] != 0`.
    """
    if int(schema_audit.get("blinding_leaked_data_2526", 1)) != 0:
        raise RuntimeError("BLINDING ABORT: refusing to export s231_scores_and_views.npz with leaked 25-26 data!")

    payload: dict[str, np.ndarray] = {
        "schema_version": np.array(SCHEMA_VERSION_S231, dtype=np.int32),
    }
    checksum_summary: dict[str, Any] = {}

    for sname, cols in all_samples.items():
        chk = compute_uid64_header_checksum(cols["uid64"])
        checksum_summary[sname] = chk
        payload[f"{sname}__n_rows"] = np.array(chk["n_rows"], dtype=np.int64)
        payload[f"{sname}__uid64_first"] = np.array(chk["uid64_first"], dtype=np.uint64)
        payload[f"{sname}__uid64_last"] = np.array(chk["uid64_last"], dtype=np.uint64)
        payload[f"{sname}__uid64_sum"] = np.array(chk["uid64_sum"], dtype=np.uint64)

        n = chk["n_rows"]
        if n == 0:
            continue
        p = all_phys[sname]
        ev = all_evals[sname]
        sc = ev["schemes"]
        m_o = mdn_obs[sname]

        for k_phys in (
            "n_hits_st0", "n_planes_st0", "dchi2_ift", "D2_ift", "Z_ift", "z_kink",
            "S_q_4st", "delta_p10_4st", "N_ift_excess", "S_vtx", "R_v1_v2", "R_ps_v2",
            "tim_q_offhem_clean_4st",
        ):
            dt = np.int8 if k_phys in ("n_hits_st0", "n_planes_st0") else np.float32
            payload[f"{sname}__{k_phys}"] = np.asarray(p[k_phys], dtype=dt)

        payload[f"{sname}__t2_min_bstof_rescue"] = np.asarray(all_bstof[sname]["t2_min_bstof_rescue"], dtype=np.float32)
        payload[f"{sname}__llr_ga2m_oof"] = np.asarray(ga2m_scores[sname], dtype=np.float32)
        payload[f"{sname}__score_mono_abcdisco_oof"] = np.asarray(abcdisco_scores[sname], dtype=np.float32)
        # Strictly Bjorken inelasticity (0..1); also export track rapidity `y_mu_4st` explicitly!
        payload[f"{sname}__mdn_y_hat_oof"] = np.asarray(m_o["y_hat"], dtype=np.float32)
        payload[f"{sname}__y_mu_4st"] = np.asarray(sc["C2"]["y_mu"], dtype=np.float32)
        payload[f"{sname}__mdn_sigma_lnE_oof"] = np.asarray(m_o["sigma_lnE"], dtype=np.float32)
        payload[f"{sname}__mdn_entropy_H_oof"] = np.asarray(m_o["H_pi"], dtype=np.float32)
        payload[f"{sname}__dctr_w_4st_cr"] = np.asarray(dctr_w[sname], dtype=np.float32)

        payload[f"{sname}__scheme_A0_pass"] = np.asarray(sc["A0"]["pass"], dtype=np.uint8)
        payload[f"{sname}__scheme_A1_pass"] = np.asarray(sc["A1"]["pass"], dtype=np.uint8)
        payload[f"{sname}__scheme_B_pass"] = np.asarray(sc["B"]["pass"], dtype=np.uint8)
        payload[f"{sname}__scheme_C2_cat_id"] = np.asarray(ev["c2_cat_id"], dtype=np.int8)

    payload["meta_json"] = np.array(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION_S231,
                "blinding_leaked_data_2526": int(schema_audit["blinding_leaked_data_2526"]),
                "mdn_y_hat_oof_meaning": "bjorken_inelasticity_1_minus_pz0_over_Ehat",
                "checksums": checksum_summary,
            },
            sort_keys=True,
        ),
        dtype=np.str_,
    )
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = npz_path.with_suffix(".s231.tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, npz_path)
    return {"npz_path": str(npz_path), "size_mb": round(npz_path.stat().st_size / 1.0e6, 3), "checksums": checksum_summary}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 231 4ST Track+Timing Discriminants, Gate-2 Audit, GA2M vs Mono-ABCDisCo & Vault-28+St0 MDN"
    )
    ap.add_argument("--soa-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--export-npz", type=Path, default=None, help="Output path for s231_scores_and_views.npz")
    ap.add_argument("--bfield-npz", type=Path, default=None, help="Optional staged 3D BFieldMap NPZ (zero ROOT).")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--synthetic-test", action="store_true")
    ap.add_argument(
        "--include-large-muongun",
        action="store_true",
        help="Force scoring/exporting `muongun` even when n_rows > 2,000,000 (default skips unused >2M muongun to stay <18 GiB RSS).",
    )
    return ap.parse_args(argv)


LARGE_MUONGUN_SKIP_ROWS = 2_000_000


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    soa_dir = args.soa_dir if args.soa_dir is not None else (DEFAULT_SYNTH_DIR if args.synthetic_test else DEFAULT_SOA_DIR)
    out_dir = args.out_dir if args.out_dir is not None else ((DEFAULT_SYNTH_DIR / "calib_disc_out") if args.synthetic_test else DEFAULT_OUT_DIR)
    export_npz = args.export_npz if args.export_npz is not None else (soa_dir / "s231_scores_and_views.npz")

    if args.synthetic_test and not (soa_dir / "s231_soa_manifest.json").is_file():
        build_synthetic_s231_soa(soa_dir)

    device_str, torch_info = configure_torch_fp64_device(args.device)
    bfield = VectorizedFaserBField(args.bfield_npz)
    all_loaded_samples, _manifest, schema_audit = load_s231_soa_bundle(soa_dir)

    skipped_large_samples: dict[str, int] = {}
    samples: dict[str, dict[str, np.ndarray]] = {}
    for sname, cols in all_loaded_samples.items():
        n_s = int(cols["uid64"].size)
        if sname == "muongun" and (not args.include_large_muongun) and n_s > LARGE_MUONGUN_SKIP_ROWS:
            skipped_large_samples[sname] = n_s
            continue
        samples[sname] = cols

    all_phys: dict[str, dict[str, np.ndarray]] = {}
    all_bstof: dict[str, dict[str, np.ndarray]] = {}
    all_evals: dict[str, dict[str, Any]] = {}
    all_fdicts_clean: dict[str, dict[str, np.ndarray]] = {}
    data_fdict_g2: dict[str, np.ndarray] = {}
    fluka_fdict_g2: dict[str, np.ndarray] = {}

    for sname, cols in samples.items():
        if int(cols["uid64"].size) == 0:
            all_phys[sname], all_bstof[sname], all_evals[sname], all_fdicts_clean[sname] = {}, {}, {}, {}
            continue
        is_d = sname == "data"
        phys = compute_4st_track_consistency_observables(cols, is_data=is_d, bfield=bfield)
        bstof = compute_vertex_conditioned_bstof_rescue(cols, phys, is_data=is_d)
        ev = evaluate_all_schemes(cols, phys=phys, is_data=is_d, bfield=bfield)
        all_phys[sname] = phys
        all_bstof[sname] = bstof
        all_evals[sname] = ev
        all_fdicts_clean[sname] = build_discriminant_feature_dict(cols, phys, bstof, include_width_for_gate2_only=False)
        if sname == "data":
            data_fdict_g2 = build_discriminant_feature_dict(cols, phys, bstof, include_width_for_gate2_only=True)
        elif sname == "fluka":
            fluka_fdict_g2 = build_discriminant_feature_dict(cols, phys, bstof, include_width_for_gate2_only=True)

    # Gate-2 5D-optics-matched CR-Prompt audit + leak-free DCTR envelope
    gate2_summary, gate2_rows, dctr_w = run_gate2_5d_optics_and_dctr(
        samples["data"], samples["fluka"], data_fdict_g2, fluka_fdict_g2, samples, all_fdicts_clean
    )

    # Strictly nominal GENIE signal (`sample_kind in {1, 2}`) & unblinded colliding Data CRs (excl. 8248, dead HV!)
    # MC has no LHC BCID table (dist_coll = 999999 sentinel); Data enforces |int64(dist_coll)| < 3564 strictly!
    g_cols = samples["genie"]
    d_cols = samples["data"]
    g_flags = np.asarray(g_cols["flags_s231"], dtype=np.uint32)
    g_w_pos = _clean_weights(g_cols["sample_weight"]) > 0.0
    sig_mask_g = (
        np.isin(np.asarray(g_cols["sample_kind"], dtype=np.uint8), [1, 2])
        & g_w_pos
        & ((g_flags & np.uint32(F231_BAD_BCID_3564)) == 0)
        & (np.asarray(g_cols["genie_class_2comp"], dtype=np.uint8) == 1)
        & (np.asarray(g_cols["t4_valid"], dtype=np.uint8) == 1)
    )
    d_runs = np.asarray(d_cols["run"], dtype=np.uint32)
    d_flags = np.asarray(d_cols["flags_s231"], dtype=np.uint32)
    d_dc64 = np.asarray(d_cols["dist_coll"], dtype=np.int64)
    d_not_raw25 = (
        (np.asarray(d_cols["stream_tag"], dtype=np.uint8) != np.uint8(3))
        if "stream_tag" in d_cols
        else np.ones(d_runs.size, dtype=bool)
    )
    d_w_pos = _clean_weights(d_cols["sample_weight"]) > 0.0
    bkg_mask_d = (
        d_not_raw25
        & d_w_pos
        & (d_runs != np.uint32(EXCLUDED_RUN_8248))
        & (d_dc64 == 0) & (np.abs(d_dc64) < MAX_DIST_COLL_VALID)
        & ((d_flags & np.uint32(F231_BAD_BCID_3564 | F231_DEAD_VN_HV)) == 0)
        & (~np.isin(d_runs, list(DEAD_VN_HV_RUNS)))
        & ((d_flags & np.uint32(F231_IS_W1_PROMPT2H | F231_IS_W2_NEGMIRROR | F231_IS_CR_LOWPZ_LT70)) != 0)
        & (np.asarray(d_cols["t4_valid"], dtype=np.uint8) == 1)
    )

    # (a) Data-CR-Anchored Factorized GA2M / EBM LLR (strictly CLEAN non-quarantined features ONLY!)
    ga2m_feats = [f for f in gate2_summary["clean_features"] if f not in HARD_QUARANTINED_SET]
    ga2m_scores, ga2m_diag = run_ga2m_llr_benchmark(samples, all_fdicts_clean, sig_mask_g, bkg_mask_d, ga2m_feats)

    # (b) Monotonic + Input-Jacobian-Penalized + Double-ABCDisCo Router (strictly non-quarantined features!)
    abc_scores, abc_diag = run_mono_abcdisco_benchmark(
        samples, all_fdicts_clean, sig_mask_g, bkg_mask_d,
        gate2_quarantined=gate2_summary["gate2_quarantined_features"],
        device_str=device_str,
    )

    # (c) Retrained Vault-28 + St0 Flat-Prior 3-Normal MDN (2-fold uid64 % 2 OOF, FP64)
    mdn_obs, mdn_diag = run_vault28_st0_flat_mdn(samples, all_phys, device_str=device_str)

    m_g_bs = sig_mask_g & (all_evals["genie"]["tim4"]["n_act"] >= 1)
    n_g_bs = int(np.count_nonzero(m_g_bs))
    bstof_diag = {
        "n_genie_bs_active": n_g_bs,
        "eff_std_noredq": float(np.mean(all_evals["genie"]["tim4"]["pass_all"][m_g_bs])) if n_g_bs > 0 else float("nan"),
        "eff_vertex_cond_rescue": float(np.mean(all_bstof["genie"]["bstof_rescue_pass"][m_g_bs])) if n_g_bs > 0 else float("nan"),
        "median_t2_min_genie_bs_ns": float(np.median(all_bstof["genie"]["t2_min_bstof_rescue"][m_g_bs])) if n_g_bs > 0 else float("nan"),
        "median_t2_min_data_cr_ns": float(np.median(all_bstof["data"]["t2_min_bstof_rescue"][bkg_mask_d])) if np.any(bkg_mask_d) else float("nan"),
    }

    export_info = export_module2_to_module3_npz(
        export_npz, schema_audit, samples, all_phys, all_bstof, all_evals, ga2m_scores, abc_scores, mdn_obs, dctr_w
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv_atomic(out_dir / "gate2_domain_shift_audit.tsv", gate2_rows)

    disc_summary = {
        "schema_version": SCHEMA_VERSION_S231,
        "wall_s": round(time.perf_counter() - t0, 3),
        "torch_fp64_env": torch_info,
        "skipped_large_samples": skipped_large_samples,
        "schema_and_blinding_audit": schema_audit,
        "gate2_domain_shift": gate2_summary,
        "bstof_vertex_conditioned_rescue": bstof_diag,
        "ga2m_llr_oof": ga2m_diag,
        "mono_abcdisco_oof": abc_diag,
        "vault28_st0_mdn_oof": mdn_diag,
        "module2_to_3_export": export_info,
    }
    disc_json_path = out_dir / "discriminants_summary.json"
    write_json_atomic(disc_json_path, disc_summary)

    calib_json_path = out_dir / "calib_summary.json"
    calib_obj: dict[str, Any] = {}
    if calib_json_path.is_file():
        calib_obj = json.loads(calib_json_path.read_text(encoding="utf-8"))
    calib_obj["gate2_quarantined_features"] = gate2_summary["gate2_quarantined_features"]
    calib_obj["discriminants_summary_path"] = str(disc_json_path)
    calib_obj["scores_and_views_npz"] = export_info["npz_path"]
    write_json_atomic(calib_json_path, calib_obj)

    print(
        f"[s231_disc] DONE in {disc_summary['wall_s']:.2f}s (dev={device_str}) | "
        f"GA2M_AUC={ga2m_diag['oof_roc_auc']:.4f} vs ABCDisCo_AUC={abc_diag['oof_roc_auc']:.4f} "
        f"(dCor_rvn={abc_diag['bkg_cr_dcor_r_vn']:.4f}, dCor_dtq={abc_diag['bkg_cr_dcor_dt_q_2d']:.4f}) | "
        f"MDN_PIT_KS={mdn_diag['pit_ks']:.4f} | "
        f"npz={export_info['npz_path']} ({export_info['size_mb']} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
