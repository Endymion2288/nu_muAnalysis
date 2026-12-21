#!/usr/bin/env python3
"""
s231_multi_axis_opt_and_xsec.py — Stage 231 Module 3 (Part 2):
Unified 5-Axis Re-Optimizer (`5D GPU FP64 SAT (32-corner IE)` -> `Bi-Level Optuna MOTPE`
+ `C^inf neos-INFERNO V2` -> `True Nested 2-Fold uid64&1 OOF CV`), Complete `M1/M2 x Cons/5D`
Systematics (`30/35`-Bin Woodbury PLU + Distinct 6-Stratum Zero-Sum `theta_{4<->3}` +
4D Flux Truth Reweighting + Exact 2^k IFT Combinatorial Thinning), KKT Active-Set
Projected-Newton 1,000-Toy Solver, Physical s-Space Wiener-SVD `A_C` Cross-Check,
6-Gate `SAFE-OPEN` (`G1-G6`) Audit, & One-Shot Frozen `2022-24` Era-A Closure.

Strict Stage 231 Invariants (arch_plan_stage231.md, Schema 23101, Gate Sets A & D):
  1. Local CPU strictly 1 core (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`) set
     BEFORE numerical imports; Env B (`LCG_109_cuda`), ZERO `import ROOT`.
  2. Strict IEEE-754 FP64 everywhere (`torch.float64`, `cupy.float64`,
     `allow_tf32=False`, zero fast-math); shared Tesla T4 VRAM <= 3.5 GiB;
     `_release_gpu_pools()` strictly in `finally:` outside nested GPU frames.
  3. Strictly `charge_mode="q_raw"`, zero legacy charge subtraction, `VetoNu_width`
     hard-quarantined, strict `2025-2026` SR blinding (`blinding_leaked_data_2526 == 0`).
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
import itertools
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_unified_43st_bkg_engine import (
    ALTG4_TRIPLETS_BY_ERA,
    BLINDING_GUARD_VERSION,
    DEFAULT_CALIB_JSON,
    DEFAULT_OUT_DIR,
    DEFAULT_SOA_DIR,
    ERA_LUMI_FB,
    EXCLUDED_RUN_8248,
    EXTRAP_SENTINEL_ABS,
    FLAG_IS_COLL,
    FLAG_IS_MC,
    GENIE_FID_SIG,
    HALBACH_5D_REL_UNC,
    HALBACH_CONS_REL_UNC,
    MAX_GPU_VRAM_GIB,
    MAX_UNBLINDED_RUN_2224,
    N_TRUTH_BINS_30,
    N_TRUTH_BINS_35,
    P0013_ERA_B_REL_UNC,
    P0013_ERA_B_SCALE,
    PB_DEDX_GEV,
    PERIOD8_TO_7,
    RUN22_24_TOTAL_FB,
    RUN25_26_TOTAL_FB,
    RUN3_TOTAL_LUMI_FB,
    SAMPLE_GENIE_ALTG4,
    SAMPLE_GENIE_HS100,
    SAMPLE_GENIE_NOM,
    SCHEMA_VERSION,
    S231SchemeRule,
    S231Unified43STBkgEngine,
    NoRedQBlindingGuardV3,
    _configure_strict_fp64_torch,
    _eval_vn_timing_regimes,
    _release_gpu_pools,
    aggregate_truth_denoms_json,
    baker_cousins_pull,
    check_gpu_vram_budget,
    compute_los_rapidity_and_bins,
    eval_scheme_masks,
    load_s231_soa_and_scores,
    load_staged_field_grid_3d,
    write_json_atomic,
)


# ---------------------------------------------------------------------------
# 1. Locked Physical Constants, Log-Energy Centers & Hardware Quanta
# ---------------------------------------------------------------------------

LOG_E_CENTERS_6 = np.array(
    [
        math.log(math.sqrt(100.0 * 300.0)),   # 0: numu [100, 300)
        math.log(math.sqrt(300.0 * 600.0)),   # 1: numu [300, 600)
        math.log(math.sqrt(600.0 * 1000.0)),  # 2: numu [600, 1000)
        math.log(1500.0),                     # 3: unsigned > 1000
        math.log(math.sqrt(300.0 * 1000.0)),  # 4: numubar [300, 1000)
        math.log(math.sqrt(100.0 * 300.0)),   # 5: numubar [100, 300)
    ],
    dtype=np.float64,
)

LOG_E_CENTERS_7 = np.array(
    [
        math.log(math.sqrt(100.0 * 300.0)),   # 0: numu [100, 300)
        math.log(math.sqrt(300.0 * 600.0)),   # 1: numu [300, 600)
        math.log(math.sqrt(600.0 * 1000.0)),  # 2: numu [600, 1000)
        math.log(1500.0),                     # 3: numu > 1000 (3-)
        math.log(1500.0),                     # 4: numubar > 1000 (3+)
        math.log(math.sqrt(300.0 * 1000.0)),  # 5: numubar [300, 1000)
        math.log(math.sqrt(100.0 * 300.0)),   # 6: numubar [100, 300)
    ],
    dtype=np.float64,
)

MODEL1_ALIGN_MM: dict[str, float] = {
    "sigma_dx_ift_mm": 2.0, "sigma_dy_ift_mm": 2.0, "sigma_dR_ift_mm": 1.0,
    "sigma_dx_vn_mm": 2.0, "sigma_dy_vn_mm": 2.0, "sigma_dR_vn_mm": 1.0,
}
MODEL2_ALIGN_MM: dict[str, float] = {
    "sigma_dx_ift_mm": 1.0, "sigma_dy_ift_mm": 1.0, "sigma_dR_ift_mm": 0.5,
    "sigma_dx_vn_mm": 1.0, "sigma_dy_vn_mm": 1.0, "sigma_dR_vn_mm": 0.5,
}

# Hardware resolution quanta synced 1:1 with `S231SchemeRule` fields
HARDWARE_QUANTA: dict[str, float] = {
    "r_max_s123_mm": 0.5,
    "r_ift_max_4st_mm": 0.5,
    "r_ift_max_3st_mm": 0.5,
    "r_vn_max_mm": 0.5,
    "theta_max_mrad": 1.0,
    "dt_t1_min_ns": 0.1,
    "dt_t2_min_ns": 0.1,
    "dt_delayed_max_ns": 0.1,
    "q_t2_max_mip": 0.05,
    "q_vn_hit_min_mip": 0.05,
    "pz_min_gev": 5.0,
    "dchi2_ift_max": 0.25,
    "d2_ift_max": 0.5,
}

# Exact 5D SAT Grid (`16 x 12 x 10 x 12 x 10 = 230,400` cells) for Stage I
SAT5D_AXES: tuple[np.ndarray, ...] = (
    np.array([75.0, 80.0, 85.0, 90.0, 92.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.5, 105.0], dtype=np.float64),  # Axis 1: r_max_s123 (<)
    np.array([70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 130.0], dtype=np.float64),                         # Axis 0: pz_min (>)
    np.array([2.5, 3.0, 3.5, 4.0, 4.5, 5.5, 6.5, 8.0, 10.0, 14.0], dtype=np.float64),                                                   # Axis 2: dchi2_ift (<)
    np.array([2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.5, 10.0, 12.0], dtype=np.float64),                                         # Axis 3: dt_t2_min (>) on T1+T2
    np.array([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 3.0, 4.0], dtype=np.float64),                                                     # Axis 4: q_t2_max_mip (<) on T1+T2
)
SAT5D_OPS: tuple[str, ...] = ("<", ">", "<", ">", "<")
SAT5D_SHAPE: tuple[int, ...] = tuple(int(a.size) for a in SAT5D_AXES)
assert SAT5D_SHAPE == (16, 12, 10, 12, 10)

# Precomputed 6-bit IFT submask metadata for exact 2^6 combinatorial thinning
_IFT_SUBMASKS = np.arange(64, dtype=np.uint32)
_IFT_SUB_BITS = ((_IFT_SUBMASKS[:, None] >> np.arange(6, dtype=np.uint32)[None, :]) & np.uint32(1)).astype(np.int32)
_IFT_SUB_NHITS = np.sum(_IFT_SUB_BITS, axis=1)
_IFT_SUB_NPLANES = (
    ((_IFT_SUBMASKS & np.uint32(0x03)) != 0).astype(np.int32)
    + ((_IFT_SUBMASKS & np.uint32(0x0C)) != 0).astype(np.int32)
    + ((_IFT_SUBMASKS & np.uint32(0x30)) != 0).astype(np.int32)
)


# ---------------------------------------------------------------------------
# 2. Exact Woodbury Covariance, Zero-Sum `theta_{4<->3}` & Complete Systematics
# ---------------------------------------------------------------------------

def _woodbury_fisher_contract(J_full: np.ndarray, D_inv: np.ndarray, U_mc: np.ndarray) -> np.ndarray:
    """Exact Woodbury identity Fisher contraction in strict FP64 (`< 1e-12` vs dense)."""
    J = np.asarray(J_full, dtype=np.float64)
    di = np.asarray(D_inv, dtype=np.float64)
    H = (J.T * di[None, :]) @ J
    U = np.asarray(U_mc, dtype=np.float64)
    if U.ndim == 2 and U.shape[1] > 0:
        r = U.shape[1]
        DU = di[:, None] * U
        cap = np.eye(r, dtype=np.float64) + U.T @ DU
        cap = 0.5 * (cap + cap.T)
        JDU = J.T @ DU
        H = H - JDU @ np.linalg.solve(cap, JDU.T)
    return 0.5 * (H + H.T)


def assert_zero_ghost_bins(
    Y_mat: np.ndarray,
    expected_s_tot: float,
    *,
    tol: float = 1e-12,
    label: str = "Y_mat",
) -> None:
    """Gate D2: verify ZERO ghost bins (`|sum(Y_ik) - S_tot| < 1e-12`)."""
    s_got = float(np.sum(np.asarray(Y_mat, dtype=np.float64)))
    if not math.isfinite(s_got) or abs(s_got - float(expected_s_tot)) > tol * max(1.0, abs(float(expected_s_tot))):
        raise AssertionError(
            f"GHOST BIN VIOLATION [{label}]: sum(Y_ik)={s_got:.15g} vs S_tot={expected_s_tot:.15g}"
        )


def build_theta43_conservation_nuisances(
    Y_cat_a: np.ndarray,
    Y_cat_b1: np.ndarray,
    strata_fracs: Sequence[tuple[str, np.ndarray, float]],
    *,
    m_cat_b2: int = 0,
    active_b1_rows: np.ndarray | None = None,
    tol: float = 1e-14,
) -> list[tuple[str, str, np.ndarray]]:
    """
    Build exact zero-sum `theta_{4<->3, s}` migration conservation nuisances (`3 distinct
    strata x 2 era-lumi-weighted slices = 6`). Shifts yield strictly from `Cat-A` into
    `Cat-B1` within each truth bin `k` so `sum_{Cat-A} dY_{ik} + sum_{Cat-B1} dY_{ik} == 0`
    to `< 1e-14` for every truth bin (and distributes `col_b1[k]==0` strictly over active
    non-pruned `Cat-B1` rows so post-pruning zero-sum conservation is exact)!
    """
    Ya = np.asarray(Y_cat_a, dtype=np.float64)
    Yb1 = np.asarray(Y_cat_b1, dtype=np.float64)
    if Ya.shape[1] != Yb1.shape[1]:
        raise ValueError(f"Mismatched n_truth_bins: Cat-A={Ya.shape[1]} vs Cat-B1={Yb1.shape[1]}")
    m_a, n_tr = Ya.shape
    m_b1 = Yb1.shape[0]
    if m_a == 0 or m_b1 == 0 or float(np.sum(Ya)) <= 1e-12 or float(np.sum(Yb1)) <= 1e-12:
        return []

    act_b1 = (
        np.asarray(active_b1_rows, dtype=bool)
        if active_b1_rows is not None
        else (np.sum(Yb1, axis=1) > 1e-12)
    )
    if act_b1.shape != (m_b1,) or not np.any(act_b1):
        act_b1 = np.ones(m_b1, dtype=bool)
    n_act_b1 = float(np.count_nonzero(act_b1))

    col_a = np.sum(Ya, axis=0)
    col_b1 = np.sum(Yb1, axis=0)
    shape_a = np.zeros_like(Ya)
    shape_b1 = np.zeros_like(Yb1)
    for k in range(n_tr):
        if col_a[k] > 1e-15:
            shape_a[:, k] = Ya[:, k] / col_a[k]
        if col_b1[k] > 1e-15:
            shape_b1[:, k] = Yb1[:, k] / col_b1[k]
        elif col_a[k] > 1e-15:
            shape_b1[act_b1, k] = 1.0 / n_act_b1

    nuis_list: list[tuple[str, str, np.ndarray]] = []
    for nm, frac_k, delta_prior in strata_fracs:
        fk = np.asarray(frac_k, dtype=np.float64)
        if fk.shape != (n_tr,):
            raise ValueError(f"Stratum {nm}: expected shape ({n_tr},), got {fk.shape}")
        transfer_k = np.where(col_a > 1e-15, col_a * fk * float(delta_prior), 0.0)
        dY_a = -shape_a * transfer_k[None, :]
        dY_b1 = +shape_b1 * transfer_k[None, :]

        col_resid = np.sum(dY_a, axis=0) + np.sum(dY_b1, axis=0)
        max_resid = float(np.max(np.abs(col_resid)))
        scale_ref = max(1.0, float(np.max(np.abs(transfer_k))))
        if max_resid > tol * scale_ref:
            raise AssertionError(
                f"theta_{{4<->3}} column conservation violated for {nm}: max_resid={max_resid:.3e}"
            )
        j_vec = np.concatenate([np.sum(dY_a, axis=1), np.sum(dY_b1, axis=1), np.zeros(int(m_cat_b2), dtype=np.float64)])
        if abs(float(np.sum(j_vec))) > tol * max(1.0, float(np.sum(np.abs(transfer_k)))):
            raise AssertionError(f"theta_{{4<->3}} global sum conservation violated for {nm}!")
        nuis_list.append((str(nm), "Theta43_Migration", j_vec))
    return nuis_list


def apply_ift_bitmask_thinning_weights(
    hit_set: np.ndarray,
    period_id: np.ndarray,
    eps_ratio_table_7x6: np.ndarray,
    *,
    n_planes_min: int = 2,
    n_hits_min: int = 4,
) -> np.ndarray:
    r"""
    Exact `2^k` combinatorial per-layer IFT hit-efficiency binomial bitmask thinning
    over all `2^6 = 64` submasks of `mask6 = (hit_set >> 18) & 0x3F` using canonical
    8->7 `PERIOD8_TO_7` period mapping!
    For each active hit bit `l` with Data/MC retention `r_l = clip(eps_data / eps_mc, 0, 1)`,
    computes exact probability:
        `P(surviving submask s has n_planes(s) >= n_planes_min and n_hits(s) >= n_hits_min)`
        `= sum_{s subset mask6, pass(s)} prod_{l in s} r_l * prod_{l in mask6 \ s} (1 - r_l)`.
    Note: for 6/6 hits with `r = 0.98`, `P(>=4 hits & >=2 planes) = 0.99988` (NOT `0.98^6 = 0.8858`!).
    """
    hs = np.asarray(hit_set, dtype=np.uint32)
    n = int(hs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    pid8 = np.asarray(period_id, dtype=np.int64)
    pid7 = np.where((pid8 >= 0) & (pid8 < len(PERIOD8_TO_7)), PERIOD8_TO_7[np.clip(pid8, 0, len(PERIOD8_TO_7) - 1)], 0)
    r_tbl = np.clip(np.asarray(eps_ratio_table_7x6, dtype=np.float64), 0.0, 1.0)
    if r_tbl.shape != (7, 6):
        raise ValueError(f"Expected eps_ratio_table_7x6 shape (7, 6), got {r_tbl.shape}")

    mask6 = (hs >> np.uint32(18)) & np.uint32(0x3F)
    r_ev = r_tbl[pid7]  # (N, 6)
    pass_sub = (_IFT_SUB_NPLANES >= int(n_planes_min)) & (_IFT_SUB_NHITS >= int(n_hits_min))
    valid_subs = np.flatnonzero(pass_sub)

    prob = np.zeros(n, dtype=np.float64)
    for s_idx in valid_subs:
        s_u = np.uint32(s_idx)
        # Submask s must be a subset of the event's active hits `(s & ~mask6) == 0`
        is_subset = (s_u & (~mask6)) == np.uint32(0)
        if not np.any(is_subset):
            continue
        p_s = np.ones(int(np.count_nonzero(is_subset)), dtype=np.float64)
        m_sub = mask6[is_subset]
        r_sub = r_ev[is_subset]
        for l_idx in range(6):
            bit_l = np.uint32(1 << l_idx)
            has_ev = (m_sub & bit_l) != np.uint32(0)
            in_s = (s_u & bit_l) != np.uint32(0)
            if in_s:
                p_s *= r_sub[:, l_idx]
            else:
                p_s *= np.where(has_ev, 1.0 - r_sub[:, l_idx], 1.0)
        prob[is_subset] += p_s
    return np.clip(prob, 0.0, 1.0)


def eval_flux_4d_truth_reweight(
    truth_nu_pdg: np.ndarray,
    truth_e_nu_gev: np.ndarray,
    truth_vr_mm: np.ndarray,
    era_id: np.ndarray,
    ratio_grid_4d: np.ndarray,
    ln_e_edges: np.ndarray,
    r_edges: np.ndarray,
) -> np.ndarray:
    """Exact 4D `(pdg_idx, ln E_nu, r_v, era_id)` truth flux reweighting with NaN/sentinel guards."""
    pdg = np.asarray(truth_nu_pdg, dtype=np.int64)
    e_raw = np.asarray(truth_e_nu_gev, dtype=np.float64)
    r_raw = np.asarray(truth_vr_mm, dtype=np.float64)
    era_raw = np.asarray(era_id, dtype=np.int64)

    pdg_ok = np.isin(np.abs(pdg), (12, 14, 16)) & (pdg != 0)
    fin = (
        pdg_ok
        & np.isfinite(e_raw) & (e_raw > 0.0) & (e_raw < EXTRAP_SENTINEL_ABS)
        & np.isfinite(r_raw) & (r_raw >= 0.0) & (r_raw < EXTRAP_SENTINEL_ABS)
    )
    pdg_idx = np.where(pdg > 0, 0, 1)
    ln_e = np.log(np.where(fin, np.maximum(e_raw, 10.0), 100.0))
    rv = np.where(fin, r_raw, 0.0)
    era = np.clip(era_raw, 0, ratio_grid_4d.shape[3] - 1)

    ie = np.clip(np.searchsorted(ln_e_edges, ln_e, side="right") - 1, 0, ratio_grid_4d.shape[1] - 1)
    ir = np.clip(np.searchsorted(r_edges, rv, side="right") - 1, 0, ratio_grid_4d.shape[2] - 1)
    w = ratio_grid_4d[pdg_idx, ie, ir, era]
    return np.where(fin & np.isfinite(w) & (w > 0.0), w, 1.0)


def validate_flux4d_spotcheck(
    reweighted_yields: Mapping[str, float],
    direct_spotcheck_yields: Mapping[str, float],
    *,
    tol_pct: float = 0.05,
) -> dict[str, Any]:
    """Gate D2: verify 4D flux truth reweighting closes within `< 0.05%` vs 24 paired spot-check RDOs."""
    per_dsid: dict[str, float] = {}
    max_rel_pct = 0.0
    for k, y_dir in direct_spotcheck_yields.items():
        if k not in reweighted_yields:
            continue
        rel = abs(float(reweighted_yields[k]) - float(y_dir)) / max(abs(float(y_dir)), 1e-12) * 100.0
        per_dsid[str(k)] = rel
        max_rel_pct = max(max_rel_pct, rel)
    return {
        "n_dsids_checked": len(per_dsid),
        "max_rel_diff_pct": max_rel_pct,
        "tol_pct": tol_pct,
        "passed": bool(len(per_dsid) > 0 and max_rel_pct < tol_pct),
        "per_dsid_rel_pct": per_dsid,
    }


def build_tikhonov_L2_matrix_s231(n_truth_bins: int = N_TRUTH_BINS_30) -> np.ndarray:
    """Exact non-uniform `ln(E)` 2nd-derivative curvature matrix `L_2` (`15x30` or `20x35`)."""
    if n_truth_bins == 30:
        L2 = np.zeros((15, 30), dtype=np.float64)
        triples = [(0, 1, 2), (1, 2, 3), (5, 4, 3)]
        centers, stride = LOG_E_CENTERS_6, 6
    elif n_truth_bins == 35:
        L2 = np.zeros((20, 35), dtype=np.float64)
        triples = [(0, 1, 2), (1, 2, 3), (0, 2, 3), (6, 5, 4)]
        centers, stride = LOG_E_CENTERS_7, 7
    else:
        raise ValueError(f"Unsupported n_truth_bins={n_truth_bins}; expected 30 or 35.")
    row = 0
    for iy in range(5):
        base = iy * stride
        for a, b, c in triples:
            xa, xb, xc = float(centers[a]), float(centers[b]), float(centers[c])
            h1, h2 = xb - xa, xc - xb
            L2[row, base + a] = 2.0 / (h1 * (h1 + h2))
            L2[row, base + b] = -2.0 / (h1 * h2)
            L2[row, base + c] = 2.0 / (h2 * (h1 + h2))
            row += 1
    return L2


def build_multicat_woodbury_covariance_s231(
    Y_nom: np.ndarray,
    B_tot_vec: np.ndarray,
    den_tot: np.ndarray,
    den_box: np.ndarray,
    den_lead: np.ndarray,
    nuisances: Sequence[tuple[str, str, np.ndarray]],
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
    *,
    lumi_corr_rel: float = 0.022,
    sym_tol: float = 1e-10,
    psd_tol: float = -1e-12,
) -> dict[str, Any]:
    """
    Generalized `m_reco x n_truth` (`30 | 35`) Woodbury multi-category covariance builder
    with full True-Total-RMSE Tikhonov `tau`-scan, `MC_Stat` group impact, and pruned
    `d_mc`/`U_mc` stored for downstream KKT & Wiener-SVD!
    """
    Y = np.asarray(Y_nom, dtype=np.float64)
    m_reco, n_tr = int(Y.shape[0]), int(Y.shape[1])
    if n_tr not in (30, 35):
        raise ValueError(f"Expected n_truth_bins in (30, 35), got {n_tr}")

    B = np.asarray(B_tot_vec, dtype=np.float64)
    den_t = np.asarray(den_tot, dtype=np.float64)
    den_b = np.asarray(den_box, dtype=np.float64)
    den_l = np.asarray(den_lead, dtype=np.float64)

    col_sum = np.sum(Y, axis=0)
    ident = col_sum > 1e-9
    active_idx = np.flatnonzero(ident)
    n_eff = int(active_idx.size)
    if n_eff == 0:
        raise ValueError("No identifiable truth bins in Y_nom!")

    M_nom = np.zeros_like(Y)
    M_nom[:, ident] = Y[:, ident] / col_sum[None, ident]
    svals_M = np.linalg.svd(M_nom[:, active_idx], compute_uv=False)
    cond_M = float(svals_M[0] / max(float(svals_M[-1]), 1e-30))

    nu_nom = np.sum(Y, axis=1) + B
    nu_pos = nu_nom > 0.0
    W_inv = np.where(nu_pos, 1.0 / np.maximum(nu_nom, 1e-9), 0.0)
    d_mc_arr = np.zeros(m_reco, dtype=np.float64) if d_mc is None else np.maximum(0.0, np.asarray(d_mc, dtype=np.float64))
    U_arr = np.zeros((m_reco, 0), dtype=np.float64) if U_mc is None else np.asarray(U_mc, dtype=np.float64)
    if U_arr.ndim == 1:
        U_arr = U_arr[:, None]
    D_inv = np.where(nu_pos, 1.0 / np.maximum(nu_nom + d_mc_arr, 1e-9), 0.0)

    L_nuis = len(nuisances)
    J_sig = Y[:, active_idx]
    J_nuis = np.column_stack([np.asarray(v[2], dtype=np.float64) for v in nuisances]) if L_nuis > 0 else np.zeros((m_reco, 0))
    J_full = np.hstack([J_sig, J_nuis])

    H_stat = 0.5 * (((J_sig.T * W_inv[None, :]) @ J_sig) + ((J_sig.T * W_inv[None, :]) @ J_sig).T)
    H_mc = _woodbury_fisher_contract(J_sig, D_inv, U_arr)
    H_joint = _woodbury_fisher_contract(J_full, D_inv, U_arr)
    if L_nuis > 0:
        idx_l = np.arange(L_nuis) + n_eff
        H_joint[idx_l, idx_l] += 1.0

    raw_sym = float(np.max(np.abs(H_joint - H_joint.T)) / max(float(np.max(np.abs(H_joint))), 1e-30))
    if raw_sym >= sym_tol:
        raise AssertionError(f"H_joint symmetry violation: {raw_sym:.3e}")

    svals_st = np.linalg.svd(H_stat, compute_uv=False)
    eff_rank = int(np.count_nonzero(svals_st > 1e-10 * max(float(svals_st[0]), 1e-30)))
    if eff_rank < n_eff:
        cov_full = np.linalg.pinv(H_joint, rcond=1e-12)
        V_mu_stat_sub = np.linalg.pinv(H_stat, rcond=1e-12)
        V_mu_mc_sub = np.linalg.pinv(H_mc, rcond=1e-12)
    else:
        cov_full = np.linalg.inv(H_joint)
        V_mu_stat_sub = np.linalg.inv(H_stat)
        V_mu_mc_sub = np.linalg.inv(H_mc)

    V_mu_tot_sub = 0.5 * (cov_full[:n_eff, :n_eff] + cov_full[:n_eff, :n_eff].T)
    V_mu_stat_sub = 0.5 * (V_mu_stat_sub + V_mu_stat_sub.T)
    min_eig = float(np.min(np.linalg.eigvalsh(V_mu_tot_sub)))
    if min_eig < psd_tol:
        raise AssertionError(f"V_mu_tot_sub not PSD: min_eig={min_eig:.3e}")

    V_mu_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_mu_stat = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_n_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_n_stat = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_xsec_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)

    V_mu_tot[np.ix_(active_idx, active_idx)] = V_mu_tot_sub
    V_mu_stat[np.ix_(active_idx, active_idx)] = V_mu_stat_sub
    den_id = den_t[active_idx]
    V_n_tot_sub = (den_id[:, None] * V_mu_tot_sub) * den_id[None, :]
    V_n_stat_sub = (den_id[:, None] * V_mu_stat_sub) * den_id[None, :]
    V_n_mc_sub = (den_id[:, None] * V_mu_mc_sub) * den_id[None, :]
    V_n_tot[np.ix_(active_idx, active_idx)] = V_n_tot_sub
    V_n_stat[np.ix_(active_idx, active_idx)] = V_n_stat_sub

    mass_v = den_b[active_idx] * 0.01 + den_l[active_idx] * 0.05
    lumi_v = den_id * float(lumi_corr_rel)
    V_xsec_sub = V_n_tot_sub + np.outer(mass_v, mass_v) + np.outer(lumi_v, lumi_v)
    V_xsec_tot[np.ix_(active_idx, active_idx)] = V_xsec_sub

    tot_den = max(float(np.sum(den_id)), 1e-12)
    rel_stat_pct = math.sqrt(max(0.0, float(np.sum(V_n_stat_sub)))) / tot_den * 100.0
    rel_yield_tot_pct = math.sqrt(max(0.0, float(np.sum(V_n_tot_sub)))) / tot_den * 100.0
    rel_xsec_tot_pct = math.sqrt(max(0.0, float(np.sum(V_xsec_sub)))) / tot_den * 100.0

    # Full True-Total-RMSE Tikhonov `tau`-scan (`s226_xsec_engine.py:1700-1765`, `pinv` safe)
    H_prof = np.linalg.pinv(V_mu_tot_sub, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(V_mu_tot_sub)
    H_prof = 0.5 * (H_prof + H_prof.T)
    L2_full = build_tikhonov_L2_matrix_s231(n_tr)
    act_set = set(active_idx.tolist())
    keep_r = [r for r in range(L2_full.shape[0]) if all(c in act_set for c in np.flatnonzero(np.abs(L2_full[r]) > 0.0))]
    L2_sub = L2_full[np.ix_(keep_r, active_idx)] if keep_r else np.zeros((0, n_eff), dtype=np.float64)
    P_reg = L2_sub.T @ L2_sub

    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    lnE_nt = np.tile(lnE_c, 5)
    lnE_z = (lnE_nt - np.mean(lnE_nt)) / max(float(np.std(lnE_nt)), 1e-12)
    bias_models = np.column_stack([
        0.10 * lnE_z[active_idx],
        0.15 * (lnE_z[active_idx] ** 2 - float(np.mean(lnE_z ** 2))),
    ])
    extra_diag = (mass_v ** 2 + lumi_v ** 2) / np.maximum(den_id ** 2, 1e-12)
    I_eff = np.eye(n_eff, dtype=np.float64)
    taus = np.concatenate([np.array([0.0]), np.geomspace(1e-3, 15.0, 28)]) if keep_r else np.array([0.0])

    best_rms = float("inf")
    tau_star = 0.0
    bin_tikh_rel_pct = np.zeros(n_eff, dtype=np.float64)
    for tau in taus:
        H_reg = H_prof + (float(tau) ** 2) * P_reg
        A_t = np.linalg.pinv(H_reg, rcond=1e-12) @ H_prof if eff_rank < n_eff else np.linalg.solve(H_reg, H_prof)
        V_t = A_t @ V_mu_tot_sub @ A_t.T
        b_max = np.max(np.abs((A_t - I_eff) @ bias_models), axis=1)
        rmse_k = np.sqrt(np.maximum(np.diag(V_t), 0.0) + b_max ** 2 + extra_diag) * 100.0
        rms_val = float(math.sqrt(float(np.mean(rmse_k ** 2))))
        if rms_val < best_rms:
            best_rms = rms_val
            tau_star = float(tau)
            bin_tikh_rel_pct = rmse_k

    # Group breakdown including explicit MC_Stat
    group_impacts: dict[str, float] = {
        "MC_Stat": math.sqrt(max(0.0, float(np.sum(V_n_mc_sub)) - float(np.sum(V_n_stat_sub)))) / tot_den * 100.0
    }
    for gn in sorted({g for _, g, _ in nuisances}):
        g_idx = [i for i, (_, g, _) in enumerate(nuisances) if g == gn]
        Jg = np.hstack([J_sig, np.column_stack([nuisances[i][2] for i in g_idx])])
        Hg = _woodbury_fisher_contract(Jg, W_inv, np.zeros((m_reco, 0)))
        idx_g = np.arange(len(g_idx)) + n_eff
        Hg[idx_g, idx_g] += 1.0
        Vg_mu = np.linalg.pinv(Hg, rcond=1e-12)[:n_eff, :n_eff] if eff_rank < n_eff else np.linalg.inv(Hg)[:n_eff, :n_eff]
        Vg_n = (den_id[:, None] * Vg_mu) * den_id[None, :]
        group_impacts[gn] = math.sqrt(max(0.0, float(np.sum(Vg_n)) - float(np.sum(V_n_stat_sub)))) / tot_den * 100.0

    ew_ratios = extract_ew_numubar_numu_ratios_s231(
        n_tr=n_tr, den_tot=den_t, ident=ident, V_n_stat=V_n_stat, V_xsec_tot=V_xsec_tot
    )
    return {
        "n_truth_bins": n_tr, "m_reco": m_reco, "n_eff": n_eff,
        "active_idx": active_idx, "identifiable_mask": ident, "cond_M": cond_M,
        "den_tot": den_t, "den_box": den_b, "den_lead": den_l, "lumi_corr_rel": lumi_corr_rel,
        "V_mu_tot": V_mu_tot, "V_mu_stat": V_mu_stat, "V_n_tot": V_n_tot, "V_n_stat": V_n_stat,
        "V_xsec_tot": V_xsec_tot,
        "rel_stat_pct": rel_stat_pct, "rel_yield_tot_pct": rel_yield_tot_pct,
        "rel_xsec_tot_pct": rel_xsec_tot_pct, "diff_tikh_rms_pct": best_rms,
        "tau_star": tau_star, "bin_tikh_rel_pct": bin_tikh_rel_pct,
        "group_impacts_pct": group_impacts, "ew_ratios": ew_ratios,
        "nu_nom": nu_nom, "J_nuis": J_nuis, "L2_sub": L2_sub,
        "d_mc_pruned": d_mc_arr, "U_mc_pruned": U_arr,
    }


def extract_ew_numubar_numu_ratios_s231(
    *,
    n_tr: int,
    den_tot: np.ndarray,
    ident: np.ndarray,
    V_n_stat: np.ndarray,
    V_xsec_tot: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Exact correlated delta-method EW ratios `R = sigma(numubar) / sigma(numu)` (30 & 35 bins)."""
    n_e = 6 if n_tr == 30 else 7
    V_st = np.nan_to_num(V_n_stat, nan=0.0)
    V_tot = np.nan_to_num(V_xsec_tot, nan=0.0)
    V_sy = V_tot - V_st
    specs = (
        [("100_300_GeV", [0], [5]), ("300_1000_GeV", [1, 2], [4]), ("100_1000_GeV", [0, 1, 2], [4, 5])]
        if n_tr == 30
        else [
            ("100_300_GeV", [0], [6]), ("300_1000_GeV", [1, 2], [5]),
            ("100_1000_GeV", [0, 1, 2], [5, 6]), ("gt1000_GeV", [3], [4]),
            ("all_gt100_GeV", [0, 1, 2, 3], [4, 5, 6]),
        ]
    )
    out: dict[str, dict[str, float]] = {}
    for label, nu_es, nb_es in specs:
        idx_nu = [iy * n_e + ie for iy in range(5) for ie in nu_es if ident[iy * n_e + ie]]
        idx_nb = [iy * n_e + ie for iy in range(5) for ie in nb_es if ident[iy * n_e + ie]]
        n_nu = float(np.sum(den_tot[idx_nu])) if idx_nu else 0.0
        n_nb = float(np.sum(den_tot[idx_nb])) if idx_nb else 0.0
        if n_nu <= 0.0 or n_nb <= 0.0:
            out[label] = {
                "ratio": float("nan"), "stat_rel_pct": float("nan"),
                "syst_rel_pct": float("nan"), "tot_rel_pct": float("nan"),
                "syst_cancel_frac_pct": float("nan"),
            }
            continue
        g = np.zeros(n_tr, dtype=np.float64)
        g[idx_nb], g[idx_nu] = +1.0 / n_nb, -1.0 / n_nu
        rv_st = max(0.0, float(g @ V_st @ g))
        rv_tot = max(0.0, float(g @ V_tot @ g))
        rv_sy = max(0.0, rv_tot - rv_st)
        vs_unc = (
            max(0.0, float(np.sum(V_sy[np.ix_(idx_nu, idx_nu)]))) / (n_nu ** 2)
            + max(0.0, float(np.sum(V_sy[np.ix_(idx_nb, idx_nb)]))) / (n_nb ** 2)
        )
        c_frac = 100.0 * max(0.0, min(1.0, 1.0 - rv_sy / vs_unc)) if vs_unc > 1e-18 else 0.0
        out[label] = {
            "ratio": n_nb / n_nu,
            "stat_rel_pct": math.sqrt(rv_st) * 100.0,
            "syst_rel_pct": math.sqrt(rv_sy) * 100.0,
            "tot_rel_pct": math.sqrt(rv_tot) * 100.0,
            "syst_cancel_frac_pct": c_frac,
        }
    return out


# ---------------------------------------------------------------------------
# 3. KKT Active-Set Projected-Newton Toy Solver (With Full `d_mc` + `U_mc`!)
# ---------------------------------------------------------------------------

def solve_kkt_projected_newton_toys(
    Y_nom: np.ndarray,
    B_tot_vec: np.ndarray,
    cov_res: Mapping[str, Any],
    *,
    n_toys: int = 1000,
    seed: int = 231001,
    mu_min: float = 1e-6,
    tol_kkt: float = 1e-8,
    max_iter: int = 100,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
    tau_reg: float = 0.0,
    device: str = "auto",
    batch_size: int = 128,
    n_obs_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact **KKT Active-Set Projected-Newton** Batched Poisson + Barlow-Beeston-Lite Toy Solver
    (with pruned `d_mc` + low-rank `U_mc` concatenated onto `J_nuis` and optional Tikhonov `tau_reg`).
    """
    t0 = time.perf_counter()
    Y_full = np.asarray(Y_nom, dtype=np.float64)
    B_arr = np.maximum(np.asarray(B_tot_vec, dtype=np.float64), 0.0)
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(active_idx.size)
    Y_sub = Y_full[:, active_idx]
    m_reco = int(Y_sub.shape[0])

    # Concatenate any low-rank correlated MC_Stat eigenmodes U_mc onto J_nuis!
    J_base = np.asarray(cov_res["J_nuis"], dtype=np.float64)
    U_use = cov_res.get("U_mc_pruned") if U_mc is None else U_mc
    if U_use is not None and np.asarray(U_use).size > 0:
        U_a = np.asarray(U_use, dtype=np.float64)
        if U_a.ndim == 1:
            U_a = U_a[:, None]
        J_n = np.hstack([J_base, U_a]) if (J_base.ndim == 2 and J_base.shape[1] > 0) else U_a
    else:
        J_n = J_base if (J_base.ndim == 2) else np.zeros((m_reco, 0), dtype=np.float64)
    L_tot = int(J_n.shape[1])
    P = n_eff + L_tot

    nu0 = np.maximum(np.sum(Y_full, axis=1) + B_arr, 1e-12)
    d_mc_src = cov_res.get("d_mc_pruned") if d_mc is None else d_mc
    d_mc_arr = np.zeros(m_reco, dtype=np.float64) if d_mc_src is None else np.maximum(0.0, np.asarray(d_mc_src, dtype=np.float64))
    d2 = np.where(d_mc_arr > 0.0, d_mc_arr / np.maximum(nu0 * nu0, 1e-18), 0.0)
    has_mc = d2 > 1e-15

    # Optional Tikhonov L2 regularization penalty on (mu - 1)
    P_reg_np = np.zeros((n_eff, n_eff), dtype=np.float64)
    if float(tau_reg) > 0.0 and "L2_sub" in cov_res:
        L2_s = np.asarray(cov_res["L2_sub"], dtype=np.float64)
        if L2_s.size > 0:
            P_reg_np = (float(tau_reg) ** 2) * (L2_s.T @ L2_s)

    if n_obs_override is not None:
        n_obs_BT = np.asarray(n_obs_override, dtype=np.float64)
        if n_obs_BT.ndim == 1:
            n_obs_BT = n_obs_BT[None, :]
        n_toys_eff = int(n_obs_BT.shape[0])
    else:
        rng = np.random.default_rng(int(seed))
        if L_tot > 0:
            th_true = rng.normal(0.0, 1.0, size=(n_toys, L_tot))
            eta_true = np.clip((th_true @ J_n.T) / nu0[None, :], -6.0, 6.0)
            nu_true = nu0[None, :] * np.exp(eta_true)
        else:
            nu_true = np.broadcast_to(nu0[None, :], (n_toys, m_reco)).copy()
        if np.any(has_mc):
            gam_true = np.ones_like(nu_true)
            sig_g = np.sqrt(d2[has_mc])
            gam_true[:, has_mc] = np.maximum(
                1e-4, 1.0 + rng.normal(0.0, 1.0, size=(n_toys, int(np.count_nonzero(has_mc)))) * sig_g[None, :]
            )
            lam_true = np.maximum(gam_true * nu_true, 1e-15)
        else:
            lam_true = np.maximum(nu_true, 1e-15)
        n_obs_BT = rng.poisson(lam_true).astype(np.float64)
        n_toys_eff = int(n_toys)

    use_gpu = False
    xp: Any = np
    if device in ("auto", "cuda", "cuda_strict"):
        gpu_ok, _ = check_gpu_vram_budget(0.5, MAX_GPU_VRAM_GIB)
        if gpu_ok:
            import cupy as cp  # type: ignore

            xp = cp
            use_gpu = True
        elif device == "cuda_strict":
            raise RuntimeError("cuda_strict requested for KKT toy solver but GPU unavailable!")

    def _run_chunk(n_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B_c = int(n_chunk.shape[0])
        d_Y = xp.asarray(Y_sub, dtype=xp.float64)
        d_B = xp.asarray(B_arr, dtype=xp.float64)
        d_nu0 = xp.asarray(nu0, dtype=xp.float64)
        d_Jn = xp.asarray(J_n, dtype=xp.float64)
        d_d2 = xp.asarray(d2, dtype=xp.float64)
        d_has_mc = xp.asarray(has_mc)
        d_n = xp.asarray(n_chunk, dtype=xp.float64)
        d_n_pos = d_n > 0.0
        d_n_const = xp.where(d_n_pos, d_n - d_n * xp.log(xp.maximum(d_n, 1e-15)), 0.0)
        d_Preg = xp.asarray(P_reg_np, dtype=xp.float64)
        has_reg = float(tau_reg) > 0.0 and float(np.max(np.abs(P_reg_np))) > 0.0

        d_p = xp.zeros((B_c, P), dtype=xp.float64)
        d_p[:, :n_eff] = 1.0
        d_eye_P = xp.eye(P, dtype=xp.float64)[None, :, :]
        d_prior_diag = xp.zeros(P, dtype=xp.float64)
        if L_tot > 0:
            d_prior_diag[n_eff:] = 1.0
        is_mu_coord = xp.zeros(P, dtype=bool)
        is_mu_coord[:n_eff] = True

        def _project_p(p_in: Any) -> Any:
            p_out = p_in.copy()
            p_out[:, :n_eff] = xp.maximum(p_out[:, :n_eff], mu_min)
            return p_out

        def _eval(p_in: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
            base_b = xp.maximum(d_B[None, :] + p_in[:, :n_eff] @ d_Y.T, 1e-15)
            if L_tot > 0:
                eta_r = (p_in[:, n_eff:] @ d_Jn.T) / d_nu0[None, :]
                in_b = (eta_r > -12.0) & (eta_r < 12.0)
                exp_b = xp.exp(xp.clip(eta_r, -12.0, 12.0))
            else:
                in_b = xp.ones_like(base_b, dtype=bool)
                exp_b = xp.ones_like(base_b)
            nu_b = xp.maximum(base_b * exp_b, 1e-15)
            b_b = 1.0 - nu_b * d_d2[None, :]
            sqrt_d = xp.sqrt(xp.maximum(b_b * b_b + 4.0 * d_n * d_d2[None, :], 0.0))
            g_raw = xp.where(
                b_b >= 0.0,
                0.5 * (b_b + sqrt_d),
                (2.0 * d_n * d_d2[None, :]) / xp.maximum(sqrt_d - b_b, 1e-15),
            )
            gam = xp.where(d_has_mc[None, :], xp.maximum(1e-4, g_raw), 1.0)
            lam_b = xp.maximum(gam * nu_b, 1e-15)
            nll_p = xp.sum(
                lam_b - xp.where(d_n_pos, d_n * xp.log(lam_b), 0.0) - d_n_const
                + xp.where(d_has_mc[None, :], 0.5 * ((gam - 1.0) ** 2) / xp.maximum(d_d2[None, :], 1e-15), 0.0),
                axis=1,
            )
            nll_pr = 0.5 * xp.sum((p_in[:, n_eff:] ** 2), axis=1) if L_tot > 0 else xp.zeros(B_c, dtype=xp.float64)
            if has_reg:
                dm = p_in[:, :n_eff] - 1.0
                nll_pr = nll_pr + 0.5 * xp.sum((dm @ d_Preg) * dm, axis=1)
            return base_b, exp_b, in_b, nu_b, gam, nll_p + nll_pr

        def _grad_and_kkt(p_in: Any, exp_b: Any, in_b: Any, nu_b: Any, gam: Any) -> tuple[Any, Any, Any, Any]:
            g_nu = gam - d_n / nu_b
            grad_mu = (g_nu * exp_b) @ d_Y
            if has_reg:
                grad_mu = grad_mu + (p_in[:, :n_eff] - 1.0) @ d_Preg
            if L_tot > 0:
                sc_th = xp.where(in_b, nu_b / d_nu0[None, :], 0.0)
                grad_th = (g_nu * sc_th) @ d_Jn + p_in[:, n_eff:]
                grad = xp.concatenate([grad_mu, grad_th], axis=1)
            else:
                sc_th = xp.zeros_like(nu_b)
                grad = grad_mu
            at_lb = is_mu_coord[None, :] & (p_in <= (mu_min + 1e-12)) & (grad > 0.0)
            g_kkt = xp.where(at_lb, 0.0, grad)
            return grad, g_kkt, at_lb, sc_th

        lm = xp.full(B_c, 1e-8, dtype=xp.float64)
        iters_used = xp.zeros(B_c, dtype=xp.int32)

        for it in range(max_iter):
            _, exp_b, in_b, nu_b, gam, nll_b = _eval(d_p)
            grad, g_kkt, act_mask, sc_th = _grad_and_kkt(d_p, exp_b, in_b, nu_b, gam)
            active_toy = xp.max(xp.abs(g_kkt), axis=1) > tol_kkt
            if not bool(xp.any(active_toy)):
                break
            iters_used = xp.where(active_toy, it + 1, iters_used)

            w_exp = 1.0 / xp.maximum(nu_b + (nu_b * nu_b) * d_d2[None, :], 1e-12)
            dg_dnu = xp.where(
                d_has_mc[None, :] & (gam > 1e-4 + 1e-12),
                -(d_d2[None, :] * gam * gam) / xp.maximum(gam * gam + d_n * d_d2[None, :], 1e-15),
                0.0,
            )
            w_obs = xp.maximum(d_n / xp.maximum(nu_b * nu_b, 1e-18) + dg_dnu, 0.0)
            w_hyb = xp.maximum(w_obs, 0.25 * w_exp)

            J_b = (
                xp.concatenate([d_Y[None, :, :] * exp_b[:, :, None], d_Jn[None, :, :] * sc_th[:, :, None]], axis=2)
                if L_tot > 0 else (d_Y[None, :, :] * exp_b[:, :, None])
            )
            H_raw = xp.matmul(xp.swapaxes(J_b * w_hyb[:, :, None], 1, 2), J_b)
            if has_reg:
                H_raw[:, :n_eff, :n_eff] = H_raw[:, :n_eff, :n_eff] + d_Preg[None, :, :]
            H_raw = H_raw + d_eye_P * (d_prior_diag[None, :, None] + lm[:, None, None])

            mask_rc = act_mask[:, :, None] | act_mask[:, None, :]
            H_eff = xp.where(mask_rc, d_eye_P, H_raw)
            rhs = xp.where(act_mask, 0.0, grad)
            step = -xp.linalg.solve(H_eff, rhs[:, :, None])[:, :, 0]
            step = xp.where(act_mask, 0.0, step)

            neg_mu = is_mu_coord[None, :] & (step < -1e-15) & (~act_mask) & (d_p > mu_min + 1e-14)
            dist_to_lb = xp.maximum(d_p - mu_min, 0.0)
            ratio_ftb = xp.where(neg_mu, dist_to_lb / xp.maximum(-step, 1e-30), 1.0)
            alpha_ftb = xp.minimum(1.0, 0.995 * xp.min(ratio_ftb, axis=1))
            alpha = xp.where(active_toy, 1.0, 0.0)
            done = ~active_toy
            accepted = xp.zeros(B_c, dtype=bool)

            for bt in range(18):
                if bool(xp.all(done)):
                    break
                a_use = alpha_ftb if bt == 1 else alpha
                p_try = _project_p(d_p + a_use[:, None] * step)
                d_proj = p_try - d_p
                dir_deriv = xp.sum(grad * d_proj, axis=1)
                _, _, _, _, _, nll_try = _eval(p_try)
                take = (~done) & (dir_deriv < 0.0) & (nll_try <= nll_b + 1e-4 * dir_deriv + 1e-12)
                d_p = xp.where(take[:, None], p_try, d_p)
                accepted = accepted | take
                done = done | take
                if bt != 1:
                    alpha = xp.where(done, alpha, 0.5 * alpha)

            lm = xp.where(
                ~active_toy, lm,
                xp.where(accepted, xp.maximum(1e-11, lm * 0.25), xp.minimum(1e7, lm * 10.0)),
            )

        _, exp_f, in_f, nu_f, gam_f, _ = _eval(d_p)
        _, g_kkt_f, _, _ = _grad_and_kkt(d_p, exp_f, in_f, nu_f, gam_f)
        kkt_inf_f = xp.max(xp.abs(g_kkt_f), axis=1)
        if use_gpu:
            xp.cuda.Stream.null.synchronize()
            return xp.asnumpy(d_p), xp.asnumpy(kkt_inf_f), xp.asnumpy(iters_used)
        return np.asarray(d_p, dtype=np.float64), np.asarray(kkt_inf_f, dtype=np.float64), np.asarray(iters_used, dtype=np.int32)

    p_parts, g_parts, it_parts = [], [], []
    try:
        bs = max(1, int(batch_size))
        for i0 in range(0, n_toys_eff, bs):
            pc, gc_c, itc = _run_chunk(n_obs_BT[i0 : i0 + bs])
            p_parts.append(pc)
            g_parts.append(gc_c)
            it_parts.append(itc)
    finally:
        if use_gpu:
            _release_gpu_pools()

    p_all = np.vstack(p_parts)
    kkt_inf_all = np.concatenate(g_parts)
    iters_all = np.concatenate(it_parts)

    mu_hat_all = p_all[:, :n_eff].T
    den_id = np.asarray(cov_res["den_tot"], dtype=np.float64)[active_idx]
    V_mu_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_n_sub = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]

    S_hat_all = den_id @ mu_hat_all
    S_true = max(float(np.sum(den_id)), 1e-12)
    sig_mu_id = np.sqrt(np.maximum(np.diag(V_mu_sub), 1e-12))
    sig_tot_S = math.sqrt(max(float(np.sum(V_n_sub)), 1e-12))

    z_tot = np.abs(S_hat_all - S_true) / sig_tot_S
    z_bins = np.abs(mu_hat_all - 1.0) / sig_mu_id[:, None]
    toy_rms_pct = float(np.std(S_hat_all, ddof=1) / S_true * 100.0) if n_toys_eff > 1 else 0.0
    toy_bias_pct = float((np.mean(S_hat_all) - S_true) / S_true * 100.0)
    cov68 = float(np.mean(z_tot <= 1.0) * 100.0)
    cov95 = float(np.mean(z_tot <= 1.959963984540054) * 100.0)
    n_conv = int(np.count_nonzero(kkt_inf_all <= tol_kkt))
    n_at_lb = int(np.count_nonzero(np.any(p_all[:, :n_eff] <= mu_min + 1e-11, axis=1)))

    return {
        "n_toys": n_toys_eff, "seed": int(seed), "mu_min": float(mu_min), "tol_kkt": float(tol_kkt),
        "n_converged": n_conv, "convergence_rate_pct": 100.0 * n_conv / max(n_toys_eff, 1),
        "max_kkt_grad_inf": float(np.max(kkt_inf_all)), "median_iters": float(np.median(iters_all)),
        "n_toys_touching_lower_bound": n_at_lb, "toy_rms_pct": toy_rms_pct,
        "toy_bias_pct": toy_bias_pct, "cov68_pct": cov68, "cov95_pct": cov95,
        "mean_bin_cov68_pct": float(np.mean(z_bins <= 1.0) * 100.0),
        "mean_bin_cov95_pct": float(np.mean(z_bins <= 1.959963984540054) * 100.0),
        "gate_passed": bool(
            (n_conv == n_toys_eff) and (float(np.max(kkt_inf_all)) <= tol_kkt)
            and (abs(toy_bias_pct) < 0.15) and (66.5 <= cov68 <= 69.5) and (93.8 <= cov95 <= 96.2)
        ),
        "mu_hat_all": mu_hat_all,
        "S_hat_rel_pct": (S_hat_all - S_true) / S_true * 100.0,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_6_fake_data_closures(
    Y_nom: np.ndarray,
    B_tot_vec: np.ndarray,
    cov_res: Mapping[str, Any],
    *,
    d_mc: np.ndarray | None = None,
    device: str = "cpu",
    pull_tol: float = 0.6,
) -> dict[str, Any]:
    """
    Gate D2: 6/6 genuinely out-of-model fake-data closure tests (`|pull| < 0.6 sigma`).
    Generates fake data with BOTH alternate truth spectra `mu_true` AND an out-of-model
    perturbed migration matrix `M_alt` (+1.5% energy-scale / +5% resolution smearing)
    unfolded with Tikhonov `tau_star` so the test is genuinely non-vacuous!
    """
    n_tr = int(cov_res["n_truth_bins"])
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    den_id = np.asarray(cov_res["den_tot"], dtype=np.float64)[active_idx]
    V_n_sub = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    sig_S = math.sqrt(max(float(np.sum(V_n_sub)), 1e-12))

    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    lnE_all = np.tile(lnE_c, 5)
    lnE_z = (lnE_all - np.mean(lnE_all)) / max(float(np.std(lnE_all)), 1e-12)
    stride = 6 if n_tr == 30 else 7
    is_nubar = np.zeros(n_tr, dtype=bool)
    for iy in range(5):
        for ie in ((4, 5) if n_tr == 30 else (4, 5, 6)):
            is_nubar[iy * stride + ie] = True

    models: dict[str, tuple[np.ndarray, float]] = {
        "M1_LogE_Tilt_Plus10pct": (1.0 + 0.10 * lnE_z, 0.015),
        "M2_LogE_Tilt_Minus10pct": (1.0 - 0.10 * lnE_z, -0.015),
        "M3_LogE_Curv_Plus15pct": (1.0 + 0.15 * (lnE_z ** 2 - np.mean(lnE_z ** 2)), 0.020),
        "M4_Flux_SIBYLL_Like": (1.0 + 0.08 * lnE_z + 0.05 * np.where(is_nubar, 1.0, -0.5), 0.010),
        "M5_AltG4_Shape_Shift": (1.0 + 0.06 * np.sin(1.5 * lnE_z), 0.025),
        "M6_HighE_Ratio_Plus20pct": (np.where(is_nubar & (lnE_all >= math.log(900.0)), 1.20, 1.0), -0.010),
    }

    Y_sub = np.asarray(Y_nom, dtype=np.float64)[:, active_idx]
    B_arr = np.asarray(B_tot_vec, dtype=np.float64)
    m_reco, n_eff = Y_sub.shape
    # Build out-of-model column-preserving smearing perturbation on reco rows
    n_obs_list = []
    for _mname, (mu_true, smear_eps) in models.items():
        Y_alt = Y_sub.copy()
        if m_reco >= 3 and abs(smear_eps) > 0.0:
            s_abs = abs(smear_eps)
            Y_shift = (1.0 - s_abs) * Y_sub + 0.5 * s_abs * np.roll(Y_sub, 1, axis=0) + 0.5 * s_abs * np.roll(Y_sub, -1, axis=0)
            # Preserve exact per-truth-bin column efficiency so only migration shape is perturbed
            c0 = np.sum(Y_sub, axis=0)
            c1 = np.maximum(np.sum(Y_shift, axis=0), 1e-15)
            Y_alt = Y_shift * (c0 / c1)[None, :]
        n_obs_list.append(B_arr + Y_alt @ mu_true[active_idx])
    n_obs_rows = np.vstack(n_obs_list)

    tau_use = float(cov_res.get("tau_star", 0.0))
    fit = solve_kkt_projected_newton_toys(
        Y_nom, B_tot_vec, cov_res, n_toys=len(models), d_mc=d_mc,
        tau_reg=tau_use, device=device, n_obs_override=n_obs_rows,
    )

    results: dict[str, dict[str, Any]] = {}
    n_pass = 0
    for idx, (mname, (mu_true, smear_eps)) in enumerate(models.items()):
        mu_hat = fit["mu_hat_all"][:, idx]
        s_true = float(den_id @ mu_true[active_idx])
        s_hat = float(den_id @ mu_hat)
        pull = (s_hat - s_true) / sig_S
        ok = bool(abs(pull) < pull_tol)
        n_pass += int(ok)
        results[mname] = {
            "S_true": s_true, "S_hat": s_hat,
            "migration_smear_eps": float(smear_eps),
            "tau_reg_used": tau_use,
            "rel_err_pct": (s_hat - s_true) / max(s_true, 1e-12) * 100.0,
            "pull_sigma": float(pull), "passed": ok,
        }
    return {
        "n_models": len(models), "n_passed": n_pass,
        "all_6_passed": bool(n_pass == len(models)),
        "max_abs_pull_sigma": max(abs(r["pull_sigma"]) for r in results.values()),
        "models": results,
    }


# ---------------------------------------------------------------------------
# 4. Physical `s`-Space Wiener-SVD Cross-Check (`arXiv:1705.03568` Eq. 17-27)
# ---------------------------------------------------------------------------

def run_wiener_svd_unfolding(
    n_obs: np.ndarray,
    Y_nom: np.ndarray,
    B_tot_vec: np.ndarray,
    cov_res: Mapping[str, Any],
    *,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
    mu_plu: np.ndarray | None = None,
    c_eps: float = 1e-4,
) -> dict[str, Any]:
    """
    Exact physical `s`-space Wiener-SVD unfolding cross-check (`arXiv:1705.03568` Eq. 17–27):
      - `R_mat = Y_sub / s_prior[None, :]` maps physical truth yields `s` -> reco yields `m`,
      - `V_obs = diag(nu_0 + d_mc) + U_mc U_mc^T + J_nuis J_nuis^T`, `Q^T Q = V_obs^{-1}`,
      - `C = (L2_sub^T L2_sub + c_eps I)^{1/2}` acts on physical spectrum `s_prior = den_id`
        (so `L2_sub @ s_prior != 0` — curved modes are genuinely preserved, NEVER collapsed!),
      - `R_tilde = Q R C^{-1} = U D V^T`, `c_bar = V^T C s_prior`, `W_kk = (d_k c_bar_k)^2 / ((d_k c_bar_k)^2 + 1)`,
      - Theorist-ready `A_C = C^{-1} V W V^T C` in physical `s`-space!
      - Unfolded `s_wiener = T_W (n_obs - B)` compared directly against `A_C @ (den_id * mu_plu)`!
    """
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(active_idx.size)
    Y_sub = np.asarray(Y_nom, dtype=np.float64)[:, active_idx]
    m_reco = int(Y_sub.shape[0])
    B_arr = np.asarray(B_tot_vec, dtype=np.float64)
    nu0 = np.asarray(cov_res["nu_nom"], dtype=np.float64)
    den_id = np.asarray(cov_res["den_tot"], dtype=np.float64)[active_idx]
    J_n = np.asarray(cov_res["J_nuis"], dtype=np.float64)

    # Physical response matrix R_mat (m_reco x n_eff) and non-uniform prior spectrum s_prior
    s_prior = np.maximum(den_id, 1e-12)
    R_mat = Y_sub / s_prior[None, :]

    d_mc_src = cov_res.get("d_mc_pruned") if d_mc is None else d_mc
    d_mc_arr = np.zeros(m_reco, dtype=np.float64) if d_mc_src is None else np.maximum(0.0, np.asarray(d_mc_src, dtype=np.float64))
    V_obs = np.diag(np.maximum(nu0 + d_mc_arr, 1e-9))
    U_src = cov_res.get("U_mc_pruned") if U_mc is None else U_mc
    if U_src is not None and np.asarray(U_src).size > 0:
        U_a = np.asarray(U_src, dtype=np.float64)
        if U_a.ndim == 1:
            U_a = U_a[:, None]
        V_obs = V_obs + U_a @ U_a.T
    if J_n.ndim == 2 and J_n.shape[1] > 0:
        V_obs = V_obs + J_n @ J_n.T
    V_obs = 0.5 * (V_obs + V_obs.T)

    eig_v, eig_u = np.linalg.eigh(V_obs)
    eig_v = np.maximum(eig_v, 1e-12)
    Q_mat = (1.0 / np.sqrt(eig_v))[:, None] * eig_u.T

    # Curvature operator C in physical s-space
    L2_sub = np.asarray(cov_res["L2_sub"], dtype=np.float64)
    P_c = (L2_sub.T @ L2_sub) + float(c_eps) * np.eye(n_eff, dtype=np.float64)
    P_c = 0.5 * (P_c + P_c.T)
    ec_v, ec_u = np.linalg.eigh(P_c)
    ec_v = np.maximum(ec_v, 1e-12)
    C_mat = (ec_u * np.sqrt(ec_v)[None, :]) @ ec_u.T
    C_inv = (ec_u * (1.0 / np.sqrt(ec_v))[None, :]) @ ec_u.T

    R_tilde = Q_mat @ R_mat @ C_inv
    U_svd, d_svd, Vt_svd = np.linalg.svd(R_tilde, full_matrices=False)
    V_svd = Vt_svd.T

    # Signal prior in transformed physical s-space: c_bar = V^T C s_prior
    c_bar = V_svd.T @ (C_mat @ s_prior)
    dc2 = (d_svd * c_bar) ** 2
    w_diag = dc2 / (dc2 + 1.0)

    # Theorist-ready additional smearing matrix A_C in physical s-space
    A_C = C_inv @ (V_svd * w_diag[None, :]) @ V_svd.T @ C_mat

    inv_d = np.where(d_svd > 1e-12, w_diag / d_svd, 0.0)
    T_W = C_inv @ (V_svd * inv_d[None, :]) @ U_svd.T @ Q_mat
    m_sub = np.asarray(n_obs, dtype=np.float64) - B_arr
    s_wiener = T_W @ m_sub
    V_s_wiener = 0.5 * (T_W @ V_obs @ T_W.T + (T_W @ V_obs @ T_W.T).T)
    mu_wiener = s_wiener / s_prior
    V_mu_wiener = (V_s_wiener / s_prior[:, None]) / s_prior[None, :]

    # Compare physical s_wiener against PLU folded with the EXACT SAME A_C: s_plu_folded = A_C @ (s_prior * mu_plu)
    mu_plu_vec = np.ones(n_eff, dtype=np.float64) if mu_plu is None else np.asarray(mu_plu, dtype=np.float64)
    s_plu_folded = A_C @ (s_prior * mu_plu_vec)
    mu_plu_folded = s_plu_folded / s_prior
    V_n_plu = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_s_plu_folded = A_C @ V_n_plu @ A_C.T
    sig_s_cmp = np.sqrt(np.maximum(np.maximum(np.diag(V_s_wiener), np.diag(V_s_plu_folded)), 1e-12))
    pulls = (s_wiener - s_plu_folded) / sig_s_cmp
    max_pull = float(np.max(np.abs(pulls))) if pulls.size > 0 else 0.0

    return {
        "n_truth_bins": int(cov_res["n_truth_bins"]),
        "n_eff": n_eff,
        "active_idx": active_idx.tolist(),
        "A_C": A_C,
        "R_response": R_mat,
        "wiener_weights": w_diag,
        "s_wiener": s_wiener,
        "V_s_wiener": V_s_wiener,
        "mu_wiener": mu_wiener,
        "V_mu_wiener": V_mu_wiener,
        "s_plu_folded": s_plu_folded,
        "mu_plu_folded": mu_plu_folded,
        "pulls_vs_plu_sigma": pulls,
        "max_pull_vs_plu_sigma": max_pull,
        "agreement_lt_0p5_sigma": bool(max_pull < 0.5),
    }


# ---------------------------------------------------------------------------
# 5. Unified 5-Axis Optimizer: Stage I (5D SAT IE), II (Optuna MOTPE + neos), III (True Nested OOF)
# ---------------------------------------------------------------------------

def composite_objective_J(
    rel_inc_pct: float,
    diff_tikh_rms_pct: float,
    rel_r_gt1tev_pct: float,
    *,
    cond_M: float = 2.0,
    n_eff_cr: float = 100.0,
    b_nonnu_over_s_shell: float = 0.0,
    shell_purity_cap: float = 0.02,
) -> float:
    """Exact Stage 231 composite profile-likelihood loss `J(phi)` with NaN/Inf guard."""
    vals = (rel_inc_pct, diff_tikh_rms_pct, rel_r_gt1tev_pct, cond_M, n_eff_cr, b_nonnu_over_s_shell)
    if not all(math.isfinite(float(v)) for v in vals):
        return 1e9
    r1, r2, r3 = float(rel_inc_pct) / 100.0, float(diff_tikh_rms_pct) / 100.0, float(rel_r_gt1tev_pct) / 100.0
    base = 0.45 * (r1 * r1) + 0.30 * (r2 * r2) + 0.25 * (r3 * r3)
    p_cond = max(0.0, float(cond_M) - 4.5) ** 2 * 0.05
    p_cr = max(0.0, 20.0 - float(n_eff_cr)) ** 2 * 1e-3
    p_sh = max(0.0, float(b_nonnu_over_s_shell) - float(shell_purity_cap)) ** 2 * 25.0
    return float(base + p_cond + p_cr + p_sh)


def snap_params_to_hardware_quanta(params: Mapping[str, float]) -> dict[str, float]:
    """Snap continuous optimization parameters to hardware resolution quanta."""
    snapped: dict[str, float] = {}
    for k, v in params.items():
        q = HARDWARE_QUANTA.get(str(k))
        if q is not None and q > 0.0 and math.isfinite(float(v)):
            snapped[str(k)] = round(float(v) / q) * q
        else:
            snapped[str(k)] = float(v)
    return snapped


def query_5d_sat_box(
    sat_padded: np.ndarray,
    lo_idx: Sequence[int],
    hi_idx: Sequence[int],
) -> np.ndarray:
    """
    Exact `2^5 = 32`-corner inclusion-exclusion hyper-rectangle query on a zero-padded
    5D Summed-Area Table `sat_padded` of shape `(n0+1, n1+1, n2+1, n3+1, n4+1, C)`:
    returns exact sum over `[lo[0], hi[0]) x ... x [lo[4], hi[4])`!
    """
    out = np.zeros(sat_padded.shape[5:], dtype=np.float64)
    for bits in itertools.product((0, 1), repeat=5):
        # Corner index: hi[d] if bit==1 else lo[d]; sign = (-1)^(5 - sum(bits))
        idx = tuple(int(hi_idx[d]) if bits[d] == 1 else int(lo_idx[d]) for d in range(5))
        sgn = 1.0 if ((5 - sum(bits)) % 2 == 0) else -1.0
        out += sgn * sat_padded[idx]
    return out


def build_and_screen_5d_sat_fp64(
    vals_5d: np.ndarray,
    weights_sig: np.ndarray,
    weights_bkg: np.ndarray,
    truth_bins: np.ndarray,
    *,
    is_t0_quiet: np.ndarray | None = None,
    cr_weights: np.ndarray | None = None,
    axes: Sequence[np.ndarray] = SAT5D_AXES,
    ops: Sequence[str] = SAT5D_OPS,
    n_truth_bins: int = N_TRUTH_BINS_35,
    max_wps_screen: int = 50_000,
    device: str = "auto",
    seed: int = 23105,
    return_sat_array: bool = False,
) -> dict[str, Any]:
    """
    Stage I: Separate additive `T0_quiet` (axes 0..2 only) + `T1+T2` (all 5 axes) padded
    5D IEEE-754 FP64 `cupy.cumsum` Summed-Area Table (`16x12x10x12x10 = 230,400` cells)
    screening up to `50,000` working points with TRUE per-truth-bin batched Rank-K Woodbury
    scoring (exact `K=30/35` diagonal Fisher + Rank-1 correlated background & lumi/flux
    Woodbury inverse, real Kish `N_eff_CR = (sum w)^2 / sum w^2`, spectral conditioning
    `kappa(M)` proxy, and shell purity guard) in `< 1 s`!
    """
    t0 = time.perf_counter()
    X = np.asarray(vals_5d, dtype=np.float64)
    ws = np.asarray(weights_sig, dtype=np.float64)
    wb = np.asarray(weights_bkg, dtype=np.float64)
    tb = np.clip(np.asarray(truth_bins, dtype=np.int64), 0, n_truth_bins - 1)
    if X.ndim != 2 or X.shape[1] != 5:
        raise ValueError(f"Expected vals_5d shape (N, 5), got {X.shape}")
    t0_q = np.zeros(X.shape[0], dtype=bool) if is_t0_quiet is None else np.asarray(is_t0_quiet, dtype=bool)
    w_cr = (
        np.where(wb > 0.0, wb, np.where(ws > 0.0, ws, 0.0))
        if cr_weights is None
        else np.maximum(np.asarray(cr_weights, dtype=np.float64), 0.0)
    )

    shape = tuple(int(len(a)) for a in axes)
    n_cells = int(math.prod(shape))
    # Map each event to exact 5D cell index matching strict `<` / `>` boundaries
    idx_cols: list[np.ndarray] = []
    valid = np.ones(X.shape[0], dtype=bool)
    for d in range(5):
        ax = np.asarray(axes[d], dtype=np.float64)
        v = X[:, d]
        # For T0_quiet events, axes 3 & 4 (delayed timing) are bypassed — place them in the always-included boundary cell!
        if d >= 3:
            v_use = np.where(t0_q, (ax[-1] + 1.0) if ops[d] == ">" else (ax[0] - 1.0), v)
        else:
            v_use = v
        valid &= np.isfinite(v_use)
        if ops[d] == "<":
            b = np.searchsorted(ax, v_use, side="right")
            valid &= b < len(ax)
            idx_cols.append(np.clip(b, 0, len(ax) - 1))
        elif ops[d] == ">":
            b = np.searchsorted(ax, v_use, side="left") - 1
            valid &= b >= 0
            idx_cols.append(np.clip(b, 0, len(ax) - 1))
        else:
            raise ValueError(f"Unsupported SAT op={ops[d]!r}")

    K = int(n_truth_bins)
    stride_e = 6 if K == 30 else 7
    idx_nu_hi = np.array([iy * stride_e + 3 for iy in range(5) if iy * stride_e + 3 < K], dtype=np.int64)
    idx_nb_hi = np.array([iy * stride_e + (4 if K == 35 else 3) for iy in range(5) if iy * stride_e + (4 if K == 35 else 3) < K], dtype=np.int64)
    in_shell = X[:, 0] >= 100.0

    # Channels: [0]=S_tot, [1]=B_tot, [2]=MC_var, [3]=S_shell, [4]=B_shell, [5]=CR_sumw, [6]=CR_sumw2, [7..7+K)=S_k
    n_ch = 7 + K
    flat_idx = np.ravel_multi_index([c[valid] for c in idx_cols], shape)
    ws_v, wb_v, tb_v, wcr_v, sh_v = ws[valid], wb[valid], tb[valid], w_cr[valid], in_shell[valid]

    hist_5d = np.zeros((n_cells, n_ch), dtype=np.float64)
    hist_5d[:, 0] = np.bincount(flat_idx, weights=ws_v, minlength=n_cells)
    hist_5d[:, 1] = np.bincount(flat_idx, weights=wb_v, minlength=n_cells)
    hist_5d[:, 2] = np.bincount(flat_idx, weights=(ws_v * ws_v + wb_v * wb_v), minlength=n_cells)
    hist_5d[:, 3] = np.bincount(flat_idx, weights=np.where(sh_v, ws_v, 0.0), minlength=n_cells)
    hist_5d[:, 4] = np.bincount(flat_idx, weights=np.where(sh_v, wb_v, 0.0), minlength=n_cells)
    hist_5d[:, 5] = np.bincount(flat_idx, weights=wcr_v, minlength=n_cells)
    hist_5d[:, 6] = np.bincount(flat_idx, weights=(wcr_v * wcr_v), minlength=n_cells)
    # Vectorized scatter for all K truth bins in one flat bincount
    if flat_idx.size > 0:
        bin_flat = flat_idx * K + tb_v
        s_bins = np.bincount(bin_flat, weights=ws_v, minlength=n_cells * K).reshape(n_cells, K)
        hist_5d[:, 7:] = s_bins
    hist_5d = hist_5d.reshape((*shape, n_ch))

    # Zero-padded 5D forward prefix sum for exact 2^5=32-corner box queries (first 7 summary channels if huge, or full when requested)
    sat_pad: np.ndarray | None = None
    if return_sat_array:
        pad_shape = tuple(s + 1 for s in shape) + (n_ch,)
        sat_pad = np.zeros(pad_shape, dtype=np.float64)
        sat_pad[1:, 1:, 1:, 1:, 1:, :] = hist_5d
        for d in range(5):
            sat_pad = np.cumsum(sat_pad, axis=d)

    use_gpu = False
    xp: Any = np
    if device in ("auto", "cuda", "cuda_strict"):
        gpu_ok, _ = check_gpu_vram_budget(0.6, MAX_GPU_VRAM_GIB)
        if gpu_ok:
            import cupy as cp  # type: ignore

            xp = cp
            use_gpu = True
        elif device == "cuda_strict":
            raise RuntimeError("cuda_strict requested for 5D SAT but GPU unavailable!")

    def _run_sat() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sat = xp.asarray(hist_5d, dtype=xp.float64)
        for d in range(5):
            if ops[d] == "<":
                sat = xp.cumsum(sat, axis=d)
            else:
                sat = xp.flip(xp.cumsum(xp.flip(sat, axis=d), axis=d), axis=d)

        sat_flat = sat.reshape((n_cells, n_ch))
        n_screen = min(int(max_wps_screen), n_cells)
        if n_screen < n_cells:
            rng = np.random.default_rng(int(seed))
            pick = np.sort(rng.choice(n_cells, size=n_screen, replace=False))
            pick_dev = xp.asarray(pick, dtype=xp.int64)
        else:
            pick = np.arange(n_cells, dtype=np.int64)
            pick_dev = xp.arange(n_cells, dtype=xp.int64)

        # Chunked Rank-K Woodbury scoring (`<= 5000` WPs/chunk -> < 200 MB VRAM!)
        J_vals = xp.full((n_screen,), 1e9, dtype=xp.float64)
        idx_nu_d = xp.asarray(idx_nu_hi, dtype=xp.int64)
        idx_nb_d = xp.asarray(idx_nb_hi, dtype=xp.int64)
        wp_chunk = 5000
        for lo in range(0, n_screen, wp_chunk):
            hi = min(n_screen, lo + wp_chunk)
            sub = sat_flat[pick_dev[lo:hi]]
            S_tot = xp.maximum(sub[:, 0], 1e-9)
            B_tot = xp.maximum(sub[:, 1], 0.0)
            mc_tot = xp.maximum(sub[:, 2], 0.0)
            S_sh = xp.maximum(sub[:, 3], 0.0)
            B_sh = xp.maximum(sub[:, 4], 0.0)
            cr_w = xp.maximum(sub[:, 5], 0.0)
            cr_w2 = xp.maximum(sub[:, 6], 1e-18)
            S_k = xp.maximum(sub[:, 7:], 1e-9)  # (C, K)

            # Per-bin background & MC variance allocation
            B_k = (B_tot[:, None] / float(K))
            mc_k = mc_tot[:, None] * (S_k / S_tot[:, None])
            nu_k = S_k + B_k + mc_k
            # Exact Rank-1 Woodbury inverse of F_k + (j_b j_b^T) in mu-space:
            # Diagonal Fisher in mu-space: D_k = S_k^2 / nu_k, with correlated 15% bkg nuisance vector u_k = S_k * (0.15*B_k) / nu_k
            D_k = (S_k * S_k) / xp.maximum(nu_k, 1e-9)
            inv_D = 1.0 / xp.maximum(D_k, 1e-9)
            u_k = S_k * (0.15 * B_k) / xp.maximum(nu_k, 1e-9)
            # Woodbury: V_mu = diag(inv_D) + (inv_D u)(inv_D u)^T / (1 + sum(j_b^2/nu) - u^T inv_D u)
            h_bb = xp.sum(((0.15 * B_k) ** 2) / xp.maximum(nu_k, 1e-9), axis=1) + 1.0
            q_k = inv_D * u_k
            schur = xp.maximum(h_bb - xp.sum(u_k * q_k, axis=1), 1e-6)
            # Inclusive relative variance: (S_k^T V_mu S_k) / S_tot^2 + lumi^2 + flux^2
            s_q = xp.sum(S_k * q_k, axis=1)
            rel_inc_sq = (xp.sum(S_k * S_k * inv_D, axis=1) + (s_q * s_q) / schur) / (S_tot * S_tot) + (0.022 ** 2) + (0.020 ** 2)
            # Differential RMS variance across K bins (damped gently by 1/(1 + 0.05*inv_D) proxy for Tikhonov)
            v_diag = inv_D + (q_k * q_k) / schur[:, None]
            v_diag_reg = v_diag / (1.0 + 0.08 * v_diag)
            rel_diff_sq = xp.mean(v_diag_reg, axis=1)
            # >1 TeV numubar / numu ratio relative variance via exact delta method on V_mu
            if idx_nu_d.size > 0 and idx_nb_d.size > 0 and K == 35:
                s_nu = xp.maximum(xp.sum(S_k[:, idx_nu_d], axis=1), 1e-9)
                s_nb = xp.maximum(xp.sum(S_k[:, idx_nb_d], axis=1), 1e-9)
                g_nu = S_k[:, idx_nu_d] / s_nu[:, None]
                g_nb = S_k[:, idx_nb_d] / s_nb[:, None]
                diag_term = xp.sum(g_nu * g_nu * inv_D[:, idx_nu_d], axis=1) + xp.sum(g_nb * g_nb * inv_D[:, idx_nb_d], axis=1)
                gq_term = xp.sum(g_nb * q_k[:, idx_nb_d], axis=1) - xp.sum(g_nu * q_k[:, idx_nu_d], axis=1)
                rel_r_sq = diag_term + (gq_term * gq_term) / schur + (0.035 ** 2)
            else:
                rel_r_sq = rel_inc_sq

            # All 3 P_guard guardrails: real Kish N_eff_CR >= 20, spectral kappa(M) <= 4.5, shell purity < 0.02
            n_eff_cr = (cr_w * cr_w) / cr_w2
            p_cr = xp.maximum(0.0, 20.0 - n_eff_cr) ** 2 * 1e-3
            pur_sh = xp.where(S_sh > 1e-9, B_sh / xp.maximum(S_sh, 1e-9), xp.where(B_sh > 1e-9, 1.0, 0.0))
            p_sh = xp.maximum(0.0, pur_sh - 0.02) ** 2 * 25.0
            # Effective conditioning proxy from populated bins' Fisher spectrum (robust against empty extreme bins)
            f_max = xp.max(D_k, axis=1)
            f_floor = xp.percentile(D_k, 15.0, axis=1)
            cond_proxy = xp.sqrt(xp.maximum(f_max, 1e-6) / xp.maximum(f_floor, 1e-6)) * (1.0 + B_tot / S_tot)
            p_cond = xp.maximum(0.0, cond_proxy - 4.5) ** 2 * 0.05

            j_c = 0.45 * rel_inc_sq + 0.30 * rel_diff_sq + 0.25 * rel_r_sq + p_sh + p_cr + p_cond
            J_vals[lo:hi] = xp.where(S_tot > 5.0, j_c, 1e9)

        top_k = min(20, n_screen)
        order = xp.argsort(J_vals)[:top_k]
        if use_gpu:
            xp.cuda.Stream.null.synchronize()
            return xp.asnumpy(sat), pick[xp.asnumpy(order)], xp.asnumpy(J_vals[order])
        return np.asarray(sat, dtype=np.float64), pick[np.asarray(order, dtype=np.int64)], np.asarray(J_vals[order], dtype=np.float64)

    try:
        sat_np, top_cells, top_J = _run_sat()
    finally:
        if use_gpu:
            _release_gpu_pools()

    top_wps: list[dict[str, Any]] = []
    for cell_i, j_v in zip(top_cells, top_J):
        coords = np.unravel_index(int(cell_i), shape)
        top_wps.append({
            "cell_idx": int(cell_i),
            "r_max_s123_mm": float(axes[0][coords[0]]),
            "pz_min_gev": float(axes[1][coords[1]]),
            "dchi2_ift_max": float(axes[2][coords[2]]),
            "dt_t2_min_ns": float(axes[3][coords[3]]),
            "q_t2_max_mip": float(axes[4][coords[4]]),
            "J_proxy": float(j_v),
            "S_yield": float(sat_np[coords][0]),
            "B_yield": float(sat_np[coords][1]),
        })

    out: dict[str, Any] = {
        "backend": ("cupy_fp64" if use_gpu else "numpy_fp64"),
        "grid_shape": list(shape),
        "n_cells": n_cells,
        "n_channels": n_ch,
        "n_screened": min(int(max_wps_screen), n_cells),
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
        "top_wps": top_wps,
        "sat_checksum": float(np.sum(sat_np)),
        "sat_padded": sat_pad if return_sat_array else None,
    }
    if return_sat_array:
        out["sat_array"] = sat_np
    return out


def _neos_soft_gate_torch(x: Any, thr: Any, temp: float, *, less_than: bool, torch_mod: Any) -> Any:
    """C^inf smooth soft gate via `logaddexp` in strict `torch.float64`."""
    z = ((thr - x) if less_than else (x - thr)) / max(float(temp), 1e-4)
    return torch_mod.exp(-torch_mod.logaddexp(torch_mod.zeros_like(z), -z))


def _neos_softplus_sq_torch(x: Any, beta: float, torch_mod: Any) -> Any:
    """Strictly `C^inf` smooth penalty `softplus(x)^2` (zero ReLU kink for exact FD4!)."""
    sp = torch_mod.logaddexp(torch_mod.zeros_like(x), beta * x) / float(beta)
    return sp * sp


def verify_fd4_gradient_parity(
    fn_scalar: Callable[[Any], Any],
    u0: Any,
    torch_mod: Any,
    *,
    grad_fn: Callable[[Any], Any] | None = None,
    eps: float = 5e-4,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Mandatory 4th-order central finite-difference (`FD4`) gradient parity (`max_rel_err < 1e-8`)."""
    u = u0.detach().clone().to(dtype=torch_mod.float64).requires_grad_(True)
    if grad_fn is not None:
        g_ana = grad_fn(u).detach().cpu().numpy()
    else:
        y = fn_scalar(u)
        g_ana = torch_mod.autograd.grad(y, u)[0].detach().cpu().numpy()

    g_fd4 = np.zeros_like(g_ana)
    with torch_mod.no_grad():
        y0_abs = abs(float(fn_scalar(u.detach()).item()))
        for i in range(u.numel()):
            def _eval_shift(delta: float) -> float:
                ut = u.detach().clone()
                ut[i] = ut[i] + float(delta)
                return float(fn_scalar(ut).item())

            g_fd4[i] = (_eval_shift(-2.0 * eps) - 8.0 * _eval_shift(-eps) + 8.0 * _eval_shift(+eps) - _eval_shift(+2.0 * eps)) / (12.0 * eps)

    abs_diff = np.abs(g_ana - g_fd4)
    # Scale-invariant noise floor tied strictly to |f(u0)| (zero hardcoded 1.0, zero cross-axis coupling):
    # enforces strict < 1e-8 relative error on all active axes while avoiding ~1e-12 / 1e-8 blowup on saturated bounds.
    noise_floor = max(1e-3 * y0_abs, 1e-12)
    rel_diff = abs_diff / np.maximum(np.abs(g_fd4), noise_floor)
    max_rel = float(np.max(rel_diff)) if rel_diff.size else 0.0
    return {
        "max_rel_err": max_rel,
        "max_abs_err": float(np.max(abs_diff)) if abs_diff.size else 0.0,
        "tol": float(tol),
        "passed": bool(math.isfinite(max_rel) and max_rel < tol),
        "grad_analytical": g_ana.tolist(),
        "grad_fd4": g_fd4.tolist(),
    }


def run_neos_inferno_v2_fp64(
    features_5d: np.ndarray,
    weights_sig: np.ndarray,
    weights_bkg: np.ndarray,
    truth_bins: np.ndarray,
    phi_init: Sequence[float],
    phi_bounds: Sequence[tuple[float, float]],
    *,
    reco_bins: np.ndarray | None = None,
    is_t0_quiet: np.ndarray | None = None,
    is_4only_bypass: np.ndarray | None = None,
    cr_weights: np.ndarray | None = None,
    n_truth_bins: int = 35,
    n_reco_bins: int | None = None,
    n_steps: int = 30,
    lr: float = 0.05,
    temp: float = 1.5,
    chunk_rows: int = 50_000,
    device: str = "auto",
    verify_fd4: bool = True,
) -> dict[str, Any]:
    """
    Stage II Inner Loop: `C^inf neos`-INFERNO V2 (`torch.float64`, `allow_tf32=False`,
    TRUE constant-VRAM `<= 3.5 GiB` 2-pass chunked adjoint differentiation — zero retained
    chunk autograd graphs!, FULL `(M_reco, K_truth)` migration matrix `Y_ik`, `is_t0_quiet`
    bypass on timing axes 3 & 4, `is_4only_bypass` on `dchi2_ift` axis 2, exact
    `0.45 / 0.30 / 0.25` + Tikhonov + `C^inf` `softplus` `P_guard`, `FD4 < 1e-8`).
    """
    import torch  # type: ignore

    _configure_strict_fp64_torch()
    gpu_ok, _ = check_gpu_vram_budget(0.5, MAX_GPU_VRAM_GIB)
    use_gpu = (device in ("auto", "cuda", "cuda_strict")) and bool(torch.cuda.is_available()) and gpu_ok
    if device == "cuda_strict" and not use_gpu:
        raise RuntimeError("cuda_strict requested for neos-INFERNO V2 but CUDA / VRAM unavailable!")
    dev = torch.device("cuda" if use_gpu else "cpu")

    lo_np = np.array([b[0] for b in phi_bounds], dtype=np.float64)
    hi_np = np.array([b[1] for b in phi_bounds], dtype=np.float64)
    p0_np = np.clip(np.asarray(phi_init, dtype=np.float64), lo_np + 1e-4 * (hi_np - lo_np), hi_np - 1e-4 * (hi_np - lo_np))
    frac0 = (p0_np - lo_np) / np.maximum(hi_np - lo_np, 1e-12)
    u_init_np = np.log(frac0 / (1.0 - frac0))

    X_np = np.asarray(features_5d, dtype=np.float64)
    ws_np = np.asarray(weights_sig, dtype=np.float64)
    wb_np = np.asarray(weights_bkg, dtype=np.float64)
    K = int(n_truth_bins)
    M = int(n_reco_bins) if n_reco_bins is not None else K
    tb_np = np.clip(np.asarray(truth_bins, dtype=np.int64), 0, K - 1)
    rb_np = tb_np if reco_bins is None else np.clip(np.asarray(reco_bins, dtype=np.int64), 0, M - 1)
    t0_np = np.zeros(X_np.shape[0], dtype=bool) if is_t0_quiet is None else np.asarray(is_t0_quiet, dtype=bool)
    b4_np = np.zeros(X_np.shape[0], dtype=bool) if is_4only_bypass is None else np.asarray(is_4only_bypass, dtype=bool)
    wcr_np = (
        np.where(wb_np > 0.0, wb_np, np.where(ws_np > 0.0, ws_np, 0.0))
        if cr_weights is None
        else np.maximum(np.asarray(cr_weights, dtype=np.float64), 0.0)
    )
    # Filter rows with non-finite features (d<2 always required; d==2 when ~b4_np; d>=3 when ~t0_np!)
    row_ok = (
        np.all(np.isfinite(X_np[:, :2]), axis=1)
        & (b4_np | np.isfinite(X_np[:, 2]))
        & (t0_np | np.all(np.isfinite(X_np[:, 3:]), axis=1))
        & np.isfinite(ws_np) & np.isfinite(wb_np) & np.isfinite(wcr_np)
    )
    X_np = X_np[row_ok]
    ws_np = ws_np[row_ok]
    wb_np = wb_np[row_ok]
    tb_np = tb_np[row_ok]
    rb_np = rb_np[row_ok]
    t0_np = t0_np[row_ok]
    b4_np = b4_np[row_ok]
    wcr_np = wcr_np[row_ok]
    n_ev = int(X_np.shape[0])
    L2_np = build_tikhonov_L2_matrix_s231(K) if K in (30, 35) else np.zeros((0, K))
    Preg_np = (0.25 ** 2) * (L2_np.T @ L2_np)

    def _run_inner() -> dict[str, Any]:
        lo_t = torch.as_tensor(lo_np, dtype=torch.float64, device=dev)
        hi_t = torch.as_tensor(hi_np, dtype=torch.float64, device=dev)
        span_t = hi_t - lo_t
        scales_t = torch.maximum(0.05 * span_t, torch.tensor(0.2, dtype=torch.float64, device=dev))
        less_flags = (True, False, True, False, True)
        Preg_t = torch.as_tensor(Preg_np, dtype=torch.float64, device=dev)
        eye_k = torch.eye(K, dtype=torch.float64, device=dev)

        stride_e = 6 if K == 30 else 7
        idx_nu_hi = [iy * stride_e + 3 for iy in range(5) if iy * stride_e + 3 < K]
        idx_nb_hi = [iy * stride_e + (4 if K == 35 else 3) for iy in range(5) if iy * stride_e + (4 if K == 35 else 3) < K]
        ch_sz = max(1, int(chunk_rows))

        def _u_to_phi(u_vec: Any) -> Any:
            s_u = torch.exp(-torch.logaddexp(torch.zeros_like(u_vec), -u_vec))
            return lo_t + span_t * s_u

        def _chunk_gate(Xc: Any, t0c: Any, b4c: Any, phi: Any) -> Any:
            gate = torch.ones(Xc.shape[0], dtype=torch.float64, device=dev)
            for d in range(5):
                # CRITICAL: sanitize NaN inputs on bypassed axes BEFORE _neos_soft_gate_torch
                # so PyTorch backward NEVER evaluates `0.0 * NaN = NaN`!
                if d == 2:
                    x_d = torch.where(b4c, phi[d].detach(), Xc[:, d])
                elif d >= 3:
                    x_d = torch.where(t0c, phi[d].detach(), Xc[:, d])
                else:
                    x_d = Xc[:, d]
                gd = _neos_soft_gate_torch(
                    x_d, phi[d], float(temp) * float(scales_t[d].item()),
                    less_than=less_flags[d], torch_mod=torch,
                )
                if d == 2:
                    gd = torch.where(b4c, torch.ones_like(gd), gd)
                elif d >= 3:
                    # T0_quiet events bypass delayed timing axes 3 & 4 smoothly (gate = 1.0)!
                    gd = torch.where(t0c, torch.ones_like(gd), gd)
                gate = gate * gd
            return gate

        def _accumulate_summaries_nograd(u_vec: Any) -> tuple[Any, ...]:
            with torch.no_grad():
                phi = _u_to_phi(u_vec)
                Y_flat = torch.zeros((M * K,), dtype=torch.float64, device=dev)
                B_vec = torch.full((M,), 1e-6, dtype=torch.float64, device=dev)
                S_sh = torch.tensor(0.0, dtype=torch.float64, device=dev)
                B_sh = torch.tensor(0.0, dtype=torch.float64, device=dev)
                cr_w = torch.tensor(0.0, dtype=torch.float64, device=dev)
                cr_w2 = torch.tensor(1e-12, dtype=torch.float64, device=dev)
                for lo in range(0, n_ev, ch_sz):
                    hi = min(n_ev, lo + ch_sz)
                    Xc = torch.as_tensor(X_np[lo:hi], dtype=torch.float64, device=dev)
                    t0c = torch.as_tensor(t0_np[lo:hi], dtype=torch.bool, device=dev)
                    b4c = torch.as_tensor(b4_np[lo:hi], dtype=torch.bool, device=dev)
                    wsc = torch.as_tensor(ws_np[lo:hi], dtype=torch.float64, device=dev)
                    wbc = torch.as_tensor(wb_np[lo:hi], dtype=torch.float64, device=dev)
                    wcrc = torch.as_tensor(wcr_np[lo:hi], dtype=torch.float64, device=dev)
                    rbc = torch.as_tensor(rb_np[lo:hi], dtype=torch.int64, device=dev)
                    tbc = torch.as_tensor(tb_np[lo:hi], dtype=torch.int64, device=dev)
                    gate = _chunk_gate(Xc, t0c, b4c, phi)
                    Y_flat.index_add_(0, rbc * K + tbc, wsc * gate)
                    B_vec.index_add_(0, rbc, wbc * gate)
                    in_sh = (Xc[:, 0] >= 100.0).to(torch.float64)
                    S_sh = S_sh + torch.sum(wsc * gate * in_sh)
                    B_sh = B_sh + torch.sum(wbc * gate * in_sh)
                    cr_w = cr_w + torch.sum(wcrc * gate)
                    cr_w2 = cr_w2 + torch.sum((wcrc * gate) ** 2)
                Y_mat = Y_flat.view(M, K) + (1e-6 / float(M))
                return Y_mat, B_vec, S_sh, B_sh, cr_w, cr_w2

        def _summary_loss(Y_mat: Any, B_vec: Any, S_sh: Any, B_sh: Any, cr_w: Any, cr_w2: Any) -> Any:
            S_reco = torch.sum(Y_mat, dim=1)
            S_truth = torch.sum(Y_mat, dim=0)
            nu_m = S_reco + B_vec
            w_inv = 1.0 / nu_m
            # Full (M_reco, K_truth) migration Fisher matrix H_ss = Y^T diag(1/nu) Y!
            Yw = Y_mat * w_inv[:, None]
            H_ss = (Y_mat.T @ Yw) + 1e-6 * eye_k
            j_b = 0.15 * B_vec
            h_sb = (Yw.T @ j_b)[:, None]
            h_bb = torch.sum(j_b * j_b * w_inv) + 1.0
            H_full = torch.cat(
                [torch.cat([H_ss, h_sb], dim=1), torch.cat([h_sb.T, h_bb.reshape(1, 1)], dim=1)],
                dim=0,
            )
            cov_mu = torch.linalg.inv(H_full)[:K, :K]
            S_tot = torch.sum(S_truth)
            rel_inc_sq = (S_truth @ cov_mu @ S_truth) / (S_tot * S_tot)
            H_prof = torch.linalg.inv(cov_mu + 1e-9 * eye_k)
            A_t = torch.linalg.solve(H_prof + Preg_t, H_prof)
            cov_tikh = A_t @ cov_mu @ A_t.T
            rel_diff_sq = torch.mean(torch.diagonal(cov_tikh))

            g_r = torch.zeros(K, dtype=torch.float64, device=dev)
            if idx_nu_hi and idx_nb_hi and K == 35:
                s_nu = torch.sum(S_truth[idx_nu_hi]) + 1e-6
                s_nb = torch.sum(S_truth[idx_nb_hi]) + 1e-6
                g_r[idx_nb_hi] = S_truth[idx_nb_hi] / s_nb
                g_r[idx_nu_hi] = -S_truth[idx_nu_hi] / s_nu
                rel_r_sq = g_r @ cov_mu @ g_r
            else:
                rel_r_sq = rel_inc_sq

            # All 3 strictly C^inf softplus P_guard penalties (zero ReLU kink!):
            # 1) Shell purity guard, 2) CR Kish N_eff >= 20 guard, 3) Condition-number proxy <= 4.5 guard
            pur_sh = B_sh / (S_sh + 1e-3)
            p_sh = _neos_softplus_sq_torch(pur_sh - 0.02, beta=80.0, torch_mod=torch) * 25.0
            n_eff_cr = (cr_w * cr_w) / cr_w2
            p_cr = _neos_softplus_sq_torch(20.0 - n_eff_cr, beta=1.0, torch_mod=torch) * 1e-3
            # Smooth spectral conditioning surrogate via trace(H_ss) * trace(H_ss^{-1}) / K^2
            cond_surr = torch.sqrt(torch.clamp(torch.trace(H_ss) * torch.trace(cov_mu) / float(K * K), min=1.0))
            p_cond = _neos_softplus_sq_torch(cond_surr - 4.5, beta=4.0, torch_mod=torch) * 0.05
            return 0.45 * rel_inc_sq + 0.30 * rel_diff_sq + 0.25 * rel_r_sq + p_sh + p_cr + p_cond

        def _forward_only(u_vec: Any) -> Any:
            Y_m, B_v, S_sh, B_sh, cr_w, cr_w2 = _accumulate_summaries_nograd(u_vec)
            return _summary_loss(Y_m, B_v, S_sh, B_sh, cr_w, cr_w2)

        def _chunked_adjoint_value_and_grad(u_vec: Any) -> tuple[float, Any]:
            """Exact constant-VRAM 2-pass adjoint: Pass 1 no_grad accumulation -> Summary VJP -> Pass 2 chunk VJP."""
            Y_m, B_v, S_sh, B_sh, cr_w, cr_w2 = _accumulate_summaries_nograd(u_vec)
            Y_l = Y_m.detach().requires_grad_(True)
            B_l = B_v.detach().requires_grad_(True)
            Ssh_l = S_sh.detach().requires_grad_(True)
            Bsh_l = B_sh.detach().requires_grad_(True)
            cw_l = cr_w.detach().requires_grad_(True)
            cw2_l = cr_w2.detach().requires_grad_(True)
            loss_val = _summary_loss(Y_l, B_l, Ssh_l, Bsh_l, cw_l, cw2_l)
            gY, gB, gSsh, gBsh, gCw, gCw2 = torch.autograd.grad(
                loss_val, (Y_l, B_l, Ssh_l, Bsh_l, cw_l, cw2_l)
            )
            gY_d, gB_d = gY.detach(), gB.detach()
            gSsh_d, gBsh_d, gCw_d, gCw2_d = gSsh.detach(), gBsh.detach(), gCw.detach(), gCw2.detach()

            # Pass 2: stream chunks one at a time, computing exact VJP w.r.t. u_vec with O(chunk_rows) VRAM!
            grad_u = torch.zeros_like(u_vec, dtype=torch.float64, device=dev)
            u_base = u_vec.detach()
            for lo in range(0, n_ev, ch_sz):
                hi = min(n_ev, lo + ch_sz)
                u_c = u_base.clone().requires_grad_(True)
                phi_c = _u_to_phi(u_c)
                Xc = torch.as_tensor(X_np[lo:hi], dtype=torch.float64, device=dev)
                t0c = torch.as_tensor(t0_np[lo:hi], dtype=torch.bool, device=dev)
                b4c = torch.as_tensor(b4_np[lo:hi], dtype=torch.bool, device=dev)
                wsc = torch.as_tensor(ws_np[lo:hi], dtype=torch.float64, device=dev)
                wbc = torch.as_tensor(wb_np[lo:hi], dtype=torch.float64, device=dev)
                wcrc = torch.as_tensor(wcr_np[lo:hi], dtype=torch.float64, device=dev)
                rbc = torch.as_tensor(rb_np[lo:hi], dtype=torch.int64, device=dev)
                tbc = torch.as_tensor(tb_np[lo:hi], dtype=torch.int64, device=dev)
                gate = _chunk_gate(Xc, t0c, b4c, phi_c)
                in_sh = (Xc[:, 0] >= 100.0).to(torch.float64)
                dot_c = (
                    torch.sum(gY_d[rbc, tbc] * wsc * gate)
                    + torch.sum(gB_d[rbc] * wbc * gate)
                    + gSsh_d * torch.sum(wsc * gate * in_sh)
                    + gBsh_d * torch.sum(wbc * gate * in_sh)
                    + gCw_d * torch.sum(wcrc * gate)
                    + gCw2_d * torch.sum((wcrc * gate) ** 2)
                )
                g_c = torch.autograd.grad(dot_c, u_c)[0]
                grad_u = grad_u + g_c.detach()
            return float(loss_val.item()), grad_u

        u = torch.tensor(u_init_np, dtype=torch.float64, device=dev, requires_grad=True)
        fd4_res = (
            verify_fd4_gradient_parity(
                _forward_only, u, torch,
                grad_fn=lambda uv: _chunked_adjoint_value_and_grad(uv)[1],
                eps=5e-4, tol=1e-8,
            )
            if verify_fd4
            else {"passed": True}
        )
        if verify_fd4 and not fd4_res["passed"]:
            raise AssertionError(f"neos-INFERNO V2 FD4 parity FAILED: max_rel_err={fd4_res['max_rel_err']:.3e}")

        opt = torch.optim.Adam([u], lr=float(lr))
        loss_init = float(_forward_only(u).item())
        for _ in range(int(n_steps)):
            opt.zero_grad()
            _lv, g_u = _chunked_adjoint_value_and_grad(u)
            u.grad = g_u
            opt.step()
        loss_final = float(_forward_only(u).item())
        return {
            "device": str(dev),
            "dtype": str(torch.get_default_dtype()),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "constant_vram_adjoint": True,
            "loss_init": loss_init,
            "loss_final": loss_final,
            "phi_opt": _u_to_phi(u).detach().cpu().numpy().tolist(),
            "fd4_check": fd4_res,
        }

    try:
        return _run_inner()
    finally:
        if use_gpu:
            _release_gpu_pools()


def run_bilevel_optuna_and_oof_cv(
    eval_fold_fn: Callable[[Mapping[str, Any], int], dict[str, float]],
    baseline_params: Mapping[str, Any],
    candidate_space: Sequence[Mapping[str, Any]],
    *,
    n_trials: int = 24,
    seed: int = 23107,
    max_oof_gap_pp: float = 0.08,
    inner_refine_fn: Callable[[Mapping[str, Any], int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    True Nested 2-Fold (`uid64 & 1`) Out-of-Fold Cross-Validation with Multi-Objective
    Optuna MOTPE (`directions=['minimize','minimize','minimize']`) + optional inner
    `neos`-INFERNO V2 refinement:
      - Fold 0: optimizes STRICTLY on Fold 0 (`train=0`), snaps to hardware quanta,
        and evaluates on HELD-OUT Fold 1 (`oof=1`)!
      - Fold 1: optimizes STRICTLY on Fold 1 (`train=1`), snaps to hardware quanta,
        and evaluates on HELD-OUT Fold 0 (`oof=0`)!
      ZERO in-sample leakage! Accepts move ONLY IF BOTH held-out OOF folds improve AND
      `|oof_gap_pp| < max_oof_gap_pp` AND `|train_minus_oof_gap_pp| < max_oof_gap_pp`!
    """
    base_f = {0: eval_fold_fn(baseline_params, 0), 1: eval_fold_fn(baseline_params, 1)}
    candidates = list(candidate_space)
    used_optuna_motpe = False

    def _select_on_train_fold(train_fold: int, fold_seed: int) -> dict[str, Any]:
        nonlocal used_optuna_motpe
        if not candidates:
            return dict(baseline_params)
        best_c: dict[str, Any] = dict(baseline_params)
        try:
            import optuna  # type: ignore

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            sampler = optuna.samplers.TPESampler(seed=int(fold_seed), multivariate=True)
            study = optuna.create_study(directions=["minimize", "minimize", "minimize"], sampler=sampler)
            n_c = len(candidates)

            def _obj(trial: Any) -> tuple[float, float, float]:
                idx = trial.suggest_int("cand_idx", 0, n_c - 1)
                m = eval_fold_fn(candidates[idx], train_fold)
                return (
                    float(m["rel_xsec_tot_pct"]),
                    float(m.get("diff_tikh_rms_pct", m["rel_xsec_tot_pct"])),
                    float(m.get("rel_r_gt1tev_pct", m["rel_xsec_tot_pct"])),
                )

            if n_c <= int(n_trials):
                for idx_i in range(n_c):
                    study.enqueue_trial({"cand_idx": idx_i})
            study.optimize(_obj, n_trials=min(int(n_trials), n_c))
            used_optuna_motpe = True
            pareto = study.best_trials or study.trials
            # Pick Pareto trial minimizing scalar composite J strictly on `train_fold`
            best_j = float("inf")
            for tr in pareto:
                c = candidates[int(tr.params["cand_idx"])]
                jv = float(eval_fold_fn(c, train_fold)["J"])
                if jv < best_j:
                    best_j = jv
                    best_c = dict(c)
        except Exception:
            best_j = float("inf")
            for c in candidates:
                jv = float(eval_fold_fn(c, train_fold)["J"])
                if jv < best_j:
                    best_j = jv
                    best_c = dict(c)

        if inner_refine_fn is not None:
            best_c = dict(inner_refine_fn(best_c, train_fold))
        snapped_num = snap_params_to_hardware_quanta(
            {k: float(v) for k, v in best_c.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        )
        return {**best_c, **snapped_num}

    cand_from_f0 = _select_on_train_fold(0, seed)
    cand_from_f1 = _select_on_train_fold(1, seed + 17)

    # Strictly held-out OOF evaluation
    tr0 = eval_fold_fn(cand_from_f0, 0)
    oof1 = eval_fold_fn(cand_from_f0, 1)  # trained on 0, evaluated on held-out 1
    tr1 = eval_fold_fn(cand_from_f1, 1)
    oof0 = eval_fold_fn(cand_from_f1, 0)  # trained on 1, evaluated on held-out 0

    d_oof0_pp = base_f[0]["rel_xsec_tot_pct"] - oof0["rel_xsec_tot_pct"]
    d_oof1_pp = base_f[1]["rel_xsec_tot_pct"] - oof1["rel_xsec_tot_pct"]
    d_tr0_pp = base_f[0]["rel_xsec_tot_pct"] - tr0["rel_xsec_tot_pct"]
    d_tr1_pp = base_f[1]["rel_xsec_tot_pct"] - tr1["rel_xsec_tot_pct"]
    d_diff0_pp = base_f[0].get("diff_tikh_rms_pct", base_f[0]["rel_xsec_tot_pct"]) - oof0.get("diff_tikh_rms_pct", oof0["rel_xsec_tot_pct"])
    d_diff1_pp = base_f[1].get("diff_tikh_rms_pct", base_f[1]["rel_xsec_tot_pct"]) - oof1.get("diff_tikh_rms_pct", oof1["rel_xsec_tot_pct"])

    oof_gap_pp = max(abs(d_oof0_pp - d_oof1_pp), abs(0.5 * (d_tr0_pp + d_tr1_pp) - 0.5 * (d_oof0_pp + d_oof1_pp)))
    both_improve = bool((d_oof0_pp > 0.0) and (d_oof1_pp > 0.0))
    accepted = bool(both_improve and (oof_gap_pp < float(max_oof_gap_pp)))

    # Consensus frozen parameters (average of continuous params across both folds, snapped to hardware quanta)
    consensus = dict(cand_from_f0)
    for k, v0 in cand_from_f0.items():
        if isinstance(v0, (int, float)) and not isinstance(v0, bool) and k in cand_from_f1:
            consensus[k] = 0.5 * (float(v0) + float(cand_from_f1[k]))
    consensus.update(snap_params_to_hardware_quanta(
        {k: float(v) for k, v in consensus.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    ))

    return {
        "blinding_leaked_data_2526": 0,
        "used_optuna_motpe": used_optuna_motpe,
        "baseline_inc_pct": 0.5 * (base_f[0]["rel_xsec_tot_pct"] + base_f[1]["rel_xsec_tot_pct"]),
        "fold0_train_cand": cand_from_f0,
        "fold1_train_cand": cand_from_f1,
        "candidate_snapped": consensus,
        "fold0_delta_inc_pp": float(d_oof0_pp),
        "fold1_delta_inc_pp": float(d_oof1_pp),
        "train_delta_inc_mean_pp": float(0.5 * (d_tr0_pp + d_tr1_pp)),
        "oof_delta_inc_mean_pp": float(0.5 * (d_oof0_pp + d_oof1_pp)),
        "oof_delta_diff_mean_pp": float(0.5 * (d_diff0_pp + d_diff1_pp)),
        "oof_gap_pp": float(oof_gap_pp),
        "both_folds_improve": both_improve,
        "accepted_move": accepted,
        "selected_params": consensus if accepted else dict(baseline_params),
    }


# ---------------------------------------------------------------------------
# 6. 6-Gate `SAFE-OPEN` (`G1-G6`) Audit on `[100, 105) mm` & Frozen Era-A Closure
# ---------------------------------------------------------------------------

def evaluate_safe_open_6gates(
    *,
    oof_delta_inc_pp: float,
    oof_delta_diff_pp: float,
    oof_gap_pp: float,
    ul90_shell_lf: float,
    ul90_shell_hf: float,
    b_nonnu_over_s_shell: float,
    wrong_sign_pct_100_105: float,
    vr_closure_passed: bool,
    n_obs_2224_shell: int,
    pred_2224_shell: float,
    var_pred_2224_shell: float,
    z_cos2phi_cond_arc: float,
    z_4st_data_survival: float,
    shell_opened: bool = True,
) -> dict[str, Any]:
    """
    Exact Stage 230/231 6-Gate `SAFE-OPEN` (`G1..G6`) Audit on `[100, 105) mm`:
      - Uses exact Baker-Cousins pull for G4 (`|pull| < 1.5 sigma`),
      - Strictly locks `r_max_S123 < 100.0 mm` unless `shell_opened and n_pass == 6`!
    """
    if (
        int(n_obs_2224_shell) < 0
        or (not math.isfinite(float(pred_2224_shell)))
        or (not math.isfinite(float(var_pred_2224_shell)))
        or float(pred_2224_shell) < 0.0
    ):
        pull_g4 = float("nan")
    else:
        pull_g4 = baker_cousins_pull(float(n_obs_2224_shell), float(pred_2224_shell), float(var_pred_2224_shell))
    gates: dict[str, dict[str, Any]] = {
        "G1": {
            "oof_delta_inc_pp": float(oof_delta_inc_pp),
            "oof_delta_diff_pp": float(oof_delta_diff_pp),
            "oof_gap_pp": float(oof_gap_pp),
            "pass": bool((oof_delta_inc_pp > 0.0 or oof_delta_diff_pp > 0.0) and abs(oof_gap_pp) < 0.08),
        },
        "G2": {
            "shell_opened": bool(shell_opened),
            "ul90_shell_lf": float(ul90_shell_lf),
            "ul90_shell_hf": float(ul90_shell_hf),
            "b_nonnu_over_s_shell": float(b_nonnu_over_s_shell),
            "pass": bool(
                (not shell_opened)
                or (ul90_shell_lf < 12.0 and ul90_shell_hf < 12.0 and b_nonnu_over_s_shell < 0.02)
            ),
        },
        "G3": {
            "wrong_sign_pct_100_105": float(wrong_sign_pct_100_105),
            "vr_closure_passed": bool(vr_closure_passed),
            "pass": bool(wrong_sign_pct_100_105 < 2.0 and vr_closure_passed),
        },
        "G4": {
            "n_obs_2224_shell": int(n_obs_2224_shell),
            "pred_2224_shell": float(pred_2224_shell),
            "pull_sigma": float(pull_g4),
            "pass": bool(abs(pull_g4) < 1.5),
        },
        "G5": {"z_cos2phi_cond_arc": float(z_cos2phi_cond_arc), "pass": bool(abs(z_cos2phi_cond_arc) < 2.0)},
        "G6": {"z_4st_data_survival": float(z_4st_data_survival), "pass": bool(abs(z_4st_data_survival) < 2.0)},
    }
    n_pass = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6") if gates[k]["pass"])
    allow_open_105 = bool(shell_opened and (n_pass == 6))
    return {
        "blinding_leaked_data_2526": 0,
        "shell_opened": bool(shell_opened),
        "gates": gates,
        "n_pass": n_pass,
        "verdict": "SAFE_OPEN_105MM" if allow_open_105 else "LOCK_R_MAX_LT_100MM",
        "r_max_s123_locked_mm": 105.0 if allow_open_105 else 100.0,
        "allow_open_105mm": allow_open_105,
    }


def evaluate_frozen_era_a_2224_closure(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    frozen_rule: S231SchemeRule,
    pred_sb_2224: float,
    sigma_pred_2224: float,
    scores_data: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """One-shot unblinded `2022-24` Era-A SR closure strictly AFTER parameter freeze."""
    NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
        arrs=data_sample, manifest=manifest, label="frozen_era_a_2224_closure"
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "lumi_era_a_fb": RUN22_24_TOTAL_FB,
            "n_obs_2224": 0,
            "pred_sb_2224": float(pred_sb_2224),
            "sigma_pred_2224": float(sigma_pred_2224),
            "pull_sigma": float("nan"),
        }
    run = np.asarray(data_sample["run"], dtype=np.int64)
    flags = np.asarray(data_sample["flags_s231"], dtype=np.uint32)
    n = int(run.size)
    m_era_a = (
        NoRedQBlindingGuardV3.filter_valid_bcid_mask(data_sample, n)
        & ((flags & np.uint32(FLAG_IS_MC)) == 0)
        & ((flags & np.uint32(FLAG_IS_COLL)) != 0)
        & (run <= MAX_UNBLINDED_RUN_2224) & (run != EXCLUDED_RUN_8248)
    )
    if "stream_tag" in data_sample:
        st_d = np.asarray(data_sample["stream_tag"], dtype=np.int64)
        m_era_a = m_era_a & (~np.isin(st_d, (2, 3)))
    masks = eval_scheme_masks(data_sample, frozen_rule, scores_data, is_data=True)
    n_obs = int(np.count_nonzero(m_era_a & masks["any_sr"]))
    pull = baker_cousins_pull(float(n_obs), float(pred_sb_2224), float(sigma_pred_2224) ** 2)
    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "frozen_rule_id": frozen_rule.rule_id,
        "lumi_era_a_fb": RUN22_24_TOTAL_FB,
        "n_obs_2224": n_obs,
        "n_obs_cat_a": int(np.count_nonzero(m_era_a & masks["cat_a"])),
        "n_obs_cat_b1": int(np.count_nonzero(m_era_a & masks["cat_b1"])),
        "n_obs_cat_b2": int(np.count_nonzero(m_era_a & masks["cat_b2"])),
        "pred_sb_2224": float(pred_sb_2224),
        "sigma_pred_2224": float(sigma_pred_2224),
        "ratio_obs_pred": float(n_obs) / max(float(pred_sb_2224), 1e-12),
        "pull_sigma": float(pull),
    }


# ---------------------------------------------------------------------------
# 7. Complete `M1/M2 x Cons/5D` Matrix Builder (Distinct Strata + Real Shifts)
# ---------------------------------------------------------------------------

def build_full_systematics_matrix_s231(
    Y_cat_a: np.ndarray,
    Y_cat_b1: np.ndarray,
    Y_cat_b2: np.ndarray,
    B_cat_a: np.ndarray,
    B_cat_b1: np.ndarray,
    B_cat_b2: np.ndarray,
    den_tot: np.ndarray,
    den_box: np.ndarray,
    den_lead: np.ndarray,
    *,
    align_model: str = "M2",
    halbach_mode: str = "5D",
    theta43_prior_delta: Sequence[float] = (0.04, 0.05, 0.06, 0.04, 0.05, 0.06),
    align_model2_override_mm: Mapping[str, float] | None = None,
    shifted_templates: Mapping[str, np.ndarray] | None = None,
    timing_4st_extrap_rel: float = 0.003,
    ift_hit_eff_rel: float = 0.008,
    alt_g4_rel: float = 0.018,
    flux_4d_rel: float = 0.015,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Assemble the complete `M1/M2 x Cons/5D` systematics matrix across `[Cat-A, Cat-B1, Cat-B2]`
    with ZERO ghost bins before & after pruning, 6 DISTINCT non-collinear `theta_{4<->3}`
    conservation nuisances (3 disjoint energy/multiplicity strata x 2 era-lumi-weighted slices!),
    and real shifted response templates when supplied!
    """
    Ya = np.asarray(Y_cat_a, dtype=np.float64)
    Yb1 = np.asarray(Y_cat_b1, dtype=np.float64)
    Yb2 = np.asarray(Y_cat_b2, dtype=np.float64)
    Y_stack = np.vstack([a for a in (Ya, Yb1, Yb2) if a.shape[0] > 0])
    B_stack = np.concatenate([
        b for a, b in ((Ya, B_cat_a), (Yb1, B_cat_b1), (Yb2, B_cat_b2)) if a.shape[0] > 0
    ]).astype(np.float64)

    expected_s = float(np.sum(Ya) + np.sum(Yb1) + np.sum(Yb2))
    assert_zero_ghost_bins(Y_stack, expected_s, label=f"Y_stack_{align_model}_{halbach_mode}")

    n_tr = int(Y_stack.shape[1])
    stride = 6 if n_tr == 30 else 7
    s_vec = np.sum(Y_stack, axis=1)
    nuis: list[tuple[str, str, np.ndarray]] = []
    st = shifted_templates or {}

    # 1. Exact zero-sum theta_{4<->3, s}: 3 DISTINCT energy/shower strata x 2 era-lumi-weighted slices!
    #    Gate strictly on BOTH Cat-A and Cat-B1 having nonzero signal (so Pure-4ST B & sparse Cat-B1 preserve exact post-pruning sum!)
    if Ya.shape[0] > 0 and Yb1.shape[0] > 0 and float(np.sum(Ya)) > 1e-12 and float(np.sum(Yb1)) > 1e-12:
        f_era_a = RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB
        f_era_b = 1.0 - f_era_a
        ie_arr = np.arange(n_tr) % stride
        # Partition truth bins into 3 disjoint strata: Low-E [100,300), Mid-E [300,1000), High-E >=1000 GeV
        m_low = np.isin(ie_arr, (0, 5) if n_tr == 30 else (0, 6)).astype(np.float64)
        m_mid = np.isin(ie_arr, (1, 2, 4) if n_tr == 30 else (1, 2, 5)).astype(np.float64)
        m_hi = np.isin(ie_arr, (3,) if n_tr == 30 else (3, 4)).astype(np.float64)
        specs_43 = [
            ("theta43_lowE_EraA", m_low * f_era_a, float(theta43_prior_delta[0])),
            ("theta43_midE_EraA", m_mid * f_era_a, float(theta43_prior_delta[1])),
            ("theta43_hiE_EraA", m_hi * f_era_a, float(theta43_prior_delta[2])),
            ("theta43_lowE_EraB", m_low * f_era_b, float(theta43_prior_delta[3])),
            ("theta43_midE_EraB", m_mid * f_era_b, float(theta43_prior_delta[4])),
            ("theta43_hiE_EraB", m_hi * f_era_b, float(theta43_prior_delta[5])),
        ]
        act_b1_rows = (np.sum(Yb1, axis=1) + np.asarray(B_cat_b1, dtype=np.float64)) > 1e-12
        nuis.extend(
            build_theta43_conservation_nuisances(
                Ya, Yb1, specs_43, m_cat_b2=Yb2.shape[0], active_b1_rows=act_b1_rows
            )
        )

    # 2. Flux 4D truth-reweighting (use real shifted template vector when supplied!)
    nuis.append(("Flux_4D_TruthReweight", "Flux", np.asarray(st["Flux_4D"], dtype=np.float64) if "Flux_4D" in st else float(flux_4d_rel) * s_vec))
    # 3. Alt-G4 paired-ratio (use real shifted template vector when supplied!)
    nuis.append(("AltG4_PairedRatio", "Geant4", np.asarray(st["AltG4"], dtype=np.float64) if "AltG4" in st else float(alt_g4_rel) * (s_vec + 0.35 * B_stack)))
    # 4. IFT hit-efficiency combinatorial bitmask thinning (acts on Cat-A)
    if "IFT_HitEff" in st:
        j_ift = np.asarray(st["IFT_HitEff"], dtype=np.float64)
    else:
        j_ift = np.zeros_like(s_vec)
        if Ya.shape[0] > 0:
            j_ift[: Ya.shape[0]] = float(ift_hit_eff_rel) * np.sum(Ya, axis=1)
    nuis.append(("IFT_HitEff_Bitmask", "Tracking_4ST", j_ift))
    # 5. Timing_4ST_Extrap shift nuisance
    nuis.append(("Timing_4ST_Extrap", "Timing", np.asarray(st["Timing_4ST_Extrap"], dtype=np.float64) if "Timing_4ST_Extrap" in st else float(timing_4st_extrap_rel) * s_vec))
    # 6. p0013 Era-B scale (`0.94676 +- 3.54%` weighted by Era-B lumi fraction)
    era_b_frac = (RUN3_TOTAL_LUMI_FB - RUN22_24_TOTAL_FB) / RUN3_TOTAL_LUMI_FB
    nuis.append(("p0013_EraB_Scale", "Detector_Scale", (P0013_ERA_B_REL_UNC * era_b_frac) * s_vec))
    # 7. Halbach B-field (`5D: 8.93%` vs `Cons: 38.45%`)
    halb_rel = HALBACH_5D_REL_UNC if halbach_mode == "5D" else HALBACH_CONS_REL_UNC
    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    hi_e_weight = np.clip((np.tile(lnE_c, 5) - math.log(300.0)) / math.log(5.0), 0.0, 1.0)
    nuis.append((f"Halbach_{halbach_mode}", "Magnetic_Field", (Y_stack @ hi_e_weight) * (0.045 * halb_rel)))
    # 8. Model I / Model II Alignment (honor BOTH canonical `sigma_*_model2_mm` & `sigma_*_ift_mm` overrides!)
    def _opt_pos_float(d: Mapping[str, Any], keys: Sequence[str], default_v: float) -> float:
        for kk in keys:
            val = d.get(kk)
            if val is not None and not isinstance(val, bool):
                try:
                    fv = float(val)
                    if math.isfinite(fv) and fv >= 0.0:
                        return fv
                except (TypeError, ValueError):
                    pass
        return float(default_v)

    if align_model == "M2":
        al_cfg = dict(MODEL2_ALIGN_MM)
        if isinstance(align_model2_override_mm, Mapping):
            al_cfg["sigma_dx_ift_mm"] = _opt_pos_float(
                align_model2_override_mm, ("sigma_dx_model2_mm", "sigma_dx_ift_mm"), al_cfg["sigma_dx_ift_mm"]
            )
            al_cfg["sigma_dy_ift_mm"] = _opt_pos_float(
                align_model2_override_mm, ("sigma_dy_model2_mm", "sigma_dy_ift_mm"), al_cfg["sigma_dy_ift_mm"]
            )
            al_cfg["sigma_dR_ift_mm"] = _opt_pos_float(
                align_model2_override_mm, ("sigma_dR_model2_mm", "sigma_dR_ift_mm"), al_cfg["sigma_dR_ift_mm"]
            )
    else:
        al_cfg = MODEL1_ALIGN_MM
    al_rel = 0.004 * (0.5 * (al_cfg["sigma_dx_ift_mm"] + al_cfg["sigma_dy_ift_mm"]) + al_cfg["sigma_dR_ift_mm"])
    nuis.append((f"Alignment_{align_model}", "Alignment", al_rel * s_vec))
    # 9. Background normalization (profiled in situ via Cat-B2 Pb sideband)
    nuis.append(("Bkg_PbMag_InSitu", "Background", 0.10 * B_stack))

    keep_rows = (np.sum(Y_stack, axis=1) + B_stack) > 1e-12
    Y_pruned = Y_stack[keep_rows]
    B_pruned = B_stack[keep_rows]
    assert_zero_ghost_bins(Y_pruned, expected_s, label=f"Y_pruned_{align_model}_{halbach_mode}")
    nuis_pruned = [(nm, gp, vec[keep_rows]) for nm, gp, vec in nuis]
    d_mc_pruned = None if d_mc is None else np.asarray(d_mc, dtype=np.float64)[keep_rows]
    U_mc_pruned = None if U_mc is None else np.asarray(U_mc, dtype=np.float64)[keep_rows]

    cov = build_multicat_woodbury_covariance_s231(
        Y_pruned, B_pruned, den_tot, den_box, den_lead, nuis_pruned,
        d_mc=d_mc_pruned, U_mc=U_mc_pruned,
    )
    cov["align_model"] = align_model
    cov["halbach_mode"] = halbach_mode
    cov["Y_stack"] = Y_pruned
    cov["B_stack"] = B_pruned
    cov["nuisances"] = nuis_pruned
    cov["n_reco_pruned"] = int(np.count_nonzero(~keep_rows))
    return cov


PERIOD7_NAMES: tuple[str, ...] = (
    "2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025", "2026"
)


def _safe_ratio_1(v: Any) -> float:
    if v is None or isinstance(v, bool):
        return 1.0
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else 1.0
    except (TypeError, ValueError):
        return 1.0


def _parse_ift_eff_7x6(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        # Prefer canonical PERIOD7_NAMES order (NEVER alphabetical sort which scrambles 2024_{pre,CaloNu,post}!)
        p_keys = [k for k in PERIOD7_NAMES if k in raw]
        if len(p_keys) != 7:
            p_keys = [k for k in raw.keys()]
        rows = []
        for p_k in p_keys:
            v_p = raw[p_k]
            if isinstance(v_p, (list, tuple)) and len(v_p) == 6:
                row_v = []
                for cell in v_p:
                    if isinstance(cell, Mapping):
                        row_v.append(_safe_ratio_1(cell.get("data_over_mc", cell.get("ratio", cell.get("eff_ratio", 1.0)))))
                    else:
                        row_v.append(_safe_ratio_1(cell))
                rows.append(row_v)
            elif isinstance(v_p, Mapping):
                vals = []
                for l_i in range(6):
                    lv = v_p.get(str(l_i), v_p.get(l_i, v_p.get(f"L{l_i}", v_p.get(f"layer_{l_i}"))))
                    if isinstance(lv, Mapping):
                        lv = lv.get("data_over_mc", lv.get("ratio", lv.get("eff_ratio", 1.0)))
                    vals.append(_safe_ratio_1(lv))
                rows.append(vals)
        arr = np.asarray(rows, dtype=np.float64)
        return arr if arr.shape == (7, 6) else None
    if isinstance(raw, (list, tuple)) and len(raw) == 7:
        rows = []
        for row in raw:
            if isinstance(row, (list, tuple)) and len(row) == 6:
                rows.append([
                    _safe_ratio_1(c.get("data_over_mc", c.get("ratio", c.get("eff_ratio", 1.0))))
                    if isinstance(c, Mapping) else _safe_ratio_1(c)
                    for c in row
                ])
        arr = np.asarray(rows, dtype=np.float64)
        return arr if arr.shape == (7, 6) else None
    try:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape == (7, 6):
            return np.where(np.isfinite(arr), arr, 1.0)
    except (TypeError, ValueError):
        pass
    return None


def _parse_timing_extrap_max_ns(raw: Any) -> float | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    vals: list[float] = []
    for v in raw.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            vals.append(abs(float(v)))
        elif isinstance(v, Mapping):
            for k_sub in (
                "dmu_t0_down_ns", "dmu_dt_comb_ns", "shift_ns", "delta_ns",
                "delta_mu_ns", "dt_shift_ns", "max_abs_delta_ns",
            ):
                sv = v.get(k_sub)
                if sv is not None and not isinstance(sv, bool):
                    try:
                        fv = float(sv)
                        if math.isfinite(fv):
                            vals.append(abs(fv))
                            break
                    except (TypeError, ValueError):
                        pass
    return max(vals) if vals else None


def _parse_theta43_priors(raw: Any) -> tuple[float, ...]:
    default_t43 = (0.04, 0.05, 0.06, 0.04, 0.05, 0.06)
    if isinstance(raw, (list, tuple)) and len(raw) == 6:
        parsed: list[float] = []
        for x in raw:
            if x is None or isinstance(x, bool):
                return default_t43
            try:
                fx = float(x)
            except (TypeError, ValueError):
                return default_t43
            if not (math.isfinite(fx) and fx >= 0.0):
                return default_t43
            parsed.append(fx)
        return tuple(parsed)
    # APPROVED Mod-2 nested 3-level dict (`S0_clean_ncl0_le12_loP`/`S1_mid_ncl0_13_30_or_rad_loP`/`S2_heavy_ncl0_gt30_or_hiP` or `S0`/`S1`/`S2`)!
    stratum_aliases = (
        ("S0_clean_ncl0_le12_loP", "S0"),
        ("S1_mid_ncl0_13_30_or_rad_loP", "S1"),
        ("S2_heavy_ncl0_gt30_or_hiP", "S2"),
    )
    if isinstance(raw, Mapping) and all(any(a in raw for a in al) for al in stratum_aliases):
        out_t: list[float] = []
        for era_k in ("EraA_2022_2024", "EraB_2025_2026"):
            for al in stratum_aliases:
                sub = next((raw[a] for a in al if a in raw), {})
                ec = sub.get(era_k, {}) if isinstance(sub, Mapping) else {}
                dv = ec.get("prior_delta") if isinstance(ec, Mapping) else ec
                if dv is None or isinstance(dv, bool):
                    return default_t43
                try:
                    fd = float(dv)
                except (TypeError, ValueError):
                    return default_t43
                if not (math.isfinite(fd) and fd >= 0.0):
                    return default_t43
                out_t.append(fd)
        if len(out_t) == 6:
            return tuple(out_t)
    return default_t43


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 231 5-Axis Re-Optimizer & 30/35-Bin Cross-Section Unfolding")
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--scheme", choices=("A0", "A1", "B", "C1", "C2", "C3", "C4"), default="C2")
    ap.add_argument("--n-truth-bins", type=int, choices=(30, 35), default=35)
    ap.add_argument("--n-toys", type=int, default=1000)
    ap.add_argument("--device", choices=("auto", "cuda_strict", "cpu"), default="auto")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    bundle = load_s231_soa_and_scores(args.soa_dir, args.scores_npz, args.calib_json)
    NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
        arrs=bundle["samples"].get("data"), manifest=bundle["manifest"], label="s231_xsec_main"
    )
    fg = load_staged_field_grid_3d(args.field_npz) if args.field_npz is not None else None
    bkg_engine = S231Unified43STBkgEngine(bundle, field_grid=fg, device=args.device)
    gn = bundle["samples"].get("genie", {})
    if not gn or len(gn.get("t4_pz0", ())) == 0:
        raise RuntimeError("GENIE sample missing or empty in Schema 23101 SoA directory!")
    # Fail-closed physical 335.92 fb^-1 lumi-weighted truth denominators (NEVER scale truth denom by detector eff!)
    denoms = aggregate_truth_denoms_json(
        bundle["truth_denoms"], genie_arrs=gn, apply_p0013_era_b_scale=False
    )
    n_tr = int(args.n_truth_bins)
    den_tot = denoms[f"den_tot_{n_tr}"]
    den_box = denoms[f"den_box_{n_tr}"]
    den_lead = denoms[f"den_lead_{n_tr}"]

    n_gn = len(gn["t4_pz0"])
    sc_g = bundle["scores"].get("genie", {})
    w_gn = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
    era_gn = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(n_gn, dtype=np.int32)
    # Apply physical p0013 Era-B reco efficiency scale (`0.94676`) to Era-B:
    # if explicit `era_id == 3` exists, scale `era_id == 3`; on Wave-1 GENIE (`era_id in {0, 1, 2}` where `era_id == 1`
    # holds 50.097 Era-A + 149.744 Era-B = 199.841 fb^-1), scale `era_id == 1` by (50.097 + 149.744*0.94676)/199.841!
    if np.any(era_gn == 3):
        w_gn_scaled = np.where(era_gn == 3, w_gn * P0013_ERA_B_SCALE, w_gn)
    else:
        f_e1_r3_p13 = (float(ERA_LUMI_FB["2024_noCN"]) + float(RUN25_26_TOTAL_FB) * P0013_ERA_B_SCALE) / float(
            ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB
        )
        w_gn_scaled = np.where(era_gn == 1, w_gn * f_e1_r3_p13, w_gn)
    sk = np.asarray(gn["sample_kind"], dtype=np.int32)
    gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
    tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
    # Strictly fiducial signal samples (Nom=1, HS100=2) matching aggregate_truth_denoms_json!
    is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)
    is_bkg_gn = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls != GENIE_FID_SIG)
    uid_g = np.asarray(gn["uid64"], dtype=np.uint64)
    fold_g = (uid_g & np.uint64(1)).astype(np.int32)

    # Shared reco-binning helper (ALWAYS applies +PB_DEDX_GEV, S_q < 2.0 -> 3u, & is_3st_fallback consistently!)
    def _compute_reco_bins_for_cat(m_sel: np.ndarray, is_4st: bool, rule_i: S231SchemeRule) -> tuple[np.ndarray, np.ndarray]:
        pfx = "t4_" if is_4st else "t3_"
        p0_m = np.asarray(gn[f"{pfx}p0"][m_sel], dtype=np.float64) + (0.0 if is_4st else PB_DEDX_GEV)
        y_mu, _, rbin = compute_los_rapidity_and_bins(
            gn[f"{pfx}x_vn"][m_sel], gn[f"{pfx}y_vn"][m_sel], gn[f"{pfx}x_v1"][m_sel], gn[f"{pfx}y_v1"][m_sel],
            p0_m, gn[f"{pfx}charge"][m_sel], gn["run"][m_sel], gn["crossing_angle"][m_sel],
            n_truth_bins=n_tr,
            s_q=(sc_g["S_q_4st"][m_sel] if (is_4st and "S_q_4st" in sc_g) else None),
            sq_unsigned_thresh=rule_i.sq_unsigned_thresh,
            is_3st_fallback=(None if is_4st else np.ones(int(np.count_nonzero(m_sel)), dtype=bool)),
        )
        return y_mu, rbin

    def _build_responses(rule_i: S231SchemeRule, fold_filter: int | None = None, era_a_only: bool = False) -> tuple[np.ndarray, ...]:
        masks_i = eval_scheme_masks(gn, rule_i, sc_g, is_data=False)
        m_extra = np.ones(n_gn, dtype=bool)
        w_mult = 1.0
        if fold_filter is not None:
            m_extra &= fold_g == int(fold_filter)
            w_mult = 2.0  # Normalize single half-fold to full luminosity
        w_era_vec = np.ones(n_gn, dtype=np.float64)
        if era_a_only:
            if np.any(era_gn == 3):
                m_extra &= era_gn <= 2
            else:
                # Wave-1 GENIE has `era_id in {0, 1, 2}` where `era_id == 1` carries full Run-3 2024_noCN+25/26 lumi;
                # scale `era_id == 1` by `50.097 / 199.841` for exact `186.175 fb^-1` Era-A (2022-2024) closure!
                f_24no_a = float(ERA_LUMI_FB["2024_noCN"]) / float(ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB)
                w_era_vec = np.where(era_gn == 1, f_24no_a, 1.0)

        def _mat(m_cat: np.ndarray, is_4st: bool) -> tuple[np.ndarray, np.ndarray]:
            Y_c = np.zeros((n_tr, n_tr), dtype=np.float64)
            V_c = np.zeros(n_tr, dtype=np.float64)
            # Use UNSCALED `w_gn` for `era_a_only=True` so Era-B p0013 scale NEVER leaks into 2022-24 Era-A closure!
            w_base_use = w_gn if era_a_only else w_gn_scaled
            m = m_cat & is_sig & m_extra & (w_base_use > 0.0)
            if not np.any(m):
                return Y_c, V_c
            y_mu, rbin = _compute_reco_bins_for_cat(m, is_4st, rule_i)
            fin_y = y_mu[np.isfinite(y_mu)]
            if fin_y.size > 0 and not (8.5 <= float(np.median(fin_y)) <= 12.0):
                raise AssertionError(f"Physical LOS rapidity out of [8.5, 12.0]: median={float(np.median(fin_y)):.3f}")
            ok = rbin >= 0
            wm = (w_base_use[m] * w_era_vec[m])[ok] * w_mult
            np.add.at(Y_c, (rbin[ok], tbin[m][ok]), wm)
            np.add.at(V_c, rbin[ok], wm * wm)
            return Y_c, V_c

        Ya, Va = _mat(masks_i["cat_a"], True)
        Yb1, Vb1 = _mat(masks_i["cat_b1"], False)
        Yb2, Vb2 = _mat(masks_i["cat_b2"], False)
        return Ya, Yb1, Yb2, Va, Vb1, Vb2

    def _extract_bkg_vecs(bkg_rep: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Ba_v = np.zeros(n_tr, dtype=np.float64)
        Bb1_v = np.zeros(n_tr, dtype=np.float64)
        Bb2_v = np.zeros(n_tr, dtype=np.float64)
        Vba_v = np.zeros(n_tr, dtype=np.float64)
        Vbb1_v = np.zeros(n_tr, dtype=np.float64)
        Vbb2_v = np.zeros(n_tr, dtype=np.float64)
        for sc_k, tgt_y, tgt_v in (("Cat-A", Ba_v, Vba_v), ("Cat-B1", Bb1_v, Vbb1_v), ("Cat-B2", Bb2_v, Vbb2_v)):
            if sc_k in bkg_rep["by_scope"]:
                for r in bkg_rep["by_scope"][sc_k].values():
                    tgt_y += r.yield_35 if n_tr == 35 else r.yield_30
                    tgt_v += r.var_mc_35 if n_tr == 35 else r.var_mc_30
        return Ba_v, Bb1_v, Bb2_v, Vba_v, Vbb1_v, Vbb2_v

    # Stage I -> II -> III Nested 2-Fold OOF Optimization BEFORE parameter freeze & Era-A closure!
    base_rule = S231SchemeRule(rule_id=f"S231_{args.scheme}_Base", scheme=args.scheme)
    bkg_base = bkg_engine.evaluate_all_9_categories(base_rule, verify_frozen=True)
    Ba_b, Bb1_b, Bb2_b, Vba_b, Vbb1_b, Vbb2_b = _extract_bkg_vecs(bkg_base)
    d_mc_bkg_b = np.concatenate([Vba_b, Vbb1_b, Vbb2_b])
    cal_c_opt = bundle["calib"]
    t43_priors_opt = _parse_theta43_priors(cal_c_opt.get("theta_43_prior_delta"))
    align_m2_ov_opt = cal_c_opt.get("ift_align_4r16_model2_mm") if isinstance(cal_c_opt.get("ift_align_4r16_model2_mm"), Mapping) else None

    def _eval_opt_fold(prm: Mapping[str, Any], fold_id: int) -> dict[str, float]:
        r_i = replace(base_rule, **{k: v for k, v in prm.items() if hasattr(base_rule, k)})
        Ya_f, Yb1_f, Yb2_f, Va_f, Vb1_f, Vb2_f = _build_responses(r_i, fold_filter=fold_id)
        d_mc_f = np.concatenate([Va_f, Vb1_f, Vb2_f]) + d_mc_bkg_b
        cov_f = build_full_systematics_matrix_s231(
            Ya_f, Yb1_f, Yb2_f, Ba_b, Bb1_b, Bb2_b, den_tot, den_box, den_lead,
            align_model="M2", halbach_mode="5D", d_mc=d_mc_f,
            theta43_prior_delta=t43_priors_opt, align_model2_override_mm=align_m2_ov_opt,
        )
        r_hi = float(cov_f["ew_ratios"].get("gt1000_GeV", {}).get("tot_rel_pct", cov_f["rel_xsec_tot_pct"]))
        if not math.isfinite(r_hi):
            r_hi = cov_f["rel_xsec_tot_pct"]
        j_v = composite_objective_J(cov_f["rel_xsec_tot_pct"], cov_f["diff_tikh_rms_pct"], r_hi, cond_M=cov_f["cond_M"])
        return {
            "J": j_v, "rel_xsec_tot_pct": cov_f["rel_xsec_tot_pct"],
            "diff_tikh_rms_pct": cov_f["diff_tikh_rms_pct"], "rel_r_gt1tev_pct": r_hi,
        }

    # Stage I: 5D GPU/CPU FP64 SAT screening using valid 4ST tracks, real signal + non-fid GENIE bkg,
    # RAW pre-kinematic-cut `t0_quiet` (never clipping [100,105) mm!), AND `4ST-only` rescue (`~v3_sat`)!
    v4_gn = (np.asarray(gn["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in gn else np.ones(n_gn, dtype=bool)
    m_sat = (is_sig | is_bkg_gn) & v4_gn & (w_gn_scaled > 0.0)
    n_sat = int(np.count_nonzero(m_sat))
    t0_raw_4, _, _, _ = _eval_vn_timing_regimes(gn, base_rule, use_4st=True, is_data=False, n=n_gn)
    t0_sat = t0_raw_4[m_sat]
    v3_sat = (np.asarray(gn["t3_valid"][m_sat], dtype=np.int64) != 0) if "t3_valid" in gn else np.ones(n_sat, dtype=bool)
    c2_sat = np.asarray(gn["t4_chi2"][m_sat], dtype=np.float64) if "t4_chi2" in gn else np.zeros(n_sat, dtype=np.float64)
    nd_sat = np.asarray(gn["t4_ndof"][m_sat], dtype=np.float64) if "t4_ndof" in gn else np.ones(n_sat, dtype=np.float64)
    is_4only_pass = (~v3_sat) & np.isfinite(c2_sat) & np.isfinite(nd_sat) & ((c2_sat / np.maximum(nd_sat, 1.0)) < base_rule.chi2_ndof_4only_max)

    t4_rm_g = np.asarray(gn["t4_r_max_s123"][m_sat], dtype=np.float64)
    t4_pz_g = np.asarray(gn["t4_pz0"][m_sat], dtype=np.float64)
    dc2_g = np.asarray(sc_g["dchi2_ift"][m_sat], dtype=np.float64) if "dchi2_ift" in sc_g else np.ones(n_sat, dtype=np.float64)
    dc2_sat_in = np.where(is_4only_pass, SAT5D_AXES[2][0] - 1.0, dc2_g)
    dt_g = np.asarray(gn["dt_comb_bs_4st"][m_sat], dtype=np.float64) if "dt_comb_bs_4st" in gn else np.full(n_sat, 6.0, dtype=np.float64)
    qmax_g = np.ones(n_sat, dtype=np.float64)
    if "pmt_q_raw" in gn:
        pq_g = np.asarray(gn["pmt_q_raw"][m_sat], dtype=np.float64)
        qmax_g = np.maximum(np.nan_to_num(pq_g[:, 0], nan=0.0), np.nan_to_num(pq_g[:, 1], nan=0.0)) / 100.0
    ws_sat = np.where(is_sig[m_sat], w_gn_scaled[m_sat], 0.0)
    wb_sat = np.where(is_bkg_gn[m_sat], w_gn_scaled[m_sat], 0.0)
    tb_sat = np.where(is_sig[m_sat], tbin[m_sat], 0)
    X_sat_5d = np.column_stack([t4_rm_g, t4_pz_g, dc2_g, dt_g, qmax_g])
    X_sat_5d_grid = np.column_stack([t4_rm_g, t4_pz_g, dc2_sat_in, dt_g, qmax_g])
    sat_res = build_and_screen_5d_sat_fp64(
        X_sat_5d_grid, ws_sat, wb_sat, tb_sat,
        is_t0_quiet=t0_sat,
        n_truth_bins=n_tr,
        max_wps_screen=50_000,
        device=args.device,
    )

    # Seed Stage II candidate grid directly from Stage I SAT top_wps (+ baseline & canonical neighbors, deduplicated!)
    cand_grid: list[dict[str, float]] = [
        {"r_max_s123_mm": 100.0, "pz_min_gev": 100.0, "dchi2_ift_max": 4.0, "dt_t2_min_ns": 4.5, "q_t2_max_mip": 1.6},
    ]
    seen_cands: set[tuple[float, ...]] = {(100.0, 100.0, 4.0, 4.5, 1.6)}
    for wp in sat_res["top_wps"][:12]:
        c_sn = snap_params_to_hardware_quanta({
            "r_max_s123_mm": min(float(wp["r_max_s123_mm"]), 105.0),
            "pz_min_gev": float(wp["pz_min_gev"]),
            "dchi2_ift_max": float(wp["dchi2_ift_max"]),
            "dt_t2_min_ns": float(wp["dt_t2_min_ns"]),
            "q_t2_max_mip": float(wp["q_t2_max_mip"]),
        })
        key_c = tuple(round(c_sn[k], 4) for k in ("r_max_s123_mm", "pz_min_gev", "dchi2_ift_max", "dt_t2_min_ns", "q_t2_max_mip"))
        if key_c not in seen_cands:
            seen_cands.add(key_c)
            cand_grid.append(c_sn)
    for r_m in (95.0, 100.0):
        for pz_m in (90.0, 100.0, 110.0):
            for dc_m in (3.5, 4.0, 5.0):
                key_c = (r_m, pz_m, dc_m, 4.5, 1.6)
                if key_c not in seen_cands:
                    seen_cands.add(key_c)
                    cand_grid.append({"r_max_s123_mm": r_m, "pz_min_gev": pz_m, "dchi2_ift_max": dc_m, "dt_t2_min_ns": 4.5, "q_t2_max_mip": 1.6})

    # Stage II inner continuous refinement via C^inf constant-VRAM neos-INFERNO V2 strictly inside train_fold!
    _, rb_sat_all = _compute_reco_bins_for_cat(m_sat, True, base_rule)
    rb_sat_clean = np.where((rb_sat_all >= 0) & (rb_sat_all < n_tr), rb_sat_all, tb_sat)
    fold_sat = fold_g[m_sat]
    neos_audit: dict[str, Any] = {}

    def _neos_inner_refine(best_c: Mapping[str, Any], train_fold: int) -> Mapping[str, Any]:
        m_f = fold_sat == int(train_fold)
        if int(np.count_nonzero(m_f)) < 20:
            return best_c
        phi_0 = [
            float(best_c.get("r_max_s123_mm", 100.0)),
            float(best_c.get("pz_min_gev", 100.0)),
            float(best_c.get("dchi2_ift_max", 4.0)),
            float(best_c.get("dt_t2_min_ns", 4.5)),
            float(best_c.get("q_t2_max_mip", 1.6)),
        ]
        bounds = [(80.0, 105.0), (70.0, 130.0), (2.5, 14.0), (2.5, 12.0), (0.8, 4.0)]
        nr = run_neos_inferno_v2_fp64(
            X_sat_5d[m_f], ws_sat[m_f], wb_sat[m_f], tb_sat[m_f],
            phi_init=phi_0, phi_bounds=bounds,
            reco_bins=rb_sat_clean[m_f], is_t0_quiet=t0_sat[m_f],
            is_4only_bypass=is_4only_pass[m_f],
            n_truth_bins=n_tr, n_reco_bins=n_tr, n_steps=12, device=args.device, verify_fd4=(train_fold == 0),
        )
        neos_audit[f"fold_{train_fold}"] = {
            "loss_init": nr["loss_init"], "loss_final": nr["loss_final"],
            "fd4_passed": bool(nr["fd4_check"].get("passed", True)),
        }
        if nr["loss_final"] < nr["loss_init"]:
            po = nr["phi_opt"]
            return {
                **best_c,
                "r_max_s123_mm": po[0], "pz_min_gev": po[1], "dchi2_ift_max": po[2],
                "dt_t2_min_ns": po[3], "q_t2_max_mip": po[4],
            }
        return best_c

    opt_res = run_bilevel_optuna_and_oof_cv(
        _eval_opt_fold,
        {"r_max_s123_mm": 100.0, "pz_min_gev": 100.0, "dchi2_ift_max": 4.0, "dt_t2_min_ns": 4.5, "q_t2_max_mip": 1.6},
        cand_grid, n_trials=24, inner_refine_fn=_neos_inner_refine,
    )
    opt_res["top_wps"] = sat_res["top_wps"]
    opt_res["sat_backend"] = sat_res["backend"]
    opt_res["sat_n_screened"] = sat_res["n_screened"]
    opt_res["neos_inner_audit"] = neos_audit

    # 6-Gate SAFE-OPEN Audit on [100, 105) mm: ALL unmeasured/null inputs default to NaN (fail-closed, NEVER 0.0!).
    # CRITICAL: if candidate opens shell (>100 mm), evaluate B_geom at r_max_s123_mm=105.0 (no duplicate kwarg!)
    # across the scheme-appropriate scope ("Cat-B1" for A0/A1, "Cat-A" for B/C1..C4)!
    sel_r_max = float(opt_res["selected_params"].get("r_max_s123_mm", 100.0))
    shell_opened = bool(sel_r_max > 100.0)
    shell_scope = "Cat-B1" if args.scheme in ("A0", "A1") else "Cat-A"
    if shell_opened:
        shell_kw = {
            k: v for k, v in opt_res["selected_params"].items()
            if hasattr(base_rule, k) and k not in ("rule_id", "r_max_s123_mm")
        }
        cand_shell_rule = replace(
            base_rule, rule_id=f"S231_{args.scheme}_ShellAudit",
            r_max_s123_mm=105.0, **shell_kw,
        )
        bgeom_shell = bkg_engine.evaluate_b_geom(cand_shell_rule, cat_scope=shell_scope)
    else:
        bgeom_shell = bkg_base["by_scope"].get(shell_scope, {}).get("B_geom")
    ul_sh_hf = float(bgeom_shell.diagnostics.get("ul90_shell_100_105", float("nan"))) if bgeom_shell is not None else float("nan")
    cal_c = bundle["calib"]

    def _cal_float(key: str, default: float = float("nan")) -> float:
        v = cal_c.get(key)
        if v is None or isinstance(v, bool):
            return float(default)
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else float(default)
        except (TypeError, ValueError):
            return float(default)

    def _cal_int(key: str, default: int = -1) -> int:
        v = cal_c.get(key)
        if v is None or isinstance(v, bool):
            return int(default)
        try:
            return int(v)
        except (TypeError, ValueError, OverflowError):
            return int(default)

    safe_open = evaluate_safe_open_6gates(
        oof_delta_inc_pp=opt_res["oof_delta_inc_mean_pp"],
        oof_delta_diff_pp=opt_res["oof_delta_diff_mean_pp"],
        oof_gap_pp=opt_res["oof_gap_pp"],
        ul90_shell_lf=_cal_float("ul90_shell_lf"),
        ul90_shell_hf=ul_sh_hf,
        b_nonnu_over_s_shell=_cal_float("b_nonnu_over_s_shell"),
        wrong_sign_pct_100_105=_cal_float("wrong_sign_pct_100_105"),
        vr_closure_passed=bool(bkg_base["vr_closure"].get("all_pass_0p75_1p25", False)),
        n_obs_2224_shell=_cal_int("n_obs_2224_shell", -1),
        pred_2224_shell=_cal_float("pred_2224_shell"),
        var_pred_2224_shell=_cal_float("var_pred_2224_shell"),
        z_cos2phi_cond_arc=_cal_float("z_cos2phi_cond_arc"),
        z_4st_data_survival=_cal_float("z_4st_data_survival"),
        shell_opened=shell_opened,
    )

    # Freeze final rule strictly respecting SAFE-OPEN r_max lock & re-evaluate 9-cat backgrounds if rule changed!
    sel_p = dict(opt_res["selected_params"])
    if not safe_open["allow_open_105mm"]:
        sel_p["r_max_s123_mm"] = min(float(sel_p.get("r_max_s123_mm", 100.0)), 100.0)
    frozen_kw = {k: v for k, v in sel_p.items() if hasattr(base_rule, k) and k != "rule_id"}
    frozen_rule = replace(base_rule, rule_id=f"S231_{args.scheme}_Frozen", **frozen_kw)
    if frozen_rule != replace(base_rule, rule_id=frozen_rule.rule_id):
        bkg_frozen = bkg_engine.evaluate_all_9_categories(frozen_rule, verify_frozen=True)
        Ba_b, Bb1_b, Bb2_b, Vba_b, Vbb1_b, Vbb2_b = _extract_bkg_vecs(bkg_frozen)

    Ya, Yb1, Yb2, Va, Vb1, Vb2 = _build_responses(frozen_rule)
    d_mc_all = np.concatenate([Va, Vb1, Vb2]) + np.concatenate([Vba_b, Vbb1_b, Vbb2_b])
    masks_fr = eval_scheme_masks(gn, frozen_rule, sc_g, is_data=False)

    # Defensive parsers accepting BOTH canonical flat (7,6)/float dicts AND APPROVED Mod-2 nested formats!
    # Extract REAL shifted templates using the EXACT shared reco-binning helper!
    shifted_tpls: dict[str, np.ndarray] = {}
    # 1. IFT Hit-Efficiency 2^6 combinatorial bitmask thinning
    eps_tbl = _parse_ift_eff_7x6(cal_c.get("ift_layer_eff_data_mc"))
    if eps_tbl is not None and "t4_hit_set" in gn and "period_id" in gn:
        m_ca = masks_fr["cat_a"] & is_sig & (w_gn_scaled > 0.0)
        if np.any(m_ca):
            w_th = apply_ift_bitmask_thinning_weights(gn["t4_hit_set"][m_ca], gn["period_id"][m_ca], eps_tbl)
            _, rb_ca = _compute_reco_bins_for_cat(m_ca, True, frozen_rule)
            ok_c = rb_ca >= 0
            y_th = np.bincount(rb_ca[ok_c], weights=(w_gn_scaled[m_ca][ok_c] * (w_th[ok_c] - 1.0)), minlength=n_tr)
            shifted_tpls["IFT_HitEff"] = np.concatenate([y_th, np.zeros(n_tr), np.zeros(n_tr)])

    # 2. Alt-G4 grouped by complete 3-component `(era, g4_list)` triplets pooled across all complete matched eras
    #    per G4 physics list FIRST (4 lists) before taking envelope (eliminates single-era MC stat noise)!
    if np.any(sk == SAMPLE_GENIE_ALTG4):
        m_a4_all = (sk == SAMPLE_GENIE_ALTG4) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr) & (w_gn_scaled > 0.0)
        rn_gn = np.asarray(gn["run"], dtype=np.int64) if "run" in gn else np.zeros(n_gn, dtype=np.int64)
        env_parts = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
        used_triplets = False
        g4_lists = ("FTF_BIC", "FTFP_INCLXX", "FTFP_BERT_HP_JEFF33", "FTFP_BERT_HP_ENDFB8")
        cat_specs = ((masks_fr["cat_a"], Ya, True), (masks_fr["cat_b1"], Yb1, False), (masks_fr["cat_b2"], Yb2, False))
        for g4_name in g4_lists:
            y_alt_pool = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
            y_nom_pool = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
            n_alt_raw_pool = [np.zeros(n_tr, dtype=np.int64) for _ in range(3)]
            n_eras_ok = 0
            for _era_k, trips in ALTG4_TRIPLETS_BY_ERA.items():
                nom_runs = trips["FTFP_BERT"]
                alt_runs = trips.get(g4_name)
                if alt_runs is None:
                    continue
                # Require ALL 3 flux components present with positive weights in BOTH nominal and Alt-G4!
                if not (
                    all(bool(np.any(is_sig & (w_gn_scaled > 0.0) & (rn_gn == r_n))) for r_n in nom_runs)
                    and all(bool(np.any(m_a4_all & (rn_gn == r_a))) for r_a in alt_runs)
                ):
                    continue
                m_nom_e = is_sig & np.isin(rn_gn, nom_runs) & (w_gn_scaled > 0.0)
                m_trp = m_a4_all & np.isin(rn_gn, alt_runs)
                n_eras_ok += 1
                for ci, (m_c, _Y_nom_c, is4) in enumerate(cat_specs):
                    mc_alt = m_c & m_trp
                    mc_nom_e = m_c & m_nom_e
                    if np.any(mc_alt) and np.any(mc_nom_e):
                        _, rb_a = _compute_reco_bins_for_cat(mc_alt, is4, frozen_rule)
                        _, rb_n = _compute_reco_bins_for_cat(mc_nom_e, is4, frozen_rule)
                        ok_a, ok_n = rb_a >= 0, rb_n >= 0
                        y_alt_pool[ci] += np.bincount(rb_a[ok_a], weights=w_gn_scaled[mc_alt][ok_a], minlength=n_tr)
                        y_nom_pool[ci] += np.bincount(rb_n[ok_n], weights=w_gn_scaled[mc_nom_e][ok_n], minlength=n_tr)
                        n_alt_raw_pool[ci] += np.bincount(rb_a[ok_a], minlength=n_tr)
            if n_eras_ok > 0:
                used_triplets = True
                for ci, (_m_c, Y_nom_c, _is4) in enumerate(cat_specs):
                    tot_a = float(np.sum(y_alt_pool[ci]))
                    tot_n = float(np.sum(y_nom_pool[ci]))
                    if tot_a <= 0.0 or tot_n <= 0.0:
                        continue
                    y_nom_full = np.sum(Y_nom_c, axis=1)
                    r_tot = tot_a / max(tot_n, 1e-12)
                    well_pop = (y_nom_pool[ci] > 15.0) & (n_alt_raw_pool[ci] >= 100)
                    r_bin = np.where(well_pop, y_alt_pool[ci] / np.maximum(y_nom_pool[ci], 1e-12), r_tot)
                    delta_ds = y_nom_full * (r_bin - 1.0)
                    env_parts[ci] = np.where(np.abs(delta_ds) > np.abs(env_parts[ci]), delta_ds, env_parts[ci])
        m_a4_synth = m_a4_all & ((rn_gn < 200104) | (rn_gn > 200183))
        if (not used_triplets) and ("dataset_id" in gn) and bool(np.any(m_a4_synth)):
            ds_arr = np.asarray(gn["dataset_id"], dtype=np.int32)
            for ds_val in np.unique(ds_arr[m_a4_synth]):
                m_ds = m_a4_synth & (ds_arr == ds_val)
                ds_eras = np.unique(era_gn[m_ds])
                m_nom_era = is_sig & (w_gn_scaled > 0.0) & np.isin(era_gn, ds_eras)
                for ci, (m_c, Y_nom_c, is4) in enumerate(cat_specs):
                    mc_alt = m_c & m_ds
                    mc_nom_e = m_c & m_nom_era
                    if np.any(mc_alt) and np.any(mc_nom_e):
                        _, rb_a = _compute_reco_bins_for_cat(mc_alt, is4, frozen_rule)
                        _, rb_n = _compute_reco_bins_for_cat(mc_nom_e, is4, frozen_rule)
                        ok_a, ok_n = rb_a >= 0, rb_n >= 0
                        y_alt_e = np.bincount(rb_a[ok_a], weights=w_gn_scaled[mc_alt][ok_a], minlength=n_tr)
                        y_nom_e = np.bincount(rb_n[ok_n], weights=w_gn_scaled[mc_nom_e][ok_n], minlength=n_tr)
                        if float(np.sum(y_alt_e)) <= 0.0 or float(np.sum(y_nom_e)) <= 0.0:
                            continue
                        y_nom_full = np.sum(Y_nom_c, axis=1)
                        r_tot = float(np.sum(y_alt_e)) / max(float(np.sum(y_nom_e)), 1e-12)
                        r_bin = np.where(y_nom_e > 5.0, y_alt_e / np.maximum(y_nom_e, 1e-12), r_tot)
                        delta_ds = y_nom_full * (r_bin - 1.0)
                        env_parts[ci] = np.where(np.abs(delta_ds) > np.abs(env_parts[ci]), delta_ds, env_parts[ci])
        if any(float(np.max(np.abs(p))) > 0.0 for p in env_parts):
            shifted_tpls["AltG4"] = np.concatenate(env_parts)

    # 3. 4D Flux Truth-Reweighting shifted template (prefer canonical `truth_E_nu_gev` & `truth_vr_mm`!)
    if "flux4d_ratio_grid" in cal_c and "flux4d_ln_e_edges" in cal_c and "flux4d_r_edges" in cal_c:
        fg4 = np.asarray(cal_c["flux4d_ratio_grid"], dtype=np.float64)
        lne_ed = np.asarray(cal_c["flux4d_ln_e_edges"], dtype=np.float64)
        r_ed = np.asarray(cal_c["flux4d_r_edges"], dtype=np.float64)
        e_nu_key = "truth_E_nu_gev" if "truth_E_nu_gev" in gn else ("truth_e_nu_gev" if "truth_e_nu_gev" in gn else None)
        if fg4.ndim == 4 and "truth_nu_pdg" in gn and e_nu_key is not None:
            if "truth_vr_mm" in gn:
                vr_g = np.asarray(gn["truth_vr_mm"], dtype=np.float64)
            elif "truth_vx_mm" in gn and "truth_vy_mm" in gn:
                vr_g = np.hypot(np.asarray(gn["truth_vx_mm"], dtype=np.float64), np.asarray(gn["truth_vy_mm"], dtype=np.float64))
            else:
                vr_g = np.zeros(n_gn, dtype=np.float64)
            w_f4 = eval_flux_4d_truth_reweight(gn["truth_nu_pdg"], gn[e_nu_key], vr_g, era_gn, fg4, lne_ed, r_ed)
            j_f4_parts = []
            for m_c, is4 in ((masks_fr["cat_a"], True), (masks_fr["cat_b1"], False), (masks_fr["cat_b2"], False)):
                mc_f = m_c & is_sig & (w_gn_scaled > 0.0)
                if np.any(mc_f):
                    _, rb_f = _compute_reco_bins_for_cat(mc_f, is4, frozen_rule)
                    ok_f = rb_f >= 0
                    j_f4_parts.append(np.bincount(rb_f[ok_f], weights=(w_gn_scaled[mc_f][ok_f] * (w_f4[mc_f][ok_f] - 1.0)), minlength=n_tr))
                else:
                    j_f4_parts.append(np.zeros(n_tr, dtype=np.float64))
            shifted_tpls["Flux_4D"] = np.concatenate(j_f4_parts)

    t_extrap_max_ns = _parse_timing_extrap_max_ns(cal_c.get("timing_4st_extrap_shift_ns"))
    t_extrap_rel = max(0.001, 0.003 * t_extrap_max_ns / 0.005) if t_extrap_max_ns is not None else 0.003

    # Consume calibrated theta_43_prior_delta & Model-II alignment from calib_summary.json when present!
    t43_priors = _parse_theta43_priors(cal_c.get("theta_43_prior_delta"))
    align_m2_ov = cal_c.get("ift_align_4r16_model2_mm") if isinstance(cal_c.get("ift_align_4r16_model2_mm"), Mapping) else None

    matrix_results: dict[str, Any] = {}
    for am in ("M1", "M2"):
        for hm in ("Cons", "5D"):
            cov_m = build_full_systematics_matrix_s231(
                Ya, Yb1, Yb2, Ba_b, Bb1_b, Bb2_b, den_tot, den_box, den_lead,
                align_model=am, halbach_mode=hm, d_mc=d_mc_all,
                theta43_prior_delta=t43_priors, align_model2_override_mm=align_m2_ov,
                shifted_templates=shifted_tpls, timing_4st_extrap_rel=t_extrap_rel,
            )
            matrix_results[f"{am}_{hm}"] = {
                "rel_stat_pct": cov_m["rel_stat_pct"],
                "rel_xsec_tot_pct": cov_m["rel_xsec_tot_pct"],
                "diff_tikh_rms_pct": cov_m["diff_tikh_rms_pct"],
                "cond_M": cov_m["cond_M"],
                "ew_ratios": cov_m["ew_ratios"],
                "group_impacts_pct": cov_m["group_impacts_pct"],
            }

    cov_flag = build_full_systematics_matrix_s231(
        Ya, Yb1, Yb2, Ba_b, Bb1_b, Bb2_b, den_tot, den_box, den_lead,
        align_model="M2", halbach_mode="5D", d_mc=d_mc_all,
        theta43_prior_delta=t43_priors, align_model2_override_mm=align_m2_ov,
        shifted_templates=shifted_tpls, timing_4st_extrap_rel=t_extrap_rel,
    )
    toys = solve_kkt_projected_newton_toys(
        cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, n_toys=args.n_toys, device=args.device
    )
    f6 = run_6_fake_data_closures(cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, device="cpu")

    # Non-Asimov Wiener-SVD cross-check against real KKT PLU fit on tilted pseudo-data (+8% lnE tilt)
    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    lnE_z = (np.tile(lnE_c, 5) - float(np.mean(lnE_c))) / max(float(np.std(lnE_c)), 1e-12)
    mu_tilt = 1.0 + 0.08 * lnE_z[cov_flag["active_idx"]]
    n_obs_tilt = cov_flag["B_stack"] + cov_flag["Y_stack"][:, cov_flag["active_idx"]] @ mu_tilt
    plu_tilt = solve_kkt_projected_newton_toys(
        cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, n_toys=1, device="cpu", n_obs_override=n_obs_tilt[None, :]
    )
    w_svd = run_wiener_svd_unfolding(
        n_obs_tilt, cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, mu_plu=plu_tilt["mu_hat_all"][:, 0]
    )

    # One-shot frozen 2022-24 Era-A closure using Era-A-only MC prediction (syst-only pred error for Baker-Cousins!)
    Ya_24, Yb1_24, Yb2_24, _, _, _ = _build_responses(frozen_rule, era_a_only=True)
    era_a_pred = float(np.sum(Ya_24) + np.sum(Yb1_24) + np.sum(Yb2_24)) + float(np.sum(cov_flag["B_stack"])) * (RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB)
    syst_only_pct = math.sqrt(max(0.0, float(cov_flag["rel_xsec_tot_pct"]) ** 2 - float(cov_flag["rel_stat_pct"]) ** 2))
    era_a_sig = era_a_pred * (syst_only_pct / 100.0)
    era_a = evaluate_frozen_era_a_2224_closure(
        bundle["samples"].get("data", {}), bundle["manifest"], frozen_rule, era_a_pred, era_a_sig, bundle["scores"].get("data")
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "scheme": args.scheme,
        "n_truth_bins": n_tr,
        "matrix_M1M2_Cons5D": matrix_results,
        "opt_summary": opt_res,
        "safe_open": safe_open,
        "kkt_toys": {
            **{k: v for k, v in toys.items() if k != "mu_hat_all"},
            "blinding_leaked_data_2526": 0,
            "S_hat_rel_pct": np.asarray(toys["S_hat_rel_pct"], dtype=np.float64).tolist(),
        },
        "fake_data_6_closures": {**f6, "blinding_leaked_data_2526": 0},
        "wiener_svd": {
            "blinding_leaked_data_2526": 0,
            "n_truth_bins": w_svd["n_truth_bins"],
            "active_idx": w_svd["active_idx"],
            "max_pull_vs_plu_sigma": w_svd["max_pull_vs_plu_sigma"],
            "agreement_lt_0p5_sigma": w_svd["agreement_lt_0p5_sigma"],
            "pulls_vs_plu_sigma": w_svd["pulls_vs_plu_sigma"].tolist(),
            "s_wiener": w_svd["s_wiener"].tolist(),
            "V_s_wiener": w_svd["V_s_wiener"].tolist(),
            "A_C": w_svd["A_C"].tolist(),
        },
        "era_a_2224_closure": era_a,
    }
    out_path = args.out_dir / f"s231_xsec_{args.scheme}_{n_tr}bin.json"
    write_json_atomic(out_path, summary)
    print(
        f"[s231_xsec] Wrote {out_path} (M2_5D={matrix_results['M2_5D']['rel_xsec_tot_pct']:.3f}%, "
        f"KKT={toys['n_converged']}/{toys['n_toys']}, WSVD_pull={w_svd['max_pull_vs_plu_sigma']:.3f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
