#!/usr/bin/env python3
"""
s235_xsec_reintegration.py — Stage 235 Track 4 Cross-Section Re-Integration
Integrating ALL THREE Stage 235 Pillar-4 Cures (arch_plan_stage235.md §§2, 3.3, 3.4):

  - Cure 1 (Cat-A2 Silver Closure):
      * Replaces momentum-cliff `f_info >= 0.50` with geometry-normalized
        `rho_info >= 0.78 & p_q_cert >= 0.95` (`partition_cat_a_gold_silver_s235`),
        plus counterfactual `f_info_m27_equiv` diagnostic cross-check.
      * Injects exact zero-sum `Theta_A1A2_Migration` (`[-dy, +dy, 0, 0]`,
        `|sum| / sum|.| < 1e-14` pre- and post-pruning), calibrated blind on
        `CR_Prompt` (Data W1 vs FLUKA, `0` SR).
      * Fixes `pred_by_cat["Cat-A2"]` closure uncertainty to include
        `hypot(p_a2_24 * hypot(syst_rel, t43_eff), p_a1_24 * sigma_mig_A1A2)`.
      * Evaluates BOTH unified `Cat-A` (`M9-Hybrid`) and split `Cat-A1/A2` (`M10-Opt`).

  - Cure 2 (Conservation-Preserving Empirical-Bayes AltG4 + 4-List SVD):
      * Exact `r_tot^EB * Delta_p_c^EB` James-Stein factorization across all 4
        Geant4 physics lists (`FTF_BIC`, `FTFP_INCLXX`, `JEFF33`, `ENDFB8`) with a
        SINGLE scalar shrinkage weight `w_{p,i,g}` per `(i, g)` guaranteeing exact
        zero-sum category migration (`max|sum_c Delta_p_c^EB| < 1e-15`).
      * Thin 4-list SVD `Sigma_G4 = (1/K) sum_g delta_g delta_g^T` entering
        orthogonal `AltG4_SVD_0..3` nuisances under group `"Geant4"`, PLUS worst
        coherent list diagnostic AND built-in 500-toy pure-Poisson null test
        (`median_null_bias_pct < 0.10%` vs Stage 233 legacy `1.06%`).

  - Cure 3 (Station-Rigid `CleanAlign_S235` + Hardened `s235_kkt_solver.py`):
      * Consumes station-rigid `CleanAlign_S235` `e0..e5` templates (folding
        `sigma_YETS = 0.75 mm` into `cov(2,2)` when Gate P1 selects Scheme B),
        enforces fail-closed `max|J_n / max(nu_0, 1.0)| < 1.0`, and runs
        `solve_kkt_projected_newton_toys_s235` (`1000/1000` KKT convergence) across
        ALL 6 schemes (`R0, 92edaf0d-Bi, S232-Opt, M8-Math, M9-Hybrid, M10-Opt`)
        in BOTH `35-bin` and `30-bin` (`M2_5D` & `M1_Cons`) plus `6/6` fake-data
        closures and Wiener-SVD `A_C`.

Strict Stage 235 Invariants:
  - All 8 single-thread CPU env vars pinned to `"1"` BEFORE `numpy`/`scipy`.
  - Fail-closed `NoRedQBlindingGuard-v3.2` (`blinding_leaked_data_2526 == 0`,
    `data_2526_sr_rows == 0`, `0` Era-A SR in `rho_info`/`sigma_mig_A1A2` tuning).
  - Atomic `.s235.tmp` -> `os.replace` writes with `allow_nan=False`.
  - `try ... finally: _release_gpu_pools()` around GPU execution.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numerical libraries
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s235_cache/cupy_cache")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_unified_43st_bkg_engine import (
    ALTG4_TRIPLETS_BY_ERA,
    CAT_A_4ST_CLEAN,
    DEAD_VN_HV_RUNS,
    DEFAULT_CALIB_JSON,
    DEFAULT_SOA_DIR,
    EXCLUDED_RUN_8248,
    FLAG_BAD_BCID_3564,
    FLAG_DEAD_VN_HV,
    FLAG_IS_COLL,
    FLAG_IS_MC,
    FLAG_IS_W1_PROMPT2H,
    GENIE_FID_SIG,
    HALBACH_5D_REL_UNC,
    HALBACH_CONS_REL_UNC,
    MAX_UNBLINDED_RUN_2224,
    P0013_ERA_B_REL_UNC,
    P0013_ERA_B_SCALE,
    PB_DEDX_GEV,
    RUN25_26_TOTAL_FB,
    RUN3_TOTAL_LUMI_FB,
    SAMPLE_GENIE_ALTG4,
    SAMPLE_GENIE_HS100,
    SAMPLE_GENIE_NOM,
    S231SchemeRule,
    _col_or,
    _configure_strict_fp64_torch,
    _release_gpu_pools,
    aggregate_truth_denoms_json,
    baker_cousins_pull,
    compute_los_rapidity_and_bins,
    eval_scheme_masks,
    load_s231_soa_and_scores,
    load_staged_field_grid_3d,
    sanitize_json,
)
from s231_multi_axis_opt_and_xsec import (
    LOG_E_CENTERS_6,
    LOG_E_CENTERS_7,
    _parse_ift_eff_7x6,
    _parse_theta43_priors,
    _parse_timing_extrap_max_ns,
    apply_ift_bitmask_thinning_weights,
    assert_zero_ghost_bins,
    build_full_systematics_matrix_s231,
    build_multicat_woodbury_covariance_s231,
    build_theta43_conservation_nuisances,
    eval_flux_4d_truth_reweight,
    run_wiener_svd_unfolding,
)
from s232_xsec_reintegration import (
    CALONU_NH_RUN_ID,
    SKIPPED_CORRUPT_ERA_A_RUNS,
    _filter_overlay_by_row_mask,
)
from s233_xsec_reintegration import (
    BLINDING_GUARD_VERSION_S233,
    DEFAULT_S233_SAMPLE_COVERAGE_POLICY,
    ERA_A_RUN_SLICES_S233,
    ERA_A_SUBERA_LUMI_FB_EXACT,
    ERA_A_TOTAL_LUMI_FB_EXACT,
    M10_GOLD_F_INFO_MIN,
    M10_GOLD_P_GSF_MIN,
    SCHEMA_VERSION_S233,
    NoRedQBlindingGuardV32,
    S233Unified43STBkgEngine,
    _adapt_template_to_cat_a1_a2,
    _assert_zero_int_strict_s233,
    _compute_expected_active_mask_s233,
    _is_prob_tracking_scheme_s233,
    _serialize_bkg_report_s233,
    assert_gate_a2_noredq_s233,
    canonicalize_s233_scheme_tag,
    compute_calo_over_p_mask_s233,
    compute_gsf_charge_and_significance_s233,
    evaluate_2526_cr_alignment_closure_s233,
    evaluate_calo_over_p_hadron_study_s233,
    load_s233_overlay_npz,
    load_s233_syst_templates_npz,
    splice_s233_into_s231_soa,
)
from s235_kkt_solver import solve_kkt_projected_newton_toys_s235


# ---------------------------------------------------------------------------
# 1. Stage 235 Constants & Atomic Writers
# ---------------------------------------------------------------------------
STAGE_VERSION_S235 = "Stage235"
SCHEMA_VERSION_S235 = SCHEMA_VERSION_S233
BLINDING_GUARD_VERSION_S235 = BLINDING_GUARD_VERSION_S233
DEFAULT_S235_OUT_DIR = REPO_DIR / "workbook" / "stage235_study" / "xsec"

RHO_INFO_GOLD_MIN_S235: float = 0.78
DEFAULT_SIGMA_MIG_A1A2_S235: float = 0.015
ALTG4_PHYSICS_LISTS: tuple[str, ...] = (
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
)
S235_SIX_SCHEMES: tuple[str, ...] = (
    "R0",
    "92edaf0d-Bi",
    "S232-Opt",
    "M8-Math",
    "M9-Hybrid",
    "M10-Opt",
)
S235_NEW_SCORE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("z_st0_actual_mm", ("z_st0_actual_mm", "zSt0ActualMm")),
    ("f_info_ideal", ("f_info_ideal", "fInfoIdeal")),
    ("rho_info", ("rho_info", "rhoInfo")),
    ("f_info_m27_equiv", ("f_info_m27_equiv", "fInfoM27Equiv")),
    ("sigma_kappa_ideal", ("sigma_kappa_ideal", "sigmaKappaIdeal")),
)


def write_json_atomic_s235(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict Stage 235 JSON (`.s235.tmp` -> `os.replace`, `allow_nan=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s235.tmp")
    tmp.write_text(
        json.dumps(sanitize_json(dict(payload)), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def write_tsv_atomic_s235(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s235.tmp")

    def _clean(x: Any) -> str:
        return str(x).replace("\t", " ").replace("\r", " ").replace("\n", " ")

    lines = ["\t".join(_clean(h) for h in header)]
    for r in rows:
        lines.append("\t".join(_clean(x) for x in r))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def splice_s235_into_s231_soa(
    s231_soa: Mapping[str, np.ndarray],
    s235_overlay: Mapping[str, np.ndarray] | None,
    scheme_tag: str = "M10-Opt",
    *,
    s231_scores: Mapping[str, np.ndarray] | None = None,
    is_data: bool = False,
    cat_id_encoding: str = "s232_0_3",
    expected_active_mask: np.ndarray | None = None,
    verify_immutability: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Stage 235 drop-in `uid64` splice extending `splice_s233_into_s231_soa` to also
    splice the 5 new Stage 235 C++ branches (`z_st0_actual_mm`, `f_info_ideal`,
    `rho_info`, `f_info_m27_equiv`, `sigma_kappa_ideal`) cleanly into `spliced_scores`.
    """
    sp_soa, sp_sc, aud = splice_s233_into_s231_soa(
        s231_soa,
        s235_overlay,
        scheme_tag=scheme_tag,
        s231_scores=s231_scores,
        is_data=is_data,
        cat_id_encoding=cat_id_encoding,
        expected_active_mask=expected_active_mask,
        verify_immutability=verify_immutability,
    )
    canon_tag = canonicalize_s233_scheme_tag(scheme_tag)
    if canon_tag == "R0" or s235_overlay is None or "uid64" not in s231_soa or "uid64" not in s235_overlay:
        return sp_soa, sp_sc, aud

    is_prob = _is_prob_tracking_scheme_s233(canon_tag)
    if not is_prob:
        return sp_soa, sp_sc, aud

    uid_base = np.asarray(s231_soa["uid64"], dtype=np.uint64)
    uid_ov = np.asarray(s235_overlay["uid64"], dtype=np.uint64)
    n_s231 = int(uid_base.size)
    n_ov = int(uid_ov.size)
    order_base = np.argsort(uid_base, kind="mergesort")
    pos = np.searchsorted(uid_base[order_base], uid_ov)
    dst_idx = order_base[pos]

    # Mirror splice_s233_into_s231_soa's `keep_s231_2526_cr` exclusion mask BEFORE writing S235 scores
    # so preserved 4ST-only 2025-2026 CR rows are never partially clobbered!
    is_multi_scheme_splice = any("__" in str(k) for k in s235_overlay.keys())
    raw_daf_fb: tuple[str, ...] = () if is_multi_scheme_splice else ("daf_valid", "t4_daf_valid")
    if canon_tag == "M10-Opt":
        valid_cands = ("m9_valid", "t4_m9_valid", "m8_valid", "t4_m8_valid") + raw_daf_fb + ("t4_valid",)
        sc_prefixes: tuple[str, ...] = ("M10-Opt", "M10_Opt", "M9-Hybrid", "M9_Hybrid", "S233_M9_Hybrid")
    elif canon_tag == "M9-Hybrid":
        valid_cands = ("m9_valid", "t4_m9_valid") + raw_daf_fb + ("t4_valid",)
        sc_prefixes = ("M9-Hybrid", "M9_Hybrid", "S233_M9_Hybrid")
    elif canon_tag == "M8-Math":
        valid_cands = ("m8_valid", "t4_m8_valid") + raw_daf_fb + ("t4_valid",)
        sc_prefixes = ("M8-Math", "M8_Math", "S233_M8_Math")
    elif canon_tag == "S232-Opt":
        valid_cands = ("daf_valid", "t4_daf_valid", "t4_valid")
        sc_prefixes = ("S232-Opt", "S232_Opt")
    else:
        valid_cands = ("t4_valid",)
        sc_prefixes = (canon_tag, canon_tag.replace("-", "_"))

    upd_mask = np.ones(n_ov, dtype=bool)
    valid_src_key = next((k for k in valid_cands if k in s235_overlay), None)
    if (
        is_data
        and (valid_src_key is not None)
        and all(k in s231_soa for k in ("run", "t4_valid", "t3_valid", "orig_valid"))
    ):
        rn_d = np.asarray(s231_soa["run"][dst_idx], dtype=np.int64)
        is_real_d = (
            (np.asarray(s231_soa["is_mc"][dst_idx], dtype=np.int64) == 0)
            if "is_mc" in s231_soa
            else np.ones(n_ov, dtype=bool)
        )
        st_d = (
            np.asarray(s231_soa["stream_tag"][dst_idx], dtype=np.int64)
            if "stream_tag" in s231_soa
            else np.zeros(n_ov, dtype=np.int64)
        )
        v4_old_d = np.asarray(s231_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        v3_old_d = np.asarray(s231_soa["t3_valid"][dst_idx], dtype=np.int64) != 0
        vo_old_d = np.asarray(s231_soa["orig_valid"][dst_idx], dtype=np.int64) != 0
        v4_new_d = np.asarray(s235_overlay[valid_src_key], dtype=np.int64) != 0
        keep_s231_2526_cr = (
            is_real_d
            & (rn_d > MAX_UNBLINDED_RUN_2224)
            & np.isin(st_d, (2, 3))
            & (~v3_old_d)
            & (~vo_old_d)
            & v4_old_d
            & (~v4_new_d)
        )
        upd_mask = ~keep_s231_2526_cr

    dst_idx_upd = dst_idx[upd_mask]
    added_s235: list[str] = []
    for canon_k, aliases in S235_NEW_SCORE_ALIASES:
        ov_k = None
        for al in aliases:
            for sp in sc_prefixes:
                if f"{sp}__{al}" in s235_overlay:
                    ov_k = f"{sp}__{al}"
                    break
            if ov_k is not None:
                break
        if ov_k is None:
            for al in aliases:
                if al in s235_overlay:
                    ov_k = al
                    break
        if ov_k is None:
            continue
        ov_arr = np.asarray(s235_overlay[ov_k], dtype=np.float64)
        if ov_arr.ndim != 1 or ov_arr.shape[0] != n_ov:
            continue
        out_arr = (
            np.array(sp_sc[canon_k], dtype=np.float64, copy=True)
            if canon_k in sp_sc
            else np.full(n_s231, np.nan, dtype=np.float64)
        )
        out_arr[dst_idx_upd] = ov_arr[upd_mask]
        out_arr.setflags(write=False)
        sp_sc[canon_k] = out_arr
        added_s235.append(canon_k)

    # Derive `rho_info` automatically if `f_info` and `f_info_ideal` are present
    if ("rho_info" not in sp_sc) and ("f_info" in sp_sc) and ("f_info_ideal" in sp_sc):
        fi = np.asarray(sp_sc["f_info"], dtype=np.float64)
        fid = np.asarray(sp_sc["f_info_ideal"], dtype=np.float64)
        rho = np.where(np.isfinite(fi) & np.isfinite(fid) & (fid > 1.0e-6), fi / np.maximum(fid, 1.0e-6), np.nan)
        rho.setflags(write=False)
        sp_sc["rho_info"] = rho
        added_s235.append("rho_info(derived)")

    aud["s235_added_scores"] = added_s235
    return sp_soa, sp_sc, aud


# ---------------------------------------------------------------------------
# 2. Cure 1: `rho_info` Gold/Silver Partition, Counterfactual `f_info_m27_equiv`,
#    Blind CR_Prompt Calibration & Exact Zero-Sum `Theta_A1A2_Migration`
# ---------------------------------------------------------------------------

def partition_cat_a_gold_silver_s235(
    soa: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray] | None,
    cat_a_mask: np.ndarray,
    *,
    rho_gold_min: float = RHO_INFO_GOLD_MIN_S235,
    p_gsf_gold_min: float = M10_GOLD_P_GSF_MIN,
    f_info_m27_diag_min: float = M10_GOLD_F_INFO_MIN,
) -> dict[str, Any]:
    """
    Stage 235 Cure 1 `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)` partition:
      - Primary cut: `Cat-A & (rho_info >= rho_gold_min) & (p_q_cert >= p_gsf_gold_min)`
        (default `rho_gold_min = 0.78`, `p_gsf_gold_min = 0.95`).
      - Also computes counterfactual `f_info_m27_equiv >= 0.50 & p_q_cert >= 0.95`
        diagnostic cross-check whenever `f_info_m27_equiv` is available!
      - Guarantees exact conservation: `Cat-A1 | Cat-A2 == Cat-A` & `Cat-A1 & Cat-A2 == False`.
    """
    ca = np.asarray(cat_a_mask, dtype=bool)
    n = int(ca.shape[0])
    sc = scores or {}

    if "rho_info" in sc:
        rho_arr = np.asarray(sc["rho_info"], dtype=np.float64)
        qual_ok = np.isfinite(rho_arr) & (rho_arr >= float(rho_gold_min))
        part_mode = "rho_info"
    elif ("f_info" in sc) and ("f_info_ideal" in sc):
        fi = np.asarray(sc["f_info"], dtype=np.float64)
        fid = np.asarray(sc["f_info_ideal"], dtype=np.float64)
        rho_arr = np.where(np.isfinite(fi) & np.isfinite(fid) & (fid > 1.0e-6), fi / np.maximum(fid, 1.0e-6), np.nan)
        qual_ok = np.isfinite(rho_arr) & (rho_arr >= float(rho_gold_min))
        part_mode = "rho_info_derived"
    elif "f_info" in sc:
        fi = np.asarray(sc["f_info"], dtype=np.float64)
        rho_arr = np.full(n, np.nan, dtype=np.float64)
        qual_ok = np.isfinite(fi) & (fi >= float(f_info_m27_diag_min))
        part_mode = "legacy_f_info_fallback"
    else:
        nh0 = (
            np.asarray(soa["t4_n_hits_st0"], dtype=np.int64)
            if "t4_n_hits_st0" in soa
            else np.full(n, 6, dtype=np.int64)
        )
        rho_arr = np.full(n, np.nan, dtype=np.float64)
        qual_ok = nh0 >= 5
        part_mode = "nhits_fallback"

    p_q_cert_all = np.full(n, np.nan, dtype=np.float64)
    if bool(np.any(ca)):
        _, p_cert_ca, _ = compute_gsf_charge_and_significance_s233(soa, sc, ca)
        p_q_cert_all[ca] = p_cert_ca

    p4_all = np.asarray(soa["t4_p0"], dtype=np.float64) if "t4_p0" in soa else np.full(n, np.nan)
    q_cert_ok = np.where(
        np.isfinite(p_q_cert_all),
        p_q_cert_all >= float(p_gsf_gold_min),
        np.isfinite(p4_all) & (p4_all > 0.0) & (p4_all < 500.0),
    )

    cat_a1 = ca & qual_ok & q_cert_ok
    cat_a2 = ca & (~cat_a1)
    assert not bool(np.any(cat_a1 & cat_a2)), "Cat-A1 and Cat-A2 MUST be strictly disjoint!"
    assert np.array_equal(cat_a1 | cat_a2, ca), "Cat-A1 | Cat-A2 MUST equal Cat-A exactly!"

    n_a = int(np.count_nonzero(ca))
    n_a1 = int(np.count_nonzero(cat_a1))
    n_a2 = int(np.count_nonzero(cat_a2))

    # Counterfactual f_info_m27_equiv diagnostic cross-check
    m27_diag: dict[str, Any] = {"available": False}
    if "f_info_m27_equiv" in sc:
        fi_m27 = np.asarray(sc["f_info_m27_equiv"], dtype=np.float64)
        a1_m27 = ca & np.isfinite(fi_m27) & (fi_m27 >= float(f_info_m27_diag_min)) & q_cert_ok
        a2_m27 = ca & (~a1_m27)
        n_a1_m27 = int(np.count_nonzero(a1_m27))
        n_a2_m27 = int(np.count_nonzero(a2_m27))
        m27_diag = {
            "available": True,
            "f_info_m27_min": float(f_info_m27_diag_min),
            "n_cat_a1_m27_equiv": n_a1_m27,
            "n_cat_a2_m27_equiv": n_a2_m27,
            "gold_fraction_m27_equiv": (float(n_a1_m27) / float(n_a)) if n_a > 0 else float("nan"),
            "silver_fraction_m27_equiv": (float(n_a2_m27) / float(n_a)) if n_a > 0 else float("nan"),
            "agreement_with_rho_info_pct": (
                100.0 * float(np.count_nonzero((cat_a1 == a1_m27) & ca)) / float(n_a)
                if n_a > 0
                else float("nan")
            ),
        }

    return {
        "cat_a1": cat_a1,
        "cat_a2": cat_a2,
        "rho_info": rho_arr,
        "p_q_cert": p_q_cert_all,
        "partition_mode": part_mode,
        "n_cat_a": n_a,
        "n_cat_a1_gold": n_a1,
        "n_cat_a2_silver": n_a2,
        "gold_fraction": (float(n_a1) / float(n_a)) if n_a > 0 else float("nan"),
        "silver_fraction": (float(n_a2) / float(n_a)) if n_a > 0 else float("nan"),
        "rho_gold_min": float(rho_gold_min),
        "p_gsf_gold_min": float(p_gsf_gold_min),
        "counterfactual_m27_equiv_diag": m27_diag,
    }


def calibrate_cr_prompt_a1a2_migration_s235(
    data_sample: Mapping[str, np.ndarray],
    data_scores: Mapping[str, np.ndarray] | None,
    fluka_sample: Mapping[str, np.ndarray],
    fluka_scores: Mapping[str, np.ndarray] | None,
    manifest: Mapping[str, Any],
    *,
    rule: S231SchemeRule | None = None,
    use_mod2_views: bool = False,
    rho_gold_min: float = RHO_INFO_GOLD_MIN_S235,
    p_gsf_gold_min: float = M10_GOLD_P_GSF_MIN,
    min_floor: float = 0.005,
    default_fallback: float = DEFAULT_SIGMA_MIG_A1A2_S235,
) -> dict[str, Any]:
    """
    100% blind `CR_Prompt` (Era-A Pb Data W1 `run <= 17230`, `stream_tag in {2,3}`, ZERO
    Era-A SR, ZERO 25-26 SR, ZERO 25-26 W+C mixing!) vs 10-bin momentum-reweighted `FLUKA`
    MC calibration of the `Cat-A1 <-> Cat-A2` migration prior `sigma_mig_A1A2`, restricted
    strictly to Cat-A-passing W1 tracks (eliminating Cat-B1 contamination).
    """
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label="s235_cr_prompt_a1a2_calib",
        allow_inert_s231_storage=True,
    )

    def _select_cr_cat_a_mask(
        samp: Mapping[str, np.ndarray],
        sc: Mapping[str, np.ndarray] | None,
        is_d: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not samp or len(samp.get("t4_p0", ())) == 0:
            z_b = np.zeros(0, dtype=bool)
            z_f = np.zeros(0, dtype=np.float64)
            return z_b, z_f, z_f
        n = int(len(samp["t4_p0"]))
        fl = np.asarray(samp["flags_s231"], dtype=np.uint32) if "flags_s231" in samp else np.zeros(n, dtype=np.uint32)
        rn = np.asarray(samp["run"], dtype=np.int64) if "run" in samp else np.zeros(n, dtype=np.int64)
        v4 = (np.asarray(samp["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in samp else np.ones(n, dtype=bool)
        p4 = np.asarray(samp["t4_p0"], dtype=np.float64)
        p_rw = np.asarray(samp["t3_p0"], dtype=np.float64) if "t3_p0" in samp else p4
        p_rw = np.where(np.isfinite(p_rw) & (p_rw > 0.0), p_rw, p4)
        w = np.where(
            np.isfinite(samp.get("sample_weight", np.ones(n))),
            np.asarray(samp.get("sample_weight", np.ones(n)), dtype=np.float64),
            0.0,
        )
        valid_bcid = NoRedQBlindingGuardV32.filter_valid_bcid_mask(samp, n) if is_d else ((fl & np.uint32(FLAG_BAD_BCID_3564)) == 0)
        dead_vn = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | (np.isin(rn, DEAD_VN_HV_RUNS) if is_d else np.zeros(n, dtype=bool))
        rm = np.asarray(samp["t4_r_max_s123"], dtype=np.float64) if "t4_r_max_s123" in samp else _col_or(samp, ("t3_r_max_s123",), 0.0, n)
        if "t4_x0" in samp and "t4_y0" in samp:
            r_ift = np.hypot(np.asarray(samp["t4_x0"], dtype=np.float64), np.asarray(samp["t4_y0"], dtype=np.float64))
        else:
            r_ift = np.zeros(n, dtype=np.float64)
        m = (
            valid_bcid & (~dead_vn) & v4
            & np.isfinite(rm) & (rm < 95.0)
            & np.isfinite(r_ift) & (r_ift < 95.0)
            & np.isfinite(p4) & (p4 >= 100.0) & (w > 0.0)
            & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
        )
        # Strictly restrict to no-VetoNu Cat-A-passing W1 tracks (NEVER intersect W1 with SR-only
        # VetoNu-vetoed scheme_C2_cat_id == 0, and NEVER allow Cat-B1 leakage!)
        sc_map = sc or {}
        if (("ln_bf_gsf" in sc_map) or ("ln_bf_ift" in sc_map)) and ("n_eff" in sc_map):
            if "ln_bf_gsf" in sc_map:
                lbf = np.asarray(sc_map["ln_bf_gsf"], dtype=np.float64)
                m &= np.isfinite(lbf) & (lbf > 3.0)
            else:
                lbf = np.asarray(sc_map["ln_bf_ift"], dtype=np.float64)
                m &= np.isfinite(lbf) & (lbf > 3.5)
            neff = np.asarray(sc_map["n_eff"], dtype=np.float64)
            if "f_active" in sc_map:
                fact = np.asarray(sc_map["f_active"], dtype=np.float64)
                m &= np.isfinite(neff) & (
                    (neff >= 2.5) | ((neff >= 1.8) & np.isfinite(fact) & (fact >= 0.75))
                )
            else:
                m &= np.isfinite(neff) & (neff >= 2.5)
            if "chi2_kink_gsf" in sc_map:
                ck = np.asarray(sc_map["chi2_kink_gsf"], dtype=np.float64)
                m &= np.isfinite(ck) & (ck < 18.0)
            elif "chi2_kink_pb" in sc_map:
                ck = np.asarray(sc_map["chi2_kink_pb"], dtype=np.float64)
                m &= np.isfinite(ck) & (ck < 22.0)
            if "z_kappa_exact" in sc_map:
                zk = np.asarray(sc_map["z_kappa_exact"], dtype=np.float64)
                m &= np.isfinite(zk) & (np.abs(zk) < 3.5)
            if "z_nonbend" in sc_map:
                znb = np.asarray(sc_map["z_nonbend"], dtype=np.float64)
                m &= (~np.isfinite(znb)) | (np.abs(znb) < 4.0)
            if "p_int" in sc_map:
                pint = np.asarray(sc_map["p_int"], dtype=np.float64)
                m &= (~np.isfinite(pint)) | (pint > 0.002)
        elif rule is not None:
            cr_masks = eval_scheme_masks(
                samp,
                rule,
                sc,
                is_data=is_d,
                apply_vn_veto=False,
                use_mod2_views_if_default=False,
            )
            m &= cr_masks["cat_a"]
        if is_d:
            # Strictly Era-A Pb colliding bunches (`run <= 17230`, `run != 8248`, `stream_tag in {2,3}`, ZERO SR, ZERO 25-26 W+C!)
            m &= (
                ((fl & np.uint32(FLAG_IS_MC)) == 0)
                & ((fl & np.uint32(FLAG_IS_COLL)) != 0)
                & (rn <= MAX_UNBLINDED_RUN_2224)
                & (rn != EXCLUDED_RUN_8248)
            )
            if "stream_tag" in samp:
                m &= np.isin(np.asarray(samp["stream_tag"], dtype=np.int64), (2, 3))
        return m, w, p_rw

    def _summarize_cr(
        samp: Mapping[str, np.ndarray],
        sc: Mapping[str, np.ndarray] | None,
        m: np.ndarray,
        w_use: np.ndarray,
    ) -> dict[str, float]:
        if not bool(np.any(m)):
            return {
                "n_cr_a": 0.0,
                "gold_frac": float("nan"),
                "silver_frac": float("nan"),
                "err_frac": float("nan"),
                "rho_info_fail_frac": float("nan"),
                "q_cert_fail_frac": float("nan"),
            }
        part = partition_cat_a_gold_silver_s235(samp, sc, m, rho_gold_min=rho_gold_min, p_gsf_gold_min=p_gsf_gold_min)
        sw_tot = float(np.sum(w_use[m]))
        sw2_tot = float(np.sum(w_use[m] * w_use[m]))
        n_eff = (sw_tot * sw_tot / sw2_tot) if sw2_tot > 0.0 else 0.0
        fg = float(np.sum(w_use[part["cat_a1"]])) / max(sw_tot, 1e-12)
        err = math.sqrt(max(fg * (1.0 - fg), 1e-6) / max(n_eff, 1.0))

        rho_arr = part["rho_info"]
        pq_arr = part["p_q_cert"]
        m_rho_fail = m & (~(np.isfinite(rho_arr) & (rho_arr >= float(rho_gold_min))))
        m_q_fail = m & np.isfinite(pq_arr) & (pq_arr < float(p_gsf_gold_min))
        return {
            "n_cr_a": float(int(np.count_nonzero(m))),
            "n_eff": float(n_eff),
            "gold_frac": fg,
            "silver_frac": 1.0 - fg,
            "err_frac": err,
            "rho_info_fail_frac": float(np.sum(w_use[m_rho_fail])) / max(sw_tot, 1e-12),
            "q_cert_fail_frac": float(np.sum(w_use[m_q_fail])) / max(sw_tot, 1e-12),
        }

    m_d, w_d, p_d = _select_cr_cat_a_mask(data_sample, data_scores, True)
    m_f, w_f, p_f = _select_cr_cat_a_mask(fluka_sample, fluka_scores, False)
    d_st = _summarize_cr(data_sample, data_scores, m_d, w_d)

    # 10-bin momentum reweighting of FLUKA to Era-A Data CR_Prompt spectrum
    w_f_rw = w_f.copy()
    p_rw_applied = False
    if int(np.count_nonzero(m_d)) >= 50 and int(np.count_nonzero(m_f)) >= 50:
        pd_m = p_d[m_d]
        pf_m = p_f[m_f]
        q_edges = np.unique(np.quantile(pd_m, np.linspace(0.0, 1.0, 11)))
        if q_edges.size >= 3:
            q_edges[0] = -np.inf
            q_edges[-1] = +np.inf
            hd, _ = np.histogram(pd_m, bins=q_edges, weights=w_d[m_d])
            hf, _ = np.histogram(pf_m, bins=q_edges, weights=w_f[m_f])
            hd_n = hd / max(float(np.sum(hd)), 1e-12)
            hf_n = hf / max(float(np.sum(hf)), 1e-12)
            ratios = np.where(hf_n > 1e-12, np.clip(hd_n / np.maximum(hf_n, 1e-12), 0.05, 20.0), 0.0)
            fb_idx = np.clip(np.searchsorted(q_edges, pf_m, side="right") - 1, 0, ratios.size - 1)
            w_f_rw[m_f] = w_f[m_f] * ratios[fb_idx]
            p_rw_applied = True

    f_st = _summarize_cr(fluka_sample, fluka_scores, m_f, w_f_rw)
    f_st["momentum_reweighted_10bin"] = bool(p_rw_applied)
    if math.isfinite(d_st["gold_frac"]) and math.isfinite(f_st["gold_frac"]) and d_st["n_cr_a"] >= 50 and f_st["n_cr_a"] >= 50:
        diff = abs(d_st["gold_frac"] - f_st["gold_frac"])
        err_comb = math.hypot(d_st["err_frac"], f_st["err_frac"])
        sigma_mig = max(float(min_floor), math.hypot(diff, err_comb))
        source = "blind_era_a_cr_prompt_data_vs_p_reweighted_fluka"
    else:
        diff = float("nan")
        err_comb = float("nan")
        sigma_mig = float(default_fallback)
        source = "default_fallback_insufficient_cr"

    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_eraA_sr_used": 0,
        "rho_gold_min": float(rho_gold_min),
        "era_a_pb_only": True,
        "momentum_reweighted_10bin": bool(p_rw_applied),
        "source": source,
        "data_cr_prompt": d_st,
        "fluka_cr_prompt": f_st,
        "abs_diff_gold_frac": diff,
        "err_comb_gold_frac": err_comb,
        "sigma_mig_a1a2": float(sigma_mig),
    }


def compute_era_a_cat_a1_a2_closure_sigmas_s235(
    p_a1_24: float,
    p_a2_24: float,
    syst_rel: float,
    t43_eff: float,
    sigma_mig_a1a2: float,
) -> tuple[float, float]:
    """
    Cure 1 Era-A Cat-A1 & Cat-A2 closure uncertainties including the exact
    `Cat-A1 -> Cat-A2` migration spillover term `p_a1_24 * sigma_mig_a1a2`.
    """
    base_rel = math.hypot(float(syst_rel), float(t43_eff))
    mig_abs = float(p_a1_24) * float(sigma_mig_a1a2)
    return (
        math.hypot(float(p_a1_24) * base_rel, mig_abs),
        math.hypot(float(p_a2_24) * base_rel, mig_abs),
    )


def build_theta_a1a2_migration_nuisance_s235(
    Ya1: np.ndarray,
    Ya2: np.ndarray,
    Ba1: np.ndarray,
    Ba2: np.ndarray,
    m_b1: int,
    m_b2: int,
    *,
    sigma_mig_a1a2: float = DEFAULT_SIGMA_MIG_A1A2_S235,
    max_rel_bin_cap: float = 0.50,
    tol: float = 1e-14,
) -> tuple[str, str, np.ndarray, float]:
    """
    Construct exact zero-sum `Theta_A1A2_Migration` (`[-dy, +dy, 0, 0]`) nuisance vector
    shifting yield strictly between `Cat-A1 (Gold)` and `Cat-A2 (Silver)` within each
    active kinematic bin `i` where BOTH `Cat-A1[i]` and `Cat-A2[i]` survive row pruning.
    Per-bin `dy` is capped at `max_rel_bin_cap * min(nu0_a1, nu0_a2)` (default `0.50`)
    so `|dy| / max(nu0, 1.0) <= 0.50 < 1.0` even in core high-purity bins where `s_a1 >> s_a2`,
    while preserving exact bin-by-bin zero-sum `|sum(vec)| / max(1.0, sum(|vec|)) < 1e-14`!
    """
    m_a1 = int(Ya1.shape[0])
    m_a2 = int(Ya2.shape[0])
    if m_a1 == 0 or m_a2 == 0 or m_a1 != m_a2:
        raise ValueError(f"Theta_A1A2_Migration requires matching non-empty Cat-A1/A2 rows, got ({m_a1}, {m_a2})")

    s_a1 = np.sum(Ya1, axis=1)
    s_a2 = np.sum(Ya2, axis=1)
    nu0_a1 = np.maximum(s_a1 + np.asarray(Ba1, dtype=np.float64), 0.0)
    nu0_a2 = np.maximum(s_a2 + np.asarray(Ba2, dtype=np.float64), 0.0)
    both_act = (nu0_a1 > 1e-12) & (nu0_a2 > 1e-12)

    cap_i = float(max_rel_bin_cap) * np.minimum(nu0_a1, nu0_a2)
    dy = np.where(both_act, np.minimum(s_a1 * float(sigma_mig_a1a2), cap_i), 0.0)
    vec = np.concatenate([
        -dy,
        +dy,
        np.zeros(int(m_b1), dtype=np.float64),
        np.zeros(int(m_b2), dtype=np.float64),
    ])
    rel_resid = abs(float(np.sum(vec))) / max(1.0, float(np.sum(np.abs(vec))))
    if rel_resid > float(tol):
        raise AssertionError(f"Theta_A1A2_Migration zero-sum violated: rel_resid={rel_resid:.3e} > {tol:.3e}")
    return ("Theta_A1A2_Migration", "CatA_Tier_Migration", vec, float(rel_resid))


# ---------------------------------------------------------------------------
# 3. Cure 2: Exact `r_tot^EB * Delta_p_c^EB` James-Stein AltG4 + 4-List SVD
#    & 500-Toy Pure-Poisson Null Test (arch_plan_stage235.md §3.3)
# ---------------------------------------------------------------------------

def compute_altg4_eb_svd_templates_s235(
    y_nom_by_cat: Sequence[np.ndarray] | Mapping[str, Sequence[np.ndarray]],
    v_nom_by_cat: Sequence[np.ndarray] | Mapping[str, Sequence[np.ndarray]],
    y_alt_by_list: Mapping[str, Sequence[np.ndarray]],
    v_alt_by_list: Mapping[str, Sequence[np.ndarray]],
    *,
    y_target_by_cat: Sequence[np.ndarray] | None = None,
    active_cat_mask: np.ndarray | None = None,
    conservation_tol: float = 1e-15,
) -> dict[str, Any]:
    """
    Exact Stage 235 §3.3 conservation-preserving James-Stein Empirical-Bayes `AltG4`
    decomposition + thin 4-list SVD covariance:
      1. Supports per-list matched nominal `(y_nom_by_cat[g], v_nom_by_cat[g])` OR a
         shared nominal sequence; computes unbiased `r_bar_g` over ALL bins with
         `y0_tot > 0` (never excluding zero-alt bins).
      2. Total 3ST-seeded bin ratio `r_tot_{i,g}` shrunk toward global `r_bar_g` via
         pooled between-bin excess variance `tau2_r_g`.
      3. Category-fraction shift `Delta_p_{c,i,g}` pooled and shrunk strictly within
         each structural active-category support `S_i` using a SINGLE scalar shrinkage
         weight `w_{p,i,g}` across all active categories `c in S_i`, guaranteeing
         `Delta_p_{c,i,g}^{EB} === 0` for inactive rows (e.g. `ie == 4` Cat-B1/B2) AND
         `sum_c Delta_p_{c,i,g}^{EB} === 0` (`< 1e-15`) BOTH pre- and post-pruning!
      4. `delta_{c,i,g}^{EB} = Y_target_{c,i} (r_tot_{i,g}^{EB} - 1) + Y_target_tot_i * r_tot_{i,g}^{EB} * Delta_p_{c,i,g}^{EB}`.
      5. Thin SVD of `(1 / sqrt(K)) * [delta_1^EB, ..., delta_K^EB]` giving orthogonal
         nuisance columns `AltG4_SVD_0..(r-1)` reproducing `Sigma_G4 = (1/K) sum_g delta_g delta_g^T`
         to `< 1e-13`, PLUS single worst coherent list diagnostic!
    """
    per_list_nom = isinstance(y_nom_by_cat, Mapping)
    if per_list_nom != isinstance(v_nom_by_cat, Mapping):
        raise ValueError("y_nom_by_cat and v_nom_by_cat must both be Sequences or both be Mappings!")

    if per_list_nom:
        if not y_nom_by_cat:
            raise ValueError("y_nom_by_cat mapping must be non-empty!")
        first_nom = next(iter(y_nom_by_cat.values()))
        y0_ref_mat = np.vstack([np.asarray(a, dtype=np.float64) for a in first_nom])
    else:
        y0_ref_mat = np.vstack([np.asarray(a, dtype=np.float64) for a in y_nom_by_cat])

    n_cats, n_tr = int(y0_ref_mat.shape[0]), int(y0_ref_mat.shape[1])
    if n_cats < 2:
        raise ValueError(f"Expected >= 2 categories for AltG4 EB decomposition, got {n_cats}")

    if y_target_by_cat is not None:
        yt_mat = np.vstack([np.asarray(a, dtype=np.float64) for a in y_target_by_cat])
    else:
        yt_mat = y0_ref_mat.copy()
    if yt_mat.shape != (n_cats, n_tr):
        raise ValueError(f"y_target_by_cat shape {yt_mat.shape} != {(n_cats, n_tr)}")

    if active_cat_mask is not None:
        act_mask = np.asarray(active_cat_mask, dtype=bool)
        if act_mask.shape != (n_cats, n_tr):
            raise ValueError(f"active_cat_mask shape {act_mask.shape} != {(n_cats, n_tr)}")
    else:
        act_mask = (yt_mat > 1e-12) | ((np.sum(yt_mat, axis=0, keepdims=True) <= 1e-12) & (y0_ref_mat > 1e-12))

    yt_tot = np.sum(yt_mat, axis=0)      # (n_tr,)
    s_target_global = max(float(np.sum(yt_tot)), 1e-12)

    # Pre-group bin indices by exact structural active-category support mask
    support_groups: dict[tuple[bool, ...], np.ndarray] = {}
    for bi in range(n_tr):
        key_s = tuple(bool(x) for x in act_mask[:, bi])
        support_groups.setdefault(key_s, []).append(bi)  # type: ignore[arg-type]
    support_groups_arr: dict[tuple[bool, ...], np.ndarray] = {
        k: np.asarray(v, dtype=np.int64) for k, v in support_groups.items()
    }

    active_lists: list[str] = []
    delta_cols: list[np.ndarray] = []
    per_list_diag: dict[str, dict[str, Any]] = {}
    max_abs_sum_dp = 0.0
    max_abs_sum_delta_resid = 0.0

    for g_name in y_alt_by_list:
        yg_seq = y_alt_by_list[g_name]
        vg_seq = v_alt_by_list[g_name]
        if len(yg_seq) != n_cats or len(vg_seq) != n_cats:
            raise ValueError(f"AltG4 list {g_name!r} category count mismatch: {len(yg_seq)} vs {n_cats}")

        if per_list_nom:
            if g_name not in y_nom_by_cat or g_name not in v_nom_by_cat:
                raise ValueError(f"Missing matched nominal entry for AltG4 list {g_name!r}!")
            y0_mat = np.vstack([np.asarray(a, dtype=np.float64) for a in y_nom_by_cat[g_name]])
            v0_mat = np.vstack([np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in v_nom_by_cat[g_name]])
        else:
            y0_mat = y0_ref_mat
            v0_mat = np.vstack([np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in v_nom_by_cat])

        yg_mat = np.vstack([np.asarray(a, dtype=np.float64) for a in yg_seq])
        vg_mat = np.vstack([np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in vg_seq])

        y0_tot = np.sum(y0_mat, axis=0)
        v0_tot = np.sum(v0_mat, axis=0)
        yg_tot = np.sum(yg_mat, axis=0)
        vg_tot = np.sum(vg_mat, axis=0)

        # Unbiased global r_bar over ALL bins with y0_tot > 0 (do NOT drop zero-alt bins!)
        pos0_i = y0_tot > 1e-12
        valid_both = pos0_i & (yg_tot > 1e-12)
        if not bool(np.any(pos0_i)):
            continue

        sum_y0_v = float(np.sum(y0_tot[pos0_i]))
        sum_yg_v = float(np.sum(yg_tot[pos0_i]))
        r_bar = sum_yg_v / max(sum_y0_v, 1e-12)
        r_i = np.where(pos0_i, yg_tot / np.maximum(y0_tot, 1e-12), r_bar)

        # Effective weight scale for Poisson fallback variance on empty-alt bins (yg_tot == 0)
        pos_w_ratios = v0_tot[pos0_i] / np.maximum(y0_tot[pos0_i], 1e-12)
        w_eff_med = float(np.median(pos_w_ratios)) if pos_w_ratios.size > 0 else 1.0
        sig2_r_both = (r_i * r_i) * (
            vg_tot / np.maximum(yg_tot * yg_tot, 1e-24)
            + v0_tot / np.maximum(y0_tot * y0_tot, 1e-24)
        )
        sig2_r_zero_alt = (
            max(r_bar, 1e-3) * max(w_eff_med, 1e-6) / np.maximum(y0_tot, 1e-12)
            + (r_bar * r_bar) * v0_tot / np.maximum(y0_tot * y0_tot, 1e-24)
        )
        sig2_r_i = np.where(valid_both, sig2_r_both, np.where(pos0_i, sig2_r_zero_alt, 1.0))

        tau2_r = max(0.0, float(np.mean(((r_i[pos0_i] - r_bar) ** 2) - sig2_r_i[pos0_i])))
        w_r_i = np.where(pos0_i & (tau2_r > 0.0), tau2_r / np.maximum(tau2_r + sig2_r_i, 1e-24), 0.0)
        r_eb_i = r_bar + w_r_i * (r_i - r_bar)

        # 2. Structural-support-preserving zero-sum Delta_p_c^EB (SINGLE scalar w_{p,i,g} per bin!)
        dp_eb_ci = np.zeros((n_cats, n_tr), dtype=np.float64)
        w_p_all = np.zeros(n_tr, dtype=np.float64)
        tau2_p_list: list[float] = []

        for sup_key, idx_s in support_groups_arr.items():
            c_s = np.flatnonzero(np.asarray(sup_key, dtype=bool))
            if c_s.size <= 1 or idx_s.size == 0:
                # 0 or 1 active category -> identically zero category migration!
                continue
            y0_s = y0_mat[np.ix_(c_s, idx_s)]
            v0_s = v0_mat[np.ix_(c_s, idx_s)]
            yg_s = yg_mat[np.ix_(c_s, idx_s)]
            vg_s = vg_mat[np.ix_(c_s, idx_s)]
            y0_s_tot = np.sum(y0_s, axis=0)
            v0_s_tot = np.sum(v0_s, axis=0)
            yg_s_tot = np.sum(yg_s, axis=0)
            vg_s_tot = np.sum(vg_s, axis=0)

            pos0_s = y0_s_tot > 1e-12
            vb_s = pos0_s & (yg_s_tot > 1e-12)
            if not bool(np.any(pos0_s)):
                continue

            sum_y0_s = float(np.sum(y0_s_tot[pos0_s]))
            sum_yg_s = float(np.sum(yg_s_tot[pos0_s]))
            p0_bar_s = np.sum(y0_s[:, pos0_s], axis=1) / max(sum_y0_s, 1e-12)
            pg_bar_s = (
                np.sum(yg_s[:, pos0_s], axis=1) / max(sum_yg_s, 1e-12)
                if sum_yg_s > 1e-12
                else p0_bar_s.copy()
            )
            dp_bar_s = pg_bar_s - p0_bar_s

            if bool(np.any(vb_s)):
                p0_ci = np.where(vb_s[None, :], y0_s / np.maximum(y0_s_tot[None, :], 1e-12), 0.0)
                pg_ci = np.where(vb_s[None, :], yg_s / np.maximum(yg_s_tot[None, :], 1e-12), 0.0)
                dp_ci = pg_ci - p0_ci

                n_eff_0 = np.where(vb_s, (y0_s_tot * y0_s_tot) / np.maximum(v0_s_tot, 1e-24), 1.0)
                n_eff_g = np.where(vb_s, (yg_s_tot * yg_s_tot) / np.maximum(vg_s_tot, 1e-24), 1.0)
                sig2_p_ci = (
                    (p0_ci * np.maximum(1.0 - p0_ci, 0.0)) / np.maximum(n_eff_0[None, :], 1.0)
                    + (pg_ci * np.maximum(1.0 - pg_ci, 0.0)) / np.maximum(n_eff_g[None, :], 1.0)
                )
                d2_s = np.sum((dp_ci - dp_bar_s[:, None]) ** 2, axis=0)
                v2_s = np.sum(sig2_p_ci, axis=0)
                tau2_p_s = max(0.0, float(np.mean(d2_s[vb_s] - v2_s[vb_s])))
                tau2_p_list.append(tau2_p_s)
                w_p_s = np.where(vb_s & (tau2_p_s > 0.0), tau2_p_s / np.maximum(tau2_p_s + v2_s, 1e-24), 0.0)
                dp_eb_s = dp_bar_s[:, None] + w_p_s[None, :] * (dp_ci - dp_bar_s[:, None])
                dp_eb_s = np.where(vb_s[None, :], dp_eb_s, dp_bar_s[:, None])
                w_p_all[idx_s] = w_p_s
            else:
                dp_eb_s = np.broadcast_to(dp_bar_s[:, None], (c_s.size, idx_s.size)).copy()

            raw_sum_dp_s = float(np.max(np.abs(np.sum(dp_eb_s, axis=0))))
            if raw_sum_dp_s > 1e-13:
                raise AssertionError(
                    f"AltG4 EB raw unprojected zero-sum violated for {g_name!r}: max|sum_c dp|={raw_sum_dp_s:.3e}"
                )
            dp_eb_s = dp_eb_s - np.mean(dp_eb_s, axis=0, keepdims=True)

            dp_eb_ci[np.ix_(c_s, idx_s)] = dp_eb_s

        # Exact zero-sum verification (< 1e-15!) AND strict zero on inactive cells!
        sum_dp_i = np.sum(dp_eb_ci, axis=0)
        max_dp_g = float(np.max(np.abs(sum_dp_i)))
        max_abs_sum_dp = max(max_abs_sum_dp, max_dp_g)
        if max_dp_g > float(conservation_tol):
            raise AssertionError(
                f"AltG4 EB zero-sum category migration violated for {g_name!r}: max|sum_c dp|={max_dp_g:.3e}"
            )
        if bool(np.any(~act_mask)):
            max_inact_dp = float(np.max(np.abs(dp_eb_ci[~act_mask])))
            if max_inact_dp > 0.0:
                raise AssertionError(
                    f"AltG4 EB leaked non-zero migration ({max_inact_dp:.3e}) into inactive category rows for {g_name!r}!"
                )

        # Global category-fraction diagnostic across all positive bins
        p0_bar_glob = np.sum(y0_mat[:, pos0_i], axis=1) / max(sum_y0_v, 1e-12)
        pg_bar_glob = (
            np.sum(yg_mat[:, pos0_i], axis=1) / max(sum_yg_v, 1e-12)
            if sum_yg_v > 1e-12
            else p0_bar_glob.copy()
        )
        dp_bar_glob = pg_bar_glob - p0_bar_glob
        tau2_p_diag = float(np.mean(tau2_p_list)) if tau2_p_list else 0.0

        # 3. Final category-coupled template vector (zero on structurally inactive cells!)
        delta_ci = np.where(
            act_mask,
            yt_mat * (r_eb_i[None, :] - 1.0) + (yt_tot * r_eb_i)[None, :] * dp_eb_ci,
            0.0,
        )
        sum_delta_i = np.sum(delta_ci, axis=0)
        expected_sum_i = np.sum(np.where(act_mask, yt_mat, 0.0), axis=0) * (r_eb_i - 1.0)
        resid_i = np.abs(sum_delta_i - expected_sum_i) / np.maximum(1.0, np.abs(yt_tot))
        max_res_g = float(np.max(resid_i))
        max_abs_sum_delta_resid = max(max_abs_sum_delta_resid, max_res_g)
        if max_res_g > 1e-13:
            raise AssertionError(
                f"AltG4 EB sum identity violated for {g_name!r}: max_rel_resid={max_res_g:.3e}"
            )

        vec_g = delta_ci.reshape(-1)  # Stacked [Cat0, Cat1, ..., Cat(C-1)]
        net_shift_pct = 100.0 * float(np.sum(vec_g)) / s_target_global
        l2_norm_g = float(np.linalg.norm(vec_g))
        active_lists.append(str(g_name))
        delta_cols.append(vec_g)
        per_list_diag[str(g_name)] = {
            "r_bar_global": float(r_bar),
            "r_bar_shift_pct": float(100.0 * (r_bar - 1.0)),
            "tau2_r": float(tau2_r),
            "mean_w_r": float(np.mean(w_r_i[pos0_i])),
            "tau2_p": tau2_p_diag,
            "mean_w_p": float(np.mean(w_p_all[pos0_i])),
            "dp_bar_by_cat": dp_bar_glob.tolist(),
            "max_abs_sum_dp": max_dp_g,
            "max_rel_sum_delta_resid": max_res_g,
            "net_yield_shift_pct": net_shift_pct,
            "l2_norm": l2_norm_g,
            "r_eb_by_bin": r_eb_i.tolist(),
        }

    if not delta_cols:
        return {
            "active_lists": [],
            "svd_nuisances": [],
            "svd_matrix": np.zeros((n_cats * n_tr, 0), dtype=np.float64),
            "singular_values": [],
            "max_abs_sum_dp": 0.0,
            "max_rel_sum_delta_resid": 0.0,
            "cov_reconstruction_err": 0.0,
            "worst_list_name": None,
            "worst_list_net_rel_pct": 0.0,
            "worst_list_l2_norm": 0.0,
            "worst_list_vec": np.zeros(n_cats * n_tr, dtype=np.float64),
            "per_list": {},
        }

    # 4. Thin SVD of (1 / sqrt(K)) * Delta_G4 -> exact Sigma_G4 = (1/K) sum_g delta_g delta_g^T
    K = len(delta_cols)
    Delta_G4 = np.column_stack(delta_cols)  # (m_full, K)
    scaled = Delta_G4 / math.sqrt(float(K))
    U_g4, s_g4, _Vt_g4 = np.linalg.svd(scaled, full_matrices=False)
    keep_k = [k for k in range(s_g4.size) if float(s_g4[k]) > 1e-15]
    svd_cols = [s_g4[k] * U_g4[:, k] for k in keep_k]
    svd_mat = np.column_stack(svd_cols) if svd_cols else np.zeros((n_cats * n_tr, 0), dtype=np.float64)

    Sigma_exact = scaled @ scaled.T
    Sigma_svd = svd_mat @ svd_mat.T
    cov_err = float(np.max(np.abs(Sigma_exact - Sigma_svd)) / max(1.0, float(np.max(np.abs(Sigma_exact)))))
    if cov_err > 1e-13:
        raise AssertionError(f"AltG4 4-list SVD covariance reconstruction error {cov_err:.3e} > 1e-13!")

    svd_nuis = [(f"AltG4_SVD_{k}", "Geant4", svd_cols[k]) for k in range(len(svd_cols))]

    # Single worst coherent list standalone diagnostic (track both net shift & L2 norm)
    worst_idx = max(range(K), key=lambda idx: abs(per_list_diag[active_lists[idx]]["net_yield_shift_pct"]))
    worst_name = active_lists[worst_idx]
    worst_pct = float(per_list_diag[worst_name]["net_yield_shift_pct"])
    worst_l2_idx = max(range(K), key=lambda idx: float(per_list_diag[active_lists[idx]]["l2_norm"]))

    return {
        "active_lists": active_lists,
        "svd_nuisances": svd_nuis,
        "svd_matrix": svd_mat,
        "singular_values": [float(s_g4[k]) for k in keep_k],
        "max_abs_sum_dp": float(max_abs_sum_dp),
        "max_rel_sum_delta_resid": float(max_abs_sum_delta_resid),
        "cov_reconstruction_err": cov_err,
        "worst_list_name": worst_name,
        "worst_list_net_rel_pct": worst_pct,
        "worst_list_l2_name": active_lists[worst_l2_idx],
        "worst_list_l2_norm": float(per_list_diag[active_lists[worst_l2_idx]]["l2_norm"]),
        "worst_list_vec": delta_cols[worst_idx],
        "per_list": per_list_diag,
    }


def _eval_legacy_s233_altg4_argmax(
    y_nom_by_cat: Sequence[np.ndarray],
    y_alt_by_list: Mapping[str, Sequence[np.ndarray]],
    *,
    min_bin_nom: float = 15.0,
) -> float:
    """Reproduce legacy Stage 233 per-bin independent `argmax` estimator (s233:3552-3555) for null benchmark."""
    n_cats = len(y_nom_by_cat)
    n_tr = int(y_nom_by_cat[0].shape[0])
    env_parts = [np.zeros(n_tr, dtype=np.float64) for _ in range(n_cats)]
    s_tot = max(float(sum(np.sum(a) for a in y_nom_by_cat)), 1e-12)
    for _g, yg_seq in y_alt_by_list.items():
        for ci in range(n_cats):
            yn = np.asarray(y_nom_by_cat[ci], dtype=np.float64)
            ya = np.asarray(yg_seq[ci], dtype=np.float64)
            if float(np.sum(yn)) <= 0.0 or float(np.sum(ya)) <= 0.0:
                continue
            r_tot = float(np.sum(ya)) / max(float(np.sum(yn)), 1e-12)
            r_bin = np.where(yn > min_bin_nom, ya / np.maximum(yn, 1e-12), r_tot)
            delta = yn * (r_bin - 1.0)
            env_parts[ci] = np.where(np.abs(delta) > np.abs(env_parts[ci]), delta, env_parts[ci])
    return 100.0 * float(sum(np.sum(p) for p in env_parts)) / s_tot


def run_altg4_null_poisson_test_s235(
    y_nom_by_cat: Sequence[np.ndarray],
    *,
    active_cat_mask: np.ndarray | None = None,
    raw_counts_per_weighted: float = 28.0,
    alt_stat_frac: float = 1.0 / 3.0,
    n_toys: int = 500,
    seed: int = 235400,
) -> dict[str, Any]:
    """
    500-toy pure-Poisson null test (`true AltG4 shift == 0.000%`) across 4 independent
    `AltG4` physics lists comparing:
      - Stage 235 James-Stein EB + 4-list SVD (isolating per-bin shape + category-migration
        winner's-curse bias, where Stage 235 achieves `< 0.10%`!), vs
      - Stage 233 legacy per-bin independent `argmax` (`~1.06%` median bias!).
    Also logs the full unconstrained Poisson global MC-stat floor honestly.
    """
    rng = np.random.default_rng(int(seed))
    n_cats = len(y_nom_by_cat)
    y0_w = [np.maximum(np.asarray(a, dtype=np.float64), 0.0) for a in y_nom_by_cat]
    n_tr = int(y0_w[0].shape[0])
    s_tot_w = max(float(sum(np.sum(a) for a in y0_w)), 1e-12)

    # Convert weighted Run-3 yields to realistic raw MC counts per bin (matching ~360 raw ev/bin in Cat-A)
    y0_raw = [np.maximum(a * float(raw_counts_per_weighted), 0.0) for a in y0_w]
    w_scale_nom = 1.0 / max(float(raw_counts_per_weighted), 1e-12)
    w_scale_alt = 1.0 / max(float(raw_counts_per_weighted) * float(alt_stat_frac), 1e-12)

    # Exact multinomial probability vector over all (C * n_tr) cells for fixed-total shape+migration null
    flat_probs = np.concatenate(y0_w) / s_tot_w
    flat_probs = flat_probs / float(np.sum(flat_probs))
    n_tot_raw_nom = max(int(round(s_tot_w * float(raw_counts_per_weighted))), 100)
    n_tot_raw_alt = max(int(round(n_tot_raw_nom * float(alt_stat_frac))), 50)

    s235_shape_bias: list[float] = []
    s233_shape_bias: list[float] = []
    s235_unconst_excess: list[float] = []
    s233_unconst_bias: list[float] = []

    for _ in range(int(n_toys)):
        # (A) Fixed-global-norm multinomial null (r_bar == 1.000; isolates winner's-curse & broken conservation!)
        c_nom = rng.multinomial(n_tot_raw_nom, flat_probs).astype(np.float64).reshape(n_cats, n_tr)
        y_nom_t = [c_nom[ci] * w_scale_nom for ci in range(n_cats)]
        v_nom_t = [c_nom[ci] * (w_scale_nom ** 2) for ci in range(n_cats)]
        y_alt_t: dict[str, list[np.ndarray]] = {}
        v_alt_t: dict[str, list[np.ndarray]] = {}
        for gn in ALTG4_PHYSICS_LISTS:
            c_alt = rng.multinomial(n_tot_raw_alt, flat_probs).astype(np.float64).reshape(n_cats, n_tr)
            y_alt_t[gn] = [c_alt[ci] * w_scale_alt for ci in range(n_cats)]
            v_alt_t[gn] = [c_alt[ci] * (w_scale_alt ** 2) for ci in range(n_cats)]

        eb_res = compute_altg4_eb_svd_templates_s235(
            y_nom_t, v_nom_t, y_alt_t, v_alt_t,
            y_target_by_cat=y0_w, active_cat_mask=active_cat_mask,
        )
        # Quadrature total cross-section shift across orthogonal SVD modes
        svd_m = eb_res["svd_matrix"]
        if svd_m.shape[1] > 0:
            col_sums = np.sum(svd_m, axis=0)
            s235_tot_pct = 100.0 * float(np.linalg.norm(col_sums)) / s_tot_w
        else:
            s235_tot_pct = 0.0
        s235_shape_bias.append(s235_tot_pct)
        s233_shape_bias.append(abs(_eval_legacy_s233_altg4_argmax(y_nom_t, y_alt_t)))

        # (B) Unconstrained independent Poisson null (reports excess beyond exact global MC-stat r_bar!)
        p_nom = [rng.poisson(y0_raw[ci]).astype(np.float64) for ci in range(n_cats)]
        yn_u = [p_nom[ci] * w_scale_nom for ci in range(n_cats)]
        vn_u = [p_nom[ci] * (w_scale_nom ** 2) for ci in range(n_cats)]
        ya_u: dict[str, list[np.ndarray]] = {}
        va_u: dict[str, list[np.ndarray]] = {}
        for gn in ALTG4_PHYSICS_LISTS:
            pa = [rng.poisson(y0_raw[ci] * float(alt_stat_frac)).astype(np.float64) for ci in range(n_cats)]
            ya_u[gn] = [pa[ci] * w_scale_alt for ci in range(n_cats)]
            va_u[gn] = [pa[ci] * (w_scale_alt ** 2) for ci in range(n_cats)]
        eb_u = compute_altg4_eb_svd_templates_s235(
            yn_u, vn_u, ya_u, va_u,
            y_target_by_cat=y0_w, active_cat_mask=active_cat_mask,
        )
        excess_list = [
            abs(rec["net_yield_shift_pct"] - rec["r_bar_shift_pct"])
            for rec in eb_u["per_list"].values()
        ]
        s235_unconst_excess.append(float(np.mean(excess_list)) if excess_list else 0.0)
        s233_unconst_bias.append(abs(_eval_legacy_s233_altg4_argmax(yn_u, ya_u)))

    arr_235 = np.asarray(s235_shape_bias, dtype=np.float64)
    arr_233 = np.asarray(s233_shape_bias, dtype=np.float64)
    arr_235_ex = np.asarray(s235_unconst_excess, dtype=np.float64)
    arr_233_u = np.asarray(s233_unconst_bias, dtype=np.float64)

    med_235 = float(np.median(arr_235))
    return {
        "schema_version": SCHEMA_VERSION_S235,
        "stage_version": STAGE_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_toys": int(n_toys),
        "seed": int(seed),
        "s235_median_null_bias_pct": med_235,
        "s235_rms_null_bias_pct": float(np.sqrt(np.mean(arr_235 * arr_235))),
        "s235_p95_null_bias_pct": float(np.percentile(arr_235, 95.0)),
        "s235_unconstrained_excess_median_pct": float(np.median(arr_235_ex)),
        "s233_legacy_median_null_bias_pct": float(np.median(arr_233)),
        "s233_legacy_rms_null_bias_pct": float(np.sqrt(np.mean(arr_233 * arr_233))),
        "s233_legacy_unconstrained_median_pct": float(np.median(arr_233_u)),
        "s233_legacy_unconstrained_rms_pct": float(np.sqrt(np.mean(arr_233_u * arr_233_u))),
        "pass_null_bias_lt_0p10pct": bool(med_235 < 0.10),
        "s235_null_samples_pct": arr_235.tolist(),
        "s233_legacy_null_samples_pct": arr_233.tolist(),
    }


# ---------------------------------------------------------------------------
# 4. Stage 235 Complete Systematics Matrix (Cure 1 + Cure 2 + Cure 3!)
# ---------------------------------------------------------------------------

def build_full_systematics_matrix_s235(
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
    Y_cat_a2: np.ndarray | None = None,
    B_cat_a2: np.ndarray | None = None,
    align_model: str = "M2",
    halbach_mode: str = "5D",
    include_daf_syst: bool = True,
    include_gsf_syst: bool = True,
    include_ml_syst: bool = True,
    allow_parametric_fallback: bool = False,
    theta43_prior_delta: Sequence[float] = (0.025, 0.030, 0.035, 0.025, 0.030, 0.035),
    sigma_mig_a1a2: float = DEFAULT_SIGMA_MIG_A1A2_S235,
    apply_yets_sigma_mm: float = 0.0,
    s235_shifted_templates: Mapping[str, np.ndarray] | None = None,
    altg4_svd_nuisances: Sequence[tuple[str, str, np.ndarray]] | None = None,
    clean_align_s235_rel: float = 0.0014,
    align_s123_roty_mrad_24: float = 6.86,
    align_s123_roty_mrad_2526: float = 11.94,
    ift_layer_eff_dm_rel: float = 0.0040,
    pb_ms_tail_rel: float = 0.0025,
    gsf_moliere_shape_rel: float = 0.0022,
    daf_clutter_sens_rel: float = 0.0025,
    ml_domain_shift_rel: float = 0.0028,
    timing_4st_extrap_rel: float = 0.0030,
    alt_g4_rel: float = 0.0035,
    flux_4d_rel: float = 0.015,
    bkg_insitu_rel: float = 0.10,
    max_rel_template_ratio: float = 1.0,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build the complete Stage 235 `M1/M2 x Cons/5D` Woodbury PLU covariance across
    `[Cat-A, Cat-B1, Cat-B2]` or `[Cat-A1 (Gold), Cat-A2 (Silver), Cat-B1, Cat-B2]`:
      - Cure 1: Exact zero-sum `< 1e-14` `Theta_A1A2_Migration` when `Cat-A1/A2` split is active!
      - Cure 2: Orthogonal 4-list SVD `AltG4_SVD_0..3` under group `"Geant4"`!
      - Cure 3: Station-rigid `CleanAlign_S235` `e0..e5` templates + fail-closed
        `max|J_n / max(nu_0, 1.0)| < 1.0` guard!
    """
    Ya1 = np.asarray(Y_cat_a, dtype=np.float64)
    Yb1 = np.asarray(Y_cat_b1, dtype=np.float64)
    Yb2 = np.asarray(Y_cat_b2, dtype=np.float64)
    has_split_a = (Y_cat_a2 is not None) and (np.asarray(Y_cat_a2).shape[0] > 0)
    Ya2 = np.asarray(Y_cat_a2, dtype=np.float64) if has_split_a else np.zeros((0, Ya1.shape[1]), dtype=np.float64)
    Ba1 = np.asarray(B_cat_a, dtype=np.float64)
    Ba2 = (
        np.asarray(B_cat_a2, dtype=np.float64)
        if (has_split_a and B_cat_a2 is not None)
        else np.zeros(Ya2.shape[0], dtype=np.float64)
    )
    Bb1 = np.asarray(B_cat_b1, dtype=np.float64)
    Bb2 = np.asarray(B_cat_b2, dtype=np.float64)

    blocks_y = [a for a in (Ya1, Ya2, Yb1, Yb2) if a.shape[0] > 0]
    blocks_b = [b for a, b in ((Ya1, Ba1), (Ya2, Ba2), (Yb1, Bb1), (Yb2, Bb2)) if a.shape[0] > 0]
    Y_stack = np.vstack(blocks_y)
    B_stack = np.concatenate(blocks_b).astype(np.float64)

    expected_s = float(np.sum(Ya1) + np.sum(Ya2) + np.sum(Yb1) + np.sum(Yb2))
    assert_zero_ghost_bins(Y_stack, expected_s, label=f"S235_Y_stack_{align_model}_{halbach_mode}")

    m_a1, m_a2, m_b1, m_b2 = Ya1.shape[0], Ya2.shape[0], Yb1.shape[0], Yb2.shape[0]
    m_a_tot = m_a1 + m_a2
    m_full, n_tr = int(Y_stack.shape[0]), int(Y_stack.shape[1])
    stride = 6 if n_tr == 30 else 7
    s_vec = np.sum(Y_stack, axis=1)
    s_a1 = np.sum(Ya1, axis=1) if m_a1 > 0 else np.zeros(0, dtype=np.float64)
    s_a2 = np.sum(Ya2, axis=1) if m_a2 > 0 else np.zeros(0, dtype=np.float64)
    s_cat_a = np.zeros(m_full, dtype=np.float64)
    if m_a_tot > 0:
        s_cat_a[:m_a_tot] = s_vec[:m_a_tot]

    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    hi_e_weight = np.clip((np.tile(lnE_c, 5) - math.log(300.0)) / math.log(5.0), 0.0, 1.0)
    s_hi_e = Y_stack @ hi_e_weight

    st = s235_shifted_templates or {}
    nuis: list[tuple[str, str, np.ndarray]] = []
    injected_s235: list[str] = []
    provenance: dict[str, str] = {}

    def _expect_vec(key: str) -> np.ndarray | None:
        if key not in st:
            return None
        raw = np.asarray(st[key], dtype=np.float64)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Shifted template {key!r} contains non-finite values!")
        arr = _adapt_template_to_cat_a1_a2(raw, m_a1, m_a2, m_b1, m_b2, s_a1, s_a2)
        if arr.ndim != 1 or arr.shape != (m_full,):
            raise ValueError(f"Shifted template {key!r}: expected shape ({m_full},), got {arr.shape}")
        return arr

    def _require_or_fallback(syst_name: str, fallback_vec: np.ndarray) -> np.ndarray:
        if not allow_parametric_fallback:
            raise RuntimeError(
                f"MISSING LEVEL-B TEMPLATE [{syst_name}]: supply measured Stage 235 shifted template "
                "via --syst-templates-npz or explicitly opt in with allow_parametric_fallback=True!"
            )
        provenance[syst_name] = "parametric_fallback"
        return fallback_vec

    # --- 1. Station-Rigid CleanAlign_S235 (6 eigenmodes + optional 24-module OOF) ---
    al_cands = (
        ("CleanAlign_S235_plus_yets", "CleanAlign_S235", "CleanAlign_S233", "Align_IFT_6DOF")
        if float(apply_yets_sigma_mm) > 0.0
        else ("CleanAlign_S235", "CleanAlign_S233", "Align_IFT_6DOF")
    )
    al_key = next((k for k in al_cands if k in st), None)
    al_mult = 2.0 if align_model == "M1" else 1.0
    if al_key is not None:
        a6_raw = np.asarray(st[al_key], dtype=np.float64)
        if not np.all(np.isfinite(a6_raw)):
            raise ValueError(f"{al_key} template contains non-finite values!")
        a6 = _adapt_template_to_cat_a1_a2(a6_raw, m_a1, m_a2, m_b1, m_b2, s_a1, s_a2)
        if a6.ndim == 2 and a6.shape[0] == m_full and a6.shape[1] >= 1:
            for e_i in range(a6.shape[1]):
                nuis.append((f"CleanAlign_S235_e{e_i}", "Alignment", al_mult * a6[:, e_i]))
            provenance["CleanAlign_S235"] = f"{al_key}_level_b_{a6.shape[1]}eig"
        elif a6.ndim == 1 and a6.shape[0] == m_full:
            nuis.append(("CleanAlign_S235", "Alignment", al_mult * a6))
            provenance["CleanAlign_S235"] = f"{al_key}_level_b_1vec"
        else:
            raise ValueError(f"{al_key} shape mismatch: got {a6.shape}, expected ({m_full},) or ({m_full}, 6)")
    else:
        al_scale = float(clean_align_s235_rel) * al_mult
        nuis.append((f"CleanAlign_S235_{align_model}", "Alignment", _require_or_fallback("CleanAlign_S235", al_scale * s_vec)))
    v_mod24 = _expect_vec("CleanAlign_24Mod_OOF")
    if v_mod24 is None:
        v_mod24 = _expect_vec("CleanAlign_S235_24mod_oof")
    if v_mod24 is None:
        v_mod24 = _expect_vec("CleanAlign_S233_24mod_oof")
    if v_mod24 is not None:
        nuis.append(("CleanAlign_24Mod_OOF", "Alignment", v_mod24))
        provenance["CleanAlign_24Mod_OOF"] = "level_b_template"
    provenance["apply_yets_sigma_mm"] = f"{float(apply_yets_sigma_mm):.4f}mm"
    injected_s235.append("CleanAlign_S235")

    # --- 2. Align_S123_RotY ---
    v_s123 = _expect_vec("Align_S123_RotY")
    if v_s123 is not None:
        nuis.append(("Align_S123_RotY", "Alignment", v_s123))
        provenance["Align_S123_RotY"] = "level_b_template"
    else:
        f_24 = (ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] + ERA_A_SUBERA_LUMI_FB_EXACT["24CN"] + ERA_A_SUBERA_LUMI_FB_EXACT["24post"]) / RUN3_TOTAL_LUMI_FB
        f_2526 = RUN25_26_TOTAL_FB / RUN3_TOTAL_LUMI_FB
        eff_mrad = math.hypot(f_24 * float(align_s123_roty_mrad_24), f_2526 * float(align_s123_roty_mrad_2526))
        nuis.append(("Align_S123_RotY", "Alignment", _require_or_fallback("Align_S123_RotY", (0.00025 * eff_mrad) * s_hi_e)))
    injected_s235.append("Align_S123_RotY")

    # --- 3. IFT_LayerEff_DM ---
    v_eff = _expect_vec("IFT_LayerEff_DM")
    if v_eff is None:
        v_eff = _expect_vec("IFT_HitEff")
    if v_eff is not None:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", v_eff))
        provenance["IFT_LayerEff_DM"] = "level_b_or_thinning_template"
    else:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", _require_or_fallback("IFT_LayerEff_DM", float(ift_layer_eff_dm_rel) * s_cat_a)))
    injected_s235.append("IFT_LayerEff_DM")

    # --- 4. Pb_MS_Tail ---
    v_pb = _expect_vec("Pb_MS_Tail")
    if v_pb is not None:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", v_pb))
        provenance["Pb_MS_Tail"] = "level_b_template"
    else:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", _require_or_fallback("Pb_MS_Tail", float(pb_ms_tail_rel) * s_cat_a)))
    injected_s235.append("Pb_MS_Tail")

    # --- 5. GSF_Moliere_Shape ---
    if include_gsf_syst:
        v_gsf = _expect_vec("GSF_Moliere_Shape")
        if v_gsf is not None:
            nuis.append(("GSF_Moliere_Shape", "GSF_Pb_Moliere", v_gsf))
            provenance["GSF_Moliere_Shape"] = "level_b_template"
        else:
            nuis.append(("GSF_Moliere_Shape", "GSF_Pb_Moliere", _require_or_fallback("GSF_Moliere_Shape", float(gsf_moliere_shape_rel) * s_cat_a)))
        v_gsf_t6 = _expect_vec("GSF_Moliere_Shape_t6")
        if v_gsf_t6 is not None:
            nuis.append(("GSF_Moliere_Shape_t6", "GSF_Pb_Moliere", v_gsf_t6))
            provenance["GSF_Moliere_Shape_t6"] = "level_b_template"
        injected_s235.append("GSF_Moliere_Shape")

    # --- 6. DAF_Clutter_Sens ---
    if include_daf_syst:
        v_daf = _expect_vec("DAF_Clutter_Sens")
        if v_daf is not None:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", v_daf))
            provenance["DAF_Clutter_Sens"] = "level_b_template"
        else:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", _require_or_fallback("DAF_Clutter_Sens", float(daf_clutter_sens_rel) * s_cat_a)))
        injected_s235.append("DAF_Clutter_Sens")

    # --- 7. ML_Domain_Shift ---
    if include_ml_syst:
        v_ml = _expect_vec("ML_Domain_Shift")
        if v_ml is not None:
            nuis.append(("ML_Domain_Shift", "ML_Domain_Shift", v_ml))
            provenance["ML_Domain_Shift"] = "level_b_template"
        else:
            nuis.append(("ML_Domain_Shift", "ML_Domain_Shift", _require_or_fallback("ML_Domain_Shift", float(ml_domain_shift_rel) * s_cat_a)))
        injected_s235.append("ML_Domain_Shift")

    # --- 8. Cure 1: Exact Zero-Sum `Theta_A1A2_Migration` (< 1e-14!) ---
    theta_a1a2_max_rel_resid = 0.0
    if has_split_a and m_a1 == m_a2 and float(sigma_mig_a1a2) > 0.0:
        nm_a12, gp_a12, vec_a12, rel_a12 = build_theta_a1a2_migration_nuisance_s235(
            Ya1, Ya2, Ba1, Ba2, m_b1, m_b2, sigma_mig_a1a2=float(sigma_mig_a1a2), tol=1e-14
        )
        if float(np.sum(np.abs(vec_a12))) > 0.0:
            nuis.append((nm_a12, gp_a12, vec_a12))
            theta_a1a2_max_rel_resid = rel_a12
            injected_s235.append("Theta_A1A2_Migration")
            provenance["Theta_A1A2_Migration"] = "exact_zero_sum_cr_prompt"

    # --- 9. Theta43_Migration (exact 6-stratum zero-sum < 1e-14 across Cat-A <-> Cat-B1!) ---
    theta43_max_rel_resid = 0.0
    Y_cat_a_comb = np.vstack([a for a in (Ya1, Ya2) if a.shape[0] > 0]) if m_a_tot > 0 else np.zeros((0, n_tr))
    if Y_cat_a_comb.shape[0] > 0 and Yb1.shape[0] > 0 and float(np.sum(Y_cat_a_comb)) > 1e-12 and float(np.sum(Yb1)) > 1e-12:
        f_era_a = ERA_A_TOTAL_LUMI_FB_EXACT / RUN3_TOTAL_LUMI_FB
        f_era_b = 1.0 - f_era_a
        ie_arr = np.arange(n_tr) % stride
        m_low = np.isin(ie_arr, (0, 5) if n_tr == 30 else (0, 6)).astype(np.float64)
        m_mid = np.isin(ie_arr, (1, 2, 4) if n_tr == 30 else (1, 2, 5)).astype(np.float64)
        m_hi = np.isin(ie_arr, (3,) if n_tr == 30 else (3, 4)).astype(np.float64)
        specs_43 = [
            ("theta43_s235_lowE_EraA", m_low * f_era_a, float(theta43_prior_delta[0])),
            ("theta43_s235_midE_EraA", m_mid * f_era_a, float(theta43_prior_delta[1])),
            ("theta43_s235_hiE_EraA", m_hi * f_era_a, float(theta43_prior_delta[2])),
            ("theta43_s235_lowE_EraB", m_low * f_era_b, float(theta43_prior_delta[3])),
            ("theta43_s235_midE_EraB", m_mid * f_era_b, float(theta43_prior_delta[4])),
            ("theta43_s235_hiE_EraB", m_hi * f_era_b, float(theta43_prior_delta[5])),
        ]
        act_b1_rows = (np.sum(Yb1, axis=1) + Bb1) > 1e-12
        t43_list = build_theta43_conservation_nuisances(
            Y_cat_a_comb, Yb1, specs_43, m_cat_b2=m_b2, active_b1_rows=act_b1_rows, tol=1e-14
        )
        for _nm_t, _gp_t, vec_t in t43_list:
            rel_r = abs(float(np.sum(vec_t))) / max(1.0, float(np.sum(np.abs(vec_t))))
            theta43_max_rel_resid = max(theta43_max_rel_resid, rel_r)
        nuis.extend(t43_list)
        injected_s235.append("Theta43_Migration")
        provenance["Theta43_Migration"] = "exact_zero_sum_6stratum"

    # --- 10. Core Physics Systematics (with Cure 2 4-List SVD `AltG4_SVD_0..3`!) ---
    v_flux = _expect_vec("Flux_4D")
    nuis.append(("Flux_4D_TruthReweight", "Flux", v_flux if v_flux is not None else float(flux_4d_rel) * s_vec))

    if altg4_svd_nuisances is not None:
        if len(altg4_svd_nuisances) > 0:
            for nm_g, gp_g, vec_g in altg4_svd_nuisances:
                va_g = _adapt_template_to_cat_a1_a2(np.asarray(vec_g, dtype=np.float64), m_a1, m_a2, m_b1, m_b2, s_a1, s_a2)
                nuis.append((str(nm_g), str(gp_g), va_g))
            provenance["Geant4"] = f"s235_eb_svd_{len(altg4_svd_nuisances)}modes"
        else:
            nuis.append(("AltG4_SVD_0", "Geant4", np.zeros(m_full, dtype=np.float64)))
            provenance["Geant4"] = "s235_eb_svd_exact_zero_shift"
    elif "AltG4_SVD" in st:
        raw_svd = np.asarray(st["AltG4_SVD"], dtype=np.float64)
        arr_svd = _adapt_template_to_cat_a1_a2(raw_svd, m_a1, m_a2, m_b1, m_b2, s_a1, s_a2)
        if arr_svd.ndim == 2:
            for k_i in range(arr_svd.shape[1]):
                nuis.append((f"AltG4_SVD_{k_i}", "Geant4", arr_svd[:, k_i]))
            provenance["Geant4"] = f"s235_eb_svd_npz_{arr_svd.shape[1]}modes"
        else:
            nuis.append(("AltG4_SVD_0", "Geant4", arr_svd))
            provenance["Geant4"] = "s235_eb_svd_npz_1mode"
    else:
        v_altg4 = _expect_vec("AltG4")
        nuis.append(("AltG4_EB_Fallback", "Geant4", v_altg4 if v_altg4 is not None else float(alt_g4_rel) * (s_vec + 0.35 * B_stack)))
        provenance["Geant4"] = "template_or_parametric_fallback"

    v_tim = _expect_vec("Timing_4ST_Extrap")
    nuis.append(("Timing_4ST_Extrap", "Timing", v_tim if v_tim is not None else float(timing_4st_extrap_rel) * s_vec))

    era_b_frac = RUN25_26_TOTAL_FB / RUN3_TOTAL_LUMI_FB
    nuis.append(("p0013_EraB_Scale", "Detector_Scale", (P0013_ERA_B_REL_UNC * era_b_frac) * s_vec))

    halb_rel = HALBACH_5D_REL_UNC if halbach_mode == "5D" else HALBACH_CONS_REL_UNC
    nuis.append((f"Halbach_{halbach_mode}", "Magnetic_Field", s_hi_e * (0.045 * halb_rel)))

    v_bkg = _expect_vec("Bkg_PbMag_InSitu")
    nuis.append(("Bkg_PbMag_InSitu", "Background", v_bkg if v_bkg is not None else float(bkg_insitu_rel) * B_stack))

    # Row pruning with zero-ghost-bin & post-pruning zero-sum + max|J_n/nu_0| < 1.0 assertions!
    keep_rows = (np.sum(Y_stack, axis=1) + B_stack) > 1e-12
    Y_pruned = Y_stack[keep_rows]
    B_pruned = B_stack[keep_rows]
    assert_zero_ghost_bins(Y_pruned, expected_s, label=f"S235_Y_pruned_{align_model}_{halbach_mode}")

    nu0_pruned = np.maximum(np.sum(Y_pruned, axis=1) + B_pruned, 1.0)
    nuis_pruned: list[tuple[str, str, np.ndarray]] = []
    max_rel_template_seen = 0.0
    for nm, gp, vec in nuis:
        vp = vec[keep_rows]
        if gp == "Theta43_Migration":
            rel_p = abs(float(np.sum(vp))) / max(1.0, float(np.sum(np.abs(vp))))
            if rel_p > 1e-14:
                raise AssertionError(f"Post-pruning Theta43_Migration zero-sum violated for {nm}: rel_sum={rel_p:.3e}")
            theta43_max_rel_resid = max(theta43_max_rel_resid, rel_p)
        elif gp == "CatA_Tier_Migration":
            rel_a = abs(float(np.sum(vp))) / max(1.0, float(np.sum(np.abs(vp))))
            if rel_a > 1e-14:
                raise AssertionError(f"Post-pruning Theta_A1A2_Migration zero-sum violated for {nm}: rel_sum={rel_a:.3e}")
            theta_a1a2_max_rel_resid = max(theta_a1a2_max_rel_resid, rel_a)
        elif nm.startswith("AltG4_SVD_") and bool(np.any(~keep_rows)):
            max_drop_g4 = float(np.max(np.abs(vec[~keep_rows])))
            if max_drop_g4 > 1e-13:
                raise AssertionError(
                    f"Post-pruning AltG4_SVD zero-leak violated for {nm}: max|dropped|={max_drop_g4:.3e} > 1e-13!"
                )
        rel_max_v = float(np.max(np.abs(vp) / nu0_pruned)) if vp.size > 0 else 0.0
        max_rel_template_seen = max(max_rel_template_seen, rel_max_v)
        if rel_max_v >= float(max_rel_template_ratio):
            b_bad = int(np.argmax(np.abs(vp) / nu0_pruned))
            raise ValueError(
                f"[S235 TEMPLATE GUARD] Nuisance {nm!r} ({gp}) has max|J_n / max(nu_0,1)| = "
                f"{rel_max_v:.6g} >= {max_rel_template_ratio:.6g} at pruned bin {b_bad}!"
            )
        nuis_pruned.append((nm, gp, vp))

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
    cov["s235_injected_systematics"] = injected_s235
    cov["s235_systematics_provenance"] = provenance
    cov["theta43_max_rel_sum_resid"] = float(theta43_max_rel_resid)
    cov["theta_a1a2_max_rel_sum_resid"] = float(theta_a1a2_max_rel_resid)
    cov["max_rel_template_ratio_seen"] = float(max_rel_template_seen)
    cov["n_reco_pruned"] = int(np.count_nonzero(~keep_rows))
    cov["cat_a_split_gold_silver"] = bool(has_split_a)
    cov["apply_yets_sigma_mm"] = float(apply_yets_sigma_mm)
    return cov


def run_6_fake_data_closures_s235(
    Y_nom: np.ndarray,
    B_tot_vec: np.ndarray,
    cov_res: Mapping[str, Any],
    *,
    d_mc: np.ndarray | None = None,
    device: str = "cpu",
    pull_tol: float = 0.6,
) -> dict[str, Any]:
    """
    Stage 235 `6/6` genuinely out-of-model fake-data closure tests (`|pull| < 0.6 sigma`)
    powered by `solve_kkt_projected_newton_toys_s235`!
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
    m_reco = int(Y_sub.shape[0])
    n_obs_list = []
    for _mname, (mu_true, smear_eps) in models.items():
        Y_alt = Y_sub.copy()
        if m_reco >= 3 and abs(smear_eps) > 0.0:
            s_abs = abs(smear_eps)
            Y_shift = (
                (1.0 - s_abs) * Y_sub
                + 0.5 * s_abs * np.roll(Y_sub, 1, axis=0)
                + 0.5 * s_abs * np.roll(Y_sub, -1, axis=0)
            )
            c0 = np.sum(Y_sub, axis=0)
            c1 = np.maximum(np.sum(Y_shift, axis=0), 1e-15)
            Y_alt = Y_shift * (c0 / c1)[None, :]
        n_obs_list.append(B_arr + Y_alt @ mu_true[active_idx])
    n_obs_rows = np.vstack(n_obs_list)

    fit_res = solve_kkt_projected_newton_toys_s235(
        Y_nom,
        B_tot_vec,
        cov_res,
        n_toys=len(models),
        tol_kkt=1e-10,
        d_mc=d_mc,
        tau_reg=float(cov_res.get("tau_star", 0.0)),
        device=device,
        n_obs_override=n_obs_rows,
    )

    by_model: dict[str, dict[str, Any]] = {}
    all_ok = True
    max_abs_pull = 0.0
    for idx, (mname, (mu_true, smear_eps)) in enumerate(models.items()):
        mu_hat = fit_res["mu_hat_all"][:, idx]
        S_true = float(den_id @ mu_true[active_idx])
        S_hat = float(den_id @ mu_hat)
        pull = (S_hat - S_true) / sig_S
        rel_bias_pct = 100.0 * (S_hat - S_true) / max(S_true, 1e-12)
        ok_m = bool(abs(pull) < float(pull_tol) and float(fit_res["kkt_inf"][idx]) <= 1e-8)
        all_ok &= ok_m
        max_abs_pull = max(max_abs_pull, abs(pull))
        by_model[mname] = {
            "smear_eps": float(smear_eps),
            "S_true": S_true,
            "S_hat": S_hat,
            "rel_bias_pct": rel_bias_pct,
            "pull_sigma": float(pull),
            "kkt_inf": float(fit_res["kkt_inf"][idx]),
            "passed": ok_m,
        }

    return {
        "n_models": len(models),
        "n_passed": int(sum(1 for v in by_model.values() if v["passed"])),
        "all_6_passed": bool(all_ok),
        "max_abs_pull_sigma": float(max_abs_pull),
        "pull_tol_sigma": float(pull_tol),
        "tau_reg_used": float(cov_res.get("tau_star", 0.0)),
        "by_model": by_model,
    }


def evaluate_era_a_exact_grl_closure_s235(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    rule: S231SchemeRule,
    pred_by_cat_2224: Mapping[str, tuple[float, float]],
    *,
    scores_data: Mapping[str, np.ndarray] | None = None,
    use_mod2_views: bool = False,
    split_cat_a_gold_silver: bool = False,
    rho_gold_min: float = RHO_INFO_GOLD_MIN_S235,
    apply_calo_veto: bool = False,
    pred_by_subera_cat_a: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Exact-GRL Era-A (`186.1753 fb^-1`) closure using Stage 235 `partition_cat_a_gold_silver_s235`
    (`rho_info >= 0.78 & p_q_cert >= 0.95` + counterfactual `f_info_m27_equiv` diagnostic)
    and fail-closed `NoRedQBlindingGuard-v3.2`.
    """
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label=f"s235_era_a_closure:{rule.rule_id}",
        allow_inert_s231_storage=True,
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "lumi_era_a_fb": ERA_A_TOTAL_LUMI_FB_EXACT,
            "exact_grl_subera_lumi_fb": dict(ERA_A_SUBERA_LUMI_FB_EXACT),
            "categories": {},
            "by_subera": {},
            "all_key_cats_within_2sigma": False,
            "all_5_suberas_within_2sigma": False,
        }

    run = np.asarray(data_sample["run"], dtype=np.int64)
    flags = np.asarray(data_sample["flags_s231"], dtype=np.uint32)
    n = int(run.size)
    valid_bcid = NoRedQBlindingGuardV32.filter_valid_bcid_mask(data_sample, n)
    is_data_coll = (
        valid_bcid
        & ((flags & np.uint32(FLAG_IS_MC)) == 0)
        & ((flags & np.uint32(FLAG_IS_COLL)) != 0)
    )
    not_cr_stream = (
        (~np.isin(np.asarray(data_sample["stream_tag"], dtype=np.int64), (2, 3, 4)))
        if "stream_tag" in data_sample
        else np.ones(n, dtype=bool)
    )
    masks = eval_scheme_masks(
        data_sample, rule, scores_data, is_data=True, use_mod2_views_if_default=use_mod2_views
    )

    m_2526_sr = is_data_coll & not_cr_stream & (run > MAX_UNBLINDED_RUN_2224) & masks["any_sr"]
    n_2526_sr = int(np.count_nonzero(m_2526_sr))
    if n_2526_sr != 0:
        raise RuntimeError(
            f"BLINDING ABORT [s235_era_a_closure:{rule.rule_id}]: found {n_2526_sr} 2025-2026 SR rows!"
        )

    m_era_a = is_data_coll & not_cr_stream & (run <= MAX_UNBLINDED_RUN_2224) & (run != EXCLUDED_RUN_8248)
    cat_a_raw = masks["cat_a"]
    cat_h_mask = np.zeros(n, dtype=bool)
    if apply_calo_veto:
        _, is_cat_h_d = compute_calo_over_p_mask_s233(data_sample)
        cat_h_mask = cat_a_raw & is_cat_h_d
        cat_a_eff = cat_a_raw & (~is_cat_h_d)
    else:
        cat_a_eff = cat_a_raw

    obs_counts: dict[str, int] = {
        "Cat-A": int(np.count_nonzero(m_era_a & cat_a_eff)),
        "Cat-B1": int(np.count_nonzero(m_era_a & masks["cat_b1"])),
        "Cat-B2": int(np.count_nonzero(m_era_a & masks["cat_b2"])),
        "Inclusive_C2": int(np.count_nonzero(m_era_a & masks["any_sr"])),
    }
    if apply_calo_veto:
        obs_counts["Cat-H"] = int(np.count_nonzero(m_era_a & cat_h_mask))

    part_gs = None
    if split_cat_a_gold_silver:
        part_gs = partition_cat_a_gold_silver_s235(
            data_sample, scores_data, cat_a_eff, rho_gold_min=rho_gold_min
        )
        obs_counts["Cat-A1"] = int(np.count_nonzero(m_era_a & part_gs["cat_a1"]))
        obs_counts["Cat-A2"] = int(np.count_nonzero(m_era_a & part_gs["cat_a2"]))
        assert obs_counts["Cat-A1"] + obs_counts["Cat-A2"] == obs_counts["Cat-A"]

    categories: dict[str, dict[str, Any]] = {}
    for cname, n_obs in obs_counts.items():
        pred, sig_pred = pred_by_cat_2224.get(cname, (float("nan"), float("nan")))
        p_f, s_f = float(pred), float(sig_pred)
        if math.isfinite(p_f) and p_f > 0.0 and math.isfinite(s_f) and s_f >= 0.0:
            pull = baker_cousins_pull(float(n_obs), p_f, s_f * s_f)
            ratio = float(n_obs) / p_f
            ok2 = bool(abs(pull) < 2.0)
        else:
            pull, ratio, ok2 = float("nan"), float("nan"), False
        categories[cname] = {
            "n_obs": n_obs,
            "pred_sb": p_f,
            "sigma_pred": s_f,
            "ratio_obs_pred": ratio,
            "pull_sigma": pull,
            "within_2sigma": ok2,
        }

    denom_d = obs_counts["Cat-A"] + obs_counts["Cat-B1"]
    f43_data = float(obs_counts["Cat-A"]) / float(denom_d) if denom_d > 0 else float("nan")
    p_a = float(pred_by_cat_2224.get("Cat-A", (0.0, 0.0))[0])
    p_b1 = float(pred_by_cat_2224.get("Cat-B1", (0.0, 0.0))[0])
    f43_mc = p_a / (p_a + p_b1) if (p_a + p_b1) > 0.0 else float("nan")

    by_subera: dict[str, dict[str, Any]] = {}
    chi2_sub = 0.0
    n_sub_valid = 0
    all_sub_ok = True
    for ename, r_lo, r_hi, lumi_e in ERA_A_RUN_SLICES_S233:
        m_e = m_era_a & (run >= r_lo) & (run < r_hi)
        na_e = int(np.count_nonzero(m_e & cat_a_eff))
        nb1_e = int(np.count_nonzero(m_e & masks["cat_b1"]))
        nb2_e = int(np.count_nonzero(m_e & masks["cat_b2"]))
        f43_e = float(na_e) / float(na_e + nb1_e) if (na_e + nb1_e) > 0 else float("nan")
        rec_e: dict[str, Any] = {
            "lumi_fb_exact": float(lumi_e),
            "n_obs_cat_a": na_e,
            "n_obs_cat_b1": nb1_e,
            "n_obs_cat_b2": nb2_e,
            "f_4_given_3_data": f43_e,
        }
        if part_gs is not None:
            na1_e = int(np.count_nonzero(m_e & part_gs["cat_a1"]))
            na2_e = int(np.count_nonzero(m_e & part_gs["cat_a2"]))
            rec_e["n_obs_cat_a1"] = na1_e
            rec_e["n_obs_cat_a2"] = na2_e
            rec_e["cat_a2_frac_pct"] = (100.0 * na2_e / na_e) if na_e > 0 else float("nan")
        if pred_by_subera_cat_a is not None and ename in pred_by_subera_cat_a:
            pe, se = pred_by_subera_cat_a[ename]
            if math.isfinite(pe) and pe > 0.0 and math.isfinite(se) and se >= 0.0:
                pull_e = baker_cousins_pull(float(na_e), float(pe), float(se) ** 2)
                rec_e["pred_cat_a"] = float(pe)
                rec_e["sigma_cat_a"] = float(se)
                rec_e["pull_cat_a_sigma"] = float(pull_e)
                rec_e["within_2sigma"] = bool(abs(pull_e) < 2.0)
                chi2_sub += pull_e * pull_e
                n_sub_valid += 1
                all_sub_ok &= bool(abs(pull_e) < 2.0)
        by_subera[ename] = rec_e

    key_cats = ["Cat-A", "Cat-B1", "Inclusive_C2"]
    if split_cat_a_gold_silver:
        key_cats.extend(["Cat-A1", "Cat-A2"])
    key_cats_ok = all(bool(categories[c]["within_2sigma"]) for c in key_cats if c in categories)

    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "rule_id": rule.rule_id,
        "lumi_era_a_fb": ERA_A_TOTAL_LUMI_FB_EXACT,
        "exact_grl_subera_lumi_fb": dict(ERA_A_SUBERA_LUMI_FB_EXACT),
        "n_obs_2224": obs_counts["Inclusive_C2"],
        "n_obs_cat_a": obs_counts["Cat-A"],
        "n_obs_cat_a1": obs_counts.get("Cat-A1"),
        "n_obs_cat_a2": obs_counts.get("Cat-A2"),
        "n_obs_cat_b1": obs_counts["Cat-B1"],
        "n_obs_cat_b2": obs_counts["Cat-B2"],
        "f_4_given_3_data": f43_data,
        "f_4_given_3_mc": f43_mc,
        "categories": categories,
        "by_subera": by_subera,
        "partition_mode": None if part_gs is None else part_gs["partition_mode"],
        "counterfactual_m27_equiv_diag": None if part_gs is None else part_gs["counterfactual_m27_equiv_diag"],
        "subera_chi2_ndof": (chi2_sub / max(n_sub_valid - 1, 1)) if n_sub_valid >= 2 else float("nan"),
        "n_suberas_evaluated": n_sub_valid,
        "all_5_suberas_within_2sigma": bool(n_sub_valid == 5 and all_sub_ok),
        "all_key_cats_within_2sigma": key_cats_ok,
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Stage 235 Scheme Re-Integration (`reintegrate_scheme_s235`)
# ---------------------------------------------------------------------------

def reintegrate_scheme_s235(
    s231_bundle: Mapping[str, Any],
    overlays_by_sample: Mapping[str, Mapping[str, np.ndarray]] | None,
    *,
    scheme_tag: str = "M10-Opt",
    base_scheme: str = "C2",
    field_grid: Any = None,
    n_toys: int = 1000,
    device: str = "auto",
    verify_frozen_timing: bool = True,
    s235_syst_templates_by_ntr: Mapping[int, Mapping[str, np.ndarray]] | None = None,
    s235_align_params: Mapping[str, Any] | None = None,
    gate_p1_decision: Mapping[str, Any] | None = None,
    cat_id_encoding: str = "s232_0_3",
    rho_gold_min: float = RHO_INFO_GOLD_MIN_S235,
    sigma_mig_a1a2_override: float | None = None,
    allow_parametric_systs: bool = False,
    allow_unmatched_bkg_mc_r0: bool = False,
    sample_coverage_policy: Mapping[str, str] | None = None,
    m10_apply_calo_veto_in_unfolding: bool = False,
) -> dict[str, Any]:
    """
    Re-integrate one Stage 235 scheme (`R0`, `92edaf0d-Bi`, `S232-Opt`, `M8-Math`,
    `M9-Hybrid`, `M10-Opt`) end-to-end with ALL THREE CURES enabled!
    """
    t0 = time.perf_counter()
    canon_tag = canonicalize_s233_scheme_tag(scheme_tag)
    manifest = s231_bundle["manifest"]
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=s231_bundle["samples"].get("data"),
        manifest=manifest,
        label=f"s235_reintegrate_pre:{canon_tag}",
        allow_inert_s231_storage=True,
    )

    cov_policy = dict(DEFAULT_S233_SAMPLE_COVERAGE_POLICY)
    if sample_coverage_policy:
        cov_policy.update({str(k): str(v) for k, v in sample_coverage_policy.items()})

    ov_map = overlays_by_sample or {}
    if canon_tag != "R0":
        if "genie" not in ov_map or not ov_map["genie"]:
            raise RuntimeError(f"REINTEGRATION ABORT [{canon_tag}]: missing required 'genie' Stage 235 overlay!")
        if ("data" in s231_bundle["samples"]) and len(s231_bundle["samples"]["data"].get("uid64", ())) > 0:
            if "data" not in ov_map or not ov_map["data"]:
                raise RuntimeError(f"REINTEGRATION ABORT [{canon_tag}]: bundle has 'data' sample but 'data' overlay is missing!")
        if not allow_unmatched_bkg_mc_r0:
            missing_bkg = [
                sn for sn, sa in s231_bundle["samples"].items()
                if sn not in ("genie", "data")
                and len(sa.get("uid64", ())) > 0
                and cov_policy.get(sn, "strict_100pct") not in ("regenerated_standalone_r0", "regenerated_or_r0")
                and (sn not in ov_map or not ov_map[sn])
            ]
            if missing_bkg:
                raise RuntimeError(
                    f"REINTEGRATION ABORT [{canon_tag}]: non-empty background MC sample(s) {missing_bkg} lack overlays!"
                )

    spliced_samples: dict[str, dict[str, np.ndarray]] = {}
    spliced_scores: dict[str, dict[str, np.ndarray]] = {}
    splice_audits: dict[str, dict[str, Any]] = {}

    for sname, s_arrs in s231_bundle["samples"].items():
        s_sc = s231_bundle.get("scores", {}).get(sname)
        ov = ov_map.get(sname)
        pol = cov_policy.get(sname, "strict_100pct")
        if canon_tag == "R0" or ov is None:
            sp_arrs, sp_sc, aud = splice_s235_into_s231_soa(
                s_arrs, None, scheme_tag="R0", s231_scores=s_sc, is_data=(sname == "data"), verify_immutability=True
            )
            aud["coverage_policy"] = pol
        elif pol in ("regenerated_standalone_r0", "regenerated_or_r0"):
            assert_gate_a2_noredq_s233(charge_mode="q_raw", names=list(ov.keys()), label=f"regenerated_audit:{sname}")
            sp_arrs, sp_sc, aud = splice_s235_into_s231_soa(
                s_arrs, None, scheme_tag="R0", s231_scores=s_sc, is_data=False, verify_immutability=True
            )
            aud["mode"] = "regenerated_independent_seed_r0_passthrough"
            aud["coverage_policy"] = pol
        else:
            ov_use: Mapping[str, np.ndarray] = ov
            excl_runs: tuple[int, ...] = ()
            if pol == "strict_100pct":
                if sname == "nh":
                    excl_runs = (CALONU_NH_RUN_ID,)
                    if "run" in ov and bool(np.any(np.asarray(ov["run"], dtype=np.int64) == CALONU_NH_RUN_ID)):
                        ov_use = _filter_overlay_by_row_mask(ov, np.asarray(ov["run"], dtype=np.int64) != CALONU_NH_RUN_ID)
                exp_act = _compute_expected_active_mask_s233(s_arrs, is_data=(sname == "data"), excluded_runs=excl_runs)
            elif pol == "strict_era_a_tol":
                exp_act = _compute_expected_active_mask_s233(
                    s_arrs, is_data=(sname == "data"), excluded_runs=SKIPPED_CORRUPT_ERA_A_RUNS
                )
            elif pol == "stratified_subset":
                exp_act = None
            else:
                raise ValueError(f"Unknown coverage policy {pol!r} for sample {sname!r}")
            sp_arrs, sp_sc, aud = splice_s235_into_s231_soa(
                s_arrs,
                ov_use,
                scheme_tag=canon_tag,
                s231_scores=s_sc,
                is_data=(sname == "data"),
                cat_id_encoding=cat_id_encoding,
                expected_active_mask=exp_act,
                verify_immutability=True,
            )
            aud["coverage_policy"] = pol
        spliced_samples[sname] = sp_arrs
        if sp_sc:
            spliced_scores[sname] = sp_sc
        splice_audits[sname] = aud

    spliced_bundle = {
        "manifest": manifest,
        "samples": spliced_samples,
        "streams": spliced_samples,
        "scores": spliced_scores,
        "calib": s231_bundle.get("calib", {}),
        "truth_denoms": s231_bundle.get("truth_denoms", {}),
        "bcid_ledger": s231_bundle.get("bcid_ledger", {}),
    }

    has_s235_cat = (
        canon_tag != "R0"
        and bool(splice_audits.get("genie", {}).get("s233_cat_id_updated", False))
        and "genie" in spliced_scores
        and "scheme_C2_cat_id" in spliced_scores["genie"]
    )
    is_prob_scheme = _is_prob_tracking_scheme_s233(canon_tag)
    is_gsf_scheme = canon_tag in ("M8-Math", "M9-Hybrid", "M10-Opt")
    is_ml_scheme = canon_tag in ("M9-Hybrid", "M10-Opt")
    is_m10 = canon_tag == "M10-Opt"

    rule = S231SchemeRule(
        rule_id=f"S235_{canon_tag}_{base_scheme}",
        scheme=base_scheme,
        n_planes_st0_min=(1 if (is_prob_scheme and has_s235_cat) else 2),
        n_hits_st0_min=(1 if (is_prob_scheme and has_s235_cat) else 4),
    )
    bkg_engine = S233Unified43STBkgEngine(
        spliced_bundle,
        field_grid=field_grid,
        device=device,
        use_s233_cat_id=has_s235_cat,
    )
    bkg_out = bkg_engine.evaluate_all_9_categories(rule, verify_frozen=verify_frozen_timing)

    calo_over_p_study = evaluate_calo_over_p_hadron_study_s233(
        spliced_samples,
        spliced_scores,
        rule,
        manifest,
        use_mod2_views=has_s235_cat,
    )

    # Blind CR_Prompt calibration of Cat-A1 <-> Cat-A2 migration sigma_mig_A1A2 (0 SR!)
    cr_a1a2_calib = calibrate_cr_prompt_a1a2_migration_s235(
        spliced_samples.get("data", {}),
        spliced_scores.get("data"),
        spliced_samples.get("fluka", {}),
        spliced_scores.get("fluka"),
        manifest,
        rule=rule,
        use_mod2_views=has_s235_cat,
        rho_gold_min=rho_gold_min,
    )
    sigma_mig_a1a2 = (
        float(sigma_mig_a1a2_override)
        if sigma_mig_a1a2_override is not None
        else float(cr_a1a2_calib["sigma_mig_a1a2"])
    )

    gn = spliced_samples.get("genie", {})
    if not gn or len(gn.get("t4_pz0", ())) == 0:
        raise RuntimeError(f"GENIE sample missing or empty during Stage 235 reintegration ({canon_tag})!")

    denoms = aggregate_truth_denoms_json(
        spliced_bundle["truth_denoms"], genie_arrs=gn, apply_p0013_era_b_scale=False
    )
    sc_g = spliced_scores.get("genie", {})
    n_gn = len(gn["t4_pz0"])
    w_gn = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
    era_gn = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(n_gn, dtype=np.int32)
    l_24no = ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] + ERA_A_SUBERA_LUMI_FB_EXACT["24post"]
    if np.any(era_gn == 3):
        w_gn_scaled = np.where(era_gn == 3, w_gn * P0013_ERA_B_SCALE, w_gn)
    else:
        f_e1_p13 = (l_24no + float(RUN25_26_TOTAL_FB) * P0013_ERA_B_SCALE) / (l_24no + float(RUN25_26_TOTAL_FB))
        w_gn_scaled = np.where(era_gn == 1, w_gn * f_e1_p13, w_gn)

    sk = np.asarray(gn["sample_kind"], dtype=np.int32)
    gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
    masks_gn = eval_scheme_masks(gn, rule, sc_g, is_data=False, use_mod2_views_if_default=has_s235_cat)

    apply_calo_veto = bool(is_m10 and m10_apply_calo_veto_in_unfolding)
    _, is_cat_h_gn = compute_calo_over_p_mask_s233(gn) if apply_calo_veto else (None, np.zeros(n_gn, dtype=bool))
    cat_a_gn_eff = masks_gn["cat_a"] & (~is_cat_h_gn) if apply_calo_veto else masks_gn["cat_a"]
    cat_h_gn_sr = masks_gn["cat_a"] & is_cat_h_gn if apply_calo_veto else np.zeros(n_gn, dtype=bool)
    has_altg4_gn = bool(np.any(sk == SAMPLE_GENIE_ALTG4))
    if has_altg4_gn:
        m_sr_active = cat_a_gn_eff | masks_gn["cat_b1"] | masks_gn["cat_b2"]
        masks_gn_novn = eval_scheme_masks(
            gn, rule, sc_g, is_data=False, apply_vn_veto=False, use_mod2_views_if_default=has_s235_cat
        )
        cat_a_novn_eff = masks_gn_novn["cat_a"] & (~is_cat_h_gn) if apply_calo_veto else masks_gn_novn["cat_a"]
        m_novn_sr_gn = m_sr_active | cat_a_novn_eff | masks_gn_novn["cat_b1"] | masks_gn_novn["cat_b2"]
    else:
        m_novn_sr_gn = np.zeros(n_gn, dtype=bool)
    m10_part_gn = partition_cat_a_gold_silver_s235(gn, sc_g, cat_a_gn_eff, rho_gold_min=rho_gold_min) if is_m10 else None
    use_split_a_unfold = bool(
        is_m10
        and m10_part_gn is not None
        and (m10_part_gn["n_cat_a1_gold"] > 0)
        and (m10_part_gn["n_cat_a2_silver"] > 0)
    )
    nh_f_tag = calo_over_p_study.get("nh_throughgoing", {}).get("frac_gt_thresh", float("nan"))
    nh_cat_a_surv = (1.0 - float(nh_f_tag)) if (apply_calo_veto and math.isfinite(float(nh_f_tag)) and 0.0 <= float(nh_f_tag) <= 1.0) else 1.0

    cal_c = spliced_bundle["calib"]

    def _compute_reco_bins(m_sel: np.ndarray, is_4st: bool, n_tr: int) -> np.ndarray:
        pfx = "t4_" if is_4st else "t3_"
        p0_m = np.asarray(gn[f"{pfx}p0"][m_sel], dtype=np.float64) + (0.0 if is_4st else PB_DEDX_GEV)
        if is_4st and is_gsf_scheme:
            q_use, _, sq_use = compute_gsf_charge_and_significance_s233(gn, sc_g, m_sel)
        else:
            q_use = gn[f"{pfx}charge"][m_sel]
            sq_use = sc_g["S_q_4st"][m_sel] if (is_4st and "S_q_4st" in sc_g) else None
        _, _, rbin = compute_los_rapidity_and_bins(
            gn[f"{pfx}x_vn"][m_sel], gn[f"{pfx}y_vn"][m_sel],
            gn[f"{pfx}x_v1"][m_sel], gn[f"{pfx}y_v1"][m_sel],
            p0_m, q_use, gn["run"][m_sel], gn["crossing_angle"][m_sel],
            n_truth_bins=n_tr,
            s_q=sq_use,
            sq_unsigned_thresh=rule.sq_unsigned_thresh,
            is_3st_fallback=(None if is_4st else np.ones(int(np.count_nonzero(m_sel)), dtype=bool)),
        )
        return rbin

    def _build_responses_ntr(n_tr: int, *, era_a_only: bool = False) -> dict[str, np.ndarray]:
        tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
        is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)
        m_extra = np.ones(n_gn, dtype=bool)
        w_era_vec = np.ones(n_gn, dtype=np.float64)
        if era_a_only:
            if np.any(era_gn == 3):
                m_extra &= era_gn <= 2
            else:
                f_24no_a = l_24no / (l_24no + float(RUN25_26_TOTAL_FB))
                w_era_vec = np.where(era_gn == 1, f_24no_a, 1.0)
        w_use = w_gn if era_a_only else w_gn_scaled

        def _mat(m_cat: np.ndarray, is_4st: bool) -> tuple[np.ndarray, np.ndarray]:
            Y_c = np.zeros((n_tr, n_tr), dtype=np.float64)
            V_c = np.zeros(n_tr, dtype=np.float64)
            m = m_cat & is_sig & m_extra & (w_use > 0.0)
            if not np.any(m):
                return Y_c, V_c
            rbin = _compute_reco_bins(m, is_4st, n_tr)
            ok = rbin >= 0
            wm = (w_use[m] * w_era_vec[m])[ok]
            np.add.at(Y_c, (rbin[ok], tbin[m][ok]), wm)
            np.add.at(V_c, rbin[ok], wm * wm)
            return Y_c, V_c

        if use_split_a_unfold and m10_part_gn is not None:
            Ya1, Va1 = _mat(m10_part_gn["cat_a1"], True)
            Ya2, Va2 = _mat(m10_part_gn["cat_a2"], True)
        else:
            Ya1, Va1 = _mat(cat_a_gn_eff, True)
            Ya2, Va2 = np.zeros((0, n_tr), dtype=np.float64), np.zeros(0, dtype=np.float64)
        Yh, _ = _mat(cat_h_gn_sr, True)
        Yb1, Vb1 = _mat(masks_gn["cat_b1"], False)
        Yb2, Vb2 = _mat(masks_gn["cat_b2"], False)
        return {"Ya1": Ya1, "Va1": Va1, "Ya2": Ya2, "Va2": Va2, "Yh": Yh, "Yb1": Yb1, "Vb1": Vb1, "Yb2": Yb2, "Vb2": Vb2}

    def _extract_bkg_ntr(n_tr: int) -> tuple[np.ndarray, ...]:
        Ba = np.zeros(n_tr, dtype=np.float64)
        Bb1 = np.zeros(n_tr, dtype=np.float64)
        Bb2 = np.zeros(n_tr, dtype=np.float64)
        Vba = np.zeros(n_tr, dtype=np.float64)
        Vbb1 = np.zeros(n_tr, dtype=np.float64)
        Vbb2 = np.zeros(n_tr, dtype=np.float64)
        Vsyst_b2 = 0.0
        for sc_k, tgt_y, tgt_v in (("Cat-A", Ba, Vba), ("Cat-B1", Bb1, Vbb1), ("Cat-B2", Bb2, Vbb2)):
            if sc_k in bkg_out["by_scope"]:
                for bname, res in bkg_out["by_scope"][sc_k].items():
                    scale_b = nh_cat_a_surv if (sc_k == "Cat-A" and bname == "B_nh" and apply_calo_veto) else 1.0
                    tgt_y += scale_b * (res.yield_35 if n_tr == 35 else res.yield_30)
                    tgt_v += (scale_b ** 2) * (res.var_mc_35 if n_tr == 35 else res.var_mc_30)
                    if sc_k == "Cat-B2":
                        Vsyst_b2 += float(np.sum(res.var_syst_35 if n_tr == 35 else res.var_syst_30))
        return Ba, Bb1, Bb2, Vba, Vbb1, Vbb2, Vsyst_b2

    ap_cfg = s235_align_params or {}
    sag_cfg = ap_cfg.get("s2_internal_roty_sagitta", {}) if isinstance(ap_cfg.get("s2_internal_roty_sagitta"), Mapping) else {}
    rec_anch = sag_cfg.get("recommended_syst_anchors_mrad", {}) if isinstance(sag_cfg.get("recommended_syst_anchors_mrad"), Mapping) else {}
    s123_24 = float(ap_cfg.get("s123_roty_mrad_2024", rec_anch.get("2024", 6.86)))
    s123_2526 = float(ap_cfg.get("s123_roty_mrad_2025_26", rec_anch.get("2025", 11.94)))

    t_extrap_max_ns = _parse_timing_extrap_max_ns(cal_c.get("timing_4st_extrap_shift_ns"))
    t_extrap_rel = max(0.001, 0.003 * t_extrap_max_ns / 0.005) if t_extrap_max_ns is not None else 0.003
    t43_priors = _parse_theta43_priors(
        cal_c.get("s233_theta_43_prior_delta", cal_c.get("s232_theta_43_prior_delta", cal_c.get("theta_43_prior_delta")))
    )
    eps_tbl = _parse_ift_eff_7x6(
        cal_c.get("s233_ift_layer_eff_data_mc", cal_c.get("s232_ift_layer_eff_data_mc", cal_c.get("ift_layer_eff_data_mc")))
    )
    align_m2_ov = cal_c.get("ift_align_4r16_model2_mm") if isinstance(cal_c.get("ift_align_4r16_model2_mm"), Mapping) else None

    thin_nh_min = 2 if is_prob_scheme else 4
    thin_np_min = 1 if is_prob_scheme else 2

    xsec_by_ntr: dict[int, dict[str, Any]] = {}
    cov_flag_35: dict[str, Any] | None = None
    null_g4_target_35: dict[str, Any] | None = None

    try:
        for n_tr in (35, 30):
            den_tot = denoms[f"den_tot_{n_tr}"]
            den_box = denoms[f"den_box_{n_tr}"]
            den_lead = denoms[f"den_lead_{n_tr}"]
            resp = _build_responses_ntr(n_tr, era_a_only=False)
            Ya1, Va1, Ya2, Va2 = resp["Ya1"], resp["Va1"], resp["Ya2"], resp["Va2"]
            Yb1, Vb1, Yb2, Vb2 = resp["Yb1"], resp["Vb1"], resp["Yb2"], resp["Vb2"]
            Ba, Bb1, Bb2, Vba, Vbb1, Vbb2, _ = _extract_bkg_ntr(n_tr)

            if use_split_a_unfold and Ya2.shape[0] == n_tr:
                s1 = np.sum(Ya1, axis=1)
                s2 = np.sum(Ya2, axis=1)
                f1 = np.where((s1 + s2) > 1e-15, s1 / np.maximum(s1 + s2, 1e-15), 0.5)
                Ba1, Ba2 = Ba * f1, Ba * (1.0 - f1)
                Vba1, Vba2 = Vba * f1, Vba * (1.0 - f1)
                d_mc_all = np.concatenate([Va1 + Vba1, Va2 + Vba2, Vb1 + Vbb1, Vb2 + Vbb2])
            else:
                Ba1, Ba2 = Ba, None
                d_mc_all = np.concatenate([Va1 + Vba, Vb1 + Vbb1, Vb2 + Vbb2])

            tpls: dict[str, np.ndarray] = dict((s235_syst_templates_by_ntr or {}).get(n_tr, {}))
            tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
            is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)

            if "IFT_LayerEff_DM" not in tpls and eps_tbl is not None and "t4_hit_set" in gn and "period_id" in gn:
                m_ca = cat_a_gn_eff & is_sig & (w_gn_scaled > 0.0)
                if np.any(m_ca):
                    hs_ca = np.asarray(gn["t4_hit_set"][m_ca], dtype=np.uint32)
                    if not np.any(((hs_ca >> np.uint32(18)) & np.uint32(0x3F)) != 0):
                        raise RuntimeError(f"IFT HIT-SET BIT LAYOUT ERROR [{canon_tag}]: zero bits 18..23!")
                    w_th = apply_ift_bitmask_thinning_weights(
                        hs_ca, gn["period_id"][m_ca], eps_tbl, n_planes_min=thin_np_min, n_hits_min=thin_nh_min
                    )
                    rb_ca = _compute_reco_bins(m_ca, True, n_tr)
                    ok_c = rb_ca >= 0
                    y_th = np.bincount(rb_ca[ok_c], weights=(w_gn_scaled[m_ca][ok_c] * (w_th[ok_c] - 1.0)), minlength=n_tr)
                    j_ift = np.concatenate([y_th, np.zeros(n_tr), np.zeros(n_tr)])
                    tpls["IFT_LayerEff_DM"] = j_ift
                    tpls["IFT_HitEff"] = j_ift

            if "Flux_4D" not in tpls and all(k in cal_c for k in ("flux4d_ratio_grid", "flux4d_ln_e_edges", "flux4d_r_edges")):
                e_nu_k = "truth_E_nu_gev" if "truth_E_nu_gev" in gn else ("truth_e_nu_gev" if "truth_e_nu_gev" in gn else None)
                if "truth_nu_pdg" in gn and e_nu_k is not None:
                    vr_g = np.asarray(gn["truth_vr_mm"], dtype=np.float64) if "truth_vr_mm" in gn else np.zeros(n_gn, dtype=np.float64)
                    w_f4 = eval_flux_4d_truth_reweight(
                        gn["truth_nu_pdg"], gn[e_nu_k], vr_g, era_gn,
                        np.asarray(cal_c["flux4d_ratio_grid"], dtype=np.float64),
                        np.asarray(cal_c["flux4d_ln_e_edges"], dtype=np.float64),
                        np.asarray(cal_c["flux4d_r_edges"], dtype=np.float64),
                    )
                    j_f4_parts = []
                    for m_c, is4 in ((cat_a_gn_eff, True), (masks_gn["cat_b1"], False), (masks_gn["cat_b2"], False)):
                        mc_f = m_c & is_sig & (w_gn_scaled > 0.0)
                        if np.any(mc_f):
                            rb_f = _compute_reco_bins(mc_f, is4, n_tr)
                            ok_f = rb_f >= 0
                            j_f4_parts.append(np.bincount(rb_f[ok_f], weights=(w_gn_scaled[mc_f][ok_f] * (w_f4[mc_f][ok_f] - 1.0)), minlength=n_tr))
                        else:
                            j_f4_parts.append(np.zeros(n_tr, dtype=np.float64))
                    tpls["Flux_4D"] = np.concatenate(j_f4_parts)

            # Cure 2: Conservation-preserving James-Stein EB AltG4 + 4-List SVD across ALL categories!
            altg4_eb_diag: dict[str, Any] = {"status": "not_evaluated_no_altg4_in_bundle"}
            altg4_svd_nuis: list[tuple[str, str, np.ndarray]] = []
            altg4_evaluated = False
            altg4_worst_vec: np.ndarray | None = None
            if use_split_a_unfold and m10_part_gn is not None and Ya2.shape[0] == n_tr and Ba2 is not None:
                cat_specs_all = (
                    (m10_part_gn["cat_a1"], np.sum(Ya1, axis=1), Ba1, True),
                    (m10_part_gn["cat_a2"], np.sum(Ya2, axis=1), Ba2, True),
                    (masks_gn["cat_b1"], np.sum(Yb1, axis=1), Bb1, False),
                    (masks_gn["cat_b2"], np.sum(Yb2, axis=1), Bb2, False),
                )
            else:
                cat_specs_all = (
                    (cat_a_gn_eff, np.sum(Ya1, axis=1), Ba1, True),
                    (masks_gn["cat_b1"], np.sum(Yb1, axis=1), Bb1, False),
                    (masks_gn["cat_b2"], np.sum(Yb2, axis=1), Bb2, False),
                )
            active_cat_mask_ntr = np.vstack([
                (cs[1] + np.asarray(cs[2], dtype=np.float64)) > 1e-12 for cs in cat_specs_all
            ])
            if n_tr == 35:
                null_g4_target_35 = {
                    "y_cats": [cs[1].tolist() for cs in cat_specs_all],
                    "active_cat_mask": active_cat_mask_ntr.tolist(),
                }

            if has_altg4_gn:
                m_a4_all = (sk == SAMPLE_GENIE_ALTG4) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr) & (w_gn_scaled > 0.0)
                rn_gn = np.asarray(gn["run"], dtype=np.int64) if "run" in gn else np.zeros(n_gn, dtype=np.int64)
                n_cs = len(cat_specs_all)
                y_nom_map: dict[str, list[np.ndarray]] = {}
                v_nom_map: dict[str, list[np.ndarray]] = {}
                y_alt_map: dict[str, list[np.ndarray]] = {}
                v_alt_map: dict[str, list[np.ndarray]] = {}
                era_truth_norm_scales: dict[str, dict[str, float]] = {}
                no_vn_tracking_eff_shift_pct: dict[str, float] = {}
                used_eras_set: set[int] = set()
                excluded_era2 = False
                all_eras_td_ok = True
                any_era_pooled = False

                # Unfiltered fiducial CC numu truth denominators from truth_denoms["by_dataset_run"]
                # (NEVER divide by reco-pre-gated `gn` rows!)
                bdr_td = (
                    spliced_bundle["truth_denoms"].get("by_dataset_run", {})
                    if isinstance(spliced_bundle.get("truth_denoms"), Mapping)
                    else {}
                )
                bin_key_td = "bin35" if n_tr == 35 else "bin30"
                unfilt_den_by_sk_run: dict[tuple[int, int], float] = {}
                if isinstance(bdr_td, Mapping) and bdr_td:
                    for k_dr, rec_td in bdr_td.items():
                        if not isinstance(rec_td, Mapping) or bin_key_td not in rec_td:
                            continue
                        parts_td = str(k_dr).split(":")
                        sk_td = rec_td.get("sample_kind")
                        rn_td = rec_td.get("run")
                        if sk_td is None and len(parts_td) == 3:
                            try:
                                sk_td = int(parts_td[0])
                            except ValueError:
                                sk_td = None
                        if rn_td is None and len(parts_td) == 3:
                            try:
                                rn_td = int(parts_td[2])
                            except ValueError:
                                rn_td = None
                        if sk_td is None or rn_td is None:
                            continue
                        key_sr = (int(sk_td), int(rn_td))
                        if key_sr[0] not in (int(SAMPLE_GENIE_NOM), int(SAMPLE_GENIE_HS100), int(SAMPLE_GENIE_ALTG4)):
                            continue
                        den_sum = float(np.sum(np.asarray(rec_td[bin_key_td], dtype=np.float64)))
                        if math.isfinite(den_sum) and den_sum > 0.0:
                            unfilt_den_by_sk_run[key_sr] = unfilt_den_by_sk_run.get(key_sr, 0.0) + den_sum

                for g4_name in ALTG4_PHYSICS_LISTS:
                    y_alt_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(n_cs)]
                    v_alt_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(n_cs)]
                    y_nom_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(n_cs)]
                    v_nom_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(n_cs)]
                    era_scales_g: dict[str, float] = {}
                    y_novn_nom_g = 0.0
                    y_novn_alt_g = 0.0

                    avail_eras: list[int] = []
                    for _ek, trips in ALTG4_TRIPLETS_BY_ERA.items():
                        nr, ar = trips["FTFP_BERT"], trips.get(g4_name)
                        if ar is None:
                            continue
                        if (
                            all(bool(np.any(is_sig & (w_gn_scaled > 0.0) & (rn_gn == r_n))) for r_n in nr)
                            and all(bool(np.any(m_a4_all & (rn_gn == r_a))) for r_a in ar)
                        ):
                            avail_eras.append(int(_ek))

                    # Option A: exclude production-mismatched Era 2 (s0015 vs master_dev)
                    # whenever clean matched Era 0 / Era 1 are present.
                    clean_eras = [ek for ek in avail_eras if ek in (0, 1)]
                    if clean_eras:
                        selected_eras = clean_eras
                        if 2 in avail_eras:
                            excluded_era2 = True
                    else:
                        selected_eras = avail_eras

                    n_ok_e = 0
                    for _ek in selected_eras:
                        trips = ALTG4_TRIPLETS_BY_ERA[_ek]
                        nr, ar = trips["FTFP_BERT"], trips[g4_name]
                        m_ne = is_sig & np.isin(rn_gn, nr) & (w_gn_scaled > 0.0)
                        m_ae = m_a4_all & np.isin(rn_gn, ar)

                        # Compute exact per-era unfiltered truth-level weighted denominator ratio
                        wn_den_e = 0.0
                        wa_den_e = 0.0
                        td_runs_ok = True
                        for r_n in nr:
                            r_ni = int(r_n)
                            rn_wden = 0.0
                            for sk_n in (int(SAMPLE_GENIE_NOM), int(SAMPLE_GENIE_HS100)):
                                d_raw_n = unfilt_den_by_sk_run.get((sk_n, r_ni), 0.0)
                                if d_raw_n > 0.0:
                                    m_rn_sk = is_sig & (sk == sk_n) & (rn_gn == r_ni) & (w_gn_scaled > 0.0)
                                    if bool(np.any(m_rn_sk)):
                                        rn_wden += float(np.mean(w_gn_scaled[m_rn_sk])) * d_raw_n
                            if rn_wden <= 1e-12:
                                td_runs_ok = False
                                break
                            wn_den_e += rn_wden
                        if td_runs_ok:
                            for r_a in ar:
                                r_ai = int(r_a)
                                d_raw_a = unfilt_den_by_sk_run.get((int(SAMPLE_GENIE_ALTG4), r_ai), 0.0)
                                if d_raw_a <= 0.0:
                                    td_runs_ok = False
                                    break
                                m_ra_sk = m_a4_all & (rn_gn == r_ai)
                                if not bool(np.any(m_ra_sk)):
                                    td_runs_ok = False
                                    break
                                wa_den_e += float(np.mean(w_gn_scaled[m_ra_sk])) * d_raw_a

                        if td_runs_ok and wn_den_e > 1e-12 and wa_den_e > 1e-12:
                            scale_e = float(wn_den_e / wa_den_e)
                            era_td_ok = math.isfinite(scale_e) and scale_e > 0.0
                            if not era_td_ok:
                                scale_e = 1.0
                        else:
                            scale_e = 1.0
                            era_td_ok = False

                        all_eras_td_ok = all_eras_td_ok and era_td_ok
                        any_era_pooled = True
                        n_ok_e += 1
                        used_eras_set.add(int(_ek))
                        era_scales_g[str(_ek)] = float(scale_e)
                        y_novn_nom_g += float(np.sum(w_gn_scaled[m_novn_sr_gn & m_ne]))
                        y_novn_alt_g += float(np.sum(w_gn_scaled[m_novn_sr_gn & m_ae])) * scale_e
                        for ci, (m_c, _yt_c, _bt_c, is4) in enumerate(cat_specs_all):
                            if np.any(m_c & m_ae):
                                rba = _compute_reco_bins(m_c & m_ae, is4, n_tr)
                                oka = rba >= 0
                                wa = w_gn_scaled[m_c & m_ae][oka]
                                wa_norm = wa * scale_e
                                y_alt_p[ci] += np.bincount(rba[oka], weights=wa_norm, minlength=n_tr)
                                v_alt_p[ci] += np.bincount(rba[oka], weights=wa_norm * wa_norm, minlength=n_tr)
                            if np.any(m_c & m_ne):
                                rbn = _compute_reco_bins(m_c & m_ne, is4, n_tr)
                                okn = rbn >= 0
                                wn = w_gn_scaled[m_c & m_ne][okn]
                                y_nom_p[ci] += np.bincount(rbn[okn], weights=wn, minlength=n_tr)
                                v_nom_p[ci] += np.bincount(rbn[okn], weights=wn * wn, minlength=n_tr)
                    if n_ok_e > 0:
                        y_nom_map[g4_name] = y_nom_p
                        v_nom_map[g4_name] = v_nom_p
                        y_alt_map[g4_name] = y_alt_p
                        v_alt_map[g4_name] = v_alt_p
                        era_truth_norm_scales[g4_name] = era_scales_g
                        novn_shift = (
                            100.0 * (y_novn_alt_g / y_novn_nom_g - 1.0)
                            if y_novn_nom_g > 1e-12
                            else 0.0
                        )
                        no_vn_tracking_eff_shift_pct[g4_name] = (
                            float(novn_shift) if math.isfinite(novn_shift) else 0.0
                        )

                if y_nom_map and y_alt_map:
                    eb_out = compute_altg4_eb_svd_templates_s235(
                        y_nom_map,
                        v_nom_map,
                        y_alt_map,
                        v_alt_map,
                        y_target_by_cat=[cs[1] for cs in cat_specs_all],
                        active_cat_mask=active_cat_mask_ntr,
                    )
                    altg4_evaluated = True
                    altg4_svd_nuis = eb_out["svd_nuisances"]
                    altg4_worst_vec = eb_out["worst_list_vec"]
                    truth_norm_ok = bool(all_eras_td_ok and any_era_pooled)
                    used_eras = sorted(used_eras_set)
                    altg4_eb_diag = {
                        "active_lists": eb_out["active_lists"],
                        "n_svd_modes": len(altg4_svd_nuis),
                        "singular_values": eb_out["singular_values"],
                        "max_abs_sum_dp": eb_out["max_abs_sum_dp"],
                        "max_rel_sum_delta_resid": eb_out["max_rel_sum_delta_resid"],
                        "cov_reconstruction_err": eb_out["cov_reconstruction_err"],
                        "worst_list_name": eb_out["worst_list_name"],
                        "worst_list_net_rel_pct": eb_out["worst_list_net_rel_pct"],
                        "worst_list_l2_name": eb_out.get("worst_list_l2_name"),
                        "worst_list_l2_norm": eb_out.get("worst_list_l2_norm"),
                        "era2_s0015_vs_master_dev_excluded": bool(excluded_era2),
                        "eras_used": used_eras,
                        "truth_norm_applied": truth_norm_ok,
                        "era_truth_norm_scales": era_truth_norm_scales,
                        "no_vn_tracking_eff_shift_pct": no_vn_tracking_eff_shift_pct,
                        "per_list": eb_out["per_list"],
                    }

            apply_yets_mm = (
                float(gate_p1_decision.get("apply_yets_sigma_mm", 0.0))
                if isinstance(gate_p1_decision, Mapping)
                else 0.0
            )
            mat_res: dict[str, Any] = {}
            cov_flag: dict[str, Any] | None = None
            for am in ("M1", "M2"):
                for hm in ("Cons", "5D"):
                    if canon_tag == "R0":
                        tpls_r0 = dict(tpls)
                        if altg4_evaluated:
                            tpls_r0["AltG4"] = (
                                altg4_worst_vec
                                if altg4_worst_vec is not None
                                else np.zeros(Ya1.shape[0] + Yb1.shape[0] + Yb2.shape[0], dtype=np.float64)
                            )
                        cov_m = build_full_systematics_matrix_s231(
                            Ya1, Yb1, Yb2, Ba1, Bb1, Bb2, den_tot, den_box, den_lead,
                            align_model=am, halbach_mode=hm, d_mc=d_mc_all,
                            theta43_prior_delta=t43_priors, align_model2_override_mm=align_m2_ov,
                            shifted_templates=tpls_r0, timing_4st_extrap_rel=t_extrap_rel,
                        )
                        if altg4_evaluated:
                            # Inject identical Cure 2 4-list SVD `AltG4_SVD_0..3` into R0!
                            Y_r0_full = np.vstack([a for a in (Ya1, Yb1, Yb2) if a.shape[0] > 0])
                            B_r0_full = np.concatenate([
                                b for a, b in ((Ya1, Ba1), (Yb1, Bb1), (Yb2, Bb2)) if a.shape[0] > 0
                            ]).astype(np.float64)
                            keep_r0 = (np.sum(Y_r0_full, axis=1) + B_r0_full) > 1e-12
                            nuis_r0 = [(nm, gp, v) for (nm, gp, v) in cov_m["nuisances"] if gp != "Geant4"]
                            if altg4_svd_nuis:
                                for nm_g, gp_g, vec_g in altg4_svd_nuis:
                                    vg_f = np.asarray(vec_g, dtype=np.float64)
                                    if bool(np.any(~keep_r0)) and float(np.max(np.abs(vg_f[~keep_r0]))) > 1e-13:
                                        raise AssertionError(f"R0 post-pruning AltG4_SVD zero-leak violated for {nm_g}!")
                                    nuis_r0.append((str(nm_g), str(gp_g), vg_f[keep_r0]))
                            else:
                                nuis_r0.append(("AltG4_SVD_0", "Geant4", np.zeros(int(np.count_nonzero(keep_r0)), dtype=np.float64)))
                            d_mc_r0 = None if d_mc_all is None else np.asarray(d_mc_all, dtype=np.float64)[keep_r0]
                            cov_r0_svd = build_multicat_woodbury_covariance_s231(
                                cov_m["Y_stack"], cov_m["B_stack"], den_tot, den_box, den_lead, nuis_r0,
                                d_mc=d_mc_r0,
                            )
                            cov_r0_svd["align_model"] = am
                            cov_r0_svd["halbach_mode"] = hm
                            cov_r0_svd["Y_stack"] = cov_m["Y_stack"]
                            cov_r0_svd["B_stack"] = cov_m["B_stack"]
                            cov_r0_svd["nuisances"] = nuis_r0
                            cov_r0_svd["n_reco_pruned"] = cov_m["n_reco_pruned"]
                            cov_m = cov_r0_svd
                        inj_list = ["Stage231_Baseline"] + (["AltG4_SVD"] if altg4_evaluated else [])
                        prov_map = {
                            "model": "frozen_stage231_with_s235_kkt_and_altg4_svd" if altg4_evaluated else "frozen_stage231_with_s235_kkt",
                            "Geant4": f"s235_eb_svd_{len(altg4_svd_nuis)}modes" if altg4_evaluated else "stage231_default",
                        }
                        t43_resid = 0.0
                        ta12_resid = 0.0
                    else:
                        cov_m = build_full_systematics_matrix_s235(
                            Ya1, Yb1, Yb2, Ba1, Bb1, Bb2, den_tot, den_box, den_lead,
                            Y_cat_a2=(Ya2 if use_split_a_unfold else None),
                            B_cat_a2=(Ba2 if use_split_a_unfold else None),
                            align_model=am, halbach_mode=hm,
                            include_daf_syst=is_prob_scheme,
                            include_gsf_syst=is_gsf_scheme,
                            include_ml_syst=is_ml_scheme,
                            allow_parametric_fallback=allow_parametric_systs,
                            d_mc=d_mc_all,
                            theta43_prior_delta=t43_priors,
                            sigma_mig_a1a2=sigma_mig_a1a2,
                            apply_yets_sigma_mm=apply_yets_mm,
                            s235_shifted_templates=tpls,
                            altg4_svd_nuisances=(altg4_svd_nuis if altg4_evaluated else None),
                            align_s123_roty_mrad_24=s123_24,
                            align_s123_roty_mrad_2526=s123_2526,
                            timing_4st_extrap_rel=t_extrap_rel,
                        )
                        inj_list = cov_m["s235_injected_systematics"]
                        prov_map = cov_m["s235_systematics_provenance"]
                        t43_resid = cov_m["theta43_max_rel_sum_resid"]
                        ta12_resid = cov_m["theta_a1a2_max_rel_sum_resid"]

                    mat_res[f"{am}_{hm}"] = {
                        "rel_stat_pct": cov_m["rel_stat_pct"],
                        "rel_yield_tot_pct": cov_m["rel_yield_tot_pct"],
                        "rel_xsec_tot_pct": cov_m["rel_xsec_tot_pct"],
                        "diff_tikh_rms_pct": cov_m["diff_tikh_rms_pct"],
                        "tau_star": cov_m["tau_star"],
                        "cond_M": cov_m["cond_M"],
                        "ew_ratios": cov_m["ew_ratios"],
                        "group_impacts_pct": cov_m["group_impacts_pct"],
                        "s235_injected_systematics": inj_list,
                        "s235_systematics_provenance": prov_map,
                        "theta43_max_rel_sum_resid": t43_resid,
                        "theta_a1a2_max_rel_sum_resid": ta12_resid,
                        "cat_a_split_gold_silver": bool(cov_m.get("cat_a_split_gold_silver", False)),
                    }
                    if am == "M2" and hm == "5D":
                        cov_flag = cov_m

            assert cov_flag is not None
            if n_tr == 35:
                cov_flag_35 = cov_flag

            # Cure 3: Hardened Stage 235 KKT Solver (1000/1000 convergence + fail-closed guard!)
            toys = solve_kkt_projected_newton_toys_s235(
                cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, n_toys=int(n_toys), device=device
            )
            f6 = run_6_fake_data_closures_s235(cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, device="cpu")

            lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
            lnE_z = (np.tile(lnE_c, 5) - float(np.mean(lnE_c))) / max(float(np.std(lnE_c)), 1e-12)
            mu_tilt = 1.0 + 0.08 * lnE_z[cov_flag["active_idx"]]
            n_obs_tilt = cov_flag["B_stack"] + cov_flag["Y_stack"][:, cov_flag["active_idx"]] @ mu_tilt
            plu_tilt = solve_kkt_projected_newton_toys_s235(
                cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag,
                n_toys=1, tol_kkt=1e-12, device="cpu", n_obs_override=n_obs_tilt[None, :],
            )
            w_svd = run_wiener_svd_unfolding(
                n_obs_tilt, cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag,
                mu_plu=plu_tilt["mu_hat_all"][:, 0],
            )

            sig_by_cat: dict[str, float] = {
                "Cat-A": float(np.sum(Ya1) + np.sum(Ya2)),
                "Cat-B1": float(np.sum(Yb1)),
                "Cat-B2": float(np.sum(Yb2)),
                "Total": float(np.sum(Ya1) + np.sum(Ya2) + np.sum(Yb1) + np.sum(Yb2)),
            }
            if use_split_a_unfold:
                sig_by_cat["Cat-A1_Gold"] = float(np.sum(Ya1))
                sig_by_cat["Cat-A2_Silver"] = float(np.sum(Ya2))
            if apply_calo_veto:
                sig_h_tot = float(np.sum(resp["Yh"]))
                sig_by_cat["Cat-H_HadronTagged"] = sig_h_tot
                sig_by_cat["Total_Incl_CatH"] = sig_by_cat["Total"] + sig_h_tot

            xsec_by_ntr[n_tr] = {
                "schema_version": SCHEMA_VERSION_S235,
                "stage_version": STAGE_VERSION_S235,
                "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "scheme_tag": canon_tag,
                "base_scheme": base_scheme,
                "n_truth_bins": n_tr,
                "cat_a_split_gold_silver": bool(use_split_a_unfold),
                "m10_calo_veto_applied": bool(apply_calo_veto),
                "rho_gold_min": float(rho_gold_min),
                "sigma_mig_a1a2": float(sigma_mig_a1a2),
                "gate_p1_winning_scheme": None if not gate_p1_decision else gate_p1_decision.get("winning_scheme"),
                "signal_yields_by_cat": sig_by_cat,
                "altg4_eb_svd_diagnostics": altg4_eb_diag,
                "matrix_M1M2_Cons5D": mat_res,
                "kkt_toys": {
                    **{k: v for k, v in toys.items() if k not in ("mu_hat_all", "p_hat", "kkt_inf", "iters_used")},
                    "blinding_leaked_data_2526": 0,
                    "S_hat_rel_pct": np.asarray(toys["S_hat_rel_pct"], dtype=np.float64).tolist(),
                },
                "fake_data_6_closures": {**f6, "blinding_leaked_data_2526": 0},
                "wiener_svd": {
                    "blinding_leaked_data_2526": 0,
                    "n_truth_bins": w_svd["n_truth_bins"],
                    "active_idx": w_svd["active_idx"],
                    "s_wiener": w_svd["s_wiener"].tolist(),
                    "V_s_wiener": w_svd["V_s_wiener"].tolist(),
                    "A_C": w_svd["A_C"].tolist(),
                    "max_pull_vs_plu_sigma": float(w_svd["max_pull_vs_plu_sigma"]),
                    "agreement_lt_1e12_sigma": bool(float(w_svd["max_pull_vs_plu_sigma"]) < 1e-12),
                    "agreement_lt_1e10_sigma": bool(float(w_svd["max_pull_vs_plu_sigma"]) < 1e-10),
                    "agreement_lt_0p5_sigma": bool(w_svd["agreement_lt_0p5_sigma"]),
                    "pulls_vs_plu_sigma": w_svd["pulls_vs_plu_sigma"].tolist(),
                },
            }
    finally:
        _release_gpu_pools()

    # Exact-GRL Era-A (`186.1753 fb^-1`) closure with Cure 1 Cat-A2 uncertainty fix!
    resp_24 = _build_responses_ntr(35, era_a_only=True)
    Ya1_24, Ya2_24, Yb1_24, Yb2_24, Vb2_24 = resp_24["Ya1"], resp_24["Ya2"], resp_24["Yb1"], resp_24["Yb2"], resp_24["Vb2"]
    Ba_35, Bb1_35, Bb2_35, _, _, Vbb2_35, Vsyst_b2_35 = _extract_bkg_ntr(35)
    f_era_a_lumi = ERA_A_TOTAL_LUMI_FB_EXACT / RUN3_TOTAL_LUMI_FB
    assert cov_flag_35 is not None
    syst_rel_35 = math.sqrt(max(0.0, float(cov_flag_35["rel_xsec_tot_pct"]) ** 2 - float(cov_flag_35["rel_stat_pct"]) ** 2)) / 100.0
    p_a_24 = float(np.sum(Ya1_24) + np.sum(Ya2_24)) + float(np.sum(Ba_35)) * f_era_a_lumi
    p_b1_24 = float(np.sum(Yb1_24)) + float(np.sum(Bb1_35)) * f_era_a_lumi
    p_b2_24 = float(np.sum(Yb2_24)) + float(np.sum(Bb2_35)) * f_era_a_lumi
    p_h_24 = 0.0
    if apply_calo_veto:
        b_nh_rec = bkg_out["by_scope"].get("Cat-A", {}).get("B_nh")
        b_nh_a_35 = float(np.sum(b_nh_rec.yield_35)) if b_nh_rec is not None else 0.0
        p_h_24 = float(np.sum(resp_24["Yh"])) + (1.0 - nh_cat_a_surv) * b_nh_a_35 * f_era_a_lumi
    p_tot_24 = p_a_24 + p_b1_24 + p_b2_24 + p_h_24
    t43_eff = float(np.mean(t43_priors[:3]))
    sig_b2_24 = math.sqrt(
        (p_b2_24 * syst_rel_35) ** 2
        + float(np.sum(Vb2_24))
        + (float(np.sum(Vbb2_35)) + Vsyst_b2_35) * (f_era_a_lumi ** 2)
    )
    pred_by_cat: dict[str, tuple[float, float]] = {
        "Cat-A": (p_a_24, p_a_24 * math.hypot(syst_rel_35, t43_eff)),
        "Cat-B1": (p_b1_24, math.hypot(p_b1_24 * syst_rel_35, p_a_24 * t43_eff)),
        "Cat-B2": (p_b2_24, sig_b2_24),
        "Inclusive_C2": (p_tot_24, p_tot_24 * syst_rel_35),
    }
    if apply_calo_veto:
        pred_by_cat["Cat-H"] = (p_h_24, max(p_h_24 * math.hypot(syst_rel_35, t43_eff), 1e-6))
    if use_split_a_unfold:
        s_a1_24 = float(np.sum(Ya1_24))
        s_a2_24 = float(np.sum(Ya2_24))
        f_g = s_a1_24 / max(s_a1_24 + s_a2_24, 1e-12)
        p_a1_24 = s_a1_24 + float(np.sum(Ba_35)) * f_era_a_lumi * f_g
        p_a2_24 = s_a2_24 + float(np.sum(Ba_35)) * f_era_a_lumi * (1.0 - f_g)
        # Cure 1 Cat-A2 uncertainty fix: include exact `p_a1_24 * sigma_mig_a1a2` migration term!
        sig_a1_24, sig_a2_24 = compute_era_a_cat_a1_a2_closure_sigmas_s235(
            p_a1_24, p_a2_24, syst_rel_35, t43_eff, sigma_mig_a1a2
        )
        pred_by_cat["Cat-A1"] = (p_a1_24, sig_a1_24)
        pred_by_cat["Cat-A2"] = (p_a2_24, sig_a2_24)

    # Exact-GRL 5-sub-period Cat-A predictions
    pred_by_subera_cat_a: dict[str, tuple[float, float]] = {}
    sig_rel_ca = math.hypot(syst_rel_35, t43_eff)
    tbin35_g = np.asarray(gn["truth_bin35"], dtype=np.int32)
    is_sig35 = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin35_g >= 0) & (tbin35_g < 35)
    m_ca_sig = cat_a_gn_eff & is_sig35 & (w_gn > 0.0)
    has_era3 = bool(np.any(era_gn == 3))
    f_24no_a_sub = 1.0 if has_era3 else (l_24no / (l_24no + float(RUN25_26_TOTAL_FB)))
    sig_era0 = float(np.sum(w_gn[m_ca_sig & (era_gn == 0)]))
    sig_era1 = float(np.sum(w_gn[m_ca_sig & (era_gn == 1)])) * f_24no_a_sub
    sig_era2 = float(np.sum(w_gn[m_ca_sig & (era_gn == 2)]))
    b_ca_tot = float(np.sum(Ba_35))
    l_2223 = ERA_A_SUBERA_LUMI_FB_EXACT["2022"] + ERA_A_SUBERA_LUMI_FB_EXACT["2023"]
    subera_mc_map: dict[str, float] = {
        "2022": sig_era0 * (ERA_A_SUBERA_LUMI_FB_EXACT["2022"] / l_2223),
        "2023": sig_era0 * (ERA_A_SUBERA_LUMI_FB_EXACT["2023"] / l_2223),
        "24pre": sig_era1 * (ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] / l_24no),
        "24CN": sig_era2,
        "24post": sig_era1 * (ERA_A_SUBERA_LUMI_FB_EXACT["24post"] / l_24no),
    }
    has_multi_era_mc = sum(1 for v in (sig_era0, sig_era1, sig_era2) if v > 0.0) >= 2
    for ename, _rlo, _rhi, lumi_e in ERA_A_RUN_SLICES_S233:
        pe = (subera_mc_map[ename] + b_ca_tot * (lumi_e / RUN3_TOTAL_LUMI_FB)) if has_multi_era_mc else (p_a_24 * (lumi_e / ERA_A_TOTAL_LUMI_FB_EXACT))
        if pe > 0.0:
            pred_by_subera_cat_a[ename] = (pe, pe * sig_rel_ca)

    era_a_closure = evaluate_era_a_exact_grl_closure_s235(
        spliced_samples.get("data", {}),
        manifest,
        rule,
        pred_by_cat,
        scores_data=spliced_scores.get("data"),
        use_mod2_views=has_s235_cat,
        split_cat_a_gold_silver=use_split_a_unfold,
        rho_gold_min=rho_gold_min,
        apply_calo_veto=apply_calo_veto,
        pred_by_subera_cat_a=pred_by_subera_cat_a,
    )
    cr_2526_closure = evaluate_2526_cr_alignment_closure_s233(
        spliced_samples.get("data", {}), manifest, label=f"s235_cr_2526:{canon_tag}"
    )

    for n_tr in (35, 30):
        xsec_by_ntr[n_tr]["era_a_2224_closure"] = era_a_closure
        xsec_by_ntr[n_tr]["cr_2526_alignment_closure"] = cr_2526_closure
        xsec_by_ntr[n_tr]["cr_prompt_a1a2_calib"] = cr_a1a2_calib
        xsec_by_ntr[n_tr]["calo_over_p_hadron_study"] = calo_over_p_study
        xsec_by_ntr[n_tr]["splice_audits"] = splice_audits

    return {
        "schema_version": SCHEMA_VERSION_S235,
        "stage_version": STAGE_VERSION_S235,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "scheme_tag": canon_tag,
        "base_scheme": base_scheme,
        "splice_audits": splice_audits,
        "bkg_9cat": _serialize_bkg_report_s233(bkg_out),
        "cr_prompt_a1a2_calib": cr_a1a2_calib,
        "calo_over_p_hadron_study": calo_over_p_study,
        "xsec_35bin": xsec_by_ntr[35],
        "xsec_30bin": xsec_by_ntr[30],
        "null_g4_target_35": null_g4_target_35,
        "era_a_2224_closure": era_a_closure,
        "cr_2526_alignment_closure": cr_2526_closure,
        "wall_sec": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 235 Track 4 Cross-Section Re-Integration (Cures 1, 2, 3)"
    )
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--overlay-dir", type=Path, default=None, help="Directory with s235_splice_<sample>.npz overlays")
    ap.add_argument("--s232-overlay-dir", type=Path, default=None, help="Optional Stage 232 overlay dir for S232-Opt")
    ap.add_argument("--syst-templates-npz", type=Path, default=None, help="Precomputed Stage 235 Level-B systematic templates NPZ")
    ap.add_argument("--align-params-json", type=Path, default=None)
    ap.add_argument("--gate-p1-json", type=Path, default=None, help="Optional Gate P1 decision JSON")
    ap.add_argument(
        "--schemes",
        default=",".join(S235_SIX_SCHEMES),
        help="Comma-separated Stage 235 schemes",
    )
    ap.add_argument("--base-scheme", choices=("A0", "A1", "B", "C1", "C2", "C3", "C4"), default="C2")
    ap.add_argument("--cat-id-encoding", choices=("s233_0_3", "s232_0_3", "s231_m1_2"), default="s233_0_3")
    ap.add_argument("--rho-gold-min", type=float, default=RHO_INFO_GOLD_MIN_S235)
    ap.add_argument("--sigma-mig-a1a2", type=float, default=None)
    ap.add_argument("--allow-parametric-systs", action="store_true")
    ap.add_argument("--allow-unmatched-bkg-mc-r0", action="store_true")
    ap.add_argument("--m10-apply-calo-veto", action="store_true")
    ap.add_argument("--run-null-g4-test", action="store_true", help="Run 500-toy pure-Poisson null-G4 test")
    ap.add_argument("--null-g4-toys", type=int, default=500)
    ap.add_argument("--n-toys", type=int, default=1000)
    ap.add_argument("--device", choices=("auto", "cuda_strict", "cpu"), default="auto")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S235_OUT_DIR)
    args = ap.parse_args(argv)

    _configure_strict_fp64_torch()
    bundle = load_s231_soa_and_scores(args.soa_dir, args.scores_npz, args.calib_json)
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=bundle["samples"].get("data"),
        manifest=bundle["manifest"],
        label="s235_xsec_cli_load",
        allow_inert_s231_storage=True,
    )

    fg = load_staged_field_grid_3d(args.field_npz) if args.field_npz is not None else None
    align_params: dict[str, Any] = {}
    if args.align_params_json is not None:
        if not args.align_params_json.is_file():
            raise FileNotFoundError(f"--align-params-json not found: {args.align_params_json}")
        align_params = json.loads(args.align_params_json.read_text(encoding="utf-8"))
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=align_params, label="s235_align_params", require_sr_rows_key=True
        )
        if "n_sr_events_in_align_fit" not in align_params:
            raise RuntimeError("BLINDING ABORT [s235_align_params]: missing mandatory 'n_sr_events_in_align_fit'!")
        _assert_zero_int_strict_s233(align_params["n_sr_events_in_align_fit"], "n_sr_events_in_align_fit", "s235_align_params")

    gate_p1: dict[str, Any] | None = None
    if args.gate_p1_json is not None:
        if not args.gate_p1_json.is_file():
            raise FileNotFoundError(f"--gate-p1-json not found: {args.gate_p1_json}")
        gate_p1 = json.loads(args.gate_p1_json.read_text(encoding="utf-8"))
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=gate_p1, label="s235_gate_p1", require_sr_rows_key=True
        )
        if gate_p1.get("gate_p1_passed", True) is not True:
            raise RuntimeError(
                f"GATE P1 FAIL-CLOSED ABORT: --gate-p1-json reports gate_p1_passed="
                f"{gate_p1.get('gate_p1_passed')!r}, winning_scheme={gate_p1.get('winning_scheme')!r}!"
            )
        win_sch = gate_p1.get("winning_scheme")
        if win_sch not in ("B", "C", "D"):
            raise RuntimeError(
                f"GATE P1 FAIL-CLOSED ABORT: --gate-p1-json has invalid/non-final winning_scheme={win_sch!r} "
                "(expected one of 'B', 'C', 'D')!"
            )

    syst_tpls = load_s233_syst_templates_npz(args.syst_templates_npz) if args.syst_templates_npz is not None else None
    scheme_list = [canonicalize_s233_scheme_tag(s) for s in str(args.schemes).split(",") if s.strip()]
    if not scheme_list:
        raise ValueError("--schemes must contain at least one scheme tag!")

    # Pre-load & audit ALL overlays BEFORE creating out_dir or writing any file!
    loaded_by_path: dict[Path, dict[str, np.ndarray]] = {}
    overlays_by_scheme: dict[str, dict[str, dict[str, np.ndarray]] | None] = {}
    for sch in scheme_list:
        if sch == "R0":
            overlays_by_scheme[sch] = None
            continue
        ov_root = args.s232_overlay_dir if (sch == "S232-Opt" and args.s232_overlay_dir is not None) else args.overlay_dir
        if ov_root is None:
            overlays_by_scheme[sch] = {}
            continue
        if not ov_root.is_dir():
            raise FileNotFoundError(f"Overlay dir not found: {ov_root}")
        safe_s = sch.replace("-", "_")
        out_ov: dict[str, dict[str, np.ndarray]] = {}
        for sname in bundle["samples"]:
            if sch == "S232-Opt":
                cands: tuple[str, ...] = (
                    f"s232_splice_{safe_s}_{sname}.npz",
                    f"s232_splice_{sname}.npz",
                    f"s232_daf_overlay_{sname}.npz",
                    f"s235_splice_{safe_s}_{sname}.npz",
                    f"s235_splice_{sname}.npz",
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                )
            elif sch == "M8-Math":
                cands = (
                    f"s235_splice_{safe_s}_{sname}.npz",
                    f"s235_splice_{sname}.npz",
                    f"s235_m8_{sname}.npz",
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                    f"s233_m8_overlay_{sname}.npz",
                )
            elif sch in ("M9-Hybrid", "M10-Opt"):
                cands = (
                    f"s235_splice_{safe_s}_{sname}.npz",
                    f"s235_splice_{sname}.npz",
                    f"s235_m9_{sname}.npz",
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                    f"s233_m9_overlay_{sname}.npz",
                )
            else:
                cands = (
                    f"s235_splice_{safe_s}_{sname}.npz",
                    f"s235_splice_{sname}.npz",
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                )
            for cand_name in cands:
                p_ov = (ov_root / cand_name).resolve()
                if p_ov.is_file():
                    if p_ov not in loaded_by_path:
                        loaded_by_path[p_ov] = load_s233_overlay_npz(p_ov, is_data=(sname == "data"))
                    out_ov[sname] = loaded_by_path[p_ov]
                    break
        overlays_by_scheme[sch] = out_ov

    per_scheme_summaries: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, str] = {}
    tsv_rows: list[list[Any]] = []
    null_g4_payload: dict[str, Any] | None = None
    null_target_scheme = (
        "M10-Opt" if "M10-Opt" in scheme_list else ("M9-Hybrid" if "M9-Hybrid" in scheme_list else scheme_list[-1])
    )

    for sch in scheme_list:
        res = reintegrate_scheme_s235(
            bundle,
            overlays_by_scheme[sch],
            scheme_tag=sch,
            base_scheme=args.base_scheme,
            field_grid=fg,
            n_toys=args.n_toys,
            device=args.device,
            s235_syst_templates_by_ntr=syst_tpls,
            s235_align_params=align_params,
            gate_p1_decision=gate_p1,
            cat_id_encoding=args.cat_id_encoding,
            rho_gold_min=args.rho_gold_min,
            sigma_mig_a1a2_override=args.sigma_mig_a1a2,
            allow_parametric_systs=args.allow_parametric_systs,
            allow_unmatched_bkg_mc_r0=args.allow_unmatched_bkg_mc_r0,
            m10_apply_calo_veto_in_unfolding=args.m10_apply_calo_veto,
        )
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=res, label=f"s235_cli_pre_write:{sch}", require_sr_rows_key=True
        )
        safe_tag = sch.replace("-", "_")
        p_bkg = args.out_dir / f"s235_bkg_9cat_{safe_tag}.json"
        p_x35 = args.out_dir / f"s235_xsec_{safe_tag}_35bin.json"
        p_x30 = args.out_dir / f"s235_xsec_{safe_tag}_30bin.json"
        write_json_atomic_s235(p_bkg, res["bkg_9cat"])
        write_json_atomic_s235(p_x35, res["xsec_35bin"])
        write_json_atomic_s235(p_x30, res["xsec_30bin"])
        artifact_paths[f"bkg_{safe_tag}"] = str(p_bkg)
        artifact_paths[f"xsec35_{safe_tag}"] = str(p_x35)
        artifact_paths[f"xsec30_{safe_tag}"] = str(p_x30)

        m2_35 = res["xsec_35bin"]["matrix_M1M2_Cons5D"]["M2_5D"]
        m2_30 = res["xsec_30bin"]["matrix_M1M2_Cons5D"]["M2_5D"]
        kkt35 = res["xsec_35bin"]["kkt_toys"]
        kkt30 = res["xsec_30bin"]["kkt_toys"]
        f6_35 = res["xsec_35bin"]["fake_data_6_closures"]
        ea_cats = res["era_a_2224_closure"].get("categories", {})

        per_scheme_summaries[sch] = {
            "total_background_yield": res["bkg_9cat"]["total_background_yield"],
            "m2_5d_35bin_tot_pct": m2_35["rel_xsec_tot_pct"],
            "m2_5d_35bin_stat_pct": m2_35["rel_stat_pct"],
            "m2_5d_35bin_geant4_pct": m2_35["group_impacts_pct"].get("Geant4"),
            "m2_5d_30bin_tot_pct": m2_30["rel_xsec_tot_pct"],
            "kkt_35_converged": kkt35["n_converged"],
            "kkt_35_n_toys": kkt35["n_toys"],
            "kkt_35_max_kkt_inf": kkt35["max_kkt_inf"],
            "kkt_35_cov68_pct": kkt35["cov68_pct"],
            "kkt_30_converged": kkt30["n_converged"],
            "fake6_35_all_passed": f6_35["all_6_passed"],
            "cat_a2_pull_sigma": ea_cats.get("Cat-A2", {}).get("pull_sigma"),
            "cat_a_pull_sigma": ea_cats.get("Cat-A", {}).get("pull_sigma"),
            "group_impacts_35bin_m2_5d": m2_35["group_impacts_pct"],
            "ew_ratios_35bin_m2_5d": m2_35["ew_ratios"],
        }
        tsv_rows.append([
            sch,
            f"{m2_35['rel_stat_pct']:.4f}",
            f"{m2_35['rel_xsec_tot_pct']:.4f}",
            f"{m2_30['rel_xsec_tot_pct']:.4f}",
            f"{m2_35['group_impacts_pct'].get('Geant4', float('nan')):.4f}",
            f"{kkt35['n_converged']}/{kkt35['n_toys']}",
            f"{kkt35['max_kkt_inf']:.2e}",
            f"{kkt35['cov68_pct']:.2f}",
            f"{f6_35['n_passed']}/{f6_35['n_models']}",
            f"{ea_cats.get('Cat-A2', {}).get('pull_sigma', float('nan')):.3f}",
        ])

        if args.run_null_g4_test and (null_g4_payload is None) and (sch == null_target_scheme):
            tgt35 = res.get("null_g4_target_35")
            if isinstance(tgt35, Mapping) and tgt35.get("y_cats"):
                y_null_cats = [np.asarray(a, dtype=np.float64) for a in tgt35["y_cats"]]
                act_null_mask = np.asarray(tgt35["active_cat_mask"], dtype=bool)
            else:
                sy = res["xsec_35bin"]["signal_yields_by_cat"]
                base_prof = np.exp(-0.25 * (np.arange(35) % 7))
                base_prof = base_prof / float(np.sum(base_prof))
                y_null_cats = [
                    base_prof * float(sy["Cat-A"]),
                    base_prof * float(sy["Cat-B1"]),
                    base_prof * max(float(sy["Cat-B2"]), 1.0),
                ]
                act_null_mask = None
            null_g4_payload = run_altg4_null_poisson_test_s235(
                y_null_cats, active_cat_mask=act_null_mask, n_toys=int(args.null_g4_toys)
            )
            null_g4_payload["scheme_tested"] = sch
            p_null = args.out_dir / "s235_altg4_null500.json"
            write_json_atomic_s235(p_null, null_g4_payload)
            artifact_paths["altg4_null500"] = str(p_null)

    p_tsv = args.out_dir / "s235_summary_table.tsv"
    write_tsv_atomic_s235(
        p_tsv,
        [
            "scheme", "stat35_pct", "tot35_m2_5d_pct", "tot30_m2_5d_pct",
            "geant4_35_pct", "kkt35_conv", "kkt35_max_inf", "kkt35_cov68_pct",
            "fake6_35", "cat_a2_pull_sigma",
        ],
        tsv_rows,
    )
    artifact_paths["summary_table_tsv"] = str(p_tsv)

    master_payload = {
        "schema_version": SCHEMA_VERSION_S235,
        "stage_version": STAGE_VERSION_S235,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "charge_mode": "q_raw",
        "base_scheme": args.base_scheme,
        "schemes_evaluated": scheme_list,
        "by_scheme": per_scheme_summaries,
        "altg4_null500_summary": (
            None if null_g4_payload is None
            else {k: v for k, v in null_g4_payload.items() if not k.endswith("_samples_pct")}
        ),
        "artifacts": artifact_paths,
    }
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        manifest=master_payload, label="s235_cli_master_pre_write", require_sr_rows_key=True
    )
    p_master = args.out_dir / "s235_master_summary.json"
    write_json_atomic_s235(p_master, master_payload)
    print(f"[s235_xsec] Wrote {p_master} and {p_tsv} for schemes={scheme_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
