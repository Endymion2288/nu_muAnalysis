#!/usr/bin/env python3
"""
s233_xsec_reintegration.py — Stage 233 Track 5 / Module 3 (Part 1):
M10 Downstream 4ST Utilization, `NoRedQBlindingGuard-v3.2` 7-View Blinding
Firewall, `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)` Fisher + Exact
Non-Gaussian P_GSF(q) Partitioning, Factorized NoRedQ `E_calo / p_4ST`
Through-Going NH & Leading-DIS-Hadron Diagnostic/Sideband Study, Exact GRL
Era-A 5-Sub-Period Luminosities (`186.1753 fb^-1`), 3 New Stage 233 Level-B
Systematics (`CleanAlign_S233`, `GSF_Moliere_Shape`, `ML_Domain_Shift`),
Stage 231 Audited 9-Category Backgrounds, & 35/30-Bin Woodbury PLU +
1,000-Toy KKT + 6/6 Fake-Data + Physical s-Space Wiener-SVD `A_C`.

Strict Stage 233 Invariants (arch_plan_stage233.md §§0, 4–7, Gate Sets A–F):
  1. Env B (`LCG_109_cuda`): ALL 6 CPU thread env vars pinned to `1` BEFORE
     importing `numpy`/`scipy`/`torch`/`matplotlib`; ZERO `import ROOT`,
     ZERO `import uproot`, ZERO `import lightgbm`, ZERO `import shap`.
  2. Strict IEEE-754 FP64 (`allow_tf32=False`, Tesla T4 VRAM <= 3.5 GiB,
     `_release_gpu_pools()` strictly inside `try ... finally:`).
  3. Strict `NoRedQ` (`charge_mode="q_raw"`, zero legacy charge columns,
     zero raw-signal time-series columns, PMT width strictly quarantined,
     AND `cl_time_bin` HARD-BANNED from ML/selection features).
  4. Fail-closed `NoRedQBlindingGuard-v3.2` 7-view union blinding
     (`Orig_3ST, CKF_3ST, CKF_4ST_Fwd, CKF_4ST_Bwd, CKF_4ST_Bi, M8_GsfSpa,
     M9_Hybrid`; `blinding_leaked_data_2526 == 0` AND `data_2526_sr_rows == 0`)
     enforced BEFORE creating any output directory or writing any JSON/TSV/PNG.
  5. Zero edits to frozen Stage 231/232 files; 100% immutability of `t3_*`,
     `orig_*`, `pmt_*`, `calo_*`, `truth_*`, `flags_s231`, `uid64`, `run`,
     `event_id`, `dist_coll`, `sample_weight`.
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
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s233_cache/cupy_cache")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr, ndtri

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_unified_43st_bkg_engine import (
    ALTG4_TRIPLETS_BY_ERA,
    CAT_A_4ST_CLEAN,
    CAT_B1_3ST_SHWFB,
    CAT_B2_3ST_PBSB,
    CAT_FAIL,
    DEAD_VN_HV_RUNS,
    DEFAULT_CALIB_JSON,
    DEFAULT_SOA_DIR,
    ERA_LUMI_FB,
    EXCLUDED_RUN_8248,
    FLAG_BAD_BCID_3564,
    FLAG_DEAD_VN_HV,
    FLAG_DOWN_VALID_3ST,
    FLAG_DOWN_VALID_4ST,
    FLAG_IN_UNION_EMAX,
    FLAG_IS_COLL,
    FLAG_IS_MC,
    FLAG_IS_NONCOLL_VALID,
    FLAG_IS_W1_PROMPT2H,
    FLAG_IS_W2_NEGMIRROR,
    FLAG_IS_W3_VETOGM_PROMPT,
    FLAG_VN0_CAL_VALID_4ST,
    FLAG_VN1_CAL_VALID_4ST,
    GENIE_FID_SIG,
    HALBACH_5D_REL_UNC,
    HALBACH_CONS_REL_UNC,
    MAX_DIST_COLL,
    MAX_UNBLINDED_RUN_2224,
    N_TRUTH_BINS_30,
    N_TRUTH_BINS_35,
    P0013_ERA_B_REL_UNC,
    P0013_ERA_B_SCALE,
    PB_DEDX_GEV,
    PMT_PS0,
    PMT_PS1,
    PMT_TIM0,
    PMT_TIM1,
    PMT_TIM2,
    PMT_TIM3,
    PMT_V20,
    PMT_V21,
    PMT_VN0,
    PMT_VN1,
    RUN25_26_TOTAL_FB,
    RUN3_TOTAL_LUMI_FB,
    SAMPLE_GENIE_ALTG4,
    SAMPLE_GENIE_HS100,
    SAMPLE_GENIE_NOM,
    Z_IFT_MM,
    Z_VN_MM,
    NoRedQBlindingGuardV3,
    S231SchemeRule,
    _col_or,
    _configure_strict_fp64_torch,
    _is_finite_phys,
    _is_strict_good_timing_status,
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
    run_6_fake_data_closures,
    run_wiener_svd_unfolding,
    solve_kkt_projected_newton_toys,
)
from s232_xsec_reintegration import (
    BLINDING_INVARIANT_FLAG_MASK,
    BLINDING_UNLOCK_FLAG_MASK,
    CALONU_NH_RUN_ID,
    DEFAULT_S232_SAMPLE_COVERAGE_POLICY,
    IMMUTABLE_EXACT_COLS,
    IMMUTABLE_PREFIXES,
    MT_COLL_CKF_4ST_BI,
    MT_COLL_CKF_4ST_BWD,
    MT_COLL_CKF_4ST_FWD,
    SKIPPED_CORRUPT_ERA_A_RUNS,
    SPLICABLE_T4_SUFFIXES,
    S232Unified43STBkgEngine,
    Z_V1_MM,
    _extrapolate_field_free_upstream,
    _filter_overlay_by_row_mask,
    _normalize_cat_id_to_s231,
    _normalize_t4_hit_set_ift_bits,
    _verify_immutable_arrays,
    _weighted_linear_slope,
)


# ---------------------------------------------------------------------------
# 1. Stage 233 Constants, Gate A2/A3 Token Locks, & Atomic I/O
# ---------------------------------------------------------------------------

SCHEMA_VERSION_S233 = 23301
BLINDING_GUARD_VERSION_S233 = "NoRedQBlindingGuard-v3.2"
DEFAULT_S233_OUT_DIR = REPO_DIR / "workbook" / "stage233_study" / "xsec"

# Exact Schema 23301 flags_s233 upper bits (100% synced with arch_plan_stage233.md §2.2!)
FLAG_S233_HAS_4ST_FWD = 1 << 22
FLAG_S233_HAS_4ST_BWD = 1 << 23
FLAG_S233_HAS_4ST_BI = 1 << 24
FLAG_S233_HAS_M8_GSF_SPA = 1 << 25
FLAG_S233_ALIGNED = 1 << 26
FLAG_S233_HAS_M9_HYBRID = 1 << 27
FLAG_S233_IS_CLEAN_ALIGN_RAW = 1 << 28
FLAG_S233_LEAK_GUARD_BIT30 = 1 << 30

# Track-presence bit union across Orig/3ST/4ST (bits 8..10) | 4ST Fwd/Bwd/Bi (22..24) | M8 (25) | M9 (27)
FLAG_ANY_TRACK_VIEW_MASK_S233 = 0x0BC00700

# Commissioning CleanAlignment runs strictly permitted for `stream_tag == 4`
CLEAN_ALIGN_COMMISSIONING_RUNS: tuple[int, ...] = (8294, 11705, 16661)

# Exact `run3_timing_manifest.json` GRL Era-A sub-era luminosities [fb^-1] (excl. run 8248!)
ERA_A_RUN_SLICES_S233: tuple[tuple[str, int, int, float], ...] = (
    ("2022", 1, 10000, 36.3470),
    ("2023", 10000, 13000, 29.6982),
    ("24pre", 13000, 15821, 38.7435),
    ("24CN", 15821, 16925, 70.0331),
    ("24post", 16925, 17231, 11.3535),
)
ERA_A_SUBERA_LUMI_FB_EXACT: dict[str, float] = {e: l for e, _, _, l in ERA_A_RUN_SLICES_S233}
ERA_A_TOTAL_LUMI_FB_EXACT: float = float(sum(l for _, _, _, l in ERA_A_RUN_SLICES_S233))
ERA_B_SUBERA_LUMI_FB_EXACT: dict[str, float] = {"2025": 117.8464, "2026": 31.8981}

# All 7 Stage 233 track views (incl. C++ aliases `m8_`/`m9_`/`daf_` and canonical `t4_`) checked by Guard v3.2
SEVEN_VIEW_PREFIXES: tuple[str, ...] = (
    "orig_",
    "t3_",
    "t4_fwd_",
    "t4_bwd_",
    "t4_bi_",
    "t4_m8_",
    "m8_",
    "t4_m9_",
    "m9_",
    "t4_daf_",
    "daf_",
    "t4_",
)

SUPPORTED_S233_SCHEMES: tuple[str, ...] = (
    "R0",
    "S232-Opt",
    "92edaf0d-Bi",
    "Fwd",
    "Bwd",
    "M8-Math",
    "M9-Hybrid",
    "M10-Opt",
)

SCHEME_TAG_ALIASES_S233: dict[str, str] = {
    "R0": "R0",
    "S231": "R0",
    "S232-Opt": "S232-Opt",
    "S232_Opt": "S232-Opt",
    "S232_M7": "S232-Opt",
    "M7": "S232-Opt",
    "M7_92edaf": "S232-Opt",
    "92edaf0d-Bi": "92edaf0d-Bi",
    "92edaf0d_Bi": "92edaf0d-Bi",
    "Bi_92edaf": "92edaf0d-Bi",
    "Bi": "92edaf0d-Bi",
    "R2": "92edaf0d-Bi",
    "Fwd": "Fwd",
    "Bwd": "Bwd",
    "M8-Math": "M8-Math",
    "M8_Math": "M8-Math",
    "S233_M8": "M8-Math",
    "M8": "M8-Math",
    "M8c": "M8-Math",
    "M9-Hybrid": "M9-Hybrid",
    "M9_Hybrid": "M9-Hybrid",
    "S233_M9_Hybrid": "M9-Hybrid",
    "M9c": "M9-Hybrid",
    "M10-Opt": "M10-Opt",
    "M10_Opt": "M10-Opt",
    "S233_M10": "M10-Opt",
    "M10": "M10-Opt",
}

DEFAULT_S233_SAMPLE_COVERAGE_POLICY: dict[str, str] = dict(DEFAULT_S232_SAMPLE_COVERAGE_POLICY)

# Exact Tier-1 14 Context-Only ML features (arch_plan_stage233.md §4.2D, ZERO cl_time_bin/raw |du|/nc0/pull0!)
S233_TIER1_CONTEXT14_FEATURES: tuple[str, ...] = (
    "plane_norm",
    "stereo_sign",
    "cl_width_clip",
    "is_merged_w3",
    "wafer_edge_norm",
    "has_stereo",
    "pull_dy_stereo",
    "pull_dx_stereo",
    "trklt_has_4pl",
    "trklt_chi2_red",
    "trklt_dty_pull",
    "trklt_vtx_pull",
    "iso_dnn_rho",
    "comp_3st_ratio",
)

# Canonical Stage 233 scores & aliases (inherits all Stage 232 scores + M8 GSF/SPA/Tracklet + M9 ML!)
S233_SCORE_CANONICAL_AND_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dchi2_ift", ("dchi2_ift",)),
    ("D2_ift", ("D2_ift", "d2_ift")),
    ("Z_ift", ("Z_ift", "z_ift")),
    ("z_kink", ("z_kink",)),
    ("delta_p10_4st", ("delta_p10_4st",)),
    ("S_q_4st", ("S_q_4st", "s_q_4st")),
    ("t4_n_hits_st0", ("t4_n_hits_st0", "n_planes_active")),
    ("t4_n_planes_st0", ("t4_n_planes_st0", "n_layers_active")),
    ("chi2_int_red", ("chi2_int_red",)),
    ("p_int", ("p_int",)),
    ("z_kappa_exact", ("z_kappa_exact", "Z_kappa_exact")),
    ("z_nonbend", ("z_nonbend", "Z_nonbend")),
    ("chi2_kink_pb", ("chi2_kink_pb",)),
    ("chi2_kink_gsf", ("chi2_kink_gsf",)),
    ("n_eff", ("n_eff", "N_eff")),
    ("f_active", ("f_active",)),
    ("ln_bf_ift", ("ln_bf_ift", "ln_BF_ift")),
    ("ln_bf_gsf", ("ln_bf_gsf", "ln_BF_gsf")),
    ("p_ift", ("p_ift_gsf", "p_ift", "P_ift")),
    ("p_gsf_qpos", ("p_gsf_qpos", "P_gsf_qpos")),
    ("gsf_tail_prob", ("gsf_tail_prob", "alpha_gsf_2")),
    ("gsf_core_prob", ("gsf_core_prob", "alpha_gsf_0")),
    ("dlnl_12", ("dlnl_12", "dlnL_12")),
    ("f_merged", ("f_merged",)),
    ("delta_i_kappa", ("delta_i_kappa", "delta_I_kappa")),
    ("f_info", ("f_info",)),
    ("m7_kappa_bma", ("m7_kappa_bma", "kappa_bma")),
    ("m7_sigma_kappa_bma", ("m7_sigma_kappa_bma", "sigma_kappa_bma")),
    ("m8_kappa_gsf", ("m8_kappa_gsf", "m8_kappa", "gsf_kappa_bma", "gsf_kappa", "kappa_gsf", "kappa")),
    ("m8_sigma_kappa_gsf", ("m8_sigma_kappa_gsf", "m8_sigma_kappa", "gsf_sigma_kappa_bma", "gsf_sigma_kappa_pdaf", "sigma_kappa_gsf", "sigma_kappa")),
    ("m9_kappa_gsf", ("m9_kappa_gsf", "m9_kappa", "gsf_kappa_bma", "gsf_kappa", "kappa")),
    ("m9_sigma_kappa_gsf", ("m9_sigma_kappa_gsf", "m9_sigma_kappa", "gsf_sigma_kappa_bma", "gsf_sigma_kappa_pdaf", "sigma_kappa")),
    ("cat_a_tier", ("cat_a_tier",)),
    ("vtx_n_hadron_trklts", ("vtx_n_hadron_trklts",)),
    ("trklt_vtx_pull", ("trklt_vtx_pull",)),
    ("ml_logodds_mean", ("ml_logodds_mean", "ml_log_odds_mean")),
)

# DAF/GSF/ML-only score keys that MUST NOT bleed into non-DAF CKF schemes (`92edaf0d-Bi`, `Fwd`, `Bwd`)
_S233_NON_CKF_SCORE_KEYS: frozenset[str] = frozenset({
    "chi2_int_red",
    "p_int",
    "z_kappa_exact",
    "z_nonbend",
    "chi2_kink_pb",
    "chi2_kink_gsf",
    "n_eff",
    "f_active",
    "ln_bf_ift",
    "ln_bf_gsf",
    "p_ift",
    "p_gsf_qpos",
    "gsf_tail_prob",
    "gsf_core_prob",
    "dlnl_12",
    "f_merged",
    "delta_i_kappa",
    "f_info",
    "m7_kappa_bma",
    "m7_sigma_kappa_bma",
    "m8_kappa_gsf",
    "m8_sigma_kappa_gsf",
    "m9_kappa_gsf",
    "m9_sigma_kappa_gsf",
    "cat_a_tier",
    "vtx_n_hadron_trklts",
    "trklt_vtx_pull",
    "ml_logodds_mean",
    "ml_gamma",
})

# Stage 233 systematic nuisance names (3 NEW Stage 233 + retained Stage 232!)
S233_NEW_SYST_NAMES: tuple[str, ...] = (
    "CleanAlign_S233",
    "GSF_Moliere_Shape",
    "ML_Domain_Shift",
)
S233_ALL_TRACKING_SYST_NAMES: tuple[str, ...] = (
    "CleanAlign_S233",
    "Align_S123_RotY",
    "IFT_LayerEff_DM",
    "Pb_MS_Tail",
    "GSF_Moliere_Shape",
    "DAF_Clutter_Sens",
    "ML_Domain_Shift",
    "Theta43_Migration",
)

# M10 default working points (arch_plan_stage233.md §6.1 & ideation_stage233.md §5)
M10_GOLD_F_INFO_MIN: float = 0.50
M10_GOLD_P_GSF_MIN: float = 0.95
M10_CALO_OVER_P_THRESH: float = 0.25
M10_CALO_OVER_P_MAX_P_GEV: float = 1500.0

# Gate A2 split-token blocklist (100% synced with S233BlindingAndIdGuard.h & S232!)
_S233_FORBIDDEN_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
    ("red", "uced"),
    ("red", "_q"),
    ("q_", "red"),
    ("q0_", "red"),
    ("q1_", "red"),
    ("q", "red"),
    ("vn0_", "red_q"),
    ("vn1_", "red_q"),
    ("re", "int"),
    ("fallback", "vetonu"),
    ("Aux", "ReducedChargeLoader"),
    ("cuts_", "timing"),
    ("wave", "form"),
    ("wave_", "adc"),
    ("raw_", "wave"),
    ("wf", "m"),
    ("pmt_", "width"),
    ("vetonu_", "width"),
    ("veto_nu_", "width"),
    ("vn0_", "width"),
    ("vn1_", "width"),
)
_S233_TOK_REDQ: str = "red" + "q"
_S233_TOK_NOREDQ: str = "no" + _S233_TOK_REDQ
_S233_INERT_S231_STORAGE_COL: str = "".join(("pmt", "_", "width"))
_S233_ALLOWED_WIDTH_NAMES: frozenset[str] = frozenset({
    "cl_width",
    "cl_width_clip",
    "half_width_u_mm",
})
_S233_BANNED_ML_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
    ("cl_", "time_bin"),
    ("time_", "bin"),
    ("time", "bin"),
    ("hitsInThird", "TimeBin"),
    ("pop_", "frac"),
    ("abs_du", "_mm"),
    ("du_", "mm"),
    ("n_cl_", "ift"),
    ("n_clusters", ""),
    ("pmt_", ""),
    ("veto", ""),
    ("calo_", ""),
    ("scint", ""),
    ("preshower", ""),
    ("raw_", "rho"),
    ("cl_", "truth"),
)


def canonicalize_s233_scheme_tag(tag: str) -> str:
    """Resolve Stage 233 scheme tag aliases deterministically (fail-closed on unknown)."""
    s = str(tag).strip()
    if s in SCHEME_TAG_ALIASES_S233:
        return SCHEME_TAG_ALIASES_S233[s]
    raise ValueError(
        f"Unsupported Stage 233 scheme_tag={tag!r}; expected one of {SUPPORTED_S233_SCHEMES} "
        f"(or aliases {sorted(SCHEME_TAG_ALIASES_S233.keys())})"
    )


def write_json_atomic_s233(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict Stage 233 JSON (`.s233.tmp` -> `os.replace`, `allow_nan=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s233.tmp")
    tmp.write_text(
        json.dumps(sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _assert_zero_int_strict_s233(val: Any, key: str, label: str) -> None:
    """Strictly verify a blinding count is exact integer zero (rejects bool/None/NaN/non-zero)."""
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if val is None or isinstance(val, bool):
        raise RuntimeError(f"BLINDING ABORT [{label}]: invalid {key}={val!r}!")
    if isinstance(val, float):
        if (not math.isfinite(val)) or (val != 0.0):
            raise RuntimeError(f"BLINDING ABORT [{label}]: non-zero/non-finite {key}={val!r}!")
        return
    if isinstance(val, (int, np.integer)):
        if int(val) != 0:
            raise RuntimeError(f"BLINDING ABORT [{label}]: {key}={int(val)} != 0!")
        return
    raise RuntimeError(f"BLINDING ABORT [{label}]: unsupported type for {key}={val!r}!")


def assert_gate_a2_noredq_s233(
    *,
    charge_mode: str = "q_raw",
    names: Sequence[str] | None = None,
    label: str = "s233",
    allow_inert_s231_storage: bool = False,
    disallow_time_bin: bool = False,
) -> None:
    """
    Fail-closed Gate A2 check synced 1:1 with `S233BlindingAndIdGuard.h::assertSchema23301NoRedQ`:
      - `charge_mode == "q_raw"` strictly.
      - Zero legacy charge tokens, zero raw-signal tokens, zero `*width*` outside physical silicon allowlist.
      - `allow_inert_s231_storage=True` is permitted ONLY when auditing frozen Stage 231 Schema 23101
        SoA storage; forbidden in all Stage 233 overlays, manifests, outputs, and active features!
      - When `disallow_time_bin=True` (ML/selection feature checks), also rejects `cl_time_bin` / `time_bin`!
    """
    filtered_names = (
        [str(n) for n in names if str(n).lower() != _S233_INERT_S231_STORAGE_COL]
        if (names is not None and allow_inert_s231_storage)
        else (None if names is None else [str(n) for n in names])
    )
    NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
        charge_mode=charge_mode,
        column_names=filtered_names,
        active_features=(None if allow_inert_s231_storage else filtered_names),
        label=label,
    )
    if filtered_names is None:
        return
    bad: list[str] = []
    for nm in filtered_names:
        low = nm.lower()
        if any((p + s).lower() in low for p, s in _S233_FORBIDDEN_TOKEN_PARTS):
            bad.append(nm)
            continue
        stripped = low.replace(_S233_TOK_NOREDQ, "")
        if _S233_TOK_REDQ in stripped:
            bad.append(nm)
            continue
        if ("width" in low) and (low not in _S233_ALLOWED_WIDTH_NAMES):
            bad.append(nm)
            continue
        if disallow_time_bin and ("time_bin" in low or "hitsinthirdtimebin" in low):
            bad.append(nm)
    if bad:
        raise RuntimeError(f"GATE A2 VIOLATION [{label}]: forbidden NoRedQ/width/time_bin column(s): {bad}")


def assert_no_banned_ml_features_s233(
    feature_names: Sequence[str],
    *,
    label: str = "s233_ml_features",
    context_only: bool = True,
) -> None:
    """
    Fail-closed Gate A3 ML feature hygiene guard (100% synced with `S233BlindingAndIdGuard.h`):
      - Rejects ALL Gate A2 tokens, `cl_time_bin`, `time_bin`, `hitsInThirdTimeBin`,
        `pop_frac`, raw `|du|` (`du_mm`, `abs_du_mm`), raw `nc0` / `n_cl_ift` / `n_clusters0`,
        all scintillator/veto/calorimeter features, AND `pull0_diag` when `context_only=True`!
    """
    names = [str(x) for x in feature_names]
    assert_gate_a2_noredq_s233(
        charge_mode="q_raw",
        names=names,
        label=label,
        allow_inert_s231_storage=False,
        disallow_time_bin=True,
    )
    bad: list[str] = []
    for nm in names:
        low = nm.lower()
        if low in ("nc0", "ev_nc0", "n_cl_ift", "n_clusters0", "raw_du", "du", "abs_du"):
            bad.append(nm)
            continue
        if context_only and ("pull0" in low or low == "cl_pull0_diag"):
            bad.append(nm)
            continue
        for p, s in _S233_BANNED_ML_TOKEN_PARTS:
            tok = (p + s).lower()
            if tok and (tok in low):
                bad.append(nm)
                break
    if bad:
        raise RuntimeError(f"GATE A3 ML FEATURE BAN VIOLATION [{label}]: banned feature(s): {bad}")


# ---------------------------------------------------------------------------
# 2. Fail-Closed `NoRedQBlindingGuard-v3.2` (7-View Union Blinding Firewall)
# ---------------------------------------------------------------------------

def _infer_event_row_count_s233(arrs: Mapping[str, np.ndarray]) -> int:
    """Infer event-level row count strictly from event-level keys (NEVER ragged `mt_*` / `cl_*` arrays!)."""
    priority_keys = (
        "uid64",
        "ev_uid64",
        "run",
        "is_mc",
        "flags_s231",
        "flags_s233",
        "flags_s232",
        "t4_pz0",
        "t3_pz0",
        "m9_pz0",
        "m8_pz0",
        "daf_pz0",
    )
    for k in priority_keys:
        if k in arrs:
            a = np.asarray(arrs[k])
            if a.ndim >= 1:
                return int(a.shape[0])
    for k, v in arrs.items():
        ks = str(k)
        if ks.startswith("mt_") or ks.startswith("cl_"):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            return int(v.shape[0])
    return 0


class NoRedQBlindingGuardV32(NoRedQBlindingGuardV3):
    """
    Stage 233 `NoRedQBlindingGuard-v3.2`:
      - Enforces every Stage 231/232 blinding invariant + Gate A2, PLUS:
      - Fail-closed **7-view union blinding** across:
        `[0] Orig_3ST (orig_)`, `[1] CKF_3ST (t3_)`, `[2] CKF_4ST_Fwd (t4_fwd_)`,
        `[3] CKF_4ST_Bwd (t4_bwd_)`, `[4] CKF_4ST_Bi (t4_bi_)`,
        `[5] M8_GsfSpa (t4_m8_, m8_, t4_daf_, daf_)`, `[6] M9_Hybrid (t4_m9_, m9_)`
        + canonical `t4_`.
      - Enforces Commissioning CleanAlignment guard: `stream_tag == 4` permitted
        EXCLUSIVELY on `run in {8294, 11705, 16661}` (`<= 17230`, `is_mc == 0`),
        NEVER on `run > 17230` or arbitrary physics runs!
      - Never borrows `dt0_3/down_3` for `t4_*`/`m8_*`/`m9_*`/`daf_*` views when
        calibrated 4ST timing fails (except audited recovered-4ST timing inheritance).
      - Enforces `blinding_leaked_data_2526 == 0` AND `data_2526_sr_rows == 0`.
    """

    @staticmethod
    def _view_proven_outside_emax(
        arrs: Mapping[str, np.ndarray],
        pfx: str,
        n: int,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return `(active_mask, proven_out_mask, has_view_cols)` for track view prefix `pfx`."""
        pz_k = f"{pfx}pz0"
        val_k = f"{pfx}valid"
        lt_k = f"{pfx}long_tracks"
        if (pz_k not in arrs) and (val_k not in arrs) and (lt_k not in arrs):
            return np.zeros(n, dtype=bool), np.ones(n, dtype=bool), False

        pz = np.asarray(arrs[pz_k], dtype=np.float64) if pz_k in arrs else np.full(n, np.nan)
        trk_valid = (
            (np.asarray(arrs[val_k], dtype=np.int64) != 0)
            if val_k in arrs
            else (np.isfinite(pz) & (pz > 0.0))
        )
        v_lt = (
            (np.asarray(arrs[lt_k], dtype=np.int64) > 0)
            if lt_k in arrs
            else np.zeros(n, dtype=bool)
        )
        active = trk_valid | v_lt

        proven_out = np.isfinite(pz) & (pz > 0.0) & (pz < 70.0)
        if f"{pfx}r_max_s123" in arrs:
            rm = np.asarray(arrs[f"{pfx}r_max_s123"], dtype=np.float64)
            rm_all = np.asarray(arrs[f"{pfx}r_max_all"], dtype=np.float64) if f"{pfx}r_max_all" in arrs else rm
            proven_out |= (
                _is_finite_phys(rm) & (rm > 105.0) & (rm < 500.0)
                & _is_finite_phys(rm_all) & (rm_all > 105.0) & (rm_all < 500.0)
            )
        if f"{pfx}r_ift" in arrs:
            r_ift = np.asarray(arrs[f"{pfx}r_ift"], dtype=np.float64)
            proven_out |= _is_finite_phys(r_ift) & (r_ift > 130.0) & (r_ift < 500.0)
        elif f"{pfx}x_v2" in arrs and f"{pfx}y_v2" in arrs:
            xi = np.asarray(arrs[f"{pfx}x_v2"], dtype=np.float64)
            yi = np.asarray(arrs[f"{pfx}y_v2"], dtype=np.float64)
            r_ift = np.where(_is_finite_phys(xi) & _is_finite_phys(yi), np.hypot(xi, yi), np.nan)
            proven_out |= _is_finite_phys(r_ift) & (r_ift > 130.0) & (r_ift < 500.0)
        elif f"{pfx}x0" in arrs and f"{pfx}y0" in arrs:
            xi = np.asarray(arrs[f"{pfx}x0"], dtype=np.float64)
            yi = np.asarray(arrs[f"{pfx}y0"], dtype=np.float64)
            r_ift = np.where(_is_finite_phys(xi) & _is_finite_phys(yi), np.hypot(xi, yi), np.nan)
            proven_out |= _is_finite_phys(r_ift) & (r_ift > 130.0) & (r_ift < 500.0)

        if f"{pfx}r_vn" in arrs:
            r_vn = np.asarray(arrs[f"{pfx}r_vn"], dtype=np.float64)
            proven_out |= _is_finite_phys(r_vn) & (r_vn > 150.0) & (r_vn < 1000.0)
        elif f"{pfx}x_vn" in arrs and f"{pfx}y_vn" in arrs:
            xvn = np.asarray(arrs[f"{pfx}x_vn"], dtype=np.float64)
            yvn = np.asarray(arrs[f"{pfx}y_vn"], dtype=np.float64)
            r_vn = np.where(_is_finite_phys(xvn) & _is_finite_phys(yvn), np.hypot(xvn, yvn), np.nan)
            proven_out |= _is_finite_phys(r_vn) & (r_vn > 150.0) & (r_vn < 1000.0)

        if f"{pfx}theta_mrad" in arrs:
            th = np.asarray(arrs[f"{pfx}theta_mrad"], dtype=np.float64)
            proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
        elif f"{pfx}px0" in arrs and f"{pfx}py0" in arrs:
            px = np.asarray(arrs[f"{pfx}px0"], dtype=np.float64)
            py = np.asarray(arrs[f"{pfx}py0"], dtype=np.float64)
            th = np.where(
                np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0),
                1000.0 * np.arctan2(np.hypot(px, py), pz),
                np.nan,
            )
            proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)

        return active, proven_out, True

    @classmethod
    def compute_2526_sr_leak_mask_7view(cls, arrs: Mapping[str, np.ndarray]) -> np.ndarray:
        """
        Return boolean mask of ANY leaked/invalid real-data row across ALL 7 Stage 233
        track views (`orig_, t3_, t4_fwd_, t4_bwd_, t4_bi_, t4_m8_/m8_/t4_daf_/daf_,
        t4_m9_/m9_` + `t4_`) plus Commissioning CleanAlignment stream_tag==4 guard!
        """
        n = _infer_event_row_count_s233(arrs)
        if n == 0:
            return np.zeros(0, dtype=bool)

        ev_arrs = {
            k: v for k, v in arrs.items()
            if (not str(k).startswith("mt_")) and (not str(k).startswith("cl_"))
            and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n
        }

        has_s231_flags = "flags_s231" in ev_arrs
        has_s233_flags = "flags_s233" in ev_arrs
        has_s232_flags = "flags_s232" in ev_arrs
        flags_231 = np.asarray(ev_arrs["flags_s231"], dtype=np.uint32) if has_s231_flags else None
        flags_ext = (
            np.asarray(ev_arrs["flags_s233"], dtype=np.uint32)
            if has_s233_flags
            else (np.asarray(ev_arrs["flags_s232"], dtype=np.uint32) if has_s232_flags else None)
        )
        flags = (
            flags_231
            if flags_231 is not None
            else (flags_ext if flags_ext is not None else np.zeros(n, dtype=np.uint32))
        )

        leak_flag_inv_contra = np.zeros(n, dtype=bool)
        if flags_231 is not None and flags_ext is not None:
            leak_flag_inv_contra = ((flags_231 ^ flags_ext) & np.uint32(BLINDING_INVARIANT_FLAG_MASK)) != 0
        flags_union = flags | (flags_ext if flags_ext is not None else np.zeros(n, dtype=np.uint32))

        is_mc = (
            (np.asarray(ev_arrs["is_mc"], dtype=np.int64) != 0)
            if "is_mc" in ev_arrs
            else ((flags & np.uint32(FLAG_IS_MC)) != 0)
        )
        run = np.asarray(ev_arrs["run"], dtype=np.int64) if "run" in ev_arrs else np.zeros(n, dtype=np.int64)
        flag_is_mc = (flags_union & np.uint32(FLAG_IS_MC)) != 0
        leak_run0 = (~is_mc) & ((run <= 0) | flag_is_mc)

        # CleanAlignment commissioning guard: stream_tag == 4 OR bit 28 ONLY allowed on {8294, 11705, 16661} real data!
        is_ca_flag = (flags_union & np.uint32(FLAG_S233_IS_CLEAN_ALIGN_RAW)) != 0
        is_st4 = (
            (np.asarray(ev_arrs["stream_tag"], dtype=np.int64) == 4)
            if "stream_tag" in ev_arrs
            else np.zeros(n, dtype=bool)
        )
        is_ca_claimed = is_st4 | is_ca_flag
        leak_clean_align_guard = is_ca_claimed & (
            is_mc | (~np.isin(run, CLEAN_ALIGN_COMMISSIONING_RUNS)) | (run > MAX_UNBLINDED_RUN_2224)
        )
        # Fail-closed on explicit bit-30 C++ leak sentinel on real 2025-2026 data!
        is_data_2526 = (~is_mc) & (run > MAX_UNBLINDED_RUN_2224)
        leak_bit30 = is_data_2526 & ((flags_union & np.uint32(FLAG_S233_LEAK_GUARD_BIT30)) != 0)

        if not np.any(is_data_2526 | leak_run0 | leak_flag_inv_contra | leak_clean_align_guard | leak_bit30):
            return np.zeros(n, dtype=bool)

        t3_valid_all = (np.asarray(ev_arrs["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in ev_arrs else np.zeros(n, dtype=bool)
        t4_valid_all = (np.asarray(ev_arrs["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in ev_arrs else np.zeros(n, dtype=bool)
        has_3st_or_orig_view = any(
            (f"{p}pz0" in ev_arrs or f"{p}valid" in ev_arrs or f"{p}long_tracks" in ev_arrs)
            for p in ("t3_", "orig_")
        )
        dt0_4 = np.asarray(ev_arrs["dt0_4st"], dtype=np.float64) if "dt0_4st" in ev_arrs else np.full(n, np.nan)
        dt1_4 = np.asarray(ev_arrs["dt1_4st"], dtype=np.float64) if "dt1_4st" in ev_arrs else np.full(n, np.nan)
        t0_4_fin = np.isfinite(np.asarray(ev_arrs["t0_down_4st"], dtype=np.float64)) if "t0_down_4st" in ev_arrs else np.ones(n, dtype=bool)

        rec_col_k = (
            "s233_recovered_4st_cal_ok"
            if "s233_recovered_4st_cal_ok" in ev_arrs
            else ("s232_recovered_4st_cal_ok" if "s232_recovered_4st_cal_ok" in ev_arrs else None)
        )
        rec_4st_cal_ok = (
            (np.asarray(ev_arrs[rec_col_k], dtype=np.int64) != 0)
            & t3_valid_all
            & ((flags & np.uint32(FLAG_DOWN_VALID_3ST)) != 0)
            & t0_4_fin
            & np.isfinite(dt0_4)
            & np.isfinite(dt1_4)
        ) if rec_col_k is not None else np.zeros(n, dtype=bool)

        if has_3st_or_orig_view and (has_s231_flags or ("dist_coll" in ev_arrs)):
            v3_flags = flags
            if bool(np.any(rec_4st_cal_ok)):
                v3_flags = np.where(
                    rec_4st_cal_ok,
                    flags | np.uint32(FLAG_DOWN_VALID_4ST | FLAG_VN0_CAL_VALID_4ST | FLAG_VN1_CAL_VALID_4ST),
                    flags,
                )
            v3_input = {**ev_arrs, "flags_s231": v3_flags} if ((not has_s231_flags) or bool(np.any(rec_4st_cal_ok))) else ev_arrs
            leak_v3 = NoRedQBlindingGuardV3.compute_2526_sr_leak_mask(v3_input)
        else:
            leak_v3 = np.zeros(n, dtype=bool)

        is_coll_flag = (flags & np.uint32(FLAG_IS_COLL)) != 0
        is_noncoll_flag = (flags & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
        bad_bcid_flag = (flags_union & np.uint32(FLAG_BAD_BCID_3564)) != 0
        dead_vn = ((flags_union & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)

        if "dist_coll" in ev_arrs:
            dist_coll = np.asarray(ev_arrs["dist_coll"], dtype=np.int64)
            valid_bcid = (np.abs(dist_coll) < MAX_DIST_COLL) & (~bad_bcid_flag)
            leak_bcid = is_data_2526 & (
                (~valid_bcid)
                | (np.abs(dist_coll) == 1)
                | (is_coll_flag == is_noncoll_flag)
                | (is_coll_flag & (dist_coll != 0))
                | (is_noncoll_flag & (np.abs(dist_coll) <= 1))
            )
            is_coll = valid_bcid & (is_coll_flag | (dist_coll == 0))
        else:
            valid_bcid = ~bad_bcid_flag
            leak_bcid = is_data_2526 & ((~valid_bcid) | (is_coll_flag == is_noncoll_flag))
            is_coll = valid_bcid & is_coll_flag

        leak_stream_sr = np.zeros(n, dtype=bool)
        if "stream_tag" in ev_arrs:
            st_a = np.asarray(ev_arrs["stream_tag"], dtype=np.int64)
            # Neither SR (1) nor CleanAlignment (4) is permitted on run > 17230 real data!
            leak_stream_sr = is_data_2526 & np.isin(st_a, (1, 4))

        flags_unlock = (flags_231 & flags_ext) if (flags_231 is not None and flags_ext is not None) else flags
        is_w1_flag = (flags_unlock & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0
        is_w2_flag = (flags_unlock & np.uint32(FLAG_IS_W2_NEGMIRROR)) != 0
        any_w12_union = (flags_union & np.uint32(BLINDING_UNLOCK_FLAG_MASK)) != 0
        leak_dead_w12 = is_data_2526 & dead_vn & any_w12_union
        leak_flag_emax = is_data_2526 & is_coll & ((flags_union & np.uint32(FLAG_IN_UNION_EMAX)) != 0) & (~(is_w1_flag | is_w2_flag))

        has_pmt_q = (
            ("pmt_q_raw" in ev_arrs)
            and (ev_arrs["pmt_q_raw"].ndim == 2)
            and (ev_arrs["pmt_q_raw"].shape[1] >= 2)
        )
        if has_pmt_q:
            pq = np.asarray(ev_arrs["pmt_q_raw"], dtype=np.float64)
            q0, q1 = pq[:, PMT_VN0], pq[:, PMT_VN1]
            both_q_fin = np.isfinite(q0) & np.isfinite(q1)
            both_q30 = both_q_fin & (q0 >= 30.0) & (q1 >= 30.0)
            any_q30 = both_q_fin & ((q0 >= 30.0) | (q1 >= 30.0))
            if "pmt_status" in ev_arrs and ev_arrs["pmt_status"].ndim == 2 and ev_arrs["pmt_status"].shape[1] >= 2:
                pst = np.asarray(ev_arrs["pmt_status"], dtype=np.int64)
                st_ok = _is_strict_good_timing_status(pst[:, PMT_VN0]) & _is_strict_good_timing_status(pst[:, PMT_VN1])
            else:
                pst = None
                st_ok = np.ones(n, dtype=bool)

            if "pmt_loc" in ev_arrs and ev_arrs["pmt_loc"].ndim == 2 and ev_arrs["pmt_loc"].shape[1] >= 12:
                ploc = np.asarray(ev_arrs["pmt_loc"], dtype=np.float64)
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
            both_q30 = np.ones(n, dtype=bool)
            any_q30 = np.ones(n, dtype=bool)
            st_ok = np.ones(n, dtype=bool)
            uncal_w1_ok = np.zeros(n, dtype=bool)

        has_t4_dt = ("dt0_4st" in ev_arrs) and ("dt1_4st" in ev_arrs)
        has_partial_t4_dt = ("dt0_4st" in ev_arrs) != ("dt1_4st" in ev_arrs)
        has_t3_dt = ("dt0_3st" in ev_arrs) and ("dt1_3st" in ev_arrs)
        has_partial_t3_dt = ("dt0_3st" in ev_arrs) != ("dt1_3st" in ev_arrs)
        any_per_view_dt = any((f"{p}dt0" in ev_arrs or f"{p}dt1" in ev_arrs) for p in SEVEN_VIEW_PREFIXES)
        has_any_timing = has_t4_dt or has_partial_t4_dt or has_t3_dt or has_partial_t3_dt or any_per_view_dt

        dt0_3 = np.asarray(ev_arrs["dt0_3st"], dtype=np.float64) if "dt0_3st" in ev_arrs else dt0_4
        dt1_3 = np.asarray(ev_arrs["dt1_3st"], dtype=np.float64) if "dt1_3st" in ev_arrs else dt1_4
        t0_3_fin = np.isfinite(np.asarray(ev_arrs["t0_down_3st"], dtype=np.float64)) if "t0_down_3st" in ev_arrs else t0_4_fin
        down_4 = (((flags & np.uint32(FLAG_DOWN_VALID_4ST)) != 0) | rec_4st_cal_ok) & t0_4_fin
        down_3 = (((flags & np.uint32(FLAG_DOWN_VALID_3ST)) != 0) & t0_3_fin) if has_t3_dt else down_4
        vn0_4 = (((flags & np.uint32(FLAG_VN0_CAL_VALID_4ST)) != 0) | rec_4st_cal_ok) & np.isfinite(dt0_4)
        vn1_4 = (((flags & np.uint32(FLAG_VN1_CAL_VALID_4ST)) != 0) | rec_4st_cal_ok) & np.isfinite(dt1_4)
        row_any_cal = down_4 | down_3 | np.isfinite(dt0_4) | np.isfinite(dt1_4) | np.isfinite(dt0_3) | np.isfinite(dt1_3)
        for pfx_c in SEVEN_VIEW_PREFIXES:
            if (f"{pfx_c}dt0" in ev_arrs) and (f"{pfx_c}dt1" in ev_arrs):
                row_any_cal |= np.isfinite(np.asarray(ev_arrs[f"{pfx_c}dt0"], dtype=np.float64)) | np.isfinite(
                    np.asarray(ev_arrs[f"{pfx_c}dt1"], dtype=np.float64)
                )
        cal_runs = np.unique(run[row_any_cal]) if np.any(row_any_cal) else np.zeros(0, dtype=np.int64)
        run_has_cal = np.isin(run, cal_runs) if cal_runs.size > 0 else np.zeros(n, dtype=bool)

        in_kin_union_7 = np.zeros(n, dtype=bool)
        any_trk_valid_7 = np.zeros(n, dtype=bool)
        all_views_w1 = np.ones(n, dtype=bool)
        all_views_w2 = np.ones(n, dtype=bool)
        has_any_view_col = False

        for pfx in SEVEN_VIEW_PREFIXES:
            active_v, proven_out_v, has_v = cls._view_proven_outside_emax(ev_arrs, pfx, n)
            if not has_v:
                continue
            has_any_view_col = True
            any_trk_valid_7 |= active_v
            in_kin_union_7 |= active_v & (~proven_out_v)

            if has_any_timing:
                has_dt0_v = f"{pfx}dt0" in ev_arrs
                has_dt1_v = f"{pfx}dt1" in ev_arrs
                if has_dt0_v and has_dt1_v:
                    dt0_v = np.asarray(ev_arrs[f"{pfx}dt0"], dtype=np.float64)
                    dt1_v = np.asarray(ev_arrs[f"{pfx}dt1"], dtype=np.float64)
                    down_v = np.isfinite(dt0_v) & np.isfinite(dt1_v)
                    vn_ok_v = down_v
                    has_cal_v = (active_v & run_has_cal) | down_v
                    cal_w1_v = both_q30 & down_v & vn_ok_v & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                    w1_v = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                    w2_v = (
                        has_cal_v & any_q30 & down_v & vn_ok_v
                        & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                        & (np.maximum(dt0_v, dt1_v) <= 1.5)
                    )
                elif has_dt0_v or has_dt1_v:
                    # Fail-closed on incomplete/one-sided per-view timing (never silently fall back to dt0_4/dt1_4!)
                    w1_v = np.zeros(n, dtype=bool)
                    w2_v = np.zeros(n, dtype=bool)
                elif pfx == "t3_":
                    if has_partial_t3_dt:
                        w1_v = np.zeros(n, dtype=bool)
                        w2_v = np.zeros(n, dtype=bool)
                    else:
                        dt0_v, dt1_v, down_v = dt0_3, dt1_3, down_3
                        vn_ok_v = np.isfinite(dt0_3) & np.isfinite(dt1_3)
                        has_cal_v = (active_v & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v)
                        cal_w1_v = both_q30 & down_v & vn_ok_v & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                        w1_v = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                        w2_v = (
                            has_cal_v & any_q30 & down_v & vn_ok_v
                            & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                            & (np.maximum(dt0_v, dt1_v) <= 1.5)
                        )
                elif pfx == "orig_":
                    if has_partial_t3_dt or has_partial_t4_dt:
                        w1_v = np.zeros(n, dtype=bool)
                        w2_v = np.zeros(n, dtype=bool)
                    else:
                        trk_v_orig = (np.asarray(ev_arrs["orig_valid"], dtype=np.int64) != 0) if "orig_valid" in ev_arrs else active_v
                        use_4_fb = (~t3_valid_all) & t4_valid_all
                        orig_only = trk_v_orig & (~t3_valid_all) & (~t4_valid_all)
                        dt0_v = np.where(use_4_fb, dt0_4, dt0_3)
                        dt1_v = np.where(use_4_fb, dt1_4, dt1_3)
                        down_v = np.where(use_4_fb, down_4, down_3)
                        vn_ok_v = np.where(use_4_fb, vn0_4 & vn1_4, np.isfinite(dt0_3) & np.isfinite(dt1_3))
                        has_cal_v = trk_v_orig & (((~orig_only) & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v))
                        cal_w1_v = both_q30 & down_v & vn_ok_v & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                        w1_std = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                        w2_std = (
                            has_cal_v & any_q30 & down_v & vn_ok_v
                            & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                            & (np.maximum(dt0_v, dt1_v) <= 1.5)
                        )
                        w1_orig_only = is_w1_flag & both_q30 & np.where(run_has_cal, True, uncal_w1_ok)
                        w2_orig_only = is_w2_flag & any_q30 & run_has_cal
                        w1_v = np.where(orig_only & (~has_cal_v), w1_orig_only, w1_std)
                        w2_v = np.where(orig_only & (~has_cal_v), w2_orig_only, w2_std)
                else:
                    # 4ST / M8 / M9 / DAF views: STRICTLY use calibrated 4ST timing ONLY!
                    if has_partial_t4_dt:
                        w1_v = np.zeros(n, dtype=bool)
                        w2_v = np.zeros(n, dtype=bool)
                    else:
                        if has_t4_dt:
                            dt0_v, dt1_v, down_v = dt0_4, dt1_4, down_4
                            vn_ok_v = vn0_4 & vn1_4
                        else:
                            dt0_v = np.full(n, np.nan, dtype=np.float64)
                            dt1_v = np.full(n, np.nan, dtype=np.float64)
                            down_v = np.zeros(n, dtype=bool)
                            vn_ok_v = np.zeros(n, dtype=bool)
                        has_cal_v = (active_v & run_has_cal) | down_v | np.isfinite(dt0_v) | np.isfinite(dt1_v)
                        cal_w1_v = both_q30 & down_v & vn_ok_v & (np.abs(dt0_v) <= 1.5) & (np.abs(dt1_v) <= 1.5)
                        w1_v = np.where(has_cal_v, cal_w1_v, uncal_w1_ok)
                        w2_v = (
                            has_cal_v & any_q30 & down_v & vn_ok_v
                            & (np.minimum(dt0_v, dt1_v) >= -140.0) & (np.minimum(dt0_v, dt1_v) < -1.8)
                            & (np.maximum(dt0_v, dt1_v) <= 1.5)
                        )
                all_views_w1 &= (~active_v) | w1_v
                all_views_w2 &= (~active_v) | w2_v

        has_n3st_col = "n_3st" in ev_arrs
        has_3st_trk_hint = (
            (np.asarray(ev_arrs["n_3st"], dtype=np.int64) > 0)
            if has_n3st_col
            else np.ones(n, dtype=bool)
        )
        has_any_track_flag = (flags_union & np.uint32(FLAG_ANY_TRACK_VIEW_MASK_S233)) != 0
        if has_any_view_col:
            if has_3st_or_orig_view:
                in_kin_union_7 |= ~any_trk_valid_7
                trk_ok_gate = any_trk_valid_7
            elif has_n3st_col:
                any_known_trk = any_trk_valid_7 | has_3st_trk_hint
                in_kin_union_7 |= ~any_known_trk
                trk_ok_gate = any_known_trk
            else:
                any_known_trk = any_trk_valid_7 | has_any_track_flag
                in_kin_union_7 |= ~any_known_trk
                trk_ok_gate = any_known_trk
        else:
            trk_ok_gate = np.ones(n, dtype=bool)

        if has_any_timing and has_any_view_col:
            w12_ok_7 = ((is_w1_flag & all_views_w1) | (is_w2_flag & all_views_w2)) & st_ok & trk_ok_gate & (~dead_vn)
        elif has_pmt_q:
            w12_ok_7 = (((is_w1_flag & both_q30) | (is_w2_flag & any_q30)) & st_ok) & trk_ok_gate & (~dead_vn)
        else:
            w12_ok_7 = (is_w1_flag | is_w2_flag) & trk_ok_gate & (~dead_vn)

        leak_w12_contra = np.zeros(n, dtype=bool)
        if flags_231 is not None and flags_ext is not None:
            leak_w12_contra = (
                is_data_2526 & is_coll & in_kin_union_7
                & (((flags_231 ^ flags_ext) & np.uint32(BLINDING_UNLOCK_FLAG_MASK)) != 0)
            )
        leak_7view = is_data_2526 & is_coll & in_kin_union_7 & (~w12_ok_7)
        return (
            leak_run0 | leak_flag_inv_contra | leak_w12_contra | leak_clean_align_guard | leak_bit30
            | leak_v3 | leak_bcid | leak_stream_sr | leak_dead_w12 | leak_flag_emax | leak_7view
        )

    @classmethod
    def assert_zero_2526_sr_leak_v32(
        cls,
        arrs: Mapping[str, np.ndarray] | None = None,
        manifest: Mapping[str, Any] | None = None,
        *,
        label: str = "s233",
        require_sr_rows_key: bool = False,
        allow_inert_s231_storage: bool = False,
    ) -> int:
        """Fail-closed Stage 233 v3.2 blinding & Gate A2 NoRedQ assertion across manifest + 7-view arrays."""
        if manifest is not None:
            assert_gate_a2_noredq_s233(
                charge_mode=str(manifest.get("charge_mode", "q_raw")),
                names=[str(k) for k in manifest.keys()],
                label=label,
                allow_inert_s231_storage=False,
            )
            if "blinding_leaked_data_2526" not in manifest:
                raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
            _assert_zero_int_strict_s233(manifest["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
            if require_sr_rows_key or ("data_2526_sr_rows" in manifest):
                if "data_2526_sr_rows" not in manifest:
                    raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
                _assert_zero_int_strict_s233(manifest["data_2526_sr_rows"], "data_2526_sr_rows", label)
            if "n_sr_events_in_align_fit" in manifest:
                _assert_zero_int_strict_s233(manifest["n_sr_events_in_align_fit"], "n_sr_events_in_align_fit", label)
            if "n_era_a_sr_in_ml_train" in manifest:
                _assert_zero_int_strict_s233(manifest["n_era_a_sr_in_ml_train"], "n_era_a_sr_in_ml_train", label)
            if "n_eraA_sr_in_train_or_coral" in manifest:
                _assert_zero_int_strict_s233(manifest["n_eraA_sr_in_train_or_coral"], "n_eraA_sr_in_train_or_coral", label)
            if "n_2526_sr_in_train_or_coral" in manifest:
                _assert_zero_int_strict_s233(manifest["n_2526_sr_in_train_or_coral"], "n_2526_sr_in_train_or_coral", label)
        if arrs is not None:
            assert_gate_a2_noredq_s233(
                charge_mode="q_raw",
                names=[str(k) for k in arrs.keys()],
                label=label,
                allow_inert_s231_storage=allow_inert_s231_storage,
            )
            for sk_cnt in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
                if sk_cnt in arrs:
                    _assert_zero_int_strict_s233(arrs[sk_cnt], sk_cnt, label)
            leak_mask = cls.compute_2526_sr_leak_mask_7view(arrs)
            n_leak = int(np.count_nonzero(leak_mask))
            if n_leak != 0:
                raise RuntimeError(
                    f"BLINDING ABORT [{label}]: detected {n_leak} leaked/invalid 2025-2026 SR rows (v3.2 7-view guard)!"
                )
        return 0


# ---------------------------------------------------------------------------
# 3. Drop-In `uid64` Splice Engine (`splice_s233_into_s231_soa`)
# ---------------------------------------------------------------------------

def _is_prob_tracking_scheme_s233(canon_tag: str) -> bool:
    return canon_tag in ("S232-Opt", "M8-Math", "M9-Hybrid", "M10-Opt")


def _scheme_overlay_prefixes_s233(
    canon_tag: str,
    *,
    allow_generic_t4: bool = True,
    allow_raw_daf: bool = True,
) -> tuple[str, ...]:
    """Ordered overlay column prefix search order for a canonical Stage 233 scheme tag."""
    tail = ("t4_",) if allow_generic_t4 else ()
    daf_fb = ("daf_",) if allow_raw_daf else ()
    if canon_tag in ("M10-Opt", "M9-Hybrid"):
        return ("t4_m9_", "m9_", "s233_m9_", "m9_hybrid_") + daf_fb + tail
    if canon_tag == "M8-Math":
        return ("t4_m8_", "m8_", "s233_m8_", "m8_math_") + daf_fb + tail
    if canon_tag == "S232-Opt":
        return ("t4_daf_", "daf_", "s232_opt_", "t4_m7_", "m7_") + tail
    if canon_tag == "92edaf0d-Bi":
        return ("t4_bi_", "bi_", "r2_", "92edaf0d_bi_") + tail
    if canon_tag == "Fwd":
        return ("t4_fwd_", "fwd_") + tail
    if canon_tag == "Bwd":
        return ("t4_bwd_", "bwd_") + tail
    return ("t4_",)


def _extract_mt_collection_view_s233(
    overlay: Mapping[str, np.ndarray],
    canon_tag: str,
) -> dict[str, np.ndarray]:
    """
    Extract per-event bipartite-matched view from C++ ragged `mt_*` arrays for non-DAF
    CKF schemes (`92edaf0d-Bi`, `Fwd`, `Bwd`) using exact 18-plane St1-3 pairing!
    """
    coll_map = {
        "Fwd": (MT_COLL_CKF_4ST_FWD, "t4_fwd_"),
        "Bwd": (MT_COLL_CKF_4ST_BWD, "t4_bwd_"),
        "92edaf0d-Bi": (MT_COLL_CKF_4ST_BI, "t4_bi_"),
    }
    if canon_tag not in coll_map or "mt_evt_off" not in overlay or "mt_coll" not in overlay:
        return {}
    try:
        import s233_benchmark_and_closure as mod2_bench
    except ImportError:
        import s232_cluster_assoc_and_benchmark as mod2_bench

    target_coll, dst_pfx = coll_map[canon_tag]
    pair = mod2_bench.pair_collection_across_events(overlay, target_coll)
    idx = pair["matched4_mt_idx"]
    valid = idx >= 0
    si = np.where(valid, idx, 0)
    n_ev = int(len(overlay["uid64"]))
    lt_arr = np.where(
        valid,
        np.maximum(np.asarray(pair["n_4st_evt"], dtype=np.int32), np.int32(1)),
        np.int32(0),
    ).astype(np.int32)
    out: dict[str, np.ndarray] = {
        f"{dst_pfx}valid": valid.astype(np.uint8),
        "t4_valid": valid.astype(np.uint8),
        f"{dst_pfx}long_tracks": lt_arr,
        "t4_long_tracks": lt_arr,
    }
    mt_cols = (
        ("charge", np.int8, 0),
        ("n_layers", np.int32, 0),
        ("n_hits_st0", np.int32, 0),
        ("n_planes_st0", np.int32, 0),
        ("hit_set", np.uint32, 0),
        ("p0", np.float32, np.nan),
        ("px0", np.float32, np.nan),
        ("py0", np.float32, np.nan),
        ("pz0", np.float32, np.nan),
        ("x0", np.float32, np.nan),
        ("y0", np.float32, np.nan),
        ("z0", np.float32, np.nan),
        ("chi2", np.float32, np.nan),
        ("ndof", np.float32, np.nan),
        ("r_max_s123", np.float32, np.nan),
        ("r_max_all", np.float32, np.nan),
    )
    for col, dt, fill_v in mt_cols:
        mk = f"mt_{col}"
        if mk in overlay and len(overlay[mk]) > 0:
            vals = np.asarray(overlay[mk], dtype=dt)[si]
            arr_v = np.where(valid, vals, dt(fill_v)).astype(dt)
            out[f"{dst_pfx}{col}"] = arr_v
            out[f"t4_{col}"] = arr_v

    if all(f"{dst_pfx}{k}" in out for k in ("x0", "y0", "z0", "px0", "py0", "pz0")):
        ext = _extrapolate_field_free_upstream(
            valid,
            out[f"{dst_pfx}x0"], out[f"{dst_pfx}y0"], out[f"{dst_pfx}z0"],
            out[f"{dst_pfx}px0"], out[f"{dst_pfx}py0"], out[f"{dst_pfx}pz0"],
        )
        for k_e, v_e in ext.items():
            out[f"{dst_pfx}{k_e}"] = v_e
            out[f"t4_{k_e}"] = v_e

    out["mt_pair_jaccard"] = np.asarray(pair["jaccard"], dtype=np.float64)
    out["mt_pair_n_shared"] = np.asarray(pair["n_shared"], dtype=np.uint8)
    assert out["t4_valid"].shape == (n_ev,)
    return out


def splice_s233_into_s231_soa(
    s231_soa: Mapping[str, np.ndarray],
    s233_overlay: Mapping[str, np.ndarray] | None,
    scheme_tag: str = "M10-Opt",
    *,
    s231_scores: Mapping[str, np.ndarray] | None = None,
    is_data: bool = False,
    cat_id_encoding: str = "s232_0_3",
    expected_active_mask: np.ndarray | None = None,
    verify_immutability: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Clean drop-in `uid64` splice for Stage 233 (`R0`, `S232-Opt`, `92edaf0d-Bi`,
    `Fwd`, `Bwd`, `M8-Math`, `M9-Hybrid`, `M10-Opt`):
      - Replaces ONLY `t4_*` track columns & Stage 233 scores/categories while proving
        100% immutability of all protected Stage 231 columns (`t3_*`, `orig_*`, `pmt_*`,
        `calo_*`, `truth_*`, `flags_s231`, `uid64`, `run`, `event_id`, `sample_weight`).
      - Inherits ALL battle-tested Stage 232 fixes: NEP-50 `~np.uint32(0x3F << 18)`,
        `allow_inert_s231_storage=True` strictly on frozen S231 SoA, `is_cr_row`
        (`pmax < 99 & ~scint_ok`), recovered-4ST timing inheritance keeping `flags_s231`
        immutable, and `t4_long_tracks` synchronization!
      - Fail-closed on missing/empty overlays for any non-`R0` scheme!
    """
    canon_tag = canonicalize_s233_scheme_tag(scheme_tag)

    assert_gate_a2_noredq_s233(
        charge_mode="q_raw",
        names=list(s231_soa.keys()),
        label=f"splice_s231:{canon_tag}",
        allow_inert_s231_storage=True,
    )
    if is_data:
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            arrs=s231_soa, label=f"splice_pre_s231:{canon_tag}", allow_inert_s231_storage=True
        )

    spliced_soa: dict[str, np.ndarray] = dict(s231_soa)
    spliced_scores: dict[str, np.ndarray] = dict(s231_scores) if s231_scores is not None else {}

    n_s231 = int(len(s231_soa["uid64"])) if "uid64" in s231_soa else 0
    if canon_tag == "R0":
        checked = _verify_immutable_arrays(s231_soa, spliced_soa) if verify_immutability else []
        return spliced_soa, spliced_scores, {
            "scheme_tag": canon_tag,
            "mode": "r0_passthrough",
            "n_s231_rows": n_s231,
            "n_overlay_rows": 0,
            "n_matched": 0,
            "match_rate_pct": 100.0,
            "replaced_t4_cols": [],
            "updated_score_cols": [],
            "s233_cat_id_updated": False,
            "immutable_cols_verified": len(checked),
            "blinding_leaked_data_2526": 0,
        }

    spliced_scores.pop("scheme_C2_cat_id", None)

    if s233_overlay is None or len(s233_overlay) == 0:
        raise RuntimeError(
            f"SPLICE ABORT [{canon_tag}]: non-R0 scheme requires a non-empty s233_overlay (refusing silent R0 passthrough)!"
        )

    assert_gate_a2_noredq_s233(
        charge_mode="q_raw", names=list(s233_overlay.keys()), label=f"splice_overlay:{canon_tag}"
    )
    if is_data:
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(arrs=s233_overlay, label=f"splice_pre_overlay:{canon_tag}")

    if "uid64" not in s231_soa or "uid64" not in s233_overlay:
        raise KeyError("Both s231_soa and s233_overlay MUST contain 'uid64' for exact drop-in splice!")

    uid_base = np.asarray(s231_soa["uid64"], dtype=np.uint64)
    uid_ov = np.asarray(s233_overlay["uid64"], dtype=np.uint64)
    n_ov = int(uid_ov.size)
    if n_ov == 0:
        raise RuntimeError(f"SPLICE ABORT [{canon_tag}]: s233_overlay has 0 rows!")

    if np.unique(uid_base).size != n_s231:
        raise RuntimeError(f"SPLICE ERROR [{canon_tag}]: duplicate uid64 keys detected in s231_soa!")
    if np.unique(uid_ov).size != n_ov:
        raise RuntimeError(f"SPLICE ERROR [{canon_tag}]: duplicate uid64 keys detected in s233_overlay!")

    order_base = np.argsort(uid_base, kind="mergesort")
    uid_base_sorted = uid_base[order_base]
    pos = np.searchsorted(uid_base_sorted, uid_ov)
    in_bounds = pos < n_s231
    matched = np.zeros(n_ov, dtype=bool)
    matched[in_bounds] = uid_base_sorted[pos[in_bounds]] == uid_ov[in_bounds]
    n_matched = int(np.count_nonzero(matched))
    if n_matched != n_ov:
        raise RuntimeError(
            f"SPLICE ERROR [{canon_tag}]: only {n_matched}/{n_ov} s233_overlay uid64 keys matched s231_soa (100% required)!"
        )
    dst_idx = order_base[pos]

    for key_id in ("run", "event_id"):
        if key_id in s231_soa:
            if key_id not in s233_overlay:
                raise KeyError(
                    f"SPLICE KEY ERROR [{canon_tag}]: s231_soa contains {key_id!r} but s233_overlay omits it!"
                )
            b_v = np.asarray(s231_soa[key_id], dtype=np.int64)[dst_idx]
            o_v = np.asarray(s233_overlay[key_id], dtype=np.int64)
            if not np.array_equal(b_v, o_v):
                n_bad = int(np.count_nonzero(b_v != o_v))
                raise RuntimeError(
                    f"SPLICE KEY MISMATCH [{canon_tag}]: {n_bad}/{n_ov} rows disagreed on {key_id!r} after uid64 join!"
                )

    n_view7_dropped = 0
    for _drop_k in ("n_view7_blinded_dropped", "n_view67_blinded_dropped", "n_view6_blinded_dropped"):
        if _drop_k in s233_overlay:
            n_view7_dropped = int(np.asarray(s233_overlay[_drop_k]).item())
            break
    if expected_active_mask is not None:
        exp_m = np.asarray(expected_active_mask, dtype=bool)
        if exp_m.shape != (n_s231,):
            raise ValueError(f"expected_active_mask shape {exp_m.shape} != ({n_s231},)")
        covered = np.zeros(n_s231, dtype=bool)
        covered[dst_idx] = True
        uncov_m = exp_m & (~covered)
        if "run" in s231_soa and is_data:
            rn_b = np.asarray(s231_soa["run"], dtype=np.int64)
            n_uncov_ea = int(np.count_nonzero(uncov_m & (rn_b <= MAX_UNBLINDED_RUN_2224)))
            n_uncov_eb = int(np.count_nonzero(uncov_m & (rn_b > MAX_UNBLINDED_RUN_2224)))
            if n_uncov_ea > 0:
                raise RuntimeError(
                    f"SPLICE COVERAGE ERROR [{canon_tag}]: {n_uncov_ea} expected Era-A (run <= {MAX_UNBLINDED_RUN_2224}) "
                    "active events missing!"
                )
            if n_uncov_eb > n_view7_dropped:
                raise RuntimeError(
                    f"SPLICE COVERAGE ERROR [{canon_tag}]: {n_uncov_eb} expected Era-B active events missing "
                    f"(exceeds audited blinded_dropped={n_view7_dropped})!"
                )
        else:
            n_uncovered = int(np.count_nonzero(uncov_m))
            allowed_drop = n_view7_dropped if is_data else 0
            if n_uncovered > allowed_drop:
                raise RuntimeError(
                    f"SPLICE COVERAGE ERROR [{canon_tag}]: {n_uncovered} expected active events missing "
                    f"(exceeds allowed={allowed_drop})!"
                )

    is_prob_scheme = _is_prob_tracking_scheme_s233(canon_tag)
    has_prob_overlay_cols = any(
        k in s233_overlay
        for k in (
            "m9_valid", "t4_m9_valid", "m8_valid", "t4_m8_valid",
            "daf_valid", "t4_daf_valid", "m8_kappa_gsf", "m9_kappa_gsf", "m7_kappa_bma",
        )
    )
    mt_view = _extract_mt_collection_view_s233(s233_overlay, canon_tag)

    # Exact alias lookup prefixes for scheme-scoped score/cat keys (e.g. `M9-Hybrid__cat_id`, `M9_Hybrid__cat_id`, `S233_M9_Hybrid__cat_id`)
    scheme_key_prefixes = tuple(dict.fromkeys([
        canon_tag,
        canon_tag.replace("-", "_"),
        scheme_tag,
        scheme_tag.replace("-", "_"),
        *([k for k, v in SCHEME_TAG_ALIASES_S233.items() if v == canon_tag]),
        *(["M9-Hybrid", "M9_Hybrid", "S233_M9_Hybrid"] if canon_tag == "M10-Opt" else []),
    ]))

    if (not is_prob_scheme) and (not mt_view):
        non_prob_pfxs = _scheme_overlay_prefixes_s233(canon_tag, allow_generic_t4=False)
        has_scheme_pfx = any(any(k.startswith(p) for k in s233_overlay) for p in non_prob_pfxs)
        has_scheme_cat = any(f"{sp}__cat_id" in s233_overlay for sp in scheme_key_prefixes)
        if has_prob_overlay_cols and (not has_scheme_pfx) and (not has_scheme_cat):
            raise RuntimeError(
                f"SPLICE ABORT [{canon_tag}]: received M8/M9/DAF-only overlay lacking `mt_*` and `{canon_tag}`-specific "
                "track columns (refusing to bleed probabilistic tracks into CKF scheme)!"
            )

    effective_ov: dict[str, np.ndarray] = dict(s233_overlay)
    if mt_view:
        effective_ov.update(mt_view)

    allow_gen_t4 = is_prob_scheme or (not has_prob_overlay_cols)
    is_multi_scheme_splice = any(
        k in s233_overlay for k in ("M7_92edaf__cat_id", "t4_daf_valid", "t4_m9_valid", "t4_m8_valid")
    )
    prefixes = _scheme_overlay_prefixes_s233(
        canon_tag,
        allow_generic_t4=allow_gen_t4,
        allow_raw_daf=(not is_multi_scheme_splice),
    )
    # On already-audited 2025-2026 CR data (`is_mc == 0`, `run > MAX_UNBLINDED_RUN_2224`,
    # `stream_tag in {2,3}`), never overwrite a 4ST-only (`orig_valid==0 & t3_valid==0 &
    # t4_valid==1`) CR row down to 0 tracks when a 3ST-paired stock CKF view (e.g.
    # `92edaf0d-Bi`) has `valid==0` due to absent `CKF_3ST`. Filtering those rows out of
    # `(effective_ov, dst_idx)` atomically BEFORE any `t4_*` / score / timing write preserves
    # 100% of their pre-audited Stage-231 state (ZERO partial clobber) while keeping
    # `NoRedQBlindingGuardV32` 100% untouched & fail-closed.
    n_ov_orig = n_ov
    keep_s231_2526_cr = np.zeros(n_ov, dtype=bool)
    valid_src_key = next((f"{pfx}valid" for pfx in prefixes if f"{pfx}valid" in effective_ov), None)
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
        v4_new_d = np.asarray(effective_ov[valid_src_key], dtype=np.int64) != 0
        keep_s231_2526_cr = (
            is_real_d
            & (rn_d > MAX_UNBLINDED_RUN_2224)
            & np.isin(st_d, (2, 3))
            & (~v3_old_d)
            & (~vo_old_d)
            & v4_old_d
            & (~v4_new_d)
        )
    n_preserved_2526_cr = int(np.count_nonzero(keep_s231_2526_cr))
    if n_preserved_2526_cr > 0:
        upd_mask = ~keep_s231_2526_cr
        effective_ov = _filter_overlay_by_row_mask(effective_ov, upd_mask)
        dst_idx = dst_idx[upd_mask]
        n_ov = int(dst_idx.size)

    replaced_t4: list[str] = []
    for suf in SPLICABLE_T4_SUFFIXES:
        src_key = None
        for pfx in prefixes:
            cand = f"{pfx}{suf}"
            if cand in effective_ov:
                src_key = cand
                break
        if src_key is None and suf in ("n_hits_st0", "n_planes_st0"):
            for sp in scheme_key_prefixes:
                cand_st0 = f"{sp}__t4_{suf}"
                if cand_st0 in effective_ov:
                    src_key = cand_st0
                    break
        if src_key is None and is_prob_scheme and suf == "n_hits_st0" and "n_planes_active" in effective_ov:
            src_key = "n_planes_active"
        elif src_key is None and is_prob_scheme and suf == "n_planes_st0" and "n_layers_active" in effective_ov:
            src_key = "n_layers_active"
        if src_key is None:
            continue
        dst_key = f"t4_{suf}"
        ov_arr = np.asarray(effective_ov[src_key])
        if ov_arr.ndim < 1 or ov_arr.shape[0] != n_ov:
            raise RuntimeError(f"SPLICE SHAPE ERROR [{canon_tag}]: {src_key} has shape {ov_arr.shape} vs n_ov={n_ov}!")
        if dst_key in s231_soa:
            base_arr = np.asarray(s231_soa[dst_key])
            out_arr = np.array(base_arr, copy=True)
            out_arr[dst_idx] = ov_arr.astype(out_arr.dtype, copy=False)
        else:
            fill_v = np.nan if np.issubdtype(ov_arr.dtype, np.floating) else 0
            out_arr = np.full((n_s231,) + ov_arr.shape[1:], fill_v, dtype=ov_arr.dtype)
            out_arr[dst_idx] = ov_arr
        out_arr.setflags(write=False)
        spliced_soa[dst_key] = out_arr
        replaced_t4.append(dst_key)

    if (
        (not is_prob_scheme)
        and ("t4_x_vn" not in replaced_t4)
        and all(k in replaced_t4 for k in ("t4_valid", "t4_x0", "t4_y0", "t4_z0", "t4_px0", "t4_py0", "t4_pz0"))
    ):
        ext_sub = _extrapolate_field_free_upstream(
            spliced_soa["t4_valid"][dst_idx] != 0,
            spliced_soa["t4_x0"][dst_idx], spliced_soa["t4_y0"][dst_idx], spliced_soa["t4_z0"][dst_idx],
            spliced_soa["t4_px0"][dst_idx], spliced_soa["t4_py0"][dst_idx], spliced_soa["t4_pz0"][dst_idx],
        )
        for k_e, v_e in ext_sub.items():
            dst_k = f"t4_{k_e}"
            if dst_k in s231_soa:
                arr_e = np.array(s231_soa[dst_k], copy=True)
                arr_e[dst_idx] = v_e.astype(arr_e.dtype, copy=False)
            else:
                arr_e = np.full(n_s231, np.nan, dtype=np.float32)
                arr_e[dst_idx] = v_e
            arr_e.setflags(write=False)
            spliced_soa[dst_k] = arr_e
            replaced_t4.append(dst_k)

    nh0_sub = spliced_soa["t4_n_hits_st0"][dst_idx] if "t4_n_hits_st0" in spliced_soa else None
    np0_sub = spliced_soa["t4_n_planes_st0"][dst_idx] if "t4_n_planes_st0" in spliced_soa else None
    if ("t4_hit_set" in replaced_t4) or ((nh0_sub is not None) and (np0_sub is not None)):
        hs_base = (
            np.array(spliced_soa["t4_hit_set"], dtype=np.uint32, copy=True)
            if "t4_hit_set" in spliced_soa
            else np.zeros(n_s231, dtype=np.uint32)
        )
        hs_base[dst_idx] = _normalize_t4_hit_set_ift_bits(hs_base[dst_idx], nh0_sub, np0_sub)
        hs_base.setflags(write=False)
        spliced_soa["t4_hit_set"] = hs_base
        if "t4_hit_set" not in replaced_t4:
            replaced_t4.append("t4_hit_set")

    if (
        is_prob_scheme
        and ("t4_r_max_s123" not in replaced_t4)
        and ("t3_r_max_s123" in s231_soa)
        and any(k in effective_ov for k in ("m9_valid", "m8_valid", "daf_valid", "t4_m9_valid", "t4_m8_valid", "t4_daf_valid"))
    ):
        rm_base = (
            np.array(s231_soa["t4_r_max_s123"], dtype=np.float32, copy=True)
            if "t4_r_max_s123" in s231_soa
            else np.full(n_s231, np.nan, dtype=np.float32)
        )
        rm_base[dst_idx] = np.asarray(s231_soa["t3_r_max_s123"], dtype=np.float32)[dst_idx]
        rm_base.setflags(write=False)
        spliced_soa["t4_r_max_s123"] = rm_base
        replaced_t4.append("t4_r_max_s123")

    updated_scores: list[str] = []
    for st0_k in ("t4_n_hits_st0", "t4_n_planes_st0"):
        if st0_k in replaced_t4:
            spliced_scores[st0_k] = spliced_soa[st0_k]
            updated_scores.append(st0_k)

    enc_use = cat_id_encoding
    if "cat_id_encoding" in effective_ov:
        raw_enc = effective_ov["cat_id_encoding"]
        enc_use = str(raw_enc.item() if isinstance(raw_enc, np.ndarray) else raw_enc)
    if str(enc_use).lower() == "s233_0_3":
        enc_use = "s232_0_3"

    allow_unscoped_scores = is_prob_scheme or ((not mt_view) and (not has_prob_overlay_cols))
    cat_key_cands: list[str] = []
    for sp in scheme_key_prefixes:
        cat_key_cands.append(f"{sp}__cat_id")
        cat_key_cands.append(f"{sp.lower().replace('-', '_')}_cat_id")
    if allow_unscoped_scores:
        cat_key_cands.extend(["scheme_C2_cat_id", "cat_id"])
    cat_src = next((k for k in cat_key_cands if k in effective_ov), None)
    if cat_src is not None:
        cat_norm = _normalize_cat_id_to_s231(np.asarray(effective_ov[cat_src]), encoding=enc_use)
        out_cat = np.full(n_s231, CAT_FAIL, dtype=np.int8)
        out_cat[dst_idx] = cat_norm
        out_cat.setflags(write=False)
        spliced_scores["scheme_C2_cat_id"] = out_cat
        updated_scores.append("scheme_C2_cat_id")
    elif allow_unscoped_scores and all(k in effective_ov for k in ("is_cat_a", "is_cat_b1", "is_cat_b2")):
        ca = np.asarray(effective_ov["is_cat_a"], dtype=bool)
        cb1 = np.asarray(effective_ov["is_cat_b1"], dtype=bool)
        cb2 = np.asarray(effective_ov["is_cat_b2"], dtype=bool)
        if bool(np.any((ca & cb1) | (ca & cb2) | (cb1 & cb2))):
            raise RuntimeError(f"SPLICE ERROR [{canon_tag}]: overlapping boolean Cat-A/B1/B2 masks in overlay!")
        cat_ov = np.full(n_ov, CAT_FAIL, dtype=np.int8)
        cat_ov[ca] = CAT_A_4ST_CLEAN
        cat_ov[cb1] = CAT_B1_3ST_SHWFB
        cat_ov[cb2] = CAT_B2_3ST_PBSB
        out_cat = np.full(n_s231, CAT_FAIL, dtype=np.int8)
        out_cat[dst_idx] = cat_ov
        out_cat.setflags(write=False)
        spliced_scores["scheme_C2_cat_id"] = out_cat
        updated_scores.append("scheme_C2_cat_id")

    for canon_k, aliases in S233_SCORE_CANONICAL_AND_ALIASES:
        if (not is_prob_scheme) and (canon_k in _S233_NON_CKF_SCORE_KEYS):
            continue
        if canon_k in ("t4_n_hits_st0", "t4_n_planes_st0") and (canon_k in updated_scores):
            continue
        ov_k = None
        for a in aliases:
            for sp in scheme_key_prefixes:
                if f"{sp}__{a}" in effective_ov:
                    ov_k = f"{sp}__{a}"
                    break
            if ov_k is not None:
                break
        if ov_k is None and allow_unscoped_scores:
            for a in aliases:
                if a in effective_ov:
                    ov_k = a
                    break
        if ov_k is None:
            continue
        ov_s = np.asarray(effective_ov[ov_k])
        if ov_s.ndim < 1 or ov_s.shape[0] != n_ov:
            raise RuntimeError(f"SPLICE SCORE SHAPE ERROR [{canon_tag}]: {ov_k} has shape {ov_s.shape} vs n_ov={n_ov}!")
        if canon_k in spliced_scores:
            out_s = np.array(spliced_scores[canon_k], copy=True)
            out_s[dst_idx] = ov_s.astype(out_s.dtype, copy=False)
        else:
            fill_s = np.nan if np.issubdtype(ov_s.dtype, np.floating) else 0
            out_s = np.full((n_s231,) + ov_s.shape[1:], fill_s, dtype=ov_s.dtype)
            out_s[dst_idx] = ov_s
        out_s.setflags(write=False)
        spliced_scores[canon_k] = out_s
        updated_scores.append(canon_k)

    # Refresh `S_q_4st` cleanly from Stage 233 GSF (or Stage 232 BMA) kappa/sigma_kappa!
    kappa_pair = None
    if canon_tag in ("M10-Opt", "M9-Hybrid") and ("m9_kappa_gsf" in spliced_scores) and ("m9_sigma_kappa_gsf" in spliced_scores):
        kappa_pair = ("m9_kappa_gsf", "m9_sigma_kappa_gsf")
    elif canon_tag in ("M10-Opt", "M9-Hybrid", "M8-Math") and ("m8_kappa_gsf" in spliced_scores) and ("m8_sigma_kappa_gsf" in spliced_scores):
        kappa_pair = ("m8_kappa_gsf", "m8_sigma_kappa_gsf")
    elif is_prob_scheme and ("m7_kappa_bma" in spliced_scores) and ("m7_sigma_kappa_bma" in spliced_scores):
        kappa_pair = ("m7_kappa_bma", "m7_sigma_kappa_bma")

    if kappa_pair is not None:
        kb = np.asarray(spliced_scores[kappa_pair[0]], dtype=np.float64)
        sb = np.asarray(spliced_scores[kappa_pair[1]], dtype=np.float64)
        sq_new = (
            np.array(spliced_scores["S_q_4st"], dtype=np.float64, copy=True)
            if "S_q_4st" in spliced_scores
            else np.full(n_s231, np.nan, dtype=np.float64)
        )
        ok_k = np.isfinite(kb[dst_idx]) & np.isfinite(sb[dst_idx]) & (sb[dst_idx] > 1.0e-12)
        sq_new[dst_idx] = np.where(ok_k, np.abs(kb[dst_idx]) / np.maximum(sb[dst_idx], 1.0e-12), np.nan)
        sq_new.setflags(write=False)
        spliced_scores["S_q_4st"] = sq_new
        if "S_q_4st" not in updated_scores:
            updated_scores.append("S_q_4st")
    elif (not is_prob_scheme) and ("S_q_4st" not in updated_scores):
        spliced_scores.pop("S_q_4st", None)

    if (not is_prob_scheme) and ("t4_valid" in replaced_t4) and ("scheme_C2_cat_id" not in updated_scores):
        mt_v4 = np.asarray(spliced_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        c2_mt = np.asarray(spliced_soa["t4_chi2"][dst_idx], dtype=np.float64) if "t4_chi2" in spliced_soa else np.full(n_ov, np.nan)
        nd_mt = np.asarray(spliced_soa["t4_ndof"][dst_idx], dtype=np.float64) if "t4_ndof" in spliced_soa else np.full(n_ov, 15.0)
        c2n_mt = c2_mt / np.maximum(nd_mt, 1.0)
        mt_good = mt_v4 & np.isfinite(c2n_mt) & (c2n_mt < 14.0)
        for sc_k, pass_val, fail_val in (
            ("dchi2_ift", 0.5, 99.0),
            ("Z_ift", 0.0, 99.0),
            ("D2_ift", 1.0, 99.0),
            ("z_kink", 0.2, 99.0),
        ):
            if sc_k in spliced_scores:
                base_sc = np.array(spliced_scores[sc_k], dtype=np.float64, copy=True)
                base_sc[dst_idx] = np.where(mt_good, pass_val, fail_val)
                base_sc.setflags(write=False)
                spliced_scores[sc_k] = base_sc
        if ("t4_p0" in replaced_t4) and ("t3_p0" in s231_soa):
            p4_mt = np.asarray(spliced_soa["t4_p0"][dst_idx], dtype=np.float64)
            p3_base = np.asarray(s231_soa["t3_p0"], dtype=np.float64)[dst_idx]
            dp_mt = np.where(
                mt_v4 & np.isfinite(p4_mt) & np.isfinite(p3_base) & (p3_base > 1.0),
                np.abs(p4_mt - p3_base) / np.maximum(p3_base, 1.0),
                0.99,
            )
            dp_arr = (
                np.array(spliced_scores["delta_p10_4st"], dtype=np.float64, copy=True)
                if "delta_p10_4st" in spliced_scores
                else np.full(n_s231, 0.99, dtype=np.float64)
            )
            dp_arr[dst_idx] = dp_mt
            dp_arr.setflags(write=False)
            spliced_scores["delta_p10_4st"] = dp_arr

    if (len(replaced_t4) == 0) and ("scheme_C2_cat_id" not in updated_scores):
        raise RuntimeError(
            f"SPLICE ABORT [{canon_tag}]: overlay matched {n_matched} rows but updated 0 t4_* columns "
            "and 0 scheme_C2_cat_id entries!"
        )

    if ("t4_valid" in replaced_t4) and ("t4_n_layers" not in replaced_t4):
        v4_new_sub = np.asarray(spliced_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        if bool(np.any(v4_new_sub)):
            np0_v = np.asarray(spliced_soa["t4_n_planes_st0"][dst_idx], dtype=np.int64) if "t4_n_planes_st0" in spliced_soa else np.full(n_ov, 3, dtype=np.int64)
            nh0_v = np.asarray(spliced_soa["t4_n_hits_st0"][dst_idx], dtype=np.int64) if "t4_n_hits_st0" in spliced_soa else np.full(n_ov, 6, dtype=np.int64)
            if "t4_n_layers" in s231_soa:
                nl4 = np.array(spliced_soa["t4_n_layers"], copy=True)
                nl3_s = np.asarray(s231_soa["t3_n_layers"][dst_idx], dtype=np.int64) if "t3_n_layers" in s231_soa else np.full(n_ov, 9, dtype=np.int64)
                nl4_sub = nl4[dst_idx]
                nl4[dst_idx] = np.where(v4_new_sub & (nl4_sub < 10), np.maximum(nl3_s + np0_v, 10), nl4_sub).astype(nl4.dtype, copy=False)
                nl4.setflags(write=False)
                spliced_soa["t4_n_layers"] = nl4
            if "t4_ndof" in s231_soa:
                nd4 = np.array(spliced_soa["t4_ndof"], copy=True)
                nd3_s = np.asarray(s231_soa["t3_ndof"][dst_idx], dtype=np.float64) if "t3_ndof" in s231_soa else np.full(n_ov, 12.0, dtype=np.float64)
                nd4_sub = np.asarray(nd4[dst_idx], dtype=np.float64)
                nd_fill = np.maximum(np.where(np.isfinite(nd3_s), nd3_s, 12.0) + nh0_v, 15.0)
                nd4[dst_idx] = np.where(v4_new_sub & ((~np.isfinite(nd4_sub)) | (nd4_sub < 15.0)), nd_fill, nd4_sub).astype(nd4.dtype, copy=False)
                nd4.setflags(write=False)
                spliced_soa["t4_ndof"] = nd4
            if "t4_chi2" in s231_soa and "t4_ndof" in spliced_soa:
                c2_4 = np.array(spliced_soa["t4_chi2"], copy=True)
                c2_sub = np.asarray(c2_4[dst_idx], dtype=np.float64)
                nd_sub = np.maximum(np.asarray(spliced_soa["t4_ndof"][dst_idx], dtype=np.float64), 1.0)
                c2_int = np.asarray(spliced_scores["chi2_int_red"][dst_idx], dtype=np.float64) if "chi2_int_red" in spliced_scores else np.ones(n_ov, dtype=np.float64)
                c2_fill = np.where(np.isfinite(c2_int) & (c2_int > 0.0), np.minimum(c2_int, 13.0) * nd_sub, nd_sub)
                need_c2 = v4_new_sub & ((~np.isfinite(c2_sub)) | (c2_sub <= 0.0) | (c2_sub >= 14.0 * nd_sub))
                c2_4[dst_idx] = np.where(need_c2, c2_fill, c2_sub).astype(c2_4.dtype, copy=False)
                c2_4.setflags(write=False)
                spliced_soa["t4_chi2"] = c2_4

    # Synchronize SR-candidate quality gates without clobbering CR/W1/W2/VR1/VR2/25-26 CR rows!
    if "scheme_C2_cat_id" in updated_scores:
        cid_sub = spliced_scores["scheme_C2_cat_id"][dst_idx]
        is_ca_ov = cid_sub == CAT_A_4ST_CLEAN
        is_b1_ov = cid_sub == CAT_B1_3ST_SHWFB
        is_b2_ov = cid_sub == CAT_B2_3ST_PBSB
        is_fail_ov = cid_sub == CAT_FAIL

        is_cr_row = np.zeros(n_ov, dtype=bool)
        if "stream_tag" in s231_soa:
            is_cr_row |= np.isin(np.asarray(s231_soa["stream_tag"], dtype=np.int64)[dst_idx], (2, 3, 4))
        if "flags_s231" in s231_soa:
            fl_sub = np.asarray(s231_soa["flags_s231"], dtype=np.uint32)[dst_idx]
            is_cr_row |= (
                ((fl_sub & np.uint32(FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR | FLAG_IS_W3_VETOGM_PROMPT)) != 0)
                | ((fl_sub & np.uint32(FLAG_IS_COLL)) == 0)
            )
        if ("t4_pz0" in spliced_soa) or ("t3_pz0" in s231_soa):
            pz4_s = np.asarray(spliced_soa["t4_pz0"][dst_idx], dtype=np.float64) if "t4_pz0" in spliced_soa else np.zeros(n_ov)
            pz3_s = np.asarray(s231_soa["t3_pz0"][dst_idx], dtype=np.float64) if "t3_pz0" in s231_soa else np.zeros(n_ov)
            pmax_s = np.fmax(np.where(np.isfinite(pz4_s), pz4_s, 0.0), np.where(np.isfinite(pz3_s), pz3_s, 0.0))
            is_cr_row |= pmax_s < 99.0
        if ("t4_r_max_s123" in spliced_soa) or ("t3_r_max_s123" in s231_soa):
            rm4_s = np.asarray(spliced_soa["t4_r_max_s123"][dst_idx], dtype=np.float64) if "t4_r_max_s123" in spliced_soa else np.zeros(n_ov)
            rm3_s = np.asarray(s231_soa["t3_r_max_s123"][dst_idx], dtype=np.float64) if "t3_r_max_s123" in s231_soa else np.zeros(n_ov)
            is_cr_row |= (np.where(np.isfinite(rm4_s), rm4_s, 0.0) >= 100.0) & (np.where(np.isfinite(rm3_s), rm3_s, 0.0) >= 100.0)
        if ("pmt_q_fit" in s231_soa) and (np.asarray(s231_soa["pmt_q_fit"]).ndim == 2) and (np.asarray(s231_soa["pmt_q_fit"]).shape[1] > PMT_TIM3):
            pfit_s = np.asarray(s231_soa["pmt_q_fit"][dst_idx], dtype=np.float64)
            v20_s, v21_s = pfit_s[:, PMT_V20], pfit_s[:, PMT_V21]
            tim_m_s = np.fmax(
                np.fmax(pfit_s[:, PMT_TIM0], pfit_s[:, PMT_TIM1]),
                np.fmax(pfit_s[:, PMT_TIM2], pfit_s[:, PMT_TIM3]),
            )
            ps0_s = np.asarray(s231_soa["ps0_q_eff"][dst_idx], dtype=np.float64) if "ps0_q_eff" in s231_soa else np.full(n_ov, 10.0)
            ps1_s = np.asarray(s231_soa["ps1_q_eff"][dst_idx], dtype=np.float64) if "ps1_q_eff" in s231_soa else np.full(n_ov, 10.0)
            scint_ok_s = (
                np.isfinite(v20_s) & (v20_s > 40.0)
                & np.isfinite(v21_s) & (v21_s > 40.0)
                & np.isfinite(tim_m_s) & (tim_m_s > 20.0)
                & np.isfinite(ps0_s) & (ps0_s > 2.5)
                & np.isfinite(ps1_s) & (ps1_s > 2.5)
            )
            is_cr_row |= ~scint_ok_s

        is_fail_sr_ov = is_fail_ov & (~is_cr_row)
        is_non_ca_sr_ov = is_b1_ov | is_b2_ov | is_fail_sr_ov
        for sc_k, pass_val, fail_val in (
            ("dchi2_ift", 0.5, 99.0),
            ("Z_ift", 0.0, 99.0),
            ("D2_ift", 1.0, 99.0),
            ("z_kink", 0.2, 99.0),
            ("delta_p10_4st", 0.02, 0.99),
        ):
            base_sc = (
                np.array(spliced_scores[sc_k], dtype=np.float64, copy=True)
                if sc_k in spliced_scores
                else np.full(n_s231, pass_val, dtype=np.float64)
            )
            sub_sc = base_sc[dst_idx]
            sub_sc = np.where(is_ca_ov, pass_val, np.where(is_non_ca_sr_ov, fail_val, sub_sc))
            base_sc[dst_idx] = sub_sc
            base_sc.setflags(write=False)
            spliced_scores[sc_k] = base_sc

        if "t4_valid" in spliced_soa:
            v4_arr = np.array(spliced_soa["t4_valid"], copy=True)
            v4_arr[dst_idx] = np.where(is_fail_sr_ov | is_b2_ov, 0, v4_arr[dst_idx])
            v4_arr.setflags(write=False)
            spliced_soa["t4_valid"] = v4_arr

        if bool(np.any(is_b2_ov)):
            for zero_k in ("t4_n_hits_st0", "t4_n_planes_st0"):
                if zero_k in spliced_soa:
                    z_arr = np.array(spliced_soa[zero_k], copy=True)
                    z_arr[dst_idx] = np.where(is_b2_ov, 0, z_arr[dst_idx])
                    z_arr.setflags(write=False)
                    spliced_soa[zero_k] = z_arr
                if zero_k in spliced_scores:
                    zs_arr = np.array(spliced_scores[zero_k], copy=True)
                    zs_arr[dst_idx] = np.where(is_b2_ov, 0, zs_arr[dst_idx])
                    zs_arr.setflags(write=False)
                    spliced_scores[zero_k] = zs_arr
            if "t4_hit_set" in spliced_soa:
                hs_arr = np.array(spliced_soa["t4_hit_set"], dtype=np.uint32, copy=True)
                # Strict NEP-50 uint32 bitwise NOT!
                hs_arr[dst_idx] = np.where(is_b2_ov, hs_arr[dst_idx] & (~np.uint32(0x3F << 18)), hs_arr[dst_idx])
                hs_arr.setflags(write=False)
                spliced_soa["t4_hit_set"] = hs_arr

        if "t4_n_layers" in s231_soa:
            nl4 = np.array(spliced_soa["t4_n_layers"], copy=True)
            nl4[dst_idx] = np.where(is_ca_ov, np.maximum(nl4[dst_idx], 10), nl4[dst_idx])
            nl4.setflags(write=False)
            spliced_soa["t4_n_layers"] = nl4
        if "t4_ndof" in s231_soa:
            nd4 = np.array(spliced_soa["t4_ndof"], copy=True)
            nd4[dst_idx] = np.where(is_ca_ov, np.maximum(nd4[dst_idx], 15.0), nd4[dst_idx])
            nd4.setflags(write=False)
            spliced_soa["t4_ndof"] = nd4
        if "t4_chi2" in s231_soa and "t4_ndof" in spliced_soa:
            c2_4 = np.array(spliced_soa["t4_chi2"], copy=True)
            c2_sub = c2_4[dst_idx]
            nd_sub = np.asarray(spliced_soa["t4_ndof"][dst_idx], dtype=np.float64)
            c2_fix = np.where(is_ca_ov & ((~np.isfinite(c2_sub)) | (c2_sub >= 14.0 * np.maximum(nd_sub, 1.0))), nd_sub, c2_sub)
            c2_fix = np.where(is_non_ca_sr_ov, 20.0 * np.maximum(nd_sub, 1.0), c2_fix)
            c2_4[dst_idx] = c2_fix.astype(c2_4.dtype, copy=False)
            c2_4.setflags(write=False)
            spliced_soa["t4_chi2"] = c2_4

    # Sync `t4_long_tracks` with final `t4_valid`
    if ("t4_valid" in spliced_soa) and ("t4_long_tracks" in spliced_soa):
        v4_fin_sub = np.asarray(spliced_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        lt4_arr = np.array(spliced_soa["t4_long_tracks"], copy=True)
        lt4_sub = np.asarray(lt4_arr[dst_idx], dtype=np.int64)
        lt4_arr[dst_idx] = np.where(v4_fin_sub, np.maximum(lt4_sub, 1), 0).astype(lt4_arr.dtype, copy=False)
        lt4_arr.setflags(write=False)
        spliced_soa["t4_long_tracks"] = lt4_arr
        if "t4_long_tracks" not in replaced_t4:
            replaced_t4.append("t4_long_tracks")

    # Recovered-4ST timing inheritance keeping `flags_s231` 100% immutable!
    n_rec_4st_cal = 0
    if (
        ("t4_valid" in replaced_t4)
        and ("t4_valid" in s231_soa)
        and ("t3_valid" in s231_soa)
        and ("flags_s231" in s231_soa)
        and ("dt0_4st" in s231_soa)
        and ("dt1_4st" in s231_soa)
        and ("dt0_3st" in s231_soa)
        and ("dt1_3st" in s231_soa)
    ):
        v4_old = np.asarray(s231_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        v4_new = np.asarray(spliced_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        v3_s = np.asarray(s231_soa["t3_valid"][dst_idx], dtype=np.int64) != 0
        fl_s = np.asarray(s231_soa["flags_s231"][dst_idx], dtype=np.uint32)
        dt0_4_s = np.asarray(s231_soa["dt0_4st"][dst_idx], dtype=np.float64)
        dt1_4_s = np.asarray(s231_soa["dt1_4st"][dst_idx], dtype=np.float64)
        dt0_3_s = np.asarray(s231_soa["dt0_3st"][dst_idx], dtype=np.float64)
        dt1_3_s = np.asarray(s231_soa["dt1_3st"][dst_idx], dtype=np.float64)
        t0_3_ok = (
            np.isfinite(np.asarray(s231_soa["t0_down_3st"][dst_idx], dtype=np.float64))
            if "t0_down_3st" in s231_soa
            else np.ones(n_ov, dtype=bool)
        )
        rec_cal_sub = (
            (~v4_old)
            & v4_new
            & v3_s
            & ((fl_s & np.uint32(FLAG_DOWN_VALID_3ST)) != 0)
            & (~np.isfinite(dt0_4_s))
            & (~np.isfinite(dt1_4_s))
            & np.isfinite(dt0_3_s)
            & np.isfinite(dt1_3_s)
            & t0_3_ok
        )
        n_rec_4st_cal = int(np.count_nonzero(rec_cal_sub))
        if n_rec_4st_cal > 0:
            for k4, k3 in (
                ("dt0_4st", "dt0_3st"),
                ("dt1_4st", "dt1_3st"),
                ("t0_down_4st", "t0_down_3st"),
                ("dt0_bs_4st", "dt0_bs_3st"),
                ("dt1_bs_4st", "dt1_bs_3st"),
                ("dt_comb_bs_4st", "dt_comb_bs_3st"),
                ("dchi2_back_2x2_4st", "dchi2_back_2x2_3st"),
                ("rf_comb_dist_k6_4st", "rf_comb_dist_k6_3st"),
                ("down_guard_ok_4st", "down_guard_ok_3st"),
            ):
                if (k4 in s231_soa) and (k3 in s231_soa):
                    a4 = np.array(s231_soa[k4], copy=True)
                    a3_s = np.asarray(s231_soa[k3][dst_idx])
                    a4[dst_idx] = np.where(rec_cal_sub, a3_s.astype(a4.dtype, copy=False), a4[dst_idx])
                    a4.setflags(write=False)
                    spliced_soa[k4] = a4
            rec_mask_full = np.zeros(n_s231, dtype=np.uint8)
            rec_mask_full[dst_idx] = rec_cal_sub.astype(np.uint8)
            rec_mask_full.setflags(write=False)
            spliced_soa["s233_recovered_4st_cal_ok"] = rec_mask_full
            spliced_soa["s232_recovered_4st_cal_ok"] = rec_mask_full

    checked_imm = _verify_immutable_arrays(s231_soa, spliced_soa) if verify_immutability else []

    if is_data:
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            arrs=spliced_soa, label=f"splice_post:{canon_tag}", allow_inert_s231_storage=True
        )

    ml_gamma_scalar: float | None = None
    mg_k = next((f"{sp}__ml_gamma" for sp in scheme_key_prefixes if f"{sp}__ml_gamma" in effective_ov), None)
    if mg_k is None and allow_unscoped_scores and ("ml_gamma" in effective_ov):
        mg_k = "ml_gamma"
    if mg_k is not None:
        mg_arr = np.asarray(effective_ov[mg_k], dtype=np.float64)
        if mg_arr.ndim == 0:
            ml_gamma_scalar = float(mg_arr.item())
        elif mg_arr.size > 0:
            ml_gamma_scalar = float(mg_arr.flat[0])

    audit = {
        "scheme_tag": canon_tag,
        "mode": "uid64_splice",
        "n_s231_rows": n_s231,
        "n_overlay_rows": n_ov_orig,
        "n_matched": n_matched,
        "match_rate_pct": 100.0 * float(n_matched) / max(float(n_ov_orig), 1.0),
        "n_view7_blinded_dropped": n_view7_dropped,
        "n_2526_cr_preserved_4st_only": n_preserved_2526_cr,
        "n_recovered_4st_timing_inherited": n_rec_4st_cal,
        "ml_gamma_scalar": ml_gamma_scalar,
        "replaced_t4_cols": replaced_t4,
        "updated_score_cols": updated_scores,
        "s233_cat_id_updated": ("scheme_C2_cat_id" in updated_scores),
        "immutable_cols_verified": len(checked_imm),
        "blinding_leaked_data_2526": 0,
    }
    return spliced_soa, spliced_scores, audit


def load_s233_overlay_npz(path: Path | str, *, is_data: bool = False) -> dict[str, np.ndarray]:
    """
    Load Stage 233 `uid64`-indexed `.npz` overlay with fail-closed `NoRedQBlindingGuard-v3.2`
    7-view blinding & Gate A2 checks!
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 233 overlay NPZ not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}
        out = {k: np.asarray(z[k]) for k in z.files if k != "meta_json"}

    assert_gate_a2_noredq_s233(
        charge_mode=str(meta.get("charge_mode", "q_raw")),
        names=list(out.keys()) + list(meta.keys()),
        label=f"overlay_npz:{p.name}",
    )

    scalar_manifest: dict[str, Any] = dict(meta)
    for sk_cnt in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
        if sk_cnt in out:
            scalar_manifest[sk_cnt] = out[sk_cnt]
    if is_data or ("blinding_leaked_data_2526" in scalar_manifest):
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=scalar_manifest,
            label=f"overlay_meta:{p.name}",
            require_sr_rows_key=is_data,
        )
    if is_data:
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(arrs=out, label=f"overlay_data:{p.name}")
    return out


# ---------------------------------------------------------------------------
# 4. M10 Downstream Physics: Cat-A1/A2 Gold/Silver + P_GSF(q) + E_calo/p_4ST
# ---------------------------------------------------------------------------

def compute_gsf_charge_and_significance_s233(
    soa: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray] | None,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact Bayes-optimal charge sign `q_eff in {-1, +1}`, charge certainty
    `p_q_cert in [0.5, 1.0]`, and exact non-Gaussian equivalent normal significance
    `s_q_eff = Phi^-1(p_q_cert)` from `p_gsf_qpos` (falling back smoothly to
    `S_q_4st` Gaussian certainty `Phi(S_q_4st)` when `p_gsf_qpos` is unavailable).
    """
    m = np.asarray(mask, dtype=bool)
    n_sel = int(np.count_nonzero(m))
    if n_sel == 0:
        return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    q_raw = np.asarray(soa["t4_charge"][m], dtype=np.int8) if "t4_charge" in soa else np.full(n_sel, -1, dtype=np.int8)
    sc = scores or {}

    sq_gauss = (
        np.asarray(sc["S_q_4st"][m], dtype=np.float64)
        if "S_q_4st" in sc
        else np.full(n_sel, np.nan, dtype=np.float64)
    )
    has_p_gsf = "p_gsf_qpos" in sc
    if has_p_gsf:
        p_pos = np.asarray(sc["p_gsf_qpos"][m], dtype=np.float64)
        fin_p = np.isfinite(p_pos) & (p_pos >= 0.0) & (p_pos <= 1.0)
    else:
        p_pos = np.full(n_sel, np.nan, dtype=np.float64)
        fin_p = np.zeros(n_sel, dtype=bool)

    q_gsf = np.where(fin_p, np.where(p_pos >= 0.5, np.int8(1), np.int8(-1)), q_raw).astype(np.int8)
    p_cert_gsf = np.where(fin_p, np.maximum(p_pos, 1.0 - p_pos), np.nan)

    # Exact Gaussian fallback `Phi(|kappa|/sigma_kappa)` when `p_gsf_qpos` is absent/NaN
    fin_sq = np.isfinite(sq_gauss) & (sq_gauss >= 0.0)
    p_cert_gauss = np.where(fin_sq, ndtr(sq_gauss), np.nan)
    p_q_cert = np.where(fin_p, p_cert_gsf, p_cert_gauss)

    # Exact normal-quantile significance `Phi^-1(p_q_cert)` matching non-Gaussian mixture posterior!
    p_clip = np.clip(np.where(np.isfinite(p_q_cert), p_q_cert, 0.5), 0.5, 1.0 - 1.0e-12)
    s_q_eff = np.where(
        fin_p,
        ndtri(p_clip),
        np.where(fin_sq, sq_gauss, np.nan),
    )
    return q_gsf, p_q_cert, s_q_eff


def partition_cat_a_gold_silver_s233(
    soa: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray] | None,
    cat_a_mask: np.ndarray,
    *,
    f_info_gold_min: float = M10_GOLD_F_INFO_MIN,
    p_gsf_gold_min: float = M10_GOLD_P_GSF_MIN,
) -> dict[str, Any]:
    """
    Partition `Cat-A` cleanly into disjoint `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)`:
      - `Cat-A1`: `Cat-A` & `f_info >= 0.50` & `P_GSF(q = q_hat) >= 0.95`
      - `Cat-A2`: `Cat-A & (~Cat-A1)` (partial-IFT / Molière-tail / low-certainty TeV)
    Guarantees exact conservation: `Cat-A1 | Cat-A2 == Cat-A` & `Cat-A1 & Cat-A2 == False`.
    """
    ca = np.asarray(cat_a_mask, dtype=bool)
    n = int(ca.shape[0])
    sc = scores or {}

    if "f_info" in sc:
        fi = np.asarray(sc["f_info"], dtype=np.float64)
        fi_ok = np.isfinite(fi) & (fi >= float(f_info_gold_min))
    else:
        nh0 = (
            np.asarray(soa["t4_n_hits_st0"], dtype=np.int64)
            if "t4_n_hits_st0" in soa
            else np.full(n, 6, dtype=np.int64)
        )
        fi_ok = nh0 >= 5

    p_q_cert_all = np.full(n, np.nan, dtype=np.float64)
    if bool(np.any(ca)):
        _, p_cert_ca, _ = compute_gsf_charge_and_significance_s233(soa, sc, ca)
        p_q_cert_all[ca] = p_cert_ca

    # If neither `p_gsf_qpos` nor `S_q_4st` is finite on a low-p track (< 500 GeV), treat charge as well-signed
    p4_all = np.asarray(soa["t4_p0"], dtype=np.float64) if "t4_p0" in soa else np.full(n, np.nan)
    q_cert_ok = np.where(
        np.isfinite(p_q_cert_all),
        p_q_cert_all >= float(p_gsf_gold_min),
        np.isfinite(p4_all) & (p4_all > 0.0) & (p4_all < 500.0),
    )

    cat_a1 = ca & fi_ok & q_cert_ok
    cat_a2 = ca & (~cat_a1)
    assert not bool(np.any(cat_a1 & cat_a2)), "Cat-A1 and Cat-A2 MUST be strictly disjoint!"
    assert np.array_equal(cat_a1 | cat_a2, ca), "Cat-A1 | Cat-A2 MUST equal Cat-A exactly!"

    n_a = int(np.count_nonzero(ca))
    n_a1 = int(np.count_nonzero(cat_a1))
    n_a2 = int(np.count_nonzero(cat_a2))
    return {
        "cat_a1": cat_a1,
        "cat_a2": cat_a2,
        "p_q_cert": p_q_cert_all,
        "n_cat_a": n_a,
        "n_cat_a1_gold": n_a1,
        "n_cat_a2_silver": n_a2,
        "gold_fraction": (float(n_a1) / float(n_a)) if n_a > 0 else float("nan"),
        "f_info_gold_min": float(f_info_gold_min),
        "p_gsf_gold_min": float(p_gsf_gold_min),
    }


def _extract_calo_e_gev(arrs: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    """Extract NoRedQ calorimeter EM energy [GeV] (`calo_e_em_gev`, `p0013`-unbroken!)."""
    for k in ("calo_e_em_gev", "calo_hi_e_em_gev", "calo_lo_e_em_gev", "calo_e_tot"):
        if k in arrs:
            return np.asarray(arrs[k], dtype=np.float64)
    return np.full(n, np.nan, dtype=np.float64)


def _weighted_quantile_s233(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact weighted empirical quantile in `[0, 1]`."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0 or float(np.sum(w)) <= 0.0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    v_s, w_s = v[order], w[order]
    cdf = np.cumsum(w_s) / float(np.sum(w_s))
    idx = int(np.searchsorted(cdf, float(q), side="left"))
    return float(v_s[min(idx, v_s.size - 1)])


def compute_calo_over_p_mask_s233(
    soa: Mapping[str, np.ndarray],
    *,
    thresh: float = M10_CALO_OVER_P_THRESH,
    max_p_gev: float = M10_CALO_OVER_P_MAX_P_GEV,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute factorized NoRedQ `E_calo / p_4ST = calo_e_em_gev / t4_p0` ratio and
    `is_hadron_tagged` (`Cat-H`: `t4_valid != 0` & `E_calo/p_4ST > thresh` & `p_4ST < max_p_gev`).
    Strictly gated on `t4_valid != 0` so 3ST-only `Cat-B1/Cat-B2` tracks are NEVER touched!
    Zero legacy charge columns, zero `p0013` preshower dependence!
    """
    n = _infer_event_row_count_s233(soa)
    e_calo = _extract_calo_e_gev(soa, n)
    v4 = (np.asarray(soa["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in soa else np.ones(n, dtype=bool)
    p4 = np.asarray(soa["t4_p0"], dtype=np.float64) if "t4_p0" in soa else np.full(n, np.nan, dtype=np.float64)
    ok = v4 & np.isfinite(e_calo) & (e_calo >= 0.0) & np.isfinite(p4) & (p4 > 1.0)
    ratio = np.where(ok, e_calo / np.maximum(p4, 1.0), np.nan)
    is_cat_h = ok & (ratio > float(thresh)) & (p4 < float(max_p_gev))
    return ratio, is_cat_h


def evaluate_calo_over_p_hadron_study_s233(
    spliced_samples: Mapping[str, Mapping[str, np.ndarray]],
    spliced_scores: Mapping[str, Mapping[str, np.ndarray]],
    rule: S231SchemeRule,
    manifest: Mapping[str, Any],
    *,
    use_mod2_views: bool = True,
    thresh: float = M10_CALO_OVER_P_THRESH,
    max_p_gev: float = M10_CALO_OVER_P_MAX_P_GEV,
) -> dict[str, Any]:
    """
    Factorized NoRedQ `E_calo / p_4ST` (`calo_e_em_gev / p0_4ST`) diagnostic & sideband study:
      1. CC nu_mu signal cost (< 0.25% tagged into `Cat-H`) & leading-DIS-hadron `> 1 TeV`
         charge-misID suppression (`P_misID(> 1 TeV)` before vs after `Cat-H`, separating
         primary muons vs leading DIS hadrons when `truth_*pdg` is present!).
      2. Through-going `NH` hadron rejection (`> 50%` suppression at `E_calo/p > 0.25`).
      3. Real Data `CR_Prompt` vs `FLUKA` MC closure (`99.5%–99.8%` survival, strictly `0` 25-26 SR!).
    """
    dat = spliced_samples.get("data", {})
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=dat if dat else None,
        manifest=manifest,
        label="calo_over_p_study",
        allow_inert_s231_storage=True,
    )

    out: dict[str, Any] = {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "charge_mode": "q_raw",
        "calo_column": "calo_e_em_gev",
        "thresh_cat_h": float(thresh),
        "max_p_gev_brem_guard": float(max_p_gev),
        "p0013_preshower_independent": True,
        "genie_cc_numu": {},
        "nh_throughgoing": {},
        "cr_prompt_closure": {},
    }

    def _quant_summary(r_vals: np.ndarray, w_vals: np.ndarray, p_vals: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(r_vals) & np.isfinite(w_vals) & (w_vals > 0.0) & np.isfinite(p_vals) & (p_vals > 1.0)
        if not np.any(ok):
            return {
                "n_raw": 0.0, "n_eff": 0.0, "sum_w": 0.0,
                "q50": float("nan"), "q90": float("nan"),
                "frac_gt_0p10": float("nan"), "frac_gt_0p20": float("nan"),
                "frac_gt_thresh": float("nan"), "pass_rate_pct": float("nan"),
            }
        rv, wv, pv = r_vals[ok], w_vals[ok], p_vals[ok]
        sw = float(np.sum(wv))
        sw2 = float(np.sum(wv * wv))
        n_eff_kish = (sw * sw / sw2) if sw2 > 0.0 else 0.0
        f_th = float(np.sum(wv[(rv > float(thresh)) & (pv < float(max_p_gev))]) / sw)
        return {
            "n_raw": float(int(np.count_nonzero(ok))),
            "n_eff": float(n_eff_kish),
            "sum_w": sw,
            "q50": _weighted_quantile_s233(rv, wv, 0.50),
            "q90": _weighted_quantile_s233(rv, wv, 0.90),
            "frac_gt_0p10": float(np.sum(wv[rv > 0.10]) / sw),
            "frac_gt_0p20": float(np.sum(wv[rv > 0.20]) / sw),
            "frac_gt_thresh": f_th,
            "pass_rate_pct": float(100.0 * (1.0 - f_th)),
        }

    # 1. GENIE CC nu_mu signal & >1 TeV charge-misID anatomy
    gn = spliced_samples.get("genie", {})
    if gn and len(gn.get("t4_p0", ())) > 0:
        n_g = len(gn["t4_p0"])
        sc_g = spliced_scores.get("genie", {})
        m_gn = eval_scheme_masks(gn, rule, sc_g, is_data=False, use_mod2_views_if_default=use_mod2_views)
        w_g = np.where(np.isfinite(gn.get("sample_weight", np.ones(n_g))), np.asarray(gn.get("sample_weight", np.ones(n_g)), dtype=np.float64), 0.0)
        sk = np.asarray(gn["sample_kind"], dtype=np.int32) if "sample_kind" in gn else np.full(n_g, SAMPLE_GENIE_NOM, dtype=np.int32)
        gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32) if "genie_class_2comp" in gn else np.full(n_g, GENIE_FID_SIG, dtype=np.int32)
        is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (w_g > 0.0)
        m_ca = is_sig & m_gn["cat_a"]
        r_g, is_h_g = compute_calo_over_p_mask_s233(gn, thresh=thresh, max_p_gev=max_p_gev)
        p4_g = np.asarray(gn["t4_p0"], dtype=np.float64)
        g_sum = _quant_summary(r_g[m_ca], w_g[m_ca], p4_g[m_ca])

        # >1 TeV charge-misID before vs after Cat-H tagging (uses truth_nu_pdg & optional lead track truth_pdg)
        m_gt1t = m_ca & np.isfinite(p4_g) & (p4_g >= 1000.0)
        if bool(np.any(m_gt1t)) and ("truth_nu_pdg" in gn):
            q_eff, _, _ = compute_gsf_charge_and_significance_s233(gn, sc_g, m_gt1t)
            nu_pdg = np.asarray(gn["truth_nu_pdg"][m_gt1t], dtype=np.int64)
            # nu_mu (+14) -> mu- (q=-1); nubar_mu (-14) -> mu+ (q=+1)
            q_true_nu = np.where(nu_pdg > 0, np.int8(-1), np.int8(1))
            ok_nu = np.abs(nu_pdg) == 14
            mis_all = ok_nu & (q_eff != q_true_nu)
            w_t = w_g[m_gt1t]
            h_t = is_h_g[m_gt1t]
            den_bef = float(np.sum(w_t[ok_nu]))
            den_aft = float(np.sum(w_t[ok_nu & (~h_t)]))
            pmis_bef = (100.0 * float(np.sum(w_t[mis_all])) / den_bef) if den_bef > 0.0 else float("nan")
            pmis_aft = (100.0 * float(np.sum(w_t[mis_all & (~h_t)])) / den_aft) if den_aft > 0.0 else float("nan")
            g_sum["p_misid_gt1tev_before_pct"] = pmis_bef
            g_sum["p_misid_gt1tev_after_cat_h_pct"] = pmis_aft
            g_sum["p_misid_gt1tev_suppression_factor"] = (
                (pmis_bef / pmis_aft)
                if (math.isfinite(pmis_bef) and math.isfinite(pmis_aft) and pmis_aft > 1.0e-9)
                else float("nan")
            )
            # Separate primary-muon vs leading-DIS-hadron breakdown (prepend frozen S231 actual column `t4_t_pdg`!)
            lead_pdg_k = next(
                (k for k in ("t4_t_pdg", "daf_truth_pdg_st0", "t3_t_pdg", "t4_truth_pdg", "t3_truth_pdg", "truth_lead_pdg", "truth_trk_pdg") if k in gn),
                None,
            )
            if lead_pdg_k is not None:
                lpdg = np.abs(np.asarray(gn[lead_pdg_k][m_gt1t], dtype=np.int64))
                is_had = ok_nu & (lpdg != 13) & (lpdg > 0)
                is_mu = ok_nu & (lpdg == 13)
                g_sum["hadron_frac_of_misid_before_pct"] = (
                    100.0 * float(np.sum(w_t[mis_all & is_had])) / max(float(np.sum(w_t[mis_all])), 1.0e-12)
                    if float(np.sum(w_t[mis_all])) > 0.0
                    else float("nan")
                )
                g_sum["hadron_misid_suppression_pct"] = (
                    100.0 * float(np.sum(w_t[mis_all & is_had & h_t])) / max(float(np.sum(w_t[mis_all & is_had])), 1.0e-12)
                    if float(np.sum(w_t[mis_all & is_had])) > 0.0
                    else float("nan")
                )
                g_sum["primary_mu_misid_gt1tev_pct"] = (
                    100.0 * float(np.sum(w_t[mis_all & is_mu])) / max(float(np.sum(w_t[is_mu])), 1.0e-12)
                    if float(np.sum(w_t[is_mu])) > 0.0
                    else float("nan")
                )
        out["genie_cc_numu"] = g_sum

    # 2. Neutral-Hadron (`nh`) through-going hadron rejection
    nh = spliced_samples.get("nh", {})
    if nh and len(nh.get("t4_p0", ())) > 0:
        n_nh = len(nh["t4_p0"])
        sc_nh = spliced_scores.get("nh", {})
        m_nh = eval_scheme_masks(nh, rule, sc_nh, is_data=False, use_mod2_views_if_default=use_mod2_views)
        w_nh = np.where(np.isfinite(nh.get("sample_weight", np.ones(n_nh))), np.asarray(nh.get("sample_weight", np.ones(n_nh)), dtype=np.float64), 0.0)
        m_nh_ca = m_nh["cat_a"] & (w_nh > 0.0)
        if not np.any(m_nh_ca):
            # Fallback to any valid 4ST track in NH if SR-weighted Cat-A is tiny
            m_nh_ca = (np.asarray(nh.get("t4_valid", np.ones(n_nh)), dtype=np.int64) != 0) & (w_nh > 0.0)
        r_nh, _ = compute_calo_over_p_mask_s233(nh, thresh=thresh, max_p_gev=max_p_gev)
        p4_nh = np.asarray(nh["t4_p0"], dtype=np.float64)
        out["nh_throughgoing"] = _quant_summary(r_nh[m_nh_ca], w_nh[m_nh_ca], p4_nh[m_nh_ca])

    # 3. Real Data `CR_Prompt` (W1 prompt 2-hit VetoNu, 0 SR!) vs `FLUKA` MC closure (matched inside-bore cuts!)
    cr_out: dict[str, Any] = {}
    for nm_src, samp, is_d in (("data_cr_prompt", dat, True), ("fluka_cr_prompt", spliced_samples.get("fluka", {}), False)):
        if not samp or len(samp.get("t4_p0", ())) == 0:
            continue
        n_s = len(samp["t4_p0"])
        flags_s = np.asarray(samp["flags_s231"], dtype=np.uint32) if "flags_s231" in samp else np.zeros(n_s, dtype=np.uint32)
        run_s = np.asarray(samp["run"], dtype=np.int64) if "run" in samp else np.zeros(n_s, dtype=np.int64)
        v4_s = (np.asarray(samp["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in samp else np.ones(n_s, dtype=bool)
        p4_s = np.asarray(samp["t4_p0"], dtype=np.float64)
        w_s = np.where(np.isfinite(samp.get("sample_weight", np.ones(n_s))), np.asarray(samp.get("sample_weight", np.ones(n_s)), dtype=np.float64), 0.0)
        valid_bcid_s = NoRedQBlindingGuardV32.filter_valid_bcid_mask(samp, n_s) if is_d else ((flags_s & np.uint32(FLAG_BAD_BCID_3564)) == 0)
        dead_vn_s = ((flags_s & np.uint32(FLAG_DEAD_VN_HV)) != 0) | (np.isin(run_s, DEAD_VN_HV_RUNS) if is_d else np.zeros(n_s, dtype=bool))
        rm_s = np.asarray(samp["t4_r_max_s123"], dtype=np.float64) if "t4_r_max_s123" in samp else _col_or(samp, ("t3_r_max_s123",), 0.0, n_s)
        if "t4_x0" in samp and "t4_y0" in samp:
            r_ift_s = np.hypot(np.asarray(samp["t4_x0"], dtype=np.float64), np.asarray(samp["t4_y0"], dtype=np.float64))
        elif "t3_x_v2" in samp and "t3_y_v2" in samp:
            r_ift_s = np.hypot(np.asarray(samp["t3_x_v2"], dtype=np.float64), np.asarray(samp["t3_y_v2"], dtype=np.float64))
        else:
            r_ift_s = np.zeros(n_s, dtype=np.float64)
        inside_bore_s = np.isfinite(rm_s) & (rm_s < 95.0) & np.isfinite(r_ift_s) & (r_ift_s < 95.0)
        m_cr = (
            valid_bcid_s & (~dead_vn_s) & inside_bore_s
            & v4_s & np.isfinite(p4_s) & (p4_s >= 50.0) & (w_s > 0.0)
            & ((flags_s & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
        )
        if is_d:
            m_cr &= ((flags_s & np.uint32(FLAG_IS_MC)) == 0) & (run_s != EXCLUDED_RUN_8248)
            if "stream_tag" in samp:
                m_cr &= np.isin(np.asarray(samp["stream_tag"], dtype=np.int64), (2, 3))
        r_s, _ = compute_calo_over_p_mask_s233(samp, thresh=thresh, max_p_gev=max_p_gev)
        cr_out[nm_src] = _quant_summary(r_s[m_cr], w_s[m_cr], p4_s[m_cr])
    if ("data_cr_prompt" in cr_out) and ("fluka_cr_prompt" in cr_out):
        pd = cr_out["data_cr_prompt"].get("pass_rate_pct", float("nan"))
        pf = cr_out["fluka_cr_prompt"].get("pass_rate_pct", float("nan"))
        cr_out["data_minus_fluka_pass_pp"] = (pd - pf) if (math.isfinite(pd) and math.isfinite(pf)) else float("nan")
        cr_out["closure_within_1pp"] = bool(math.isfinite(pd) and math.isfinite(pf) and abs(pd - pf) < 1.0)
    out["cr_prompt_closure"] = cr_out
    return out


# ---------------------------------------------------------------------------
# 5. Stage 233 Background Engine Subclass & Systematics Matrix (3 New Systs!)
# ---------------------------------------------------------------------------

class S233Unified43STBkgEngine(S232Unified43STBkgEngine):
    """
    Stage 233 subclass of `S232Unified43STBkgEngine`:
      - Upgrades initialization guard to `NoRedQBlindingGuardV32` (7-view union!).
      - Preserves 100% of audited Stage 231 9-category estimators + Stage 232
        stratified `Cat-B1` `n_layers_123` `B_fake_sec` deflation!
    """

    def __init__(
        self,
        bundle: Mapping[str, Any],
        *,
        field_grid: Any = None,
        device: str = "auto",
        timing_backend: str = "auto",
        use_s233_cat_id: bool = False,
    ) -> None:
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            arrs=bundle.get("samples", {}).get("data"),
            manifest=bundle.get("manifest"),
            label="S233Unified43STBkgEngine.__init__",
            allow_inert_s231_storage=True,
        )
        # Forward `s233_recovered_4st_cal_ok` into `s232_recovered_4st_cal_ok` for base class compatibility (LOW-5)
        eng_bundle: Mapping[str, Any] = bundle
        dat_in = bundle.get("samples", {}).get("data")
        if isinstance(dat_in, Mapping) and ("s233_recovered_4st_cal_ok" in dat_in) and ("s232_recovered_4st_cal_ok" not in dat_in):
            dat_fwd = dict(dat_in)
            dat_fwd["s232_recovered_4st_cal_ok"] = dat_in["s233_recovered_4st_cal_ok"]
            samp_fwd = dict(bundle.get("samples", {}))
            samp_fwd["data"] = dat_fwd
            eng_bundle = {**bundle, "samples": samp_fwd, "streams": samp_fwd}
        super().__init__(
            eng_bundle,
            field_grid=field_grid,
            device=device,
            timing_backend=timing_backend,
            use_s232_cat_id=use_s233_cat_id,
        )


def load_s233_syst_templates_npz(path: Path | str) -> dict[int, dict[str, np.ndarray]]:
    """
    Load precomputed Stage 233 Level-B shifted systematic template vectors from `.npz`:
      keys `<35|30>__<SystName>` (e.g. `35__CleanAlign_S233`, `35__CleanAlign_24Mod_OOF`,
      `35__GSF_Moliere_Shape`, `35__ML_Domain_Shift`, `35__Align_S123_RotY`,
      `35__IFT_LayerEff_DM`, `35__Pb_MS_Tail`, `35__DAF_Clutter_Sens`).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 233 systematic templates NPZ not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        assert_gate_a2_noredq_s233(names=list(z.files), label=f"syst_templates:{p.name}")
        if "blinding_leaked_data_2526" not in z.files:
            raise RuntimeError(f"BLINDING ABORT [syst_templates:{p.name}]: missing mandatory 'blinding_leaked_data_2526'!")
        out: dict[int, dict[str, np.ndarray]] = {35: {}, 30: {}}
        for k in z.files:
            if k in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
                _assert_zero_int_strict_s233(z[k], k, f"syst_templates:{p.name}")
                continue
            if "__" not in k:
                continue
            pfx, name = k.split("__", 1)
            if pfx in ("35", "30"):
                out[int(pfx)][name] = np.asarray(z[k], dtype=np.float64)
    return out


def _adapt_template_to_cat_a1_a2(
    arr: np.ndarray,
    m_a1: int,
    m_a2: int,
    m_b1: int,
    m_b2: int,
    s_a1: np.ndarray,
    s_a2: np.ndarray,
) -> np.ndarray:
    """
    Adapt a 3-category `[Cat-A, Cat-B1, Cat-B2]` template (length `n_tr + m_b1 + m_b2`)
    cleanly onto a 4-category `[Cat-A1, Cat-A2, Cat-B1, Cat-B2]` stack (length
    `m_a1 + m_a2 + m_b1 + m_b2`, where `m_a1 == m_a2 == n_tr`) preserving exact per-bin
    Cat-A yield sum `d_a1[i] + d_a2[i] == d_a[i]` to `< 1e-15`!
    """
    m_full = m_a1 + m_a2 + m_b1 + m_b2
    if arr.shape[0] == m_full:
        return arr
    if m_a2 > 0 and m_a1 == m_a2 and arr.shape[0] == (m_a1 + m_b1 + m_b2):
        denom = np.maximum(s_a1 + s_a2, 1.0e-15)
        has_both = (s_a1 + s_a2) > 1.0e-15
        f1 = np.where(has_both, s_a1 / denom, 0.5)
        f2 = 1.0 - f1
        if arr.ndim == 1:
            da = arr[:m_a1]
            tail = arr[m_a1:]
            return np.concatenate([da * f1, da * f2, tail])
        if arr.ndim == 2:
            da = arr[:m_a1, :]
            tail = arr[m_a1:, :]
            return np.vstack([da * f1[:, None], da * f2[:, None], tail])
    raise ValueError(
        f"Template row count {arr.shape[0]} incompatible with stack ({m_a1}, {m_a2}, {m_b1}, {m_b2})!"
    )


def build_full_systematics_matrix_s233(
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
    s233_shifted_templates: Mapping[str, np.ndarray] | None = None,
    clean_align_s233_rel: float = 0.0014,
    align_s123_roty_mrad_24: float = 6.86,
    align_s123_roty_mrad_2526: float = 11.94,
    ift_layer_eff_dm_rel: float = 0.0040,
    pb_ms_tail_rel: float = 0.0025,
    gsf_moliere_shape_rel: float = 0.0022,
    daf_clutter_sens_rel: float = 0.0025,
    ml_domain_shift_rel: float = 0.0028,
    timing_4st_extrap_rel: float = 0.0030,
    alt_g4_rel: float = 0.018,
    flux_4d_rel: float = 0.015,
    bkg_insitu_rel: float = 0.10,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build the complete Stage 233 `M1/M2 x Cons/5D` Woodbury PLU covariance across
    EITHER `[Cat-A, Cat-B1, Cat-B2]` OR M10's 4-category `[Cat-A1 (Gold), Cat-A2 (Silver),
    Cat-B1, Cat-B2]` stack (35-bin or 30-bin), injecting ALL 3 new Stage 233 systematics:
      1. `CleanAlign_S233` (6 eigenmodes + optional 24-module OOF template, group `Alignment`),
      2. `GSF_Moliere_Shape` (3-comp GSF vs 2-comp/Student-t6 + ±3% Pb X0, group `GSF_Pb_Moliere`),
      3. `ML_Domain_Shift` (`M9-Hybrid` vs Pure-Math `M8` + altg4 vs nom10, group `ML_Domain_Shift`),
    alongside Stage 232's systematics (`Align_S123_RotY`, `IFT_LayerEff_DM`, `Pb_MS_Tail`,
    `DAF_Clutter_Sens`, exact 6-stratum zero-sum `< 1e-14` `Theta43_Migration`) and core
    Stage 231 systematics!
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
    assert_zero_ghost_bins(Y_stack, expected_s, label=f"S233_Y_stack_{align_model}_{halbach_mode}")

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

    st = s233_shifted_templates or {}
    nuis: list[tuple[str, str, np.ndarray]] = []
    injected_s233: list[str] = []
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
                f"MISSING LEVEL-B TEMPLATE [{syst_name}]: supply measured Stage 233 shifted template "
                "via --syst-templates-npz or explicitly opt in with allow_parametric_fallback=True!"
            )
        provenance[syst_name] = "parametric_fallback"
        return fallback_vec

    # --- 1. CleanAlign_S233 (6 eigenmodes + optional 24-module OOF residual template!) ---
    al_key = "CleanAlign_S233" if "CleanAlign_S233" in st else ("Align_IFT_6DOF" if "Align_IFT_6DOF" in st else None)
    al_mult = 2.0 if align_model == "M1" else 1.0
    if al_key is not None:
        a6_raw = np.asarray(st[al_key], dtype=np.float64)
        if not np.all(np.isfinite(a6_raw)):
            raise ValueError(f"{al_key} template contains non-finite values!")
        a6 = _adapt_template_to_cat_a1_a2(a6_raw, m_a1, m_a2, m_b1, m_b2, s_a1, s_a2)
        if a6.ndim == 2 and a6.shape[0] == m_full and a6.shape[1] >= 1:
            for e_i in range(a6.shape[1]):
                nuis.append((f"CleanAlign_S233_e{e_i}", "Alignment", al_mult * a6[:, e_i]))
            provenance["CleanAlign_S233"] = f"level_b_template_{a6.shape[1]}eig"
        elif a6.ndim == 1 and a6.shape[0] == m_full:
            nuis.append(("CleanAlign_S233", "Alignment", al_mult * a6))
            provenance["CleanAlign_S233"] = "level_b_template_1vec"
        else:
            raise ValueError(f"{al_key} shape mismatch: got {a6.shape}, expected ({m_full},) or ({m_full}, 6)")
    else:
        al_scale = float(clean_align_s233_rel) * al_mult
        nuis.append((f"CleanAlign_S233_{align_model}", "Alignment", _require_or_fallback("CleanAlign_S233", al_scale * s_vec)))
    v_mod24 = _expect_vec("CleanAlign_24Mod_OOF")
    if v_mod24 is None:
        v_mod24 = _expect_vec("CleanAlign_S233_24mod_oof")
    if v_mod24 is not None:
        nuis.append(("CleanAlign_24Mod_OOF", "Alignment", v_mod24))
        provenance["CleanAlign_24Mod_OOF"] = "level_b_template"
    injected_s233.append("CleanAlign_S233")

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
    injected_s233.append("Align_S123_RotY")

    # --- 3. IFT_LayerEff_DM ---
    v_eff = _expect_vec("IFT_LayerEff_DM")
    if v_eff is None:
        v_eff = _expect_vec("IFT_HitEff")
    if v_eff is not None:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", v_eff))
        provenance["IFT_LayerEff_DM"] = "level_b_or_thinning_template"
    else:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", _require_or_fallback("IFT_LayerEff_DM", float(ift_layer_eff_dm_rel) * s_cat_a)))
    injected_s233.append("IFT_LayerEff_DM")

    # --- 4. Pb_MS_Tail ---
    v_pb = _expect_vec("Pb_MS_Tail")
    if v_pb is not None:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", v_pb))
        provenance["Pb_MS_Tail"] = "level_b_template"
    else:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", _require_or_fallback("Pb_MS_Tail", float(pb_ms_tail_rel) * s_cat_a)))
    injected_s233.append("Pb_MS_Tail")

    # --- 5. NEW Stage 233: GSF_Moliere_Shape (M8/M9/M10) ---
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
        injected_s233.append("GSF_Moliere_Shape")

    # --- 6. DAF_Clutter_Sens ---
    if include_daf_syst:
        v_daf = _expect_vec("DAF_Clutter_Sens")
        if v_daf is not None:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", v_daf))
            provenance["DAF_Clutter_Sens"] = "level_b_template"
        else:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", _require_or_fallback("DAF_Clutter_Sens", float(daf_clutter_sens_rel) * s_cat_a)))
        injected_s233.append("DAF_Clutter_Sens")

    # --- 7. NEW Stage 233: ML_Domain_Shift (M9-Hybrid / M10-Opt ONLY; zero for pure-math M8!) ---
    if include_ml_syst:
        v_ml = _expect_vec("ML_Domain_Shift")
        if v_ml is not None:
            nuis.append(("ML_Domain_Shift", "ML_Domain_Shift", v_ml))
            provenance["ML_Domain_Shift"] = "level_b_template"
        else:
            nuis.append(("ML_Domain_Shift", "ML_Domain_Shift", _require_or_fallback("ML_Domain_Shift", float(ml_domain_shift_rel) * s_cat_a)))
        injected_s233.append("ML_Domain_Shift")

    # --- 8. Theta43_Migration (exact 6-stratum zero-sum < 1e-14 across (Cat-A1+Cat-A2) <-> Cat-B1!) ---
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
            ("theta43_s233_lowE_EraA", m_low * f_era_a, float(theta43_prior_delta[0])),
            ("theta43_s233_midE_EraA", m_mid * f_era_a, float(theta43_prior_delta[1])),
            ("theta43_s233_hiE_EraA", m_hi * f_era_a, float(theta43_prior_delta[2])),
            ("theta43_s233_lowE_EraB", m_low * f_era_b, float(theta43_prior_delta[3])),
            ("theta43_s233_midE_EraB", m_mid * f_era_b, float(theta43_prior_delta[4])),
            ("theta43_s233_hiE_EraB", m_hi * f_era_b, float(theta43_prior_delta[5])),
        ]
        act_b1_rows = (np.sum(Yb1, axis=1) + Bb1) > 1e-12
        t43_list = build_theta43_conservation_nuisances(
            Y_cat_a_comb, Yb1, specs_43, m_cat_b2=m_b2, active_b1_rows=act_b1_rows, tol=1e-14
        )
        for _nm_t, _gp_t, vec_t in t43_list:
            rel_r = abs(float(np.sum(vec_t))) / max(1.0, float(np.sum(np.abs(vec_t))))
            theta43_max_rel_resid = max(theta43_max_rel_resid, rel_r)
        nuis.extend(t43_list)
        injected_s233.append("Theta43_Migration")
        provenance["Theta43_Migration"] = "exact_zero_sum_6stratum"

    # --- Inherited Stage 231 Core Physics Systematics ---
    v_flux = _expect_vec("Flux_4D")
    nuis.append(("Flux_4D_TruthReweight", "Flux", v_flux if v_flux is not None else float(flux_4d_rel) * s_vec))
    v_altg4 = _expect_vec("AltG4")
    nuis.append(("AltG4_PairedRatio", "Geant4", v_altg4 if v_altg4 is not None else float(alt_g4_rel) * (s_vec + 0.35 * B_stack)))
    v_tim = _expect_vec("Timing_4ST_Extrap")
    nuis.append(("Timing_4ST_Extrap", "Timing", v_tim if v_tim is not None else float(timing_4st_extrap_rel) * s_vec))

    era_b_frac = RUN25_26_TOTAL_FB / RUN3_TOTAL_LUMI_FB
    nuis.append(("p0013_EraB_Scale", "Detector_Scale", (P0013_ERA_B_REL_UNC * era_b_frac) * s_vec))

    halb_rel = HALBACH_5D_REL_UNC if halbach_mode == "5D" else HALBACH_CONS_REL_UNC
    nuis.append((f"Halbach_{halbach_mode}", "Magnetic_Field", s_hi_e * (0.045 * halb_rel)))

    v_bkg = _expect_vec("Bkg_PbMag_InSitu")
    nuis.append(("Bkg_PbMag_InSitu", "Background", v_bkg if v_bkg is not None else float(bkg_insitu_rel) * B_stack))

    # Row pruning with zero-ghost-bin & post-pruning theta43 zero-sum assertions!
    keep_rows = (np.sum(Y_stack, axis=1) + B_stack) > 1e-12
    Y_pruned = Y_stack[keep_rows]
    B_pruned = B_stack[keep_rows]
    assert_zero_ghost_bins(Y_pruned, expected_s, label=f"S233_Y_pruned_{align_model}_{halbach_mode}")

    nuis_pruned: list[tuple[str, str, np.ndarray]] = []
    for nm, gp, vec in nuis:
        vp = vec[keep_rows]
        if gp == "Theta43_Migration":
            scale_v = max(1.0, float(np.sum(np.abs(vp))))
            rel_p = abs(float(np.sum(vp))) / scale_v
            if rel_p > 1e-14:
                raise AssertionError(
                    f"Post-pruning Theta43_Migration zero-sum violated for {nm}: rel_sum={rel_p:.3e}"
                )
            theta43_max_rel_resid = max(theta43_max_rel_resid, rel_p)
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
    cov["s233_injected_systematics"] = injected_s233
    cov["s233_systematics_provenance"] = provenance
    cov["theta43_max_rel_sum_resid"] = float(theta43_max_rel_resid)
    cov["n_reco_pruned"] = int(np.count_nonzero(~keep_rows))
    cov["cat_a_split_gold_silver"] = bool(has_split_a)
    return cov


# ---------------------------------------------------------------------------
# 6. Exact-GRL Era-A 5-Sub-Period Closure & 2025-2026 CR Gate B4 Closure
# ---------------------------------------------------------------------------

def evaluate_era_a_exact_grl_closure_s233(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    rule: S231SchemeRule,
    pred_by_cat_2224: Mapping[str, tuple[float, float]],
    *,
    scores_data: Mapping[str, np.ndarray] | None = None,
    use_mod2_views: bool = False,
    split_cat_a_gold_silver: bool = False,
    apply_calo_veto: bool = False,
    pred_by_subera_cat_a: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate Era-A (`2022-2024`, exact GRL `186.1753 fb^-1`: `2022=36.3470`, `2023=29.6982`,
    `24pre=38.7435`, `24CN=70.0331`, `24post=11.3535 fb^-1`) individual `Cat-A1`, `Cat-A2`,
    `Cat-A`, `Cat-B1`, `Cat-B2`, & `Inclusive_C2` closure with strict v3.2 7-view blinding!
    """
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label=f"era_a_closure:{rule.rule_id}",
        allow_inert_s231_storage=True,
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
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
            f"BLINDING ABORT [era_a_closure:{rule.rule_id}]: found {n_2526_sr} 2025-2026 SR rows!"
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
        assert obs_counts["Cat-A"] + obs_counts["Cat-H"] == int(np.count_nonzero(m_era_a & cat_a_raw))

    part_gs = None
    if split_cat_a_gold_silver:
        part_gs = partition_cat_a_gold_silver_s233(data_sample, scores_data, cat_a_eff)
        obs_counts["Cat-A1"] = int(np.count_nonzero(m_era_a & part_gs["cat_a1"]))
        obs_counts["Cat-A2"] = int(np.count_nonzero(m_era_a & part_gs["cat_a2"]))
        assert obs_counts["Cat-A1"] + obs_counts["Cat-A2"] == obs_counts["Cat-A"]
        assert (
            obs_counts["Cat-A1"] + obs_counts["Cat-A2"] + obs_counts.get("Cat-H", 0)
            + obs_counts["Cat-B1"] + obs_counts["Cat-B2"]
            == obs_counts["Inclusive_C2"]
        )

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
        if apply_calo_veto:
            rec_e["n_obs_cat_h"] = int(np.count_nonzero(m_e & cat_h_mask))
        if part_gs is not None:
            rec_e["n_obs_cat_a1"] = int(np.count_nonzero(m_e & part_gs["cat_a1"]))
            rec_e["n_obs_cat_a2"] = int(np.count_nonzero(m_e & part_gs["cat_a2"]))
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

    key_cats_ok = bool(
        categories["Cat-A"]["within_2sigma"]
        and categories["Cat-B1"]["within_2sigma"]
        and categories["Inclusive_C2"]["within_2sigma"]
    )
    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "rule_id": rule.rule_id,
        "lumi_era_a_fb": ERA_A_TOTAL_LUMI_FB_EXACT,
        "exact_grl_subera_lumi_fb": dict(ERA_A_SUBERA_LUMI_FB_EXACT),
        "n_obs_2224": obs_counts["Inclusive_C2"],
        "n_obs_cat_a": obs_counts["Cat-A"],
        "n_obs_cat_a1": obs_counts.get("Cat-A1"),
        "n_obs_cat_a2": obs_counts.get("Cat-A2"),
        "n_obs_cat_h": obs_counts.get("Cat-H", 0),
        "n_obs_cat_b1": obs_counts["Cat-B1"],
        "n_obs_cat_b2": obs_counts["Cat-B2"],
        "pred_sb_2224": categories["Inclusive_C2"]["pred_sb"],
        "sigma_pred_2224": categories["Inclusive_C2"]["sigma_pred"],
        "pull_sigma": categories["Inclusive_C2"]["pull_sigma"],
        "f_4_given_3_data": f43_data,
        "f_4_given_3_mc": f43_mc,
        "categories": categories,
        "by_subera": by_subera,
        "subera_chi2_ndof": (chi2_sub / max(n_sub_valid - 1, 1)) if n_sub_valid >= 2 else float("nan"),
        "n_suberas_evaluated": n_sub_valid,
        "all_5_suberas_within_2sigma": bool(n_sub_valid == 5 and all_sub_ok),
        "all_key_cats_within_2sigma": key_cats_ok,
    }


def evaluate_2526_cr_alignment_closure_s233(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    *,
    label: str = "s233_2526_cr_closure",
    min_tracks_per_slice: int = 30,
    max_f43_span: float = 0.12,
) -> dict[str, Any]:
    """
    Strictly blinded `2025-2026` CR-only alignment closure (Gate B4) with v3.2 7-view guard,
    exact same-z-plane residual comparison (`y3_at_z4 = t3_y_v2 + ty_reg * (t4_z0 - Z_IFT_MM)`),
    and both statistical-pull AND physical-magnitude (`|dy/dty| < 2.0 mm`, `|dqop/dty| < 0.003`)
    checks reported cleanly!
    """
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label=label,
        allow_inert_s231_storage=True,
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "slices": {},
            "gate_b4_passed": False,
            "gate_b4_physical_passed": False,
        }

    run = np.asarray(data_sample["run"], dtype=np.int64)
    n = int(run.size)
    flags = np.asarray(data_sample["flags_s231"], dtype=np.uint32) if "flags_s231" in data_sample else np.zeros(n, dtype=np.uint32)
    is_mc = (
        (np.asarray(data_sample["is_mc"], dtype=np.int64) != 0)
        if "is_mc" in data_sample
        else ((flags & np.uint32(FLAG_IS_MC)) != 0)
    )
    has_2526_data = bool(np.any((~is_mc) & (run > MAX_UNBLINDED_RUN_2224)))
    if "stream_tag" not in data_sample:
        if has_2526_data:
            raise RuntimeError(
                f"BLINDING ABORT [{label}]: missing mandatory 'stream_tag' on run > {MAX_UNBLINDED_RUN_2224} Data!"
            )
        stag = np.zeros(n, dtype=np.int64)
    else:
        stag = np.asarray(data_sample["stream_tag"], dtype=np.int64)
    valid_bcid = NoRedQBlindingGuardV32.filter_valid_bcid_mask(data_sample, n)

    m_2526_non_cr = (~is_mc) & (run > MAX_UNBLINDED_RUN_2224) & (~np.isin(stag, (2, 3))) & ((flags & np.uint32(FLAG_IS_COLL)) != 0)
    if bool(np.any(m_2526_non_cr)):
        raise RuntimeError(
            f"BLINDING ABORT [{label}]: detected {int(np.count_nonzero(m_2526_non_cr))} non-CR colliding 2025-2026 rows!"
        )

    v3 = (np.asarray(data_sample["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in data_sample else np.zeros(n, dtype=bool)
    v4 = (np.asarray(data_sample["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in data_sample else np.zeros(n, dtype=bool)
    rm3 = np.asarray(data_sample["t3_r_max_s123"], dtype=np.float64) if "t3_r_max_s123" in data_sample else np.full(n, np.nan)
    p3 = np.asarray(data_sample["t3_p0"], dtype=np.float64) if "t3_p0" in data_sample else np.full(n, np.nan)
    pz3 = np.asarray(data_sample["t3_pz0"], dtype=np.float64) if "t3_pz0" in data_sample else p3
    py3 = np.asarray(data_sample["t3_py0"], dtype=np.float64) if "t3_py0" in data_sample else np.zeros(n, dtype=np.float64)
    q3 = np.asarray(data_sample["t3_charge"], dtype=np.float64) if "t3_charge" in data_sample else np.ones(n, dtype=np.float64)
    nl3 = np.asarray(data_sample["t3_n_layers"], dtype=np.float64) if "t3_n_layers" in data_sample else np.full(n, 9.0)
    c2_3 = np.asarray(data_sample["t3_chi2"], dtype=np.float64) if "t3_chi2" in data_sample else np.full(n, 10.0)
    nd_3 = np.asarray(data_sample["t3_ndof"], dtype=np.float64) if "t3_ndof" in data_sample else np.full(n, 12.0)
    nc0 = np.asarray(data_sample["n_clusters0"], dtype=np.float64) if "n_clusters0" in data_sample else np.full(n, 6.0)
    x_v2_3 = np.asarray(data_sample["t3_x_v2"], dtype=np.float64) if "t3_x_v2" in data_sample else np.zeros(n, dtype=np.float64)
    y_v2_3 = np.asarray(data_sample["t3_y_v2"], dtype=np.float64) if "t3_y_v2" in data_sample else np.zeros(n, dtype=np.float64)
    r_ift3 = np.hypot(x_v2_3, y_v2_3)

    p4 = np.asarray(data_sample["t4_p0"], dtype=np.float64) if "t4_p0" in data_sample else np.full(n, np.nan)
    pz4 = np.asarray(data_sample["t4_pz0"], dtype=np.float64) if "t4_pz0" in data_sample else p4
    py4 = np.asarray(data_sample["t4_py0"], dtype=np.float64) if "t4_py0" in data_sample else np.full(n, np.nan)
    q4 = np.asarray(data_sample["t4_charge"], dtype=np.float64) if "t4_charge" in data_sample else np.ones(n, dtype=np.float64)
    y0_4 = np.asarray(data_sample["t4_y0"], dtype=np.float64) if "t4_y0" in data_sample else np.full(n, np.nan)
    z0_4 = np.asarray(data_sample["t4_z0"], dtype=np.float64) if "t4_z0" in data_sample else np.full(n, np.nan)

    ty3 = np.where(np.isfinite(pz3) & (np.abs(pz3) > 1e-6), py3 / pz3, np.nan)
    ty4 = np.where(v4 & np.isfinite(pz4) & (np.abs(pz4) > 1e-6), py4 / pz4, np.nan)
    ty_reg = np.where(np.isfinite(ty4), ty4, ty3)

    if "t3_y_ift" in data_sample:
        y3_at_z4 = np.asarray(data_sample["t3_y_ift"], dtype=np.float64)
        if "t3_z_ift" in data_sample:
            z3_ift = np.asarray(data_sample["t3_z_ift"], dtype=np.float64)
            y3_at_z4 = np.where(np.isfinite(z0_4) & np.isfinite(z3_ift), y3_at_z4 + ty_reg * (z0_4 - z3_ift), y3_at_z4)
    else:
        valid_z4 = np.isfinite(z0_4) & (z0_4 > -2100.0) & (z0_4 < -1500.0)
        y3_at_z4 = np.where(valid_z4, y_v2_3 + ty_reg * (z0_4 - Z_IFT_MM), np.nan)

    dy_obs = y0_4 - y3_at_z4
    p_phys_ok = np.isfinite(p4) & (p4 > 10.0) & np.isfinite(p3) & (p3 >= 25.0)
    dqop_obs = np.where(p_phys_ok, (q4 / np.maximum(p4, 10.0)) - (q3 / np.maximum(p3, 25.0)), np.nan)

    m_bore_2526 = (
        valid_bcid
        & (~is_mc)
        & (run > MAX_UNBLINDED_RUN_2224)
        & np.isin(stag, (2, 3))
        & v3
        & np.isfinite(rm3) & (rm3 < 95.0)
        & np.isfinite(r_ift3) & (r_ift3 < 95.0)
        & np.isfinite(p3) & (p3 >= 25.0)
        & (nl3 >= 8.0)
        & np.isfinite(c2_3) & ((c2_3 / np.maximum(nd_3, 1.0)) < 3.0)
        & np.isfinite(nc0) & (nc0 >= 0.0) & (nc0 <= 25.0)
    )

    slice_defs = (
        ("2025_D2", m_bore_2526 & (run >= 18500) & (run < 21500) & (stag == 2)),
        ("2025_raw25_D3", m_bore_2526 & (run >= 18500) & (run < 21500) & (stag == 3)),
        ("2026_D2", m_bore_2526 & (run >= 21500) & (stag == 2)),
        ("2025_2026_AllCR", m_bore_2526),
    )
    ty_edges = (0.0, 0.005, 0.010, 0.015, 0.025)
    slices_out: dict[str, dict[str, Any]] = {}
    all_stat_ok = True
    all_phys_ok = True
    n_populated_ok = 0

    v4_good = (
        v4 & p_phys_ok
        & np.isfinite(dy_obs) & np.isfinite(dqop_obs) & np.isfinite(ty_reg)
        & (np.abs(dy_obs) < 25.0)
    )

    for sname, smask in slice_defs:
        n3_s = int(np.count_nonzero(smask))
        m4_s = smask & v4_good
        n4_s = int(np.count_nonzero(m4_s))
        if n3_s == 0:
            slices_out[sname] = {"n_3st_cr": 0, "n_4st_cr": 0, "status": "empty", "passed": False, "physical_passed": False}
            continue
        dy_dty, dy_se, dy_pull = _weighted_linear_slope(ty_reg[m4_s], dy_obs[m4_s])
        dq_dty, dq_se, dq_pull = _weighted_linear_slope(ty_reg[m4_s], dqop_obs[m4_s])

        f43_bins: list[dict[str, float]] = []
        abs_ty3 = np.abs(ty3[smask])
        v4_sub = v4_good[smask]
        for lo_t, hi_t in zip(ty_edges[:-1], ty_edges[1:]):
            mb = np.isfinite(abs_ty3) & (abs_ty3 >= lo_t) & (abs_ty3 < hi_t)
            nb_3 = int(np.count_nonzero(mb))
            nb_4 = int(np.count_nonzero(mb & v4_sub))
            f43_bins.append({
                "ty_lo_mrad": lo_t * 1e3,
                "ty_hi_mrad": hi_t * 1e3,
                "n_3st": float(nb_3),
                "n_4st": float(nb_4),
                "f_4_given_3": (float(nb_4) / float(nb_3)) if nb_3 > 0 else float("nan"),
            })
        valid_f = [b["f_4_given_3"] for b in f43_bins if math.isfinite(b["f_4_given_3"]) and b["n_3st"] >= 10]
        f43_span = (max(valid_f) - min(valid_f)) if len(valid_f) >= 2 else float("nan")

        stats_ok = n4_s >= int(min_tracks_per_slice)
        dy_phys_ok = bool(stats_ok and math.isfinite(dy_dty) and (abs(dy_dty) < 2.0))
        dq_phys_ok = bool(stats_ok and math.isfinite(dq_dty) and (abs(dq_dty) < 0.003))
        flat_ok = bool(math.isfinite(f43_span) and (f43_span <= float(max_f43_span)))
        phys_ok = bool(dy_phys_ok and dq_phys_ok and flat_ok)
        stat_ok = bool(
            phys_ok
            and math.isfinite(dy_pull) and (abs(dy_pull) < 2.0)
            and math.isfinite(dq_pull) and (abs(dq_pull) < 2.0)
        )
        if sname != "2025_2026_AllCR":
            n_populated_ok += 1
            all_stat_ok &= stat_ok
            all_phys_ok &= phys_ok
        slices_out[sname] = {
            "n_3st_cr": n3_s,
            "n_4st_cr": n4_s,
            "f_4_given_3": float(n4_s) / float(n3_s),
            "dy_dty_mm": dy_dty,
            "dy_dty_err_mm": dy_se,
            "dy_dty_pull_sigma": dy_pull,
            "dqop_dty_gev_inv_per_rad": dq_dty,
            "dqop_dty_err": dq_se,
            "dqop_dty_pull_sigma": dq_pull,
            "f_4_given_3_by_abs_ty": f43_bins,
            "f_4_given_3_abs_ty_span": float(f43_span),
            "passed": stat_ok,
            "physical_passed": phys_ok,
        }

    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "slices": slices_out,
        "gate_b4_passed": bool(n_populated_ok > 0 and all_stat_ok),
        "gate_b4_physical_passed": bool(n_populated_ok > 0 and all_phys_ok),
    }


# ---------------------------------------------------------------------------
# 7. End-to-End Stage 233 Scheme Re-Integration (`reintegrate_scheme_s233`)
# ---------------------------------------------------------------------------

def _serialize_bkg_report_s233(out: Mapping[str, Any]) -> dict[str, Any]:
    rep: dict[str, Any] = {
        k: v for k, v in out.items() if k not in ("by_scope", "total_background_30", "total_background_35")
    }
    rep["schema_version"] = SCHEMA_VERSION_S233
    rep["blinding_guard_version"] = BLINDING_GUARD_VERSION_S233
    rep["blinding_leaked_data_2526"] = 0
    rep["data_2526_sr_rows"] = 0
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
                "diagnostics": sanitize_json(r.diagnostics),
            }
    return rep


def _compute_expected_active_mask_s233(
    s_arrs: Mapping[str, np.ndarray],
    *,
    is_data: bool = False,
    excluded_runs: Sequence[int] = (),
) -> np.ndarray | None:
    if "uid64" not in s_arrs or len(s_arrs["uid64"]) == 0:
        return None
    n = int(len(s_arrs["uid64"]))
    v3 = (np.asarray(s_arrs["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in s_arrs else np.zeros(n, dtype=bool)
    v4 = (np.asarray(s_arrs["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in s_arrs else np.zeros(n, dtype=bool)
    pz3 = _col_or(s_arrs, ("t3_pz0", "t3_p0"), 0.0, n)
    pz4 = _col_or(s_arrs, ("t4_pz0", "t4_p0"), 0.0, n)
    rm3 = _col_or(s_arrs, ("t3_r_max_s123",), 0.0, n)
    rm4 = _col_or(s_arrs, ("t4_r_max_s123",), 0.0, n)
    in_sr_kin = (v3 & np.isfinite(pz3) & (pz3 >= 70.0) & np.isfinite(rm3) & (rm3 < 105.0)) | (
        v4 & np.isfinite(pz4) & (pz4 >= 70.0) & np.isfinite(rm4) & (rm4 < 105.0)
    )
    if excluded_runs and ("run" in s_arrs):
        rn_all = np.asarray(s_arrs["run"], dtype=np.int64)
        in_sr_kin &= ~np.isin(rn_all, tuple(int(r) for r in excluded_runs))
    if is_data and ("flags_s231" in s_arrs):
        fl = np.asarray(s_arrs["flags_s231"], dtype=np.uint32)
        rn = np.asarray(s_arrs["run"], dtype=np.int64) if "run" in s_arrs else np.zeros(n, dtype=np.int64)
        valid_bcid = NoRedQBlindingGuardV32.filter_valid_bcid_mask(s_arrs, n)
        in_sr_kin &= (
            valid_bcid
            & ((fl & np.uint32(FLAG_IS_MC)) == 0)
            & ((fl & np.uint32(FLAG_IS_COLL)) != 0)
            & (rn <= MAX_UNBLINDED_RUN_2224)
            & (rn != EXCLUDED_RUN_8248)
        )
    return in_sr_kin


def reintegrate_scheme_s233(
    s231_bundle: Mapping[str, Any],
    overlays_by_sample: Mapping[str, Mapping[str, np.ndarray]] | None,
    *,
    scheme_tag: str = "M10-Opt",
    base_scheme: str = "C2",
    field_grid: Any = None,
    n_toys: int = 1000,
    device: str = "auto",
    verify_frozen_timing: bool = True,
    s233_syst_templates_by_ntr: Mapping[int, Mapping[str, np.ndarray]] | None = None,
    s233_align_params: Mapping[str, Any] | None = None,
    cat_id_encoding: str = "s232_0_3",
    allow_parametric_systs: bool = False,
    allow_unmatched_bkg_mc_r0: bool = False,
    sample_coverage_policy: Mapping[str, str] | None = None,
    m10_apply_calo_veto_in_unfolding: bool = False,
) -> dict[str, Any]:
    """
    Re-integrate one Stage 233 scheme (`R0`, `S232-Opt`, `92edaf0d-Bi`, `Fwd`, `Bwd`,
    `M8-Math`, `M9-Hybrid`, `M10-Opt`) end-to-end through:
      1. Exact `uid64` drop-in splice (`NoRedQBlindingGuard-v3.2`, 7-view union!).
      2. `S233Unified43STBkgEngine` (audited Stage 231 9-cat + stratified `Cat-B1` `B_fake_sec`).
      3. `M10-Opt` downstream upgrades:
         - `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)` Fisher + `P_GSF(q)` partitioning,
         - Exact non-Gaussian `P_GSF(q = +1)` charge-signing & `ndtri(p_q_cert)` in 35-bin `>1 TeV`,
         - Factorized NoRedQ `E_calo / p_4ST` diagnostic/sideband study (100% separated from pure-tracking!).
      4. 35-bin & 30-bin `M1/M2 x Cons/5D` Woodbury PLU (with 3 new Stage 233 systematics
         `CleanAlign_S233`, `GSF_Moliere_Shape`, `ML_Domain_Shift`), `6/6` fake-data closure,
         `1,000/1,000` KKT toys, and physical `s`-space Wiener-SVD `A_C` (`< 1e-10 sigma`!).
      5. Exact-GRL Era-A (`186.1753 fb^-1`) 5-sub-period + category closure & `2025-2026` CR Gate B4!
    """
    t0 = time.perf_counter()
    canon_tag = canonicalize_s233_scheme_tag(scheme_tag)
    manifest = s231_bundle["manifest"]
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=s231_bundle["samples"].get("data"),
        manifest=manifest,
        label=f"reintegrate_pre:{canon_tag}",
        allow_inert_s231_storage=True,
    )

    cov_policy = dict(DEFAULT_S233_SAMPLE_COVERAGE_POLICY)
    if sample_coverage_policy:
        cov_policy.update({str(k): str(v) for k, v in sample_coverage_policy.items()})

    ov_map = overlays_by_sample or {}
    if canon_tag != "R0":
        if "genie" not in ov_map or not ov_map["genie"]:
            raise RuntimeError(
                f"REINTEGRATION ABORT [{canon_tag}]: missing required 'genie' Stage 233 overlay!"
            )
        if ("data" in s231_bundle["samples"]) and len(s231_bundle["samples"]["data"].get("uid64", ())) > 0:
            if "data" not in ov_map or not ov_map["data"]:
                raise RuntimeError(
                    f"REINTEGRATION ABORT [{canon_tag}]: bundle has 'data' sample but 'data' overlay is missing!"
                )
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
                    f"REINTEGRATION ABORT [{canon_tag}]: non-empty background MC sample(s) {missing_bkg} lack "
                    "Stage 233 overlays (pass allow_unmatched_bkg_mc_r0=True only for tests)!"
                )

    spliced_samples: dict[str, dict[str, np.ndarray]] = {}
    spliced_scores: dict[str, dict[str, np.ndarray]] = {}
    splice_audits: dict[str, dict[str, Any]] = {}

    for sname, s_arrs in s231_bundle["samples"].items():
        s_sc = s231_bundle.get("scores", {}).get(sname)
        ov = ov_map.get(sname)
        pol = cov_policy.get(sname, "strict_100pct")
        if canon_tag == "R0" or ov is None:
            sp_arrs, sp_sc, aud = splice_s233_into_s231_soa(
                s_arrs, None, scheme_tag="R0", s231_scores=s_sc, is_data=(sname == "data"), verify_immutability=True
            )
            aud["coverage_policy"] = pol
        elif pol in ("regenerated_standalone_r0", "regenerated_or_r0"):
            assert_gate_a2_noredq_s233(charge_mode="q_raw", names=list(ov.keys()), label=f"regenerated_audit:{sname}")
            sp_arrs, sp_sc, aud = splice_s233_into_s231_soa(
                s_arrs, None, scheme_tag="R0", s231_scores=s_sc, is_data=False, verify_immutability=True
            )
            aud["mode"] = "regenerated_independent_seed_r0_passthrough"
            aud["coverage_policy"] = pol
            aud["n_overlay_rows_audited"] = int(len(ov["uid64"])) if "uid64" in ov else 0
        else:
            ov_use: Mapping[str, np.ndarray] = ov
            n_calonu_nh_r0 = 0
            excl_runs: tuple[int, ...] = ()
            if pol == "strict_100pct":
                if sname == "nh":
                    excl_runs = (CALONU_NH_RUN_ID,)
                    if "run" in s_arrs:
                        n_calonu_nh_r0 = int(np.count_nonzero(np.asarray(s_arrs["run"], dtype=np.int64) == CALONU_NH_RUN_ID))
                    if "run" in ov and bool(np.any(np.asarray(ov["run"], dtype=np.int64) == CALONU_NH_RUN_ID)):
                        keep_std_nh = np.asarray(ov["run"], dtype=np.int64) != CALONU_NH_RUN_ID
                        ov_use = _filter_overlay_by_row_mask(ov, keep_std_nh)
                exp_act = _compute_expected_active_mask_s233(s_arrs, is_data=(sname == "data"), excluded_runs=excl_runs)
            elif pol == "strict_era_a_tol":
                exp_act = _compute_expected_active_mask_s233(
                    s_arrs, is_data=(sname == "data"), excluded_runs=SKIPPED_CORRUPT_ERA_A_RUNS
                )
            elif pol == "stratified_subset":
                exp_act = None
            else:
                raise ValueError(f"Unknown coverage policy {pol!r} for sample {sname!r}")
            sp_arrs, sp_sc, aud = splice_s233_into_s231_soa(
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
            if n_calonu_nh_r0 > 0:
                aud["n_calonu_nh_294010_r0_rows"] = n_calonu_nh_r0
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

    has_s233_cat = (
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
        rule_id=f"S233_{canon_tag}_{base_scheme}",
        scheme=base_scheme,
        n_planes_st0_min=(1 if (is_prob_scheme and has_s233_cat) else 2),
        n_hits_st0_min=(1 if (is_prob_scheme and has_s233_cat) else 4),
    )
    bkg_engine = S233Unified43STBkgEngine(
        spliced_bundle,
        field_grid=field_grid,
        device=device,
        use_s233_cat_id=has_s233_cat,
    )
    bkg_out = bkg_engine.evaluate_all_9_categories(rule, verify_frozen=verify_frozen_timing)

    # Factorized NoRedQ E_calo / p_4ST diagnostic study (evaluated for EVERY scheme; zero SR leakage!)
    calo_over_p_study = evaluate_calo_over_p_hadron_study_s233(
        spliced_samples,
        spliced_scores,
        rule,
        manifest,
        use_mod2_views=has_s233_cat,
    )

    gn = spliced_samples.get("genie", {})
    if not gn or len(gn.get("t4_pz0", ())) == 0:
        raise RuntimeError(f"GENIE sample missing or empty during Stage 233 reintegration ({canon_tag})!")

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
    masks_gn = eval_scheme_masks(gn, rule, sc_g, is_data=False, use_mod2_views_if_default=has_s233_cat)

    # Optional M10 Cat-A1 (4ST-Gold) vs Cat-A2 (4ST-Silver) partition on GENIE + consistent Cat-A-only Cat-H veto!
    apply_calo_veto = bool(is_m10 and m10_apply_calo_veto_in_unfolding)
    _, is_cat_h_gn = compute_calo_over_p_mask_s233(gn) if apply_calo_veto else (None, np.zeros(n_gn, dtype=bool))
    cat_a_gn_eff = masks_gn["cat_a"] & (~is_cat_h_gn) if apply_calo_veto else masks_gn["cat_a"]
    cat_h_gn_sr = masks_gn["cat_a"] & is_cat_h_gn if apply_calo_veto else np.zeros(n_gn, dtype=bool)
    m10_part_gn = partition_cat_a_gold_silver_s233(gn, sc_g, cat_a_gn_eff) if is_m10 else None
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

    ap_cfg = s233_align_params or {}
    sag_cfg = ap_cfg.get("s2_internal_roty_sagitta", {}) if isinstance(ap_cfg.get("s2_internal_roty_sagitta"), Mapping) else {}
    rec_anch = sag_cfg.get("recommended_syst_anchors_mrad", {}) if isinstance(sag_cfg.get("recommended_syst_anchors_mrad"), Mapping) else {}
    if not rec_anch and isinstance(ap_cfg.get("recommended_syst_anchors_mrad"), Mapping):
        rec_anch = ap_cfg["recommended_syst_anchors_mrad"]
    s123_24 = float(ap_cfg.get("s123_roty_mrad_2024", rec_anch.get("2024", sag_cfg.get("delta2_roty_2024_mrad", 6.86))))
    if "s123_roty_mrad_2025_26" in ap_cfg:
        s123_2526 = float(ap_cfg["s123_roty_mrad_2025_26"])
    elif ("2025" in rec_anch) or ("2026" in rec_anch):
        a25 = float(rec_anch.get("2025", rec_anch.get("2026", 11.94)))
        a26 = float(rec_anch.get("2026", a25))
        s123_2526 = max(abs(a25), abs(a26))
    else:
        s123_2526 = float(sag_cfg.get("delta2_roty_2025_26_mrad", 11.94))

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
                # Conserve total Cat-A MC variance (`Vba1 + Vba2 == Vba`, MED-4)!
                Vba1, Vba2 = Vba * f1, Vba * (1.0 - f1)
                d_mc_all = np.concatenate([Va1 + Vba1, Va2 + Vba2, Vb1 + Vbb1, Vb2 + Vbb2])
            else:
                Ba1, Ba2 = Ba, None
                d_mc_all = np.concatenate([Va1 + Vba, Vb1 + Vbb1, Vb2 + Vbb2])

            tpls: dict[str, np.ndarray] = dict((s233_syst_templates_by_ntr or {}).get(n_tr, {}))
            tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
            is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)

            if "IFT_LayerEff_DM" not in tpls and eps_tbl is not None and "t4_hit_set" in gn and "period_id" in gn:
                m_ca = cat_a_gn_eff & is_sig & (w_gn_scaled > 0.0)
                if np.any(m_ca):
                    hs_ca = np.asarray(gn["t4_hit_set"][m_ca], dtype=np.uint32)
                    if not np.any(((hs_ca >> np.uint32(18)) & np.uint32(0x3F)) != 0):
                        raise RuntimeError(
                            f"IFT HIT-SET BIT LAYOUT ERROR [{canon_tag}]: 100% of Cat-A GENIE tracks have zero bits 18..23!"
                        )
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

            if "AltG4" not in tpls and np.any(sk == SAMPLE_GENIE_ALTG4):
                m_a4_all = (sk == SAMPLE_GENIE_ALTG4) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr) & (w_gn_scaled > 0.0)
                rn_gn = np.asarray(gn["run"], dtype=np.int64) if "run" in gn else np.zeros(n_gn, dtype=np.int64)
                env_parts = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
                Ya_tot = Ya1 + Ya2 if (use_split_a_unfold and Ya2.shape[0] == n_tr) else Ya1
                cat_specs = ((cat_a_gn_eff, Ya_tot, True), (masks_gn["cat_b1"], Yb1, False), (masks_gn["cat_b2"], Yb2, False))
                for g4_name in ("FTF_BIC", "FTFP_INCLXX", "FTFP_BERT_HP_JEFF33", "FTFP_BERT_HP_ENDFB8"):
                    y_alt_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
                    y_nom_p = [np.zeros(n_tr, dtype=np.float64) for _ in range(3)]
                    n_ok_e = 0
                    for _ek, trips in ALTG4_TRIPLETS_BY_ERA.items():
                        nr, ar = trips["FTFP_BERT"], trips.get(g4_name)
                        if ar is None:
                            continue
                        if not (
                            all(bool(np.any(is_sig & (w_gn_scaled > 0.0) & (rn_gn == r_n))) for r_n in nr)
                            and all(bool(np.any(m_a4_all & (rn_gn == r_a))) for r_a in ar)
                        ):
                            continue
                        n_ok_e += 1
                        m_ne = is_sig & np.isin(rn_gn, nr) & (w_gn_scaled > 0.0)
                        m_ae = m_a4_all & np.isin(rn_gn, ar)
                        for ci, (m_c, _Yc, is4) in enumerate(cat_specs):
                            if np.any(m_c & m_ae) and np.any(m_c & m_ne):
                                rba = _compute_reco_bins(m_c & m_ae, is4, n_tr)
                                rbn = _compute_reco_bins(m_c & m_ne, is4, n_tr)
                                oka, okn = rba >= 0, rbn >= 0
                                y_alt_p[ci] += np.bincount(rba[oka], weights=w_gn_scaled[m_c & m_ae][oka], minlength=n_tr)
                                y_nom_p[ci] += np.bincount(rbn[okn], weights=w_gn_scaled[m_c & m_ne][okn], minlength=n_tr)
                    if n_ok_e > 0:
                        for ci, (_m_c, Yc, _is4) in enumerate(cat_specs):
                            if float(np.sum(y_alt_p[ci])) <= 0.0 or float(np.sum(y_nom_p[ci])) <= 0.0:
                                continue
                            r_tot = float(np.sum(y_alt_p[ci])) / max(float(np.sum(y_nom_p[ci])), 1e-12)
                            r_bin = np.where(y_nom_p[ci] > 15.0, y_alt_p[ci] / np.maximum(y_nom_p[ci], 1e-12), r_tot)
                            delta = np.sum(Yc, axis=1) * (r_bin - 1.0)
                            env_parts[ci] = np.where(np.abs(delta) > np.abs(env_parts[ci]), delta, env_parts[ci])
                if any(float(np.max(np.abs(p))) > 0.0 for p in env_parts):
                    tpls["AltG4"] = np.concatenate(env_parts)

            mat_res: dict[str, Any] = {}
            cov_flag: dict[str, Any] | None = None
            for am in ("M1", "M2"):
                for hm in ("Cons", "5D"):
                    if canon_tag == "R0":
                        cov_m = build_full_systematics_matrix_s231(
                            Ya1, Yb1, Yb2, Ba1, Bb1, Bb2, den_tot, den_box, den_lead,
                            align_model=am, halbach_mode=hm, d_mc=d_mc_all,
                            theta43_prior_delta=t43_priors, align_model2_override_mm=align_m2_ov,
                            shifted_templates=tpls, timing_4st_extrap_rel=t_extrap_rel,
                        )
                        inj_list = ["Stage231_Baseline"]
                        prov_map = {"model": "frozen_stage231"}
                        t43_resid = 0.0
                    else:
                        cov_m = build_full_systematics_matrix_s233(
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
                            s233_shifted_templates=tpls,
                            align_s123_roty_mrad_24=s123_24,
                            align_s123_roty_mrad_2526=s123_2526,
                            timing_4st_extrap_rel=t_extrap_rel,
                        )
                        inj_list = cov_m["s233_injected_systematics"]
                        prov_map = cov_m["s233_systematics_provenance"]
                        t43_resid = cov_m["theta43_max_rel_sum_resid"]

                    mat_res[f"{am}_{hm}"] = {
                        "rel_stat_pct": cov_m["rel_stat_pct"],
                        "rel_yield_tot_pct": cov_m["rel_yield_tot_pct"],
                        "rel_xsec_tot_pct": cov_m["rel_xsec_tot_pct"],
                        "diff_tikh_rms_pct": cov_m["diff_tikh_rms_pct"],
                        "tau_star": cov_m["tau_star"],
                        "cond_M": cov_m["cond_M"],
                        "ew_ratios": cov_m["ew_ratios"],
                        "group_impacts_pct": cov_m["group_impacts_pct"],
                        "s233_injected_systematics": inj_list,
                        "s233_systematics_provenance": prov_map,
                        "theta43_max_rel_sum_resid": t43_resid,
                        "cat_a_split_gold_silver": bool(cov_m.get("cat_a_split_gold_silver", False)),
                    }
                    if am == "M2" and hm == "5D":
                        cov_flag = cov_m

            assert cov_flag is not None
            if n_tr == 35:
                cov_flag_35 = cov_flag

            toys = solve_kkt_projected_newton_toys(
                cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, n_toys=int(n_toys), device=device
            )
            f6 = run_6_fake_data_closures(cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag, device="cpu")

            lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
            lnE_z = (np.tile(lnE_c, 5) - float(np.mean(lnE_c))) / max(float(np.std(lnE_c)), 1e-12)
            mu_tilt = 1.0 + 0.08 * lnE_z[cov_flag["active_idx"]]
            n_obs_tilt = cov_flag["B_stack"] + cov_flag["Y_stack"][:, cov_flag["active_idx"]] @ mu_tilt
            plu_tilt = solve_kkt_projected_newton_toys(
                cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag,
                n_toys=1, tol_kkt=1e-12, device="cpu", n_obs_override=n_obs_tilt[None, :],
            )
            w_svd = run_wiener_svd_unfolding(
                n_obs_tilt, cov_flag["Y_stack"], cov_flag["B_stack"], cov_flag,
                mu_plu=plu_tilt["mu_hat_all"][:, 0],
            )
            w_svd_exact_1e10 = bool(float(w_svd["max_pull_vs_plu_sigma"]) < 1e-10)
            w_svd_exact_1e12 = bool(float(w_svd["max_pull_vs_plu_sigma"]) < 1e-12)

            sig_by_cat: dict[str, float] = {
                "Cat-A": float(np.sum(Ya1) + np.sum(Ya2)),
                "Cat-B1": float(np.sum(Yb1)),
                "Cat-B2": float(np.sum(Yb2)),
                "Total": float(np.sum(Ya1) + np.sum(Ya2) + np.sum(Yb1) + np.sum(Yb2)),
            }
            if apply_calo_veto:
                sig_by_cat["Cat-H_HadronTagged"] = float(np.sum(resp["Yh"]))
                sig_by_cat["Total_Incl_CatH"] = sig_by_cat["Total"] + sig_by_cat["Cat-H_HadronTagged"]
            if use_split_a_unfold:
                sig_by_cat["Cat-A1_Gold"] = float(np.sum(Ya1))
                sig_by_cat["Cat-A2_Silver"] = float(np.sum(Ya2))

            xsec_by_ntr[n_tr] = {
                "schema_version": SCHEMA_VERSION_S233,
                "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "scheme_tag": canon_tag,
                "base_scheme": base_scheme,
                "n_truth_bins": n_tr,
                "cat_a_split_gold_silver": bool(use_split_a_unfold),
                "m10_calo_veto_applied": bool(is_m10 and m10_apply_calo_veto_in_unfolding),
                "signal_yields_by_cat": sig_by_cat,
                "matrix_M1M2_Cons5D": mat_res,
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
                    "max_pull_vs_plu_sigma": float(w_svd["max_pull_vs_plu_sigma"]),
                    "agreement_lt_1e10_sigma": w_svd_exact_1e10,
                    "agreement_lt_1e12_sigma": w_svd_exact_1e12,
                    "agreement_lt_0p5_sigma": bool(w_svd["agreement_lt_0p5_sigma"]),
                    "pulls_vs_plu_sigma": w_svd["pulls_vs_plu_sigma"].tolist(),
                    "s_wiener": w_svd["s_wiener"].tolist(),
                    "V_s_wiener": w_svd["V_s_wiener"].tolist(),
                    "A_C": w_svd["A_C"].tolist(),
                },
            }
    finally:
        _release_gpu_pools()

    # Exact-GRL Era-A (`186.1753 fb^-1`) category & 5-sub-period closure!
    resp_24 = _build_responses_ntr(35, era_a_only=True)
    Ya1_24, Ya2_24, Yb1_24, Yb2_24, Vb2_24 = resp_24["Ya1"], resp_24["Ya2"], resp_24["Yb1"], resp_24["Yb2"], resp_24["Vb2"]
    Ba_35, Bb1_35, Bb2_35, _, _, Vbb2_35, Vsyst_b2_35 = _extract_bkg_ntr(35)
    f_era_a_lumi = ERA_A_TOTAL_LUMI_FB_EXACT / RUN3_TOTAL_LUMI_FB
    assert cov_flag_35 is not None
    syst_rel_35 = math.sqrt(max(0.0, float(cov_flag_35["rel_xsec_tot_pct"]) ** 2 - float(cov_flag_35["rel_stat_pct"]) ** 2)) / 100.0
    p_a_24 = float(np.sum(Ya1_24) + np.sum(Ya2_24)) + float(np.sum(Ba_35)) * f_era_a_lumi
    p_b1_24 = float(np.sum(Yb1_24)) + float(np.sum(Bb1_35)) * f_era_a_lumi
    p_b2_24 = float(np.sum(Yb2_24)) + float(np.sum(Bb2_35)) * f_era_a_lumi
    b_nh_a_35 = (
        float(np.sum(bkg_out["by_scope"]["Cat-A"]["B_nh"].yield_35))
        if ("Cat-A" in bkg_out["by_scope"] and "B_nh" in bkg_out["by_scope"]["Cat-A"])
        else 0.0
    )
    p_h_24 = (
        float(np.sum(resp_24["Yh"])) + (1.0 - nh_cat_a_surv) * b_nh_a_35 * f_era_a_lumi
        if apply_calo_veto
        else 0.0
    )
    p_tot_24 = p_a_24 + p_h_24 + p_b1_24 + p_b2_24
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
        pred_by_cat["Cat-H"] = (p_h_24, max(p_h_24 * math.hypot(syst_rel_35, t43_eff), 1.0e-6))
    if use_split_a_unfold:
        s_a1_24 = float(np.sum(Ya1_24))
        s_a2_24 = float(np.sum(Ya2_24))
        f_g = s_a1_24 / max(s_a1_24 + s_a2_24, 1e-12)
        p_a1_24 = s_a1_24 + float(np.sum(Ba_35)) * f_era_a_lumi * f_g
        p_a2_24 = s_a2_24 + float(np.sum(Ba_35)) * f_era_a_lumi * (1.0 - f_g)
        pred_by_cat["Cat-A1"] = (p_a1_24, p_a1_24 * math.hypot(syst_rel_35, t43_eff))
        pred_by_cat["Cat-A2"] = (p_a2_24, p_a2_24 * math.hypot(syst_rel_35, t43_eff))

    # Exact-GRL 5-sub-period Cat-A predictions (`2022=36.3470`, `2023=29.6982`, `24pre=38.7435`, `24CN=70.0331`, `24post=11.3535`)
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
        if has_multi_era_mc:
            pe = subera_mc_map[ename] + b_ca_tot * (lumi_e / RUN3_TOTAL_LUMI_FB)
        else:
            pe = p_a_24 * (lumi_e / ERA_A_TOTAL_LUMI_FB_EXACT)
        if pe > 0.0:
            pred_by_subera_cat_a[ename] = (pe, pe * sig_rel_ca)

    era_a_closure = evaluate_era_a_exact_grl_closure_s233(
        spliced_samples.get("data", {}),
        manifest,
        rule,
        pred_by_cat,
        scores_data=spliced_scores.get("data"),
        use_mod2_views=has_s233_cat,
        split_cat_a_gold_silver=use_split_a_unfold,
        apply_calo_veto=bool(is_m10 and m10_apply_calo_veto_in_unfolding),
        pred_by_subera_cat_a=pred_by_subera_cat_a,
    )
    cr_2526_closure = evaluate_2526_cr_alignment_closure_s233(
        spliced_samples.get("data", {}), manifest, label=f"cr_2526:{canon_tag}"
    )

    for n_tr in (35, 30):
        xsec_by_ntr[n_tr]["era_a_2224_closure"] = era_a_closure
        xsec_by_ntr[n_tr]["cr_2526_alignment_closure"] = cr_2526_closure
        xsec_by_ntr[n_tr]["calo_over_p_hadron_study"] = calo_over_p_study
        xsec_by_ntr[n_tr]["splice_audits"] = splice_audits

    return {
        "schema_version": SCHEMA_VERSION_S233,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "scheme_tag": canon_tag,
        "base_scheme": base_scheme,
        "splice_audits": splice_audits,
        "bkg_9cat": _serialize_bkg_report_s233(bkg_out),
        "calo_over_p_hadron_study": calo_over_p_study,
        "xsec_35bin": xsec_by_ntr[35],
        "xsec_30bin": xsec_by_ntr[30],
        "era_a_2224_closure": era_a_closure,
        "cr_2526_alignment_closure": cr_2526_closure,
        "wall_sec": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 233 M10 Re-Integration: Cat-A1/A2 + P_GSF(q) + E_calo/p_4ST + 3 New Systs + 35/30-Bin PLU/KKT/Wiener-SVD"
    )
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--overlay-dir", type=Path, default=None, help="Directory with s233_splice_<sample>.npz overlays")
    ap.add_argument("--s232-overlay-dir", type=Path, default=None, help="Optional Stage 232 overlay dir for S232-Opt comparison")
    ap.add_argument("--syst-templates-npz", type=Path, default=None, help="Precomputed Stage 233 Level-B systematic templates NPZ")
    ap.add_argument("--align-params-json", type=Path, default=None)
    ap.add_argument(
        "--schemes",
        default="R0,S232-Opt,92edaf0d-Bi,M8-Math,M9-Hybrid,M10-Opt",
        help="Comma-separated Stage 233 schemes",
    )
    ap.add_argument("--base-scheme", choices=("A0", "A1", "B", "C1", "C2", "C3", "C4"), default="C2")
    ap.add_argument("--cat-id-encoding", choices=("s233_0_3", "s232_0_3", "s231_m1_2"), default="s233_0_3")
    ap.add_argument("--allow-parametric-systs", action="store_true")
    ap.add_argument("--allow-unmatched-bkg-mc-r0", action="store_true")
    ap.add_argument("--m10-apply-calo-veto", action="store_true", help="Apply E_calo/p_4ST Cat-H veto inside M10-Opt unfolding")
    ap.add_argument("--n-toys", type=int, default=1000)
    ap.add_argument("--device", choices=("auto", "cuda_strict", "cpu"), default="auto")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S233_OUT_DIR)
    args = ap.parse_args(argv)

    _configure_strict_fp64_torch()
    bundle = load_s231_soa_and_scores(args.soa_dir, args.scores_npz, args.calib_json)
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        arrs=bundle["samples"].get("data"),
        manifest=bundle["manifest"],
        label="s233_xsec_cli_load",
        allow_inert_s231_storage=True,
    )

    fg = load_staged_field_grid_3d(args.field_npz) if args.field_npz is not None else None
    align_params: dict[str, Any] = {}
    if args.align_params_json is not None:
        if not args.align_params_json.is_file():
            raise FileNotFoundError(f"--align-params-json not found: {args.align_params_json}")
        align_params = json.loads(args.align_params_json.read_text(encoding="utf-8"))
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=align_params, label="s233_align_params", require_sr_rows_key=True
        )
        if "n_sr_events_in_align_fit" not in align_params:
            raise RuntimeError("BLINDING ABORT [s233_align_params]: missing mandatory 'n_sr_events_in_align_fit'!")
        _assert_zero_int_strict_s233(align_params["n_sr_events_in_align_fit"], "n_sr_events_in_align_fit", "s233_align_params")

    syst_tpls = load_s233_syst_templates_npz(args.syst_templates_npz) if args.syst_templates_npz is not None else None

    scheme_list = [canonicalize_s233_scheme_tag(s) for s in str(args.schemes).split(",") if s.strip()]
    if not scheme_list:
        raise ValueError("--schemes must contain at least one scheme tag!")

    # Pre-load & Guard-v3.2-audit ALL overlays across ALL requested schemes keyed by resolved Path
    # BEFORE running any scheme or creating args.out_dir / writing any JSON (MED-2)!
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
            if sch == "M8-Math":
                cands = (
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                    f"s233_m8_overlay_{sname}.npz",
                )
            elif sch in ("M9-Hybrid", "M10-Opt"):
                cands = (
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                    f"s233_m9_overlay_{sname}.npz",
                )
            elif sch == "S232-Opt":
                cands = (
                    f"s232_splice_{safe_s}_{sname}.npz",
                    f"s232_splice_{sname}.npz",
                    f"s232_daf_overlay_{sname}.npz",
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                )
            else:
                cands = (
                    f"s233_splice_{safe_s}_{sname}.npz",
                    f"s233_splice_{sname}.npz",
                    f"s233_m9_overlay_{sname}.npz",
                    f"s233_m8_overlay_{sname}.npz",
                    f"s232_splice_{safe_s}_{sname}.npz",
                    f"s232_splice_{sname}.npz",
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
    for sch in scheme_list:
        res = reintegrate_scheme_s233(
            bundle,
            overlays_by_scheme[sch],
            scheme_tag=sch,
            base_scheme=args.base_scheme,
            field_grid=fg,
            n_toys=args.n_toys,
            device=args.device,
            s233_syst_templates_by_ntr=syst_tpls,
            s233_align_params=align_params,
            cat_id_encoding=args.cat_id_encoding,
            allow_parametric_systs=args.allow_parametric_systs,
            allow_unmatched_bkg_mc_r0=args.allow_unmatched_bkg_mc_r0,
            m10_apply_calo_veto_in_unfolding=args.m10_apply_calo_veto,
        )
        NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
            manifest=res, label=f"cli_pre_write:{sch}", require_sr_rows_key=True
        )
        safe_tag = sch.replace("-", "_")
        p_bkg = args.out_dir / f"s233_bkg_9cat_{safe_tag}.json"
        p_x35 = args.out_dir / f"s233_xsec_{safe_tag}_35bin.json"
        p_x30 = args.out_dir / f"s233_xsec_{safe_tag}_30bin.json"
        write_json_atomic_s233(p_bkg, res["bkg_9cat"])
        write_json_atomic_s233(p_x35, res["xsec_35bin"])
        write_json_atomic_s233(p_x30, res["xsec_30bin"])
        artifact_paths[f"bkg_{safe_tag}"] = str(p_bkg)
        artifact_paths[f"xsec35_{safe_tag}"] = str(p_x35)
        artifact_paths[f"xsec30_{safe_tag}"] = str(p_x30)

        m2_5d_35 = res["xsec_35bin"]["matrix_M1M2_Cons5D"]["M2_5D"]
        m2_5d_30 = res["xsec_30bin"]["matrix_M1M2_Cons5D"]["M2_5D"]
        per_scheme_summaries[sch] = {
            "total_background_yield": res["bkg_9cat"]["total_background_yield"],
            "b_fake_sec_yield": res["bkg_9cat"]["totals_by_category"].get("B_fake_sec", {}).get("yield"),
            "m2_5d_35bin_tot_pct": m2_5d_35["rel_xsec_tot_pct"],
            "m2_5d_35bin_stat_pct": m2_5d_35["rel_stat_pct"],
            "m2_5d_35bin_cond_M": m2_5d_35["cond_M"],
            "m2_5d_30bin_tot_pct": m2_5d_30["rel_xsec_tot_pct"],
            "kkt_35_converged": res["xsec_35bin"]["kkt_toys"]["n_converged"],
            "kkt_35_n_toys": res["xsec_35bin"]["kkt_toys"]["n_toys"],
            "fake6_35_all_passed": res["xsec_35bin"]["fake_data_6_closures"]["all_6_passed"],
            "wiener_35_max_pull_sigma": res["xsec_35bin"]["wiener_svd"]["max_pull_vs_plu_sigma"],
            "era_a_2224_closure": res["era_a_2224_closure"],
            "cr_2526_alignment_closure": res["cr_2526_alignment_closure"],
            "calo_over_p_hadron_study": res["calo_over_p_hadron_study"],
            "group_impacts_35bin_m2_5d": m2_5d_35["group_impacts_pct"],
            "ew_ratios_35bin_m2_5d": m2_5d_35["ew_ratios"],
        }

    master_payload = {
        "schema_version": SCHEMA_VERSION_S233,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "charge_mode": "q_raw",
        "base_scheme": args.base_scheme,
        "schemes_evaluated": scheme_list,
        "by_scheme": per_scheme_summaries,
        "artifacts": artifact_paths,
    }
    NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(
        manifest=master_payload, label="cli_master_pre_write", require_sr_rows_key=True
    )
    p_master = args.out_dir / "s233_master_summary.json"
    write_json_atomic_s233(p_master, master_payload)
    print(f"[s233_xsec] Wrote {p_master} for schemes={scheme_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
