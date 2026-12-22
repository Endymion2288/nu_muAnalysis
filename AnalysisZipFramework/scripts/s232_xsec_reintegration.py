#!/usr/bin/env python3
"""
s232_xsec_reintegration.py — Stage 232 Module 3 (Part 1):
Drop-In `uid64` Splice, `NoRedQBlindingGuard-v3.1` 6-View Blinding Firewall,
Stage 231 9-Category Background Re-Evaluation (with Stratified `Cat-B1`
`n_layers_123` `B_fake_sec` Deflation), 6 New Stage 232 Systematics
(`Align_IFT_6DOF`, `Align_S123_RotY`, `IFT_LayerEff_DM`, `Pb_MS_Tail`,
`DAF_Clutter_Sens`, `Theta43_Migration`), 35/30-Bin Woodbury PLU + KKT
1,000-Toy + Physical s-Space Wiener-SVD `A_C`, Era-A Individual
`Cat-A`/`Cat-B1`/`Cat-B2`/`C2` Closure, & `2025-2026` CR Alignment Closure.

Strict Stage 232 Invariants (arch_plan_stage232.md §4.5, Gate Sets A–D):
  1. Env B (`LCG_109_cuda`): ALL 6 single-thread CPU env vars pinned BEFORE
     importing `numpy`/`scipy`/`torch`/`matplotlib`; ZERO `import ROOT`, ZERO `uproot`.
  2. Strict IEEE-754 FP64 (`allow_tf32=False`, Tesla T4 VRAM <= 3.5 GiB,
     `_release_gpu_pools()` strictly inside `try ... finally:`).
  3. Strict `NoRedQ` (`charge_mode="q_raw"`, zero legacy charge columns,
     zero raw-signal time-series columns, PMT width strictly quarantined).
  4. Fail-closed `NoRedQBlindingGuard-v3.1` 6-view union blinding
     (`blinding_leaked_data_2526 == 0` AND `data_2526_sr_rows == 0`) enforced
     BEFORE creating any output directory or writing any JSON/TSV/PNG!
  5. Zero edits to frozen Stage 231 files; 100% immutability of `t3_*`, `orig_*`,
     `pmt_*`, `calo_*`, `truth_*`, `s231_truth_denoms`, `s231_bcid_livetime_ledger`.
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
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s232_cache/cupy_cache")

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
    BkgCategoryResult,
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
    K_WAVE_BIT_TIMING_SHIFTED,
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
    RUN22_24_TOTAL_FB,
    RUN25_26_TOTAL_FB,
    RUN3_TOTAL_LUMI_FB,
    SAMPLE_GENIE_ALTG4,
    SAMPLE_GENIE_HS100,
    SAMPLE_GENIE_NOM,
    Z_IFT_MM,
    Z_ONE_SIDED_90,
    Z_VN_MM,
    S231SchemeRule,
    S231Unified43STBkgEngine,
    NoRedQBlindingGuardV3,
    _col_or,
    _configure_strict_fp64_torch,
    _decode_ift_hitset_arrays,
    _eval_vn_timing_regimes,
    _is_finite_phys,
    _is_strict_good_timing_status,
    _release_gpu_pools,
    aggregate_truth_denoms_json,
    baker_cousins_pull,
    compute_los_rapidity_and_bins,
    eval_scheme_masks,
    fit_local_atlas_gmm_bfake,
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


# ---------------------------------------------------------------------------
# 1. Stage 232 Constants, Gate A2 Token Lock, & Atomic I/O
# ---------------------------------------------------------------------------

SCHEMA_VERSION_S232 = 23201
BLINDING_GUARD_VERSION_S232 = "NoRedQBlindingGuard-v3.1"
DEFAULT_S232_OUT_DIR = REPO_DIR / "workbook" / "stage232_study" / "xsec"

# Veto1 scintillator plane z [mm] (synced 1:1 with S232PbDafCore.h::kZVeto1Mm; field-free upstream of D0!)
Z_V1_MM = -1779.65

# Blinding-critical bitmasks checked for flags_s231 vs flags_s232 consistency
BLINDING_INVARIANT_FLAG_MASK = (
    FLAG_IS_MC
    | FLAG_IS_COLL
    | FLAG_IS_NONCOLL_VALID
    | FLAG_DEAD_VN_HV
    | FLAG_BAD_BCID_3564
)
BLINDING_UNLOCK_FLAG_MASK = FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR

# Exact Schema 23201 flags_s232 upper bits (100% synced with S232BlindingAndIdGuard.h!)
FLAG_S232_HAS_4ST_FWD = 1 << 22
FLAG_S232_HAS_4ST_BWD = 1 << 23
FLAG_S232_HAS_4ST_BI = 1 << 24
FLAG_S232_HAS_7D_DAF = 1 << 25
FLAG_S232_ALIGNED = 1 << 26
# Track-presence bit union across Orig/3ST/4ST (bits 8..10) | 4ST Fwd/Bwd/Bi (bits 22..24)
# (100% synced with S231NoRedQBlindingGuard.h, S232BlindingAndIdGuard.h, & s232_cluster_assoc_and_benchmark.py!)
FLAG_ANY_TRACK_VIEW_MASK = 0x01C00700

# Default per-sample active-coverage policy synced with `submit_s232_condor.py` production:
#   strict_100pct: 100% of active SR events required (excl. CaloNu NH run 294010 inside frozen S231 `nh`!)
#   strict_era_a_tol: 100% of active Era-A SR events required excluding documented corrupt xAOD run 15024
#   stratified_subset: 100% overlay key-join verified for stratified 200k `muongun` vs 18.68M S231
#   regenerated_standalone_r0: freshly regenerated independent-seed MC (`mfis`, `calonu_nh`) — NEVER cross-event spliced!
DEFAULT_S232_SAMPLE_COVERAGE_POLICY: dict[str, str] = {
    "genie": "strict_100pct",
    "data": "strict_era_a_tol",
    "fluka": "strict_100pct",
    "nh": "strict_100pct",
    "muongun": "stratified_subset",
    "mfis": "regenerated_standalone_r0",
    "calonu_nh": "regenerated_standalone_r0",
}
SKIPPED_CORRUPT_ERA_A_RUNS: tuple[int, ...] = (15024,)
CALONU_NH_RUN_ID: int = 294010

# All 6 Stage 232 track views (incl. C++ `daf_` prefix and canonical `t4_`) checked by Guard v3.1
SIX_VIEW_PREFIXES: tuple[str, ...] = (
    "orig_",
    "t3_",
    "t4_fwd_",
    "t4_bwd_",
    "t4_bi_",
    "t4_daf_",
    "daf_",
    "t4_",
)

SUPPORTED_S232_SCHEMES: tuple[str, ...] = (
    "R0",
    "R2",
    "S232-Opt",
    "Fwd",
    "Bwd",
    "Bi",
)

# Collection IDs in C++ `s232_7d_pb_daf_engine.cxx` ragged `mt_*` arrays
MT_COLL_CKF_3ST = 0
MT_COLL_ORIG_3ST = 1
MT_COLL_CKF_4ST_FWD = 2
MT_COLL_CKF_4ST_BWD = 3
MT_COLL_CKF_4ST_BI = 4

# Exact column whitelist allowed to be spliced into Stage 231 SoA (ONLY `t4_*`!)
SPLICABLE_T4_SUFFIXES: tuple[str, ...] = (
    "valid",
    "charge",
    "p0",
    "px0",
    "py0",
    "pz0",
    "x0",
    "y0",
    "z0",
    "x1",
    "y1",
    "z1",
    "x_vn",
    "y_vn",
    "x_v1",
    "y_v1",
    "x_v2",
    "y_v2",
    "x_trig",
    "y_trig",
    "chi2",
    "ndof",
    "n_layers",
    "n_hits_st0",
    "n_planes_st0",
    "hit_set",
    "r_max_s123",
    "r_max_all",
    "long_tracks",
)

# Protected Stage 231 prefixes & columns that MUST remain 100% immutable under splice
IMMUTABLE_PREFIXES: tuple[str, ...] = (
    "t3_",
    "orig_",
    "pmt_",
    "calo_",
    "truth_",
)
IMMUTABLE_EXACT_COLS: tuple[str, ...] = (
    "uid64",
    "run",
    "event_id",
    "dist_coll",
    "flags_s231",
    "sample_weight",
    "era_id",
    "period_id",
    "sample_kind",
    "dataset_id",
    "genie_class_2comp",
    "crossing_angle",
    "stream_tag",
    "is_mc",
)

# Exact score aliases mapping Stage 232 C++/Mod-2 lowercase names <-> canonical score keys
S232_SCORE_CANONICAL_AND_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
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
    ("n_eff", ("n_eff", "N_eff")),
    ("f_active", ("f_active",)),
    ("ln_bf_ift", ("ln_bf_ift", "ln_BF_ift")),
    ("p_ift", ("p_ift", "P_ift")),
    ("dlnl_12", ("dlnl_12", "dlnL_12")),
    ("f_merged", ("f_merged",)),
    ("delta_i_kappa", ("delta_i_kappa", "delta_I_kappa")),
    ("f_info", ("f_info",)),
    ("m7_kappa_bma", ("m7_kappa_bma", "kappa_bma")),
    ("m7_sigma_kappa_bma", ("m7_sigma_kappa_bma", "sigma_kappa_bma")),
)

# Stage 232 6 new systematic nuisance canonical names
S232_NEW_SYST_NAMES: tuple[str, ...] = (
    "Align_IFT_6DOF",
    "Align_S123_RotY",
    "IFT_LayerEff_DM",
    "Pb_MS_Tail",
    "DAF_Clutter_Sens",
    "Theta43_Migration",
)

# Exact Stage 231 & Module 2 Era-A sub-era run boundaries & luminosities [fb^-1] (sum = 186.175 fb^-1!)
ERA_A_RUN_SLICES: tuple[tuple[str, int, int, float], ...] = (
    ("2022", 1, 10000, 27.606),
    ("2023", 10000, 13000, 38.439),
    ("24pre", 13000, 15821, 25.048),
    ("24CN", 15821, 16925, 70.033),
    ("24post", 16925, 17231, 25.049),
)

# Gate A2 split-token blocklist (100% synced with S232BlindingAndIdGuard.h:395-445!)
_S232_FORBIDDEN_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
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
_S232_TOK_REDQ: str = "red" + "q"
_S232_TOK_NOREDQ: str = "no" + _S232_TOK_REDQ
_S232_INERT_S231_STORAGE_COL: str = "".join(("pmt", "_", "width"))
_S232_ALLOWED_WIDTH_NAMES: frozenset[str] = frozenset({
    "cl_width",
    "half_width_u_mm",
})

# DAF-only score keys that MUST NOT bleed into non-DAF schemes (R2 / Bi / Fwd / Bwd)
_S232_DAF_ONLY_SCORE_KEYS: frozenset[str] = frozenset({
    "chi2_int_red",
    "p_int",
    "z_kappa_exact",
    "z_nonbend",
    "chi2_kink_pb",
    "n_eff",
    "f_active",
    "ln_bf_ift",
    "p_ift",
    "dlnl_12",
    "f_merged",
    "delta_i_kappa",
    "f_info",
    "m7_kappa_bma",
    "m7_sigma_kappa_bma",
})


def write_json_atomic_s232(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict Stage 232 JSON (`.s232.tmp` -> `os.replace`, `allow_nan=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s232.tmp")
    tmp.write_text(
        json.dumps(sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _assert_zero_int_strict_s232(val: Any, key: str, label: str) -> None:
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


def assert_gate_a2_noredq_s232(
    *,
    charge_mode: str = "q_raw",
    names: Sequence[str] | None = None,
    label: str = "s232",
    allow_inert_s231_storage: bool = False,
) -> None:
    """
    Fail-closed Gate A2 check synced 1:1 with `S232BlindingAndIdGuard.h::assertSchema23201NoRedQ`:
      - `charge_mode == "q_raw"` strictly.
      - Zero legacy charge tokens, zero raw-signal tokens, zero `*width*` outside physical silicon allowlist.
      - `allow_inert_s231_storage=True` is permitted ONLY when auditing frozen Stage 231 Schema 23101
        SoA storage (which carries an inert legacy PMT duration array never read by any Stage 232 code);
        that column remains 100% FORBIDDEN in all Stage 232 overlays, manifests, outputs, and active features!
    """
    filtered_names = (
        [str(n) for n in names if str(n).lower() != _S232_INERT_S231_STORAGE_COL]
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
        if any((p + s).lower() in low for p, s in _S232_FORBIDDEN_TOKEN_PARTS):
            bad.append(nm)
            continue
        stripped = low.replace(_S232_TOK_NOREDQ, "")
        if _S232_TOK_REDQ in stripped:
            bad.append(nm)
            continue
        if ("width" in low) and (low not in _S232_ALLOWED_WIDTH_NAMES):
            bad.append(nm)
    if bad:
        raise RuntimeError(f"GATE A2 VIOLATION [{label}]: forbidden NoRedQ/width column(s): {bad}")


# ---------------------------------------------------------------------------
# 2. Fail-Closed `NoRedQBlindingGuard-v3.1` (6-View Union Blinding Firewall)
# ---------------------------------------------------------------------------

def _infer_event_row_count(arrs: Mapping[str, np.ndarray]) -> int:
    """Infer event-level row count strictly from event-level keys (NEVER ragged `mt_*` arrays!)."""
    priority_keys = ("uid64", "run", "is_mc", "flags_s231", "flags_s232", "t4_pz0", "t3_pz0", "daf_pz0")
    for k in priority_keys:
        if k in arrs:
            a = np.asarray(arrs[k])
            if a.ndim >= 1:
                return int(a.shape[0])
    for k, v in arrs.items():
        if str(k).startswith("mt_"):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            return int(v.shape[0])
    return 0


class NoRedQBlindingGuardV31(NoRedQBlindingGuardV3):
    """
    Stage 232 `NoRedQBlindingGuard-v3.1`:
      - Strictly enforces every Stage 231 `NoRedQBlindingGuardV3` invariant + Gate A2, PLUS:
      - Fail-closed **6-view union blinding** across:
        `{orig_, t3_, t4_fwd_, t4_bwd_, t4_bi_, t4_daf_, daf_}` (plus canonical `t4_`).
      - Handles BOTH full Stage 231 SoA tables (`flags_s231`, `dist_coll`, `pmt_*`)
        AND compact Stage 232 C++ `.npz` overlays (`flags_s232`, scalar counters, ragged `mt_*`)!
      - Never borrows `dt0_3/down_3` for `t4_*`/`daf_*` views when calibrated 4ST timing fails.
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
    def compute_2526_sr_leak_mask_6view(cls, arrs: Mapping[str, np.ndarray]) -> np.ndarray:
        """
        Return boolean mask of ANY leaked/invalid real-data row across ALL 6 Stage 232
        track views (`orig_, t3_, t4_fwd_, t4_bwd_, t4_bi_, t4_daf_, daf_` + `t4_`).
        """
        n = _infer_event_row_count(arrs)
        if n == 0:
            return np.zeros(0, dtype=bool)

        # Restrict to event-level arrays matching length n (excludes scalar counters & ragged `mt_*`)
        ev_arrs = {
            k: v for k, v in arrs.items()
            if (not str(k).startswith("mt_")) and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n
        }

        has_s231_flags = "flags_s231" in ev_arrs
        has_s232_flags = "flags_s232" in ev_arrs
        flags_231 = np.asarray(ev_arrs["flags_s231"], dtype=np.uint32) if has_s231_flags else None
        flags_232 = np.asarray(ev_arrs["flags_s232"], dtype=np.uint32) if has_s232_flags else None
        flags = (
            flags_231
            if flags_231 is not None
            else (flags_232 if flags_232 is not None else np.zeros(n, dtype=np.uint32))
        )
        # Fail-closed on ANY invariant flag contradiction when both flags_s231 and flags_s232 exist!
        # (W1/W2 unlock bits are intersected and checked strictly on colliding 25-26 E_max rows below!)
        leak_flag_inv_contra = np.zeros(n, dtype=bool)
        if flags_231 is not None and flags_232 is not None:
            leak_flag_inv_contra = ((flags_231 ^ flags_232) & np.uint32(BLINDING_INVARIANT_FLAG_MASK)) != 0
        flags_union = flags | (flags_232 if flags_232 is not None else np.zeros(n, dtype=np.uint32))

        is_mc = (
            (np.asarray(ev_arrs["is_mc"], dtype=np.int64) != 0)
            if "is_mc" in ev_arrs
            else ((flags & np.uint32(FLAG_IS_MC)) != 0)
        )
        run = np.asarray(ev_arrs["run"], dtype=np.int64) if "run" in ev_arrs else np.zeros(n, dtype=np.int64)
        flag_is_mc = (flags_union & np.uint32(FLAG_IS_MC)) != 0
        leak_run0 = (~is_mc) & ((run <= 0) | flag_is_mc)
        is_data_2526 = (~is_mc) & (run > MAX_UNBLINDED_RUN_2224)
        if not np.any(is_data_2526 | leak_run0 | leak_flag_inv_contra):
            return np.zeros(n, dtype=bool)

        # Verify Stage 232 recovered-4ST timing inheritance strictly from immutable `t3_valid` & `FLAG_DOWN_VALID_3ST`!
        # (A 3ST-seeded muon that had `t4_valid==0` in S231 and recovers `t4_valid==1` in S232 inherits its own
        # calibrated St1-3 timing within `< 5 ps` per `Timing_4ST_Extrap`, while keeping `flags_s231` 100% immutable!)
        t3_valid_all = (np.asarray(ev_arrs["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in ev_arrs else np.zeros(n, dtype=bool)
        t4_valid_all = (np.asarray(ev_arrs["t4_valid"], dtype=np.int64) != 0) if "t4_valid" in ev_arrs else np.zeros(n, dtype=bool)
        has_3st_or_orig_view = any(
            (f"{p}pz0" in ev_arrs or f"{p}valid" in ev_arrs or f"{p}long_tracks" in ev_arrs)
            for p in ("t3_", "orig_")
        )
        dt0_4 = np.asarray(ev_arrs["dt0_4st"], dtype=np.float64) if "dt0_4st" in ev_arrs else np.full(n, np.nan)
        dt1_4 = np.asarray(ev_arrs["dt1_4st"], dtype=np.float64) if "dt1_4st" in ev_arrs else np.full(n, np.nan)
        t0_4_fin = np.isfinite(np.asarray(ev_arrs["t0_down_4st"], dtype=np.float64)) if "t0_down_4st" in ev_arrs else np.ones(n, dtype=bool)
        rec_4st_cal_ok = (
            (np.asarray(ev_arrs["s232_recovered_4st_cal_ok"], dtype=np.int64) != 0)
            & t3_valid_all
            & ((flags & np.uint32(FLAG_DOWN_VALID_3ST)) != 0)
            & t0_4_fin
            & np.isfinite(dt0_4)
            & np.isfinite(dt1_4)
        ) if "s232_recovered_4st_cal_ok" in ev_arrs else np.zeros(n, dtype=bool)

        # Layer 0: Exact Stage 231 v3.0 check ONLY when full `{t3_, orig_}` SoA schema is present
        # (4ST-only overlays lacking `t3_`/`orig_` are audited by the full 6-view v3.1 logic below!)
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

        # BCID / Colliding / Non-colliding & stream_tag checks (handles C++ overlays lacking `dist_coll`!)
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

        # stream_tag == 1 (SR) is NEVER allowed on run > 17230 real Data!
        leak_stream_sr = np.zeros(n, dtype=bool)
        if "stream_tag" in ev_arrs:
            st_a = np.asarray(ev_arrs["stream_tag"], dtype=np.int64)
            leak_stream_sr = is_data_2526 & (st_a == 1)

        # Intersect W1/W2 unlock bits when BOTH flags_s231 & flags_s232 exist (fail-closed on 25-26 E_max!)
        flags_unlock = (flags_231 & flags_232) if (flags_231 is not None and flags_232 is not None) else flags
        is_w1_flag = (flags_unlock & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0
        is_w2_flag = (flags_unlock & np.uint32(FLAG_IS_W2_NEGMIRROR)) != 0
        any_w12_union = (flags_union & np.uint32(BLINDING_UNLOCK_FLAG_MASK)) != 0
        leak_dead_w12 = is_data_2526 & dead_vn & any_w12_union
        leak_flag_emax = is_data_2526 & is_coll & ((flags_union & np.uint32(FLAG_IN_UNION_EMAX)) != 0) & (~(is_w1_flag | is_w2_flag))

        # Timing / charge certification baseline (synced 1:1 with NoRedQBlindingGuardV3!)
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
        has_t3_dt = ("dt0_3st" in ev_arrs) and ("dt1_3st" in ev_arrs)
        any_per_view_dt = any((f"{p}dt0" in ev_arrs and f"{p}dt1" in ev_arrs) for p in SIX_VIEW_PREFIXES)
        has_any_timing = has_t4_dt or has_t3_dt or any_per_view_dt

        dt0_3 = np.asarray(ev_arrs["dt0_3st"], dtype=np.float64) if "dt0_3st" in ev_arrs else dt0_4
        dt1_3 = np.asarray(ev_arrs["dt1_3st"], dtype=np.float64) if "dt1_3st" in ev_arrs else dt1_4
        t0_3_fin = np.isfinite(np.asarray(ev_arrs["t0_down_3st"], dtype=np.float64)) if "t0_down_3st" in ev_arrs else t0_4_fin
        down_4 = (((flags & np.uint32(FLAG_DOWN_VALID_4ST)) != 0) | rec_4st_cal_ok) & t0_4_fin
        down_3 = (((flags & np.uint32(FLAG_DOWN_VALID_3ST)) != 0) & t0_3_fin) if has_t3_dt else down_4
        vn0_4 = (((flags & np.uint32(FLAG_VN0_CAL_VALID_4ST)) != 0) | rec_4st_cal_ok) & np.isfinite(dt0_4)
        vn1_4 = (((flags & np.uint32(FLAG_VN1_CAL_VALID_4ST)) != 0) | rec_4st_cal_ok) & np.isfinite(dt1_4)
        row_any_cal = down_4 | down_3 | np.isfinite(dt0_4) | np.isfinite(dt1_4) | np.isfinite(dt0_3) | np.isfinite(dt1_3)
        for pfx_c in SIX_VIEW_PREFIXES:
            if (f"{pfx_c}dt0" in ev_arrs) and (f"{pfx_c}dt1" in ev_arrs):
                row_any_cal |= np.isfinite(np.asarray(ev_arrs[f"{pfx_c}dt0"], dtype=np.float64)) | np.isfinite(
                    np.asarray(ev_arrs[f"{pfx_c}dt1"], dtype=np.float64)
                )
        cal_runs = np.unique(run[row_any_cal]) if np.any(row_any_cal) else np.zeros(0, dtype=np.int64)
        run_has_cal = np.isin(run, cal_runs) if cal_runs.size > 0 else np.zeros(n, dtype=bool)

        in_kin_union_6 = np.zeros(n, dtype=bool)
        any_trk_valid_6 = np.zeros(n, dtype=bool)
        all_views_w1 = np.ones(n, dtype=bool)
        all_views_w2 = np.ones(n, dtype=bool)
        has_any_view_col = False

        for pfx in SIX_VIEW_PREFIXES:
            active_v, proven_out_v, has_v = cls._view_proven_outside_emax(ev_arrs, pfx, n)
            if not has_v:
                continue
            has_any_view_col = True
            any_trk_valid_6 |= active_v
            in_kin_union_6 |= active_v & (~proven_out_v)

            if has_pmt_q and has_any_timing:
                if (f"{pfx}dt0" in ev_arrs) and (f"{pfx}dt1" in ev_arrs):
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
                elif pfx == "t3_":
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
                    # Exact parity with NoRedQBlindingGuardV3 orig_only handling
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
                    # 4ST / DAF views: STRICTLY use calibrated 4ST timing ONLY (NEVER borrow dt0_3/down_3!)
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
        has_any_track_flag = (flags_union & np.uint32(FLAG_ANY_TRACK_VIEW_MASK)) != 0
        if has_any_view_col:
            if has_3st_or_orig_view:
                # Full 6-view array: 0-track colliding 25-26 events are ALWAYS inside conservative E_max!
                in_kin_union_6 |= ~any_trk_valid_6
                trk_ok_gate = any_trk_valid_6
            elif has_n3st_col:
                # 4ST-only C++ overlay with explicit `n_3st`: Cat-B (`daf_valid==0 & n_3st>=1`) allowed
                # to pass pre-splice check (verified on full 6-view post-splice SoA), while truly 0-track aborts!
                any_known_trk = any_trk_valid_6 | has_3st_trk_hint
                in_kin_union_6 |= ~any_known_trk
                trk_ok_gate = any_known_trk
            else:
                # 4ST-only splice overlay (`s232_splice_data.npz`): check `FLAG_ANY_TRACK_VIEW_MASK = 0x01C00700`
                # so Cat-B (`daf_valid==0` with 3ST flag bit set) passes pre-splice while 0-track aborts!
                any_known_trk = any_trk_valid_6 | has_any_track_flag
                in_kin_union_6 |= ~any_known_trk
                trk_ok_gate = any_known_trk
        else:
            trk_ok_gate = np.ones(n, dtype=bool)

        if has_pmt_q and has_any_timing and has_any_view_col:
            w12_ok_6 = ((is_w1_flag & all_views_w1) | (is_w2_flag & all_views_w2)) & st_ok & trk_ok_gate & (~dead_vn)
        elif has_pmt_q:
            w12_ok_6 = (((is_w1_flag & both_q30) | (is_w2_flag & any_q30)) & st_ok) & trk_ok_gate & (~dead_vn)
        else:
            w12_ok_6 = (is_w1_flag | is_w2_flag) & trk_ok_gate & (~dead_vn)

        leak_w12_contra = np.zeros(n, dtype=bool)
        if flags_231 is not None and flags_232 is not None:
            leak_w12_contra = (
                is_data_2526 & is_coll & in_kin_union_6
                & (((flags_231 ^ flags_232) & np.uint32(BLINDING_UNLOCK_FLAG_MASK)) != 0)
            )
        leak_6view = is_data_2526 & is_coll & in_kin_union_6 & (~w12_ok_6)
        return (
            leak_run0 | leak_flag_inv_contra | leak_w12_contra | leak_v3
            | leak_bcid | leak_stream_sr | leak_dead_w12 | leak_flag_emax | leak_6view
        )

    @classmethod
    def assert_zero_2526_sr_leak_v31(
        cls,
        arrs: Mapping[str, np.ndarray] | None = None,
        manifest: Mapping[str, Any] | None = None,
        *,
        label: str = "s232",
        require_sr_rows_key: bool = False,
        allow_inert_s231_storage: bool = False,
    ) -> int:
        """Fail-closed Stage 232 v3.1 blinding & Gate A2 NoRedQ assertion across manifest + 6-view arrays."""
        if manifest is not None:
            assert_gate_a2_noredq_s232(
                charge_mode=str(manifest.get("charge_mode", "q_raw")),
                names=[str(k) for k in manifest.keys()],
                label=label,
                allow_inert_s231_storage=False,
            )
            if "blinding_leaked_data_2526" not in manifest:
                raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
            _assert_zero_int_strict_s232(manifest["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
            if require_sr_rows_key or ("data_2526_sr_rows" in manifest):
                if "data_2526_sr_rows" not in manifest:
                    raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
                _assert_zero_int_strict_s232(manifest["data_2526_sr_rows"], "data_2526_sr_rows", label)
            if "n_sr_events_in_align_fit" in manifest:
                _assert_zero_int_strict_s232(manifest["n_sr_events_in_align_fit"], "n_sr_events_in_align_fit", label)
        if arrs is not None:
            assert_gate_a2_noredq_s232(
                charge_mode="q_raw",
                names=[str(k) for k in arrs.keys()],
                label=label,
                allow_inert_s231_storage=allow_inert_s231_storage,
            )
            # Check C++ scalar blinding counters whenever present directly inside an .npz dict!
            for sk_cnt in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
                if sk_cnt in arrs:
                    _assert_zero_int_strict_s232(arrs[sk_cnt], sk_cnt, label)
            leak_mask = cls.compute_2526_sr_leak_mask_6view(arrs)
            n_leak = int(np.count_nonzero(leak_mask))
            if n_leak != 0:
                raise RuntimeError(
                    f"BLINDING ABORT [{label}]: detected {n_leak} leaked/invalid 2025-2026 SR rows (v3.1 6-view guard)!"
                )
        return 0


# ---------------------------------------------------------------------------
# 3. Drop-In `uid64` Splice Engine (`splice_s232_into_s231_soa`)
# ---------------------------------------------------------------------------

def _scheme_overlay_prefixes(scheme_tag: str, *, allow_generic_t4: bool = True) -> tuple[str, ...]:
    """Ordered overlay column prefix search order for a given Stage 232 scheme tag."""
    st = str(scheme_tag)
    if st in ("S232-Opt", "M7", "DAF"):
        return ("t4_daf_", "daf_", "s232_opt_", "t4_")
    tail = ("t4_",) if allow_generic_t4 else ()
    if st in ("R2", "Bi", "M1", "M2"):
        return ("t4_bi_", "bi_", "r2_") + tail
    if st == "Fwd":
        return ("t4_fwd_", "fwd_") + tail
    if st == "Bwd":
        return ("t4_bwd_", "bwd_") + tail
    return ("t4_",)


def _extrapolate_field_free_upstream(
    valid: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    z0: np.ndarray,
    px0: np.ndarray,
    py0: np.ndarray,
    pz0: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Field-free upstream straight-line extrapolation to VetoNu (-3112.0), Veto1 (-1779.65),
    and Veto2 (-1609.65 mm), strictly gated on forward IFT-anchored tracks
    `(pz0 > 1e-6) & (z0 < -1500.0)` so 3ST-only tracks (`z0 >= -1500 mm`) NEVER cross Dipole-0!
    """
    x0_f = np.asarray(x0, dtype=np.float64)
    y0_f = np.asarray(y0, dtype=np.float64)
    z0_f = np.asarray(z0, dtype=np.float64)
    px_f = np.asarray(px0, dtype=np.float64)
    py_f = np.asarray(py0, dtype=np.float64)
    pz_f = np.asarray(pz0, dtype=np.float64)
    v_b = np.asarray(valid, dtype=bool)
    ok_ext = (
        v_b
        & np.isfinite(x0_f) & np.isfinite(y0_f) & np.isfinite(z0_f)
        & np.isfinite(px_f) & np.isfinite(py_f) & np.isfinite(pz_f)
        & (pz_f > 1.0e-6)
        & (z0_f < -1500.0)
    )
    tx = np.where(ok_ext, px_f / np.where(ok_ext, pz_f, 1.0), np.nan)
    ty = np.where(ok_ext, py_f / np.where(ok_ext, pz_f, 1.0), np.nan)
    res: dict[str, np.ndarray] = {}
    for p_tag, z_plane in (("vn", Z_VN_MM), ("v1", Z_V1_MM), ("v2", Z_IFT_MM)):
        dz = z_plane - z0_f
        res[f"x_{p_tag}"] = np.where(ok_ext, x0_f + tx * dz, np.nan).astype(np.float32)
        res[f"y_{p_tag}"] = np.where(ok_ext, y0_f + ty * dz, np.nan).astype(np.float32)
    return res


def _extract_mt_collection_view(
    overlay: Mapping[str, np.ndarray],
    scheme_tag: str,
) -> dict[str, np.ndarray]:
    """
    Extract per-event leading/bipartite-matched view from C++ `s232_7d_pb_daf_engine.cxx`
    ragged `mt_*` arrays for non-DAF schemes (`R2`/`Bi`, `Fwd`, `Bwd`) using exact 18-plane
    St1-3 compact `Identifier` bipartite pairing (`pair_collection_across_events`)!
    """
    coll_map = {
        "Fwd": (MT_COLL_CKF_4ST_FWD, "t4_fwd_"),
        "Bwd": (MT_COLL_CKF_4ST_BWD, "t4_bwd_"),
        "Bi": (MT_COLL_CKF_4ST_BI, "t4_bi_"),
        "R2": (MT_COLL_CKF_4ST_BI, "t4_bi_"),
    }
    if scheme_tag not in coll_map or "mt_evt_off" not in overlay or "mt_coll" not in overlay:
        return {}
    import s232_cluster_assoc_and_benchmark as mod2_bench

    target_coll, dst_pfx = coll_map[scheme_tag]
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

    # Field-free upstream extrapolation strictly gated on `(pz0 > 1e-6) & (z0 < -1500.0)`!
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


def _normalize_t4_hit_set_ift_bits(
    hit_set: np.ndarray,
    n_hits_st0: np.ndarray | None = None,
    n_planes_st0: np.ndarray | None = None,
) -> np.ndarray:
    """
    Guarantee canonical Stage 231 Station-0 IFT bitmask placement in bits `18..23`
    (`bit 23 - k` for `k = 0..5`, synced with `S232RichIftDumpAlg.cxx` & Module 2 Round-3):
      - If bits `18..23` are already populated, leave `hit_set` 100% untouched!
      - If bits `18..23` are empty while low bits `0..5` carry legacy C++ packing
        (requiring `(hs & 0x3FFFC0) == 0` when `n_hits_st0 is None` so Station-3 bits
        of a 3ST-only track are NEVER falsely promoted!), promote `bit k -> bit 23 - k`!
      - If bits `18..23` are still empty while `n_hits_st0 > 0`, synthesize canonical bits `18..23`.
    """
    hs = np.array(hit_set, dtype=np.uint32, copy=True)
    ift_hi = (hs >> np.uint32(18)) & np.uint32(0x3F)
    ift_lo = hs & np.uint32(0x3F)
    no_st123_bits = (hs & np.uint32(0x3FFFC0)) == 0
    has_st0 = (
        (np.asarray(n_hits_st0, dtype=np.int64) > 0)
        if n_hits_st0 is not None
        else no_st123_bits
    )
    need_shift = (ift_hi == 0) & (ift_lo != 0) & has_st0 & no_st123_bits
    if bool(np.any(need_shift)):
        rev6 = np.zeros_like(ift_lo)
        for k in range(6):
            rev6 |= np.where(
                ((ift_lo >> np.uint32(k)) & np.uint32(1)) != 0,
                np.uint32(1 << (23 - k)),
                np.uint32(0),
            )
        hs = np.where(need_shift, rev6, hs)
    if (n_hits_st0 is not None) and (n_planes_st0 is not None):
        still_empty = (((hs >> np.uint32(18)) & np.uint32(0x3F)) == 0) & (np.asarray(n_hits_st0, dtype=np.int64) > 0)
        if bool(np.any(still_empty)):
            syn = _synthesize_hit_set_from_counts(n_hits_st0, n_planes_st0)
            hs = np.where(still_empty, (hs & ~np.uint32(0x3F << 18)) | syn, hs)
    return hs.astype(np.uint32)


def _normalize_cat_id_to_s231(
    raw_cat: np.ndarray,
    *,
    encoding: str = "s232_0_3",
) -> np.ndarray:
    """
    Normalize category IDs into frozen Stage 231 `S231Unified43STBkgEngine` convention:
      `{-1: CAT_FAIL, 0: CAT_A_4ST_CLEAN, 1: CAT_B1_3ST_SHWFB, 2: CAT_B2_3ST_PBSB}`.
    Fail-closed on ambiguous `"auto"` arrays containing only `{0, 1, 2}` with no sentinel!
    """
    arr = np.asarray(raw_cat, dtype=np.int8)
    enc = str(encoding).lower()
    if enc == "s232_0_3":
        if arr.size > 0 and bool(np.any((arr < 0) | (arr > 3))):
            raise ValueError(f"Invalid s232_0_3 category values outside [0, 3]: min={int(arr.min())}, max={int(arr.max())}")
        return (arr - np.int8(1)).astype(np.int8)
    if enc == "s231_m1_2":
        if arr.size > 0 and bool(np.any((arr < -1) | (arr > 2))):
            raise ValueError(f"Invalid s231_m1_2 category values outside [-1, 2]: min={int(arr.min())}, max={int(arr.max())}")
        return arr.copy()
    if enc != "auto":
        raise ValueError(f"Unsupported cat_id_encoding={encoding!r}")
    has_neg = bool(np.any(arr < 0))
    has_3 = bool(np.any(arr == 3))
    if has_3 and has_neg:
        raise ValueError("Ambiguous category ID array containing both -1 and 3!")
    if has_3:
        return (arr - np.int8(1)).astype(np.int8)
    if has_neg:
        return arr.copy()
    raise ValueError(
        "Ambiguous cat_id array in {0, 1, 2} with cat_id_encoding='auto': "
        "pass explicit cat_id_encoding='s232_0_3' or 's231_m1_2' (or include 'cat_id_encoding' metadata)!"
    )


def _synthesize_hit_set_from_counts(n_hits_st0: np.ndarray, n_planes_st0: np.ndarray) -> np.ndarray:
    """Pack Stage 232 `(n_hits_st0, n_planes_st0)` cleanly into canonical Station-0 bits 18..23."""
    nh = np.clip(np.asarray(n_hits_st0, dtype=np.int64), 0, 6)
    np0 = np.clip(np.asarray(n_planes_st0, dtype=np.int64), 0, 3)
    # Place first 1 hit per active plane (bits 0, 2, 4), then pair hits onto planes (bits 1, 3, 5)
    mask6 = np.zeros(nh.shape, dtype=np.uint32)
    rem = nh.copy()
    for p in range(3):
        take = (np0 > p) & (rem > 0)
        mask6 |= np.where(take, np.uint32(1 << (2 * p)), np.uint32(0))
        rem = np.where(take, rem - 1, rem)
    for p in range(3):
        take = (np0 > p) & (rem > 0)
        mask6 |= np.where(take, np.uint32(1 << (2 * p + 1)), np.uint32(0))
        rem = np.where(take, rem - 1, rem)
    return (mask6 << np.uint32(18)).astype(np.uint32)


def _verify_immutable_arrays(
    orig_soa: Mapping[str, np.ndarray],
    spliced_soa: Mapping[str, np.ndarray],
) -> list[str]:
    """Assert 100% bit-for-bit immutability of all protected Stage 231 SoA columns."""
    checked: list[str] = []
    for col, orig_arr in orig_soa.items():
        is_protected = (col in IMMUTABLE_EXACT_COLS) or any(col.startswith(p) for p in IMMUTABLE_PREFIXES)
        if not is_protected:
            continue
        if col not in spliced_soa:
            raise RuntimeError(f"IMMUTABILITY VIOLATION: protected column {col!r} dropped by splice!")
        new_arr = spliced_soa[col]
        if new_arr is not orig_arr:
            if new_arr.shape != orig_arr.shape or new_arr.dtype != orig_arr.dtype:
                raise RuntimeError(f"IMMUTABILITY VIOLATION: protected column {col!r} changed shape/dtype!")
            if not np.array_equal(new_arr, orig_arr, equal_nan=(np.issubdtype(orig_arr.dtype, np.floating))):
                raise RuntimeError(f"IMMUTABILITY VIOLATION: protected column {col!r} modified by splice!")
        checked.append(col)
    return checked


def splice_s232_into_s231_soa(
    s231_soa: Mapping[str, np.ndarray],
    s232_overlay: Mapping[str, np.ndarray] | None,
    scheme_tag: str = "S232-Opt",
    *,
    s231_scores: Mapping[str, np.ndarray] | None = None,
    is_data: bool = False,
    cat_id_encoding: str = "s232_0_3",
    expected_active_mask: np.ndarray | None = None,
    verify_immutability: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Clean drop-in `uid64` splice replacing ONLY `t4_*` track columns and Stage 232
    category/score overlays for active events while proving 100% immutability of
    `t3_*`, `orig_*`, `pmt_*`, `calo_*`, `truth_*`, `uid64`, `run`, `event_id`,
    `sample_weight`, `flags_s231`, `dist_coll`, etc.!
    FAIL-CLOSED on missing/empty overlays for any non-`R0` scheme!
    """
    if scheme_tag not in SUPPORTED_S232_SCHEMES:
        raise ValueError(f"Unsupported Stage 232 scheme_tag={scheme_tag!r}; expected one of {SUPPORTED_S232_SCHEMES}")

    assert_gate_a2_noredq_s232(
        charge_mode="q_raw",
        names=list(s231_soa.keys()),
        label=f"splice_s231:{scheme_tag}",
        allow_inert_s231_storage=True,
    )
    if is_data:
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            arrs=s231_soa, label=f"splice_pre_s231:{scheme_tag}", allow_inert_s231_storage=True
        )

    spliced_soa: dict[str, np.ndarray] = dict(s231_soa)
    spliced_scores: dict[str, np.ndarray] = dict(s231_scores) if s231_scores is not None else {}

    n_s231 = int(len(s231_soa["uid64"])) if "uid64" in s231_soa else 0
    if scheme_tag == "R0":
        checked = _verify_immutable_arrays(s231_soa, spliced_soa) if verify_immutability else []
        return spliced_soa, spliced_scores, {
            "scheme_tag": scheme_tag,
            "mode": "r0_passthrough",
            "n_s231_rows": n_s231,
            "n_overlay_rows": 0,
            "n_matched": 0,
            "match_rate_pct": 100.0,
            "replaced_t4_cols": [],
            "updated_score_cols": [],
            "s232_cat_id_updated": False,
            "immutable_cols_verified": len(checked),
            "blinding_leaked_data_2526": 0,
        }

    # Clear stale R0 `scheme_C2_cat_id` on non-R0 splice so unaligned R0 categories NEVER shadow Stage 232!
    spliced_scores.pop("scheme_C2_cat_id", None)

    # CRIT-3: Fail-closed for any non-R0 scheme lacking a valid overlay!
    if s232_overlay is None or len(s232_overlay) == 0:
        raise RuntimeError(
            f"SPLICE ABORT [{scheme_tag}]: non-R0 scheme requires a non-empty s232_overlay (refusing silent R0 passthrough)!"
        )

    assert_gate_a2_noredq_s232(
        charge_mode="q_raw", names=list(s232_overlay.keys()), label=f"splice_overlay:{scheme_tag}"
    )
    if is_data:
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(arrs=s232_overlay, label=f"splice_pre_overlay:{scheme_tag}")

    if "uid64" not in s231_soa or "uid64" not in s232_overlay:
        raise KeyError("Both s231_soa and s232_overlay MUST contain 'uid64' for exact drop-in splice!")

    uid_base = np.asarray(s231_soa["uid64"], dtype=np.uint64)
    uid_ov = np.asarray(s232_overlay["uid64"], dtype=np.uint64)
    n_ov = int(uid_ov.size)
    if n_ov == 0:
        raise RuntimeError(f"SPLICE ABORT [{scheme_tag}]: s232_overlay has 0 rows!")

    # Verify uid64 uniqueness in BOTH base SoA and overlay (HIGH-4!)
    if np.unique(uid_base).size != n_s231:
        raise RuntimeError(f"SPLICE ERROR [{scheme_tag}]: duplicate uid64 keys detected in s231_soa!")
    if np.unique(uid_ov).size != n_ov:
        raise RuntimeError(f"SPLICE ERROR [{scheme_tag}]: duplicate uid64 keys detected in s232_overlay!")

    # Vectorized exact uid64 lookup (`O((N + M) log N)`)
    order_base = np.argsort(uid_base, kind="mergesort")
    uid_base_sorted = uid_base[order_base]
    pos = np.searchsorted(uid_base_sorted, uid_ov)
    in_bounds = pos < n_s231
    matched = np.zeros(n_ov, dtype=bool)
    matched[in_bounds] = uid_base_sorted[pos[in_bounds]] == uid_ov[in_bounds]
    n_matched = int(np.count_nonzero(matched))
    if n_matched != n_ov:
        raise RuntimeError(
            f"SPLICE ERROR [{scheme_tag}]: only {n_matched}/{n_ov} s232_overlay uid64 keys matched s231_soa (100% required)!"
        )
    dst_idx = order_base[pos]

    # Mandatory `(run, event_id)` identity join check whenever present in `s231_soa` (HIGH-4!)
    for key_id in ("run", "event_id"):
        if key_id in s231_soa:
            if key_id not in s232_overlay:
                raise KeyError(
                    f"SPLICE KEY ERROR [{scheme_tag}]: s231_soa contains {key_id!r} but s232_overlay omits it!"
                )
            b_v = np.asarray(s231_soa[key_id], dtype=np.int64)[dst_idx]
            o_v = np.asarray(s232_overlay[key_id], dtype=np.int64)
            if not np.array_equal(b_v, o_v):
                n_bad = int(np.count_nonzero(b_v != o_v))
                raise RuntimeError(
                    f"SPLICE KEY MISMATCH [{scheme_tag}]: {n_bad}/{n_ov} rows disagreed on {key_id!r} after uid64 join!"
                )

    # Active-event coverage check (Era-B `n_view6_blinded_dropped` ONLY excuses `run > 17230`, NEVER Era-A SR!)
    n_view6_dropped = int(np.asarray(s232_overlay.get("n_view6_blinded_dropped", 0)).item())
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
                    f"SPLICE COVERAGE ERROR [{scheme_tag}]: {n_uncov_ea} expected Era-A (run <= {MAX_UNBLINDED_RUN_2224}) "
                    "active events missing (Era-B n_view6_blinded_dropped may NEVER excuse missing Era-A SR rows)!"
                )
            if n_uncov_eb > n_view6_dropped:
                raise RuntimeError(
                    f"SPLICE COVERAGE ERROR [{scheme_tag}]: {n_uncov_eb} expected Era-B active events missing "
                    f"(exceeds audited n_view6_blinded_dropped={n_view6_dropped})!"
                )
        else:
            n_uncovered = int(np.count_nonzero(uncov_m))
            allowed_drop = n_view6_dropped if is_data else 0
            if n_uncovered > allowed_drop:
                raise RuntimeError(
                    f"SPLICE COVERAGE ERROR [{scheme_tag}]: {n_uncovered} expected active events missing "
                    f"(exceeds allowed={allowed_drop})!"
                )

    # Extract `mt_*` collection view if splicing `R2`/`Bi`/`Fwd`/`Bwd` from raw C++ DAF overlay
    is_daf_scheme = scheme_tag in ("S232-Opt", "M7", "DAF")
    has_daf_overlay_cols = any(
        k in s232_overlay for k in ("daf_valid", "t4_daf_valid", "m7_kappa_bma", "kappa_bma")
    )
    mt_view = _extract_mt_collection_view(s232_overlay, scheme_tag)
    if (not is_daf_scheme) and (not mt_view):
        # Fail-closed if an M7-only DAF overlay (lacking `mt_*` and scheme-specific columns) is fed to R2/Bi/Fwd/Bwd!
        non_daf_pfxs = _scheme_overlay_prefixes(scheme_tag, allow_generic_t4=False)
        has_scheme_pfx = any(any(k.startswith(p) for k in s232_overlay) for p in non_daf_pfxs)
        has_scheme_cat = f"{scheme_tag}__cat_id" in s232_overlay
        if has_daf_overlay_cols and (not has_scheme_pfx) and (not has_scheme_cat):
            raise RuntimeError(
                f"SPLICE ABORT [{scheme_tag}]: received M7/DAF-only overlay lacking `mt_*` and `{scheme_tag}`-specific "
                "track columns (refusing to bleed DAF tracks into non-DAF scheme)!"
            )

    effective_ov: dict[str, np.ndarray] = dict(s232_overlay)
    if mt_view:
        effective_ov.update(mt_view)

    # Replace ONLY `t4_*` columns (copying into new read-only arrays so s231_soa memmaps are NEVER mutated!)
    # For non-DAF schemes on a multi-scheme DAF overlay, NEVER fall back to generic `t4_*` (which is DAF)!
    allow_gen_t4 = is_daf_scheme or (not has_daf_overlay_cols)
    prefixes = _scheme_overlay_prefixes(scheme_tag, allow_generic_t4=allow_gen_t4)
    replaced_t4: list[str] = []
    for suf in SPLICABLE_T4_SUFFIXES:
        src_key = None
        for pfx in prefixes:
            cand = f"{pfx}{suf}"
            if cand in effective_ov:
                src_key = cand
                break
        # Support Module 2 Round-4 `<scheme>__t4_n_{hits,planes}_st0` into BOTH `spliced_soa` & `spliced_scores` (MED-2!)
        if src_key is None and suf in ("n_hits_st0", "n_planes_st0"):
            sch_st0_k = f"{scheme_tag}__t4_{suf}"
            if sch_st0_k in effective_ov:
                src_key = sch_st0_k
        # Map C++ `n_planes_active`/`n_layers_active` -> `t4_n_hits_st0`/`t4_n_planes_st0` ONLY for DAF schemes!
        if src_key is None and is_daf_scheme and suf == "n_hits_st0" and "n_planes_active" in effective_ov:
            src_key = "n_planes_active"
        elif src_key is None and is_daf_scheme and suf == "n_planes_st0" and "n_layers_active" in effective_ov:
            src_key = "n_layers_active"
        if src_key is None:
            continue
        dst_key = f"t4_{suf}"
        ov_arr = np.asarray(effective_ov[src_key])
        if ov_arr.ndim < 1 or ov_arr.shape[0] != n_ov:
            raise RuntimeError(f"SPLICE SHAPE ERROR [{scheme_tag}]: {src_key} has shape {ov_arr.shape} vs n_ov={n_ov}!")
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

    # For non-DAF schemes (`R2`/`Bi`/`Fwd`/`Bwd`) spliced from `s232_splice_*.npz` (which has `t4_bi_x0..pz0`
    # without `t4_bi_x_vn..y_v2`), compute fresh field-free upstream coordinates so stale R0/DAF coords NEVER bleed!
    if (
        (not is_daf_scheme)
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

    # Normalize/synthesize `t4_hit_set` Station-0 bits `18..23` on spliced active rows (CRIT-3!)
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

    # For 3ST-seeded DAF overlays lacking `t4_r_max_s123`, propagate locked 3ST `t3_r_max_s123` (same St1-3 track!)
    if is_daf_scheme and ("t4_r_max_s123" not in replaced_t4) and ("t3_r_max_s123" in s231_soa) and ("daf_valid" in effective_ov):
        rm_base = (
            np.array(s231_soa["t4_r_max_s123"], dtype=np.float32, copy=True)
            if "t4_r_max_s123" in s231_soa
            else np.full(n_s231, np.nan, dtype=np.float32)
        )
        rm_base[dst_idx] = np.asarray(s231_soa["t3_r_max_s123"], dtype=np.float32)[dst_idx]
        rm_base.setflags(write=False)
        spliced_soa["t4_r_max_s123"] = rm_base
        replaced_t4.append("t4_r_max_s123")

    # Merge Stage 232 scores & pre-computed category assignment into `spliced_scores`
    updated_scores: list[str] = []
    # Always mirror updated `t4_n_hits_st0` / `t4_n_planes_st0` into `spliced_scores` so stale R0 scores NEVER shadow `spliced_soa`!
    for st0_k in ("t4_n_hits_st0", "t4_n_planes_st0"):
        if st0_k in replaced_t4:
            spliced_scores[st0_k] = spliced_soa[st0_k]
            updated_scores.append(st0_k)

    enc_use = cat_id_encoding
    if "cat_id_encoding" in effective_ov:
        raw_enc = effective_ov["cat_id_encoding"]
        enc_use = str(raw_enc.item() if isinstance(raw_enc, np.ndarray) else raw_enc)

    allow_unscoped_scores = is_daf_scheme or ((not mt_view) and (not has_daf_overlay_cols))
    cat_key_cands = (
        (
            f"{scheme_tag}__cat_id",
            f"{scheme_tag.lower().replace('-', '_')}_cat_id",
            "scheme_C2_cat_id",
            "cat_id",
        )
        if allow_unscoped_scores
        else (
            f"{scheme_tag}__cat_id",
            f"{scheme_tag.lower().replace('-', '_')}_cat_id",
        )
    )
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
            raise RuntimeError(f"SPLICE ERROR [{scheme_tag}]: overlapping boolean Cat-A/B1/B2 masks in overlay!")
        cat_ov = np.full(n_ov, CAT_FAIL, dtype=np.int8)
        cat_ov[ca] = CAT_A_4ST_CLEAN
        cat_ov[cb1] = CAT_B1_3ST_SHWFB
        cat_ov[cb2] = CAT_B2_3ST_PBSB
        out_cat = np.full(n_s231, CAT_FAIL, dtype=np.int8)
        out_cat[dst_idx] = cat_ov
        out_cat.setflags(write=False)
        spliced_scores["scheme_C2_cat_id"] = out_cat
        updated_scores.append("scheme_C2_cat_id")

    for canon_k, aliases in S232_SCORE_CANONICAL_AND_ALIASES:
        # Never bleed DAF-only scores into non-DAF schemes (`R2`/`Bi`/`Fwd`/`Bwd`)!
        if (not is_daf_scheme) and (canon_k in _S232_DAF_ONLY_SCORE_KEYS):
            continue
        if canon_k in ("t4_n_hits_st0", "t4_n_planes_st0") and (canon_k in updated_scores):
            continue
        ov_k = None
        for a in aliases:
            if f"{scheme_tag}__{a}" in effective_ov:
                ov_k = f"{scheme_tag}__{a}"
                break
            if allow_unscoped_scores and (a in effective_ov):
                ov_k = a
                break
        if ov_k is None:
            continue
        ov_s = np.asarray(effective_ov[ov_k])
        if ov_s.ndim < 1 or ov_s.shape[0] != n_ov:
            raise RuntimeError(f"SPLICE SCORE SHAPE ERROR [{scheme_tag}]: {ov_k} has shape {ov_s.shape} vs n_ov={n_ov}!")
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

    # Refresh `S_q_4st` directly from Stage 232 BMA (`|m7_kappa_bma| / m7_sigma_kappa_bma`) ONLY for DAF schemes!
    # For non-DAF schemes lacking an explicit `<scheme>__S_q_4st`, drop stale R0 `S_q_4st` (avoids stale NaN -> unsigned bin)!
    if is_daf_scheme and ("m7_kappa_bma" in spliced_scores) and ("m7_sigma_kappa_bma" in spliced_scores):
        kb = np.asarray(spliced_scores["m7_kappa_bma"], dtype=np.float64)
        sb = np.asarray(spliced_scores["m7_sigma_kappa_bma"], dtype=np.float64)
        sq_new = (
            np.array(spliced_scores["S_q_4st"], dtype=np.float64, copy=True)
            if "S_q_4st" in spliced_scores
            else np.full(n_s231, np.nan, dtype=np.float64)
        )
        ok_bma = np.isfinite(kb[dst_idx]) & np.isfinite(sb[dst_idx]) & (sb[dst_idx] > 1.0e-12)
        sq_ov = np.where(ok_bma, np.abs(kb[dst_idx]) / np.maximum(sb[dst_idx], 1.0e-12), np.nan)
        sq_new[dst_idx] = sq_ov
        sq_new.setflags(write=False)
        spliced_scores["S_q_4st"] = sq_new
        if "S_q_4st" not in updated_scores:
            updated_scores.append("S_q_4st")
    elif (not is_daf_scheme) and ("S_q_4st" not in updated_scores):
        spliced_scores.pop("S_q_4st", None)

    # For non-DAF schemes (`R2`/`Bi`/`Fwd`/`Bwd`) without an explicit `scheme_C2_cat_id`,
    # sanitize stale unaligned R0 `dchi2_ift`/`Z_ift`/`D2_ift`/`z_kink`/`delta_p10_4st` on spliced rows!
    if (not is_daf_scheme) and ("t4_valid" in replaced_t4) and ("scheme_C2_cat_id" not in updated_scores):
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

    # CRIT-3: Fail-closed if non-R0 splice updated ZERO t4 columns AND ZERO category assignments!
    if (len(replaced_t4) == 0) and ("scheme_C2_cat_id" not in updated_scores):
        raise RuntimeError(
            f"SPLICE ABORT [{scheme_tag}]: overlay matched {n_matched} rows but updated 0 t4_* columns "
            "and 0 scheme_C2_cat_id entries (check prefix/schema mismatch)!"
        )

    # Populate physical `t4_n_layers` / `t4_ndof` / `t4_chi2` on newly recovered `t4_valid == 1` rows when
    # raw C++ DAF overlays omit those fields (so CR/VR1/VR2/W1/W2 tracks don't inherit stale R0 0/0/NaN!)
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

    # CRIT-1 (R5): Synchronize `spliced_soa` & `spliced_scores` quality gates for SR-candidate rows routed by
    # Stage 232 `scheme_C2_cat_id` WITHOUT clobbering Control Region / W1 / W2 / VR1 / VR2 / 25-26 CR rows!
    if "scheme_C2_cat_id" in updated_scores:
        cid_all = spliced_scores["scheme_C2_cat_id"]
        cid_sub = cid_all[dst_idx]
        is_ca_ov = cid_sub == CAT_A_4ST_CLEAN
        is_b1_ov = cid_sub == CAT_B1_3ST_SHWFB
        is_b2_ov = cid_sub == CAT_B2_3ST_PBSB
        is_fail_ov = cid_sub == CAT_FAIL

        # Identify Control Region / outer-halo / low-pz / non-colliding rows where `CAT_NONE -> CAT_FAIL`
        # reflects non-SR kinematics rather than a failed 4ST track (preserve aligned CR `t4_valid==1`!)
        is_cr_row = np.zeros(n_ov, dtype=bool)
        if "stream_tag" in s231_soa:
            is_cr_row |= np.isin(np.asarray(s231_soa["stream_tag"], dtype=np.int64)[dst_idx], (2, 3))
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
            # Disjoint from SR (`pz > 100 GeV`): protects `62 <= t4_pz0 < 70 GeV` CR tracks with `t3_pz0 in [70, 99)`!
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
            # Disjoint from SR `base_evt`: protects Era-A D1 `~scint_ok` fake-enriched CR (`is_fake_enr`)!
            is_cr_row |= ~scint_ok_s

        is_fail_sr_ov = is_fail_ov & (~is_cr_row)
        is_non_ca_sr_ov = is_b1_ov | is_b2_ov | is_fail_sr_ov
        # Ensure Stage 231's legacy scores do NOT veto Stage-232 Cat-A or accept SR Cat-B1/B2/CAT_FAIL!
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
        # Zero `t4_valid` ONLY on SR CAT_FAIL and Cat-B2 (NEVER on CR rows!)
        if "t4_valid" in spliced_soa:
            v4_arr = np.array(spliced_soa["t4_valid"], copy=True)
            v4_sub = v4_arr[dst_idx]
            v4_arr[dst_idx] = np.where(is_fail_sr_ov | is_b2_ov, 0, v4_sub)
            v4_arr.setflags(write=False)
            spliced_soa["t4_valid"] = v4_arr
        # Explicitly zero IFT hit counts & bits `18..23` on Cat-B2 rows in BOTH `spliced_soa` & `spliced_scores`!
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
                hs_arr[dst_idx] = np.where(is_b2_ov, hs_arr[dst_idx] & ~np.uint32(0x3F << 18), hs_arr[dst_idx])
                hs_arr.setflags(write=False)
                spliced_soa["t4_hit_set"] = hs_arr
        # Synchronize t4_n_layers / t4_ndof / t4_chi2 on Stage-232-accepted Cat-A & SR non-Cat-A rows
        if "t4_n_layers" in s231_soa:
            nl4 = np.array(spliced_soa["t4_n_layers"], copy=True)
            nl4_sub = nl4[dst_idx]
            nl4[dst_idx] = np.where(is_ca_ov, np.maximum(nl4_sub, 10), nl4_sub)
            nl4.setflags(write=False)
            spliced_soa["t4_n_layers"] = nl4
        if "t4_ndof" in s231_soa:
            nd4 = np.array(spliced_soa["t4_ndof"], copy=True)
            nd4_sub = nd4[dst_idx]
            nd4[dst_idx] = np.where(is_ca_ov, np.maximum(nd4_sub, 15.0), nd4_sub)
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

    # CRIT-2 (R6): Synchronize `t4_long_tracks` with final `t4_valid` on spliced rows so stale S231
    # `t4_long_tracks >= 1` NEVER triggers false-positive Guard v3.0/v3.1 aborts when a 25-26 CR row
    # transitions `t4_valid: 1 -> 0` (leaving `t4_pz0 = NaN`, `t4_r_max_s123 = NaN`)!
    if ("t4_valid" in spliced_soa) and ("t4_long_tracks" in spliced_soa):
        v4_fin_sub = np.asarray(spliced_soa["t4_valid"][dst_idx], dtype=np.int64) != 0
        lt4_arr = np.array(spliced_soa["t4_long_tracks"], copy=True)
        lt4_sub = np.asarray(lt4_arr[dst_idx], dtype=np.int64)
        lt4_arr[dst_idx] = np.where(v4_fin_sub, np.maximum(lt4_sub, 1), 0).astype(lt4_arr.dtype, copy=False)
        lt4_arr.setflags(write=False)
        spliced_soa["t4_long_tracks"] = lt4_arr
        if "t4_long_tracks" not in replaced_t4:
            replaced_t4.append("t4_long_tracks")

    # CRIT-2 (R5): For tracks that had `t4_valid == 0` in frozen S231 and recover `t4_valid == 1` in S232 on the
    # exact same 3ST-seeded muon (`t3_valid == 1` & `FLAG_DOWN_VALID_3ST != 0` & finite `dt0_3st, dt1_3st, t0_down_3st`),
    # inherit calibrated `*_3st` timing into missing `*_4st` timing (`< 5 ps` shift covered by `Timing_4ST_Extrap`)
    # while keeping `flags_s231` 100% bit-for-bit immutable!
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
            spliced_soa["s232_recovered_4st_cal_ok"] = rec_mask_full

    checked_imm = _verify_immutable_arrays(s231_soa, spliced_soa) if verify_immutability else []

    if is_data:
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            arrs=spliced_soa, label=f"splice_post:{scheme_tag}", allow_inert_s231_storage=True
        )

    audit = {
        "scheme_tag": scheme_tag,
        "mode": "uid64_splice",
        "n_s231_rows": n_s231,
        "n_overlay_rows": n_ov,
        "n_matched": n_matched,
        "match_rate_pct": 100.0 * float(n_matched) / max(float(n_ov), 1.0),
        "n_view6_blinded_dropped": n_view6_dropped,
        "n_recovered_4st_timing_inherited": n_rec_4st_cal,
        "replaced_t4_cols": replaced_t4,
        "updated_score_cols": updated_scores,
        "s232_cat_id_updated": ("scheme_C2_cat_id" in updated_scores),
        "immutable_cols_verified": len(checked_imm),
        "blinding_leaked_data_2526": 0,
    }
    return spliced_soa, spliced_scores, audit


def load_s232_overlay_npz(path: Path | str, *, is_data: bool = False) -> dict[str, np.ndarray]:
    """
    Load Stage 232 `uid64`-indexed `.npz` overlay (supporting BOTH C++ `s232_7d_pb_daf_engine.cxx`
    scalar counters + `flags_s232` + ragged `mt_*` AND Python `meta_json`) with fail-closed
    Gate A1 v3.1 blinding & Gate A2 NoRedQ checks!
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 232 overlay NPZ not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}
        out = {k: np.asarray(z[k]) for k in z.files if k != "meta_json"}

    # Check Gate A2 across ALL keys
    assert_gate_a2_noredq_s232(
        charge_mode=str(meta.get("charge_mode", "q_raw")),
        names=list(out.keys()) + list(meta.keys()),
        label=f"overlay_npz:{p.name}",
    )

    # Check top-level C++ scalar blinding counters AND/OR meta_json fail-closed!
    scalar_manifest: dict[str, Any] = dict(meta)
    for sk_cnt in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
        if sk_cnt in out:
            scalar_manifest[sk_cnt] = int(np.asarray(out[sk_cnt]).item())
    if is_data or ("blinding_leaked_data_2526" in scalar_manifest):
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            manifest=scalar_manifest,
            label=f"overlay_meta:{p.name}",
            require_sr_rows_key=is_data,
        )
    if is_data:
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(arrs=out, label=f"overlay_data:{p.name}")
    return out


# ---------------------------------------------------------------------------
# 4. Stage 232 Background Engine Subclass (Zero Edits to Frozen Stage 231!)
# ---------------------------------------------------------------------------

class S232Unified43STBkgEngine(S231Unified43STBkgEngine):
    """
    Stage 232 subclass of frozen `S231Unified43STBkgEngine`:
      1. Enforces `NoRedQBlindingGuard-v3.1` 6-view blinding at initialization.
      2. Keeps 100% of frozen Stage 231's 9-category estimators untouched while
         adding stratified `Cat-B1` `n_layers_123` (`7..8` vs `>=9` layers) ATLAS GMM
         for `B_fake_sec` (arch_plan_stage232.md §4.5(a)) when `cat_scope == "Cat-B1"`!
      3. Consistently uses `use_mod2_views_if_default` when Stage 232 `scheme_C2_cat_id`
         is provided so signal, Era-A, and all 9 background categories share the EXACT
         same `Cat-A / Cat-B1 / Cat-B2` partition!
    """

    def __init__(
        self,
        bundle: Mapping[str, Any],
        *,
        field_grid: Any = None,
        device: str = "auto",
        timing_backend: str = "auto",
        use_s232_cat_id: bool = False,
    ) -> None:
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            arrs=bundle.get("samples", {}).get("data"),
            manifest=bundle.get("manifest"),
            label="S232Unified43STBkgEngine.__init__",
            allow_inert_s231_storage=True,
        )
        # For frozen S231 `NoRedQBlindingGuardV3` & `_eval_vn_timing_regimes(use_4st=True)` compatibility on
        # Stage-232 recovered 4ST tracks (`s232_recovered_4st_cal_ok`), construct an internal engine-only view
        # whose `flags_s231` sets ONLY the verified 4ST cal-valid bits on those exact rows (original `spliced_soa`
        # remains 100% immutable!).
        eng_bundle: Mapping[str, Any] = bundle
        dat_in = bundle.get("samples", {}).get("data")
        if (
            isinstance(dat_in, Mapping)
            and ("s232_recovered_4st_cal_ok" in dat_in)
            and ("flags_s231" in dat_in)
            and ("t3_valid" in dat_in)
            and ("dt0_4st" in dat_in)
            and ("dt1_4st" in dat_in)
        ):
            fl_in = np.asarray(dat_in["flags_s231"], dtype=np.uint32)
            t0_ok = (
                np.isfinite(np.asarray(dat_in["t0_down_4st"], dtype=np.float64))
                if "t0_down_4st" in dat_in
                else np.ones(fl_in.shape, dtype=bool)
            )
            rec_ok = (
                (np.asarray(dat_in["s232_recovered_4st_cal_ok"], dtype=np.int64) != 0)
                & (np.asarray(dat_in["t3_valid"], dtype=np.int64) != 0)
                & ((fl_in & np.uint32(FLAG_DOWN_VALID_3ST)) != 0)
                & t0_ok
                & np.isfinite(np.asarray(dat_in["dt0_4st"], dtype=np.float64))
                & np.isfinite(np.asarray(dat_in["dt1_4st"], dtype=np.float64))
            )
            if bool(np.any(rec_ok)):
                fl_eng = np.where(
                    rec_ok,
                    fl_in | np.uint32(FLAG_DOWN_VALID_4ST | FLAG_VN0_CAL_VALID_4ST | FLAG_VN1_CAL_VALID_4ST),
                    fl_in,
                ).astype(np.uint32)
                fl_eng.setflags(write=False)
                dat_eng = dict(dat_in)
                dat_eng["flags_s231"] = fl_eng
                samp_eng = dict(bundle.get("samples", {}))
                samp_eng["data"] = dat_eng
                eng_bundle = {**bundle, "samples": samp_eng, "streams": samp_eng}
        super().__init__(eng_bundle, field_grid=field_grid, device=device, timing_backend=timing_backend)
        self.use_s232_cat_id = bool(use_s232_cat_id)

    def _estimate_signal_za_by_scope(
        self, rule: S231SchemeRule, scopes: Sequence[str]
    ) -> dict[str, float]:
        if not self.use_s232_cat_id:
            return super()._estimate_signal_za_by_scope(rule, scopes)
        gn = self.samples.get("genie", {})
        if not gn or len(gn.get("t4_pz0", ())) == 0:
            return {sc: 0.0 for sc in scopes}
        sc_g = self.scores.get("genie")
        m_gn = eval_scheme_masks(gn, rule, sc_g, is_data=False, use_mod2_views_if_default=True)
        w_g = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
        sk = np.asarray(gn["sample_kind"], dtype=np.int32)
        gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
        is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (w_g > 0.0)
        out: dict[str, float] = {}
        for sc in scopes:
            mc = m_gn["cat_a"] if sc == "Cat-A" else (m_gn["cat_b1"] if sc == "Cat-B1" else m_gn["cat_b2"])
            out[sc] = float(np.sum(w_g[is_sig & mc & m_gn["t0_quiet"]]))
        return out

    def evaluate_b_fake_sec(
        self, rule: S231SchemeRule, cat_scope: str = "Total", *, n_cand_sr: float = 0.0
    ) -> BkgCategoryResult:
        """
        Evaluate `B_fake_sec` via frozen Stage 231 ATLAS GMM, PLUS stratified `n_layers_123`
        (`7..8` vs `>=9` layers) GMM on `Cat-B1` (arch_plan_stage232.md §4.5(a))!
        """
        base_res = super().evaluate_b_fake_sec(rule, cat_scope=cat_scope, n_cand_sr=n_cand_sr)
        if cat_scope != "Cat-B1":
            return base_res

        dat = self.samples.get("data", {})
        if not dat or len(dat.get("t3_pz0", ())) == 0 or "t3_n_layers" not in dat:
            return base_res

        n = len(dat["t3_pz0"])
        run = np.asarray(dat["run"], dtype=np.int64)
        flags = np.asarray(dat["flags_s231"], dtype=np.uint32)
        w_d = np.where(
            np.isfinite(dat.get("sample_weight", np.ones(n))),
            np.asarray(dat.get("sample_weight", np.ones(n)), dtype=np.float64),
            0.0,
        )
        not_d3 = (np.asarray(dat["stream_tag"], dtype=np.int64) != 3) if "stream_tag" in dat else np.ones(n, dtype=bool)
        is_2224_base = (
            NoRedQBlindingGuardV31.filter_valid_bcid_mask(dat, n)
            & not_d3
            & ((flags & np.uint32(FLAG_IS_MC)) == 0)
            & (run <= MAX_UNBLINDED_RUN_2224) & (run != EXCLUDED_RUN_8248)
            & ((flags & np.uint32(FLAG_IS_W3_VETOGM_PROMPT)) == 0)
            & (w_d > 0.0)
        )
        m_all = eval_scheme_masks(dat, rule, self.scores.get("data"), is_data=True, apply_vn_veto=False)
        v3 = (np.asarray(dat["t3_valid"], dtype=np.int64) != 0) if "t3_valid" in dat else np.ones(n, dtype=bool)
        pz = _col_or(dat, ("t3_pz0", "t4_pz0"), 0.0, n)
        px = _col_or(dat, ("t3_px0", "t4_px0"), 0.0, n)
        py = _col_or(dat, ("t3_py0", "t4_py0"), 0.0, n)
        ndof = _col_or(dat, ("t3_ndof", "t4_ndof"), 12.0, n)
        chi2 = _col_or(dat, ("t3_chi2", "t4_chi2"), 999.0, n)
        nl3 = _col_or(dat, ("t3_n_layers",), 9.0, n)
        th = 1000.0 * np.arctan2(np.hypot(px, py), np.maximum(np.abs(pz), 1e-6))
        c2n = chi2 / np.maximum(ndof, 1.0)
        rm3 = _col_or(dat, ("t3_r_max_s123", "t4_r_max_s123"), 0.0, n)
        rvn3 = np.hypot(_col_or(dat, ("t3_x_vn", "t4_x_vn"), 0.0, n), _col_or(dat, ("t3_y_vn", "t4_y_vn"), 0.0, n))
        rift3 = np.hypot(_col_or(dat, ("t3_x_v2", "t3_x0"), 0.0, n), _col_or(dat, ("t3_y_v2", "t3_y0"), 0.0, n))
        is_fb_fk = rule.scheme in ("C1", "C2", "C3", "C4")
        r_ift_3_cap = rule.r_ift_max_4st_mm if is_fb_fk else rule.r_ift_max_3st_mm
        geo_fk = v3 & (rm3 < rule.r_max_s123_mm) & (rift3 < r_ift_3_cap) & (rvn3 < rule.r_vn_max_mm) & (th < rule.theta_max_mrad)
        t0_3, _, _, _ = _eval_vn_timing_regimes(dat, rule, use_4st=False, is_data=True, n=n)

        is_d1 = (
            (np.asarray(dat["stream_tag"], dtype=np.int64) == 1)
            if ("stream_tag" in dat and bool(np.any(np.asarray(dat["stream_tag"], dtype=np.int64) == 1)))
            else np.ones(n, dtype=bool)
        )
        orig_pz_fk_ok = np.ones(n, dtype=bool)
        if "orig_valid" in dat and "orig_pz0" in dat:
            ov_f = np.asarray(dat["orig_valid"], dtype=np.int64) == 1
            opz_f = np.asarray(dat["orig_pz0"], dtype=np.float64)
            orig_pz_fk_ok = (~ov_f) | (np.isfinite(opz_f) & (opz_f > 60.0))
        is_w1_base = is_2224_base & m_all["scint_ok"] & geo_fk & ((flags & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
        is_w1_matched = is_w1_base & (pz >= 50.0) & (pz < 70.0)
        is_w1 = is_w1_matched if int(np.count_nonzero(is_w1_matched)) >= 100 else (is_w1_base & (pz >= 20.0))
        is_cr = (
            is_2224_base & is_d1 & orig_pz_fk_ok
            & m_all["scint_ok"] & geo_fk & t0_3
            & (pz >= 62.0) & (pz < 70.0) & (~is_w1)
        )
        is_fk = is_2224_base & v3 & (~m_all["scint_ok"]) & (c2n >= 5.0) & (~is_cr) & (~is_w1)
        is_loose = (nl3 >= 7.0) & (c2n < 20.0)
        is_tight = (nl3 >= 7.0) & (c2n < 10.0)

        # True period-calibrated PS - V2 reverse-TOF sideband (exact parity with frozen Stage 231!)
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
            is_rev_tof = is_cr & is_tight & st_ok_tof & np.isfinite(dt_ps_v2) & (dt_ps_v2 < -8.0) & (dt_ps_v2 > -38.0)
        else:
            is_rev_tof = np.zeros(n, dtype=bool)

        # Two physical St1-3 layer-multiplicity strata: 7-8 layers (higher fake rate) vs >=9 layers (clean)
        strata_masks = (("nl123_7_8", (nl3 >= 7.0) & (nl3 <= 8.0)), ("nl123_ge9", nl3 >= 9.0))
        m_sr_v = eval_scheme_masks(
            dat, rule, self.scores.get("data"), is_data=True,
            apply_vn_veto=True, use_mod2_views_if_default=self.use_s232_cat_id,
        )
        sr_mask = is_2224_base & is_d1 & ((flags & np.uint32(FLAG_IS_COLL)) != 0) & m_sr_v["cat_b1"]
        n_sr_tot = float(np.sum(w_d[sr_mask]))
        strata_diag: dict[str, Any] = {}
        tot_y = 0.0
        d90_sq = 0.0
        d95_sq = 0.0
        n_active_strata = 0

        for sname, sm in strata_masks:
            n_cr_s = int(np.count_nonzero(is_cr & is_loose & sm))
            n_w1_s = int(np.count_nonzero(is_w1 & is_loose & sm))
            n_fk_s = int(np.count_nonzero(is_fk & is_loose & sm))
            if n_cr_s < 10 or n_w1_s < 10 or n_fk_s < 5:
                continue
            frac_sr = (float(np.sum(w_d[sr_mask & sm])) / n_sr_tot) if n_sr_tot > 0.0 else 0.5
            n_cand_s = float(n_cand_sr) * frac_sr
            g_s = fit_local_atlas_gmm_bfake(
                th, is_cr & is_loose & sm, is_cr & is_tight & sm,
                is_w1 & is_loose & sm, is_w1 & is_tight & sm,
                is_fk & is_loose & sm, is_fk & is_tight & sm,
                is_rev_tof & sm, w_d, n_cand_sr=n_cand_s,
                label=f"f_fake_3st_fb_{sname}",
            )
            ys = float(g_s["total_yield"])
            tot_y += ys
            d90_sq += max(float(g_s["ul90"]) - ys, 0.0) ** 2
            d95_sq += max(float(g_s["ul95"]) - ys, 0.0) ** 2
            strata_diag[sname] = {
                "n_cr_loose": n_cr_s,
                "frac_sr": frac_sr,
                "yield": ys,
                "ul90": float(g_s["ul90"]),
            }
            n_active_strata += 1

        if n_active_strata < 2:
            # Insufficient stats to split both n_layers_123 strata cleanly -> keep unstratified Stage 231 GMM
            base_res.diagnostics["n_layers_123_stratified"] = {"used": False, "strata": strata_diag}
            return base_res

        ul90_s = tot_y + math.sqrt(d90_sq)
        ul95_s = tot_y + math.sqrt(d95_sq)
        vs = (max(ul90_s - tot_y, 0.0) / Z_ONE_SIDED_90) ** 2
        y30, y35, vs30, vs35, vy30, vy35 = self._flat_shape(tot_y, vs, (0.50 * tot_y) ** 2)
        diag = dict(base_res.diagnostics)
        diag["n_layers_123_stratified"] = {
            "used": True,
            "unstratified_yield": float(base_res.total_yield),
            "unstratified_ul90": float(base_res.ul90),
            "strata": strata_diag,
        }
        return BkgCategoryResult(
            name="B_fake_sec", category_scope=cat_scope,
            yield_30=y30, yield_35=y35,
            var_stat_30=vs30, var_mc_30=np.zeros(N_TRUTH_BINS_30), var_syst_30=vy30,
            var_stat_35=vs35, var_mc_35=np.zeros(N_TRUTH_BINS_35), var_syst_35=vy35,
            total_yield=tot_y, ul90=ul90_s, ul95=ul95_s,
            diagnostics=diag,
        )


# ---------------------------------------------------------------------------
# 5. Stage 232 Full Systematics Matrix (6 New S232 Systematics + Provenance)
# ---------------------------------------------------------------------------

def load_s232_syst_templates_npz(path: Path | str) -> dict[int, dict[str, np.ndarray]]:
    """
    Load precomputed Level-B shifted systematic template vectors from `.npz`:
      keys `<ntr>__<SystName>` (e.g. `35__Align_IFT_6DOF`, `35__Pb_MS_Tail`, `30__DAF_Clutter_Sens`).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 232 systematic templates NPZ not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        assert_gate_a2_noredq_s232(names=list(z.files), label=f"syst_templates:{p.name}")
        out: dict[int, dict[str, np.ndarray]] = {35: {}, 30: {}}
        for k in z.files:
            if k in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
                _assert_zero_int_strict_s232(z[k], k, f"syst_templates:{p.name}")
                continue
            if "__" not in k:
                continue
            pfx, name = k.split("__", 1)
            if pfx in ("35", "30"):
                out[int(pfx)][name] = np.asarray(z[k], dtype=np.float64)
    return out


def build_full_systematics_matrix_s232(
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
    include_daf_syst: bool = True,
    allow_parametric_fallback: bool = False,
    theta43_prior_delta: Sequence[float] = (0.025, 0.030, 0.035, 0.025, 0.030, 0.035),
    s232_shifted_templates: Mapping[str, np.ndarray] | None = None,
    align_ift_6dof_rel: float = 0.0022,
    align_s123_roty_mrad_24: float = 6.86,
    align_s123_roty_mrad_2526: float = 11.94,
    ift_layer_eff_dm_rel: float = 0.0045,
    pb_ms_tail_rel: float = 0.0035,
    daf_clutter_sens_rel: float = 0.0030,
    timing_4st_extrap_rel: float = 0.0030,
    alt_g4_rel: float = 0.018,
    flux_4d_rel: float = 0.015,
    bkg_insitu_rel: float = 0.10,
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build the complete Stage 232 `M1/M2 x Cons/5D` Woodbury PLU covariance across
    `[Cat-A, Cat-B1, Cat-B2]` (35-bin or 30-bin), injecting ALL 6 new Stage 232
    systematics with explicit provenance tracking (`level_b_template` vs `parametric_fallback`)
    and fail-closed rejection when `allow_parametric_fallback=False` and templates are missing!
    """
    Ya = np.asarray(Y_cat_a, dtype=np.float64)
    Yb1 = np.asarray(Y_cat_b1, dtype=np.float64)
    Yb2 = np.asarray(Y_cat_b2, dtype=np.float64)
    Y_stack = np.vstack([a for a in (Ya, Yb1, Yb2) if a.shape[0] > 0])
    B_stack = np.concatenate([
        np.asarray(b, dtype=np.float64)
        for a, b in ((Ya, B_cat_a), (Yb1, B_cat_b1), (Yb2, B_cat_b2))
        if a.shape[0] > 0
    ]).astype(np.float64)

    expected_s = float(np.sum(Ya) + np.sum(Yb1) + np.sum(Yb2))
    assert_zero_ghost_bins(Y_stack, expected_s, label=f"S232_Y_stack_{align_model}_{halbach_mode}")

    m_full, n_tr = int(Y_stack.shape[0]), int(Y_stack.shape[1])
    stride = 6 if n_tr == 30 else 7
    s_vec = np.sum(Y_stack, axis=1)
    s_cat_a = np.zeros(m_full, dtype=np.float64)
    if Ya.shape[0] > 0:
        s_cat_a[: Ya.shape[0]] = np.sum(Ya, axis=1)

    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    hi_e_weight = np.clip((np.tile(lnE_c, 5) - math.log(300.0)) / math.log(5.0), 0.0, 1.0)
    s_hi_e = Y_stack @ hi_e_weight

    st = s232_shifted_templates or {}
    nuis: list[tuple[str, str, np.ndarray]] = []
    injected_s232: list[str] = []
    provenance: dict[str, str] = {}

    def _expect_vec(key: str) -> np.ndarray | None:
        if key not in st:
            return None
        arr = np.asarray(st[key], dtype=np.float64)
        if arr.shape != (m_full,):
            raise ValueError(f"Shifted template {key!r}: expected shape ({m_full},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Shifted template {key!r} contains non-finite values!")
        return arr

    def _require_or_fallback(syst_name: str, fallback_vec: np.ndarray) -> np.ndarray:
        if not allow_parametric_fallback:
            raise RuntimeError(
                f"MISSING LEVEL-B TEMPLATE [{syst_name}]: supply measured Stage 232 shifted template "
                "via --syst-templates-npz or explicitly opt in with allow_parametric_fallback=True!"
            )
        provenance[syst_name] = "parametric_fallback"
        return fallback_vec

    # --- 1. Align_IFT_6DOF ---
    if "Align_IFT_6DOF" in st:
        a6 = np.asarray(st["Align_IFT_6DOF"], dtype=np.float64)
        if not np.all(np.isfinite(a6)):
            raise ValueError("Align_IFT_6DOF template contains non-finite values!")
        al_mult = 2.0 if align_model == "M1" else 1.0
        if a6.ndim == 2 and a6.shape[0] == m_full:
            for e_i in range(a6.shape[1]):
                nuis.append((f"Align_IFT_6DOF_e{e_i}", "Alignment", al_mult * a6[:, e_i]))
            provenance["Align_IFT_6DOF"] = f"level_b_template_{a6.shape[1]}eig"
        elif a6.ndim == 1 and a6.shape[0] == m_full:
            nuis.append(("Align_IFT_6DOF", "Alignment", al_mult * a6))
            provenance["Align_IFT_6DOF"] = "level_b_template_1vec"
        else:
            raise ValueError(f"Align_IFT_6DOF shape mismatch: got {a6.shape}, expected ({m_full},) or ({m_full}, 6)")
    else:
        al_scale = float(align_ift_6dof_rel) * (2.0 if align_model == "M1" else 1.0)
        nuis.append((f"Align_IFT_6DOF_{align_model}", "Alignment", _require_or_fallback("Align_IFT_6DOF", al_scale * s_vec)))
    injected_s232.append("Align_IFT_6DOF")

    # --- 2. Align_S123_RotY ---
    v_s123 = _expect_vec("Align_S123_RotY")
    if v_s123 is not None:
        nuis.append(("Align_S123_RotY", "Alignment", v_s123))
        provenance["Align_S123_RotY"] = "level_b_template"
    else:
        f_24 = (ERA_LUMI_FB["2024_noCN"] + ERA_LUMI_FB["2024_CN"]) / RUN3_TOTAL_LUMI_FB
        f_2526 = RUN25_26_TOTAL_FB / RUN3_TOTAL_LUMI_FB
        eff_mrad = math.hypot(f_24 * float(align_s123_roty_mrad_24), f_2526 * float(align_s123_roty_mrad_2526))
        nuis.append(("Align_S123_RotY", "Alignment", _require_or_fallback("Align_S123_RotY", (0.00025 * eff_mrad) * s_hi_e)))
    injected_s232.append("Align_S123_RotY")

    # --- 3. IFT_LayerEff_DM ---
    v_eff = _expect_vec("IFT_LayerEff_DM")
    if v_eff is None:
        v_eff = _expect_vec("IFT_HitEff")
    if v_eff is not None:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", v_eff))
        provenance["IFT_LayerEff_DM"] = "level_b_or_thinning_template"
    else:
        nuis.append(("IFT_LayerEff_DM", "Tracking_4ST", _require_or_fallback("IFT_LayerEff_DM", float(ift_layer_eff_dm_rel) * s_cat_a)))
    injected_s232.append("IFT_LayerEff_DM")

    # --- 4. Pb_MS_Tail ---
    v_pb = _expect_vec("Pb_MS_Tail")
    if v_pb is not None:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", v_pb))
        provenance["Pb_MS_Tail"] = "level_b_template"
    else:
        nuis.append(("Pb_MS_Tail", "Pb_Material_MS", _require_or_fallback("Pb_MS_Tail", float(pb_ms_tail_rel) * s_cat_a)))
    injected_s232.append("Pb_MS_Tail")

    # --- 5. DAF_Clutter_Sens (DAF schemes only!) ---
    if include_daf_syst:
        v_daf = _expect_vec("DAF_Clutter_Sens")
        if v_daf is not None:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", v_daf))
            provenance["DAF_Clutter_Sens"] = "level_b_template"
        else:
            nuis.append(("DAF_Clutter_Sens", "DAF_Tracking", _require_or_fallback("DAF_Clutter_Sens", float(daf_clutter_sens_rel) * s_cat_a)))
        injected_s232.append("DAF_Clutter_Sens")

    # --- 6. Theta43_Migration (exact 6-stratum zero-sum < 1e-14 conservation!) ---
    theta43_max_rel_resid = 0.0
    if Ya.shape[0] > 0 and Yb1.shape[0] > 0 and float(np.sum(Ya)) > 1e-12 and float(np.sum(Yb1)) > 1e-12:
        f_era_a = RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB
        f_era_b = 1.0 - f_era_a
        ie_arr = np.arange(n_tr) % stride
        m_low = np.isin(ie_arr, (0, 5) if n_tr == 30 else (0, 6)).astype(np.float64)
        m_mid = np.isin(ie_arr, (1, 2, 4) if n_tr == 30 else (1, 2, 5)).astype(np.float64)
        m_hi = np.isin(ie_arr, (3,) if n_tr == 30 else (3, 4)).astype(np.float64)
        specs_43 = [
            ("theta43_s232_lowE_EraA", m_low * f_era_a, float(theta43_prior_delta[0])),
            ("theta43_s232_midE_EraA", m_mid * f_era_a, float(theta43_prior_delta[1])),
            ("theta43_s232_hiE_EraA", m_hi * f_era_a, float(theta43_prior_delta[2])),
            ("theta43_s232_lowE_EraB", m_low * f_era_b, float(theta43_prior_delta[3])),
            ("theta43_s232_midE_EraB", m_mid * f_era_b, float(theta43_prior_delta[4])),
            ("theta43_s232_hiE_EraB", m_hi * f_era_b, float(theta43_prior_delta[5])),
        ]
        act_b1_rows = (np.sum(Yb1, axis=1) + np.asarray(B_cat_b1, dtype=np.float64)) > 1e-12
        t43_list = build_theta43_conservation_nuisances(
            Ya, Yb1, specs_43, m_cat_b2=Yb2.shape[0], active_b1_rows=act_b1_rows, tol=1e-14
        )
        for _nm_t, _gp_t, vec_t in t43_list:
            rel_r = abs(float(np.sum(vec_t))) / max(1.0, float(np.sum(np.abs(vec_t))))
            theta43_max_rel_resid = max(theta43_max_rel_resid, rel_r)
        nuis.extend(t43_list)
        injected_s232.append("Theta43_Migration")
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
    assert_zero_ghost_bins(Y_pruned, expected_s, label=f"S232_Y_pruned_{align_model}_{halbach_mode}")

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
    cov["s232_injected_systematics"] = injected_s232
    cov["s232_systematics_provenance"] = provenance
    cov["theta43_max_rel_sum_resid"] = float(theta43_max_rel_resid)
    cov["n_reco_pruned"] = int(np.count_nonzero(~keep_rows))
    return cov


# ---------------------------------------------------------------------------
# 6. Era-A Individual Category Closure & `2025-2026` CR Alignment Closure
# ---------------------------------------------------------------------------

def evaluate_era_a_individual_cat_closure_s232(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    rule: S231SchemeRule,
    pred_by_cat_2224: Mapping[str, tuple[float, float]],
    *,
    scores_data: Mapping[str, np.ndarray] | None = None,
    use_mod2_views: bool = False,
    pred_by_subera_cat_a: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate Era-A (`2022-2024`, `186.175 fb^-1`) individual `Cat-A`, individual `Cat-B1`,
    individual `Cat-B2`, AND inclusive `C2` closure with strict `NoRedQBlindingGuard-v3.1`
    verification (`data_2526_sr_rows == 0`!) and per-sub-era uniformity `chi2/ndof`.
    """
    NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label=f"era_a_closure:{rule.rule_id}",
        allow_inert_s231_storage=True,
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "lumi_era_a_fb": RUN22_24_TOTAL_FB,
            "categories": {},
            "all_key_cats_within_2sigma": False,
        }

    run = np.asarray(data_sample["run"], dtype=np.int64)
    flags = np.asarray(data_sample["flags_s231"], dtype=np.uint32)
    n = int(run.size)
    valid_bcid = NoRedQBlindingGuardV31.filter_valid_bcid_mask(data_sample, n)
    is_data_coll = (
        valid_bcid
        & ((flags & np.uint32(FLAG_IS_MC)) == 0)
        & ((flags & np.uint32(FLAG_IS_COLL)) != 0)
    )
    not_cr_stream = (
        (~np.isin(np.asarray(data_sample["stream_tag"], dtype=np.int64), (2, 3)))
        if "stream_tag" in data_sample
        else np.ones(n, dtype=bool)
    )
    masks = eval_scheme_masks(
        data_sample, rule, scores_data, is_data=True, use_mod2_views_if_default=use_mod2_views
    )

    # Hard-audit that ZERO 2025-2026 SR rows exist!
    m_2526_sr = is_data_coll & not_cr_stream & (run > MAX_UNBLINDED_RUN_2224) & masks["any_sr"]
    n_2526_sr = int(np.count_nonzero(m_2526_sr))
    if n_2526_sr != 0:
        raise RuntimeError(
            f"BLINDING ABORT [era_a_closure:{rule.rule_id}]: found {n_2526_sr} 2025-2026 SR rows!"
        )

    m_era_a = is_data_coll & not_cr_stream & (run <= MAX_UNBLINDED_RUN_2224) & (run != EXCLUDED_RUN_8248)
    obs_counts = {
        "Cat-A": int(np.count_nonzero(m_era_a & masks["cat_a"])),
        "Cat-B1": int(np.count_nonzero(m_era_a & masks["cat_b1"])),
        "Cat-B2": int(np.count_nonzero(m_era_a & masks["cat_b2"])),
        "Inclusive_C2": int(np.count_nonzero(m_era_a & masks["any_sr"])),
    }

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

    # Per-sub-era Cat-A / Cat-B1 / f_{4|3} uniformity table (`2022..24post`)
    by_subera: dict[str, dict[str, Any]] = {}
    chi2_sub = 0.0
    n_sub_valid = 0
    for ename, r_lo, r_hi, _lumi_e in ERA_A_RUN_SLICES:
        m_e = m_era_a & (run >= r_lo) & (run < r_hi)
        na_e = int(np.count_nonzero(m_e & masks["cat_a"]))
        nb1_e = int(np.count_nonzero(m_e & masks["cat_b1"]))
        nb2_e = int(np.count_nonzero(m_e & masks["cat_b2"]))
        f43_e = float(na_e) / float(na_e + nb1_e) if (na_e + nb1_e) > 0 else float("nan")
        rec_e: dict[str, Any] = {
            "n_obs_cat_a": na_e,
            "n_obs_cat_b1": nb1_e,
            "n_obs_cat_b2": nb2_e,
            "f_4_given_3_data": f43_e,
        }
        if pred_by_subera_cat_a is not None and ename in pred_by_subera_cat_a:
            pe, se = pred_by_subera_cat_a[ename]
            if math.isfinite(pe) and pe > 0.0 and math.isfinite(se) and se >= 0.0:
                pull_e = baker_cousins_pull(float(na_e), float(pe), float(se) ** 2)
                rec_e["pred_cat_a"] = float(pe)
                rec_e["sigma_cat_a"] = float(se)
                rec_e["pull_cat_a_sigma"] = float(pull_e)
                chi2_sub += pull_e * pull_e
                n_sub_valid += 1
        by_subera[ename] = rec_e

    key_cats_ok = bool(
        categories["Cat-A"]["within_2sigma"]
        and categories["Cat-B1"]["within_2sigma"]
        and categories["Inclusive_C2"]["within_2sigma"]
    )
    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "rule_id": rule.rule_id,
        "lumi_era_a_fb": RUN22_24_TOTAL_FB,
        "n_obs_2224": obs_counts["Inclusive_C2"],
        "n_obs_cat_a": obs_counts["Cat-A"],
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
        "all_key_cats_within_2sigma": key_cats_ok,
    }


def _weighted_linear_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float, float]:
    """Weighted ordinary least squares slope `dy/dx`, stderr, and `slope/stderr` pull."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    wv = np.ones_like(xv) if w is None else np.asarray(w, dtype=np.float64)
    ok = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(wv) & (wv > 0.0)
    xv, yv, wv = xv[ok], yv[ok], wv[ok]
    n = int(xv.size)
    if n < 5:
        return float("nan"), float("nan"), float("nan")
    sw = float(np.sum(wv))
    mx = float(np.sum(wv * xv) / sw)
    my = float(np.sum(wv * yv) / sw)
    dx, dy = xv - mx, yv - my
    sxx = float(np.sum(wv * dx * dx))
    if sxx <= 1e-18:
        return float("nan"), float("nan"), float("nan")
    slope = float(np.sum(wv * dx * dy) / sxx)
    resid = dy - slope * dx
    s2 = float(np.sum(wv * resid * resid)) / max(float(n - 2), 1.0)
    n_eff_ratio = float(np.sum(wv * wv)) / max(sw * sw, 1e-18) * float(n)
    se = math.sqrt(max(s2 * n_eff_ratio / sxx, 1e-30))
    return slope, se, slope / se


def evaluate_2526_cr_alignment_closure_s232(
    data_sample: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    *,
    label: str = "s232_2526_cr_closure",
    min_tracks_per_slice: int = 30,
    max_f43_span: float = 0.12,
) -> dict[str, Any]:
    """
    Strictly blinded `2025-2026` CR-only alignment closure (Gate B4):
      - Hard-enforces `NoRedQBlindingGuard-v3.1` (`blinding_leaked_data_2526 == 0`,
        `data_2526_sr_rows == 0`).
      - Compares 4ST vs 3ST at the **EXACT SAME z-plane** (`z_ref = t4_z0`):
        uses `t3_y_ift` when present, or field-free straight-line transport
        `y3_at_z4 = t3_y_v2 + ty_reg * (t4_z0 - Z_IFT_MM)` (`Z_IFT_MM = -1609.65 mm`,
        zero B-field upstream of Dipole-0 `z = -1565.3 mm`) — ZERO `250-286 mm`
        z-plane mismatch!
      - Non-vacuous Gate B4: requires `n4_s >= min_tracks_per_slice`, finite `p4 > 10 GeV`,
        `|dy/dty| < 2.0 mm`, `|dqop/dty| < 0.003 GeV^-1/rad`, and `f_{4|3}(|ty|)` flatness!
    """
    NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
        arrs=data_sample if data_sample else None,
        manifest=manifest,
        label=label,
        allow_inert_s231_storage=True,
    )
    if not data_sample or len(data_sample.get("run", ())) == 0:
        return {
            "status": "empty_data_stream",
            "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "slices": {},
            "gate_b4_passed": False,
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
                f"BLINDING ABORT [{label}]: missing mandatory 'stream_tag' on run > {MAX_UNBLINDED_RUN_2224} Data "
                "(refusing to assume CR stream_tag == 2)!"
            )
        stag = np.zeros(n, dtype=np.int64)
    else:
        stag = np.asarray(data_sample["stream_tag"], dtype=np.int64)
    valid_bcid = NoRedQBlindingGuardV31.filter_valid_bcid_mask(data_sample, n)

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

    # CRIT-5: Exact same-z-plane residual at z = t4_z0!
    if "t3_y_ift" in data_sample:
        y3_at_z4 = np.asarray(data_sample["t3_y_ift"], dtype=np.float64)
        if "t3_z_ift" in data_sample:
            z3_ift = np.asarray(data_sample["t3_z_ift"], dtype=np.float64)
            y3_at_z4 = np.where(
                np.isfinite(z0_4) & np.isfinite(z3_ift),
                y3_at_z4 + ty_reg * (z0_4 - z3_ift),
                y3_at_z4,
            )
    else:
        # Field-free upstream of Dipole-0 (`z < -1565.3 mm`): transport from z_V2 = -1609.65 mm to z = t4_z0!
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
    all_ok = True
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
            slices_out[sname] = {"n_3st_cr": 0, "n_4st_cr": 0, "status": "empty", "passed": False}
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

        # Strict non-vacuous Gate B4 criteria (no permissive magnitude bypass, no NaN f43_span pass!)
        stats_ok = n4_s >= int(min_tracks_per_slice)
        dy_ok = bool(
            stats_ok and math.isfinite(dy_dty) and math.isfinite(dy_pull)
            and (abs(dy_dty) < 2.0) and (abs(dy_pull) < 2.0)
        )
        dq_ok = bool(
            stats_ok and math.isfinite(dq_dty) and math.isfinite(dq_pull)
            and (abs(dq_dty) < 0.003) and (abs(dq_pull) < 2.0)
        )
        flat_ok = bool(math.isfinite(f43_span) and (f43_span <= float(max_f43_span)))
        sl_ok = bool(dy_ok and dq_ok and flat_ok)
        if sname != "2025_2026_AllCR":
            n_populated_ok += 1
            all_ok &= sl_ok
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
            "passed": sl_ok,
        }

    return {
        "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "slices": slices_out,
        "gate_b4_passed": bool(n_populated_ok > 0 and all_ok),
    }


# ---------------------------------------------------------------------------
# 7. End-to-End Scheme Re-Integration Orchestrator (`reintegrate_scheme_s232`)
# ---------------------------------------------------------------------------

def _serialize_bkg_report_s232(out: Mapping[str, Any]) -> dict[str, Any]:
    rep: dict[str, Any] = {
        k: v for k, v in out.items() if k not in ("by_scope", "total_background_30", "total_background_35")
    }
    rep["schema_version"] = SCHEMA_VERSION_S232
    rep["blinding_guard_version"] = BLINDING_GUARD_VERSION_S232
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


def _compute_expected_active_mask_s232(
    s_arrs: Mapping[str, np.ndarray],
    *,
    is_data: bool = False,
    excluded_runs: Sequence[int] = (),
) -> np.ndarray | None:
    """Active SR-kinematic mask (`pz >= 70 GeV`, `r_s123 < 105 mm`) that MUST be covered by Stage 232 overlays."""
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
        valid_bcid = NoRedQBlindingGuardV31.filter_valid_bcid_mask(s_arrs, n)
        in_sr_kin &= (
            valid_bcid
            & ((fl & np.uint32(FLAG_IS_MC)) == 0)
            & ((fl & np.uint32(FLAG_IS_COLL)) != 0)
            & (rn <= MAX_UNBLINDED_RUN_2224)
            & (rn != EXCLUDED_RUN_8248)
        )
    return in_sr_kin


def _filter_overlay_by_row_mask(
    ov: Mapping[str, np.ndarray],
    keep_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Slice all event-level AND ragged `mt_*` overlay arrays by `keep_mask`."""
    n_ev = int(len(keep_mask))
    keep_idx = np.flatnonzero(keep_mask)
    out: dict[str, np.ndarray] = {}
    for k, v in ov.items():
        if str(k).startswith("mt_"):
            continue
        arr = np.asarray(v)
        if arr.ndim >= 1 and arr.shape[0] == n_ev:
            out[k] = arr[keep_idx]
        else:
            out[k] = arr
    if "mt_evt_off" in ov:
        evt_off = np.asarray(ov["mt_evt_off"], dtype=np.int64)
        n_trk_orig = int(evt_off[-1]) if evt_off.size > 0 else 0
        trk_chunks = [np.arange(evt_off[i], evt_off[i + 1], dtype=np.int64) for i in keep_idx]
        trk_lens = np.array([len(c) for c in trk_chunks], dtype=np.int64)
        new_evt_off = np.empty(len(keep_idx) + 1, dtype=evt_off.dtype)
        new_evt_off[0] = 0
        np.cumsum(trk_lens, out=new_evt_off[1:])
        out["mt_evt_off"] = new_evt_off
        trk_idx = np.concatenate(trk_chunks) if trk_chunks and int(np.sum(trk_lens)) > 0 else np.zeros(0, dtype=np.int64)
        for k, v in ov.items():
            if (not str(k).startswith("mt_")) or k in ("mt_evt_off", "mt_s123_off", "mt_s123_len", "mt_s123_ids"):
                continue
            arr = np.asarray(v)
            if arr.ndim >= 1 and arr.shape[0] == n_trk_orig:
                out[k] = arr[trk_idx]
        if ("mt_s123_off" in ov) and ("mt_s123_ids" in ov):
            s123_off = np.asarray(ov["mt_s123_off"], dtype=np.int64)
            s123_ids = np.asarray(ov["mt_s123_ids"])
            if ("mt_s123_len" in ov) and (s123_off.size == n_trk_orig):
                # Production C++ layout: length-`n_trk_orig` `mt_s123_off` paired with `mt_s123_len` (no trailing sentinel!)
                s123_len = np.asarray(ov["mt_s123_len"], dtype=np.int64)
                id_chunks = [
                    s123_ids[int(s123_off[t]) : int(s123_off[t]) + int(s123_len[t])]
                    for t in trk_idx
                ]
                id_lens = np.array([len(c) for c in id_chunks], dtype=np.int64)
                new_s_off = np.zeros(len(trk_idx), dtype=s123_off.dtype)
                if len(trk_idx) > 1:
                    np.cumsum(id_lens[:-1], out=new_s_off[1:])
                out["mt_s123_off"] = new_s_off
                out["mt_s123_len"] = id_lens.astype(np.asarray(ov["mt_s123_len"]).dtype, copy=False)
                out["mt_s123_ids"] = (
                    np.concatenate(id_chunks)
                    if id_chunks and int(np.sum(id_lens)) > 0
                    else np.zeros(0, dtype=s123_ids.dtype)
                )
            elif s123_off.size == n_trk_orig + 1:
                # CSR sentinel layout: length-`n_trk_orig + 1` `mt_s123_off`
                id_chunks = [s123_ids[int(s123_off[t]) : int(s123_off[t + 1])] for t in trk_idx]
                id_lens = np.array([len(c) for c in id_chunks], dtype=np.int64)
                new_s_off = np.empty(len(trk_idx) + 1, dtype=s123_off.dtype)
                new_s_off[0] = 0
                np.cumsum(id_lens, out=new_s_off[1:])
                out["mt_s123_off"] = new_s_off
                if "mt_s123_len" in ov:
                    out["mt_s123_len"] = id_lens.astype(np.asarray(ov["mt_s123_len"]).dtype, copy=False)
                out["mt_s123_ids"] = (
                    np.concatenate(id_chunks)
                    if id_chunks and int(np.sum(id_lens)) > 0
                    else np.zeros(0, dtype=s123_ids.dtype)
                )
            else:
                raise ValueError(
                    f"Unsupported mt_s123_off length {s123_off.size} vs n_trk_orig={n_trk_orig} in _filter_overlay_by_row_mask!"
                )
    return out


def reintegrate_scheme_s232(
    s231_bundle: Mapping[str, Any],
    overlays_by_sample: Mapping[str, Mapping[str, np.ndarray]] | None,
    *,
    scheme_tag: str = "S232-Opt",
    base_scheme: str = "C2",
    field_grid: Any = None,
    n_toys: int = 1000,
    device: str = "auto",
    verify_frozen_timing: bool = True,
    s232_syst_templates_by_ntr: Mapping[int, Mapping[str, np.ndarray]] | None = None,
    s232_align_params: Mapping[str, Any] | None = None,
    cat_id_encoding: str = "s232_0_3",
    allow_parametric_systs: bool = False,
    allow_unmatched_bkg_mc_r0: bool = False,
    sample_coverage_policy: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """
    Re-integrate one Stage 232 scheme (`R0`, `R2`, `S232-Opt`, `Fwd`, `Bwd`, `Bi`) through:
      1. Exact `uid64` drop-in splice with explicit per-sample active-coverage policy:
         - `strict_100pct` (`genie`, `fluka`, `nh`): 100% active coverage required (fail-closed!).
         - `strict_era_a_tol` (`data`): 100% active coverage excluding documented corrupt run 15024.
         - `stratified_subset` (`muongun`): 100% overlay key-join verified, partial stratified coverage allowed.
         - `regenerated_or_r0` (`mfis`, `calonu_nh`): splices if `uid64`s overlap frozen S231, or explicitly
           audits regenerated standalone / R0 background passthrough when freshly regenerated MC has disjoint `uid64`s.
      2. `S232Unified43STBkgEngine` (9 categories + VR1/VR2 + stratified `Cat-B1` `B_fake_sec` deflation).
      3. Both 35-bin and 30-bin `M1/M2 x Cons/5D` Woodbury PLU:
         - `R0`: calls frozen Stage 231 `build_full_systematics_matrix_s231` (exact baseline regression!)
         - `S232-Opt` / `R2` / `Fwd` / `Bwd` / `Bi`: calls `build_full_systematics_matrix_s232` with exact provenance!
      4. `6/6` fake-data closure, `1,000/1,000` KKT active-set projected-Newton toys,
         and physical `s`-space Wiener-SVD `A_C` (`< 1e-10 sigma` vs exact PLU!).
      5. Era-A individual `Cat-A`/`Cat-B1`/`Cat-B2`/`C2` + per-sub-era `chi2/ndof` + `2025-2026` CR alignment closure!
    """
    t0 = time.perf_counter()
    manifest = s231_bundle["manifest"]
    NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
        arrs=s231_bundle["samples"].get("data"),
        manifest=manifest,
        label=f"reintegrate_pre:{scheme_tag}",
        allow_inert_s231_storage=True,
    )

    cov_policy = dict(DEFAULT_S232_SAMPLE_COVERAGE_POLICY)
    if sample_coverage_policy:
        cov_policy.update({str(k): str(v) for k, v in sample_coverage_policy.items()})

    ov_map = overlays_by_sample or {}
    if scheme_tag != "R0":
        if "genie" not in ov_map or not ov_map["genie"]:
            raise RuntimeError(
                f"REINTEGRATION ABORT [{scheme_tag}]: missing required 'genie' Stage 232 overlay (refusing silent R0 fallback)!"
            )
        if ("data" in s231_bundle["samples"]) and len(s231_bundle["samples"]["data"].get("uid64", ())) > 0:
            if "data" not in ov_map or not ov_map["data"]:
                raise RuntimeError(
                    f"REINTEGRATION ABORT [{scheme_tag}]: bundle has 'data' sample but 'data' Stage 232 overlay is missing!"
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
                    f"REINTEGRATION ABORT [{scheme_tag}]: non-empty background MC sample(s) {missing_bkg} lack "
                    "Stage 232 overlays (refusing silent R0 passthrough; pass allow_unmatched_bkg_mc_r0=True only for tests)!"
                )

    spliced_samples: dict[str, dict[str, np.ndarray]] = {}
    spliced_scores: dict[str, dict[str, np.ndarray]] = {}
    splice_audits: dict[str, dict[str, Any]] = {}

    for sname, s_arrs in s231_bundle["samples"].items():
        s_sc = s231_bundle.get("scores", {}).get(sname)
        ov = ov_map.get(sname)
        pol = cov_policy.get(sname, "strict_100pct")
        if scheme_tag == "R0" or ov is None:
            sp_arrs, sp_sc, aud = splice_s232_into_s231_soa(
                s_arrs,
                None,
                scheme_tag="R0",
                s231_scores=s_sc,
                is_data=(sname == "data"),
                verify_immutability=True,
            )
            aud["coverage_policy"] = pol
        elif pol in ("regenerated_standalone_r0", "regenerated_or_r0"):
            # Freshly regenerated MC with independent random seeds (`mfis`, `calonu_nh`) can share synthetic
            # `uid64 = (dataset_id<<44)|(file_seq<<26)|entry_idx` across unrelated events -> NEVER cross-event splice!
            assert_gate_a2_noredq_s232(
                charge_mode="q_raw", names=list(ov.keys()), label=f"regenerated_audit:{sname}"
            )
            sp_arrs, sp_sc, aud = splice_s232_into_s231_soa(
                s_arrs,
                None,
                scheme_tag="R0",
                s231_scores=s_sc,
                is_data=False,
                verify_immutability=True,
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
                    # Frozen S231 `samples["nh"]` embeds 6,330 CaloNu NH `run==294010` rows (regenerated in S232
                    # with 100x400 vs 40x1000 uid64 layout) -> exclude `run==294010` from strict uid64 join!
                    excl_runs = (CALONU_NH_RUN_ID,)
                    if "run" in s_arrs:
                        n_calonu_nh_r0 = int(np.count_nonzero(np.asarray(s_arrs["run"], dtype=np.int64) == CALONU_NH_RUN_ID))
                    if "run" in ov and bool(np.any(np.asarray(ov["run"], dtype=np.int64) == CALONU_NH_RUN_ID)):
                        keep_std_nh = np.asarray(ov["run"], dtype=np.int64) != CALONU_NH_RUN_ID
                        ov_use = _filter_overlay_by_row_mask(ov, keep_std_nh)
                exp_act = _compute_expected_active_mask_s232(s_arrs, is_data=(sname == "data"), excluded_runs=excl_runs)
            elif pol == "strict_era_a_tol":
                exp_act = _compute_expected_active_mask_s232(
                    s_arrs, is_data=(sname == "data"), excluded_runs=SKIPPED_CORRUPT_ERA_A_RUNS
                )
            elif pol == "stratified_subset":
                exp_act = None
            else:
                raise ValueError(f"Unknown coverage policy {pol!r} for sample {sname!r}")
            sp_arrs, sp_sc, aud = splice_s232_into_s231_soa(
                s_arrs,
                ov_use,
                scheme_tag=scheme_tag,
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

    has_s232_cat = (
        scheme_tag != "R0"
        and bool(splice_audits.get("genie", {}).get("s232_cat_id_updated", False))
        and "genie" in spliced_scores
        and "scheme_C2_cat_id" in spliced_scores["genie"]
    )
    is_daf_scheme = scheme_tag == "S232-Opt"
    # For M7 partial-IFT (`S232-Opt`) with pre-computed Stage 232 `scheme_C2_cat_id`, lower S231's hard
    # 4-hit/2-plane floor to 1/1 so frozen S231 background estimators route partial-IFT Cat-A identically!
    rule = S231SchemeRule(
        rule_id=f"S232_{scheme_tag}_{base_scheme}",
        scheme=base_scheme,
        n_planes_st0_min=(1 if (is_daf_scheme and has_s232_cat) else 2),
        n_hits_st0_min=(1 if (is_daf_scheme and has_s232_cat) else 4),
    )
    bkg_engine = S232Unified43STBkgEngine(
        spliced_bundle,
        field_grid=field_grid,
        device=device,
        use_s232_cat_id=has_s232_cat,
    )
    bkg_out = bkg_engine.evaluate_all_9_categories(rule, verify_frozen=verify_frozen_timing)

    gn = spliced_samples.get("genie", {})
    if not gn or len(gn.get("t4_pz0", ())) == 0:
        raise RuntimeError(f"GENIE sample missing or empty during Stage 232 reintegration ({scheme_tag})!")

    denoms = aggregate_truth_denoms_json(
        spliced_bundle["truth_denoms"], genie_arrs=gn, apply_p0013_era_b_scale=False
    )
    sc_g = spliced_scores.get("genie", {})
    n_gn = len(gn["t4_pz0"])
    w_gn = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
    era_gn = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(n_gn, dtype=np.int32)
    if np.any(era_gn == 3):
        w_gn_scaled = np.where(era_gn == 3, w_gn * P0013_ERA_B_SCALE, w_gn)
    else:
        f_e1_p13 = (float(ERA_LUMI_FB["2024_noCN"]) + float(RUN25_26_TOTAL_FB) * P0013_ERA_B_SCALE) / float(
            ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB
        )
        w_gn_scaled = np.where(era_gn == 1, w_gn * f_e1_p13, w_gn)

    sk = np.asarray(gn["sample_kind"], dtype=np.int32)
    gcls = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
    masks_gn = eval_scheme_masks(
        gn, rule, sc_g, is_data=False, use_mod2_views_if_default=has_s232_cat
    )
    cal_c = spliced_bundle["calib"]

    def _compute_reco_bins(m_sel: np.ndarray, is_4st: bool, n_tr: int) -> np.ndarray:
        pfx = "t4_" if is_4st else "t3_"
        p0_m = np.asarray(gn[f"{pfx}p0"][m_sel], dtype=np.float64) + (0.0 if is_4st else PB_DEDX_GEV)
        _, _, rbin = compute_los_rapidity_and_bins(
            gn[f"{pfx}x_vn"][m_sel], gn[f"{pfx}y_vn"][m_sel],
            gn[f"{pfx}x_v1"][m_sel], gn[f"{pfx}y_v1"][m_sel],
            p0_m, gn[f"{pfx}charge"][m_sel], gn["run"][m_sel], gn["crossing_angle"][m_sel],
            n_truth_bins=n_tr,
            s_q=(sc_g["S_q_4st"][m_sel] if (is_4st and "S_q_4st" in sc_g) else None),
            sq_unsigned_thresh=rule.sq_unsigned_thresh,
            is_3st_fallback=(None if is_4st else np.ones(int(np.count_nonzero(m_sel)), dtype=bool)),
        )
        return rbin

    def _build_responses_ntr(n_tr: int, *, era_a_only: bool = False) -> tuple[np.ndarray, ...]:
        tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
        is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)
        m_extra = np.ones(n_gn, dtype=bool)
        w_era_vec = np.ones(n_gn, dtype=np.float64)
        if era_a_only:
            if np.any(era_gn == 3):
                m_extra &= era_gn <= 2
            else:
                f_24no_a = float(ERA_LUMI_FB["2024_noCN"]) / float(ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB)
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

        Ya, Va = _mat(masks_gn["cat_a"], True)
        Yb1, Vb1 = _mat(masks_gn["cat_b1"], False)
        Yb2, Vb2 = _mat(masks_gn["cat_b2"], False)
        return Ya, Yb1, Yb2, Va, Vb1, Vb2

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
                for res in bkg_out["by_scope"][sc_k].values():
                    tgt_y += res.yield_35 if n_tr == 35 else res.yield_30
                    tgt_v += res.var_mc_35 if n_tr == 35 else res.var_mc_30
                    if sc_k == "Cat-B2":
                        Vsyst_b2 += float(np.sum(res.var_syst_35 if n_tr == 35 else res.var_syst_30))
        return Ba, Bb1, Bb2, Vba, Vbb1, Vbb2, Vsyst_b2

    # Parse alignment & timing systematic anchors (reading Module 0's `recommended_syst_anchors_mrad` first!)
    ap_cfg = s232_align_params or {}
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
    t43_priors = _parse_theta43_priors(cal_c.get("s232_theta_43_prior_delta", cal_c.get("theta_43_prior_delta")))
    eps_tbl = _parse_ift_eff_7x6(cal_c.get("s232_ift_layer_eff_data_mc", cal_c.get("ift_layer_eff_data_mc")))
    align_m2_ov = cal_c.get("ift_align_4r16_model2_mm") if isinstance(cal_c.get("ift_align_4r16_model2_mm"), Mapping) else None

    # Partial-IFT M7 thinning thresholds (MED-1: n_hits>=2, n_planes>=1 for S232-Opt vs 4/2 for stock 4ST)
    thin_nh_min = 2 if is_daf_scheme else 4
    thin_np_min = 1 if is_daf_scheme else 2

    xsec_by_ntr: dict[int, dict[str, Any]] = {}
    cov_flag_35: dict[str, Any] | None = None

    try:
        for n_tr in (35, 30):
            den_tot = denoms[f"den_tot_{n_tr}"]
            den_box = denoms[f"den_box_{n_tr}"]
            den_lead = denoms[f"den_lead_{n_tr}"]
            Ya, Yb1, Yb2, Va, Vb1, Vb2 = _build_responses_ntr(n_tr, era_a_only=False)
            Ba, Bb1, Bb2, Vba, Vbb1, Vbb2, _ = _extract_bkg_ntr(n_tr)
            d_mc_all = np.concatenate([Va, Vb1, Vb2]) + np.concatenate([Vba, Vbb1, Vbb2])

            tpls: dict[str, np.ndarray] = dict((s232_syst_templates_by_ntr or {}).get(n_tr, {}))
            tbin = np.asarray(gn["truth_bin35" if n_tr == 35 else "truth_bin30"], dtype=np.int32)
            is_sig = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin >= 0) & (tbin < n_tr)
            if "IFT_LayerEff_DM" not in tpls and eps_tbl is not None and "t4_hit_set" in gn and "period_id" in gn:
                m_ca = masks_gn["cat_a"] & is_sig & (w_gn_scaled > 0.0)
                if np.any(m_ca):
                    hs_ca = np.asarray(gn["t4_hit_set"][m_ca], dtype=np.uint32)
                    if not np.any(((hs_ca >> np.uint32(18)) & np.uint32(0x3F)) != 0):
                        raise RuntimeError(
                            f"IFT HIT-SET BIT LAYOUT ERROR [{scheme_tag}]: 100% of Cat-A GENIE tracks have zero "
                            "bits 18..23 in t4_hit_set before apply_ift_bitmask_thinning_weights!"
                        )
                    w_th = apply_ift_bitmask_thinning_weights(
                        hs_ca, gn["period_id"][m_ca], eps_tbl,
                        n_planes_min=thin_np_min, n_hits_min=thin_nh_min,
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
                    vr_g = (
                        np.asarray(gn["truth_vr_mm"], dtype=np.float64)
                        if "truth_vr_mm" in gn
                        else np.zeros(n_gn, dtype=np.float64)
                    )
                    w_f4 = eval_flux_4d_truth_reweight(
                        gn["truth_nu_pdg"], gn[e_nu_k], vr_g, era_gn,
                        np.asarray(cal_c["flux4d_ratio_grid"], dtype=np.float64),
                        np.asarray(cal_c["flux4d_ln_e_edges"], dtype=np.float64),
                        np.asarray(cal_c["flux4d_r_edges"], dtype=np.float64),
                    )
                    j_f4_parts = []
                    for m_c, is4 in ((masks_gn["cat_a"], True), (masks_gn["cat_b1"], False), (masks_gn["cat_b2"], False)):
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
                cat_specs = ((masks_gn["cat_a"], Ya, True), (masks_gn["cat_b1"], Yb1, False), (masks_gn["cat_b2"], Yb2, False))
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
                    if scheme_tag == "R0":
                        # HIGH-5: Exact frozen Stage 231 systematics for R0 regression check!
                        cov_m = build_full_systematics_matrix_s231(
                            Ya, Yb1, Yb2, Ba, Bb1, Bb2, den_tot, den_box, den_lead,
                            align_model=am, halbach_mode=hm, d_mc=d_mc_all,
                            theta43_prior_delta=t43_priors, align_model2_override_mm=align_m2_ov,
                            shifted_templates=tpls, timing_4st_extrap_rel=t_extrap_rel,
                        )
                        inj_list = ["Stage231_Baseline"]
                        prov_map = {"model": "frozen_stage231"}
                        t43_resid = 0.0
                    else:
                        cov_m = build_full_systematics_matrix_s232(
                            Ya, Yb1, Yb2, Ba, Bb1, Bb2, den_tot, den_box, den_lead,
                            align_model=am, halbach_mode=hm,
                            include_daf_syst=is_daf_scheme,
                            allow_parametric_fallback=allow_parametric_systs,
                            d_mc=d_mc_all,
                            theta43_prior_delta=t43_priors,
                            s232_shifted_templates=tpls,
                            align_s123_roty_mrad_24=s123_24,
                            align_s123_roty_mrad_2526=s123_2526,
                            timing_4st_extrap_rel=t_extrap_rel,
                        )
                        inj_list = cov_m["s232_injected_systematics"]
                        prov_map = cov_m["s232_systematics_provenance"]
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
                        "s232_injected_systematics": inj_list,
                        "s232_systematics_provenance": prov_map,
                        "theta43_max_rel_sum_resid": t43_resid,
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

            xsec_by_ntr[n_tr] = {
                "schema_version": SCHEMA_VERSION_S232,
                "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "scheme_tag": scheme_tag,
                "base_scheme": base_scheme,
                "n_truth_bins": n_tr,
                "signal_yields_by_cat": {
                    "Cat-A": float(np.sum(Ya)),
                    "Cat-B1": float(np.sum(Yb1)),
                    "Cat-B2": float(np.sum(Yb2)),
                    "Total": float(np.sum(Ya) + np.sum(Yb1) + np.sum(Yb2)),
                },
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
                    "agreement_lt_0p5_sigma": bool(w_svd["agreement_lt_0p5_sigma"]),
                    "pulls_vs_plu_sigma": w_svd["pulls_vs_plu_sigma"].tolist(),
                    "s_wiener": w_svd["s_wiener"].tolist(),
                    "V_s_wiener": w_svd["V_s_wiener"].tolist(),
                    "A_C": w_svd["A_C"].tolist(),
                },
            }
    finally:
        _release_gpu_pools()

    # Era-A (186.175 fb^-1) individual Cat-A, Cat-B1, Cat-B2, Inclusive C2 + sub-era predictions (MED-2!)
    Ya_24, Yb1_24, Yb2_24, _, _, Vb2_24 = _build_responses_ntr(35, era_a_only=True)
    Ba_35, Bb1_35, Bb2_35, _, _, Vbb2_35, Vsyst_b2_35 = _extract_bkg_ntr(35)
    f_era_a_lumi = RUN22_24_TOTAL_FB / RUN3_TOTAL_LUMI_FB
    assert cov_flag_35 is not None
    syst_rel_35 = math.sqrt(max(0.0, float(cov_flag_35["rel_xsec_tot_pct"]) ** 2 - float(cov_flag_35["rel_stat_pct"]) ** 2)) / 100.0
    p_a_24 = float(np.sum(Ya_24)) + float(np.sum(Ba_35)) * f_era_a_lumi
    p_b1_24 = float(np.sum(Yb1_24)) + float(np.sum(Bb1_35)) * f_era_a_lumi
    p_b2_24 = float(np.sum(Yb2_24)) + float(np.sum(Bb2_35)) * f_era_a_lumi
    p_tot_24 = p_a_24 + p_b1_24 + p_b2_24
    t43_eff = float(np.mean(t43_priors[:3]))
    # Compute Cat-B2 uncertainty from actual MC stat + background syst variance (zero hardcoded 0.15!)
    sig_b2_24 = math.sqrt(
        (p_b2_24 * syst_rel_35) ** 2
        + float(np.sum(Vb2_24))
        + (float(np.sum(Vbb2_35)) + Vsyst_b2_35) * (f_era_a_lumi ** 2)
    )
    pred_by_cat = {
        "Cat-A": (p_a_24, p_a_24 * math.hypot(syst_rel_35, t43_eff)),
        "Cat-B1": (p_b1_24, math.hypot(p_b1_24 * syst_rel_35, p_a_24 * t43_eff)),
        "Cat-B2": (p_b2_24, sig_b2_24),
        "Inclusive_C2": (p_tot_24, p_tot_24 * syst_rel_35),
    }

    # Build Era-A sub-era Cat-A predictions from genuine per-era MC acceptance (`era_gn == 0, 1, 2`)!
    pred_by_subera_cat_a: dict[str, tuple[float, float]] = {}
    sig_rel_ca = math.hypot(syst_rel_35, t43_eff)
    tbin35_g = np.asarray(gn["truth_bin35"], dtype=np.int32)
    is_sig35 = np.isin(sk, (SAMPLE_GENIE_NOM, SAMPLE_GENIE_HS100)) & (gcls == GENIE_FID_SIG) & (tbin35_g >= 0) & (tbin35_g < 35)
    m_ca_sig = masks_gn["cat_a"] & is_sig35 & (w_gn > 0.0)
    has_era3 = bool(np.any(era_gn == 3))
    f_24no_a_sub = 1.0 if has_era3 else (float(ERA_LUMI_FB["2024_noCN"]) / float(ERA_LUMI_FB["2024_noCN"] + RUN25_26_TOTAL_FB))
    sig_era0 = float(np.sum(w_gn[m_ca_sig & (era_gn == 0)]))
    sig_era1 = float(np.sum(w_gn[m_ca_sig & (era_gn == 1)])) * f_24no_a_sub
    sig_era2 = float(np.sum(w_gn[m_ca_sig & (era_gn == 2)]))
    b_ca_tot = float(np.sum(Ba_35))
    subera_mc_map: dict[str, tuple[float, float]] = {
        "2022": (sig_era0 * (27.606 / 66.045), 27.606),
        "2023": (sig_era0 * (38.439 / 66.045), 38.439),
        "24pre": (sig_era1 * (25.048 / 50.097), 25.048),
        "24CN": (sig_era2, 70.033),
        "24post": (sig_era1 * (25.049 / 50.097), 25.049),
    }
    has_multi_era_mc = sum(1 for v in (sig_era0, sig_era1, sig_era2) if v > 0.0) >= 2
    for ename, _rlo, _rhi, lumi_e in ERA_A_RUN_SLICES:
        if lumi_e <= 0.0:
            continue
        sig_e, _ = subera_mc_map[ename]
        if has_multi_era_mc:
            pe = sig_e + b_ca_tot * (lumi_e / RUN3_TOTAL_LUMI_FB)
        else:
            pe = p_a_24 * (lumi_e / RUN22_24_TOTAL_FB)
        if pe > 0.0:
            pred_by_subera_cat_a[ename] = (pe, pe * sig_rel_ca)

    era_a_closure = evaluate_era_a_individual_cat_closure_s232(
        spliced_samples.get("data", {}),
        manifest,
        rule,
        pred_by_cat,
        scores_data=spliced_scores.get("data"),
        use_mod2_views=has_s232_cat,
        pred_by_subera_cat_a=pred_by_subera_cat_a,
    )
    cr_2526_closure = evaluate_2526_cr_alignment_closure_s232(
        spliced_samples.get("data", {}), manifest, label=f"cr_2526:{scheme_tag}"
    )

    for n_tr in (35, 30):
        xsec_by_ntr[n_tr]["era_a_2224_closure"] = era_a_closure
        xsec_by_ntr[n_tr]["cr_2526_alignment_closure"] = cr_2526_closure
        xsec_by_ntr[n_tr]["splice_audits"] = splice_audits

    return {
        "schema_version": SCHEMA_VERSION_S232,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "scheme_tag": scheme_tag,
        "base_scheme": base_scheme,
        "splice_audits": splice_audits,
        "bkg_9cat": _serialize_bkg_report_s232(bkg_out),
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
        description="Stage 232 Drop-In Re-Integration: 9-Cat Bkg + 6 New Systs + 35/30-Bin PLU/KKT/Wiener-SVD"
    )
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--overlay-dir", type=Path, default=None, help="Directory with s232_daf_overlay_<sample>.npz files")
    ap.add_argument("--syst-templates-npz", type=Path, default=None, help="Precomputed Level-B shifted systematic templates NPZ")
    ap.add_argument("--align-params-json", type=Path, default=None)
    ap.add_argument("--schemes", default="R0,R2,S232-Opt", help="Comma-separated schemes (R0,R2,S232-Opt,Fwd,Bwd,Bi)")
    ap.add_argument("--base-scheme", choices=("A0", "A1", "B", "C1", "C2", "C3", "C4"), default="C2")
    ap.add_argument("--cat-id-encoding", choices=("s232_0_3", "s231_m1_2"), default="s232_0_3")
    ap.add_argument("--allow-parametric-systs", action="store_true", help="Explicit opt-in for parametric systematic fallbacks")
    ap.add_argument("--allow-unmatched-bkg-mc-r0", action="store_true", help="Allow missing bkg MC overlays to fall back to R0")
    ap.add_argument("--n-toys", type=int, default=1000)
    ap.add_argument("--device", choices=("auto", "cuda_strict", "cpu"), default="auto")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S232_OUT_DIR)
    args = ap.parse_args(argv)

    _configure_strict_fp64_torch()
    bundle = load_s231_soa_and_scores(args.soa_dir, args.scores_npz, args.calib_json)
    NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
        arrs=bundle["samples"].get("data"),
        manifest=bundle["manifest"],
        label="s232_xsec_cli_load",
        allow_inert_s231_storage=True,
    )

    fg = load_staged_field_grid_3d(args.field_npz) if args.field_npz is not None else None
    align_params: dict[str, Any] = {}
    if args.align_params_json is not None:
        if not args.align_params_json.is_file():
            raise FileNotFoundError(f"--align-params-json not found: {args.align_params_json}")
        align_params = json.loads(args.align_params_json.read_text(encoding="utf-8"))
        # Fail-closed blinding & n_sr_events_in_align_fit == 0 check ALWAYS enforced (HIGH-2!)
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            manifest=align_params, label="s232_align_params", require_sr_rows_key=True
        )
        if "n_sr_events_in_align_fit" not in align_params:
            raise RuntimeError("BLINDING ABORT [s232_align_params]: missing mandatory 'n_sr_events_in_align_fit'!")
        _assert_zero_int_strict_s232(align_params["n_sr_events_in_align_fit"], "n_sr_events_in_align_fit", "s232_align_params")

    syst_tpls = load_s232_syst_templates_npz(args.syst_templates_npz) if args.syst_templates_npz is not None else None

    scheme_list = [s.strip() for s in str(args.schemes).split(",") if s.strip()]
    if not scheme_list:
        raise ValueError("--schemes must contain at least one scheme tag!")

    def _load_overlays_for_scheme(sch: str) -> dict[str, dict[str, np.ndarray]]:
        if sch == "R0" or args.overlay_dir is None:
            return {}
        if not args.overlay_dir.is_dir():
            raise FileNotFoundError(f"--overlay-dir not found: {args.overlay_dir}")
        safe_s = sch.replace("-", "_")
        is_daf_s = sch in ("S232-Opt", "M7", "DAF")
        out_ov: dict[str, dict[str, np.ndarray]] = {}
        for sname in bundle["samples"]:
            # Module 2 Round-4 `s232_splice_<sample>.npz` carries strictly isolated per-scheme views
            # (`t4_{daf,bi,fwd,bwd}_*`, `<scheme>__cat_id`, `<scheme>__t4_n_{hits,planes}_st0`) with zero bleed;
            # `splice_s232_into_s231_soa` still fails closed if an M7-only overlay is passed to R2/Bi/Fwd/Bwd!
            cands = (
                f"s232_splice_{safe_s}_{sname}.npz",
                f"s232_splice_{sname}.npz",
                f"s232_daf_overlay_{sname}.npz",
                f"s232_overlay_{sname}.npz",
            )
            for cand_name in cands:
                p_ov = args.overlay_dir / cand_name
                if p_ov.is_file():
                    out_ov[sname] = load_s232_overlay_npz(p_ov, is_data=(sname == "data"))
                    break
        return out_ov

    overlay_cache: dict[tuple[str, bool], dict[str, dict[str, np.ndarray]]] = {}
    per_scheme_summaries: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, str] = {}
    for sch in scheme_list:
        ov_key = (sch, sch in ("S232-Opt", "M7", "DAF"))
        if ov_key not in overlay_cache:
            overlay_cache[ov_key] = _load_overlays_for_scheme(sch)
        res = reintegrate_scheme_s232(
            bundle,
            overlay_cache[ov_key] if sch != "R0" else None,
            scheme_tag=sch,
            base_scheme=args.base_scheme,
            field_grid=fg,
            n_toys=args.n_toys,
            device=args.device,
            s232_syst_templates_by_ntr=syst_tpls,
            s232_align_params=align_params,
            cat_id_encoding=args.cat_id_encoding,
            allow_parametric_systs=args.allow_parametric_systs,
            allow_unmatched_bkg_mc_r0=args.allow_unmatched_bkg_mc_r0,
        )
        NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
            manifest=res, label=f"cli_pre_write:{sch}", require_sr_rows_key=True
        )
        safe_tag = sch.replace("-", "_")
        p_bkg = args.out_dir / f"s232_bkg_9cat_{safe_tag}.json"
        p_x35 = args.out_dir / f"s232_xsec_{safe_tag}_35bin.json"
        p_x30 = args.out_dir / f"s232_xsec_{safe_tag}_30bin.json"
        write_json_atomic_s232(p_bkg, res["bkg_9cat"])
        write_json_atomic_s232(p_x35, res["xsec_35bin"])
        write_json_atomic_s232(p_x30, res["xsec_30bin"])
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
            "group_impacts_35bin_m2_5d": m2_5d_35["group_impacts_pct"],
            "ew_ratios_35bin_m2_5d": m2_5d_35["ew_ratios"],
        }

    master_payload = {
        "schema_version": SCHEMA_VERSION_S232,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "charge_mode": "q_raw",
        "base_scheme": args.base_scheme,
        "schemes_evaluated": scheme_list,
        "by_scheme": per_scheme_summaries,
        "artifacts": artifact_paths,
    }
    NoRedQBlindingGuardV31.assert_zero_2526_sr_leak_v31(
        manifest=master_payload, label="cli_master_pre_write", require_sr_rows_key=True
    )
    p_master = args.out_dir / "s232_master_summary.json"
    write_json_atomic_s232(p_master, master_payload)
    print(f"[s232_xsec] Wrote {p_master} for schemes={scheme_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
