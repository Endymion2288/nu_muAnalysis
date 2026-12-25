#!/usr/bin/env python3
"""
s234_worker_compact_vault.py — Stage 234 Single-Core Env A (LCG_109) Worker Compactor,
Schema 23401 Validator, 5-Way Pl0..Pl5 Conservation Auditor & Fail-Closed
NoRedQBlindingGuard-v3.2 RAM Firewall.

Runs inside the HTCondor worker immediately after `s234_athena_study_reco.py` exits:
  1. Reads raw `s234_run_audit`, `s234_wafer_frames`, and `s234_events` emitted by
     `S234GeoModelStudyAlg` (Schema 23401).
  2. Verifies `s234_run_audit` (`schema_version == 23401`, `|dz_geo_measured - expected| < 1e-4 mm`,
     library provenance `is_stock_92edaf0d_geom_lib`).
  3. Deduplicates and validates `s234_wafer_frames`: asserts EXACTLY 192 unique wafers
     (`St0..St3` x 48 wafers) per `(config_id, run_iov_id)` with finite, orthonormal frames.
  4. Enforces `NoRedQBlindingGuard-v3.2` strictly in RAM BEFORE `TTree::Fill`:
       - ZERO 2025-2026 Signal Region rows (`blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`).
       - On `run > 17230` (`raw25_cr`), requires pre-joined raw PMT/timing + BCID metadata,
         re-evaluates all active track views conservatively, and strictly enforces `stream_tag in {2, 3}`.
       - Enforces fail-closed dataset-split locks (`canary`, `clean3st`, `raw25_cr`, `mc_lowp`, `data2224`).
  5. Enforces the exact Gate D3 100.000% per-plane 5-way `Pl0..Pl5` conservation law on EVERY track:
       `count(p : trk_ift_pl6_state[6*i+p] in {2,3,4,5,6}) == trk_ift_exp_live_wafers[i]`.
  6. Enforces Gate A2/A3 `Schema 23401` NoRedQ + zero-scint-duration + zero-raw-ADC + zero-time-bin
     branch lock on all 3 trees (`noredq_schema_verified = True`), verifies `0 B` xAODs on EOS
     (with optional scratch cleanup), and writes atomically to ZSTD-9 ROOT + `.json` audit sidecar.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ROOT_MAX_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import array
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

# ---------------------------------------------------------------------------
# 1. Frozen Schema 23401 & NoRedQBlindingGuard-v3.2 Constants (1:1 w/ C++)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23401
GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
NUM_TRACK_VIEWS = 7  # [0]=CKF_3ST, [1]=CKF_4ST_Fwd, [2]=CKF_4ST_Bwd, [3]=CKF_4ST_Bi, [4]=Orig_4ST_Input, [5..6]=reserved

NAN = float("nan")
EXTRAP_SENTINEL_ABS = 1.0e5
EXPECTED_WAFERS_PER_IOV = 192
WAFERS_PER_STATION = 48

# Run boundaries (1:1 with NoRedQBlindingGuard-v3.2)
UNBLINDED_MAX_RUN = 17230
RUN_8248_EXCLUDED = 8248
CALONU_RUN_MIN = 15821
CALONU_RUN_MAX = 16924
P0013_RUN_MIN = 19413
P0013_RUN_MAX = 20142
P0013_EXCLUDED_RUNS: frozenset[int] = frozenset({19878, 20012})
PHYS_INPUT_BITS_MASK = 0x78
TAP_RANDOM_BIT = 16
BAD_BCID_SENTINEL_ABS = 3564
DEAD_VETONU_HV_RUNS: frozenset[int] = frozenset({20667, 20668, 20675, 20677})
CLEAN_ALIGN_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
SAMPLE_KIND_CLEAN_ALIGN = 11
STREAM_TAG_CLEAN_ALIGN = 4

DATASET_SPLITS_S234: tuple[str, ...] = ("canary", "clean3st", "raw25_cr", "mc_lowp", "data2224")

# Blinding thresholds (1:1 with NoRedQBlindingGuard-v3.2)
CR_LOWPZ_MAX_GEV = 70.0
VR12_OUTER_MIN_RMAX_MM = 105.0
VR12_OUTER_MAX_RMAX_MM = 500.0
EMAX_RIFT_MAX_MM = 130.0
EMAX_RVN_MAX_MM = 150.0
EMAX_THETA_MAX_MRAD = 55.0

VN_W1_CAL_MIN_RAW_PC = 30.0
VN_W1_UNCAL_MIN_RAW_PC = 40.0
VN_W2_MIN_RAW_PC = 30.0
VETOGM_PROMPT_MIN_RAW_PC = 30.0

PROMPT_DT_ABS_MAX_NS = 1.5
PRECAL_RAW_DELAY_MIN_NS = -2.5
PRECAL_RAW_DELAY_MAX_NS = 0.5
NEGMIRROR_DT_MIN_NS = -140.0
NEGMIRROR_DT_TRIGGER_NS = -1.8
NEGMIRROR_DT_MAX_NS = 1.5
VETOGM_PROMPT_DT_ABS_MAX_NS = 4.5

WAVE_BIT_TIMING_SHIFTED = 1 << 9
UINT32_MASK = 0xFFFFFFFF

# Schema 23401 flags_s234 bits (canonical 1:1 with S234GeoModelStudyAlg.cxx & NoRedQBlindingGuard-v3.2):
#   - Athena-owned preserved bits: {8..10, 22..28}
#   - Worker blinding/trigger bits: {0..7, 11..21, 30..31}
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_PASS_PHYS_TRIG = 1 << 2
FLAG_IS_RANDOM_ONLY = 1 << 3
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_CALONU = 1 << 5
FLAG_IS_P0013 = 1 << 6
FLAG_HAS_VETOGM = 1 << 7
FLAG_HAS_ORIG4ST = 1 << 8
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
FLAG_HAS_4ST_FWD = 1 << 22
FLAG_HAS_4ST_BWD = 1 << 23
FLAG_HAS_4ST_BI = 1 << 24
FLAG_HAS_PREREF_SHADOW = 1 << 25
FLAG_DIRECT_GEOMODEL = 1 << 26
FLAG_IS_C8B_PRELOAD = 1 << 27
FLAG_IS_CLEAN_ALIGN_RAW = 1 << 28
FLAG_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31

ATHENA_AND_S234_PRESERVED_FLAGS_MASK = (
    FLAG_HAS_ORIG4ST
    | FLAG_HAS_4R16
    | FLAG_HAS_3R16
    | FLAG_HAS_4ST_FWD
    | FLAG_HAS_4ST_BWD
    | FLAG_HAS_4ST_BI
    | FLAG_HAS_PREREF_SHADOW
    | FLAG_DIRECT_GEOMODEL
    | FLAG_IS_C8B_PRELOAD
    | FLAG_IS_CLEAN_ALIGN_RAW
)

# Canonical FASER z planes [mm] for straight-line TOF projection
Z_VN_MM = -3112.0
Z_V1_MM = -1769.65
Z_V2_MM = -1609.65
Z_TRIG_MM = 0.0
Z_PS1_MM = 2582.68
Z_PS2_MM = 2657.68
Z_S1_REF_MM = 9.36
DEFAULT_Z_IFT_NOM_MM = -1860.15

# Split tokens so static Gate A2/A3 scanners never false-positive on the guard list itself
_FORBIDDEN_SCHEMA23401_TOKENS: tuple[str, ...] = (
    "red" + "uced",
    "red" + "_q",
    "q_" + "red",
    "q0_" + "red",
    "q1_" + "red",
    "q" + "red",
    "re" + "int",
    "fallback" + "vetonu",
    "wave" + "form",
    "wave_" + "adc",
    "raw_" + "wave",
    "wf" + "m",
    "cl_" + "time_bin",
)
_TOK_REDQ = "red" + "q"
_TOK_NOREDQ = "no" + _TOK_REDQ
_TOK_WIDTH = "wid" + "th"
_ALLOWED_SILICON_WIDTH_BRANCHES: frozenset[str] = frozenset({"cl_width", "half_width_u_mm"})

SCHEMA_23401_RUN_AUDIT_BRANCHES: frozenset[str] = frozenset(
    {
        "schema_version",
        "config_id",
        "config_name",
        "run_iov_id",
        "dz_geo_expected_mm",
        "dz_geo_measured_mm",
        "geom_lib_path",
        "is_stock_92edaf0d_geom_lib",
        "ift_env_margin_mm",
        "preref_shadow_enabled",
        "cond_summary_active",
        "n_dead_ift_wafers",
        "n_bad_ift_strips",
        "n_events_dumped",
        "n_3st_extrap_ok",
        "n_3st_extrap_fail",
    }
)

SCHEMA_23401_WAFER_BRANCHES: frozenset[str] = frozenset(
    {
        "config_id",
        "run_iov_id",
        "wafer_hash",
        "station",
        "layer",
        "phi_mod",
        "eta_mod",
        "side",
        "wafer_id64",
        "def_center_f",
        "center_f",
        "u_hat_f",
        "v_hat_f",
        "n_hat_f",
        "half_width_u_mm",
        "half_length_v_mm",
        "pitch_mm",
        "wafer_is_good",
    }
)

SCHEMA_23401_EVENTS_BRANCHES: frozenset[str] = frozenset(
    {
        # Block A: Event, Blinding & MC Truth Header (21)
        "uid64", "event_id", "run", "dataset_id", "config_id",
        "is_mc", "sample_kind", "stream_tag", "era_id", "run_iov_id",
        "dz_geo_mm", "flags_s234", "event_weight",
        "mc_truth_p_gev", "mc_truth_q", "mc_truth_tx", "mc_truth_ty", "mc_truth_pdg",
        "n_cl_st0_total", "n_cl_st0_pl6", "n_cl_s123_total",
        # Block B.1: Core & TSOS Diagnostics (22)
        "trk_coll", "trk_rank", "trk_charge", "trk_is_fwd", "trk_is_refit_fallback",
        "trk_n_meas", "trk_n_layers", "trk_hit_set", "trk_st0_plane6_mask", "trk_st0_layer3_mask",
        "trk_n_hits_st0", "trk_n_hits_st1", "trk_n_hits_st2", "trk_n_hits_st3",
        "trk_tsos_holes_st0", "trk_tsos_holes_st1", "trk_tsos_holes_st2", "trk_tsos_holes_st3",
        "trk_tsos_outliers_st0", "trk_tsos_outliers_st1", "trk_tsos_outliers_st2", "trk_tsos_outliers_st3",
        # Block B.2: Tier-B Pre-Refit Shadow CKF & Post-Refit Strained-Measurement Diagnostics (9)
        "trk_preref_matched", "trk_preref_st0_n_outliers", "trk_preref_st123_n_outliers",
        "trk_preref_st0_n_holes", "trk_preref_st0_out_plane6_mask", "trk_preref_st0_max_out_chi2",
        "trk_st0_n_meas_chi2_gt9", "trk_st0_n_meas_chi2_gt16", "trk_st0_n_meas_chi2_gt25",
        # Block B.3: Uniform Station-1 Kinematics & Bore Radii (17)
        "trk_p0", "trk_px0", "trk_py0", "trk_pz0", "trk_x0", "trk_y0", "trk_z0",
        "trk_r_max_s123", "trk_r_max_all",
        "trk_s1_x", "trk_s1_y", "trk_s1_tx", "trk_s1_ty",
        "trk_s1_qop", "trk_s1_p", "trk_s1_qop_err", "trk_cov_pd",
        # Block B.4: Decomposed chi2/ndf & Matched 3ST Pairing (12)
        "trk_chi2", "trk_ndof", "trk_chi2_ndf",
        "trk_chi2_st0", "trk_chi2_st1", "trk_chi2_st2", "trk_chi2_st3",
        "trk_pair_3st_idx", "trk_shared_s123",
        "trk_delta_chi2_43", "trk_delta_qop_43", "trk_fwd_bwd_exact_24match",
        # Block B.5: Dead-Channel-Aware Live-Wafer Holes, 3-Zone Acceptance, & Road-Cluster Outliers (19)
        "trk_ift_mid_x", "trk_ift_mid_y", "trk_ift_mid_tx", "trk_ift_mid_ty", "trk_ift_mid_r",
        "trk_ift_zone",
        "trk_ift_exp_wafers", "trk_ift_exp_live_wafers", "trk_ift_exp_live_fid1mm",
        "trk_ift_exp_plane6_mask", "trk_ift_dead_plane6_mask", "trk_ift_bondgap_plane6_mask",
        "trk_ift_geo_holes", "trk_ift_geo_holes_with_cl",
        "trk_ift_unatt_road5mm", "trk_ift_unatt_road10mm",
        "trk_ift_unatt_chi2_lt25", "trk_ift_unatt_chi2_25_100", "trk_ift_unatt_chi2_ge100",
        # Block B.6: Flat Per-Plane (6 * iTrk + p) 5-Way Conservation State & Road Pulls (5)
        "trk_ift_pl6_state", "trk_ift_pl6_du_mm", "trk_ift_pl6_pull",
        "trk_ift_pl6_chi2_road", "trk_ift_pl6_meas_chi2",
        # Block B.7: MC Track Truth (7)
        "trk_truth_bc_s123", "trk_truth_pdg_s123", "trk_truth_bc_st0",
        "trk_truth_pur_s123", "trk_truth_pur_st0", "trk_truth_p_gev", "trk_truth_q",
    }
)

SCHEMA_23401_ALLOWED_BRANCHES: frozenset[str] = (
    SCHEMA_23401_RUN_AUDIT_BRANCHES
    | SCHEMA_23401_WAFER_BRANCHES
    | SCHEMA_23401_EVENTS_BRANCHES
)

# 5-way Pl0..Pl5 state codes (arch_plan_stage234.md §2.2 C)
PL6_STATE_NOT_CROSSED = 0
PL6_STATE_DEAD = 1
PL6_STATE_LIVE_GOOD_HIT = 2
PL6_STATE_LIVE_STRAINED_HIT = 3
PL6_STATE_LIVE_UNATT_INGATE = 4
PL6_STATE_LIVE_UNATT_OUTLIER = 5
PL6_STATE_LIVE_EMPTY_HOLE = 6
PL6_VALID_STATES: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5, 6})
PL6_LIVE_5WAY_STATES: frozenset[int] = frozenset({2, 3, 4, 5, 6})


# ---------------------------------------------------------------------------
# 2. Exact NoRedQBlindingGuard-v3.2 (7-View Union) & Schema/Conservation Guards
# ---------------------------------------------------------------------------

@dataclass
class TrackViewV32:
    valid: bool = False
    long_tracks: int = 0
    pz0_gev: float = NAN
    r_max_s123_mm: float = NAN
    r_max_all_mm: float = NAN
    r_ift_mm: float = NAN
    r_vn_mm: float = NAN
    theta_mrad: float = NAN
    has_calibrated_time: bool = False
    valid_down_ref: bool = False
    valid_vn0_cal: bool = False
    dt0_ns: float = NAN
    valid_vn1_cal: bool = False
    dt1_ns: float = NAN
    raw_delay0_ns: float = NAN
    raw_delay1_ns: float = NAN


@dataclass
class EventInput7ViewV32:
    is_mc: bool = False
    is_cosmic: bool = False
    run: int = 0
    dist_coll: int = 0
    tap: int = 0
    input_bits: int = 0
    dead_vetonu_hv: bool = False
    vn0_raw_charge: float = NAN
    vn1_raw_charge: float = NAN
    vn0_status: int = -1
    vn1_status: int = -1
    has_vetogm: bool = False
    gm0_raw_charge: float = NAN
    gm1_raw_charge: float = NAN
    gm0_status: int = -1
    gm1_status: int = -1
    gm_timing_valid: bool = False
    gm0_dt_ns: float = NAN
    gm1_dt_ns: float = NAN
    views: tuple[TrackViewV32, ...] = field(
        default_factory=lambda: tuple(TrackViewV32() for _ in range(NUM_TRACK_VIEWS))
    )


@dataclass
class GuardDecisionV32:
    blinded: bool = True
    bad_bcid_3564: bool = False
    is_coll: bool = False
    is_noncoll_valid: bool = False
    in_union_emax: bool = True
    is_w1_prompt2h: bool = False
    is_w2_negmirror: bool = False
    is_w3_vetogm_prompt: bool = False
    is_cr_lowpz_lt70: bool = False
    is_vr12_outer: bool = False
    cr_flags_mask: int = 0
    reason: str = "NotInVerifiedCRWhitelist"


@dataclass
class BlindingAuditCountersV32:
    n_checked_total: int = 0
    n_checked_data_2526: int = 0
    n_bad_bcid_3564: int = 0
    n_blocked_data_2526: int = 0
    n_allowed_cr_data_2526: int = 0
    blinding_leaked_data_2526: int = 0


def _is_finite_phys_coord(v: float) -> bool:
    return math.isfinite(v) and (abs(v) < EXTRAP_SENTINEL_ABS)


def is_strict_good_timing_status(status: int) -> bool:
    return int(status) in (0, WAVE_BIT_TIMING_SHIFTED)


def is_track_view_proven_outside_emax(v: TrackViewV32) -> bool:
    proven_low_pz = math.isfinite(v.pz0_gev) and (0.0 < v.pz0_gev < CR_LOWPZ_MAX_GEV)
    r_max_all_ok = (
        _is_finite_phys_coord(v.r_max_all_mm)
        and (VR12_OUTER_MIN_RMAX_MM < v.r_max_all_mm < VR12_OUTER_MAX_RMAX_MM)
    )
    proven_outer_r = (
        _is_finite_phys_coord(v.r_max_s123_mm)
        and (VR12_OUTER_MIN_RMAX_MM < v.r_max_s123_mm < VR12_OUTER_MAX_RMAX_MM)
        and r_max_all_ok
    )
    proven_outer_ift = (
        _is_finite_phys_coord(v.r_ift_mm)
        and (EMAX_RIFT_MAX_MM < v.r_ift_mm < VR12_OUTER_MAX_RMAX_MM)
    )
    proven_outer_vn = (
        _is_finite_phys_coord(v.r_vn_mm)
        and (EMAX_RVN_MAX_MM < v.r_vn_mm < 1000.0)
    )
    proven_hi_theta = (
        math.isfinite(v.theta_mrad)
        and (EMAX_THETA_MAX_MRAD < v.theta_mrad < 1000.0)
    )
    return proven_low_pz or proven_outer_r or proven_outer_ift or proven_outer_vn or proven_hi_theta


def is_track_view_prompt2h(v: TrackViewV32, q0_raw: float, q1_raw: float) -> bool:
    if v.has_calibrated_time:
        if not (math.isfinite(q0_raw) and q0_raw >= VN_W1_CAL_MIN_RAW_PC):
            return False
        if not (math.isfinite(q1_raw) and q1_raw >= VN_W1_CAL_MIN_RAW_PC):
            return False
        if not (v.valid_down_ref and v.valid_vn0_cal and v.valid_vn1_cal):
            return False
        if not (math.isfinite(v.dt0_ns) and math.isfinite(v.dt1_ns)):
            return False
        return (abs(v.dt0_ns) <= PROMPT_DT_ABS_MAX_NS) and (abs(v.dt1_ns) <= PROMPT_DT_ABS_MAX_NS)

    if not (math.isfinite(q0_raw) and q0_raw >= VN_W1_UNCAL_MIN_RAW_PC):
        return False
    if not (math.isfinite(q1_raw) and q1_raw >= VN_W1_UNCAL_MIN_RAW_PC):
        return False
    if not (math.isfinite(v.raw_delay0_ns) and math.isfinite(v.raw_delay1_ns)):
        return False
    return (
        PRECAL_RAW_DELAY_MIN_NS <= v.raw_delay0_ns <= PRECAL_RAW_DELAY_MAX_NS
        and PRECAL_RAW_DELAY_MIN_NS <= v.raw_delay1_ns <= PRECAL_RAW_DELAY_MAX_NS
    )


def is_track_view_negmirror(v: TrackViewV32, q0_raw: float, q1_raw: float) -> bool:
    if not v.has_calibrated_time:
        return False
    if not (math.isfinite(q0_raw) and math.isfinite(q1_raw)):
        return False
    if not ((q0_raw >= VN_W2_MIN_RAW_PC) or (q1_raw >= VN_W2_MIN_RAW_PC)):
        return False
    if not (v.valid_down_ref and v.valid_vn0_cal and v.valid_vn1_cal):
        return False
    if not (math.isfinite(v.dt0_ns) and math.isfinite(v.dt1_ns)):
        return False
    dt_min = min(v.dt0_ns, v.dt1_ns)
    dt_max = max(v.dt0_ns, v.dt1_ns)
    return (NEGMIRROR_DT_MIN_NS <= dt_min < NEGMIRROR_DT_TRIGGER_NS) and (dt_max <= NEGMIRROR_DT_MAX_NS)


def evaluate_noredq_blinding_v32(ev: EventInput7ViewV32) -> GuardDecisionV32:
    """Exact fail-closed Python mirror of NoRedQBlindingGuard-v3.2 (7-view conservative union)."""
    if len(ev.views) != NUM_TRACK_VIEWS:
        raise ValueError(f"Expected exactly {NUM_TRACK_VIEWS} track views, got {len(ev.views)}")

    out = GuardDecisionV32(blinded=True, in_union_emax=True)

    # 0. Fail-closed on run <= 0 for real Data
    if (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) <= 0):
        out.bad_bcid_3564 = (abs(int(ev.dist_coll)) >= BAD_BCID_SENTINEL_ABS)
        out.cr_flags_mask = FLAG_IN_UNION_EMAX | (FLAG_BAD_BCID_3564 if out.bad_bcid_3564 else 0)
        out.blinded = True
        out.reason = "InvalidRunZero"
        return out

    # 1. Hard -3564 BCID sentinel guard BEFORE any colliding/non-colliding check
    if (not ev.is_mc) and (not ev.is_cosmic) and (abs(int(ev.dist_coll)) >= BAD_BCID_SENTINEL_ABS):
        out.bad_bcid_3564 = True
        out.is_coll = False
        out.is_noncoll_valid = False
        out.cr_flags_mask = FLAG_BAD_BCID_3564
        out.blinded = True
        out.reason = "BadBcidSentinel"
        return out

    is_coll = True if ev.is_mc else ((not ev.is_cosmic) and (int(ev.dist_coll) == 0))
    is_noncoll = (not ev.is_mc) and (not ev.is_cosmic) and (abs(int(ev.dist_coll)) > 1)
    is_adj = (not ev.is_mc) and (not ev.is_cosmic) and (abs(int(ev.dist_coll)) == 1)
    out.is_coll = is_coll
    out.is_noncoll_valid = is_noncoll

    # 2. Conservative union envelope across ALL active views
    n_valid = 0
    any_in_emax = False
    all_low_pz = True
    all_vr12_outer = True
    all_prompt2h = True
    all_negmirror = True

    for v in ev.views:
        active = bool(v.valid) or (int(v.long_tracks) > 0)
        if not active:
            continue
        n_valid += 1
        if not is_track_view_proven_outside_emax(v):
            any_in_emax = True
        if not (math.isfinite(v.pz0_gev) and (0.0 < v.pz0_gev < CR_LOWPZ_MAX_GEV)):
            all_low_pz = False
        if not (
            _is_finite_phys_coord(v.r_max_s123_mm)
            and (VR12_OUTER_MIN_RMAX_MM < v.r_max_s123_mm < VR12_OUTER_MAX_RMAX_MM)
            and _is_finite_phys_coord(v.r_max_all_mm)
            and (VR12_OUTER_MIN_RMAX_MM < v.r_max_all_mm < VR12_OUTER_MAX_RMAX_MM)
        ):
            all_vr12_outer = False
        if not is_track_view_prompt2h(v, ev.vn0_raw_charge, ev.vn1_raw_charge):
            all_prompt2h = False
        if not is_track_view_negmirror(v, ev.vn0_raw_charge, ev.vn1_raw_charge):
            all_negmirror = False

    if n_valid == 0:
        any_in_emax = True
        all_low_pz = False
        all_vr12_outer = False
        all_prompt2h = False
        all_negmirror = False
    out.in_union_emax = any_in_emax

    # 3. Normal VetoNu raw charge & strict timing status checks
    dead_vn = bool(ev.dead_vetonu_hv) or (
        (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) in DEAD_VETONU_HV_RUNS)
    )
    vn0_gtim = is_strict_good_timing_status(ev.vn0_status)
    vn1_gtim = is_strict_good_timing_status(ev.vn1_status)

    out.is_w1_prompt2h = is_coll and (not dead_vn) and (n_valid > 0) and vn0_gtim and vn1_gtim and all_prompt2h
    out.is_w2_negmirror = is_coll and (not dead_vn) and (n_valid > 0) and vn0_gtim and vn1_gtim and all_negmirror

    gm_q_ok = (
        bool(ev.has_vetogm)
        and (not dead_vn)
        and is_strict_good_timing_status(ev.gm0_status)
        and is_strict_good_timing_status(ev.gm1_status)
        and math.isfinite(ev.gm0_raw_charge) and (ev.gm0_raw_charge >= VETOGM_PROMPT_MIN_RAW_PC)
        and math.isfinite(ev.gm1_raw_charge) and (ev.gm1_raw_charge >= VETOGM_PROMPT_MIN_RAW_PC)
    )
    gm_t_ok = bool(ev.gm_timing_valid) and (
        math.isfinite(ev.gm0_dt_ns) and (abs(ev.gm0_dt_ns) <= VETOGM_PROMPT_DT_ABS_MAX_NS)
        and math.isfinite(ev.gm1_dt_ns) and (abs(ev.gm1_dt_ns) <= VETOGM_PROMPT_DT_ABS_MAX_NS)
    )
    out.is_w3_vetogm_prompt = (
        is_coll and (n_valid > 0) and gm_q_ok and gm_t_ok
        and ((not any_in_emax) or out.is_w1_prompt2h or out.is_w2_negmirror)
    )

    out.is_cr_lowpz_lt70 = is_coll and (n_valid > 0) and all_low_pz
    out.is_vr12_outer = is_coll and (n_valid > 0) and all_vr12_outer

    mask = 0
    if out.is_w1_prompt2h:
        mask |= FLAG_IS_W1_PROMPT2H
    if out.is_w2_negmirror:
        mask |= FLAG_IS_W2_NEGMIRROR
    if out.is_w3_vetogm_prompt:
        mask |= FLAG_IS_W3_VETOGM_PROMPT
    if out.is_cr_lowpz_lt70:
        mask |= FLAG_IS_CR_LOWPZ_LT70
    if out.is_vr12_outer:
        mask |= FLAG_IS_VR12_OUTER
    if out.is_noncoll_valid:
        mask |= FLAG_IS_NONCOLL_VALID
    if out.in_union_emax:
        mask |= FLAG_IN_UNION_EMAX
    out.cr_flags_mask = mask

    # 4. MC, Cosmic, and Unblinded Era-A Data (0 < run <= 17230)
    if ev.is_mc or ev.is_cosmic or (0 < int(ev.run) <= UNBLINDED_MAX_RUN):
        out.blinded = False
        out.reason = "Allowed"
        return out

    # 5. Strict Fail-Closed Firewall for 2025-2026 Data (run > 17230)
    if is_adj:
        out.blinded = True
        out.reason = "AdjacentBcidFailClosed"
        return out
    if not is_coll:
        if is_noncoll:
            out.blinded = False
            out.reason = "Allowed"
        else:
            out.blinded = True
            out.reason = "AdjacentBcidFailClosed"
        return out

    if n_valid == 0:
        out.blinded = True
        out.reason = "NoValidTrackView2526"
        return out

    if out.in_union_emax and not (out.is_w1_prompt2h or out.is_w2_negmirror):
        out.blinded = True
        out.reason = "InUnionEmaxNotPromptOrNegMirror"
        return out

    in_verified_cr = (
        out.is_w1_prompt2h or out.is_w2_negmirror or out.is_w3_vetogm_prompt
        or out.is_cr_lowpz_lt70 or out.is_vr12_outer or (not out.in_union_emax)
    )
    if not in_verified_cr:
        out.blinded = True
        out.reason = "NotInVerifiedCRWhitelist"
        return out

    out.blinded = False
    out.reason = "Allowed"
    return out


def evaluate_and_audit_v32(ev: EventInput7ViewV32, ctr: BlindingAuditCountersV32) -> GuardDecisionV32:
    ctr.n_checked_total += 1
    is_data_2526_or_invalid = (
        (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) <= 0 or int(ev.run) > UNBLINDED_MAX_RUN)
    )
    if is_data_2526_or_invalid:
        ctr.n_checked_data_2526 += 1
    d = evaluate_noredq_blinding_v32(ev)
    if d.bad_bcid_3564:
        ctr.n_bad_bcid_3564 += 1
    if is_data_2526_or_invalid:
        if d.blinded:
            ctr.n_blocked_data_2526 += 1
        else:
            ctr.n_allowed_cr_data_2526 += 1
    return d


def verify_stored_row_safe_v32(
    is_mc: bool,
    run: int,
    stream_tag: int,
    flags_s234: int,
    decision: GuardDecisionV32 | None,
    ctr: BlindingAuditCountersV32,
) -> bool:
    """Fail-closed per-row blinding verification executed strictly BEFORE TTree::Fill."""
    flag_clean_align = (flags_s234 & FLAG_IS_CLEAN_ALIGN_RAW) != 0
    if flag_clean_align and (is_mc or int(run) not in CLEAN_ALIGN_ALLOWED_RUNS):
        if (not is_mc) and (int(run) <= 0 or int(run) > UNBLINDED_MAX_RUN):
            ctr.blinding_leaked_data_2526 += 1
        return False
    if is_mc:
        return True
    if int(run) <= 0:
        ctr.blinding_leaked_data_2526 += 1
        return False
    if int(run) <= UNBLINDED_MAX_RUN:
        return True
    # run > 17230 real Data: STRICTLY stream_tag in {2, 3} AND verified CR!
    if int(stream_tag) not in (2, 3):
        ctr.blinding_leaked_data_2526 += 1
        return False
    bad_bcid = (flags_s234 & FLAG_BAD_BCID_3564) != 0
    flag_is_mc = (flags_s234 & FLAG_IS_MC) != 0
    flag_blinding_leak = (flags_s234 & FLAG_BLINDING_LEAK) != 0
    is_coll = (flags_s234 & FLAG_IS_COLL) != 0
    is_noncoll = (flags_s234 & FLAG_IS_NONCOLL_VALID) != 0
    in_emax = (flags_s234 & FLAG_IN_UNION_EMAX) != 0
    is_w12 = (flags_s234 & (FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
    dead_vn = ((flags_s234 & FLAG_DEAD_VN_HV) != 0) or (int(run) in DEAD_VETONU_HV_RUNS)
    dec_blinded = (decision is not None) and bool(decision.blinded)
    if (
        bad_bcid
        or flag_is_mc
        or flag_clean_align
        or flag_blinding_leak
        or (is_coll == is_noncoll)
        or dec_blinded
        or (dead_vn and is_w12)
        or (is_coll and in_emax and not is_w12)
    ):
        ctr.blinding_leaked_data_2526 += 1
        return False
    return True


def assert_event_matches_dataset_split(dataset_split: str, is_mc: bool, run: int, *, context: str = "") -> None:
    """Fail-closed cross-split separation lock (exits with status code 2 on ANY split violation!)."""
    sp = str(dataset_split or "").strip()
    ctx = f" ({context})" if context else ""
    if sp == "mc_lowp":
        if not is_mc:
            print(f"[FATAL BLINDING LOCK] Non-MC event/job run={run} in --dataset-split mc_lowp{ctx}!", file=sys.stderr)
            sys.exit(2)
    elif sp == "data2224":
        if is_mc or run <= 0 or run > UNBLINDED_MAX_RUN or run == RUN_8248_EXCLUDED:
            print(
                f"[FATAL BLINDING LOCK] Invalid event/job is_mc={is_mc} run={run} in --dataset-split data2224 "
                f"(requires real Data 1..{UNBLINDED_MAX_RUN}, != {RUN_8248_EXCLUDED}){ctx}!",
                file=sys.stderr,
            )
            sys.exit(2)
    elif sp == "raw25_cr":
        if is_mc or run <= UNBLINDED_MAX_RUN:
            print(
                f"[FATAL BLINDING LOCK] Invalid event/job is_mc={is_mc} run={run} in --dataset-split raw25_cr "
                f"(requires real Data run > {UNBLINDED_MAX_RUN}){ctx}!",
                file=sys.stderr,
            )
            sys.exit(2)
    elif sp in ("canary", "clean3st"):
        if is_mc or int(run) not in CLEAN_ALIGN_ALLOWED_RUNS:
            print(
                f"[FATAL BLINDING LOCK] Invalid event/job is_mc={is_mc} run={run} in --dataset-split {sp} "
                f"(requires Commissioning CleanAlignment run in {sorted(CLEAN_ALIGN_ALLOWED_RUNS)}){ctx}!",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        print(f"[FATAL BLINDING LOCK] Unknown/missing --dataset-split {sp!r}{ctx}!", file=sys.stderr)
        sys.exit(2)


def assert_schema_23401_noredq(branch_names: Sequence[str], *, enforce_allowlist: bool = False) -> None:
    """Hard Gate A2/A3 lock for Schema 23401:
      1. Rejects ANY branch containing 'width' outside exact silicon allowlist {cl_width, half_width_u_mm}.
      2. Rejects ALL legacy scintillator charge, raw waveform, and cl_time_bin tokens/aliases.
      3. When enforce_allowlist=True, rejects ANY branch outside canonical SCHEMA_23401_ALLOWED_BRANCHES.
    """
    bad: list[str] = []
    for raw_bn in branch_names:
        bn = str(raw_bn)
        low = bn.lower()
        is_bad = False
        if _TOK_WIDTH in low and low not in _ALLOWED_SILICON_WIDTH_BRANCHES:
            is_bad = True
        if not is_bad and any(tok in low for tok in _FORBIDDEN_SCHEMA23401_TOKENS):
            is_bad = True
        if not is_bad:
            stripped = low.replace(_TOK_NOREDQ, "")
            if _TOK_REDQ in stripped:
                is_bad = True
        if not is_bad and enforce_allowlist and bn not in SCHEMA_23401_ALLOWED_BRANCHES:
            is_bad = True
        if is_bad:
            bad.append(bn)
    if bad:
        raise RuntimeError(f"GATE A2/A3 VIOLATION: forbidden/unexpected branch(es) in Schema 23401 output: {bad}")


def assert_schema_23401_trees_exact(
    audit_branches: Sequence[str],
    wafer_branches: Sequence[str],
    events_branches: Sequence[str],
    *,
    context: str = "",
) -> None:
    """Fail-closed exact 3-tree Schema 23401 completeness + Gate A2/A3 NoRedQ check."""
    au_list = [str(b) for b in audit_branches]
    wf_list = [str(b) for b in wafer_branches]
    ev_list = [str(b) for b in events_branches]
    assert_schema_23401_noredq(au_list + wf_list + ev_list, enforce_allowlist=True)

    ctx = f" ({context})" if context else ""
    for tname, got_set, exp_set in (
        ("s234_run_audit", set(au_list), SCHEMA_23401_RUN_AUDIT_BRANCHES),
        ("s234_wafer_frames", set(wf_list), SCHEMA_23401_WAFER_BRANCHES),
        ("s234_events", set(ev_list), SCHEMA_23401_EVENTS_BRANCHES),
    ):
        missing = sorted(exp_set - got_set)
        extra = sorted(got_set - exp_set)
        if missing or extra:
            raise RuntimeError(
                f"SCHEMA 23401 VIOLATION on {tname}{ctx}: missing={missing}, extra={extra}"
            )


def _to_u8(val: Any) -> int:
    """Convert PyROOT UChar_t / vector<unsigned char> element (1-char str/bytes in ROOT 6.38) or int to uint8 int."""
    if isinstance(val, (bytes, bytearray)):
        return val[0] if len(val) == 1 else int(val)
    if isinstance(val, str):
        return ord(val) if len(val) == 1 else int(val)
    return int(val)


def assert_5way_pl6_conservation(
    trk_coll: Sequence[Any],
    trk_ift_exp_live_wafers: Sequence[Any],
    trk_ift_pl6_state: Sequence[Any],
    trk_ift_pl6_du_mm: Sequence[float],
    trk_ift_pl6_pull: Sequence[float],
    trk_ift_pl6_chi2_road: Sequence[float],
    trk_ift_pl6_meas_chi2: Sequence[float],
    *,
    context: str = "",
) -> tuple[int, int]:
    """Fail-closed Gate D3 exact 5-way Pl0..Pl5 conservation assertion.

    Verifies on 100% of tracks:
      - Flat per-plane arrays have exact length `6 * n_trk`.
      - Every plane state code is in `{0..6}`.
      - `count(p in 0..5 : state[6*i+p] in {2,3,4,5,6}) == trk_ift_exp_live_wafers[i]`.
    Returns `(n_tracks_checked, n_live_planes_total)`.
    """
    n_trk = len(trk_coll)
    ctx = f" ({context})" if context else ""
    if len(trk_ift_exp_live_wafers) != n_trk:
        raise RuntimeError(
            f"GATE D3 VIOLATION{ctx}: len(trk_ift_exp_live_wafers)={len(trk_ift_exp_live_wafers)} != n_trk={n_trk}"
        )
    exp_len = 6 * n_trk
    for nm, seq in (
        ("trk_ift_pl6_state", trk_ift_pl6_state),
        ("trk_ift_pl6_du_mm", trk_ift_pl6_du_mm),
        ("trk_ift_pl6_pull", trk_ift_pl6_pull),
        ("trk_ift_pl6_chi2_road", trk_ift_pl6_chi2_road),
        ("trk_ift_pl6_meas_chi2", trk_ift_pl6_meas_chi2),
    ):
        if len(seq) != exp_len:
            raise RuntimeError(f"GATE D3 VIOLATION{ctx}: len({nm})={len(seq)} != 6*n_trk={exp_len}")

    n_live_tot = 0
    for i_trk in range(n_trk):
        exp_live = _to_u8(trk_ift_exp_live_wafers[i_trk])
        if exp_live > 6:
            raise RuntimeError(f"GATE D3 VIOLATION{ctx}: trk[{i_trk}] exp_live={exp_live} > 6")
        base = 6 * i_trk
        n_live_5way = 0
        for p in range(6):
            st = _to_u8(trk_ift_pl6_state[base + p])
            if st not in PL6_VALID_STATES:
                raise RuntimeError(
                    f"GATE D3 VIOLATION{ctx}: trk[{i_trk}] pl={p} invalid state code {st} (expected 0..6)"
                )
            if st in PL6_LIVE_5WAY_STATES:
                n_live_5way += 1
        if n_live_5way != exp_live:
            states_dbg = [_to_u8(trk_ift_pl6_state[base + p]) for p in range(6)]
            raise RuntimeError(
                f"GATE D3 5-WAY CONSERVATION VIOLATION{ctx}: trk[{i_trk}] "
                f"count(state in 2..6)={n_live_5way} != trk_ift_exp_live_wafers={exp_live} (states={states_dbg})"
            )
        n_live_tot += n_live_5way
    return n_trk, n_live_tot


def assert_192_wafer_frames_complete(
    wafers_by_key: dict[tuple[int, int], set[int]],
    station_counts_by_key: dict[tuple[int, int], dict[int, int]],
    *,
    allow_empty: bool = False,
    context: str = "",
) -> int:
    """Fail-closed 192-wafer completeness check across all `(config_id, run_iov_id)` keys."""
    ctx = f" ({context})" if context else ""
    if not wafers_by_key:
        if allow_empty:
            return 0
        raise RuntimeError(f"WAFER FRAME CHECK FAILED{ctx}: zero wafer-frame rows found!")
    expected_hashes = set(range(EXPECTED_WAFERS_PER_IOV))
    total_checked = 0
    for (cfg_id, iov_id), hset in sorted(wafers_by_key.items()):
        if len(hset) != EXPECTED_WAFERS_PER_IOV or hset != expected_hashes:
            missing = sorted(expected_hashes - hset)
            extra = sorted(hset - expected_hashes)
            raise RuntimeError(
                f"WAFER FRAME CHECK FAILED{ctx} for (config_id={cfg_id}, run_iov_id={iov_id}): "
                f"n_unique={len(hset)} (expected {EXPECTED_WAFERS_PER_IOV}), "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )
        sc = station_counts_by_key.get((cfg_id, iov_id), {})
        for st_idx in range(4):
            if sc.get(st_idx, 0) != WAFERS_PER_STATION:
                raise RuntimeError(
                    f"WAFER FRAME CHECK FAILED{ctx} for (config_id={cfg_id}, run_iov_id={iov_id}): "
                    f"station {st_idx} has {sc.get(st_idx, 0)} wafers (expected {WAFERS_PER_STATION})"
                )
        total_checked += len(hset)
    return total_checked


def compute_uid64(dataset_id: int, file_seq: int, entry_idx: int) -> int:
    if dataset_id < 0 or dataset_id >= (1 << 16):
        raise ValueError(f"dataset_id out of 16-bit range: {dataset_id}")
    if file_seq < 0 or file_seq >= (1 << 18):
        raise ValueError(f"file_seq out of 18-bit range: {file_seq}")
    if entry_idx < 0 or entry_idx >= (1 << 26):
        raise ValueError(f"entry_idx out of 26-bit range: {entry_idx}")
    return (int(dataset_id) << 44) | (int(file_seq) << 26) | int(entry_idx)


def infer_era_id(run: int, is_mc: bool, geom: str = "") -> int:
    if not is_mc:
        if run < 10000:
            return 0
        if run < 14000:
            return 1
        if run <= UNBLINDED_MAX_RUN:
            return 2 if (CALONU_RUN_MIN <= run <= CALONU_RUN_MAX) else 3
        return 4
    g = geom.strip()
    if g == "TI12MCCaloNu":
        return 2
    if g == "TI12MC03":
        return 0
    return 1


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s234.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_json_or_gz(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required --target-meta-json file: {path}")
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _load_meta_unified(
    path: Path, default_run: int = 0
) -> tuple[list[dict[str, Any]] | None, dict[tuple[int, int], dict[str, Any]]]:
    raw = _read_json_or_gz(path)
    if isinstance(raw, dict) and isinstance(raw.get("events_ordered"), list):
        ordered = []
        for idx, item in enumerate(raw["events_ordered"]):
            if not isinstance(item, dict):
                raise ValueError(f"Malformed events_ordered[{idx}] in {path}")
            ordered.append(dict(item))
        return ordered, {}

    out: dict[tuple[int, int], dict[str, Any]] = {}
    top_run = int(raw.get("run", default_run)) if isinstance(raw, dict) else int(default_run)
    src = raw["events"] if (isinstance(raw, dict) and "events" in raw) else raw
    if isinstance(src, dict):
        for k, v in src.items():
            if not isinstance(v, dict):
                continue
            ks = str(k).strip()
            if ":" in ks:
                r_s, e_s = ks.split(":", 1)
                if r_s.lstrip("-").isdigit() and e_s.lstrip("-").isdigit():
                    r_val, e_val = int(r_s), int(e_s)
                    if "run" in v and int(v["run"]) != r_val:
                        raise ValueError(f"Metadata run mismatch for key {ks!r}: dict run={v['run']}")
                    out[(r_val, e_val)] = dict(v)
                    continue
            if ks.lstrip("-").isdigit():
                e_val = int(ks)
                r_val = int(v["run"]) if ("run" in v and v["run"] is not None) else top_run
                out[(r_val, e_val)] = dict(v)
    return None, out


# ---------------------------------------------------------------------------
# 3. Genuine Per-View Calibrated Timing + 7-View RAM Blinding (Schema 23401)
# ---------------------------------------------------------------------------

def _project_xy(x: float, y: float, z: float, tx: float, ty: float, z_tgt: float) -> tuple[float, float]:
    if not all(math.isfinite(v) for v in (x, y, z, tx, ty)):
        return (NAN, NAN)
    dz = z_tgt - z
    return (x + tx * dz, y + ty * dz)


def _extract_lead_views_and_timing_s234(
    run: int,
    trk_coll: Sequence[Any],
    trk_rank: Sequence[Any],
    trk_px0: Sequence[float],
    trk_py0: Sequence[float],
    trk_pz0: Sequence[float],
    trk_x0: Sequence[float],
    trk_y0: Sequence[float],
    trk_z0: Sequence[float],
    trk_r_max_s123: Sequence[float],
    trk_r_max_all: Sequence[float],
    trk_s1_x: Sequence[float],
    trk_s1_y: Sequence[float],
    trk_s1_tx: Sequence[float],
    trk_s1_ty: Sequence[float],
    trk_ift_mid_x: Sequence[float],
    trk_ift_mid_y: Sequence[float],
    trk_ift_mid_tx: Sequence[float],
    trk_ift_mid_ty: Sequence[float],
    trk_ift_mid_r: Sequence[float],
    meta: dict[str, Any] | None,
    timing_cal: Any | None,
    raw_delay_fn: Any | None,
    gm_delay_fn: Any | None,
    *,
    z_ift_mid_mm: float = DEFAULT_Z_IFT_NOM_MM,
) -> tuple[tuple[TrackViewV32, ...], bool, float, float]:
    """Build TrackViewV32[0..6] from Schema 23401 collections (`0..4`: 3ST, 4ST_Fwd, 4ST_Bwd, 4ST_Bi, Orig_4ST)."""
    views = [TrackViewV32() for _ in range(NUM_TRACK_VIEWS)]
    counts = [0] * NUM_TRACK_VIEWS

    pmt_status = meta.get("pmt_status") if meta else None
    pmt_bcid = meta.get("pmt_bcid") if meta else None
    pmt_trig = meta.get("pmt_trig") if meta else None
    pmt_loc = meta.get("pmt_loc") if meta else None
    pmt_q_raw = meta.get("pmt_q_raw") if meta else None
    gm_status = meta.get("gm_status") if meta else None
    gm_loc = meta.get("gm_loc") if meta else None
    gm_trig = meta.get("gm_trig") if meta else None
    has_raw_pmt = (
        isinstance(pmt_status, list) and len(pmt_status) >= 14
        and isinstance(pmt_bcid, list) and len(pmt_bcid) >= 14
        and isinstance(pmt_trig, list) and len(pmt_trig) >= 14
        and isinstance(pmt_loc, list) and len(pmt_loc) >= 12
        and isinstance(pmt_q_raw, list) and len(pmt_q_raw) >= 14
    )

    raw_d0, raw_d1 = NAN, NAN
    if has_raw_pmt and raw_delay_fn is not None:
        raw_d0, raw_d1 = raw_delay_fn(pmt_status, pmt_loc, run, pmt_trig=pmt_trig, timing_cal=timing_cal)

    best_anc = (-1, NAN, NAN, NAN)

    for idx in range(len(trk_coll)):
        cid = _to_u8(trk_coll[idx])
        if cid >= 5:
            continue
        counts[cid] += 1
        if _to_u8(trk_rank[idx]) != 0:
            continue

        px0, py0, pz0 = float(trk_px0[idx]), float(trk_py0[idx]), float(trk_pz0[idx])
        x0, y0, z0 = float(trk_x0[idx]), float(trk_y0[idx]), float(trk_z0[idx])
        rmax_s123 = float(trk_r_max_s123[idx])
        rmax_all = float(trk_r_max_all[idx])

        good_p = math.isfinite(px0) and math.isfinite(py0) and math.isfinite(pz0) and pz0 > 1.0e-6
        tx0 = (px0 / pz0) if good_p else NAN
        ty0 = (py0 / pz0) if good_p else NAN
        theta_mrad = (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if good_p else NAN

        s1x, s1y = float(trk_s1_x[idx]), float(trk_s1_y[idx])
        s1tx, s1ty = float(trk_s1_tx[idx]), float(trk_s1_ty[idx])
        s1_ok = all(_is_finite_phys_coord(v) for v in (s1x, s1y)) and math.isfinite(s1tx) and math.isfinite(s1ty)

        mx, my = float(trk_ift_mid_x[idx]), float(trk_ift_mid_y[idx])
        mtx, mty = float(trk_ift_mid_tx[idx]), float(trk_ift_mid_ty[idx])
        mr = float(trk_ift_mid_r[idx])
        mid_ok = all(_is_finite_phys_coord(v) for v in (mx, my)) and math.isfinite(mtx) and math.isfinite(mty)

        if s1_ok:
            xy_trig = _project_xy(s1x, s1y, Z_S1_REF_MM, s1tx, s1ty, Z_TRIG_MM)
            xy_ps1 = _project_xy(s1x, s1y, Z_S1_REF_MM, s1tx, s1ty, Z_PS1_MM)
            xy_ps2 = _project_xy(s1x, s1y, Z_S1_REF_MM, s1tx, s1ty, Z_PS2_MM)
        elif good_p and math.isfinite(z0) and _is_finite_phys_coord(x0) and _is_finite_phys_coord(y0):
            xy_trig = _project_xy(x0, y0, z0, tx0, ty0, Z_TRIG_MM)
            xy_ps1 = _project_xy(x0, y0, z0, tx0, ty0, Z_PS1_MM)
            xy_ps2 = _project_xy(x0, y0, z0, tx0, ty0, Z_PS2_MM)
        else:
            xy_trig = (NAN, NAN)
            xy_ps1 = (NAN, NAN)
            xy_ps2 = (NAN, NAN)

        r_ift = mr if _is_finite_phys_coord(mr) else NAN
        if mid_ok:
            if not math.isfinite(r_ift):
                r_ift = math.hypot(mx, my)
            xy_vn = _project_xy(mx, my, z_ift_mid_mm, mtx, mty, Z_VN_MM)
            xy_v1 = _project_xy(mx, my, z_ift_mid_mm, mtx, mty, Z_V1_MM)
            xy_v2 = _project_xy(mx, my, z_ift_mid_mm, mtx, mty, Z_V2_MM)
        elif good_p and math.isfinite(z0) and _is_finite_phys_coord(x0) and _is_finite_phys_coord(y0):
            if not math.isfinite(r_ift):
                xy_i = _project_xy(x0, y0, z0, tx0, ty0, z_ift_mid_mm)
                if math.isfinite(xy_i[0]) and math.isfinite(xy_i[1]):
                    r_ift = math.hypot(xy_i[0], xy_i[1])
            xy_vn = _project_xy(x0, y0, z0, tx0, ty0, Z_VN_MM)
            xy_v1 = _project_xy(x0, y0, z0, tx0, ty0, Z_V1_MM)
            xy_v2 = _project_xy(x0, y0, z0, tx0, ty0, Z_V2_MM)
        else:
            xy_vn = (NAN, NAN)
            xy_v1 = (NAN, NAN)
            xy_v2 = (NAN, NAN)

        r_vn = math.hypot(xy_vn[0], xy_vn[1]) if (math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1])) else NAN

        has_cal, v_dn, v_vn0, dt0, v_vn1, dt1 = False, False, False, NAN, False, NAN
        if has_raw_pmt and timing_cal is not None and timing_cal.has_run(run):
            plane_xy = (xy_vn, xy_v1, xy_v2, xy_trig, xy_ps1, xy_ps2)
            cal_res = timing_cal.calibrate_view(
                run, pmt_status, pmt_bcid, pmt_trig, pmt_q_raw, plane_xy, return_anchor_info=True
            )
            has_cal, v_dn, v_vn0, dt0, v_vn1, dt1 = cal_res[:6]
            if not (math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1])):
                v_vn0, dt0, v_vn1, dt1 = False, NAN, False, NAN
            if (
                bool(v_dn)
                and best_anc[0] < 0
                and int(cal_res[6]) >= 0
                and all(math.isfinite(float(cal_res[k])) for k in (7, 8, 9))
            ):
                best_anc = (int(cal_res[6]), float(cal_res[7]), float(cal_res[8]), float(cal_res[9]))

        views[cid] = TrackViewV32(
            valid=True,
            long_tracks=counts[cid],
            pz0_gev=pz0,
            r_max_s123_mm=rmax_s123,
            r_max_all_mm=rmax_all,
            r_ift_mm=r_ift,
            r_vn_mm=r_vn,
            theta_mrad=theta_mrad,
            has_calibrated_time=bool(has_cal),
            valid_down_ref=bool(v_dn),
            valid_vn0_cal=bool(v_vn0),
            dt0_ns=float(dt0),
            valid_vn1_cal=bool(v_vn1),
            dt1_ns=float(dt1),
            raw_delay0_ns=float(raw_d0),
            raw_delay1_ns=float(raw_d1),
        )

    for vidx in range(NUM_TRACK_VIEWS):
        if counts[vidx] > 0:
            views[vidx].long_tracks = counts[vidx]

    gm_tim_valid = False
    gm0_dt, gm1_dt = NAN, NAN
    if (
        has_raw_pmt
        and gm_delay_fn is not None
        and isinstance(gm_status, list) and len(gm_status) >= 2
        and isinstance(gm_loc, list) and len(gm_loc) >= 2
    ):
        gm0_dt, gm1_dt = gm_delay_fn(
            pmt_status, pmt_loc, gm_status, gm_loc,
            run=run, pmt_trig=pmt_trig, gm_trig=gm_trig, timing_cal=timing_cal,
            anc_ch=best_anc[0], anc_trig=best_anc[1], anc_tcal=best_anc[2], down_t0=best_anc[3],
        )
        gm_tim_valid = math.isfinite(gm0_dt) and math.isfinite(gm1_dt)

    return tuple(views), gm_tim_valid, gm0_dt, gm1_dt


# ---------------------------------------------------------------------------
# 4. Empty Schema 23401 Vault Writer & Scratch xAOD Hygiene
# ---------------------------------------------------------------------------

def _assert_zero_xaods_and_clean_scratch(out_root: Path, scratch_dir: str = "") -> int:
    """Ensure ZERO xAOD files exist in output EOS dir; delete any temporary scratch xAODs if requested."""
    if out_root.parent.is_dir():
        stray_out = [p for p in out_root.parent.glob("*xAOD*.root") if p.is_file()]
        if stray_out:
            raise RuntimeError(f"ZERO-XAOD VIOLATION in output dir {out_root.parent}: {stray_out[:5]}")
    n_removed = 0
    if scratch_dir.strip():
        sdir = Path(scratch_dir.strip())
        if sdir.is_dir():
            for p in list(sdir.rglob("*xAOD*.root")):
                if p.is_file() or p.is_symlink():
                    p.unlink()
                    n_removed += 1
            leftover = list(sdir.rglob("*xAOD*.root"))
            if leftover:
                raise RuntimeError(f"ZERO-XAOD CLEANUP FAILED in scratch {sdir}: {leftover[:5]}")
    return n_removed


def _write_empty_vault_s234(out_root: Path) -> None:
    """Write a valid 0-row Schema 23401 ZSTD-9 ROOT file for zero-match sub-shards."""
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".{out_root.name}.{os.getpid()}.s234.tmp")
    tf = None
    try:
        tf = ROOT.TFile.Open(str(tmp_root), "RECREATE")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"Failed to create empty Stage 234 vault: {tmp_root}")
        tf.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf.SetCompressionLevel(9)

        b_u32 = array.array("I", [0])
        b_u16 = array.array("H", [0])
        b_u8 = array.array("B", [0])
        b_i8 = array.array("b", [0])
        b_i32 = array.array("i", [0])
        b_u64 = array.array("Q", [0])
        b_f1 = array.array("f", [0.0])
        b_d1 = array.array("d", [0.0])
        b_d3 = array.array("d", [0.0, 0.0, 0.0])
        b_u16_6 = array.array("H", [0, 0, 0, 0, 0, 0])
        s_dummy = ROOT.std.string("")

        t_au = ROOT.TTree("s234_run_audit", "Stage 234 Run Startup Audit (Schema 23401)")
        t_au.Branch("schema_version", b_u32, "schema_version/i")
        t_au.Branch("config_id", b_u16, "config_id/s")
        t_au.Branch("config_name", s_dummy)
        t_au.Branch("run_iov_id", b_u32, "run_iov_id/i")
        t_au.Branch("dz_geo_expected_mm", b_d1, "dz_geo_expected_mm/D")
        t_au.Branch("dz_geo_measured_mm", b_d1, "dz_geo_measured_mm/D")
        t_au.Branch("geom_lib_path", s_dummy)
        t_au.Branch("is_stock_92edaf0d_geom_lib", b_u8, "is_stock_92edaf0d_geom_lib/b")
        t_au.Branch("ift_env_margin_mm", b_f1, "ift_env_margin_mm/F")
        t_au.Branch("preref_shadow_enabled", b_u8, "preref_shadow_enabled/b")
        t_au.Branch("cond_summary_active", b_u8, "cond_summary_active/b")
        t_au.Branch("n_dead_ift_wafers", b_u16, "n_dead_ift_wafers/s")
        t_au.Branch("n_bad_ift_strips", b_u32, "n_bad_ift_strips/i")
        t_au.Branch("n_events_dumped", b_u64, "n_events_dumped/l")
        t_au.Branch("n_3st_extrap_ok", b_u64, "n_3st_extrap_ok/l")
        t_au.Branch("n_3st_extrap_fail", b_u64, "n_3st_extrap_fail/l")

        t_wf = ROOT.TTree("s234_wafer_frames", "Stage 234 192-Wafer Frames (Schema 23401)")
        t_wf.Branch("config_id", b_u16, "config_id/s")
        t_wf.Branch("run_iov_id", b_u32, "run_iov_id/i")
        t_wf.Branch("wafer_hash", b_u16, "wafer_hash/s")
        t_wf.Branch("station", b_u8, "station/b")
        t_wf.Branch("layer", b_u8, "layer/b")
        t_wf.Branch("phi_mod", b_u8, "phi_mod/b")
        t_wf.Branch("eta_mod", b_i8, "eta_mod/B")
        t_wf.Branch("side", b_u8, "side/b")
        t_wf.Branch("wafer_id64", b_u64, "wafer_id64/l")
        t_wf.Branch("def_center_f", b_d3, "def_center_f[3]/D")
        t_wf.Branch("center_f", b_d3, "center_f[3]/D")
        t_wf.Branch("u_hat_f", b_d3, "u_hat_f[3]/D")
        t_wf.Branch("v_hat_f", b_d3, "v_hat_f[3]/D")
        t_wf.Branch("n_hat_f", b_d3, "n_hat_f[3]/D")
        t_wf.Branch("half_width_u_mm", b_f1, "half_width_u_mm/F")
        t_wf.Branch("half_length_v_mm", b_f1, "half_length_v_mm/F")
        t_wf.Branch("pitch_mm", b_f1, "pitch_mm/F")
        t_wf.Branch("wafer_is_good", b_u8, "wafer_is_good/b")

        t_ev = ROOT.TTree("s234_events", "Stage 234 GeoModel Tracking Tomography Events (Schema 23401)")
        t_ev.Branch("uid64", b_u64, "uid64/l")
        t_ev.Branch("event_id", b_u64, "event_id/l")
        t_ev.Branch("run", b_u32, "run/i")
        t_ev.Branch("dataset_id", b_u16, "dataset_id/s")
        t_ev.Branch("config_id", b_u16, "config_id/s")
        t_ev.Branch("is_mc", b_u8, "is_mc/b")
        t_ev.Branch("sample_kind", b_u8, "sample_kind/b")
        t_ev.Branch("stream_tag", b_u8, "stream_tag/b")
        t_ev.Branch("era_id", b_u8, "era_id/b")
        t_ev.Branch("run_iov_id", b_u32, "run_iov_id/i")
        t_ev.Branch("dz_geo_mm", b_f1, "dz_geo_mm/F")
        t_ev.Branch("flags_s234", b_u32, "flags_s234/i")
        t_ev.Branch("event_weight", b_d1, "event_weight/D")
        t_ev.Branch("mc_truth_p_gev", b_f1, "mc_truth_p_gev/F")
        t_ev.Branch("mc_truth_q", b_i8, "mc_truth_q/B")
        t_ev.Branch("mc_truth_tx", b_f1, "mc_truth_tx/F")
        t_ev.Branch("mc_truth_ty", b_f1, "mc_truth_ty/F")
        t_ev.Branch("mc_truth_pdg", b_i32, "mc_truth_pdg/I")
        t_ev.Branch("n_cl_st0_total", b_u16, "n_cl_st0_total/s")
        t_ev.Branch("n_cl_st0_pl6", b_u16_6, "n_cl_st0_pl6[6]/s")
        t_ev.Branch("n_cl_s123_total", b_u16, "n_cl_s123_total/s")

        v_uc = ROOT.std.vector("unsigned char")()
        v_ch = ROOT.std.vector("char")()
        v_us = ROOT.std.vector("unsigned short")()
        v_sh = ROOT.std.vector("short")()
        v_ui = ROOT.std.vector("unsigned int")()
        v_i = ROOT.std.vector("int")()
        v_f = ROOT.std.vector("float")()
        v_d = ROOT.std.vector("double")()

        for bn, vec in (
            ("trk_coll", v_uc), ("trk_rank", v_uc), ("trk_charge", v_ch), ("trk_is_fwd", v_ch),
            ("trk_is_refit_fallback", v_uc),
            ("trk_n_meas", v_us), ("trk_n_layers", v_uc), ("trk_hit_set", v_ui),
            ("trk_st0_plane6_mask", v_uc), ("trk_st0_layer3_mask", v_uc),
            ("trk_n_hits_st0", v_uc), ("trk_n_hits_st1", v_uc), ("trk_n_hits_st2", v_uc), ("trk_n_hits_st3", v_uc),
            ("trk_tsos_holes_st0", v_uc), ("trk_tsos_holes_st1", v_uc), ("trk_tsos_holes_st2", v_uc), ("trk_tsos_holes_st3", v_uc),
            ("trk_tsos_outliers_st0", v_uc), ("trk_tsos_outliers_st1", v_uc), ("trk_tsos_outliers_st2", v_uc), ("trk_tsos_outliers_st3", v_uc),
            ("trk_preref_matched", v_uc), ("trk_preref_st0_n_outliers", v_uc), ("trk_preref_st123_n_outliers", v_uc),
            ("trk_preref_st0_n_holes", v_uc), ("trk_preref_st0_out_plane6_mask", v_uc), ("trk_preref_st0_max_out_chi2", v_f),
            ("trk_st0_n_meas_chi2_gt9", v_uc), ("trk_st0_n_meas_chi2_gt16", v_uc), ("trk_st0_n_meas_chi2_gt25", v_uc),
            ("trk_p0", v_f), ("trk_px0", v_f), ("trk_py0", v_f), ("trk_pz0", v_f),
            ("trk_x0", v_f), ("trk_y0", v_f), ("trk_z0", v_f),
            ("trk_r_max_s123", v_f), ("trk_r_max_all", v_f),
            ("trk_s1_x", v_f), ("trk_s1_y", v_f), ("trk_s1_tx", v_d), ("trk_s1_ty", v_d),
            ("trk_s1_qop", v_d), ("trk_s1_p", v_f), ("trk_s1_qop_err", v_f), ("trk_cov_pd", v_uc),
            ("trk_chi2", v_f), ("trk_ndof", v_f), ("trk_chi2_ndf", v_f),
            ("trk_chi2_st0", v_f), ("trk_chi2_st1", v_f), ("trk_chi2_st2", v_f), ("trk_chi2_st3", v_f),
            ("trk_pair_3st_idx", v_sh), ("trk_shared_s123", v_uc),
            ("trk_delta_chi2_43", v_f), ("trk_delta_qop_43", v_d), ("trk_fwd_bwd_exact_24match", v_uc),
            ("trk_ift_mid_x", v_f), ("trk_ift_mid_y", v_f), ("trk_ift_mid_tx", v_f), ("trk_ift_mid_ty", v_f), ("trk_ift_mid_r", v_f),
            ("trk_ift_zone", v_uc),
            ("trk_ift_exp_wafers", v_uc), ("trk_ift_exp_live_wafers", v_uc), ("trk_ift_exp_live_fid1mm", v_uc),
            ("trk_ift_exp_plane6_mask", v_uc), ("trk_ift_dead_plane6_mask", v_uc), ("trk_ift_bondgap_plane6_mask", v_uc),
            ("trk_ift_geo_holes", v_uc), ("trk_ift_geo_holes_with_cl", v_uc),
            ("trk_ift_unatt_road5mm", v_uc), ("trk_ift_unatt_road10mm", v_uc),
            ("trk_ift_unatt_chi2_lt25", v_uc), ("trk_ift_unatt_chi2_25_100", v_uc), ("trk_ift_unatt_chi2_ge100", v_uc),
            ("trk_ift_pl6_state", v_uc), ("trk_ift_pl6_du_mm", v_f), ("trk_ift_pl6_pull", v_f),
            ("trk_ift_pl6_chi2_road", v_f), ("trk_ift_pl6_meas_chi2", v_f),
            ("trk_truth_bc_s123", v_i), ("trk_truth_pdg_s123", v_i), ("trk_truth_bc_st0", v_i),
            ("trk_truth_pur_s123", v_f), ("trk_truth_pur_st0", v_f), ("trk_truth_p_gev", v_f), ("trk_truth_q", v_ch),
        ):
            t_ev.Branch(bn, vec)

        assert_schema_23401_trees_exact(
            [b.GetName() for b in t_au.GetListOfBranches()],
            [b.GetName() for b in t_wf.GetListOfBranches()],
            [b.GetName() for b in t_ev.GetListOfBranches()],
            context="empty_vault_s234",
        )
        t_au.Write("", ROOT.TObject.kOverwrite)
        t_wf.Write("", ROOT.TObject.kOverwrite)
        t_ev.Write("", ROOT.TObject.kOverwrite)
        tf.Close()
        tf = None
        os.replace(tmp_root, out_root)
    except BaseException:
        if tf is not None:
            tf.Close()
        if tmp_root.exists():
            tmp_root.unlink()
        raise


# ---------------------------------------------------------------------------
# 5. Main Stage 234 Worker Compaction Pipeline
# ---------------------------------------------------------------------------

def compact_s234_vault_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Run Schema 23401 compaction, 192-wafer + 5-way Pl0..Pl5 checks, NoRedQBlindingGuard-v3.2 & atomic ZSTD-9 output."""
    t0 = time.monotonic()
    out_root = Path(args.out_root)
    out_json = Path(args.out_json)
    is_mc = bool(args.is_mc)
    run_arg = int(args.run)
    dataset_split = str(args.dataset_split)
    is_clean_align_split = dataset_split in ("canary", "clean3st")
    if not math.isfinite(float(args.dz_geo_mm)):
        raise ValueError(f"Non-finite --dz-geo-mm: {args.dz_geo_mm!r}")

    # Fail-closed split lock up front (exits 2 on ANY split violation!)
    if run_arg != 0 or args.write_empty_shard or dataset_split == "mc_lowp" or is_clean_align_split or is_mc:
        assert_event_matches_dataset_split(
            dataset_split, is_mc, run_arg, context=f"job_id={args.job_id}"
        )

    if dataset_split == "raw25_cr" and int(args.stream_tag) not in (2, 3):
        print(
            f"[FATAL BLINDING LOCK] --dataset-split raw25_cr requires --stream-tag in (2, 3), "
            f"got {args.stream_tag}!",
            file=sys.stderr,
        )
        sys.exit(2)

    if is_clean_align_split:
        if int(args.stream_tag) != STREAM_TAG_CLEAN_ALIGN:
            print(
                f"[FATAL BLINDING LOCK] {dataset_split} requires --stream-tag {STREAM_TAG_CLEAN_ALIGN}, "
                f"got {args.stream_tag}!",
                file=sys.stderr,
            )
            sys.exit(2)
        if int(args.sample_kind) != SAMPLE_KIND_CLEAN_ALIGN:
            print(
                f"[FATAL BLINDING LOCK] {dataset_split} requires --sample-kind {SAMPLE_KIND_CLEAN_ALIGN}, "
                f"got {args.sample_kind}!",
                file=sys.stderr,
            )
            sys.exit(2)
    elif int(args.stream_tag) == STREAM_TAG_CLEAN_ALIGN:
        print(
            f"[FATAL BLINDING LOCK] --stream-tag {STREAM_TAG_CLEAN_ALIGN} (CleanAlignment) is forbidden "
            f"for --dataset-split {dataset_split!r}!",
            file=sys.stderr,
        )
        sys.exit(2)

    n_scratch_xaods_cleaned = _assert_zero_xaods_and_clean_scratch(out_root, str(args.scratch_dir or ""))

    if args.write_empty_shard:
        _write_empty_vault_s234(out_root)
        audit = {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "guard_version": GUARD_VERSION,
            "dataset_split": dataset_split,
            "job_id": str(args.job_id),
            "config_id": int(args.config_id),
            "config_name": str(args.config_name),
            "dz_geo_mm": float(args.dz_geo_mm),
            "max_dz_geo_err_mm": 0.0,
            "is_stock_92edaf0d_geom_lib_values": [],
            "run": run_arg,
            "is_mc": is_mc,
            "dataset_id": int(args.dataset_id),
            "file_seq": int(args.file_seq),
            "sample_kind": int(args.sample_kind),
            "n_run_audit_rows": 0,
            "n_wafer_frames": 0,
            "n_wafer_iovs": 0,
            "n_in": 0,
            "n_out": 0,
            "n_events_raw": 0,
            "n_written": 0,
            "n_tracks_checked_5way": 0,
            "n_live_planes_checked_5way": 0,
            "five_way_conservation_verified": True,
            "wafer_192_verified": True,
            "n_checked_total": 0,
            "n_checked_data_2526": 0,
            "n_bad_bcid_3564": 0,
            "n_blinded_dropped": 0,
            "n_blocked_data_2526": 0,
            "n_allowed_cr_data_2526": 0,
            "n_sr_events": 0,
            "data_2526_sr_rows": 0,
            "blinding_leaked_data_2526": 0,
            "noredq_schema_verified": True,
            "zero_xaods_on_eos": True,
            "n_scratch_xaods_cleaned": n_scratch_xaods_cleaned,
            "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
            "cpu_s": round(float(args.cpu_s), 3),
        }
        _write_json_atomic(out_json, audit)
        return audit

    raw_path = Path(args.in_raw_root)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw Stage 234 Athena ROOT input: {raw_path}")

    meta_arg = str(args.target_meta_json or "").strip()
    if dataset_split == "raw25_cr" and not meta_arg:
        raise FileNotFoundError(
            "FAIL-CLOSED BLINDING LOCK: --dataset-split raw25_cr REQUIRES --target-meta-json "
            "(raw PMT/timing + BCID metadata for independent NoRedQBlindingGuard-v3.2 RAM firewall)!"
        )
    ev_meta_map: dict[tuple[int, int], dict[str, Any]] = {}
    ev_meta_ordered: list[dict[str, Any]] | None = None
    if meta_arg:
        ev_meta_ordered, ev_meta_map = _load_meta_unified(Path(meta_arg), default_run=run_arg)

    # Load WorkerTimingCalibrator for genuine per-view calibrated timing on raw25_cr / data2224
    timing_cal = None
    raw_delay_fn = None
    gm_delay_fn = None
    if (not is_mc) and (not is_clean_align_split):
        from s231_worker_compact_shard import (
            WorkerTimingCalibrator,
            compute_conservative_raw_delays,
            compute_vetogm_raw_delays,
        )
        raw_delay_fn = compute_conservative_raw_delays
        gm_delay_fn = compute_vetogm_raw_delays
        calib_arg = str(args.calib_dir or "").strip()
        if calib_arg:
            cdir = Path(calib_arg)
            for req_fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
                if not (cdir / req_fn).is_file():
                    raise FileNotFoundError(
                        f"FAIL-CLOSED CALIB CHECK: --calib-dir={cdir} missing required {req_fn}"
                    )
            timing_cal = WorkerTimingCalibrator(cdir)

    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    in_f = ROOT.TFile.Open(str(raw_path), "READ")
    if not in_f or in_f.IsZombie():
        raise RuntimeError(f"Failed to open raw Stage 234 ROOT file: {raw_path}")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".{out_root.name}.{os.getpid()}.s234.tmp")

    ctr = BlindingAuditCountersV32()
    n_au_out = 0
    n_wf_out = 0
    n_raw_ev = 0
    n_written = 0
    n_sr_written = 0
    n_trk_5way = 0
    n_live_5way = 0
    n_wafer_iovs = 0
    max_dz_geo_err_mm = 0.0
    is_stock_lib_vals: set[int] = set()

    try:
        for req_tree in ("s234_run_audit", "s234_wafer_frames", "s234_events"):
            if not in_f.GetKey(req_tree):
                raise RuntimeError(f"Missing required Schema 23401 tree {req_tree!r} in {raw_path}")
        in_au = in_f.Get("s234_run_audit")
        in_wf = in_f.Get("s234_wafer_frames")
        in_ev = in_f.Get("s234_events")
        if not in_au or not in_wf or not in_ev:
            raise RuntimeError(f"Failed to load Schema 23401 trees from {raw_path}")

        assert_schema_23401_trees_exact(
            [b.GetName() for b in in_au.GetListOfBranches()],
            [b.GetName() for b in in_wf.GetListOfBranches()],
            [b.GetName() for b in in_ev.GetListOfBranches()],
            context=f"input:{raw_path.name}",
        )

        out_f = ROOT.TFile.Open(str(tmp_root), "RECREATE")
        if not out_f or out_f.IsZombie():
            raise RuntimeError(f"Failed to create compacted Stage 234 ROOT file: {tmp_root}")
        try:
            out_f.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
            out_f.SetCompressionLevel(9)

            # 1. Validate & copy s234_run_audit
            out_au = in_au.CloneTree(0)
            out_au.SetAutoSave(0)
            n_au_in = int(in_au.GetEntries())
            if n_au_in <= 0:
                raise RuntimeError(f"FAIL-CLOSED RUN AUDIT: s234_run_audit has 0 rows in {raw_path}")
            for i in range(n_au_in):
                in_au.GetEntry(i)
                sv = int(in_au.schema_version)
                if sv != SCHEMA_VERSION:
                    raise RuntimeError(f"SCHEMA VERSION MISMATCH in s234_run_audit: got {sv}, expected {SCHEMA_VERSION}")
                au_cfg_id = int(in_au.config_id)
                if au_cfg_id != int(args.config_id):
                    raise RuntimeError(
                        f"CONFIG_ID MISMATCH in s234_run_audit: tree config_id={au_cfg_id} != CLI --config-id={int(args.config_id)}"
                    )
                if str(args.config_name).strip() and str(in_au.config_name) != str(args.config_name).strip():
                    raise RuntimeError(
                        f"CONFIG_NAME MISMATCH in s234_run_audit: tree config_name={str(in_au.config_name)!r} "
                        f"!= CLI --config-name={str(args.config_name).strip()!r}"
                    )
                dz_exp = float(in_au.dz_geo_expected_mm)
                dz_meas = float(in_au.dz_geo_measured_mm)
                if not (math.isfinite(dz_exp) and math.isfinite(dz_meas)):
                    raise RuntimeError(f"Non-finite dz_geo in s234_run_audit: exp={dz_exp}, meas={dz_meas}")
                dz_err = abs(dz_meas - dz_exp)
                max_dz_geo_err_mm = max(max_dz_geo_err_mm, dz_err)
                if dz_err > 1.0e-4:
                    raise RuntimeError(
                        f"GATE B3 VIOLATION in s234_run_audit: |dz_geo_measured - expected| = {dz_err:.6g} mm > 1e-4 mm"
                    )
                if abs(dz_exp - float(args.dz_geo_mm)) > 1.0e-3:
                    raise RuntimeError(
                        f"GATE B3 VIOLATION: s234_run_audit dz_geo_expected_mm={dz_exp} != CLI --dz-geo-mm={args.dz_geo_mm}"
                    )
                is_stock = _to_u8(in_au.is_stock_92edaf0d_geom_lib)
                is_stock_lib_vals.add(is_stock)
                if int(args.expect_stock_geom_lib) in (0, 1) and is_stock != int(args.expect_stock_geom_lib):
                    raise RuntimeError(
                        f"GATE B3 PROVENANCE VIOLATION: is_stock_92edaf0d_geom_lib={is_stock} "
                        f"!= expected {int(args.expect_stock_geom_lib)} (geom_lib_path={str(in_au.geom_lib_path)!r})"
                    )
                out_au.Fill()
                n_au_out += 1

            # 2. Deduplicate & validate 192-wafer frames per (config_id, run_iov_id)
            out_wf = in_wf.CloneTree(0)
            out_wf.SetAutoSave(0)
            seen_wf: set[tuple[int, int, int]] = set()
            wafers_by_key: dict[tuple[int, int], set[int]] = {}
            station_counts_by_key: dict[tuple[int, int], dict[int, int]] = {}
            z_ift_mid_by_key: dict[tuple[int, int], list[float]] = {}

            for i in range(int(in_wf.GetEntries())):
                in_wf.GetEntry(i)
                cfg_id = int(in_wf.config_id)
                if cfg_id != int(args.config_id):
                    raise RuntimeError(
                        f"CONFIG_ID MISMATCH in s234_wafer_frames: tree config_id={cfg_id} != CLI --config-id={int(args.config_id)}"
                    )
                iov_id = int(in_wf.run_iov_id)
                wh = int(in_wf.wafer_hash)
                key3 = (cfg_id, iov_id, wh)
                if key3 in seen_wf:
                    continue
                seen_wf.add(key3)

                st_idx = _to_u8(in_wf.station)
                hat_vecs: dict[str, tuple[float, float, float]] = {}
                for arr_nm, vec3 in (
                    ("def_center_f", in_wf.def_center_f),
                    ("center_f", in_wf.center_f),
                    ("u_hat_f", in_wf.u_hat_f),
                    ("v_hat_f", in_wf.v_hat_f),
                    ("n_hat_f", in_wf.n_hat_f),
                ):
                    vals = (float(vec3[0]), float(vec3[1]), float(vec3[2]))
                    if not all(math.isfinite(x) for x in vals):
                        raise RuntimeError(
                            f"Non-finite {arr_nm} on wafer_hash={wh} (cfg={cfg_id}, iov={iov_id}): {vals}"
                        )
                    if arr_nm.endswith("_hat_f"):
                        nrm = math.sqrt(vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])
                        if abs(nrm - 1.0) > 1.0e-4:
                            raise RuntimeError(
                                f"Non-unit frame vector {arr_nm} (norm={nrm:.6f}) on wafer_hash={wh}"
                            )
                        hat_vecs[arr_nm] = vals

                u_v = hat_vecs["u_hat_f"]
                v_v = hat_vecs["v_hat_f"]
                n_v = hat_vecs["n_hat_f"]
                uv_dot = u_v[0] * v_v[0] + u_v[1] * v_v[1] + u_v[2] * v_v[2]
                un_dot = u_v[0] * n_v[0] + u_v[1] * n_v[1] + u_v[2] * n_v[2]
                vn_dot = v_v[0] * n_v[0] + v_v[1] * n_v[1] + v_v[2] * n_v[2]
                if max(abs(uv_dot), abs(un_dot), abs(vn_dot)) > 1.0e-4:
                    raise RuntimeError(
                        f"Non-orthogonal wafer frame on wafer_hash={wh}: u·v={uv_dot:.3e}, u·n={un_dot:.3e}, v·n={vn_dot:.3e}"
                    )
                cx = u_v[1] * v_v[2] - u_v[2] * v_v[1]
                cy = u_v[2] * v_v[0] - u_v[0] * v_v[2]
                cz = u_v[0] * v_v[1] - u_v[1] * v_v[0]
                handed = cx * n_v[0] + cy * n_v[1] + cz * n_v[2]
                if abs(handed - 1.0) > 1.0e-4:
                    raise RuntimeError(
                        f"Left-handed/degenerate wafer frame on wafer_hash={wh}: (u x v)·n = {handed:.6f}"
                    )
                for dim_nm, dim_val in (
                    ("half_width_u_mm", float(in_wf.half_width_u_mm)),
                    ("half_length_v_mm", float(in_wf.half_length_v_mm)),
                    ("pitch_mm", float(in_wf.pitch_mm)),
                ):
                    if not (math.isfinite(dim_val) and dim_val > 0.0):
                        raise RuntimeError(
                            f"Invalid {dim_nm}={dim_val!r} on wafer_hash={wh} (must be finite and > 0)"
                        )

                key2 = (cfg_id, iov_id)
                wafers_by_key.setdefault(key2, set()).add(wh)
                sc_map = station_counts_by_key.setdefault(key2, {})
                sc_map[st_idx] = sc_map.get(st_idx, 0) + 1
                if st_idx == 0:
                    z_ift_mid_by_key.setdefault(key2, []).append(float(in_wf.center_f[2]))
                out_wf.Fill()
                n_wf_out += 1

            n_raw_ev = int(in_ev.GetEntries())
            assert_192_wafer_frames_complete(
                wafers_by_key,
                station_counts_by_key,
                allow_empty=(n_raw_ev == 0),
                context=raw_path.name,
            )
            n_wafer_iovs = len(wafers_by_key)
            z_ift_mid_map: dict[tuple[int, int], float] = {
                k2: float(np.mean(zs)) for k2, zs in z_ift_mid_by_key.items() if zs
            }
            default_z_ift_mid = (
                float(np.mean(list(z_ift_mid_map.values())))
                if z_ift_mid_map
                else (DEFAULT_Z_IFT_NOM_MM + float(args.dz_geo_mm))
            )

            # 3. Compact s234_events with RAM NoRedQBlindingGuard-v3.2 & Gate D3 5-way conservation
            out_ev = in_ev.CloneTree(0)
            out_ev.SetAutoSave(0)
            b_uid64 = array.array("Q", [0])
            b_dsid = array.array("H", [0])
            b_skind = array.array("B", [0])
            b_stag = array.array("B", [0])
            b_era = array.array("B", [0])
            b_flags = array.array("I", [0])

            out_ev.SetBranchAddress("uid64", b_uid64)
            out_ev.SetBranchAddress("dataset_id", b_dsid)
            out_ev.SetBranchAddress("sample_kind", b_skind)
            out_ev.SetBranchAddress("stream_tag", b_stag)
            out_ev.SetBranchAddress("era_id", b_era)
            out_ev.SetBranchAddress("flags_s234", b_flags)

            if ev_meta_ordered is not None and len(ev_meta_ordered) != n_raw_ev:
                raise RuntimeError(
                    f"FAIL-CLOSED ORDERED METADATA LENGTH MISMATCH: "
                    f"len(events_ordered)={len(ev_meta_ordered)} != n_raw_ev={n_raw_ev}"
                )

            for i in range(n_raw_ev):
                in_ev.GetEntry(i)
                ev_run = int(in_ev.run)
                ev_id = int(in_ev.event_id)
                tree_cfg_id = int(in_ev.config_id)
                if tree_cfg_id != int(args.config_id):
                    raise RuntimeError(
                        f"CONFIG_ID MISMATCH in s234_events at run={ev_run} ev={ev_id}: "
                        f"tree config_id={tree_cfg_id} != CLI --config-id={int(args.config_id)}"
                    )
                tree_is_mc = (_to_u8(in_ev.is_mc) != 0)
                if tree_is_mc != is_mc:
                    print(
                        f"[FATAL BLINDING LOCK] CLI --is-mc={is_mc} contradicts tree is_mc={tree_is_mc} "
                        f"at run={ev_run} event_id={ev_id}!",
                        file=sys.stderr,
                    )
                    sys.exit(2)
                ev_is_mc = is_mc
                assert_event_matches_dataset_split(
                    dataset_split, ev_is_mc, ev_run, context=f"event_id={ev_id}"
                )

                raw_flags = int(in_ev.flags_s234)
                if (not is_clean_align_split) and ((raw_flags & FLAG_IS_CLEAN_ALIGN_RAW) != 0):
                    if (not ev_is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: FLAG_IS_CLEAN_ALIGN_RAW set on split "
                        f"{dataset_split!r} at run={ev_run} event_id={ev_id}!"
                    )

                base_flags = raw_flags & ATHENA_AND_S234_PRESERVED_FLAGS_MASK
                if ev_is_mc:
                    base_flags |= FLAG_IS_MC

                if is_clean_align_split:
                    if run_arg != 0 and ev_run != run_arg:
                        print(
                            f"[FATAL BLINDING LOCK] {dataset_split} event run={ev_run} != --run {run_arg} "
                            f"at event_id={ev_id}!",
                            file=sys.stderr,
                        )
                        sys.exit(2)
                    # Config-independent physical uid64 for 1:1 cross-config pairing on CleanAlignment/3ST
                    uid_val = ((ev_run & UINT32_MASK) << 32) | (ev_id & UINT32_MASK)
                    dsid_val = int(args.dataset_id)
                    skind_val = SAMPLE_KIND_CLEAN_ALIGN
                    stag_val = STREAM_TAG_CLEAN_ALIGN
                    era_val = infer_era_id(ev_run, False, args.geom)
                    out_flags = base_flags | FLAG_IS_CLEAN_ALIGN_RAW
                    if CALONU_RUN_MIN <= ev_run <= CALONU_RUN_MAX:
                        out_flags |= FLAG_IS_CALONU
                    ctr.n_checked_total += 1
                    if not verify_stored_row_safe_v32(False, ev_run, stag_val, out_flags, None, ctr):
                        raise RuntimeError(
                            f"CRITICAL BLINDING BREACH: {dataset_split} row run={ev_run} ev={ev_id} "
                            f"failed verify_stored_row_safe_v32!"
                        )
                    nt_i, nl_i = assert_5way_pl6_conservation(
                        in_ev.trk_coll,
                        in_ev.trk_ift_exp_live_wafers,
                        in_ev.trk_ift_pl6_state,
                        in_ev.trk_ift_pl6_du_mm,
                        in_ev.trk_ift_pl6_pull,
                        in_ev.trk_ift_pl6_chi2_road,
                        in_ev.trk_ift_pl6_meas_chi2,
                        context=f"run={ev_run},ev={ev_id}",
                    )
                    n_trk_5way += nt_i
                    n_live_5way += nl_i
                    b_uid64[0] = int(uid_val)
                    b_dsid[0] = int(dsid_val)
                    b_skind[0] = int(skind_val)
                    b_stag[0] = int(stag_val)
                    b_era[0] = int(era_val)
                    b_flags[0] = int(out_flags)
                    out_ev.Fill()
                    n_written += 1
                    continue

                if ev_meta_ordered is not None:
                    meta = ev_meta_ordered[i]
                    if "run" in meta and int(meta["run"]) != ev_run:
                        raise RuntimeError(
                            f"Ordered metadata run mismatch at entry {i}: meta={meta['run']} vs tree={ev_run}"
                        )
                    if "event_id" in meta and int(meta["event_id"]) != ev_id:
                        raise RuntimeError(
                            f"Ordered metadata event_id mismatch at entry {i}: meta={meta['event_id']} vs tree={ev_id}"
                        )
                else:
                    meta = ev_meta_map.get((ev_run, ev_id))
                    if meta is None and ev_is_mc:
                        meta = ev_meta_map.get((run_arg, ev_id)) or ev_meta_map.get((0, ev_id))

                # FAIL-CLOSED on run > 17230 (or run <= 0) real Data if metadata is absent!
                if (not ev_is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN) and (meta is None):
                    ctr.n_checked_total += 1
                    ctr.n_checked_data_2526 += 1
                    ctr.n_blocked_data_2526 += 1
                    continue

                # FAIL-CLOSED on data2224 if --target-meta-json was supplied but (run, event_id) is absent!
                if dataset_split == "data2224" and meta_arg and meta is None:
                    raise RuntimeError(
                        f"FAIL-CLOSED METADATA CHECK: (run={ev_run}, event_id={ev_id}) missing from "
                        f"--target-meta-json {meta_arg!r} on data2224 (refusing to forge uid64/stream_tag)!"
                    )

                if meta is not None and "uid64" in meta:
                    uid_val = int(meta["uid64"])
                    dsid_val = int(meta.get("dataset_id", args.dataset_id))
                    skind_val = int(meta.get("sample_kind", args.sample_kind))
                    stag_val = int(meta.get("stream_tag", args.stream_tag))
                    era_val = int(meta.get("era_id", infer_era_id(ev_run, ev_is_mc, args.geom)))
                else:
                    # Config-independent (dataset_id, file_seq) supplied by submit_s234_condor.py for mc_lowp
                    uid_val = compute_uid64(int(args.dataset_id), int(args.file_seq), i)
                    dsid_val = int(args.dataset_id)
                    skind_val = int(args.sample_kind)
                    stag_val = int(args.stream_tag)
                    era_val = infer_era_id(ev_run, ev_is_mc, args.geom)

                ev_iov = int(in_ev.run_iov_id)
                z_ift_m = z_ift_mid_map.get((int(in_ev.config_id), ev_iov), default_z_ift_mid)

                views7, gm_tim_ok, gm0_dt, gm1_dt = _extract_lead_views_and_timing_s234(
                    ev_run,
                    in_ev.trk_coll, in_ev.trk_rank,
                    in_ev.trk_px0, in_ev.trk_py0, in_ev.trk_pz0,
                    in_ev.trk_x0, in_ev.trk_y0, in_ev.trk_z0,
                    in_ev.trk_r_max_s123, in_ev.trk_r_max_all,
                    in_ev.trk_s1_x, in_ev.trk_s1_y, in_ev.trk_s1_tx, in_ev.trk_s1_ty,
                    in_ev.trk_ift_mid_x, in_ev.trk_ift_mid_y,
                    in_ev.trk_ift_mid_tx, in_ev.trk_ift_mid_ty, in_ev.trk_ift_mid_r,
                    meta, timing_cal, raw_delay_fn, gm_delay_fn,
                    z_ift_mid_mm=z_ift_m,
                )

                m_obj = meta or {}
                p_q = m_obj.get("pmt_q_raw") or [NAN, NAN]
                p_s = m_obj.get("pmt_status") or [-1, -1]
                g_q = m_obj.get("gm_q_raw") or [NAN, NAN]
                g_s = m_obj.get("gm_status") or [-1, -1]
                if "dist_coll" in m_obj and m_obj["dist_coll"] is not None:
                    dc_val = int(m_obj["dist_coll"])
                elif ev_is_mc:
                    dc_val = 0
                elif ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN:
                    dc_val = -BAD_BCID_SENTINEL_ABS
                elif meta is not None:
                    raise ValueError(
                        f"FAIL-CLOSED METADATA CHECK: data2224 metadata omits required 'dist_coll' "
                        f"for run={ev_run} event_id={ev_id}!"
                    )
                else:
                    dc_val = 0

                ev_in = EventInput7ViewV32(
                    is_mc=ev_is_mc,
                    is_cosmic=False,
                    run=ev_run,
                    dist_coll=dc_val,
                    tap=int(m_obj.get("tap", 0)),
                    input_bits=int(m_obj.get("input_bits", 0)),
                    dead_vetonu_hv=bool(m_obj.get("dead_vetonu_hv", False)),
                    vn0_raw_charge=float(p_q[0]),
                    vn1_raw_charge=float(p_q[1]),
                    vn0_status=int(p_s[0]),
                    vn1_status=int(p_s[1]),
                    has_vetogm=bool(m_obj.get("has_vetogm", False)),
                    gm0_raw_charge=float(g_q[0]),
                    gm1_raw_charge=float(g_q[1]),
                    gm0_status=int(g_s[0]),
                    gm1_status=int(g_s[1]),
                    gm_timing_valid=bool(gm_tim_ok),
                    gm0_dt_ns=float(gm0_dt),
                    gm1_dt_ns=float(gm1_dt),
                    views=views7,
                )

                dec = evaluate_and_audit_v32(ev_in, ctr)
                if dec.blinded:
                    continue

                out_flags = base_flags | int(dec.cr_flags_mask)
                if dec.is_coll:
                    out_flags |= FLAG_IS_COLL
                if (int(ev_in.input_bits) & PHYS_INPUT_BITS_MASK) != 0:
                    out_flags |= FLAG_PASS_PHYS_TRIG
                if int(ev_in.tap) == TAP_RANDOM_BIT:
                    out_flags |= FLAG_IS_RANDOM_ONLY
                if ev_in.dead_vetonu_hv or ((not ev_is_mc) and ev_run in DEAD_VETONU_HV_RUNS):
                    out_flags |= FLAG_DEAD_VN_HV
                if (not ev_is_mc) and (CALONU_RUN_MIN <= ev_run <= CALONU_RUN_MAX):
                    out_flags |= FLAG_IS_CALONU
                if (
                    (not ev_is_mc)
                    and (P0013_RUN_MIN <= ev_run <= P0013_RUN_MAX)
                    and (ev_run not in P0013_EXCLUDED_RUNS)
                ):
                    out_flags |= FLAG_IS_P0013
                if ev_in.has_vetogm:
                    out_flags |= FLAG_HAS_VETOGM
                if views7[3].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_4ST
                if views7[0].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_3ST
                if views7[3].valid_vn0_cal:
                    out_flags |= FLAG_VN0_CAL_VALID_4ST
                if views7[3].valid_vn1_cal:
                    out_flags |= FLAG_VN1_CAL_VALID_4ST

                if stag_val == STREAM_TAG_CLEAN_ALIGN:
                    if (not ev_is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: stream_tag={STREAM_TAG_CLEAN_ALIGN} forbidden "
                        f"on split {dataset_split!r} at run={ev_run} ev={ev_id}!"
                    )

                if (not ev_is_mc) and (ev_run > UNBLINDED_MAX_RUN) and (stag_val not in (2, 3)):
                    ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: run={ev_run} > {UNBLINDED_MAX_RUN} requires "
                        f"stream_tag in (2, 3), got {stag_val} at ev={ev_id}!"
                    )

                if not verify_stored_row_safe_v32(ev_is_mc, ev_run, stag_val, out_flags, dec, ctr):
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: row run={ev_run} ev={ev_id} failed verify_stored_row_safe_v32!"
                    )

                nt_i, nl_i = assert_5way_pl6_conservation(
                    in_ev.trk_coll,
                    in_ev.trk_ift_exp_live_wafers,
                    in_ev.trk_ift_pl6_state,
                    in_ev.trk_ift_pl6_du_mm,
                    in_ev.trk_ift_pl6_pull,
                    in_ev.trk_ift_pl6_chi2_road,
                    in_ev.trk_ift_pl6_meas_chi2,
                    context=f"run={ev_run},ev={ev_id}",
                )
                n_trk_5way += nt_i
                n_live_5way += nl_i

                b_uid64[0] = int(uid_val)
                b_dsid[0] = int(dsid_val)
                b_skind[0] = int(skind_val)
                b_stag[0] = int(stag_val)
                b_era[0] = int(era_val)
                b_flags[0] = int(out_flags)

                out_ev.Fill()
                n_written += 1
                if (not ev_is_mc) and (stag_val == 1):
                    n_sr_written += 1

            assert_schema_23401_trees_exact(
                [b.GetName() for b in out_au.GetListOfBranches()],
                [b.GetName() for b in out_wf.GetListOfBranches()],
                [b.GetName() for b in out_ev.GetListOfBranches()],
                context=f"output:{out_root.name}",
            )
            out_au.Write("", ROOT.TObject.kOverwrite)
            out_wf.Write("", ROOT.TObject.kOverwrite)
            out_ev.Write("", ROOT.TObject.kOverwrite)
        finally:
            out_f.Close()
    except BaseException:
        if tmp_root.exists():
            tmp_root.unlink()
        raise
    finally:
        in_f.Close()

    if ctr.blinding_leaked_data_2526 != 0:
        if tmp_root.exists():
            tmp_root.unlink()
        raise RuntimeError(f"CRITICAL BLINDING LEAK DETECTED: {ctr.blinding_leaked_data_2526}")

    os.replace(tmp_root, out_root)
    n_scratch_xaods_cleaned += _assert_zero_xaods_and_clean_scratch(out_root, str(args.scratch_dir or ""))

    audit = {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "dataset_split": dataset_split,
        "job_id": str(args.job_id),
        "config_id": int(args.config_id),
        "config_name": str(args.config_name),
        "dz_geo_mm": float(args.dz_geo_mm),
        "max_dz_geo_err_mm": float(max_dz_geo_err_mm),
        "is_stock_92edaf0d_geom_lib_values": sorted(is_stock_lib_vals),
        "run": run_arg,
        "is_mc": is_mc,
        "dataset_id": int(args.dataset_id),
        "file_seq": int(args.file_seq),
        "sample_kind": SAMPLE_KIND_CLEAN_ALIGN if is_clean_align_split else int(args.sample_kind),
        "n_run_audit_rows": n_au_out,
        "n_wafer_frames": n_wf_out,
        "n_wafer_iovs": n_wafer_iovs,
        "n_in": n_raw_ev,
        "n_out": n_written,
        "n_events_raw": n_raw_ev,
        "n_written": n_written,
        "n_tracks_checked_5way": n_trk_5way,
        "n_live_planes_checked_5way": n_live_5way,
        "five_way_conservation_verified": True,
        "wafer_192_verified": True,
        "n_checked_total": ctr.n_checked_total,
        "n_checked_data_2526": ctr.n_checked_data_2526,
        "n_bad_bcid_3564": ctr.n_bad_bcid_3564,
        "n_blinded_dropped": ctr.n_blocked_data_2526,
        "n_blocked_data_2526": ctr.n_blocked_data_2526,
        "n_allowed_cr_data_2526": ctr.n_allowed_cr_data_2526,
        "n_sr_events": n_sr_written,
        "data_2526_sr_rows": ctr.blinding_leaked_data_2526,
        "blinding_leaked_data_2526": ctr.blinding_leaked_data_2526,
        "noredq_schema_verified": True,
        "zero_xaods_on_eos": True,
        "n_scratch_xaods_cleaned": n_scratch_xaods_cleaned,
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
        "cpu_s": round(float(args.cpu_s), 3),
    }
    _write_json_atomic(out_json, audit)
    return audit


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 234 Env A Vault Compactor, Schema 23401 Validator & NoRedQBlindingGuard-v3.2 Firewall"
    )
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--dataset-split", required=True, choices=list(DATASET_SPLITS_S234))
    ap.add_argument("--in-raw-root", default="")
    ap.add_argument("--write-empty-shard", action="store_true")
    ap.add_argument("--target-meta-json", default="")
    ap.add_argument("--calib-dir", default="")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--config-id", type=int, default=0)
    ap.add_argument("--config-name", default="")
    ap.add_argument("--dz-geo-mm", type=float, default=0.0)
    ap.add_argument("--expect-stock-geom-lib", type=int, default=-1, choices=[-1, 0, 1])
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--geom", default="TI12MC04")
    ap.add_argument("--is-mc", action="store_true")
    ap.add_argument("--dataset-id", type=int, default=0)
    ap.add_argument("--file-seq", type=int, default=0)
    ap.add_argument("--sample-kind", type=int, default=0)
    ap.add_argument("--stream-tag", type=int, default=0)
    ap.add_argument("--scratch-dir", default="")
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    res = compact_s234_vault_shard(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
