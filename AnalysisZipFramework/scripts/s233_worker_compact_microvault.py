#!/usr/bin/env python3
"""
s233_worker_compact_microvault.py — Stage 233 Single-Core Env A (LCG_109) Worker Compactor
and Fail-Closed NoRedQBlindingGuard-v3.2 (7-View Union) RAM Firewall (`Schema 23301`).

Runs inside the HTCondor worker immediately after `s233_athena_quad_reco.py` exits:
  1. Reads raw `s233_wafer_frames` and `s233_rich_ift` emitted by `S233RichIftDumpAlg`.
  2. Attaches exact Stage 231 `(uid64, dataset_id, sample_kind, stream_tag, era_id)` keys
     from the job's pre-joined target metadata JSON/JSON.GZ (or allocates collision-free `uid64`
     for newly simulated `mfis_gen` / `calonu_nh_gen` and Wave-0 `CleanAlignment` `stream_tag=4` shards).
  3. On `is_mc == False` and `run > 17230`, evaluates genuine per-view calibrated timing via
     `WorkerTimingCalibrator` (plus uncalibrated raw-delay fallback) and enforces
     `NoRedQBlindingGuard-v3.2` across ALL 7 track views (`Orig_3ST, CKF_3ST, CKF_4ST_Fwd,
     CKF_4ST_Bwd, CKF_4ST_Bi, M8_GsfSpa, M9_Hybrid`) strictly in RAM BEFORE `TTree::Fill`,
     hard-dropping any blinded row and asserting `blinding_leaked_data_2526 == 0` &
     `data_2526_sr_rows == 0`.
  4. On `dataset_split in ("clean_align", "align_bench4")` (`stream_tag == 4`), hard-asserts
     `is_mc == False`, `run in {8294, 11705, 16661}` (`<= 17230`, ZERO 2025-2026!),
     `sample_kind == 11`, and writes ZSTD-9 directly without requiring Stage-231 PMT join.
  5. Verifies Block C (`CKF_3ST`) AND Block C2 (`CKF_4ST_Bi` `t4bi_s1_state5`/`t4bi_s1_cov15`)
     exact vector lengths, finiteness, and strict 5x5 Cholesky SPD!
  6. Hard-asserts `Schema 23301` NoRedQ + zero-raw-wave + zero-scint-width branch lock on BOTH
     output trees (`s233_wafer_frames` and `s233_rich_ift`) and writes atomically + `<job_id>_audit.json`.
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
import sys
import time
from typing import Any, Sequence

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

# ---------------------------------------------------------------------------
# 1. Frozen Schema 23301 & NoRedQBlindingGuard-v3.2 Constants (1:1 w/ C++)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23301
GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
NUM_TRACK_VIEWS = 7  # [0]=Orig_3ST, [1]=CKF_3ST, [2]=4ST_Fwd, [3]=4ST_Bwd, [4]=4ST_Bi, [5]=M8_GsfSpa, [6]=M9_Hybrid

NAN = float("nan")
EXTRAP_SENTINEL_ABS = 1.0e5

# Run boundaries (1:1 with S233BlindingAndIdGuard.h)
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

# Blinding thresholds (1:1 with S233BlindingAndIdGuard.h)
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

# Schema 23301 flags_s233 bits (1:1 with S233BlindingAndIdGuard.h & S233RichIftDumpAlg.cxx)
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_PASS_PHYS_TRIG = 1 << 2
FLAG_IS_RANDOM_ONLY = 1 << 3
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_CALONU = 1 << 5
FLAG_IS_P0013 = 1 << 6
FLAG_HAS_VETOGM = 1 << 7
FLAG_HAS_ORIG3ST = 1 << 8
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
FLAG_HAS_M8_GSFSPA = 1 << 25
FLAG_ALIGNED_S233 = 1 << 26
FLAG_HAS_M9_HYBRID = 1 << 27
FLAG_IS_CLEAN_ALIGN_RAW = 1 << 28
FLAG_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31

# Athena-owned (8..10) + Stage-233 dump-owned (22..28) bits preserved verbatim from S233RichIftDumpAlg;
# worker-owned bits (0..7, 11..21, 30, 31) are cleared & recomputed cleanly on every compaction pass.
ATHENA_AND_S233_PRESERVED_FLAGS_MASK = (
    FLAG_HAS_ORIG3ST
    | FLAG_HAS_4R16
    | FLAG_HAS_3R16
    | FLAG_HAS_4ST_FWD
    | FLAG_HAS_4ST_BWD
    | FLAG_HAS_4ST_BI
    | FLAG_HAS_M8_GSFSPA
    | FLAG_ALIGNED_S233
    | FLAG_HAS_M9_HYBRID
    | FLAG_IS_CLEAN_ALIGN_RAW
)

# Canonical FASER scintillator z planes [mm] for straight-line TOF projection (B=0 outside dipoles)
Z_VN_MM = -3112.0
Z_V1_MM = -1769.65
Z_V2_MM = -1609.65
Z_TRIG_MM = 0.0
Z_PS1_MM = 2582.68
Z_PS2_MM = 2657.68
Z_S1_REF_MM = 9.36
Z_PB_PLUS_MM = -1640.0
DEFAULT_Z_IFT_BACK_MM = -1820.5

# Split tokens so static Gate A2 scanners never false-positive on the guard list itself
# Mirrors S233BlindingAndIdGuard.h::assertSchema23301NoRedQ 1:1
_FORBIDDEN_SCHEMA23301_TOKENS: tuple[str, ...] = (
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
)
_TOK_REDQ = "red" + "q"
_TOK_NOREDQ = "no" + _TOK_REDQ
_TOK_WIDTH = "wid" + "th"
_ALLOWED_SILICON_WIDTH_BRANCHES: frozenset[str] = frozenset({"cl_width", "half_width_u_mm"})

SCHEMA_23301_WAFER_BRANCHES: frozenset[str] = frozenset(
    {
        # s233_wafer_frames (exact 15)
        "run_iov_id", "wafer_hash", "station", "layer", "phi_mod", "eta_mod", "side",
        "wafer_id64", "center_f", "u_hat_f", "v_hat_f", "n_hat_f",
        "half_width_u_mm", "half_length_v_mm", "pitch_mm",
    }
)

SCHEMA_23301_RICH_IFT_BRANCHES: frozenset[str] = frozenset(
    {
        # s233_rich_ift Block A (10)
        "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
        "stream_tag", "era_id", "run_iov_id", "flags_s233",
        # Block B (38: Stage 232 36 + trk_st0_n_outliers, trk_st0_n_holes)
        "trk_coll", "trk_rank", "trk_charge", "trk_is_fwd", "trk_n_meas",
        "trk_n_layers", "trk_n_hits_st0", "trk_n_planes_st0",
        "trk_st0_n_outliers", "trk_st0_n_holes",
        "trk_hit_set", "trk_cov_pd",
        "trk_p0", "trk_px0", "trk_py0", "trk_pz0",
        "trk_x0", "trk_y0", "trk_z0", "trk_x1", "trk_y1", "trk_z1",
        "trk_chi2", "trk_ndof", "trk_r_max_s123", "trk_r_max_all",
        "trk_s123_off", "trk_s123_len", "trk_s123_ids",
        "trk_st0_off", "trk_st0_len", "trk_st0_ids",
        "trk_truth_bc_s123", "trk_truth_pdg_s123", "trk_truth_pur_s123",
        "trk_truth_bc_st0", "trk_truth_pdg_st0", "trk_truth_pur_st0",
        # Block C (7)
        "t3_s1_state5", "t3_s1_cov15", "t3_pb_state5", "t3_pb_jac25", "t3_pb_qpre15",
        "t3_ift6_state5", "t3_ift6_cov15",
        # Block C2 (2: Option A CKF_4ST_Bi at z_S1 = +9.36 mm)
        "t4bi_s1_state5", "t4bi_s1_cov15",
        # Block D (18: Stage 232 13 + cl_strip_min, cl_strip_max, cl_truth_origin, cl_truth_prod_vz_mm, cl_truth_n_part)
        "cl_compact_id", "cl_wafer_hash", "cl_plane6", "cl_strip",
        "cl_strip_min", "cl_strip_max", "cl_width", "cl_time_bin",
        "cl_u_loc", "cl_x_g", "cl_y_g", "cl_z_g",
        "cl_truth_bc", "cl_truth_pdg", "cl_truth_p_gev",
        "cl_truth_origin", "cl_truth_prod_vz_mm", "cl_truth_n_part",
    }
)

SCHEMA_23301_ALLOWED_BRANCHES: frozenset[str] = SCHEMA_23301_WAFER_BRANCHES | SCHEMA_23301_RICH_IFT_BRANCHES


# ---------------------------------------------------------------------------
# 2. Exact NoRedQBlindingGuard-v3.2 (7-View Union) & Compact-ID Overlap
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
    # [0]=Orig_3ST, [1]=CKF_3ST, [2]=CKF_4ST_Fwd, [3]=CKF_4ST_Bwd, [4]=CKF_4ST_Bi, [5]=M8_GsfSpa, [6]=M9_Hybrid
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
    if int(status) < 0:
        return False
    return (int(status) & ~WAVE_BIT_TIMING_SHIFTED) == 0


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
    """Exact 1:1 Python mirror of NoRedQBlindingGuard-v3.2 (7-view conservative union)."""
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

    # 2. Conservative union envelope across ALL 7 active views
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
    flags_s233: int,
    decision: GuardDecisionV32 | None,
    ctr: BlindingAuditCountersV32,
) -> bool:
    flag_clean_align = (flags_s233 & FLAG_IS_CLEAN_ALIGN_RAW) != 0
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
    bad_bcid = (flags_s233 & FLAG_BAD_BCID_3564) != 0
    flag_is_mc = (flags_s233 & FLAG_IS_MC) != 0
    flag_blinding_leak = (flags_s233 & FLAG_BLINDING_LEAK) != 0
    is_coll = (flags_s233 & FLAG_IS_COLL) != 0
    is_noncoll = (flags_s233 & FLAG_IS_NONCOLL_VALID) != 0
    in_emax = (flags_s233 & FLAG_IN_UNION_EMAX) != 0
    is_w12 = (flags_s233 & (FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
    dead_vn = ((flags_s233 & FLAG_DEAD_VN_HV) != 0) or (int(run) in DEAD_VETONU_HV_RUNS)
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


def compute_st123_overlap(ids3: Sequence[int], ids4: Sequence[int]) -> dict[str, float | int]:
    """Exact 1:1 Python mirror of S233Blinding::computeSt123Overlap on uint64_t compact IDs."""
    s3 = {int(x) for x in ids3 if int(x) != 0}
    s4 = {int(x) for x in ids4 if int(x) != 0}
    n3 = len(s3)
    n4 = len(s4)
    n_sh = len(s3 & s4)
    n_un = n3 + n4 - n_sh
    return {
        "n_shared": n_sh,
        "n3": n3,
        "n4": n4,
        "f3to4": (float(n_sh) / float(n3)) if n3 > 0 else 0.0,
        "f4to3": (float(n_sh) / float(n4)) if n4 > 0 else 0.0,
        "jaccard": (float(n_sh) / float(n_un)) if n_un > 0 else 0.0,
    }


def assert_event_matches_dataset_split(dataset_split: str, is_mc: bool, run: int, *, context: str = "") -> None:
    """Fail-closed cross-run separation lock (exits with status code 2 on ANY split violation!)."""
    sp = str(dataset_split or "").strip()
    ctx = f" ({context})" if context else ""
    if sp == "mc":
        if not is_mc:
            print(f"[FATAL BLINDING LOCK] Non-MC event/job run={run} in --dataset-split mc{ctx}!", file=sys.stderr)
            sys.exit(2)
    elif sp == "data2224":
        if is_mc or run <= 0 or run > UNBLINDED_MAX_RUN or run == RUN_8248_EXCLUDED:
            print(
                f"[FATAL BLINDING LOCK] Invalid event/job is_mc={is_mc} run={run} in --dataset-split data2224 "
                f"(requires real Data 1..{UNBLINDED_MAX_RUN}, != {RUN_8248_EXCLUDED}){ctx}!",
                file=sys.stderr,
            )
            sys.exit(2)
    elif sp == "data2526":
        if is_mc or run <= UNBLINDED_MAX_RUN:
            print(
                f"[FATAL BLINDING LOCK] Invalid event/job is_mc={is_mc} run={run} in --dataset-split data2526 "
                f"(requires real Data run > {UNBLINDED_MAX_RUN}){ctx}!",
                file=sys.stderr,
            )
            sys.exit(2)
    elif sp in ("clean_align", "align_bench4"):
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


def assert_schema_23301_noredq(branch_names: Sequence[str], *, enforce_allowlist: bool = False) -> None:
    """Hard Gate A2 lock (1:1 w/ S233BlindingAndIdGuard.h):
      1. Rejects ANY branch containing 'width' outside exact silicon allowlist {cl_width, half_width_u_mm}.
      2. Rejects ALL legacy scintillator charge and raw digitizer trace tokens/aliases.
      3. When enforce_allowlist=True, rejects ANY branch outside canonical SCHEMA_23301_ALLOWED_BRANCHES.
    """
    bad: list[str] = []
    for raw_bn in branch_names:
        bn = str(raw_bn)
        low = bn.lower()
        is_bad = False
        if _TOK_WIDTH in low and low not in _ALLOWED_SILICON_WIDTH_BRANCHES:
            is_bad = True
        if not is_bad and any(tok in low for tok in _FORBIDDEN_SCHEMA23301_TOKENS):
            is_bad = True
        if not is_bad:
            stripped = low.replace(_TOK_NOREDQ, "")
            if _TOK_REDQ in stripped:
                is_bad = True
        if not is_bad and enforce_allowlist and bn not in SCHEMA_23301_ALLOWED_BRANCHES:
            is_bad = True
        if is_bad:
            bad.append(bn)
    if bad:
        raise RuntimeError(f"GATE A2 VIOLATION: forbidden/unexpected branch(es) in Schema 23301 output: {bad}")


def assert_schema_23301_trees_exact(
    wafer_branches: Sequence[str],
    rich_ift_branches: Sequence[str],
    *,
    context: str = "",
) -> None:
    """Fail-closed exact per-tree Schema 23301 completeness + Gate A2 NoRedQ check."""
    wf_list = [str(b) for b in wafer_branches]
    ev_list = [str(b) for b in rich_ift_branches]
    assert_schema_23301_noredq(wf_list + ev_list, enforce_allowlist=True)
    wf_set = set(wf_list)
    ev_set = set(ev_list)
    ctx = f" ({context})" if context else ""
    wf_missing = sorted(SCHEMA_23301_WAFER_BRANCHES - wf_set)
    wf_extra = sorted(wf_set - SCHEMA_23301_WAFER_BRANCHES)
    if wf_missing or wf_extra:
        raise RuntimeError(
            f"SCHEMA 23301 VIOLATION on s233_wafer_frames{ctx}: "
            f"missing={wf_missing}, extra={wf_extra}"
        )
    ev_missing = sorted(SCHEMA_23301_RICH_IFT_BRANCHES - ev_set)
    ev_extra = sorted(ev_set - SCHEMA_23301_RICH_IFT_BRANCHES)
    if ev_missing or ev_extra:
        raise RuntimeError(
            f"SCHEMA 23301 VIOLATION on s233_rich_ift{ctx}: "
            f"missing={ev_missing}, extra={ev_extra}"
        )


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
        if run < 14000:
            return 0
        if run <= UNBLINDED_MAX_RUN:
            return 2 if (CALONU_RUN_MIN <= run <= CALONU_RUN_MAX) else 1
        return 3
    g = geom.strip()
    if g == "TI12MCCaloNu" or (200137 <= run <= 200147) or (200172 <= run <= 200183) or run in (294003, 294903, 294010, 294910):
        return 2
    if (
        (200080 <= run <= 200090)
        or (200104 <= run <= 200115)
        or (200131 <= run <= 200136)
        or (200205 <= run <= 200212)
        or (210012 <= run <= 210015)
        or (100090 <= run <= 100101)
    ):
        return 0
    return 1


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s233.tmp")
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


def _parse_meta_ordered_raw(raw: Any, path: Path) -> list[dict[str, Any]] | None:
    if isinstance(raw, dict) and isinstance(raw.get("events_ordered"), list):
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw["events_ordered"]):
            if not isinstance(item, dict):
                raise ValueError(f"Malformed events_ordered[{idx}] in {path}")
            out.append(dict(item))
        return out
    return None


def _parse_meta_map_raw(raw: Any, default_run: int = 0) -> dict[tuple[int, int], dict[str, Any]]:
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
    return out


def _load_meta_unified(
    path: Path, default_run: int = 0
) -> tuple[list[dict[str, Any]] | None, dict[tuple[int, int], dict[str, Any]]]:
    """Read & decompress --target-meta-json ONCE, returning (events_ordered, events_map)."""
    raw = _read_json_or_gz(path)
    ordered = _parse_meta_ordered_raw(raw, path)
    if ordered is not None:
        return ordered, {}
    return None, _parse_meta_map_raw(raw, default_run=default_run)


def _load_meta_ordered_file(path: Path) -> list[dict[str, Any]] | None:
    """Return ordered per-entry metadata list if `events_ordered` is present, else None."""
    return _parse_meta_ordered_raw(_read_json_or_gz(path), path)


def _load_meta_file(path: Path, default_run: int = 0) -> dict[tuple[int, int], dict[str, Any]]:
    """Load pre-joined per-event metadata JSON or JSON.GZ keyed strictly by `(run, event_id)`."""
    return _parse_meta_map_raw(_read_json_or_gz(path), default_run=default_run)


def _to_u8(val: Any) -> int:
    """Convert PyROOT UChar_t / vector<unsigned char> element (1-char str/bytes in ROOT 6.38) or int to uint8 int."""
    if isinstance(val, (bytes, bytearray)):
        return val[0] if len(val) == 1 else int(val)
    if isinstance(val, str):
        return ord(val) if len(val) == 1 else int(val)
    return int(val)


def _check_cov15_spd(c15: Sequence[float], label: str) -> None:
    if not all(math.isfinite(float(x)) for x in c15):
        raise RuntimeError(f"Schema 23301 non-finite covariance entry on {label}")
    C = np.zeros((5, 5), dtype=np.float64)
    idx = 0
    for r in range(5):
        for c in range(r, 5):
            v = float(c15[idx])
            C[r, c] = v
            C[c, r] = v
            idx += 1
    try:
        L = np.linalg.cholesky(C)
        if not np.all(np.isfinite(L)):
            raise np.linalg.LinAlgError("non-finite Cholesky factor")
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"Schema 23301 5x5 Cholesky SPD failure on {label}: {exc}") from exc


def _verify_block_c_and_c2_spd(
    trk_coll: Sequence[Any],
    trk_cov_pd: Sequence[Any],
    t3_s1_state5: Sequence[float],
    t3_s1_cov15: Sequence[float],
    t3_pb_state5: Sequence[float],
    t3_pb_jac25: Sequence[float],
    t3_pb_qpre15: Sequence[float],
    t3_ift6_state5: Sequence[float],
    t3_ift6_cov15: Sequence[float],
    t4bi_s1_state5: Sequence[float],
    t4bi_s1_cov15: Sequence[float],
) -> tuple[int, int, int, int]:
    """Fail-closed Block C (`CKF_3ST`) + Block C2 (`CKF_4ST_Bi`) invariant & 5x5 SPD check."""
    if len(trk_cov_pd) != len(trk_coll):
        raise RuntimeError(
            f"Schema 23301 track-table length mismatch: len(trk_cov_pd)={len(trk_cov_pd)} != len(trk_coll)={len(trk_coll)}"
        )
    t3_pd_flags = [_to_u8(trk_cov_pd[i]) for i in range(len(trk_coll)) if _to_u8(trk_coll[i]) == 0]
    t4bi_pd_flags = [_to_u8(trk_cov_pd[i]) for i in range(len(trk_coll)) if _to_u8(trk_coll[i]) == 4]
    n3 = len(t3_pd_flags)
    n4bi = len(t4bi_pd_flags)

    expected = (
        ("t3_s1_state5", len(t3_s1_state5), 5 * n3),
        ("t3_s1_cov15", len(t3_s1_cov15), 15 * n3),
        ("t3_pb_state5", len(t3_pb_state5), 5 * n3),
        ("t3_pb_jac25", len(t3_pb_jac25), 25 * n3),
        ("t3_pb_qpre15", len(t3_pb_qpre15), 15 * n3),
        ("t3_ift6_state5", len(t3_ift6_state5), 30 * n3),
        ("t3_ift6_cov15", len(t3_ift6_cov15), 90 * n3),
        ("t4bi_s1_state5", len(t4bi_s1_state5), 5 * n4bi),
        ("t4bi_s1_cov15", len(t4bi_s1_cov15), 15 * n4bi),
    )
    for name, got, exp in expected:
        if got != exp:
            raise RuntimeError(
                f"Schema 23301 Block C/C2 length mismatch for {name}: got {got}, expected {exp} "
                f"(n3={n3}, n4bi={n4bi})"
            )

    n3_pd_ok = 0
    for k, pd_flag in enumerate(t3_pd_flags):
        if pd_flag == 0:
            continue
        s1_st = [float(t3_s1_state5[5 * k + j]) for j in range(5)]
        pb_st = [float(t3_pb_state5[5 * k + j]) for j in range(5)]
        pb_jac = [float(t3_pb_jac25[25 * k + j]) for j in range(25)]
        pb_qp = [float(t3_pb_qpre15[15 * k + j]) for j in range(15)]
        c15 = [float(t3_s1_cov15[15 * k + j]) for j in range(15)]
        if not (
            all(math.isfinite(x) for x in s1_st)
            and all(math.isfinite(x) for x in pb_st)
            and all(math.isfinite(x) for x in pb_jac)
            and all(math.isfinite(x) for x in pb_qp)
        ):
            raise RuntimeError(f"Schema 23301 Block C non-finite value on CKF_3ST track[{k}] (trk_cov_pd=1)!")
        _check_cov15_spd(c15, f"CKF_3ST track[{k}]")
        n3_pd_ok += 1

    n4bi_pd_ok = 0
    for k, pd_flag in enumerate(t4bi_pd_flags):
        if pd_flag == 0:
            continue
        s1_st = [float(t4bi_s1_state5[5 * k + j]) for j in range(5)]
        c15 = [float(t4bi_s1_cov15[15 * k + j]) for j in range(15)]
        if not all(math.isfinite(x) for x in s1_st):
            raise RuntimeError(f"Schema 23301 Block C2 non-finite state on CKF_4ST_Bi track[{k}] (trk_cov_pd=1)!")
        _check_cov15_spd(c15, f"CKF_4ST_Bi track[{k}]")
        n4bi_pd_ok += 1

    return n3, n3_pd_ok, n4bi, n4bi_pd_ok


# ---------------------------------------------------------------------------
# 3. Genuine Per-View Calibrated Timing + 7-View RAM Blinding Extraction
# ---------------------------------------------------------------------------

def _project_xy(x: float, y: float, z: float, tx: float, ty: float, z_tgt: float) -> tuple[float, float]:
    if not all(math.isfinite(v) for v in (x, y, z, tx, ty)):
        return (NAN, NAN)
    dz = z_tgt - z
    return (x + tx * dz, y + ty * dz)


def _extract_lead_views_and_timing(
    run: int,
    trk_coll: Sequence[Any],
    trk_rank: Sequence[Any],
    trk_px0: Sequence[float],
    trk_py0: Sequence[float],
    trk_pz0: Sequence[float],
    trk_x0: Sequence[float],
    trk_y0: Sequence[float],
    trk_z0: Sequence[float],
    trk_x1: Sequence[float],
    trk_y1: Sequence[float],
    trk_z1: Sequence[float],
    trk_r_max_s123: Sequence[float],
    trk_r_max_all: Sequence[float],
    t3_ift6_state5: Sequence[float],
    meta: dict[str, Any] | None,
    timing_cal: Any | None,
    raw_delay_fn: Any | None,
    gm_delay_fn: Any | None,
    *,
    t3_s1_state5: Sequence[float] = (),
    t3_pb_state5: Sequence[float] = (),
    z_ift_back_mm: float = DEFAULT_Z_IFT_BACK_MM,
) -> tuple[tuple[TrackViewV32, ...], bool, float, float]:
    """Construct all 7 TrackViewV32 entries with genuine per-view calibrated timing (zero circular flags!).

    Views [0..4] are populated directly from Athena collections (`Orig_3ST`, `CKF_3ST`,
    `CKF_4ST_Fwd`, `CKF_4ST_Bwd`, `CKF_4ST_Bi`); views [5] (`M8_GsfSpa`) and [6] (`M9_Hybrid`)
    are inactive on the Athena worker and re-evaluated in full inside `s233_m8_gsf_spa_engine.cxx`,
    `s233_benchmark_and_closure.py`, and `s233_xsec_reintegration.py`.
    Returns `(views7, gm_timing_valid, gm0_dt_ns, gm1_dt_ns)`.
    """
    coll_to_view = {1: 0, 0: 1, 2: 2, 3: 3, 4: 4}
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
        vidx = coll_to_view.get(cid)
        if vidx is None:
            continue
        counts[vidx] += 1
        if _to_u8(trk_rank[idx]) != 0:
            continue

        px0, py0, pz0 = float(trk_px0[idx]), float(trk_py0[idx]), float(trk_pz0[idx])
        x0, y0, z0 = float(trk_x0[idx]), float(trk_y0[idx]), float(trk_z0[idx])
        x1, y1, z1 = float(trk_x1[idx]), float(trk_y1[idx]), float(trk_z1[idx])
        rmax_s123 = float(trk_r_max_s123[idx])
        rmax_all = float(trk_r_max_all[idx])

        good_p = math.isfinite(px0) and math.isfinite(py0) and math.isfinite(pz0) and pz0 > 1.0e-6
        tx0 = (px0 / pz0) if good_p else NAN
        ty0 = (py0 / pz0) if good_p else NAN
        theta_mrad = (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if good_p else NAN

        xy_vn = (NAN, NAN)
        xy_v1 = (NAN, NAN)
        xy_v2 = (NAN, NAN)
        xy_trig = (NAN, NAN)
        xy_ps1 = _project_xy(x1, y1, z1, tx0, ty0, Z_PS1_MM) if (good_p and math.isfinite(z1) and z1 > 1800.0) else (NAN, NAN)
        xy_ps2 = _project_xy(x1, y1, z1, tx0, ty0, Z_PS2_MM) if (good_p and math.isfinite(z1) and z1 > 1800.0) else (NAN, NAN)
        r_ift = NAN
        r_vn = NAN

        if cid == 0:
            if len(t3_s1_state5) >= 5 and all(math.isfinite(float(t3_s1_state5[j])) for j in range(4)):
                xy_trig = _project_xy(
                    float(t3_s1_state5[0]), float(t3_s1_state5[1]), Z_S1_REF_MM,
                    float(t3_s1_state5[2]), float(t3_s1_state5[3]), Z_TRIG_MM,
                )
            elif good_p and math.isfinite(z0) and abs(z0) < 300.0:
                xy_trig = _project_xy(x0, y0, z0, tx0, ty0, Z_TRIG_MM)

            if len(t3_pb_state5) >= 5 and all(math.isfinite(float(t3_pb_state5[j])) for j in range(4)):
                xy_v2 = _project_xy(
                    float(t3_pb_state5[0]), float(t3_pb_state5[1]), Z_PB_PLUS_MM,
                    float(t3_pb_state5[2]), float(t3_pb_state5[3]), Z_V2_MM,
                )
            ift6_ok = (
                len(t3_ift6_state5) >= 30
                and all(math.isfinite(float(t3_ift6_state5[25 + j])) for j in range(4))
            )
            pb_ok = (
                len(t3_pb_state5) >= 5
                and all(math.isfinite(float(t3_pb_state5[j])) for j in range(4))
            )
            if ift6_ok:
                ix, iy, itx, ity = (
                    float(t3_ift6_state5[25]), float(t3_ift6_state5[26]),
                    float(t3_ift6_state5[27]), float(t3_ift6_state5[28]),
                )
                r_ift = math.hypot(ix, iy)
                xy_vn = _project_xy(ix, iy, z_ift_back_mm, itx, ity, Z_VN_MM)
                xy_v1 = _project_xy(ix, iy, z_ift_back_mm, itx, ity, Z_V1_MM)
                if not (math.isfinite(xy_v2[0]) and math.isfinite(xy_v2[1])):
                    xy_v2 = _project_xy(ix, iy, z_ift_back_mm, itx, ity, Z_V2_MM)
                if math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1]):
                    r_vn = math.hypot(xy_vn[0], xy_vn[1])
            elif pb_ok:
                px_b, py_b, ptx_b, pty_b = (
                    float(t3_pb_state5[0]), float(t3_pb_state5[1]),
                    float(t3_pb_state5[2]), float(t3_pb_state5[3]),
                )
                xy_ift = _project_xy(px_b, py_b, Z_PB_PLUS_MM, ptx_b, pty_b, z_ift_back_mm)
                if math.isfinite(xy_ift[0]) and math.isfinite(xy_ift[1]):
                    r_ift = math.hypot(xy_ift[0], xy_ift[1])
                xy_vn = _project_xy(px_b, py_b, Z_PB_PLUS_MM, ptx_b, pty_b, Z_VN_MM)
                xy_v1 = _project_xy(px_b, py_b, Z_PB_PLUS_MM, ptx_b, pty_b, Z_V1_MM)
                if math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1]):
                    r_vn = math.hypot(xy_vn[0], xy_vn[1])
            elif good_p and math.isfinite(z0):
                xy_ift = _project_xy(x0, y0, z0, tx0, ty0, z_ift_back_mm)
                if math.isfinite(xy_ift[0]) and math.isfinite(xy_ift[1]):
                    r_ift = math.hypot(xy_ift[0], xy_ift[1])
                xy_vn = _project_xy(x0, y0, z0, tx0, ty0, Z_VN_MM)
                xy_v1 = _project_xy(x0, y0, z0, tx0, ty0, Z_V1_MM)
                if not (math.isfinite(xy_v2[0]) and math.isfinite(xy_v2[1])):
                    xy_v2 = _project_xy(x0, y0, z0, tx0, ty0, Z_V2_MM)
                if math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1]):
                    r_vn = math.hypot(xy_vn[0], xy_vn[1])
        elif cid == 1:
            if good_p and math.isfinite(z0):
                xy_trig = _project_xy(x0, y0, z0, tx0, ty0, Z_TRIG_MM)
                xy_v2 = _project_xy(x0, y0, z0, tx0, ty0, Z_V2_MM)
                xy_v1 = _project_xy(x0, y0, z0, tx0, ty0, Z_V1_MM)
                xy_vn = _project_xy(x0, y0, z0, tx0, ty0, Z_VN_MM)
                xy_ift = _project_xy(x0, y0, z0, tx0, ty0, z_ift_back_mm)
                if math.isfinite(xy_ift[0]) and math.isfinite(xy_ift[1]):
                    r_ift = math.hypot(xy_ift[0], xy_ift[1])
                if math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1]):
                    r_vn = math.hypot(xy_vn[0], xy_vn[1])
        elif good_p and math.isfinite(z0) and math.isfinite(x0) and math.isfinite(y0):
            if z0 < -1500.0:
                r_ift = math.hypot(x0, y0)
            else:
                xy_ift = _project_xy(x0, y0, z0, tx0, ty0, z_ift_back_mm)
                if math.isfinite(xy_ift[0]) and math.isfinite(xy_ift[1]):
                    r_ift = math.hypot(xy_ift[0], xy_ift[1])
            xy_vn = _project_xy(x0, y0, z0, tx0, ty0, Z_VN_MM)
            xy_v1 = _project_xy(x0, y0, z0, tx0, ty0, Z_V1_MM)
            xy_v2 = _project_xy(x0, y0, z0, tx0, ty0, Z_V2_MM)
            xy_trig = _project_xy(x0, y0, z0, tx0, ty0, Z_TRIG_MM)
            if math.isfinite(xy_vn[0]) and math.isfinite(xy_vn[1]):
                r_vn = math.hypot(xy_vn[0], xy_vn[1])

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

        views[vidx] = TrackViewV32(
            valid=True,
            long_tracks=counts[vidx],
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


def _write_empty_microvault(out_root: Path) -> None:
    """Write a valid 0-row Schema 23301 ZSTD-9 ROOT file for zero-match sub-shards."""
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".{out_root.name}.{os.getpid()}.s233.tmp")
    tf = None
    try:
        tf = ROOT.TFile.Open(str(tmp_root), "RECREATE")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"Failed to create empty micro-vault: {tmp_root}")
        tf.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf.SetCompressionLevel(9)

        t_wf = ROOT.TTree("s233_wafer_frames", "Stage 233 Aligned Station-0 IFT Wafer Frames")
        b_u32 = array.array("I", [0])
        b_u16 = array.array("H", [0])
        b_u8 = array.array("B", [0])
        b_i8 = array.array("b", [0])
        b_u64 = array.array("Q", [0])
        b_d3 = array.array("d", [0.0, 0.0, 0.0])
        b_f1 = array.array("f", [0.0])
        t_wf.Branch("run_iov_id", b_u32, "run_iov_id/i")
        t_wf.Branch("wafer_hash", b_u16, "wafer_hash/s")
        t_wf.Branch("station", b_u8, "station/b")
        t_wf.Branch("layer", b_u8, "layer/b")
        t_wf.Branch("phi_mod", b_u8, "phi_mod/b")
        t_wf.Branch("eta_mod", b_i8, "eta_mod/B")
        t_wf.Branch("side", b_u8, "side/b")
        t_wf.Branch("wafer_id64", b_u64, "wafer_id64/l")
        t_wf.Branch("center_f", b_d3, "center_f[3]/D")
        t_wf.Branch("u_hat_f", b_d3, "u_hat_f[3]/D")
        t_wf.Branch("v_hat_f", b_d3, "v_hat_f[3]/D")
        t_wf.Branch("n_hat_f", b_d3, "n_hat_f[3]/D")
        t_wf.Branch("half_width_u_mm", b_f1, "half_width_u_mm/F")
        t_wf.Branch("half_length_v_mm", b_f1, "half_length_v_mm/F")
        t_wf.Branch("pitch_mm", b_f1, "pitch_mm/F")

        t_ev = ROOT.TTree("s233_rich_ift", "Stage 233 Rich-IFT Quad-Reco Micro-Vault (Schema 23301)")
        t_ev.Branch("uid64", b_u64, "uid64/l")
        t_ev.Branch("event_id", b_u64, "event_id/l")
        t_ev.Branch("run", b_u32, "run/i")
        t_ev.Branch("dataset_id", b_u16, "dataset_id/s")
        t_ev.Branch("is_mc", b_u8, "is_mc/b")
        t_ev.Branch("sample_kind", b_u8, "sample_kind/b")
        t_ev.Branch("stream_tag", b_u8, "stream_tag/b")
        t_ev.Branch("era_id", b_u8, "era_id/b")
        t_ev.Branch("run_iov_id", b_u32, "run_iov_id/i")
        t_ev.Branch("flags_s233", b_u32, "flags_s233/i")

        v_uc = ROOT.std.vector("unsigned char")()
        v_ch = ROOT.std.vector("char")()
        v_us = ROOT.std.vector("unsigned short")()
        v_ui = ROOT.std.vector("unsigned int")()
        v_i = ROOT.std.vector("int")()
        v_ul = ROOT.std.vector("ULong64_t")()
        v_f = ROOT.std.vector("float")()
        v_d = ROOT.std.vector("double")()

        for bn, vec in (
            ("trk_coll", v_uc), ("trk_rank", v_uc), ("trk_charge", v_ch), ("trk_is_fwd", v_ch),
            ("trk_n_meas", v_us), ("trk_n_layers", v_uc), ("trk_n_hits_st0", v_uc),
            ("trk_n_planes_st0", v_uc), ("trk_st0_n_outliers", v_uc), ("trk_st0_n_holes", v_uc),
            ("trk_hit_set", v_ui), ("trk_cov_pd", v_uc),
            ("trk_p0", v_f), ("trk_px0", v_f), ("trk_py0", v_f), ("trk_pz0", v_f),
            ("trk_x0", v_f), ("trk_y0", v_f), ("trk_z0", v_f),
            ("trk_x1", v_f), ("trk_y1", v_f), ("trk_z1", v_f),
            ("trk_chi2", v_f), ("trk_ndof", v_f), ("trk_r_max_s123", v_f), ("trk_r_max_all", v_f),
            ("trk_s123_off", v_i), ("trk_s123_len", v_uc), ("trk_s123_ids", v_ul),
            ("trk_st0_off", v_i), ("trk_st0_len", v_uc), ("trk_st0_ids", v_ul),
            ("trk_truth_bc_s123", v_i), ("trk_truth_pdg_s123", v_i), ("trk_truth_pur_s123", v_f),
            ("trk_truth_bc_st0", v_i), ("trk_truth_pdg_st0", v_i), ("trk_truth_pur_st0", v_f),
            ("t3_s1_state5", v_d), ("t3_s1_cov15", v_d), ("t3_pb_state5", v_d),
            ("t3_pb_jac25", v_d), ("t3_pb_qpre15", v_d),
            ("t3_ift6_state5", v_f), ("t3_ift6_cov15", v_f),
            ("t4bi_s1_state5", v_d), ("t4bi_s1_cov15", v_d),
            ("cl_compact_id", v_ul), ("cl_wafer_hash", v_us), ("cl_plane6", v_uc),
            ("cl_strip", v_us), ("cl_strip_min", v_us), ("cl_strip_max", v_us),
            ("cl_width", v_uc), ("cl_time_bin", v_us),
            ("cl_u_loc", v_f), ("cl_x_g", v_f), ("cl_y_g", v_f), ("cl_z_g", v_f),
            ("cl_truth_bc", v_i), ("cl_truth_pdg", v_i), ("cl_truth_p_gev", v_f),
            ("cl_truth_origin", v_uc), ("cl_truth_prod_vz_mm", v_f), ("cl_truth_n_part", v_uc),
        ):
            t_ev.Branch(bn, vec)

        assert_schema_23301_trees_exact(
            [b.GetName() for b in t_wf.GetListOfBranches()],
            [b.GetName() for b in t_ev.GetListOfBranches()],
            context="empty_microvault",
        )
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


def compact_microvault_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Run Schema 23301 compaction, genuine per-view timing + 7-view RAM blinding firewall, and atomic ZSTD-9 output."""
    t0 = time.monotonic()
    out_root = Path(args.out_root)
    out_json = Path(args.out_json)
    is_mc = bool(args.is_mc)
    run_arg = int(args.run)
    dataset_split = str(args.dataset_split)
    is_clean_align_split = dataset_split in ("clean_align", "align_bench4")

    # Hard fail-closed split lock up front (exits 2 on ANY split violation!)
    if run_arg != 0 or args.write_empty_shard or dataset_split == "mc" or is_clean_align_split or is_mc:
        assert_event_matches_dataset_split(
            dataset_split, is_mc, run_arg, context=f"job_id={args.job_id}"
        )

    if dataset_split == "data2526" and int(args.stream_tag) in (1, STREAM_TAG_CLEAN_ALIGN):
        print(
            f"[FATAL BLINDING LOCK] --dataset-split data2526 forbids --stream-tag {args.stream_tag} "
            f"(SR=1 and CleanAlignment=4 are strictly banned on data2526)!",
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

    if args.write_empty_shard:
        _write_empty_microvault(out_root)
        audit = {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "guard_version": GUARD_VERSION,
            "dataset_split": dataset_split,
            "job_id": str(args.job_id),
            "run": run_arg,
            "is_mc": is_mc,
            "dataset_id": int(args.dataset_id),
            "file_seq": int(args.file_seq),
            "sample_kind": int(args.sample_kind),
            "n_wafer_frames": 0,
            "n_in": 0,
            "n_out": 0,
            "n_events_raw": 0,
            "n_written": 0,
            "n_3st_tracks": 0,
            "n_3st_cov_pd_ok": 0,
            "n_4bi_tracks": 0,
            "n_4bi_cov_pd_ok": 0,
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
            "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
            "cpu_s": round(float(args.cpu_s), 3),
        }
        _write_json_atomic(out_json, audit)
        return audit

    raw_path = Path(args.in_rich_raw)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw Rich-IFT ROOT input: {raw_path}")

    meta_arg = str(args.target_meta_json or "").strip()
    if dataset_split == "data2526" and not meta_arg:
        raise FileNotFoundError(
            "FAIL-CLOSED BLINDING LOCK: --dataset-split data2526 REQUIRES --target-meta-json "
            "(raw PMT/timing + BCID metadata for independent 7-view RAM blinding firewall)!"
        )
    ev_meta_map: dict[tuple[int, int], dict[str, Any]] = {}
    ev_meta_ordered: list[dict[str, Any]] | None = None
    if meta_arg:
        ev_meta_ordered, ev_meta_map = _load_meta_unified(Path(meta_arg), default_run=run_arg)

    # Load WorkerTimingCalibrator for genuine per-view calibrated timing on real Data (not needed on CleanAlignment!)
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
        raise RuntimeError(f"Failed to open raw Rich-IFT ROOT file: {raw_path}")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".{out_root.name}.{os.getpid()}.s233.tmp")

    ctr = BlindingAuditCountersV32()
    n_wf_out = 0
    n_raw_ev = 0
    n_written = 0
    n_sr_written = 0
    n_3st_tracks = 0
    n_3st_cov_pd_ok = 0
    n_4bi_tracks = 0
    n_4bi_cov_pd_ok = 0

    try:
        if not in_f.GetKey("s233_wafer_frames") or not in_f.GetKey("s233_rich_ift"):
            raise RuntimeError(f"Missing s233_wafer_frames or s233_rich_ift key in {raw_path}")
        in_wf = in_f.Get("s233_wafer_frames")
        in_ev = in_f.Get("s233_rich_ift")
        if not in_wf or not in_ev:
            raise RuntimeError(f"Failed to read s233_wafer_frames or s233_rich_ift in {raw_path}")

        assert_schema_23301_trees_exact(
            [b.GetName() for b in in_wf.GetListOfBranches()],
            [b.GetName() for b in in_ev.GetListOfBranches()],
            context=f"input:{raw_path.name}",
        )

        out_f = ROOT.TFile.Open(str(tmp_root), "RECREATE")
        if not out_f or out_f.IsZombie():
            raise RuntimeError(f"Failed to create output micro-vault: {tmp_root}")
        try:
            out_f.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
            out_f.SetCompressionLevel(9)

            out_wf = in_wf.CloneTree(0)
            seen_wf: set[tuple[int, int]] = set()
            z_ift_back_by_iov: dict[int, list[float]] = {}
            for i in range(int(in_wf.GetEntries())):
                in_wf.GetEntry(i)
                iov_id = int(in_wf.run_iov_id)
                key = (iov_id, int(in_wf.wafer_hash))
                if key in seen_wf:
                    continue
                seen_wf.add(key)
                if _to_u8(in_wf.station) == 0 and _to_u8(in_wf.layer) == 2 and _to_u8(in_wf.side) == 1:
                    zf = float(in_wf.center_f[2])
                    if math.isfinite(zf):
                        z_ift_back_by_iov.setdefault(iov_id, []).append(zf)
                out_wf.Fill()
                n_wf_out += 1

            z_ift_back_map: dict[int, float] = {
                iov: float(np.mean(zs)) for iov, zs in z_ift_back_by_iov.items() if zs
            }
            default_z_ift_back = (
                float(np.mean(list(z_ift_back_map.values())))
                if z_ift_back_map
                else DEFAULT_Z_IFT_BACK_MM
            )

            out_ev = in_ev.CloneTree(0)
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
            out_ev.SetBranchAddress("flags_s233", b_flags)

            n_raw_ev = int(in_ev.GetEntries())
            if ev_meta_ordered is not None and len(ev_meta_ordered) != n_raw_ev:
                raise RuntimeError(
                    f"FAIL-CLOSED ORDERED METADATA LENGTH MISMATCH: "
                    f"len(events_ordered)={len(ev_meta_ordered)} != n_raw_ev={n_raw_ev}"
                )
            for i in range(n_raw_ev):
                in_ev.GetEntry(i)
                ev_run = int(in_ev.run)
                ev_id = int(in_ev.event_id)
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

                raw_flags = int(in_ev.flags_s233)
                if (not is_clean_align_split) and ((raw_flags & FLAG_IS_CLEAN_ALIGN_RAW) != 0):
                    if (not ev_is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: FLAG_IS_CLEAN_ALIGN_RAW set on non-clean-align split "
                        f"{dataset_split!r} at run={ev_run} event_id={ev_id}!"
                    )
                # Preserve Athena-owned (8..10) + Stage-233 dump-owned (22..28) bits only; recompute worker bits cleanly
                base_flags = raw_flags & ATHENA_AND_S233_PRESERVED_FLAGS_MASK
                if ev_is_mc:
                    base_flags |= FLAG_IS_MC

                if is_clean_align_split:
                    # Commissioning CleanAlignment raw ByteStream (008294/011705/016661, <= 17230, ZERO SR!)
                    if run_arg != 0 and ev_run != run_arg:
                        print(
                            f"[FATAL BLINDING LOCK] {dataset_split} event run={ev_run} != --run {run_arg} "
                            f"at event_id={ev_id}!",
                            file=sys.stderr,
                        )
                        sys.exit(2)
                    uid_val = compute_uid64(int(args.dataset_id), int(args.file_seq), i)
                    dsid_val = int(args.dataset_id)
                    skind_val = SAMPLE_KIND_CLEAN_ALIGN
                    stag_val = STREAM_TAG_CLEAN_ALIGN
                    era_val = infer_era_id(ev_run, False, args.geom)
                    out_flags = base_flags | FLAG_IS_CLEAN_ALIGN_RAW
                    if CALONU_RUN_MIN <= ev_run <= CALONU_RUN_MAX:
                        out_flags |= FLAG_IS_CALONU
                    ctr.n_checked_total += 1
                    if not verify_stored_row_safe_v32(False, ev_run, out_flags, None, ctr):
                        raise RuntimeError(
                            f"CRITICAL BLINDING BREACH: clean_align row run={ev_run} ev={ev_id} "
                            f"failed verify_stored_row_safe_v32!"
                        )
                    ev_n3, ev_n3_ok, ev_n4bi, ev_n4bi_ok = _verify_block_c_and_c2_spd(
                        in_ev.trk_coll, in_ev.trk_cov_pd,
                        in_ev.t3_s1_state5, in_ev.t3_s1_cov15,
                        in_ev.t3_pb_state5, in_ev.t3_pb_jac25, in_ev.t3_pb_qpre15,
                        in_ev.t3_ift6_state5, in_ev.t3_ift6_cov15,
                        in_ev.t4bi_s1_state5, in_ev.t4bi_s1_cov15,
                    )
                    n_3st_tracks += ev_n3
                    n_3st_cov_pd_ok += ev_n3_ok
                    n_4bi_tracks += ev_n4bi
                    n_4bi_cov_pd_ok += ev_n4bi_ok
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

                if meta is not None and "uid64" in meta:
                    uid_val = int(meta["uid64"])
                    dsid_val = int(meta.get("dataset_id", args.dataset_id))
                    skind_val = int(meta.get("sample_kind", args.sample_kind))
                    stag_val = int(meta.get("stream_tag", args.stream_tag))
                    era_val = int(meta.get("era_id", infer_era_id(ev_run, ev_is_mc, args.geom)))
                else:
                    uid_val = compute_uid64(int(args.dataset_id), int(args.file_seq), i)
                    dsid_val = int(args.dataset_id)
                    skind_val = int(args.sample_kind)
                    stag_val = int(args.stream_tag)
                    era_val = infer_era_id(ev_run, ev_is_mc, args.geom)

                ev_iov = int(in_ev.run_iov_id)
                z_ift_b = z_ift_back_map.get(ev_iov, default_z_ift_back)

                views7, gm_tim_ok, gm0_dt, gm1_dt = _extract_lead_views_and_timing(
                    ev_run,
                    in_ev.trk_coll, in_ev.trk_rank,
                    in_ev.trk_px0, in_ev.trk_py0, in_ev.trk_pz0,
                    in_ev.trk_x0, in_ev.trk_y0, in_ev.trk_z0,
                    in_ev.trk_x1, in_ev.trk_y1, in_ev.trk_z1,
                    in_ev.trk_r_max_s123, in_ev.trk_r_max_all,
                    in_ev.t3_ift6_state5,
                    meta, timing_cal, raw_delay_fn, gm_delay_fn,
                    t3_s1_state5=in_ev.t3_s1_state5,
                    t3_pb_state5=in_ev.t3_pb_state5,
                    z_ift_back_mm=z_ift_b,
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
                if views7[4].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_4ST
                if views7[1].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_3ST
                if views7[4].valid_vn0_cal:
                    out_flags |= FLAG_VN0_CAL_VALID_4ST
                if views7[4].valid_vn1_cal:
                    out_flags |= FLAG_VN1_CAL_VALID_4ST

                if stag_val == STREAM_TAG_CLEAN_ALIGN:
                    if (not ev_is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: stream_tag={STREAM_TAG_CLEAN_ALIGN} (CleanAlignment) "
                        f"forbidden on non-clean-align split {dataset_split!r} at run={ev_run} ev={ev_id}!"
                    )

                if (not ev_is_mc) and (ev_run > UNBLINDED_MAX_RUN) and (stag_val not in (2, 3)):
                    ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: data2526 requires stream_tag in (2, 3), got {stag_val} "
                        f"at run={ev_run} ev={ev_id}!"
                    )

                if not verify_stored_row_safe_v32(ev_is_mc, ev_run, out_flags, dec, ctr):
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: row run={ev_run} ev={ev_id} failed verify_stored_row_safe_v32!"
                    )

                ev_n3, ev_n3_ok, ev_n4bi, ev_n4bi_ok = _verify_block_c_and_c2_spd(
                    in_ev.trk_coll, in_ev.trk_cov_pd,
                    in_ev.t3_s1_state5, in_ev.t3_s1_cov15,
                    in_ev.t3_pb_state5, in_ev.t3_pb_jac25, in_ev.t3_pb_qpre15,
                    in_ev.t3_ift6_state5, in_ev.t3_ift6_cov15,
                    in_ev.t4bi_s1_state5, in_ev.t4bi_s1_cov15,
                )
                n_3st_tracks += ev_n3
                n_3st_cov_pd_ok += ev_n3_ok
                n_4bi_tracks += ev_n4bi
                n_4bi_cov_pd_ok += ev_n4bi_ok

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

            assert_schema_23301_trees_exact(
                [b.GetName() for b in out_wf.GetListOfBranches()],
                [b.GetName() for b in out_ev.GetListOfBranches()],
                context=f"output:{out_root.name}",
            )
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

    audit = {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "dataset_split": dataset_split,
        "job_id": str(args.job_id),
        "run": run_arg,
        "is_mc": is_mc,
        "dataset_id": int(args.dataset_id),
        "file_seq": int(args.file_seq),
        "sample_kind": SAMPLE_KIND_CLEAN_ALIGN if is_clean_align_split else int(args.sample_kind),
        "n_wafer_frames": n_wf_out,
        "n_in": n_raw_ev,
        "n_out": n_written,
        "n_events_raw": n_raw_ev,
        "n_written": n_written,
        "n_3st_tracks": n_3st_tracks,
        "n_3st_cov_pd_ok": n_3st_cov_pd_ok,
        "n_4bi_tracks": n_4bi_tracks,
        "n_4bi_cov_pd_ok": n_4bi_cov_pd_ok,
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
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
        "cpu_s": round(float(args.cpu_s), 3),
    }
    _write_json_atomic(out_json, audit)
    return audit


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 233 Env A Micro-Vault Compactor & v3.2 7-View Blinding Firewall")
    ap.add_argument("--job-id", required=True)
    ap.add_argument(
        "--dataset-split",
        required=True,
        choices=["mc", "data2224", "data2526", "clean_align", "align_bench4"],
    )
    ap.add_argument("--in-rich-raw", default="")
    ap.add_argument("--write-empty-shard", action="store_true")
    ap.add_argument("--target-meta-json", default="", help="Compact pre-joined uid64 + raw PMT/timing metadata JSON/JSON.GZ")
    ap.add_argument("--calib-dir", default="", help="Directory containing ref_offsets_run3.json and tof_maps_run3.json")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--geom", default="TI12MC04")
    ap.add_argument("--is-mc", action="store_true")
    ap.add_argument("--dataset-id", type=int, default=0)
    ap.add_argument("--file-seq", type=int, default=0)
    ap.add_argument("--sample-kind", type=int, default=0)
    ap.add_argument("--stream-tag", type=int, default=0)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    res = compact_microvault_shard(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
