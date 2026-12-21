#!/usr/bin/env python3
"""
s231_worker_compact_shard.py — Stage 231 Single-Core Env A (LCG_109) Worker Compactor,
FP64 RK4 3r16 Plane Extrapolator, SpacePoint St0 Isolation Builder, and Fail-Closed
NoRedQBlindingGuard v3.0 RAM Firewall (`Schema 23101`).

Runs inside the HTCondor worker immediately after `s231_athena_dual_reco.py` exits:
  1. Merges ephemeral `phys_4st_ephemeral.root` + `paired_cov_3st.npz` + `truth_denom.npz`
     + `bcid_ledger.json` by EXACT 1:1 entry index (asserting exact length, run, and eventID equality).
  2. Converts MeV -> GeV (`* 1e-3`), maps `|val| >= 1e5` (`999999.0`) -> `NaN`, decodes
     `Track_hitSet` `(hs >> 18) & 0x3F` with 3-station re-alignment, and reads
     `Track_X_atPreshower1/2` vs `Track_X_atPreshowerFront/Rear` polymorphically.
  3. Runs exact IEEE-754 FP64 RK4 through `FaserFieldTable_v2.root` for `3r16` (and `orig`)
     7-plane extrapolations (`VetoNu/V1/V2/Trig/PS1/PS2/Calo`).
  4. Computes Station-0 annular SpacePoint isolation (`n_sp_st0_cone15`, `n_sp_st0_ann15_50`,
     `min_dr_unassoc_sp_st0`) from `SpacePoint_{x,y,z}` inside `z in [-2050, -1750] mm`.
  5. NEVER reads or writes any VetoNu waveform-reintegrated charge branch (hard schema assertion!).
  6. Enforces `NoRedQBlindingGuard v3.0` (100.0% parity with `S231NoRedQBlindingGuard.h`)
     in RAM strictly BEFORE `TTree::Fill`, hard-dropping any blinded `run > 17230` data event
     and asserting `blinding_leaked_data_2526 == 0`.
  7. Writes ZSTD-9 compact `Schema 23101` `TTree s231_events`, `s231_truth_denoms`,
     `s231_bcid_livetime_ledger`, plus `<job_id>_audit.json`.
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
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from array import array
from dataclasses import dataclass, field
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
# 1. Frozen Schema 23101 Constants & NoRedQBlindingGuard v3.0 (1:1 w/ C++)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23101
GUARD_VERSION = "NoRedQBlindingGuard-v3.0"

MEV_TO_GEV = 1.0e-3
EXTRAP_SENTINEL_ABS = 1.0e5
NAN = float("nan")
TRUTH_Z_PB_SPLIT_MM = -1920.0
DIST_LOS_MM = 480000.0
CANONICAL_LOS_Y_SHIFT_MM = -12.3

# Exact 3-station bitmasks in Track_hitSet (NtupleDumperAlg.cxx:1668)
K_ST1_MASK = 0x03F000
K_ST2_MASK = 0x000FC0
K_ST3_MASK = 0x00003F

# Exact 30-bin & 35-bin edges (s226_4st_pilot_analyzer.py:92-104)
Y_EDGES = (8.5, 9.0, 9.25, 9.5, 10.0, 99.0)
QOP_EDGES_6 = (
    -1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0,
    +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0,
)
QOP_EDGES_7 = (
    -1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0,
    0.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0,
)

# Run-number boundaries (1:1 with S231NoRedQBlindingGuard.h:16-24)
UNBLINDED_MAX_RUN = 17230
RUN_8248_EXCLUDED = 8248
CALONU_RUN_MIN = 15821
CALONU_RUN_MAX = 16924
P0013_RUN_MIN = 19413
P0013_RUN_MAX = 20142
P0014_EXCEPTIONS_IN_P0013_RANGE: frozenset[int] = frozenset({19878, 20012})
P0014_EARLY_RUNS: frozenset[int] = frozenset({19336, 19878, 20012})
BAD_BCID_SENTINEL_ABS = 3564
DEAD_VETONU_HV_RUNS: frozenset[int] = frozenset({20667, 20668, 20675, 20677})
PRESHOWER_SCALE_P0013 = 0.928

# Exact TimingCalibration.h constants for Env A worker calibrated blinding guard
LHC_CLOCK_PERIOD_NS = 1000.0 / 40.07897  # 24.95074100... ns (TimingCalibration.h:78)
MAX_UNWRAP_RESIDUAL_NS = 0.25 * LHC_CLOCK_PERIOD_NS
MAX_ANCHOR_MISMATCH_NS = 0.25 * LHC_CLOCK_PERIOD_NS
RUN_BOUNDARY_2025_2026 = 21500
# Measured Run-3 VetoGm prompt offsets [ns] (1:1 w/ s231_data_unbiased_locator.cxx:89-93)
VETOGM0_T0_TRIG_NS = 2.71
VETOGM1_T0_TRIG_NS = 1.11
VETOGM0_LOC_VS_TIM0_S0_NS = -49.13
VETOGM1_LOC_VS_TIM0_S0_NS = -51.26
VETOGM_DIG2_SHIFT_NS = -16.0

# 14 TimingChannel metadata: (name, station, plate_group, z_m, mip_threshold_pC, default_sigma_ns)
# Exact 1:1 mirror of TimingCalibration.cxx:1079-1095!
_TIMING_CH_META: tuple[tuple[str, int, int, float, float, float], ...] = (
    ("VetoNu0",    0,  0, -3.123, 63.3, 0.53),
    ("VetoNu1",    0,  1, -3.102, 64.1, 0.54),
    ("Veto10",     1,  2, -1.790, 61.2, 0.23),
    ("Veto11",     1,  3, -1.770, 59.0, 0.23),
    ("Veto20",     2,  4, -1.620, 59.2, 0.23),
    ("Veto21",     2,  5, -1.599, 57.0, 0.24),
    ("Timing01",   3,  6, -0.022, 35.0, 0.35),
    ("Timing23",   3,  7, -0.037, 35.0, 0.35),
    ("Preshower0", 4,  8,  2.583, 3.50, 0.28),
    ("Preshower1", 4,  9,  2.658, 3.12, 0.28),
    ("Preshower2", 4,  8,  2.583, 0.90, 0.30),
    ("Preshower3", 4,  9,  2.658, 0.60, 0.32),
    ("Muon0",      5, 10,  3.825, 35.0, 0.35),
    ("Muon1",      5, 11,  4.005, 35.0, 0.35),
)
_DEFAULT_GLS_COV_MODEL: dict[str, float] = {
    "rho_same_plate": 0.50,
    "rho_same_station": 0.20,
    "sigma_shared_board_ns": 0.04,
    "sigma_track_extrap_ns": 0.03,
    "track_corr_length_m": 2.0,
    "sigma_global_common_ns": 0.0,
}

# Frozen NoRedQBlindingGuard v3.0 thresholds (1:1 with S231NoRedQBlindingGuard.h:28-46)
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

# Waveform status masks (S231NoRedQBlindingGuard.h:49-56)
WAVE_BIT_OVERFLOW = 1 << 2
WAVE_BIT_BASELINE_FAILED = 1 << 3
WAVE_BIT_CLOCK_INVALID = 1 << 6
WAVE_BIT_MISSING = 1 << 7
WAVE_BIT_INVALID = 1 << 8
WAVE_BIT_TIMING_SHIFTED = 1 << 9
WAVE_KNOWN_MASK = (1 << 10) - 1
WAVE_CHARGE_FATAL_MASK = (
    WAVE_BIT_BASELINE_FAILED | WAVE_BIT_CLOCK_INVALID | WAVE_BIT_MISSING | WAVE_BIT_INVALID
)

# Trigger bit masks (S231NoRedQBlindingGuard.h:84-85)
PHYS_INPUT_BITS_MASK = 0x78
TAP_RANDOM_BIT = 16

# Schema 23101 flags_s231 bit layout (arch_plan_stage231.md §3.2 Block 2, 1:1 with C++)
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
FLAG_BAD_BCID_3564 = 1 << 31

# Field map & RK4 propagation constants (NtupleDumperAlg.cxx:1909-1998 & FaserFieldCache.h:158-161)
DEFAULT_FIELDMAP_V2 = Path(
    "/cvmfs/faser.cern.ch/repo/sw/software/22.0/faser/offline/ReleaseData/v20/"
    "MagneticFieldMaps/FaserFieldTable_v2.root"
)
FIELD_OUT_B_T = 1.0e-5
C_LIGHT_GEV_PER_T_MM = 0.299792458e-3
Z_PLANES_UPSTREAM: tuple[tuple[str, float, int], ...] = (
    ("trig", 0.0, 2),
    ("v2", -1609.65, 32),
    ("v1", -1769.65, 4),
    ("vn", -3112.0, 8),
)
Z_PLANES_DOWNSTREAM: tuple[tuple[str, float, int], ...] = (
    ("ps1", 2582.68, 4),
    ("ps2", 2657.68, 2),
    ("calo", 2760.0, 2),
)

# Forbidden substring tokens verified absent from Schema 23101 output branches (Gate A1)
_FORBIDDEN_OUT_SUBSTRINGS: tuple[str, ...] = (
    "red" + "uced",
    "red" + "_q",
    "q0_" + "red",
    "q1_" + "red",
)


# ---------------------------------------------------------------------------
# 2. Pure Physics & Utility Functions (Importable for Unit Tests)
# ---------------------------------------------------------------------------

def sanitize_coord(val: float, sentinel_abs: float = EXTRAP_SENTINEL_ABS) -> float:
    """Map non-finite or |val| >= 1e5 (NtupleDumperAlg 999999.0 sentinel) -> NaN."""
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) >= sentinel_abs:
        return NAN
    return fv


def mev_to_gev(val_mev: float) -> float:
    """Explicit MeV -> GeV conversion (* 1e-3), preserving NaN on non-finite input."""
    fv = float(val_mev)
    return (fv * MEV_TO_GEV) if math.isfinite(fv) else NAN


def compute_uid64(dataset_id: int, file_seq: int, entry_idx: int) -> int:
    """Collision-free 64-bit event key (arch_plan §3.1), immune to FLUKA x50 eventID collisions.

    Clamps dataset_id strictly to 16 bits (matching Schema 23101 `dataset_id/s` UShort_t branch).
    """
    if dataset_id < 0 or dataset_id >= (1 << 16):
        raise ValueError(f"dataset_id out of 16-bit UShort_t range: {dataset_id}")
    if file_seq < 0 or file_seq >= (1 << 18):
        raise ValueError(f"file_seq out of 18-bit range: {file_seq}")
    if entry_idx < 0 or entry_idx >= (1 << 26):
        raise ValueError(f"entry_idx out of 26-bit range: {entry_idx}")
    return (int(dataset_id) << 44) | (int(file_seq) << 26) | int(entry_idx)


def decode_hitset_st0(hit_set: int) -> tuple[int, int, int]:
    """Decode Station-0 (IFT) 6-bit mask from Track_hitSet ((hs >> 18) & 0x3F).

    Returns (n_hits_st0, n_planes_st0, plane_mask_st0) where:
      - bits 23,22 -> layer 0 (sides 0,1)
      - bits 21,20 -> layer 1 (sides 0,1)
      - bits 19,18 -> layer 2 (sides 0,1)
    """
    s0_mask = (int(hit_set) >> 18) & 0x3F
    n_hits = bin(s0_mask).count("1")
    plane_mask = (
        (1 if (s0_mask & 0x30) else 0)
        | (2 if (s0_mask & 0x0C) else 0)
        | (4 if (s0_mask & 0x03) else 0)
    )
    n_planes = bin(plane_mask).count("1")
    return n_hits, n_planes, plane_mask


def realign_hitset_for_3station_tracks(
    raw_hitsets: Sequence[int],
    raw_nmeas: Sequence[int] | None,
    n_long_tracks: int,
) -> tuple[list[int], list[int]]:
    """Re-align Track_hitSet & Track_nMeasurements pushed before NtupleDumperAlg's 3-station filter."""
    hs = [int(x) for x in raw_hitsets]
    nm = [int(x) for x in raw_nmeas] if raw_nmeas is not None else []
    if len(hs) > n_long_tracks:
        keep = [
            j for j, h in enumerate(hs)
            if (h & K_ST1_MASK) and (h & K_ST2_MASK) and (h & K_ST3_MASK)
        ]
        hs = [hs[j] for j in keep]
        if len(nm) == len(raw_hitsets):
            nm = [nm[j] for j in keep]
    return hs, nm


def is_strict_good_timing_status(status: int) -> bool:
    """Matches S231NoRedQBlindingGuard.h:148 (passes ONLY status 0 and 512)."""
    if status < 0:
        return False
    return (int(status) & ~WAVE_BIT_TIMING_SHIFTED) == 0


def is_good_charge_status(status: int, allow_overflow: bool = True) -> bool:
    """Matches S231NoRedQBlindingGuard.h:154."""
    if status < 0:
        return False
    u = int(status)
    if (u & ~WAVE_KNOWN_MASK) != 0:
        return False
    if (u & WAVE_CHARGE_FATAL_MASK) != 0:
        return False
    if (not allow_overflow) and ((u & WAVE_BIT_OVERFLOW) != 0):
        return False
    return True


def is_broken_ps_p0013_run(run: int) -> bool:
    """Exact 1:1 mirror of S231NoRedQBlindingGuard.h: excludes 2025/p0014 runs 19878 & 20012."""
    r = int(run)
    return (P0013_RUN_MIN <= r <= P0013_RUN_MAX) and (r not in P0014_EXCEPTIONS_IN_P0013_RANGE)


def compute_effective_preshower_charge(is_broken_p0013: bool, q_fit: float, q_raw: float) -> float:
    """Matches S231NoRedQBlindingGuard.h:168 (0.928 * raw when broken p0013 fit missing/<=0)."""
    qf = float(q_fit)
    qr = float(q_raw)
    if is_broken_p0013 and (not math.isfinite(qf) or qf <= 0.0):
        return (PRESHOWER_SCALE_P0013 * qr) if math.isfinite(qr) else NAN
    return qf if math.isfinite(qf) else NAN


def get_period_localtime_cable_offsets(run: int) -> tuple[float, float]:
    """Exact 1:1 mirror of s231_data_unbiased_locator.cxx:74 & NtupleDumperAlg.cxx:1611-1629."""
    r = int(run)
    if r >= 18500:
        return 33.166, 13.330
    if CALONU_RUN_MIN <= r <= CALONU_RUN_MAX:
        return 35.783, 53.512
    return 33.165, 53.625


def compute_conservative_raw_delays(
    pmt_status: Sequence[int],
    pmt_loc: Sequence[float],
    run: int = 0,
    *,
    pmt_trig: Sequence[float] | None = None,
    timing_cal: "WorkerTimingCalibrator | None" = None,
) -> tuple[float, float]:
    """Exact 1:1 mirror of s231_data_unbiased_locator.cxx:797 computeRawDelays (synced #89/#90).

    Primary: triggerTime - t_trig_rel_ref across downstream stations (immune to Dig-2 -16 ns jump).
    Fallback: exact period-aware Run-3 localtime cable offsets (requiring BOTH V20&V21, or BOTH PS0&PS1
    strictly excluding broken p0013 PS!).
    """
    if (
        timing_cal is not None
        and timing_cal.has_run(run)
        and pmt_trig is not None
        and len(pmt_trig) >= 12
    ):
        sum_ref = 0.0
        n_ref = 0
        for ch_idx, p_idx in ((4, 4), (5, 5), (8, 10), (9, 11), (2, 2), (3, 3)):
            if is_strict_good_timing_status(int(pmt_status[p_idx])) and math.isfinite(float(pmt_trig[p_idx])):
                t_rel = timing_cal.get_trig_rel_ref(run, ch_idx)
                if math.isfinite(t_rel):
                    sum_ref += float(pmt_trig[p_idx]) - t_rel
                    n_ref += 1
        for ch_idx, p_a, p_b in ((6, 6, 7), (7, 8, 9)):
            t_rel = timing_cal.get_trig_rel_ref(run, ch_idx)
            if not math.isfinite(t_rel):
                continue
            ok_a = is_strict_good_timing_status(int(pmt_status[p_a])) and math.isfinite(float(pmt_trig[p_a]))
            ok_b = is_strict_good_timing_status(int(pmt_status[p_b])) and math.isfinite(float(pmt_trig[p_b]))
            if ok_a and ok_b:
                sum_ref += 0.5 * (float(pmt_trig[p_a]) + float(pmt_trig[p_b])) - t_rel
                n_ref += 1
            elif ok_a:
                sum_ref += float(pmt_trig[p_a]) - t_rel
                n_ref += 1
            elif ok_b:
                sum_ref += float(pmt_trig[p_b]) - t_rel
                n_ref += 1
        if n_ref > 0:
            ref_corr = sum_ref / float(n_ref)
            d0, d1 = NAN, NAN
            if is_strict_good_timing_status(int(pmt_status[0])) and math.isfinite(float(pmt_trig[0])):
                tr0 = timing_cal.get_trig_rel_ref(run, 0)
                if math.isfinite(tr0):
                    d0 = (float(pmt_trig[0]) - tr0) - ref_corr
            if is_strict_good_timing_status(int(pmt_status[1])) and math.isfinite(float(pmt_trig[1])):
                tr1 = timing_cal.get_trig_rel_ref(run, 1)
                if math.isfinite(tr1):
                    d1 = (float(pmt_trig[1]) - tr1) - ref_corr
            if math.isfinite(d0) or math.isfinite(d1):
                return d0, d1

    def _good_loc(idx: int) -> float:
        st = int(pmt_status[idx])
        lt = float(pmt_loc[idx])
        return lt if (is_strict_good_timing_status(st) and math.isfinite(lt)) else NAN

    v2_off, ps_off = get_period_localtime_cable_offsets(run)
    v20, v21 = _good_loc(4), _good_loc(5)
    ps0, ps1 = _good_loc(10), _good_loc(11)
    if math.isfinite(v20) and math.isfinite(v21):
        exp_lt = 0.5 * (v20 + v21) - v2_off
    elif (not is_broken_ps_p0013_run(run)) and math.isfinite(ps0) and math.isfinite(ps1):
        exp_lt = 0.5 * (ps0 + ps1) - ps_off
    else:
        return NAN, NAN

    lt0, lt1 = _good_loc(0), _good_loc(1)
    d0 = (lt0 - exp_lt) if math.isfinite(lt0) else NAN
    d1 = (lt1 - exp_lt) if math.isfinite(lt1) else NAN
    return d0, d1


def compute_vetogm_raw_delays(
    pmt_status: Sequence[int],
    pmt_loc: Sequence[float],
    gm_status: Sequence[int],
    gm_loc: Sequence[float],
    *,
    run: int = 0,
    pmt_trig: Sequence[float] | None = None,
    gm_trig: Sequence[float] | None = None,
    timing_cal: "WorkerTimingCalibrator | None" = None,
    anc_ch: int = -1,
    anc_trig: float = NAN,
    anc_tcal: float = NAN,
    down_t0: float = NAN,
) -> tuple[float, float]:
    """Exact 1:1 mirror of s231_data_unbiased_locator.cxx:899 computeVetoGmDelays (synced #90).

    Primary: Stage 227 anchor-referenced triggerTime (t0_gm0=+2.71, t0_gm1=+1.11 ns).
    Fallback: measured Run-3 VetoGm_loc - Timing0_loc offsets (-49.13/-51.26 s0, -65.13/-67.26 s512).
    """
    ok_gm0 = is_strict_good_timing_status(int(gm_status[0]))
    ok_gm1 = is_strict_good_timing_status(int(gm_status[1]))
    if not (ok_gm0 or ok_gm1):
        return NAN, NAN

    # Primary: anchor-referenced triggerTime
    if (
        timing_cal is not None
        and timing_cal.has_run(run)
        and pmt_trig is not None
        and gm_trig is not None
        and len(pmt_trig) >= 12
        and len(gm_trig) >= 2
    ):
        ref_anchor = NAN
        if anc_ch >= 0 and math.isfinite(anc_trig) and math.isfinite(anc_tcal) and math.isfinite(down_t0):
            tr_anc = timing_cal.get_trig_rel_ref(run, anc_ch)
            if math.isfinite(tr_anc):
                ref_anchor = (float(anc_trig) - tr_anc) - (float(anc_tcal) - float(down_t0))
        if not math.isfinite(ref_anchor):
            s_ref = 0.0
            n_ref = 0
            for ch_idx, p_idx in ((4, 4), (5, 5), (2, 2), (3, 3), (8, 10), (9, 11)):
                if is_strict_good_timing_status(int(pmt_status[p_idx])) and math.isfinite(float(pmt_trig[p_idx])):
                    tr_c = timing_cal.get_trig_rel_ref(run, ch_idx)
                    if math.isfinite(tr_c):
                        s_ref += float(pmt_trig[p_idx]) - tr_c
                        n_ref += 1
            if n_ref > 0:
                ref_anchor = s_ref / float(n_ref)
        if math.isfinite(ref_anchor):
            g0 = ((float(gm_trig[0]) - ref_anchor) - VETOGM0_T0_TRIG_NS) if (ok_gm0 and math.isfinite(float(gm_trig[0]))) else NAN
            g1 = ((float(gm_trig[1]) - ref_anchor) - VETOGM1_T0_TRIG_NS) if (ok_gm1 and math.isfinite(float(gm_trig[1]))) else NAN
            if math.isfinite(g0) or math.isfinite(g1):
                return g0, g1

    # Fallback ONLY when ref_offsets or triggerTime absent: measured VetoGm_loc - Timing0_loc offsets
    tim_idx = -1
    for idx in (6, 7, 8, 9):
        if is_strict_good_timing_status(int(pmt_status[idx])) and math.isfinite(float(pmt_loc[idx])):
            tim_idx = idx
            break
    if tim_idx < 0:
        return NAN, NAN

    t_tim = float(pmt_loc[tim_idx])
    g0_dt, g1_dt = NAN, NAN
    if ok_gm0 and math.isfinite(float(gm_loc[0])):
        off0 = VETOGM0_LOC_VS_TIM0_S0_NS + (
            VETOGM_DIG2_SHIFT_NS if (int(gm_status[0]) >= 0 and (int(gm_status[0]) & WAVE_BIT_TIMING_SHIFTED) != 0) else 0.0
        )
        g0_dt = (float(gm_loc[0]) - t_tim) - off0
    if ok_gm1 and math.isfinite(float(gm_loc[1])):
        off1 = VETOGM1_LOC_VS_TIM0_S0_NS + (
            VETOGM_DIG2_SHIFT_NS if (int(gm_status[1]) >= 0 and (int(gm_status[1]) & WAVE_BIT_TIMING_SHIFTED) != 0) else 0.0
        )
        g1_dt = (float(gm_loc[1]) - t_tim) - off1
    return g0_dt, g1_dt


def infer_period_and_era(run: int, is_mc: bool, geom: str = "") -> tuple[int, int]:
    """Map run number (or MC geom) -> (period_id, era_id) per arch_plan §3.2 Block 1.

    period_id: 0=22, 1=23, 2=24pre, 3=24CN, 4=24post, 5=25p13, 6=25p14, 7=26
    era_id:    0=22_23, 1=24noCN, 2=24CN, 3=25_26
    """
    if not is_mc:
        if run < 10000:
            return 0, 0
        if run < 14000:
            return 1, 0
        if run <= UNBLINDED_MAX_RUN:
            if CALONU_RUN_MIN <= run <= CALONU_RUN_MAX:
                return 3, 2
            return (2, 1) if run < CALONU_RUN_MIN else (4, 1)
        if run < RUN_BOUNDARY_2025_2026:
            if run in P0014_EARLY_RUNS or run > P0013_RUN_MAX:
                return 6, 3
            return 5, 3
        return 7, 3

    # MC mapping (includes 2022/23 downstream GENIE 200205..200212 & MC22 NH guns 100090..100101!)
    g = geom.strip()
    if g == "TI12MCCaloNu" or (200137 <= run <= 200147) or (200172 <= run <= 200183) or run in (294003, 294903, 294010, 294910):
        return 3, 2
    if (
        (200080 <= run <= 200090)
        or (200104 <= run <= 200115)
        or (200131 <= run <= 200136)
        or (200205 <= run <= 200212)
        or (210012 <= run <= 210015)
        or (100090 <= run <= 100101)
    ):
        return 1, 0
    return 2, 1


def assert_zero_forbidden_branches(branch_names: Sequence[str]) -> None:
    """Hard Gate A1 runtime schema lock: assert ZERO forbidden reduced-charge branches."""
    bad = []
    for bn in branch_names:
        low = str(bn).lower()
        if any(tok in low for tok in _FORBIDDEN_OUT_SUBSTRINGS):
            bad.append(bn)
    if bad:
        raise RuntimeError(f"GATE A1 VIOLATION: forbidden columns in Schema 23101 output: {bad}")


# ---------------------------------------------------------------------------
# 3. NoRedQBlindingGuard v3.0 (Exact 1:1 Python Mirror of S231NoRedQBlindingGuard.h)
# ---------------------------------------------------------------------------

@dataclass
class TrackViewV3:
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
class EventInputV3:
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
    views: tuple[TrackViewV3, TrackViewV3, TrackViewV3] = field(
        default_factory=lambda: (TrackViewV3(), TrackViewV3(), TrackViewV3())
    )


@dataclass
class GuardDecisionV3:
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
class BlindingAuditCountersV3:
    n_checked_total: int = 0
    n_checked_data_2526: int = 0
    n_bad_bcid_3564: int = 0
    n_blocked_data_2526: int = 0
    n_allowed_cr_data_2526: int = 0
    blinding_leaked_data_2526: int = 0


def _is_finite_phys_coord(v: float) -> bool:
    return math.isfinite(v) and (abs(v) < EXTRAP_SENTINEL_ABS)


def is_track_view_proven_outside_emax(v: TrackViewV3) -> bool:
    """Exact 1:1 mirror of S231NoRedQBlindingGuard.h:269 isTrackViewProvenOutsideEmax (fail-closed on NaN)."""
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


def is_track_view_prompt2h(v: TrackViewV3, q0_raw: float, q1_raw: float) -> bool:
    """Exact 1:1 mirror of S231NoRedQBlindingGuard.h:291 isTrackViewPrompt2H."""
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


def is_track_view_negmirror(v: TrackViewV3, q0_raw: float, q1_raw: float) -> bool:
    """Exact 1:1 mirror of S231NoRedQBlindingGuard.h isTrackViewNegMirror (both q0,q1 finite required!)."""
    if not v.has_calibrated_time:
        return False
    if not (math.isfinite(q0_raw) and math.isfinite(q1_raw)):
        return False
    any_q30 = (q0_raw >= VN_W2_MIN_RAW_PC) or (q1_raw >= VN_W2_MIN_RAW_PC)
    if not any_q30:
        return False
    if not (v.valid_down_ref and v.valid_vn0_cal and v.valid_vn1_cal):
        return False
    if not (math.isfinite(v.dt0_ns) and math.isfinite(v.dt1_ns)):
        return False
    dt_min = min(v.dt0_ns, v.dt1_ns)
    dt_max = max(v.dt0_ns, v.dt1_ns)
    return (NEGMIRROR_DT_MIN_NS <= dt_min < NEGMIRROR_DT_TRIGGER_NS) and (dt_max <= NEGMIRROR_DT_MAX_NS)


def evaluate_noredq_blinding_v3(ev: EventInputV3) -> GuardDecisionV3:
    """Exact 1:1 Python mirror of S231Blinding::evaluate() in S231NoRedQBlindingGuard.h (synced #49)."""
    out = GuardDecisionV3(blinded=True, in_union_emax=True)

    # 0. Fail-closed on invalid run <= 0 for real Data (exact parity with S231NoRedQBlindingGuard.h:333-339)
    if (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) <= 0):
        out.bad_bcid_3564 = (abs(int(ev.dist_coll)) >= BAD_BCID_SENTINEL_ABS)
        out.cr_flags_mask = FLAG_IN_UNION_EMAX | (FLAG_BAD_BCID_3564 if out.bad_bcid_3564 else 0)
        out.blinded = True
        out.in_union_emax = True
        out.reason = "InvalidRunZero"
        return out

    # 1. Hard -3564 BCID sentinel guard BEFORE any colliding/non-colliding accounting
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

    # 2. Union envelope across {4ST, Rot3ST, Orig3ST}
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
        # Sync #49: require BOTH r_max_s123_mm and r_max_all_mm in (105, 500) matching provenOuterR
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

    # 3. Normal VetoNu raw charge & waveform status checks (strictly NoRedQ!)
    dead_vn = bool(ev.dead_vetonu_hv) or (
        (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) in DEAD_VETONU_HV_RUNS)
    )
    vn0_gtim = is_strict_good_timing_status(ev.vn0_status)
    vn1_gtim = is_strict_good_timing_status(ev.vn1_status)

    out.is_w1_prompt2h = is_coll and (not dead_vn) and (n_valid > 0) and vn0_gtim and vn1_gtim and all_prompt2h
    out.is_w2_negmirror = is_coll and (not dead_vn) and (n_valid > 0) and vn0_gtim and vn1_gtim and all_negmirror

    # Sync #49: W3 VetoGm prompt strictly requires valid VetoGm timing (fail-closed if uncalibrated!)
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

    # 4. MC, Cosmic, and Unblinded 2022-2024 Data (strictly 0 < run <= 17230)
    if ev.is_mc or ev.is_cosmic or (0 < int(ev.run) <= UNBLINDED_MAX_RUN):
        out.blinded = False
        out.reason = "Allowed"
        return out

    # 5. STRICT FAIL-CLOSED FIREWALL FOR 2025-2026 DATA (is_mc == False && run > 17230)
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


def evaluate_and_audit_v3(ev: EventInputV3, ctr: BlindingAuditCountersV3) -> GuardDecisionV3:
    ctr.n_checked_total += 1
    is_data_2526_or_invalid = (not ev.is_mc) and (not ev.is_cosmic) and (int(ev.run) <= 0 or int(ev.run) > UNBLINDED_MAX_RUN)
    if is_data_2526_or_invalid:
        ctr.n_checked_data_2526 += 1
    d = evaluate_noredq_blinding_v3(ev)
    if d.bad_bcid_3564:
        ctr.n_bad_bcid_3564 += 1
    if is_data_2526_or_invalid:
        if d.blinded:
            ctr.n_blocked_data_2526 += 1
        else:
            ctr.n_allowed_cr_data_2526 += 1
    return d


def verify_stored_row_safe_v3(
    is_mc: bool,
    run: int,
    flags_s231: int,
    decision: GuardDecisionV3 | None,
    ctr: BlindingAuditCountersV3,
) -> bool:
    """Exact 1:1 mirror of S231Blinding::verifyStoredRowSafe() (synced #49)."""
    if is_mc:
        return True
    if int(run) <= 0:
        ctr.blinding_leaked_data_2526 += 1
        return False
    if int(run) <= UNBLINDED_MAX_RUN:
        return True
    bad_bcid = (flags_s231 & FLAG_BAD_BCID_3564) != 0
    flag_is_mc = (flags_s231 & FLAG_IS_MC) != 0
    is_coll = (flags_s231 & FLAG_IS_COLL) != 0
    is_noncoll = (flags_s231 & FLAG_IS_NONCOLL_VALID) != 0
    in_emax = (flags_s231 & FLAG_IN_UNION_EMAX) != 0
    is_w12 = (flags_s231 & (FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
    dead_vn = ((flags_s231 & FLAG_DEAD_VN_HV) != 0) or (int(run) in DEAD_VETONU_HV_RUNS)
    dec_blinded = (decision is not None) and bool(decision.blinded)
    if (
        bad_bcid
        or flag_is_mc
        or (is_coll == is_noncoll)
        or dec_blinded
        or (dead_vn and is_w12)
        or (is_coll and in_emax and not is_w12)
    ):
        ctr.blinding_leaked_data_2526 += 1
        return False
    return True


# ---------------------------------------------------------------------------
# 3b. Lightweight Pure-Python WorkerTimingCalibrator (1:1 w/ TimingCalibration.cxx)
# ---------------------------------------------------------------------------

def _safe_float(v: Any, default: float = NAN) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _wrap_lhc_clock(dt_ns: float) -> float:
    return (dt_ns - LHC_CLOCK_PERIOD_NS * round(dt_ns / LHC_CLOCK_PERIOD_NS)) if math.isfinite(dt_ns) else NAN


def _wrap_positive_lhc_clock(t_ns: float) -> float:
    if not math.isfinite(t_ns):
        return NAN
    x = math.fmod(t_ns, LHC_CLOCK_PERIOD_NS)
    return (x + LHC_CLOCK_PERIOD_NS) if x < 0.0 else x


def _period_for_data_run(run: int) -> str:
    """Exact mirror of TimingCalibrator::periodForDataRun (TimingCalibration.cxx:1185)."""
    r = int(run)
    if r < 10000:
        return "2022"
    if r < 14000:
        return "2023"
    if r < CALONU_RUN_MIN:
        return "2024_preCaloNu"
    if r <= CALONU_RUN_MAX:
        return "2024_CaloNu"
    if r <= UNBLINDED_MAX_RUN:
        return "2024_postCaloNu"
    if r < RUN_BOUNDARY_2025_2026:
        return "2025"
    return "2026"


def _eval_piecewise_linear(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    n = min(len(xs), len(ys))
    if n == 0 or not math.isfinite(x):
        return 0.0
    if n == 1 or x <= xs[0]:
        return _safe_float(ys[0], 0.0)
    if x >= xs[n - 1]:
        return _safe_float(ys[n - 1], 0.0)
    for k in range(n - 1):
        xk = _safe_float(xs[k], NAN)
        xk1 = _safe_float(xs[k + 1], NAN)
        if math.isfinite(xk) and math.isfinite(xk1) and xk <= x <= xk1:
            dx = xk1 - xk
            yk = _safe_float(ys[k], 0.0)
            if dx <= 0.0:
                return yk
            yk1 = _safe_float(ys[k + 1], yk)
            return yk + ((x - xk) / dx) * (yk1 - yk)
    return _safe_float(ys[n - 1], 0.0)


def _cholesky_solve_ones(mat: list[list[float]]) -> list[float] | None:
    """Pure-Python FP64 Cholesky solve C x = 1 for small SPD matrix (m <= 12)."""
    m = len(mat)
    if m == 0:
        return None
    L = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1):
            s = mat[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                if not (math.isfinite(s) and s > 1.0e-14):
                    return None
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    # Forward solve L y = 1
    y = [0.0] * m
    for i in range(m):
        s = 1.0
        for k in range(i):
            s -= L[i][k] * y[k]
        y[i] = s / L[i][i]
    # Backward solve L^T x = y
    x = [0.0] * m
    for i in range(m - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, m):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


class WorkerTimingCalibrator:
    """Pure-Python exact mirror of TimingCalibrator::calibrateDataEvent + Cholesky GLS Trimmed3Sigma.

    Used inside the Env A Condor worker on calibrated Data runs (especially run > 17230) so
    NoRedQBlindingGuard v3.0 preserves 100% of W2 Neg-Mirror CRs and agrees 1:1 with s231_fast_soa_builder.cxx!
    """

    def __init__(self, calib_dir: Path | None):
        self.runs: dict[int, dict[str, Any]] = {}
        self.periods: dict[str, dict[str, Any]] = {}
        self.grid_n = 12
        self.grid_min = -150.0
        self.grid_step = 25.0
        if calib_dir is None:
            return
        if not calib_dir.is_dir():
            raise FileNotFoundError(f"WorkerTimingCalibrator: --calib-dir does not exist: {calib_dir}")
        ro_p = calib_dir / "ref_offsets_run3.json"
        tm_p = calib_dir / "tof_maps_run3.json"
        if not ro_p.is_file():
            raise FileNotFoundError(f"WorkerTimingCalibrator: missing required {ro_p}")
        if not tm_p.is_file():
            raise FileNotFoundError(f"WorkerTimingCalibrator: missing required {tm_p}")
        raw_ro = json.loads(ro_p.read_text(encoding="utf-8"))
        for r_str, entry in raw_ro.get("runs", {}).items():
            if str(r_str).isdigit():
                self.runs[int(r_str)] = entry
        raw_tm = json.loads(tm_p.read_text(encoding="utf-8"))
        self.grid_n = int(raw_tm.get("grid_n", 12))
        self.grid_min = _safe_float(raw_tm.get("grid_min_mm", -150.0), -150.0)
        gmax = _safe_float(raw_tm.get("grid_max_mm", 150.0), 150.0)
        self.grid_step = (gmax - self.grid_min) / float(max(1, self.grid_n))
        self.periods = raw_tm.get("periods", {})

    def has_run(self, run: int) -> bool:
        return int(run) in self.runs

    def get_trig_rel_ref(self, run: int, ch_idx: int) -> float:
        ro = self.runs.get(int(run))
        if ro is None or not (0 <= ch_idx < len(_TIMING_CH_META)):
            return NAN
        co = (ro.get("channels") or {}).get(_TIMING_CH_META[ch_idx][0])
        if not co:
            return NAN
        return _safe_float(co.get("t_trig_rel_ref"), NAN)

    def _grid_idx(self, x_mm: float, y_mm: float) -> int:
        ix = max(0, min(self.grid_n - 1, int(math.floor((x_mm - self.grid_min) / self.grid_step))))
        iy = max(0, min(self.grid_n - 1, int(math.floor((y_mm - self.grid_min) / self.grid_step))))
        return ix * self.grid_n + iy

    def _cov_model_for_period(self, period: str) -> dict[str, float]:
        pmap = self.periods.get(period)
        raw_cm = (pmap or {}).get("covariance_model") if isinstance(pmap, dict) else None
        if not isinstance(raw_cm, dict):
            return dict(_DEFAULT_GLS_COV_MODEL)
        out = {}
        for k, dv in _DEFAULT_GLS_COV_MODEL.items():
            out[k] = _safe_float(raw_cm.get(k, dv), dv)
        return out

    def _pair_calib_for_period(self, period: str, ch_name: str) -> dict[str, Any] | None:
        pmap = self.periods.get(period)
        if not isinstance(pmap, dict):
            return None
        tpc = pmap.get("timing_pair_calib")
        if not isinstance(tpc, dict):
            return None
        ent = tpc.get(ch_name)
        return ent if isinstance(ent, dict) else None

    def _lookup(self, period: str, ch_name: str, default_sig: float, x_mm: float, y_mm: float, q_raw: float) -> tuple[float, float, float]:
        pmap = self.periods.get(period)
        if not pmap:
            return 0.0, 0.0, default_sig
        ch_m = (pmap.get("channels") or {}).get(ch_name)
        if not ch_m:
            return 0.0, 0.0, default_sig
        cell = self._grid_idx(x_mm, y_mm)
        t_bar_arr = ch_m.get("t_bar", ())
        t_bar = _safe_float(t_bar_arr[cell], 0.0) if cell < len(t_bar_arr) else 0.0
        tw = _eval_piecewise_linear(ch_m.get("time_walk_q", ()), ch_m.get("time_walk_dt", ()), q_raw)
        hpl_arr = ch_m.get("has_power_law", ())
        has_pl = bool(hpl_arr[cell]) if cell < len(hpl_arr) else False
        sig2d_arr = ch_m.get("sigma_2d", ())
        sig2d = _safe_float(sig2d_arr[cell], default_sig) if cell < len(sig2d_arr) else default_sig
        if has_pl and math.isfinite(q_raw) and q_raw > 1.0:
            amp = _safe_float(ch_m["amp_a"][cell], NAN)
            pwr = _safe_float(ch_m["power_a"][cell], NAN)
            flr = _safe_float(ch_m["floor_c"][cell], NAN)
            sig = math.hypot(amp * (q_raw ** (-pwr)), flr) if (math.isfinite(amp) and math.isfinite(pwr) and math.isfinite(flr)) else sig2d
        else:
            sig = sig2d
        if ch_name in ("VetoNu0", "VetoNu1") and math.isfinite(sig2d):
            sig = max(sig, 0.82 * sig2d)
        if not (math.isfinite(sig) and sig >= 0.05):
            sig = default_sig
        return t_bar, tw, sig

    @staticmethod
    def _channel_cov(a: int, b: int, sig_cal: list[float], is_dig2: list[bool], cov_m: dict[str, float]) -> float:
        """Exact mirror of TimingCalibration.cxx:578 computeChannelCovarianceDirectExp."""
        sa, sb = sig_cal[a], sig_cal[b]
        if not (math.isfinite(sa) and math.isfinite(sb) and sa > 0.0 and sb > 0.0):
            return 0.0
        rho_st = min(max(cov_m["rho_same_station"], 0.0), 0.95)
        rho_pl = min(max(cov_m["rho_same_plate"], rho_st), 0.98)
        sig_brd = cov_m["sigma_shared_board_ns"]
        sig_trk = cov_m["sigma_track_extrap_ns"]
        sig_glb = cov_m["sigma_global_common_ns"]
        if rho_pl <= 0.0 and rho_st <= 0.0 and sig_brd <= 0.0 and sig_trk <= 0.0 and sig_glb <= 0.0:
            return (sa * sa) if a == b else 0.0
        c = 0.0
        if a == b:
            c += (1.0 - rho_pl) * sa * sa
        if _TIMING_CH_META[a][1] == _TIMING_CH_META[b][1]:
            c += rho_st * sa * sb
        if _TIMING_CH_META[a][2] == _TIMING_CH_META[b][2]:
            c += (rho_pl - rho_st) * sa * sb
        if sig_brd > 0.0 and (is_dig2[a] == is_dig2[b]):
            c += sig_brd * sig_brd
        if sig_trk > 0.0:
            lz = max(0.05, cov_m["track_corr_length_m"])
            dz = abs(_TIMING_CH_META[a][3] - _TIMING_CH_META[b][3])
            c += sig_trk * sig_trk * math.exp(-dz / lz)
        if sig_glb > 0.0:
            c += sig_glb * sig_glb
        return c

    def _solve_gls(
        self,
        active: list[int],
        t_cal: list[float],
        sig_cal: list[float],
        is_dig2: list[bool],
        cov_m: dict[str, float],
    ) -> tuple[bool, float, dict[int, float]]:
        m = len(active)
        if m == 0:
            return False, NAN, {}
        mat = [
            [self._channel_cov(active[i], active[j], sig_cal, is_dig2, cov_m) for j in range(m)]
            for i in range(m)
        ]
        x = _cholesky_solve_ones(mat)
        if x is not None:
            s_x = sum(x)
            if math.isfinite(s_x) and s_x > 1.0e-14:
                w_map = {active[i]: x[i] / s_x for i in range(m)}
                t0 = sum(w_map[c] * t_cal[c] for c in active)
                if math.isfinite(t0):
                    return True, t0, w_map
        # Diagonal fallback if covariance matrix failed Cholesky
        inv_v = [1.0 / max(sig_cal[c] * sig_cal[c], 1.0e-6) for c in active]
        wsum = sum(inv_v)
        if not (math.isfinite(wsum) and wsum > 0.0):
            return False, NAN, {}
        w_map = {active[i]: inv_v[i] / wsum for i in range(m)}
        t0 = sum(w_map[c] * t_cal[c] for c in active)
        return math.isfinite(t0), t0, w_map

    def calibrate_view(
        self,
        run: int,
        pmt_status: Sequence[int],
        pmt_bcid: Sequence[float],
        pmt_trig: Sequence[float],
        pmt_q_raw: Sequence[float],
        plane_xy: Sequence[tuple[float, float]],
        *,
        return_anchor_info: bool = False,
    ) -> tuple[Any, ...]:
        """Exact mirror of TimingCalibrator::calibrateDataEvent + Cholesky GLS Trimmed3Sigma.

        plane_xy has 6 tuples for (vn, v1, v2, trig, ps1, ps2).
        Returns (has_cal, valid_down_ref, valid_vn0, dt0_ns, valid_vn1, dt1_ns) by default,
        or appends (anc_ch, anc_trig, anc_tcal, down_t0) when return_anchor_info=True.
        """
        ro = self.runs.get(int(run))
        if ro is None:
            base = (False, False, False, NAN, False, NAN)
            return (*base, -1, NAN, NAN, NAN) if return_anchor_info else base
        period = str(ro.get("period") or _period_for_data_run(run))
        ch_offs = ro.get("channels") or {}
        cov_m = self._cov_model_for_period(period)

        def _is_valid_pos(pl_i: int) -> tuple[bool, float, float]:
            px, py = plane_xy[pl_i]
            ok = math.isfinite(px) and math.isfinite(py) and abs(px) < 1000.0 and abs(py) < 1000.0
            return ok, float(px), float(py)

        # Exact mirror of TimingCalibrator::combineTimingPairWithStatus (TimingCalibration.cxx:1278-1371)
        def _comb_pair(i0: int, i1: int, ch_name: str, pl_i: int) -> tuple[int, float, float, float, float, bool]:
            st0, st1 = int(pmt_status[i0]), int(pmt_status[i1])
            b0, b1 = float(pmt_bcid[i0]), float(pmt_bcid[i1])
            tr0, tr1 = float(pmt_trig[i0]), float(pmt_trig[i1])
            q0, q1 = float(pmt_q_raw[i0]), float(pmt_q_raw[i1])
            g0 = is_strict_good_timing_status(st0)
            g1 = is_strict_good_timing_status(st1)
            d0 = (st0 >= 0) and ((st0 & WAVE_BIT_TIMING_SHIFTED) != 0)
            d1 = (st1 >= 0) and ((st1 & WAVE_BIT_TIMING_SHIFTED) != 0)
            vpos, x_mm, _ = _is_valid_pos(pl_i)
            pcal = self._pair_calib_for_period(period, ch_name)
            pcal_valid = bool(pcal and pcal.get("valid", False))

            if g0 and g1:
                if d0 != d1:
                    return -1, NAN, NAN, NAN, 1.0, False
                if not all(math.isfinite(v) for v in (b0, b1, tr0, tr1, q0, q1)):
                    return -1, NAN, NAN, NAN, 1.0, False
                delta_ba = _wrap_lhc_clock(b1 - b0)
                if not math.isfinite(delta_ba):
                    return -1, NAN, NAN, NAN, 1.0, False
                if pcal_valid and vpos and math.isfinite(x_mm):
                    dt_ref = _safe_float(pcal.get("dt_ref_ns"), 0.0)
                    slope_lr = _safe_float(pcal.get("slope_lr_ns_per_mm"), 0.0)
                    max_res = _safe_float(pcal.get("max_abs_resid_ns"), 3.5)
                    r_lr = _wrap_lhc_clock(delta_ba - dt_ref - slope_lr * x_mm)
                    if (not math.isfinite(r_lr)) or abs(r_lr) > max_res or abs(tr1 - tr0) > 10.0:
                        return -1, NAN, NAN, NAN, 1.0, False
                else:
                    if abs(delta_ba) > 8.5 or abs(tr1 - tr0) > 10.0:
                        return -1, NAN, NAN, NAN, 1.0, False
                bcid_c = _wrap_positive_lhc_clock(b0 + 0.5 * delta_ba)
                trig_c = 0.5 * (tr0 + tr1)
                raw_st = WAVE_BIT_TIMING_SHIFTED if d0 else 0
                return raw_st, bcid_c, trig_c, q0 + q1, 1.0, d0

            # Single-PMT saturation rescue strictly for WaveOverflow-only bad partner
            if g0 != g1:
                if not (pcal_valid and bool(pcal.get("enable_single_pmt_rescue", False)) and vpos and math.isfinite(x_mm) and d0 == d1):
                    return -1, NAN, NAN, NAN, 1.0, False
                st_bad = st1 if g0 else st0
                if st_bad < 0:
                    return -1, NAN, NAN, NAN, 1.0, False
                if (st_bad & WAVE_BIT_OVERFLOW) == 0:
                    return -1, NAN, NAN, NAN, 1.0, False
                if (st_bad & ~(WAVE_BIT_OVERFLOW | WAVE_BIT_TIMING_SHIFTED)) != 0:
                    return -1, NAN, NAN, NAN, 1.0, False
                bg, trg, qg = (b0, tr0, q0) if g0 else (b1, tr1, q1)
                if not (math.isfinite(bg) and math.isfinite(trg) and math.isfinite(qg)):
                    return -1, NAN, NAN, NAN, 1.0, False
                d_exp = _safe_float(pcal.get("dt_ref_ns"), 0.0) + _safe_float(pcal.get("slope_lr_ns_per_mm"), 0.0) * x_mm
                half_shift = (+0.5 * d_exp) if g0 else (-0.5 * d_exp)
                raw_st = WAVE_BIT_TIMING_SHIFTED if d0 else 0
                return raw_st, _wrap_positive_lhc_clock(bg + half_shift), trg + half_shift, 2.0 * qg, math.sqrt(2.0), d0

            return -1, NAN, NAN, NAN, 1.0, False

        t01 = _comb_pair(6, 7, "Timing01", 3)
        t23 = _comb_pair(8, 9, "Timing23", 3)
        # (ch_idx, status, bcid, trig, q_raw, plane_idx, sigma_scale, is_dig2)
        def _is_d2(st: int) -> bool:
            return (st >= 0) and ((st & WAVE_BIT_TIMING_SHIFTED) != 0)

        ch_inputs: list[tuple[int, int, float, float, float, int, float, bool]] = [
            (0, int(pmt_status[0]), float(pmt_bcid[0]), float(pmt_trig[0]), float(pmt_q_raw[0]), 0, 1.0, _is_d2(int(pmt_status[0]))),
            (1, int(pmt_status[1]), float(pmt_bcid[1]), float(pmt_trig[1]), float(pmt_q_raw[1]), 0, 1.0, _is_d2(int(pmt_status[1]))),
            (2, int(pmt_status[2]), float(pmt_bcid[2]), float(pmt_trig[2]), float(pmt_q_raw[2]), 1, 1.0, _is_d2(int(pmt_status[2]))),
            (3, int(pmt_status[3]), float(pmt_bcid[3]), float(pmt_trig[3]), float(pmt_q_raw[3]), 1, 1.0, _is_d2(int(pmt_status[3]))),
            (4, int(pmt_status[4]), float(pmt_bcid[4]), float(pmt_trig[4]), float(pmt_q_raw[4]), 2, 1.0, _is_d2(int(pmt_status[4]))),
            (5, int(pmt_status[5]), float(pmt_bcid[5]), float(pmt_trig[5]), float(pmt_q_raw[5]), 2, 1.0, _is_d2(int(pmt_status[5]))),
            (6, t01[0], t01[1], t01[2], t01[3], 3, t01[4], t01[5]),
            (7, t23[0], t23[1], t23[2], t23[3], 3, t23[4], t23[5]),
            (8, int(pmt_status[10]), float(pmt_bcid[10]), float(pmt_trig[10]), float(pmt_q_raw[10]), 4, 1.0, _is_d2(int(pmt_status[10]))),
            (9, int(pmt_status[11]), float(pmt_bcid[11]), float(pmt_trig[11]), float(pmt_q_raw[11]), 5, 1.0, _is_d2(int(pmt_status[11]))),
            (10, int(pmt_status[12]), float(pmt_bcid[12]), float(pmt_trig[12]), float(pmt_q_raw[12]), 4, 1.0, _is_d2(int(pmt_status[12]))),
            (11, int(pmt_status[13]), float(pmt_bcid[13]), float(pmt_trig[13]), float(pmt_q_raw[13]), 5, 1.0, _is_d2(int(pmt_status[13]))),
        ]

        elig = [False] * 12
        elig_anc = [False] * 12
        t1 = [NAN] * 12
        t_trig_rel = [NAN] * 12
        trig_raw = [NAN] * 12
        q_arr = [NAN] * 12
        pl_arr = [0] * 12
        sig_scale_arr = [1.0] * 12
        is_dig2_arr = [False] * 12

        for c, st, bt, tt, qr, pl_i, s_sc, d2 in ch_inputs:
            name, _, _, _, mip_thr, _ = _TIMING_CH_META[c]
            co = ch_offs.get(name)
            if not co or not is_strict_good_timing_status(st):
                continue
            if not (math.isfinite(bt) and math.isfinite(tt) and math.isfinite(qr)):
                continue
            min_q = 10.0 if c in (0, 1) else mip_thr
            if qr <= min_q:
                continue
            ref_b = _safe_float(co.get("t_ref_bcid"), NAN)
            ref_t = _safe_float(co.get("t_trig_rel_ref"), NAN)
            if not (math.isfinite(ref_b) and math.isfinite(ref_t)):
                continue
            elig[c] = True
            elig_anc[c] = (qr > mip_thr) and (c >= 2)
            t1[c] = _wrap_lhc_clock(bt - ref_b)
            t_trig_rel[c] = tt - ref_t
            trig_raw[c] = tt
            q_arr[c] = qr
            pl_arr[c] = pl_i
            sig_scale_arr[c] = s_sc
            is_dig2_arr[c] = d2

        # Station trigger consensus & exact C++ anchor selection (TimingCalibration.cxx:100-129, 1935-2000)
        st_meds: list[float] = []
        for s_id in (1, 2, 3, 4):
            vals = sorted(t_trig_rel[c] for c in range(2, 12) if elig_anc[c] and _TIMING_CH_META[c][1] == s_id)
            if vals:
                m_val = vals[len(vals) // 2] if (len(vals) % 2 == 1) else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
                st_meds.append(m_val)
        st_meds.sort()
        st_med_all = (
            st_meds[len(st_meds) // 2]
            if (len(st_meds) % 2 == 1)
            else (0.5 * (st_meds[len(st_meds) // 2 - 1] + st_meds[len(st_meds) // 2]) if st_meds else 0.0)
        )

        def _pick_anc(mask: list[bool]) -> int:
            if mask[6] or mask[7]:
                if mask[6] and mask[7]:
                    return 7 if q_arr[7] >= q_arr[6] else 6
                return 7 if mask[7] else 6
            anc_best = -1
            best_q = -1.0
            for cand in (4, 5, 2, 3, 8, 9, 10, 11):
                if mask[cand] and q_arr[cand] > best_q:
                    best_q = q_arr[cand]
                    anc_best = cand
            return anc_best

        anc = _pick_anc(elig_anc)
        if anc < 0:
            base = (True, False, False, NAN, False, NAN)
            return (*base, -1, NAN, NAN, NAN) if return_anchor_info else base
        if len(st_meds) >= 3 and abs(t_trig_rel[anc] - st_med_all) > MAX_ANCHOR_MISMATCH_NS:
            cons = [elig_anc[c] and abs(t_trig_rel[c] - st_med_all) <= MAX_ANCHOR_MISMATCH_NS for c in range(12)]
            new_anc = _pick_anc(cons)
            if new_anc >= 0:
                anc = new_anc

        t_cal = [NAN] * 12
        sig_cal = [NAN] * 12
        valid_ch = [False] * 12
        for c in range(12):
            if not elig[c]:
                continue
            d_trig = t_trig_rel[c] - t_trig_rel[anc]
            dt_w = _wrap_lhc_clock(t1[c] - t1[anc])
            n_shift = round((d_trig - dt_w) / LHC_CLOCK_PERIOD_NS)
            r_unwrap = abs(d_trig - (dt_w + LHC_CLOCK_PERIOD_NS * n_shift))
            t2 = t1[anc] + dt_w + LHC_CLOCK_PERIOD_NS * n_shift
            if r_unwrap > MAX_UNWRAP_RESIDUAL_NS or not math.isfinite(t2):
                continue
            name, _, _, _, _, def_sig = _TIMING_CH_META[c]
            vpos, px, py = _is_valid_pos(pl_arr[c])
            if vpos:
                t_bar, tw, sig = self._lookup(period, name, def_sig, px, py, q_arr[c])
                t_cal[c] = t2 - t_bar - tw
                sig_cal[c] = sig * sig_scale_arr[c]
            else:
                t_cal[c] = t2
                sig_cal[c] = def_sig * sig_scale_arr[c]
            valid_ch[c] = True

        # Exact computeEffectiveExcludeMask (TimingCalibration.cxx:549-574):
        # Exclude ONLY when BOTH Timing01 (6) and Timing23 (7) are valid!
        excl_ch: set[int] = set()
        if valid_ch[6] and valid_ch[7]:
            vpos_tr, _, y_trig = _is_valid_pos(3)
            if vpos_tr and y_trig > 20.0:
                excl_ch.add(6)
            elif vpos_tr and y_trig < -20.0:
                excl_ch.add(7)
            else:
                excl_ch.add(6 if q_arr[7] >= q_arr[6] else 7)

        active = [c for c in range(2, 12) if valid_ch[c] and (c not in excl_ch)]
        if not active:
            base = (True, False, valid_ch[0], NAN, valid_ch[1], NAN)
            return (*base, anc, trig_raw[anc], t_cal[anc], NAN) if return_anchor_info else base

        # Exact Cholesky GLS + iterative <= 3-step > 3.5 sigma LOO outlier removal (TimingCalibration.cxx:3034-3074)
        ok_fit, t0_dn, _ = self._solve_gls(active, t_cal, sig_cal, is_dig2_arr, cov_m)
        if not ok_fit:
            base = (True, False, valid_ch[0], NAN, valid_ch[1], NAN)
            return (*base, anc, trig_raw[anc], t_cal[anc], NAN) if return_anchor_info else base

        init_n_st = len({_TIMING_CH_META[c][1] for c in active})
        if len(active) >= 3 and init_n_st >= 2:
            for _ in range(3):
                if len(active) < 3:
                    break
                worst_c = -1
                worst_pull = 3.5
                for c in active:
                    rem = [k for k in active if k != c]
                    if len({_TIMING_CH_META[k][1] for k in rem}) < 2:
                        continue
                    ok_loo, t0_loo, w_loo = self._solve_gls(rem, t_cal, sig_cal, is_dig2_arr, cov_m)
                    if not ok_loo:
                        continue
                    c_cc = self._channel_cov(c, c, sig_cal, is_dig2_arr, cov_m)
                    cross = sum(w_loo[j] * self._channel_cov(c, j, sig_cal, is_dig2_arr, cov_m) for j in rem)
                    quad = sum(
                        w_loo[j] * w_loo[k] * self._channel_cov(j, k, sig_cal, is_dig2_arr, cov_m)
                        for j in rem for k in rem
                    )
                    var_loo = c_cc - 2.0 * cross + quad
                    if not (math.isfinite(var_loo) and var_loo > 0.0):
                        continue
                    pull = abs(t_cal[c] - t0_loo) / math.sqrt(var_loo)
                    if math.isfinite(pull) and pull > worst_pull:
                        worst_pull = pull
                        worst_c = c
                if worst_c < 0:
                    break
                active.remove(worst_c)
                ok_fit, t0_dn, _ = self._solve_gls(active, t_cal, sig_cal, is_dig2_arr, cov_m)
                if not ok_fit:
                    t0_dn = NAN
                    break

        dn_valid = math.isfinite(t0_dn) and (len(active) >= 1)
        dt0 = (t_cal[0] - t0_dn) if (dn_valid and valid_ch[0]) else NAN
        dt1 = (t_cal[1] - t0_dn) if (dn_valid and valid_ch[1]) else NAN
        base = (True, dn_valid, valid_ch[0], dt0, valid_ch[1], dt1)
        return (*base, anc, trig_raw[anc], t_cal[anc], t0_dn) if return_anchor_info else base


# ---------------------------------------------------------------------------
# 4. Exact IEEE-754 FP64 RK4 Field Propagator (`FaserFieldTable_v2.root`)
# ---------------------------------------------------------------------------

class RK4FieldPropagator:
    """Vectorized FP64 Lorentz-ODE RK4 propagator through FaserFieldTable_v2.root (8.13e-7 vs ACTS)."""

    def __init__(self, fieldmap_root: Path = DEFAULT_FIELDMAP_V2):
        import ROOT  # Env A lazy import

        if not fieldmap_root.is_file():
            raise FileNotFoundError(f"Missing FaserFieldTable_v2.root: {fieldmap_root}")
        fin = ROOT.TFile.Open(str(fieldmap_root), "READ")
        if not fin or fin.IsZombie():
            raise RuntimeError(f"Cannot open field map {fieldmap_root}")
        try:
            t = fin.Get("BFieldMap")
            if not t or int(t.GetEntries()) != 1:
                raise RuntimeError(f"Unexpected BFieldMap tree in {fieldmap_root}")
            t.GetEntry(0)
            self.nx = int(t.nmeshx)
            self.ny = int(t.nmeshy)
            self.nz = int(t.nmeshz)
            nf = int(t.nfield)
            if nf != self.nx * self.ny * self.nz:
                raise RuntimeError(f"Field map dimension mismatch: {nf} != {self.nx}*{self.ny}*{self.nz}")
            mx = np.frombuffer(t.meshx, dtype=np.float64, count=self.nx).copy()
            my = np.frombuffer(t.meshy, dtype=np.float64, count=self.ny).copy()
            mz = np.frombuffer(t.meshz, dtype=np.float64, count=self.nz).copy()
            scale_t = float(t.bscale) * 1.0e3  # 1e-7 kT -> 1e-4 T
            self.bx = np.frombuffer(t.fieldx, dtype=np.int16, count=nf).astype(np.float64) * scale_t
            self.by = np.frombuffer(t.fieldy, dtype=np.int16, count=nf).astype(np.float64) * scale_t
            self.bz = np.frombuffer(t.fieldz, dtype=np.int16, count=nf).astype(np.float64) * scale_t
            self.xmin, self.xmax = float(mx[0]), float(mx[-1])
            self.ymin, self.ymax = float(my[0]), float(my[-1])
            self.zmin, self.zmax = float(mz[0]), float(mz[-1])
            self.dx = float(mx[1] - mx[0])
            self.dy = float(my[1] - my[0])
            self.dz = float(mz[1] - mz[0])
        finally:
            fin.Close()

    def bfield_vec(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact trilinear lookup matching FaserFieldCache.h:158-161 (+1e-5 T outside box)."""
        bx = np.full(x.shape, FIELD_OUT_B_T, dtype=np.float64)
        by = np.full(x.shape, FIELD_OUT_B_T, dtype=np.float64)
        bz = np.full(x.shape, FIELD_OUT_B_T, dtype=np.float64)
        inside = (
            (x >= self.xmin) & (x <= self.xmax)
            & (y >= self.ymin) & (y <= self.ymax)
            & (z >= self.zmin) & (z <= self.zmax)
        )
        if np.any(inside):
            fx = (x[inside] - self.xmin) / self.dx
            fy = (y[inside] - self.ymin) / self.dy
            fz = (z[inside] - self.zmin) / self.dz
            ix = np.minimum(fx.astype(np.int64), self.nx - 2)
            iy = np.minimum(fy.astype(np.int64), self.ny - 2)
            iz = np.minimum(fz.astype(np.int64), self.nz - 2)
            tx, ty, tz = fx - ix, fy - iy, fz - iz
            sy = self.nz
            sx = self.ny * self.nz
            i000 = ix * sx + iy * sy + iz
            i001, i010 = i000 + 1, i000 + sy
            i011, i100 = i010 + 1, i000 + sx
            i101, i110 = i100 + 1, i100 + sy
            i111 = i110 + 1
            w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz)
            w001 = (1.0 - tx) * (1.0 - ty) * tz
            w010 = (1.0 - tx) * ty * (1.0 - tz)
            w011 = (1.0 - tx) * ty * tz
            w100 = tx * (1.0 - ty) * (1.0 - tz)
            w101 = tx * (1.0 - ty) * tz
            w110 = tx * ty * (1.0 - tz)
            w111 = tx * ty * tz
            for dst, tbl in ((bx, self.bx), (by, self.by), (bz, self.bz)):
                dst[inside] = (
                    w000 * tbl[i000] + w001 * tbl[i001] + w010 * tbl[i010] + w011 * tbl[i011]
                    + w100 * tbl[i100] + w101 * tbl[i101] + w110 * tbl[i110] + w111 * tbl[i111]
                )
        return bx, by, bz

    def propagate_to_z(
        self,
        x0: np.ndarray,
        y0: np.ndarray,
        z0: np.ndarray,
        sx0: np.ndarray,
        sy0: np.ndarray,
        p_gev: np.ndarray,
        q: np.ndarray,
        z_target: float,
        n_steps: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact right-handed Lorentz ODE RK4 propagation from z0[i] to z_target."""
        x = np.asarray(x0, dtype=np.float64).copy()
        y = np.asarray(y0, dtype=np.float64).copy()
        z = np.asarray(z0, dtype=np.float64).copy()
        sx = np.asarray(sx0, dtype=np.float64).copy()
        sy = np.asarray(sy0, dtype=np.float64).copy()
        p = np.maximum(np.asarray(p_gev, dtype=np.float64), 0.5)
        kq = np.asarray(q, dtype=np.float64) * C_LIGHT_GEV_PER_T_MM / p
        h = (float(z_target) - z) / float(max(1, n_steps))
        hh = 0.5 * h
        h6 = h / 6.0

        for _ in range(max(1, n_steps)):
            bx, by, bz = self.bfield_vec(x, y, z)
            a1 = np.sqrt(1.0 + sx * sx + sy * sy)
            k1sx = kq * a1 * (sx * sy * bx - (1.0 + sx * sx) * by + sy * bz)
            k1sy = kq * a1 * ((1.0 + sy * sy) * bx - sx * sy * by - sx * bz)

            x2, y2 = x + hh * sx, y + hh * sy
            sx2, sy2 = sx + hh * k1sx, sy + hh * k1sy
            bx, by, bz = self.bfield_vec(x2, y2, z + hh)
            a2 = np.sqrt(1.0 + sx2 * sx2 + sy2 * sy2)
            k2sx = kq * a2 * (sx2 * sy2 * bx - (1.0 + sx2 * sx2) * by + sy2 * bz)
            k2sy = kq * a2 * ((1.0 + sy2 * sy2) * bx - sx2 * sy2 * by - sx2 * bz)

            x3, y3 = x + hh * sx2, y + hh * sy2
            sx3, sy3 = sx + hh * k2sx, sy + hh * k2sy
            bx, by, bz = self.bfield_vec(x3, y3, z + hh)
            a3 = np.sqrt(1.0 + sx3 * sx3 + sy3 * sy3)
            k3sx = kq * a3 * (sx3 * sy3 * bx - (1.0 + sx3 * sx3) * by + sy3 * bz)
            k3sy = kq * a3 * ((1.0 + sy3 * sy3) * bx - sx3 * sy3 * by - sx3 * bz)

            x4, y4 = x + h * sx3, y + h * sy3
            sx4, sy4 = sx + h * k3sx, sy + h * k3sy
            bx, by, bz = self.bfield_vec(x4, y4, z + h)
            a4 = np.sqrt(1.0 + sx4 * sx4 + sy4 * sy4)
            k4sx = kq * a4 * (sx4 * sy4 * bx - (1.0 + sx4 * sx4) * by + sy4 * bz)
            k4sy = kq * a4 * ((1.0 + sy4 * sy4) * bx - sx4 * sy4 * by - sx4 * bz)

            x = x + h6 * (sx + 2.0 * sx2 + 2.0 * sx3 + sx4)
            y = y + h6 * (sy + 2.0 * sy2 + 2.0 * sy3 + sy4)
            sx = sx + h6 * (k1sx + 2.0 * k2sx + 2.0 * k3sx + k4sx)
            sy = sy + h6 * (k1sy + 2.0 * k2sy + 2.0 * k3sy + k4sy)
            z = z + h
        return x, y, sx, sy

    def extrapolate_all_planes(
        self,
        valid: np.ndarray,
        x0: np.ndarray, y0: np.ndarray, z0: np.ndarray,
        px0: np.ndarray, py0: np.ndarray, pz0: np.ndarray, p0: np.ndarray,
        x1: np.ndarray, y1: np.ndarray, z1: np.ndarray,
        px1: np.ndarray, py1: np.ndarray, pz1: np.ndarray, p1: np.ndarray,
        charge: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Batch-extrapolate all valid tracks to all 7 FASER planes (VetoNu/V1/V2/Trig/PS1/PS2/Calo)."""
        n = len(valid)
        out: dict[str, np.ndarray] = {}
        for pl in ("vn", "v1", "v2", "trig", "ps1", "ps2", "calo"):
            out[f"x_{pl}"] = np.full(n, NAN, dtype=np.float32)
            out[f"y_{pl}"] = np.full(n, NAN, dtype=np.float32)

        ok_up = (
            (valid != 0)
            & np.isfinite(x0) & np.isfinite(y0) & np.isfinite(z0)
            & np.isfinite(px0) & np.isfinite(py0) & np.isfinite(pz0) & (pz0 > 1.0e-6)
            & np.isfinite(p0) & (p0 > 0.0)
        )
        idx_up = np.nonzero(ok_up)[0]
        if idx_up.size > 0:
            x = x0[idx_up].astype(np.float64)
            y = y0[idx_up].astype(np.float64)
            z = z0[idx_up].astype(np.float64)
            sx = (px0[idx_up] / pz0[idx_up]).astype(np.float64)
            sy = (py0[idx_up] / pz0[idx_up]).astype(np.float64)
            p = p0[idx_up].astype(np.float64)
            q = charge[idx_up].astype(np.float64)
            for pl, z_tgt, nst in Z_PLANES_UPSTREAM:
                x, y, sx, sy = self.propagate_to_z(x, y, z, sx, sy, p, q, z_tgt, nst)
                z = np.full_like(z, z_tgt)
                x_san = np.where(np.isfinite(x) & (np.abs(x) < EXTRAP_SENTINEL_ABS), x, NAN)
                y_san = np.where(np.isfinite(y) & (np.abs(y) < EXTRAP_SENTINEL_ABS), y, NAN)
                out[f"x_{pl}"][idx_up] = x_san.astype(np.float32)
                out[f"y_{pl}"][idx_up] = y_san.astype(np.float32)

        ok_dn = (
            (valid != 0)
            & np.isfinite(x1) & np.isfinite(y1) & np.isfinite(z1)
            & np.isfinite(px1) & np.isfinite(py1) & np.isfinite(pz1) & (pz1 > 1.0e-6)
            & np.isfinite(p1) & (p1 > 0.0)
        )
        idx_dn = np.nonzero(ok_dn)[0]
        if idx_dn.size > 0:
            x = x1[idx_dn].astype(np.float64)
            y = y1[idx_dn].astype(np.float64)
            z = z1[idx_dn].astype(np.float64)
            sx = (px1[idx_dn] / pz1[idx_dn]).astype(np.float64)
            sy = (py1[idx_dn] / pz1[idx_dn]).astype(np.float64)
            p = p1[idx_dn].astype(np.float64)
            q = charge[idx_dn].astype(np.float64)
            for pl, z_tgt, nst in Z_PLANES_DOWNSTREAM:
                x, y, sx, sy = self.propagate_to_z(x, y, z, sx, sy, p, q, z_tgt, nst)
                z = np.full_like(z, z_tgt)
                x_san = np.where(np.isfinite(x) & (np.abs(x) < EXTRAP_SENTINEL_ABS), x, NAN)
                y_san = np.where(np.isfinite(y) & (np.abs(y) < EXTRAP_SENTINEL_ABS), y, NAN)
                out[f"x_{pl}"][idx_dn] = x_san.astype(np.float32)
                out[f"y_{pl}"][idx_dn] = y_san.astype(np.float32)

        return out


# ---------------------------------------------------------------------------
# 5. Main Env A Compactor (Phys + PairedCov + TruthDenom -> Schema 23101 ROOT)
# ---------------------------------------------------------------------------

def _sf(t: Any, name: str, pres: set[str], default: float = NAN) -> float:
    if name not in pres:
        return default
    try:
        v = float(getattr(t, name))
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _si(t: Any, name: str, pres: set[str], default: int = 0) -> int:
    if name not in pres:
        return default
    try:
        return int(getattr(t, name))
    except Exception:
        return default


def _vf(vec: Any, idx: int, default: float = NAN, *, extrap: bool = False) -> float:
    if vec is None or idx < 0 or idx >= len(vec):
        return default
    try:
        v = float(vec[idx])
        if not math.isfinite(v) or (extrap and abs(v) >= EXTRAP_SENTINEL_ABS):
            return default
        return v
    except Exception:
        return default


def _vi(vec: Any, idx: int, default: int = 0) -> int:
    if vec is None or idx < 0 or idx >= len(vec):
        return default
    try:
        return int(vec[idx])
    except Exception:
        return default


def _compute_st0_spacepoint_isolation(
    sp_x: Any,
    sp_y: Any,
    sp_z: Any,
    ref_x: float,
    ref_y: float,
) -> tuple[int, int, float]:
    """Compute Station-0 (z in [-2050, -1750] mm) cone/annular SpacePoint isolation around track."""
    if sp_x is None or sp_y is None or sp_z is None or not (math.isfinite(ref_x) and math.isfinite(ref_y)):
        return -1, -1, NAN
    n = min(len(sp_x), len(sp_y), len(sp_z))
    if n <= 0:
        return 0, 0, NAN
    cone15 = 0
    ann15_50 = 0
    min_unassoc = float("inf")
    for k in range(n):
        z = float(sp_z[k])
        if not (-2050.0 <= z <= -1750.0):
            continue
        x = float(sp_x[k])
        y = float(sp_y[k])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        dr = math.hypot(x - ref_x, y - ref_y)
        if dr < 15.0:
            cone15 += 1
        elif dr <= 50.0:
            ann15_50 += 1
        if dr > 2.0 and dr < min_unassoc:
            min_unassoc = dr
    return cone15, ann15_50, (min_unassoc if math.isfinite(min_unassoc) else NAN)


def _classify_nt_truth(
    run: int,
    crossing_angle: float,
    t: Any,
    pres: set[str],
) -> dict[str, Any]:
    """Classify per-event MC truth directly from NtupleDumperAlg truth_* vectors."""
    from s231_athena_dual_reco import classify_truth_particles

    if "truth_pdg" not in pres or t.truth_pdg is None or len(t.truth_pdg) == 0:
        return classify_truth_particles(run, [], [], [], [], [], [], [], [], [], [], [])
    n = len(t.truth_pdg)
    gvec = lambda b: [float(getattr(t, b)[k]) for k in range(min(n, len(getattr(t, b))))] if (b in pres and getattr(t, b) is not None) else []
    pdgs = [int(t.truth_pdg[k]) for k in range(n)]
    return classify_truth_particles(
        run=run,
        pdgs=pdgs,
        pxs_mev=gvec("truth_px"),
        pys_mev=gvec("truth_py"),
        pzs_mev=gvec("truth_pz"),
        ms_mev=gvec("truth_m"),
        prod_xs=gvec("truth_prod_x"),
        prod_ys=gvec("truth_prod_y"),
        prod_zs=gvec("truth_prod_z"),
        dec_xs=gvec("truth_dec_x"),
        dec_ys=gvec("truth_dec_y"),
        dec_zs=gvec("truth_dec_z"),
        crossing_angle_urad=crossing_angle,
    )


def _eval_mfis_stratum_density(
    st: dict[str, Any], vx: float, vy: float, tx: float, ty: float, th: float, e_gev: float, *, is_own: bool
) -> float:
    """Exact Stage 229/230 MFIS stratum density in (x, y, tx, ty, E) space (submit_s229_condor.py:559-580)."""
    if st["pos_mode"] == "rect":
        x1, x2 = float(st["x_min_mm"]), float(st["x_max_mm"])
        y1, y2 = float(st["y_min_mm"]), float(st["y_max_mm"])
        tol = 1.0e-4 if is_own else 0.0
        if not (x1 - tol <= vx <= x2 + tol and y1 - tol <= vy <= y2 + tol):
            return 0.0
        area = (x2 - x1) * (y2 - y1)
    else:
        rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
        tol = 1.0e-4 if is_own else 0.0
        r = math.hypot(vx - float(st["xpos_mm"]), vy - float(st["ypos_mm"]))
        if not (math.isfinite(r) and rmin - tol <= r <= rmax + tol):
            return 0.0
        area = math.pi * (rmax * rmax - rmin * rmin)
    emin, emax = float(st["min_e_gev"]), float(st["max_e_gev"])
    eb = int(st.get("e_band", -1))
    if is_own or eb not in (0, 1):
        if not (emin * (1.0 - 1.0e-6) <= e_gev <= emax * (1.0 + 1.0e-6)):
            return 0.0
    elif (eb == 0 and not (emin * (1.0 - 1.0e-6) <= e_gev < emax)) or (
        eb == 1 and not (emin <= e_gev <= emax * (1.0 + 1.0e-6))
    ):
        return 0.0
    base = 0.5 / (area * e_gev * math.log(emax / emin))
    if st["ang_mode"] == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        atol = 1.0e-7 if is_own else 0.0
        if abs(tx - float(st["tx0_rad"])) > htx + atol or abs(ty - float(st["ty0_rad"])) > hty + atol:
            return 0.0
        return base / (4.0 * htx * hty)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * math.exp(-0.5 * (th / sig) ** 2)
    return base * (p_th / (2.0 * math.pi)) * (math.cos(tx) * math.cos(ty)) / (
        max(math.sin(th), 1.0e-12) * max(math.cos(th), 1.0e-12)
    )


def compute_mfis_log_q_slope(
    strata: list[dict[str, Any]],
    own_stratum_id: int,
    vx: float, vy: float, px: float, py: float, pz: float, e_gev: float,
) -> float:
    """Compute exact mixture log(q_mfis) in slope coordinates (sx, sy) for RB-CV MFIS."""
    p = math.sqrt(px * px + py * py + pz * pz) if all(math.isfinite(v) for v in (px, py, pz)) else NAN
    if not (math.isfinite(p) and p > 0.0 and math.isfinite(pz) and pz > 0.0 and math.isfinite(vx) and math.isfinite(vy) and math.isfinite(e_gev) and e_gev > 0.0):
        return NAN
    own_st = next((s for s in strata if int(s["stratum_id"]) == own_stratum_id), None)
    if own_st is None:
        return NAN
    ttx = math.asin(max(-1.0, min(1.0, px / p)))
    tty = math.asin(max(-1.0, min(1.0, py / p)))
    tth = math.atan2(math.hypot(px, py), pz)
    qs = _eval_mfis_stratum_density(own_st, vx, vy, ttx, tty, tth, e_gev, is_own=True)
    if qs <= 0.0:
        return NAN
    qm = sum(
        float(s["alpha"]) * (qs if s is own_st else _eval_mfis_stratum_density(s, vx, vy, ttx, tty, tth, e_gev, is_own=False))
        for s in strata
    )
    cos_th, cos_tx, cos_ty = math.cos(tth), math.cos(ttx), math.cos(tty)
    if qm <= 0.0 or cos_th <= 0.0 or cos_tx <= 0.0 or cos_ty <= 0.0:
        return NAN
    log_jac = 4.0 * math.log(cos_th) - math.log(cos_tx) - math.log(cos_ty)
    return math.log(qm) + log_jac


def compact_shard(args: argparse.Namespace) -> dict[str, Any]:
    out_p = Path(args.out_root)
    try:
        return _compact_shard_impl(args)
    except Exception:
        try:
            if out_p.exists():
                out_p.unlink()
        except Exception:
            pass
        raise


def _compact_shard_impl(args: argparse.Namespace) -> dict[str, Any]:
    import ROOT  # Env A ONLY

    t0 = time.monotonic()
    write_empty = bool(getattr(args, "write_empty_shard", False))
    is_mc = bool(args.is_mc)
    if write_empty and is_mc:
        raise ValueError("--write-empty-shard is only supported for zero-match Data sub-shards (not MC)")
    if not write_empty:
        if not str(args.phys_4st or "").strip():
            raise ValueError("--phys-4st is required unless --write-empty-shard is set")
        if not str(args.cov_npz or "").strip():
            raise ValueError("--cov-npz is required unless --write-empty-shard is set")

    sample_kind = int(args.sample_kind)
    dataset_id = int(args.dataset_id)
    file_seq = int(args.file_seq)
    stream_tag = int(args.stream_tag)
    sample_weight = float(args.sample_weight)
    mfis_stratum_id = int(args.mfis_stratum_id)
    mfis_log_q_slope = float(args.mfis_log_q_slope)
    mfis_strata: list[dict[str, Any]] = []
    if (not write_empty) and args.strata_json and Path(args.strata_json).is_file():
        raw_st = json.loads(Path(args.strata_json).read_text(encoding="utf-8"))
        mfis_strata = list(raw_st["strata"]) if isinstance(raw_st, dict) and "strata" in raw_st else list(raw_st)

    cov: dict[str, np.ndarray] = {}
    n_cov = 0
    truth_den: dict[str, Any] = {}
    bcid_ledger: dict[str, Any] = {"runs": []}
    per_event_stream_tags: dict[int, int] = {}
    timing_cal = WorkerTimingCalibrator(None)
    extrap_3r16: dict[str, np.ndarray] = {}
    extrap_orig: dict[str, np.ndarray] = {}
    fin = None
    nt = None
    n_nt = 0
    enabled: set[str] = set()
    time_suf = "_localtime"
    pmt_pfxs: tuple[str, ...] = ()
    ps1_x_br = ps1_y_br = ps2_x_br = ps2_y_br = ""

    if not write_empty:
        # Load paired 4r16 + 3r16 + Orig_3ST + 5x5 covariance sidecar
        with np.load(args.cov_npz, allow_pickle=False) as cov_npz:
            cov = {k: np.asarray(cov_npz[k]) for k in cov_npz.files}
        n_cov = int(cov["event_id"].size)

        # Load pre-gate truth denominators
        if args.truth_npz and Path(args.truth_npz).is_file():
            with np.load(args.truth_npz, allow_pickle=False) as td_npz:
                truth_den = {k: np.asarray(td_npz[k]) for k in td_npz.files}

        # Load pre-gate Data BCID TAP==16 ledger
        if args.bcid_json and Path(args.bcid_json).is_file():
            bcid_ledger = json.loads(Path(args.bcid_json).read_text(encoding="utf-8"))

        # Load optional per-event stream_tag map from target_events.json (prevents D1/D2 co-location overwrite)
        if args.target_events_json and Path(args.target_events_json).is_file():
            tj = json.loads(Path(args.target_events_json).read_text(encoding="utf-8"))
            if isinstance(tj, dict) and isinstance(tj.get("stream_tags"), dict):
                per_event_stream_tags = {int(k): int(v) for k, v in tj["stream_tags"].items()}

        # Load Data timing calibration tables for calibrated NoRedQBlindingGuard v3.0 (preserves 25-26 W2!)
        if (not is_mc) and args.calib_dir:
            timing_cal = WorkerTimingCalibrator(Path(args.calib_dir))

        # Batch-run exact FP64 RK4 extrapolations for 3r16 and orig_3st (7 FASER planes!)
        rk4 = RK4FieldPropagator(Path(args.fieldmap_v2))
        extrap_3r16 = rk4.extrapolate_all_planes(
            cov["t3_valid"],
            cov["t3_x0"], cov["t3_y0"], cov["t3_z0"],
            cov["t3_px0"], cov["t3_py0"], cov["t3_pz0"], cov["t3_p0"],
            cov["t3_x1"], cov["t3_y1"], cov["t3_z1"],
            cov["t3_px1"], cov["t3_py1"], cov["t3_pz1"], cov["t3_p1"],
            cov["t3_charge"],
        )
        extrap_orig = rk4.extrapolate_all_planes(
            cov["orig_valid"],
            cov["orig_x0"], cov["orig_y0"], cov["orig_z0"],
            cov["orig_px0"], cov["orig_py0"], cov["orig_pz0"], cov["orig_p0"],
            cov["orig_x1"], cov["orig_y1"], cov["orig_z1"],
            cov["orig_px1"], cov["orig_py1"], cov["orig_pz1"], cov["orig_p1"],
            cov["orig_charge"],
        )

        # Open ephemeral 4r16 PHYS ntuple with strict branch whitelist (NEVER binds reduced-charge branches!)
        fin = ROOT.TFile.Open(str(args.phys_4st), "READ")
        if not fin or fin.IsZombie():
            raise RuntimeError(f"Cannot open ephemeral PHYS file: {args.phys_4st}")
        nt = fin.Get("nt")
        if not nt:
            fin.Close()
            raise RuntimeError(f"Missing 'nt' tree in {args.phys_4st}")
        n_nt = int(nt.GetEntries())
        if n_nt != n_cov:
            fin.Close()
            raise RuntimeError(
                f"ENTRY-LOCK MISMATCH: phys_4st_ephemeral.root has {n_nt} entries vs paired_cov_3st.npz {n_cov}"
            )

        all_nt_branches = {b.GetName() for b in nt.GetListOfBranches()}
        # Disable all branches, then enable strictly whitelisted non-reduced-charge branches
        nt.SetBranchStatus("*", 0)
        for bn in all_nt_branches:
            low = bn.lower()
            if any(tok in low for tok in _FORBIDDEN_OUT_SUBSTRINGS):
                continue
            nt.SetBranchStatus(bn, 1)
            enabled.add(bn)

        has_veto_st = "VetoSt10_raw_charge" in enabled
        v_pfx = "VetoSt" if has_veto_st else "Veto"
        time_suf = "_time" if ("VetoNu0_localtime" not in enabled and "VetoNu0_time" in enabled) else "_localtime"
        pmt_pfxs = (
            "VetoNu0", "VetoNu1",
            f"{v_pfx}10", f"{v_pfx}11",
            f"{v_pfx}20", f"{v_pfx}21",
            "Timing0", "Timing1", "Timing2", "Timing3",
            "Preshower0", "Preshower1", "Preshower2", "Preshower3",
            "Muon0", "Muon1",
        )

        # Polymorphic Preshower extrapolation branch names (Finding F6)
        ps1_x_br = "Track_X_atPreshower1" if "Track_X_atPreshower1" in enabled else "Track_X_atPreshowerFront"
        ps1_y_br = "Track_Y_atPreshower1" if "Track_Y_atPreshower1" in enabled else "Track_Y_atPreshowerFront"
        ps2_x_br = "Track_X_atPreshower2" if "Track_X_atPreshower2" in enabled else "Track_X_atPreshowerRear"
        ps2_y_br = "Track_Y_atPreshower2" if "Track_Y_atPreshower2" in enabled else "Track_Y_atPreshowerRear"

    # Create ZSTD-9 output ROOT file & Schema 23101 TTree s231_events
    out_root_path = Path(args.out_root)
    out_root_path.parent.mkdir(parents=True, exist_ok=True)
    comp = int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9))
    fout = ROOT.TFile.Open(str(out_root_path), "RECREATE", "", comp)
    if not fout or fout.IsZombie():
        if fin is not None:
            fin.Close()
        raise RuntimeError(f"Cannot create output ROOT shard: {out_root_path}")

    def _abort_cleanup() -> None:
        try:
            if fin is not None:
                fin.Close()
        except Exception:
            pass
        try:
            fout.Close()
        except Exception:
            pass
        try:
            if out_root_path.exists():
                out_root_path.unlink()
        except Exception:
            pass

    ot = ROOT.TTree("s231_events", "Stage 231 Schema 23101 Unbiased Paired 4r16+3r16+Orig3ST+Timing+Truth")

    # Allocate typed branch buffers matching arch_plan_stage231.md §3.2 1:1
    b_u8: dict[str, array] = {}
    b_u4: dict[str, array] = {}
    b_i8: dict[str, array] = {}
    b_i4: dict[str, array] = {}
    b_u2: dict[str, array] = {}
    b_i2: dict[str, array] = {}
    b_u1: dict[str, array] = {}
    b_i1: dict[str, array] = {}
    b_f4: dict[str, array] = {}
    b_f8: dict[str, array] = {}
    b_arr_f4: dict[str, array] = {}
    b_arr_i4: dict[str, array] = {}

    def _add(store: dict[str, array], tc: str, root_tc: str, names: Sequence[str], init: Any = 0) -> None:
        for nm in names:
            store[nm] = array(tc, [init])
            ot.Branch(nm, store[nm], f"{nm}/{root_tc}")

    def _add_arr(store: dict[str, array], tc: str, root_tc: str, name: str, length: int, init: Any = 0) -> None:
        store[name] = array(tc, [init] * length)
        ot.Branch(name, store[name], f"{name}[{length}]/{root_tc}")

    # Block 1 & 2: Identity, Era, Trigger, BCID & Flags
    _add(b_u8, "Q", "l", ("uid64", "event_id"), 0)
    _add(b_u4, "I", "i", ("run", "tap", "tbp", "input_bits", "input_bits_next", "flags_s231"), 0)
    _add(b_i8, "q", "L", ("event_time",), 0)
    _add(b_i4, "i", "I", ("bcid", "dist_coll", "dist_unp_b1", "dist_unp_b2", "dist_inb_b1"), 0)
    _add(b_u2, "H", "s", ("dataset_id",), 0)
    _add(b_u1, "B", "b", ("is_mc", "sample_kind", "period_id", "era_id", "stream_tag"), 0)
    _add(b_f4, "f", "F", ("crossing_angle",), 0.0)
    _add(b_f8, "d", "D", ("sample_weight",), 1.0)

    # Block 3: Paired Track Blocks (t4_, t3_, orig_)
    trk_f4_cols = (
        "p0", "px0", "py0", "pz0", "p1", "px1", "py1", "pz1",
        "x0", "y0", "z0", "x1", "y1", "z1",
        "chi2", "ndof",
        "r_max_s123", "r_max_all", "x_max", "y_max", "z_max",
        "x_vn", "y_vn", "x_v1", "y_v1", "x_v2", "y_v2",
        "x_trig", "y_trig", "x_ps1", "y_ps1", "x_ps2", "y_ps2", "x_calo", "y_calo",
    )
    for pfx in ("t4_", "t3_", "orig_"):
        _add(b_i2, "h", "S", (f"{pfx}long_tracks", f"{pfx}n_meas"), 0)
        _add(b_u1, "B", "b", (f"{pfx}valid", f"{pfx}n_layers", f"{pfx}cov_pd"), 0)
        _add(b_i1, "b", "B", (f"{pfx}charge", f"{pfx}is_fwd", f"{pfx}n_hits_st0", f"{pfx}n_planes_st0"), 0)
        _add(b_u4, "I", "i", (f"{pfx}hit_set",), 0)
        _add(b_f4, "f", "F", [f"{pfx}{c}" for c in trk_f4_cols], NAN)
        _add_arr(b_arr_f4, "f", "F", f"{pfx}cov15_s1", 15, NAN)
        _add_arr(b_arr_f4, "f", "F", f"{pfx}pos6_s1", 6, NAN)
        _add_arr(b_arr_f4, "f", "F", f"{pfx}basis6_s1", 6, NAN)

    # Extra Station-0 covariance & subleading track on t4_
    _add_arr(b_arr_f4, "f", "F", "t4_cov15_s0", 15, NAN)
    _add_arr(b_arr_f4, "f", "F", "t4_pos6_s0", 6, NAN)
    _add_arr(b_arr_f4, "f", "F", "t4_basis6_s0", 6, NAN)
    _add(b_f4, "f", "F", ("t4_sub_pz0", "t4_sub_rmax"), NAN)
    _add(b_i1, "b", "B", ("t4_sub_q",), 0)

    # Block 4: Station-0 Topology & Calo
    _add(b_i4, "i", "I", ("n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3", "n_spacepoints"), -1)
    _add(b_i2, "h", "S", ("n_sp_st0_cone15", "n_sp_st0_ann15_50"), 0)
    _add(b_f4, "f", "F", ("min_dr_unassoc_sp_st0", "calo_e_em_gev", "calo_hi_e_em_gev", "calo_lo_e_em_gev", "calo_q_sum"), NAN)

    # Block 5: 16 Raw PMTs + VetoGm + ps0/1_q_eff (strictly NoRedQ!)
    for nm in ("pmt_q_raw", "pmt_q_fit", "pmt_bcid", "pmt_trig", "pmt_loc", "pmt_width"):
        _add_arr(b_arr_f4, "f", "F", nm, 16, NAN)
    _add_arr(b_arr_i4, "i", "I", "pmt_status", 16, -1)
    for nm in ("gm_q_raw", "gm_loc", "gm_bcid", "gm_trig"):
        _add_arr(b_arr_f4, "f", "F", nm, 2, NAN)
    _add_arr(b_arr_i4, "i", "I", "gm_status", 2, -1)
    _add(b_f4, "f", "F", ("ps0_q_eff", "ps1_q_eff"), NAN)

    # Block 6: MC Truth
    _add(b_i4, "i", "I", ("truth_pdg", "truth_nu_pdg", "t4_t_pdg"), 0)
    _add(b_f4, "f", "F", (
        "truth_E_nu_gev", "truth_p_lep_gev", "truth_px_lep", "truth_py_lep", "truth_pz_lep",
        "truth_y_inel", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_vr_mm", "t4_thr",
    ), NAN)
    _add(b_u1, "B", "b", ("genie_class_2comp",), 0)
    _add(b_i1, "b", "B", ("truth_bin30", "truth_bin35"), -1)
    _add(b_f8, "d", "D", ("gen_weight", "mfis_log_q_slope"), 1.0)
    _add(b_i2, "h", "S", ("mfis_stratum_id",), -1)

    # Gate A1 hard runtime schema assertion on output tree BEFORE filling a single row!
    out_branch_names = [b.GetName() for b in ot.GetListOfBranches()]
    assert_zero_forbidden_branches(out_branch_names)

    audit_ctr = BlindingAuditCountersV3()
    n_written = 0
    n_4st_valid = 0
    n_3st_valid = 0
    n_orig_valid = 0
    max_t4_cov_pz_diff = 0.0

    for i in range(n_nt):
        nt.GetEntry(i)
        run_nt = _si(nt, "run", enabled, 0)
        ev_nt = _si(nt, "eventID", enabled, -1)
        run_cov = int(cov["run"][i])
        ev_cov = int(cov["event_id"][i])
        # Guard Int_t (signed 32-bit in NtupleDumperAlg) vs uint64 eventNumber >= 2^31 wraparound
        if ((ev_nt & 0xFFFFFFFF) != (ev_cov & 0xFFFFFFFF)) or (run_nt > 0 and run_cov > 0 and run_nt != run_cov):
            _abort_cleanup()
            raise RuntimeError(
                f"1:1 ENTRY-LOCK MISMATCH at i={i}: nt=({run_nt},{ev_nt}) vs cov=({run_cov},{ev_cov})"
            )
        run_id = run_nt if run_nt > 0 else run_cov
        ev_id = int(ev_cov)
        gidx = int(cov["global_entry_idx"][i])
        uid64 = compute_uid64(dataset_id, file_seq, gidx if gidx >= 0 else i)
        ev_stream_tag = per_event_stream_tags.get(ev_id, stream_tag)

        # Unbiased event retention filter: keep if ANY track exists OR on data_xaod/MC-keep-all
        lt4_cov = int(cov["t4_long_tracks"][i])
        lt3_cov = int(cov["t3_long_tracks"][i])
        lto_cov = int(cov["orig_long_tracks"][i])
        if (not args.keep_zero_track) and (lt4_cov <= 0 and lt3_cov <= 0 and lto_cov <= 0):
            continue

        dc = _si(nt, "distanceToCollidingBCID", enabled, 0)
        du1 = _si(nt, "distanceToUnpairedB1", enabled, -9999)
        du2 = _si(nt, "distanceToUnpairedB2", enabled, -9999)
        dib1 = _si(nt, "distanceToInboundB1", enabled, -9999)
        tap = _si(nt, "TAP", enabled, 0) & 0xFFFFFFFF
        tbp = _si(nt, "TBP", enabled, 0) & 0xFFFFFFFF
        ibits = _si(nt, "inputBits", enabled, 0) & 0xFFFFFFFF
        ibits_n = _si(nt, "inputBitsNext", enabled, 0) & 0xFFFFFFFF
        ca = _sf(nt, "crossingAngle", enabled, 0.0)
        period_id, era_id = infer_period_and_era(run_id, is_mc, args.geom)
        is_calonu = ((not is_mc) and (CALONU_RUN_MIN <= run_id <= CALONU_RUN_MAX)) or (is_mc and era_id == 2)
        is_p0013 = (not is_mc) and is_broken_ps_p0013_run(run_id)
        dead_vn = (not is_mc) and (run_id in DEAD_VETONU_HV_RUNS)

        # Read 16 raw PMTs (order 1:1 with TwoStagePhysReader.h:104)
        for ch_i, pfx in enumerate(pmt_pfxs):
            b_arr_f4["pmt_q_raw"][ch_i] = _sf(nt, f"{pfx}_raw_charge", enabled, NAN)
            b_arr_f4["pmt_q_fit"][ch_i] = _sf(nt, f"{pfx}_charge", enabled, NAN)
            b_arr_i4["pmt_status"][ch_i] = _si(nt, f"{pfx}_status", enabled, -1)
            b_arr_f4["pmt_bcid"][ch_i] = _sf(nt, f"{pfx}_bcidtime", enabled, NAN)
            b_arr_f4["pmt_trig"][ch_i] = _sf(nt, f"{pfx}_triggertime", enabled, NAN)
            b_arr_f4["pmt_loc"][ch_i] = _sf(nt, f"{pfx}{time_suf}", enabled, NAN)
            b_arr_f4["pmt_width"][ch_i] = _sf(nt, f"{pfx}_width", enabled, NAN)

        has_gm_br = ("VetoGm0_raw_charge" in enabled) and ("VetoGm1_raw_charge" in enabled)
        for g_i in range(2):
            gp = f"VetoGm{g_i}"
            b_arr_f4["gm_q_raw"][g_i] = _sf(nt, f"{gp}_raw_charge", enabled, NAN) if has_gm_br else NAN
            b_arr_f4["gm_loc"][g_i] = _sf(nt, f"{gp}{time_suf}", enabled, NAN) if has_gm_br else NAN
            b_arr_f4["gm_bcid"][g_i] = _sf(nt, f"{gp}_bcidtime", enabled, NAN) if has_gm_br else NAN
            b_arr_f4["gm_trig"][g_i] = _sf(nt, f"{gp}_triggertime", enabled, NAN) if has_gm_br else NAN
            b_arr_i4["gm_status"][g_i] = _si(nt, f"{gp}_status", enabled, -1) if has_gm_br else -1
        has_gm = has_gm_br and (b_arr_i4["gm_status"][0] >= 0) and (b_arr_i4["gm_status"][1] >= 0)

        ps0_eff = compute_effective_preshower_charge(is_p0013, b_arr_f4["pmt_q_fit"][10], b_arr_f4["pmt_q_raw"][10])
        ps1_eff = compute_effective_preshower_charge(is_p0013, b_arr_f4["pmt_q_fit"][11], b_arr_f4["pmt_q_raw"][11])
        b_f4["ps0_q_eff"][0] = ps0_eff
        b_f4["ps1_q_eff"][0] = ps1_eff

        # Lead 4r16 track from NtupleDumperAlg (for ACTS exact plane extrapolations + t_pdg/t_truthHitRatio)
        p0v = nt.Track_p0 if "Track_p0" in enabled else None
        pz0v = nt.Track_pz0 if "Track_pz0" in enabled else p0v
        n_trk4 = len(p0v) if p0v is not None else 0
        has_st_br = all(f"Track_InStation{k}" in enabled for k in (1, 2, 3))
        bi4, best_pz4 = -1, -1.0e30
        for ti in range(n_trk4):
            if has_st_br and not (
                int(nt.Track_InStation1[ti]) > 0
                and int(nt.Track_InStation2[ti]) > 0
                and int(nt.Track_InStation3[ti]) > 0
            ):
                continue
            pz_m = float(pz0v[ti]) if pz0v is not None else float(p0v[ti])
            if math.isfinite(pz_m) and pz_m > best_pz4:
                best_pz4, bi4 = pz_m, ti

        # Decode Track_hitSet from NtupleDumperAlg with 3-station re-alignment
        t4_hs_nt, t4_nm_nt = 0, -1
        if bi4 >= 0 and "Track_hitSet" in enabled and nt.Track_hitSet is not None:
            raw_hs = [int(nt.Track_hitSet[j]) for j in range(len(nt.Track_hitSet))]
            raw_nm = (
                [int(nt.Track_nMeasurements[j]) for j in range(len(nt.Track_nMeasurements))]
                if ("Track_nMeasurements" in enabled and nt.Track_nMeasurements is not None)
                else None
            )
            al_hs, al_nm = realign_hitset_for_3station_tracks(raw_hs, raw_nm, n_trk4)
            if len(al_hs) == n_trk4:
                t4_hs_nt = al_hs[bi4]
                if len(al_nm) == n_trk4:
                    t4_nm_nt = al_nm[bi4]

        # Populate t4_, t3_, orig_ blocks (4r16 combines exact ACTS planes from nt + r_max_s123 & covs from cov_npz)
        t4_valid = 1 if (bi4 >= 0 or int(cov["t4_valid"][i]) != 0) else 0
        t3_valid = int(cov["t3_valid"][i])
        orig_valid = int(cov["orig_valid"][i])

        # Helper to fill t4_ (clamping narrow int8/uint8/int16 buffers safely)
        _cl = lambda v, lo, hi: max(lo, min(hi, int(v)))
        b_i2["t4_long_tracks"][0] = _cl(max(_si(nt, "longTracks", enabled, 0), lt4_cov), -32768, 32767)
        b_u1["t4_valid"][0] = t4_valid
        if bi4 >= 0:
            g4 = lambda br, ex=False: _vf(getattr(nt, br) if br in enabled else None, bi4, extrap=ex)
            t4_p0 = mev_to_gev(g4("Track_p0"))
            t4_px0 = mev_to_gev(g4("Track_px0"))
            t4_py0 = mev_to_gev(g4("Track_py0"))
            t4_pz0 = mev_to_gev(g4("Track_pz0"))
            t4_p1 = mev_to_gev(g4("Track_p1"))
            t4_px1 = mev_to_gev(g4("Track_px1"))
            t4_py1 = mev_to_gev(g4("Track_py1"))
            t4_pz1 = mev_to_gev(g4("Track_pz1"))
            if int(cov["t4_valid"][i]) != 0 and math.isfinite(t4_pz0) and math.isfinite(float(cov["t4_pz0"][i])):
                max_t4_cov_pz_diff = max(max_t4_cov_pz_diff, abs(t4_pz0 - float(cov["t4_pz0"][i])))

            hs4 = t4_hs_nt if t4_hs_nt > 0 else int(cov["t4_hit_set"][i])
            nh0_4, np0_4, _ = decode_hitset_st0(hs4) if hs4 > 0 else (int(cov["t4_n_hits_st0"][i]), int(cov["t4_n_planes_st0"][i]), 0)
            b_i1["t4_charge"][0] = _cl(_vi(nt.Track_charge if "Track_charge" in enabled else None, bi4, int(cov["t4_charge"][i])), -128, 127)
            b_f4["t4_p0"][0], b_f4["t4_px0"][0], b_f4["t4_py0"][0], b_f4["t4_pz0"][0] = t4_p0, t4_px0, t4_py0, t4_pz0
            b_f4["t4_p1"][0], b_f4["t4_px1"][0], b_f4["t4_py1"][0], b_f4["t4_pz1"][0] = t4_p1, t4_px1, t4_py1, t4_pz1
            b_f4["t4_x0"][0], b_f4["t4_y0"][0], b_f4["t4_z0"][0] = g4("Track_x0", True), g4("Track_y0", True), g4("Track_z0", True)
            b_f4["t4_x1"][0], b_f4["t4_y1"][0], b_f4["t4_z1"][0] = g4("Track_x1", True), g4("Track_y1", True), g4("Track_z1", True)
            b_f4["t4_chi2"][0], b_f4["t4_ndof"][0] = g4("Track_Chi2"), g4("Track_nDoF")
            b_u1["t4_n_layers"][0] = _cl(_vi(nt.Track_nLayers if "Track_nLayers" in enabled else None, bi4, int(cov["t4_n_layers"][i])), 0, 255)
            b_i2["t4_n_meas"][0] = _cl(t4_nm_nt if t4_nm_nt >= 0 else int(cov["t4_n_meas"][i]), -32768, 32767)
            b_i1["t4_is_fwd"][0] = _cl(_vi(nt.Track_isForward if "Track_isForward" in enabled else None, bi4, int(cov["t4_is_fwd"][i])), -128, 127)
            b_u4["t4_hit_set"][0] = hs4 & 0xFFFFFFFF
            b_i1["t4_n_hits_st0"][0] = _cl(nh0_4, -128, 127)
            b_i1["t4_n_planes_st0"][0] = _cl(np0_4, -128, 127)
            # CRITICAL (arch_plan §3.2 Block 3): t4_r_max_s123 & t4_{x,y,z}_max strictly exclude IFT z < -1000 mm!
            # NEVER fall back to IFT-contaminated Track_*_atMaxRadius!
            rm_s123 = float(cov["t4_r_max_s123"][i])
            rm_all = g4("Track_r_atMaxRadius", True)
            b_f4["t4_r_max_s123"][0] = rm_s123
            b_f4["t4_r_max_all"][0] = rm_all if math.isfinite(rm_all) else float(cov["t4_r_max_all"][i])
            b_f4["t4_x_max"][0] = float(cov["t4_x_max"][i])
            b_f4["t4_y_max"][0] = float(cov["t4_y_max"][i])
            b_f4["t4_z_max"][0] = float(cov["t4_z_max"][i])
            b_f4["t4_x_vn"][0], b_f4["t4_y_vn"][0] = g4("Track_X_atVetoNu", True), g4("Track_Y_atVetoNu", True)
            b_f4["t4_x_v1"][0], b_f4["t4_y_v1"][0] = g4("Track_X_atVetoStation1", True), g4("Track_Y_atVetoStation1", True)
            b_f4["t4_x_v2"][0], b_f4["t4_y_v2"][0] = g4("Track_X_atVetoStation2", True), g4("Track_Y_atVetoStation2", True)
            b_f4["t4_x_trig"][0], b_f4["t4_y_trig"][0] = g4("Track_X_atTrig", True), g4("Track_Y_atTrig", True)
            b_f4["t4_x_ps1"][0], b_f4["t4_y_ps1"][0] = g4(ps1_x_br, True), g4(ps1_y_br, True)
            b_f4["t4_x_ps2"][0], b_f4["t4_y_ps2"][0] = g4(ps2_x_br, True), g4(ps2_y_br, True)
            b_f4["t4_x_calo"][0], b_f4["t4_y_calo"][0] = g4("Track_X_atCalo", True), g4("Track_Y_atCalo", True)
            b_i4["t4_t_pdg"][0] = next(
                (_vi(getattr(nt, br), bi4, 0) for br in ("t_pdg", "Track_t_pdg") if br in enabled),
                0,
            )
            b_f4["t4_thr"][0] = g4("t_truthHitRatio")
        elif int(cov["t4_valid"][i]) != 0:
            b_i1["t4_charge"][0] = int(cov["t4_charge"][i])
            b_u1["t4_n_layers"][0] = int(cov["t4_n_layers"][i])
            b_i2["t4_n_meas"][0] = int(cov["t4_n_meas"][i])
            b_i1["t4_is_fwd"][0] = int(cov["t4_is_fwd"][i])
            b_u4["t4_hit_set"][0] = int(cov["t4_hit_set"][i]) & 0xFFFFFFFF
            b_i1["t4_n_hits_st0"][0] = int(cov["t4_n_hits_st0"][i])
            b_i1["t4_n_planes_st0"][0] = int(cov["t4_n_planes_st0"][i])
            for c in (
                "p0", "px0", "py0", "pz0", "p1", "px1", "py1", "pz1",
                "x0", "y0", "z0", "x1", "y1", "z1",
                "chi2", "ndof", "r_max_s123", "r_max_all", "x_max", "y_max", "z_max",
            ):
                b_f4[f"t4_{c}"][0] = float(cov[f"t4_{c}"][i])
            for pl in ("vn", "v1", "v2", "trig", "ps1", "ps2", "calo"):
                b_f4[f"t4_x_{pl}"][0] = NAN
                b_f4[f"t4_y_{pl}"][0] = NAN
            b_i4["t4_t_pdg"][0] = 0
            b_f4["t4_thr"][0] = NAN
        else:
            b_i1["t4_charge"][0] = 0
            b_u1["t4_n_layers"][0] = 0
            b_i2["t4_n_meas"][0] = -1
            b_i1["t4_is_fwd"][0] = -1
            b_u4["t4_hit_set"][0] = 0
            b_i1["t4_n_hits_st0"][0] = -1
            b_i1["t4_n_planes_st0"][0] = -1
            for c in trk_f4_cols:
                b_f4[f"t4_{c}"][0] = NAN
            b_i4["t4_t_pdg"][0] = 0
            b_f4["t4_thr"][0] = NAN

        # t4 covariances + subleading track
        b_u1["t4_cov_pd"][0] = int(cov["t4_cov_pd"][i])
        for j in range(15):
            b_arr_f4["t4_cov15_s0"][j] = float(cov["t4_cov15_s0"][i, j])
            b_arr_f4["t4_cov15_s1"][j] = float(cov["t4_cov15_s1"][i, j])
        for j in range(6):
            b_arr_f4["t4_pos6_s0"][j] = float(cov["t4_pos6_s0"][i, j])
            b_arr_f4["t4_basis6_s0"][j] = float(cov["t4_basis6_s0"][i, j])
            b_arr_f4["t4_pos6_s1"][j] = float(cov["t4_pos6_s1"][i, j])
            b_arr_f4["t4_basis6_s1"][j] = float(cov["t4_basis6_s1"][i, j])
        b_f4["t4_sub_pz0"][0] = float(cov["t4_sub_pz0"][i])
        b_f4["t4_sub_rmax"][0] = float(cov["t4_sub_rmax"][i])
        b_i1["t4_sub_q"][0] = int(cov["t4_sub_q"][i])

        # Fill t3_ & orig_ blocks from paired_cov_3st.npz + exact FP64 RK4 planes
        for pfx, extrap_map in (("t3_", extrap_3r16), ("orig_", extrap_orig)):
            b_i2[f"{pfx}long_tracks"][0] = int(cov[f"{pfx}long_tracks"][i])
            b_u1[f"{pfx}valid"][0] = int(cov[f"{pfx}valid"][i])
            b_i1[f"{pfx}charge"][0] = int(cov[f"{pfx}charge"][i])
            b_u1[f"{pfx}n_layers"][0] = int(cov[f"{pfx}n_layers"][i])
            b_i2[f"{pfx}n_meas"][0] = int(cov[f"{pfx}n_meas"][i])
            b_i1[f"{pfx}is_fwd"][0] = int(cov[f"{pfx}is_fwd"][i])
            b_u4[f"{pfx}hit_set"][0] = int(cov[f"{pfx}hit_set"][i]) & 0xFFFFFFFF
            b_i1[f"{pfx}n_hits_st0"][0] = int(cov[f"{pfx}n_hits_st0"][i])
            b_i1[f"{pfx}n_planes_st0"][0] = int(cov[f"{pfx}n_planes_st0"][i])
            b_u1[f"{pfx}cov_pd"][0] = int(cov[f"{pfx}cov_pd"][i])
            for c in (
                "p0", "px0", "py0", "pz0", "p1", "px1", "py1", "pz1",
                "x0", "y0", "z0", "x1", "y1", "z1",
                "chi2", "ndof", "r_max_s123", "r_max_all", "x_max", "y_max", "z_max",
            ):
                b_f4[f"{pfx}{c}"][0] = float(cov[f"{pfx}{c}"][i])
            for pl in ("vn", "v1", "v2", "trig", "ps1", "ps2", "calo"):
                b_f4[f"{pfx}x_{pl}"][0] = float(extrap_map[f"x_{pl}"][i])
                b_f4[f"{pfx}y_{pl}"][0] = float(extrap_map[f"y_{pl}"][i])
            for j in range(15):
                b_arr_f4[f"{pfx}cov15_s1"][j] = float(cov[f"{pfx}cov15_s1"][i, j])
            for j in range(6):
                b_arr_f4[f"{pfx}pos6_s1"][j] = float(cov[f"{pfx}pos6_s1"][i, j])
                b_arr_f4[f"{pfx}basis6_s1"][j] = float(cov[f"{pfx}basis6_s1"][i, j])

        # Block 4: Station-0 Topology & Calorimeter
        for k in range(4):
            b_i4[f"n_clusters{k}"][0] = _si(nt, f"nClusters{k}", enabled, -1)
        b_i4["n_spacepoints"][0] = _si(nt, "SpacePoints", enabled, -1)

        # Reference (x, y) in Station 0 for SpacePoint annular isolation
        if t4_valid and math.isfinite(b_f4["t4_z0"][0]) and b_f4["t4_z0"][0] < -1500.0:
            ref_x, ref_y = b_f4["t4_x0"][0], b_f4["t4_y0"][0]
        elif t4_valid and math.isfinite(b_f4["t4_x_v2"][0]) and math.isfinite(b_f4["t4_y_v2"][0]):
            ref_x, ref_y = b_f4["t4_x_v2"][0], b_f4["t4_y_v2"][0]
        else:
            ref_x, ref_y = b_f4["t3_x_v2"][0], b_f4["t3_y_v2"][0]
        sp_x = nt.SpacePoint_x if "SpacePoint_x" in enabled else None
        sp_y = nt.SpacePoint_y if "SpacePoint_y" in enabled else None
        sp_z = nt.SpacePoint_z if "SpacePoint_z" in enabled else None
        c15, a15_50, mindr = _compute_st0_spacepoint_isolation(sp_x, sp_y, sp_z, ref_x, ref_y)
        b_i2["n_sp_st0_cone15"][0] = min(32767, c15)
        b_i2["n_sp_st0_ann15_50"][0] = min(32767, a15_50)
        b_f4["min_dr_unassoc_sp_st0"][0] = mindr

        calo_e = mev_to_gev(_sf(nt, "Calo_total_E_EM", enabled, NAN))
        calo_hi = mev_to_gev(_sf(nt, "CaloHi_total_E_EM", enabled, NAN))
        calo_lo = mev_to_gev(_sf(nt, "CaloLo_total_E_EM", enabled, NAN))
        if not math.isfinite(calo_e):
            calo_e = calo_hi if math.isfinite(calo_hi) else calo_lo
        cp_q = "CaloHi" if "CaloHi0_raw_charge" in enabled else "Calo"
        q_vals = [_sf(nt, f"{cp_q}{k}_raw_charge", enabled, NAN) for k in range(4)]
        b_f4["calo_e_em_gev"][0] = calo_e
        b_f4["calo_hi_e_em_gev"][0] = calo_hi
        b_f4["calo_lo_e_em_gev"][0] = calo_lo
        b_f4["calo_q_sum"][0] = sum(v for v in q_vals if math.isfinite(v)) if any(math.isfinite(v) for v in q_vals) else NAN

        # -------------------------------------------------------------------
        # NoRedQBlindingGuard v3.0 IN RAM STRICTLY BEFORE TTree::Fill!
        # -------------------------------------------------------------------
        use_cal_tim = (not is_mc) and timing_cal.has_run(run_id)
        raw_d0, raw_d1 = compute_conservative_raw_delays(
            b_arr_i4["pmt_status"],
            b_arr_f4["pmt_loc"],
            run=run_id,
            pmt_trig=b_arr_f4["pmt_trig"],
            timing_cal=(timing_cal if use_cal_tim else None),
        )
        gm_anchor_ref: list[Any] = [-1, NAN, NAN, NAN]

        def _make_view(pfx: str) -> TrackViewV3:
            vld = bool(b_u1[f"{pfx}valid"][0])
            px0, py0, pz0 = b_f4[f"{pfx}px0"][0], b_f4[f"{pfx}py0"][0], b_f4[f"{pfx}pz0"][0]
            th = (
                1000.0 * math.atan2(math.hypot(px0, py0), pz0)
                if (math.isfinite(px0) and math.isfinite(py0) and math.isfinite(pz0) and pz0 > 0.0)
                else NAN
            )
            xv2, yv2 = b_f4[f"{pfx}x_v2"][0], b_f4[f"{pfx}y_v2"][0]
            xvn, yvn = b_f4[f"{pfx}x_vn"][0], b_f4[f"{pfx}y_vn"][0]
            has_c, dn_ok, v0_ok, c_dt0, v1_ok, c_dt1 = (False, False, False, NAN, False, NAN)
            if vld and use_cal_tim:
                pl_xy = (
                    (xvn, yvn),
                    (b_f4[f"{pfx}x_v1"][0], b_f4[f"{pfx}y_v1"][0]),
                    (xv2, yv2),
                    (b_f4[f"{pfx}x_trig"][0], b_f4[f"{pfx}y_trig"][0]),
                    (b_f4[f"{pfx}x_ps1"][0], b_f4[f"{pfx}y_ps1"][0]),
                    (b_f4[f"{pfx}x_ps2"][0], b_f4[f"{pfx}y_ps2"][0]),
                )
                has_c, dn_ok, v0_ok, c_dt0, v1_ok, c_dt1, anc_c, anc_tr, anc_tc, dn_t0 = timing_cal.calibrate_view(
                    run_id,
                    b_arr_i4["pmt_status"],
                    b_arr_f4["pmt_bcid"],
                    b_arr_f4["pmt_trig"],
                    b_arr_f4["pmt_q_raw"],
                    pl_xy,
                    return_anchor_info=True,
                )
                if dn_ok and gm_anchor_ref[0] < 0 and anc_c >= 0:
                    gm_anchor_ref[0], gm_anchor_ref[1], gm_anchor_ref[2], gm_anchor_ref[3] = anc_c, anc_tr, anc_tc, dn_t0
            return TrackViewV3(
                valid=vld,
                long_tracks=int(b_i2[f"{pfx}long_tracks"][0]),
                pz0_gev=pz0,
                r_max_s123_mm=b_f4[f"{pfx}r_max_s123"][0],
                r_max_all_mm=b_f4[f"{pfx}r_max_all"][0],
                r_ift_mm=math.hypot(xv2, yv2) if (math.isfinite(xv2) and math.isfinite(yv2)) else NAN,
                r_vn_mm=math.hypot(xvn, yvn) if (math.isfinite(xvn) and math.isfinite(yvn)) else NAN,
                theta_mrad=th,
                has_calibrated_time=has_c,
                valid_down_ref=dn_ok,
                valid_vn0_cal=v0_ok,
                dt0_ns=c_dt0,
                valid_vn1_cal=v1_ok,
                dt1_ns=c_dt1,
                raw_delay0_ns=raw_d0,
                raw_delay1_ns=raw_d1,
            )

        v_t4 = _make_view("t4_")
        v_t3 = _make_view("t3_")
        v_orig = _make_view("orig_")
        gm0_dt, gm1_dt = (
            compute_vetogm_raw_delays(
                b_arr_i4["pmt_status"],
                b_arr_f4["pmt_loc"],
                b_arr_i4["gm_status"],
                b_arr_f4["gm_loc"],
                run=run_id,
                pmt_trig=b_arr_f4["pmt_trig"],
                gm_trig=b_arr_f4["gm_trig"],
                timing_cal=(timing_cal if use_cal_tim else None),
                anc_ch=gm_anchor_ref[0],
                anc_trig=gm_anchor_ref[1],
                anc_tcal=gm_anchor_ref[2],
                down_t0=gm_anchor_ref[3],
            )
            if has_gm
            else (NAN, NAN)
        )
        ev_in = EventInputV3(
            is_mc=is_mc,
            is_cosmic=False,
            run=run_id,
            dist_coll=dc,
            tap=tap,
            input_bits=ibits,
            dead_vetonu_hv=dead_vn,
            vn0_raw_charge=b_arr_f4["pmt_q_raw"][0],
            vn1_raw_charge=b_arr_f4["pmt_q_raw"][1],
            vn0_status=b_arr_i4["pmt_status"][0],
            vn1_status=b_arr_i4["pmt_status"][1],
            has_vetogm=has_gm,
            gm0_raw_charge=b_arr_f4["gm_q_raw"][0],
            gm1_raw_charge=b_arr_f4["gm_q_raw"][1],
            gm0_status=b_arr_i4["gm_status"][0],
            gm1_status=b_arr_i4["gm_status"][1],
            gm_timing_valid=(math.isfinite(gm0_dt) and math.isfinite(gm1_dt)),
            gm0_dt_ns=gm0_dt,
            gm1_dt_ns=gm1_dt,
            views=(v_t4, v_t3, v_orig),
        )
        decision = evaluate_and_audit_v3(ev_in, audit_ctr)

        # HARD DROP in RAM before TTree::Fill for any blinded 2025-2026 event!
        if decision.blinded:
            continue

        # Assemble Schema 23101 flags_s231 (aligned 1:1 with s231_fast_soa_builder.cxx)
        flags = int(decision.cr_flags_mask)
        if is_mc:
            flags |= FLAG_IS_MC
            flags |= FLAG_PASS_PHYS_TRIG
        elif (ibits & PHYS_INPUT_BITS_MASK) != 0:
            flags |= FLAG_PASS_PHYS_TRIG
        if decision.is_coll:
            flags |= FLAG_IS_COLL
        if (not is_mc) and (tap == TAP_RANDOM_BIT):
            flags |= FLAG_IS_RANDOM_ONLY
        if dead_vn:
            flags |= FLAG_DEAD_VN_HV
        if is_calonu:
            flags |= FLAG_IS_CALONU
        if is_p0013:
            flags |= FLAG_IS_P0013
        if has_gm and (not is_mc):
            flags |= FLAG_HAS_VETOGM
        if orig_valid:
            flags |= FLAG_HAS_ORIG3ST
        if t4_valid:
            flags |= FLAG_HAS_4R16
        if t3_valid:
            flags |= FLAG_HAS_3R16
        if v_t4.valid_down_ref:
            flags |= FLAG_DOWN_VALID_4ST
        if v_t3.valid_down_ref:
            flags |= FLAG_DOWN_VALID_3ST
        if v_t4.valid_vn0_cal:
            flags |= FLAG_VN0_CAL_VALID_4ST
        if v_t4.valid_vn1_cal:
            flags |= FLAG_VN1_CAL_VALID_4ST

        # Double-lock assertion BEFORE TTree::Fill (blinding_leaked_data_2526 MUST remain 0!)
        if not verify_stored_row_safe_v3(is_mc, run_id, flags, decision, audit_ctr):
            _abort_cleanup()
            raise RuntimeError(f"BLINDING INVARIANT BREACH on run={run_id} event_id={ev_id} flags={flags:#x}")

        # Populate Block 1 scalars
        b_u8["uid64"][0] = uid64
        b_u4["run"][0] = run_id
        b_u8["event_id"][0] = ev_id
        b_i8["event_time"][0] = _si(nt, "eventTime", enabled, 0)
        b_i4["bcid"][0] = _si(nt, "BCID", enabled, -1)
        b_i4["dist_coll"][0] = dc
        b_i4["dist_unp_b1"][0] = du1
        b_i4["dist_unp_b2"][0] = du2
        b_i4["dist_inb_b1"][0] = dib1
        b_u4["tap"][0] = tap
        b_u4["tbp"][0] = tbp
        b_u4["input_bits"][0] = ibits
        b_u4["input_bits_next"][0] = ibits_n
        b_f4["crossing_angle"][0] = ca
        b_u1["is_mc"][0] = 1 if is_mc else 0
        b_u1["sample_kind"][0] = sample_kind
        b_u2["dataset_id"][0] = dataset_id
        b_u1["period_id"][0] = period_id
        b_u1["era_id"][0] = era_id
        b_u1["stream_tag"][0] = ev_stream_tag
        b_f8["sample_weight"][0] = sample_weight
        b_u4["flags_s231"][0] = flags & 0xFFFFFFFF

        # Populate Block 6 MC truth
        if is_mc:
            tinfo = _classify_nt_truth(run_id, ca, nt, enabled)
            b_i4["truth_pdg"][0] = int(tinfo["truth_pdg"])
            b_i4["truth_nu_pdg"][0] = int(tinfo["truth_nu_pdg"])
            b_f4["truth_E_nu_gev"][0] = float(tinfo["truth_E_nu_gev"])
            b_f4["truth_p_lep_gev"][0] = float(tinfo["truth_p_lep_gev"])
            b_f4["truth_px_lep"][0] = float(tinfo["truth_px_lep"])
            b_f4["truth_py_lep"][0] = float(tinfo["truth_py_lep"])
            b_f4["truth_pz_lep"][0] = float(tinfo["truth_pz_lep"])
            b_f4["truth_y_inel"][0] = float(tinfo["truth_y_inel"])
            b_f4["truth_vx_mm"][0] = float(tinfo["truth_vx_mm"])
            b_f4["truth_vy_mm"][0] = float(tinfo["truth_vy_mm"])
            b_f4["truth_vz_mm"][0] = float(tinfo["truth_vz_mm"])
            b_f4["truth_vr_mm"][0] = float(tinfo["truth_vr_mm"])
            b_u1["genie_class_2comp"][0] = int(tinfo["genie_class_2comp"])
            b_i1["truth_bin30"][0] = int(tinfo["truth_bin30"])
            b_i1["truth_bin35"][0] = int(tinfo["truth_bin35"])
            gw = 1.0
            if "GenWeights" in enabled and nt.GenWeights is not None and len(nt.GenWeights) > 0:
                gw0 = float(nt.GenWeights[0])
                if math.isfinite(gw0) and gw0 > 0.0:
                    gw = gw0
            b_f8["gen_weight"][0] = gw
            b_i2["mfis_stratum_id"][0] = mfis_stratum_id
            if mfis_strata and mfis_stratum_id >= 0:
                b_f8["mfis_log_q_slope"][0] = compute_mfis_log_q_slope(
                    mfis_strata, mfis_stratum_id,
                    float(tinfo["truth_vx_mm"]), float(tinfo["truth_vy_mm"]),
                    float(tinfo["truth_px_lep"]), float(tinfo["truth_py_lep"]),
                    float(tinfo["truth_pz_lep"]), float(tinfo["truth_E_nu_gev"]),
                )
            else:
                b_f8["mfis_log_q_slope"][0] = mfis_log_q_slope
        else:
            b_i4["truth_pdg"][0] = 0
            b_i4["truth_nu_pdg"][0] = 0
            for c in (
                "truth_E_nu_gev", "truth_p_lep_gev", "truth_px_lep", "truth_py_lep", "truth_pz_lep",
                "truth_y_inel", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_vr_mm",
            ):
                b_f4[c][0] = NAN
            b_u1["genie_class_2comp"][0] = 0
            b_i1["truth_bin30"][0] = -1
            b_i1["truth_bin35"][0] = -1
            b_f8["gen_weight"][0] = 1.0
            b_i2["mfis_stratum_id"][0] = -1
            b_f8["mfis_log_q_slope"][0] = NAN

        ot.Fill()
        n_written += 1
        if t4_valid:
            n_4st_valid += 1
        if t3_valid:
            n_3st_valid += 1
        if orig_valid:
            n_orig_valid += 1

    if fin is not None:
        fin.Close()

    # Companion TTree 1: s231_truth_denoms (100% unfiltered pre-gate MC denominators)
    td_tree = ROOT.TTree("s231_truth_denoms", "Stage 231 Unfiltered Pre-Gate MC Truth Denominators")
    td_run = array("I", [int(truth_den["run"].item()) if "run" in truth_den else int(args.run)])
    td_ds = array("H", [dataset_id])
    td_sk = array("B", [sample_kind])
    _, td_era_val = infer_period_and_era(int(td_run[0]), is_mc, args.geom)
    td_era = array("B", [td_era_val])
    default_nin = int(getattr(args, "n_events_input", 0) or 0) if write_empty else n_nt
    td_nin = array("q", [int(truth_den["n_events_input"].item()) if "n_events_input" in truth_den else default_nin])
    td_npass = array("q", [int(truth_den["n_events_passed_gate"].item()) if "n_events_passed_gate" in truth_den else n_nt])
    td_nfid = array("q", [int(truth_den["n_fid_cc_numu"].item()) if "n_fid_cc_numu" in truth_den else 0])
    td_nrad = array("q", [int(truth_den["n_nf_radw"].item()) if "n_nf_radw" in truth_den else 0])
    td_npb = array("q", [int(truth_den["n_nf_pbmag"].item()) if "n_nf_pbmag" in truth_den else 0])
    td_not = array("q", [int(truth_den["n_nu_ot"].item()) if "n_nu_ot" in truth_den else 0])
    td_b30 = array("d", truth_den["denom_bin30"].tolist() if "denom_bin30" in truth_den else [0.0] * 30)
    td_b35 = array("d", truth_den["denom_bin35"].tolist() if "denom_bin35" in truth_den else [0.0] * 35)
    td_f4d = array("d", truth_den["flux4d_flat"].tolist() if "flux4d_flat" in truth_den else [0.0] * 1440)
    td_tree.Branch("run", td_run, "run/i")
    td_tree.Branch("dataset_id", td_ds, "dataset_id/s")
    td_tree.Branch("sample_kind", td_sk, "sample_kind/b")
    td_tree.Branch("era_id", td_era, "era_id/b")
    td_tree.Branch("n_events_input", td_nin, "n_events_input/L")
    td_tree.Branch("n_events_passed_gate", td_npass, "n_events_passed_gate/L")
    td_tree.Branch("n_fid_cc_numu", td_nfid, "n_fid_cc_numu/L")
    td_tree.Branch("n_nf_radw", td_nrad, "n_nf_radw/L")
    td_tree.Branch("n_nf_pbmag", td_npb, "n_nf_pbmag/L")
    td_tree.Branch("n_nu_ot", td_not, "n_nu_ot/L")
    td_tree.Branch("bin30", td_b30, "bin30[30]/D")
    td_tree.Branch("bin35", td_b35, "bin35[35]/D")
    td_tree.Branch("flux4d_flat", td_f4d, "flux4d_flat[1440]/D")
    if is_mc:
        td_tree.Fill()

    # Companion TTree 2: s231_bcid_livetime_ledger (100% unfiltered Data TAP==16 & TAP&16 ledger)
    bl_tree = ROOT.TTree("s231_bcid_livetime_ledger", "Stage 231 Unfiltered TAP==16 LHC BCID Livetime Ledger")
    bl_run = array("I", [0])
    bl_per = array("B", [0])
    bl_era = array("B", [0])
    bl_cols = (
        "n_total", "n_bad_3564", "n_coll", "n_empty", "n_unp_b1", "n_unp_b2", "n_inb_b1",
        "n_tap16_coll", "n_tap16_empty", "n_tap16_unp_b1", "n_tap16_unp_b2", "n_tap16_inb_b1", "n_tap16_bad3564",
        "n_tap_and16_coll", "n_tap_and16_empty", "n_tap_and16_unp_b1", "n_tap_and16_unp_b2",
        "n_tap_and16_inb_b1", "n_tap_and16_bad3564",
    )
    bl_bufs = {c: array("q", [0]) for c in bl_cols}
    bl_tree.Branch("run", bl_run, "run/i")
    bl_tree.Branch("period_id", bl_per, "period_id/b")
    bl_tree.Branch("era_id", bl_era, "era_id/b")
    for c, buf in bl_bufs.items():
        bl_tree.Branch(c, buf, f"{c}/L")
    for row in bcid_ledger.get("runs", []):
        r_i = int(row["run"])
        p_i, e_i = infer_period_and_era(r_i, False, args.geom)
        bl_run[0], bl_per[0], bl_era[0] = r_i, p_i, e_i
        for c in bl_cols:
            bl_bufs[c][0] = int(row.get(c, 0))
        bl_tree.Fill()

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()

    if audit_ctr.blinding_leaked_data_2526 != 0:
        raise RuntimeError(f"CRITICAL BLINDING LEAK: {audit_ctr.blinding_leaked_data_2526}")

    audit = {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "job_id": str(args.job_id),
        "is_mc": is_mc,
        "run": int(td_run[0]),
        "dataset_id": dataset_id,
        "file_seq": file_seq,
        "sample_kind": sample_kind,
        "stream_tag": stream_tag,
        "geom": str(args.geom),
        "zero_xaods_on_eos": True,
        "noredq_schema_verified": True,
        "empty_subshard": write_empty,
        "n_events_input": int(td_nin[0]),
        "n_events_passed_gate": int(td_npass[0]),
        "n_nt_entries": n_nt,
        "n_cov_entries": n_cov,
        "n_written": n_written,
        "n_4st_valid": n_4st_valid,
        "n_3st_valid": n_3st_valid,
        "n_orig_valid": n_orig_valid,
        "max_t4_cov_pz_diff_gev": round(max_t4_cov_pz_diff, 6),
        "n_checked_data_2526": audit_ctr.n_checked_data_2526,
        "n_blocked_data_2526": audit_ctr.n_blocked_data_2526,
        "n_allowed_cr_data_2526": audit_ctr.n_allowed_cr_data_2526,
        "n_bad_bcid_3564": audit_ctr.n_bad_bcid_3564,
        "blinding_leaked_data_2526": audit_ctr.blinding_leaked_data_2526,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
        "cpu_s": round(float(args.cpu_s), 3),
    }
    tmp_json = Path(args.out_json).with_suffix(".json.tmp")
    tmp_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_json, args.out_json)
    return audit


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 231 Env A Worker Compact Shard Builder (Schema 23101)")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--phys-4st", default="", help="Ephemeral 4r16 PHYS file from Athena")
    ap.add_argument("--cov-npz", default="", help="Entry-locked paired_cov_3st.npz from Athena")
    ap.add_argument("--write-empty-shard", action="store_true", help="Write valid 0-row Schema 23101 ROOT shard (zero-match Data sub-shard)")
    ap.add_argument("--n-events-input", type=int, default=0, help="Total input xAOD events scanned by indexer (for --write-empty-shard)")
    ap.add_argument("--truth-npz", default="", help="Unfiltered pre-gate truth_denom.npz")
    ap.add_argument("--bcid-json", default="", help="Unfiltered pre-gate bcid_ledger.json")
    ap.add_argument("--out-root", required=True, help="Output ZSTD-9 Schema 23101 ROOT shard")
    ap.add_argument("--out-json", required=True, help="Output worker audit JSON")
    ap.add_argument("--fieldmap-v2", default=str(DEFAULT_FIELDMAP_V2), help="Path to FaserFieldTable_v2.root")
    ap.add_argument("--calib-dir", default="", help="Timing calibration JSON dir (ref_offsets_run3.json + tof_maps_run3.json)")
    ap.add_argument("--target-events-json", default="", help="Optional target_events.json with per-event stream_tags")
    ap.add_argument("--is-mc", action="store_true")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--geom", default="TI12MC04")
    ap.add_argument("--dataset-id", type=int, default=0)
    ap.add_argument("--file-seq", type=int, default=0)
    ap.add_argument("--sample-kind", type=int, default=0)
    ap.add_argument("--stream-tag", type=int, default=0)
    ap.add_argument("--sample-weight", type=float, default=1.0)
    ap.add_argument("--mfis-stratum-id", type=int, default=-1)
    ap.add_argument("--mfis-log-q-slope", type=float, default=NAN)
    ap.add_argument("--strata-json", default="", help="Optional MFIS strata JSON for exact per-event log_q_slope")
    ap.add_argument("--keep-zero-track", action="store_true", help="Keep events with 0 tracks in all views")
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    compact_shard(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
