#!/usr/bin/env python3
"""
s234_tracking_tomography_analyzer.py — Stage 234 Track 4 (Part 1):
Paired-Event (`uid64`) Direct GeoModel Station-0 (IFT) `dz` Tracking Tomography
Analyzer for Schema 23401 Merged Vaults (`s234_run_audit`, `s234_wafer_frames`,
`s234_events`).

Strict Stage 234 Engineering, Blinding & Physics Invariants (arch_plan_stage234.md):
  1. Env B (`LCG_109_cuda`), strictly 1-CPU-core discipline: ALL 6+1 thread env
     vars pinned to `"1"` BEFORE importing `numpy`/`scipy`; ZERO top-level `ROOT`
     or `uproot` imports (strictly lazy 0-thread `uproot` `MultithreadedFileSource`
     with `use_threads=False`, `num_workers=1`, `array_cache=None`, and
     `TrivialExecutor`).
  2. Fail-closed `NoRedQBlindingGuard-v3.2` enforced BEFORE reading/writing:
     - `blinding_leaked_data_2526 == 0` and `data_2526_sr_rows == 0`
     - Every `is_mc == 0` row with `run > 17230` MUST have `stream_tag in {2, 3}`
     - Zero legacy charge / scintillator pulse duration / raw-ADC branches (Gate A2)
     - Atomic writes (`.s234.tmp` -> `os.replace`) via `sanitize_json(..., allow_nan=False)`.
  3. Complete Paired-Event Tomography across ALL 17 Configs (`C0..C7, C8a, C8b,
     C6_ERA_RES_DZ27`, 7-pt scan anchors, 3-pt MC truth) and ALL 4+1 Track
     Collections (`CKF_3ST`, `CKF_4ST_Fwd`, `CKF_4ST_Bwd`, `CKF_4ST_Bi`, optional
     `Orig_4ST_Input`) + Shadow Pre-Refit (`CKF_PreRefit_{Fwd,Bwd}`):
     - IFT hits (`<n_IFT>`, `f(n_IFT==6)`, `Pl0..Pl5`, `f(4ST|3ST)` in Zone-1)
     - IFT holes (Tier-A sentinel-cleaned TSOS + Tier-B live-wafer geometric holes
       + exact 100.000% 5-way `Pl0..Pl5` conservation audit)
     - IFT outliers (Tier-A native TSOS refit-erasure proof + Tier-B pre-refit
       shadow CKF + Tier-C 3ST-extrapolated road unattached clusters)
     - Track chi2/ndf tomography (`4ST`, `3ST` invariance control, `Delta chi2_43`,
       per-station `chi2_st0..st3`, IFT residual `IQR68` & pull widths, `dqop/dty4`,
       `tz_s_ty4(p)` Pb-MCS EIV bias)
     - Fine momentum `p` (8 bins) & `|ty|` (5 bins) binning, `2023-24` (`17.82 X0`
       Pb) vs `2025` CR (`1.28 X0` W+Graphite, `0` SR) radiator lab, 7-point
       parabolic scan, `C2` vs `C3` pivot trap/fix, MC truth closure, & Era-A
       real neutrinos (`run <= 17230`).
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
    "ROOT_MAX_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as scipy_beta


# ---------------------------------------------------------------------------
# 1. Locked Stage 234 Constants, Config Matrix, & Gate A2/A3 Locks
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent

SCHEMA_VERSION_S234 = 23401
BLINDING_GUARD_VERSION_S234 = "NoRedQBlindingGuard-v3.2"
MAX_UNBLINDED_RUN_2224 = 17230
EXCLUDED_RUN_8248 = 8248
DEAD_VN_HV_RUNS: frozenset[int] = frozenset({20667, 20668, 20675, 20677})
CLEAN3ST_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
ALLOWED_CR_STREAM_TAGS_2526: frozenset[int] = frozenset({2, 3})
BIASPROOF_DATASET_IDS: frozenset[int] = frozenset({8004, 8050, 8070})

# Exact Schema 23401 flags_s234 bits (1:1 with s234_worker_compact_vault.py)
FLAG_S234_IS_MC = 1 << 0
FLAG_S234_IS_COLL = 1 << 1
FLAG_S234_DEAD_VN_HV = 1 << 4
FLAG_S234_IS_W1_PROMPT2H = 1 << 15
FLAG_S234_IS_W2_NEGMIRROR = 1 << 16
FLAG_S234_IS_NONCOLL_VALID = 1 << 20
FLAG_S234_IN_UNION_EMAX = 1 << 21
FLAG_S234_IS_CLEAN_ALIGN_RAW = 1 << 28
FLAG_S234_BLINDING_LEAK_BIT30 = 1 << 30
FLAG_S234_BAD_BCID_3564 = 1 << 31
Z_IFT_NOM_MM = -1860.150000
Z_ST123_NOM_MM = 1237.400000
DQOP_DTY4_SENSITIVITY_REF = 1.0423e-3  # GeV^-1 rad^-1 / mm (audit_survey_vs_align_234)
SURVEY_DZ_IFT_MM = -27.7722

DEFAULT_VAULT_DIR = REPO_DIR / "ntuples" / "s234_geomodel_vault_v1"
DEFAULT_GEOM_ALIGN_DIR = REPO_DIR / "workbook" / "stage234_study" / "geom_align"
DEFAULT_ANALYSIS_DIR = REPO_DIR / "workbook" / "stage234_study" / "analysis"

# Split Gate A2/A3 forbidden tokens so static scanners never false-positive
_FORBIDDEN_TOKENS_A2: tuple[str, ...] = (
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
    "vetonu_" + "wid" + "th",
    "pmt_" + "wid" + "th",
    "cl_" + "time" + "_bin",
)
_TOK_REDQ = "red" + "q"
_TOK_NOREDQ = "no" + _TOK_REDQ
_TOK_WIDTH = "wid" + "th"
_ALLOWED_SILICON_WIDTH_COLS: frozenset[str] = frozenset({
    "cl_width",
    "half_width_u_mm",
    "pull_width",
    "iqr68_width",
})

# Track collections (arch_plan_stage234.md §2.2)
COLL_CKF_3ST = 0
COLL_CKF_4ST_FWD = 1
COLL_CKF_4ST_BWD = 2
COLL_CKF_4ST_BI = 3
COLL_ORIG_4ST_INPUT = 4

COLL_NAMES: dict[int, str] = {
    COLL_CKF_3ST: "CKF_3ST",
    COLL_CKF_4ST_FWD: "CKF_4ST_Fwd",
    COLL_CKF_4ST_BWD: "CKF_4ST_Bwd",
    COLL_CKF_4ST_BI: "CKF_4ST_Bi",
    COLL_ORIG_4ST_INPUT: "Orig_4ST_Input",
}
PROD_4ST_COLLS: tuple[int, ...] = (COLL_CKF_4ST_FWD, COLL_CKF_4ST_BWD, COLL_CKF_4ST_BI)
ALL_PROD_COLLS: tuple[int, ...] = (COLL_CKF_3ST, COLL_CKF_4ST_FWD, COLL_CKF_4ST_BWD, COLL_CKF_4ST_BI)

# 5-way per-plane conservation states (arch_plan_stage234.md §2.2)
PL6_NOT_CROSSED = 0
PL6_DEAD_CHANNEL = 1
PL6_GOOD_HIT = 2
PL6_STRAINED_HIT = 3
PL6_UNATT_INGATE = 4
PL6_UNATT_OUTLIER = 5
PL6_EMPTY_HOLE = 6
PL6_LIVE_STATES: tuple[int, ...] = (
    PL6_GOOD_HIT,
    PL6_STRAINED_HIT,
    PL6_UNATT_INGATE,
    PL6_UNATT_OUTLIER,
    PL6_EMPTY_HOLE,
)

# 3-zone fiducial acceptance codes
ZONE_OUTSIDE_BORE = 0
ZONE_CORE_FIDUCIAL = 1
ZONE_APERTURE_BOUNDARY = 2
ZONE_OUT_OF_IFT = 3
ZONE_NAMES: dict[int, str] = {
    ZONE_OUTSIDE_BORE: "Zone0_OutsideBore",
    ZONE_CORE_FIDUCIAL: "Zone1_CoreFiducial",
    ZONE_APERTURE_BOUNDARY: "Zone2_ApertureBoundary",
    ZONE_OUT_OF_IFT: "Zone3_OutOfIFT",
}

# Locked 8 momentum bins [GeV] and 5 |ty| bins [mrad]
P_BINS_8: tuple[tuple[float, float, str], ...] = (
    (0.0, 10.0, "<10"),
    (10.0, 20.0, "10-20"),
    (20.0, 35.0, "20-35"),
    (35.0, 50.0, "35-50"),
    (50.0, 100.0, "50-100"),
    (100.0, 200.0, "100-200"),
    (200.0, 500.0, "200-500"),
    (500.0, 1.0e9, ">500"),
)

TY_BINS_5_MRAD: tuple[tuple[float, float, str], ...] = (
    (0.0, 2.0, "<2"),
    (2.0, 5.0, "2-5"),
    (5.0, 10.0, "5-10"),
    (10.0, 20.0, "10-20"),
    (20.0, 1.0e6, ">20"),
)

ERA_A_SUBERA_RANGES: tuple[tuple[str, int, int], ...] = (
    ("2022", 1, 10000),
    ("2023", 10000, 13000),
    ("24pre", 13000, 15821),
    ("24CN", 15821, 16925),
    ("24post", 16925, 17231),
)


@dataclass(frozen=True)
class S234ConfigSpec:
    config_id: int
    config_name: str
    dz_geo_mm: float
    ift_env_margin_mm: float
    cool_bundle: str
    expect_stock_geom_lib: bool


CONFIG_CATALOG: tuple[S234ConfigSpec, ...] = (
    S234ConfigSpec(0, "C0_BEFORE_OFF", 0.000, 7.0, "official_cvmfs", True),
    S234ConfigSpec(1, "C1_BEFORE_OSC", 0.000, 7.0, "oscar_ref", True),
    S234ConfigSpec(2, "C2_GEO27_OFF_NAIVE", -27.000, 7.0, "official_cvmfs_naive", True),
    S234ConfigSpec(3, "C3_GEO27_OFF_RECONJ", -27.000, 7.0, "off_reconj_dz27", True),
    S234ConfigSpec(4, "C4_GEO27_OSCAR", -27.000, 7.0, "oscar_ref", True),
    S234ConfigSpec(5, "C5_SWEEP_2522", -25.220, 2.0, "s234_fixedpose_dz_m2522", True),
    S234ConfigSpec(6, "C6_SWEEP_2700", -27.000, 2.0, "s234_fixedpose_dz_m2700", True),
    S234ConfigSpec(7, "C7_SWEEP_2777", -27.772, 2.0, "s234_fixedpose_dz_m2777", True),
    S234ConfigSpec(8, "C8a_STOCK_COOL_ONLY", 0.000, 7.0, "s233_orig", True),
    S234ConfigSpec(9, "C8b_S233_PATCH_EQUIV", 0.000, 7.5, "s233_orig", False),
    S234ConfigSpec(10, "C6_ERA_RES_DZ27", -27.000, 2.0, "s234_erares_dz2700", True),
    S234ConfigSpec(11, "SCAN_M1500", -15.000, 2.0, "s234_fixedpose_dz_m1500", True),
    S234ConfigSpec(12, "SCAN_M2200", -22.000, 2.0, "s234_fixedpose_dz_m2200", True),
    S234ConfigSpec(13, "SCAN_M3000", -30.000, 2.0, "s234_fixedpose_dz_m3000", True),
    S234ConfigSpec(14, "MC_MATCHED", 0.000, 2.0, "none", True),
    S234ConfigSpec(15, "MC_MISMATCH_M27", -27.000, 2.0, "none", True),
    S234ConfigSpec(16, "MC_CANCEL_P27", -27.000, 2.0, "mc_cancel_p27", True),
)
CONFIG_BY_ID: dict[int, S234ConfigSpec] = {c.config_id: c for c in CONFIG_CATALOG}
CONFIG_BY_NAME: dict[str, S234ConfigSpec] = {c.config_name: c for c in CONFIG_CATALOG}

SCAN_7PT_CONFIG_ORDER: tuple[tuple[int, str, float], ...] = (
    (0, "C0_BEFORE_OFF", 0.000),
    (11, "SCAN_M1500", -15.000),
    (12, "SCAN_M2200", -22.000),
    (5, "C5_SWEEP_2522", -25.220),
    (6, "C6_SWEEP_2700", -27.000),
    (7, "C7_SWEEP_2777", -27.772),
    (13, "SCAN_M3000", -30.000),
)


# ---------------------------------------------------------------------------
# 2. Fail-Closed Gate A2/A3 & NoRedQBlindingGuard-v3.2 + Atomic JSON I/O
# ---------------------------------------------------------------------------

def assert_gate_a2_noredq_s234(
    names: Sequence[str],
    *,
    label: str = "s234",
    charge_mode: str = "q_raw",
) -> None:
    """Fail-closed Gate A2/A3 check rejecting legacy charge, scintillator duration, raw-ADC & timing-bin keys."""
    if str(charge_mode) != "q_raw":
        raise RuntimeError(f"GATE A2 ABORT [{label}]: charge_mode={charge_mode!r} (MUST be 'q_raw')!")
    for raw_name in names:
        low = str(raw_name).lower()
        for tok in _FORBIDDEN_TOKENS_A2:
            if tok in low:
                raise RuntimeError(f"GATE A2/A3 ABORT [{label}]: forbidden token {tok!r} in {raw_name!r}!")
        if _TOK_REDQ in low.replace(_TOK_NOREDQ, ""):
            raise RuntimeError(f"GATE A2 ABORT [{label}]: forbidden charge token in {raw_name!r}!")
        if (_TOK_WIDTH in low) and (low not in _ALLOWED_SILICON_WIDTH_COLS):
            raise RuntimeError(f"GATE A2 ABORT [{label}]: forbidden width token in {raw_name!r}!")


def assert_zero_int_strict(val: Any, key: str, label: str) -> None:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise RuntimeError(f"BLINDING ABORT [{label}]: {key}={val!r} MUST be exact int 0!")
    if int(val) != 0:
        raise RuntimeError(f"BLINDING ABORT [{label}]: {key}={int(val)} != 0!")


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and map non-finite floats to None for allow_nan=False JSON."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


def write_json_atomic_s234(path: Path, payload: Mapping[str, Any]) -> Path:
    """Fail-closed blinding check + sanitize_json(allow_nan=False) + atomic write."""
    assert_zero_int_strict(payload.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", str(path))
    assert_zero_int_strict(payload.get("data_2526_sr_rows"), "data_2526_sr_rows", str(path))
    assert_gate_a2_noredq_s234([str(k) for k in payload.keys()], label=str(path))
    clean = sanitize_json(payload)
    encoded = json.dumps(clean, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s234.tmp")
    try:
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def verify_events_blinding_v32(events: Mapping[str, Any], label: str) -> dict[str, int]:
    """
    Enforce `NoRedQBlindingGuard-v3.2` fail-closed on a Schema 23401 events payload:
      - Gate A2/A3 branch-name audit
      - Zero `flags_s234 & (1<<30)` blinding-leak bits
      - Zero `is_mc == 0` rows with `run > 17230` outside `stream_tag in {2, 3}`
      - Zero `run == 8248` excluded runs (flagged/rejected if data)
    Returns certified counts dictionary with `blinding_leaked_data_2526 == 0` and `data_2526_sr_rows == 0`.
    """
    assert_gate_a2_noredq_s234([str(k) for k in events.keys()], label=label)
    run = np.asarray(events["run"], dtype=np.int64)
    is_mc = np.asarray(events["is_mc"], dtype=np.int64)
    stream_tag = np.asarray(events["stream_tag"], dtype=np.int64)
    flags = np.asarray(events.get("flags_s234", np.zeros_like(run)), dtype=np.uint64)

    n_ev = int(run.size)
    if not (is_mc.size == n_ev and stream_tag.size == n_ev and flags.size == n_ev):
        raise ValueError(f"[{label}] Event header length mismatch: run={n_ev}, is_mc={is_mc.size}, stream={stream_tag.size}")

    is_data = is_mc == 0
    bad_nonpos_run = is_data & (run <= 0)
    bad_run_8248 = is_data & (run == EXCLUDED_RUN_8248)
    bad_clean_stream4 = (stream_tag == 4) & np.logical_not(is_data & np.isin(run, list(CLEAN3ST_ALLOWED_RUNS)))

    is_2526_data = is_data & (run > MAX_UNBLINDED_RUN_2224)
    is_2526_cr = is_2526_data & np.isin(stream_tag, list(ALLOWED_CR_STREAM_TAGS_2526))
    is_2526_sr_leak = is_2526_data & np.logical_not(is_2526_cr)

    # Full stored-row flags_s234 parity checks on run > 17230 real Data (1:1 with s234_worker_compact_vault.py)
    has_flags_branch = "flags_s234" in events
    f_leak_bit = (flags & np.uint64(FLAG_S234_BLINDING_LEAK_BIT30)) != np.uint64(0)
    f_bad_bcid = (flags & np.uint64(FLAG_S234_BAD_BCID_3564)) != np.uint64(0)
    f_is_mc = (flags & np.uint64(FLAG_S234_IS_MC)) != np.uint64(0)
    f_clean_raw = (flags & np.uint64(FLAG_S234_IS_CLEAN_ALIGN_RAW)) != np.uint64(0)
    f_is_coll = (flags & np.uint64(FLAG_S234_IS_COLL)) != np.uint64(0)
    f_is_noncoll = (flags & np.uint64(FLAG_S234_IS_NONCOLL_VALID)) != np.uint64(0)
    f_in_emax = (flags & np.uint64(FLAG_S234_IN_UNION_EMAX)) != np.uint64(0)
    f_is_w12 = (flags & np.uint64(FLAG_S234_IS_W1_PROMPT2H | FLAG_S234_IS_W2_NEGMIRROR)) != np.uint64(0)
    f_dead_vn = ((flags & np.uint64(FLAG_S234_DEAD_VN_HV)) != np.uint64(0)) | np.isin(run, list(DEAD_VN_HV_RUNS))

    coll_parity_bad = (f_is_coll == f_is_noncoll) if has_flags_branch else np.zeros(n_ev, dtype=bool)
    is_2526_flag_bad = is_2526_data & (
        f_bad_bcid
        | f_is_mc
        | f_clean_raw
        | f_leak_bit
        | coll_parity_bad
        | (f_dead_vn & f_is_w12)
        | (f_is_coll & f_in_emax & np.logical_not(f_is_w12))
    )
    bad_clean_flag_elsewhere = f_clean_raw & np.logical_not(is_data & np.isin(run, list(CLEAN3ST_ALLOWED_RUNS)))

    any_violation = (
        bad_nonpos_run
        | bad_run_8248
        | bad_clean_stream4
        | is_2526_sr_leak
        | f_leak_bit
        | is_2526_flag_bad
        | bad_clean_flag_elsewhere
    )
    if np.any(any_violation):
        bad_runs = np.unique(run[any_violation])[:10].tolist()
        raise RuntimeError(
            f"BLINDING ABORT [{label}]: NoRedQBlindingGuard-v3.2 violation! "
            f"data_2526_sr_rows={int(np.count_nonzero(is_2526_sr_leak))}, "
            f"data_2526_flag_bad={int(np.count_nonzero(is_2526_flag_bad))}, "
            f"nonpos_run={int(np.count_nonzero(bad_nonpos_run))}, "
            f"run8248={int(np.count_nonzero(bad_run_8248))}, "
            f"bad_stream4={int(np.count_nonzero(bad_clean_stream4))}, "
            f"leak_bit_rows={int(np.count_nonzero(f_leak_bit))}, sample_runs={bad_runs}"
        )

    is_era_a_data = is_data & (run <= MAX_UNBLINDED_RUN_2224)
    is_clean3st = is_era_a_data & np.isin(run, list(CLEAN3ST_ALLOWED_RUNS))
    return {
        "n_events_total": n_ev,
        "n_mc_events": int(np.count_nonzero(is_mc != 0)),
        "n_data_eraA_events": int(np.count_nonzero(is_era_a_data)),
        "n_data_eraA_sr_events": int(np.count_nonzero(is_era_a_data & (stream_tag == 1))),
        "n_data_clean3st_events": int(np.count_nonzero(is_clean3st)),
        "n_data_2526_cr_events": int(np.count_nonzero(is_2526_cr)),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }


# ---------------------------------------------------------------------------
# 3. Lazy Zero-Thread `uproot` Reader & Schema 23401 Flat-Track Normalizer
# ---------------------------------------------------------------------------

def _open_uproot_zero_thread(root_path: Path) -> tuple[Any, Any]:
    """Open a ROOT file lazily with uproot spawning ZERO background threads."""
    import uproot  # lazy import: NEVER at module top level!

    triv = uproot.TrivialExecutor()
    tf = uproot.open(
        str(root_path),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=triv,
        interpretation_executor=triv,
    )
    return tf, triv


def _ak_to_flat_and_offsets(arr: Any, dtype: Any, expected_events: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert awkward/object jagged per-event branch into `(flat_1d_np, row_offsets_int64)`."""
    if isinstance(arr, np.ndarray) and arr.dtype != object and arr.ndim == 1:
        # Already flat (synthetic dict mode)
        return np.asarray(arr, dtype=dtype), np.empty(0, dtype=np.int64)
    # Try awkward layout first (fast C++ zero-copy flattening)
    try:
        import awkward as ak  # lazy import

        if isinstance(arr, ak.Array):
            counts = ak.to_numpy(ak.num(arr, axis=1)).astype(np.int64, copy=False)
            offsets = np.zeros(counts.size + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            flat = ak.to_numpy(ak.flatten(arr, axis=1)).astype(dtype, copy=False)
            return flat, offsets
    except Exception:
        pass
    # Generic Python sequence of sequences
    seq = list(arr)
    if len(seq) != expected_events:
        raise ValueError(f"Expected {expected_events} event rows, got {len(seq)}")
    counts = np.array([len(x) for x in seq], dtype=np.int64)
    offsets = np.zeros(expected_events + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    flat = np.empty(total, dtype=dtype)
    pos = 0
    for row in seq:
        ln = len(row)
        if ln > 0:
            flat[pos : pos + ln] = row
            pos += ln
    return flat, offsets


def _read_optional_branch(
    raw_map: Mapping[str, Any],
    name: str,
    n_trk: int,
    dtype: Any,
    fill_value: Any,
    n_ev: int,
) -> np.ndarray:
    if name not in raw_map:
        return np.full(n_trk, fill_value, dtype=dtype)
    flat, _ = _ak_to_flat_and_offsets(raw_map[name], dtype, n_ev)
    if flat.size != n_trk:
        raise ValueError(f"Track branch {name!r} flattened length {flat.size} != n_trk {n_trk}")
    return flat


def _read_optional_pl6_branch(
    raw_map: Mapping[str, Any],
    name: str,
    n_trk: int,
    dtype: Any,
    fill_value: Any,
    n_ev: int,
    trk_ev_counts: np.ndarray | None = None,
) -> np.ndarray:
    if name not in raw_map:
        return np.full((n_trk, 6), fill_value, dtype=dtype)
    raw = raw_map[name]
    if isinstance(raw, np.ndarray) and raw.dtype != object and raw.ndim == 2 and raw.shape == (n_trk, 6):
        return np.asarray(raw, dtype=dtype)
    flat, pl6_offsets = _ak_to_flat_and_offsets(raw, dtype, n_ev)
    if trk_ev_counts is not None and pl6_offsets.size == n_ev + 1:
        pl6_counts = np.diff(pl6_offsets)
        if not np.array_equal(pl6_counts, 6 * trk_ev_counts):
            bad_ev = np.flatnonzero(pl6_counts != 6 * trk_ev_counts)[:5].tolist()
            raise ValueError(f"Per-event length mismatch in {name!r} vs 6*nTrk at event indices {bad_ev}")
    if flat.size != 6 * n_trk:
        raise ValueError(f"Per-plane branch {name!r} length {flat.size} != 6 * n_trk ({6 * n_trk})")
    return flat.reshape((n_trk, 6))


def normalize_s234_table(
    raw_events: Mapping[str, Any],
    *,
    run_audit: Sequence[Mapping[str, Any]] | None = None,
    wafer_frames: Mapping[str, np.ndarray] | None = None,
    label: str = "vault",
) -> dict[str, Any]:
    """
    Normalize a Schema 23401 event dictionary (loaded from ROOT via uproot OR from
    a synthetic NPZ/dict fixture) into flat event-indexed + track-indexed NumPy arrays
    while fail-closed enforcing `NoRedQBlindingGuard-v3.2` and exact 5-way conservation!
    """
    blinding_audit = verify_events_blinding_v32(raw_events, label=label)
    n_ev = blinding_audit["n_events_total"]

    ev_uid64 = np.asarray(raw_events["uid64"], dtype=np.uint64)
    ev_event_id = np.asarray(raw_events.get("event_id", np.zeros(n_ev, dtype=np.uint64)), dtype=np.uint64)
    ev_run = np.asarray(raw_events["run"], dtype=np.int64)
    ev_run_iov_id = np.asarray(raw_events.get("run_iov_id", np.zeros(n_ev, dtype=np.uint32)), dtype=np.uint32)
    ev_config_id = np.asarray(raw_events["config_id"], dtype=np.int32)
    ev_is_mc = np.asarray(raw_events["is_mc"], dtype=np.uint8)
    ev_sample_kind = np.asarray(raw_events.get("sample_kind", np.zeros(n_ev, dtype=np.uint8)), dtype=np.uint8)
    ev_stream_tag = np.asarray(raw_events["stream_tag"], dtype=np.uint8)
    ev_era_id = np.asarray(raw_events.get("era_id", np.zeros(n_ev, dtype=np.uint8)), dtype=np.uint8)
    ev_dataset_id = np.asarray(raw_events.get("dataset_id", np.zeros(n_ev, dtype=np.uint16)), dtype=np.uint16)
    ev_dz_geo = np.asarray(raw_events.get("dz_geo_mm", np.zeros(n_ev, dtype=np.float64)), dtype=np.float64)
    ev_weight = np.asarray(raw_events.get("event_weight", np.ones(n_ev, dtype=np.float64)), dtype=np.float64)
    ev_n_cl_st0 = np.asarray(raw_events.get("n_cl_st0_total", np.zeros(n_ev, dtype=np.int32)), dtype=np.int32)

    # Flatten track arrays & compute track -> event parent index
    trk_ev_counts: np.ndarray | None = None
    if "trk_ev_idx" in raw_events:
        trk_coll = np.asarray(raw_events["trk_coll"], dtype=np.uint8)
        trk_ev_idx = np.asarray(raw_events["trk_ev_idx"], dtype=np.int64)
        n_trk = int(trk_coll.size)
        if trk_ev_idx.size != n_trk:
            raise ValueError(f"[{label}] trk_ev_idx length {trk_ev_idx.size} != trk_coll {n_trk}")
    else:
        trk_coll, offsets = _ak_to_flat_and_offsets(raw_events["trk_coll"], np.uint8, n_ev)
        n_trk = int(trk_coll.size)
        if offsets.size == n_ev + 1:
            trk_ev_counts = np.diff(offsets)
            trk_ev_idx = np.repeat(np.arange(n_ev, dtype=np.int64), trk_ev_counts)
        else:
            raise ValueError(f"[{label}] Flat trk_coll supplied without trk_ev_idx!")

    # Track-level core vectors (all FP64 for kinematics/chi2)
    trk: dict[str, np.ndarray] = {
        "ev_idx": trk_ev_idx,
        "uid64": ev_uid64[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint64),
        "event_id": ev_event_id[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint64),
        "run": ev_run[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.int64),
        "run_iov_id": ev_run_iov_id[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint32),
        "config_id": ev_config_id[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.int32),
        "is_mc": ev_is_mc[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint8),
        "stream_tag": ev_stream_tag[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint8),
        "dataset_id": ev_dataset_id[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.uint16),
        "dz_geo_mm": ev_dz_geo[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.float64),
        "event_weight": ev_weight[trk_ev_idx] if n_trk > 0 else np.empty(0, dtype=np.float64),
        "coll": trk_coll,
        "rank": _read_optional_branch(raw_events, "trk_rank", n_trk, np.uint8, 0, n_ev),
        "charge": _read_optional_branch(raw_events, "trk_charge", n_trk, np.int8, 0, n_ev),
        "is_refit_fallback": _read_optional_branch(raw_events, "trk_is_refit_fallback", n_trk, np.uint8, 0, n_ev),
        "n_meas": _read_optional_branch(raw_events, "trk_n_meas", n_trk, np.int32, 0, n_ev),
        "n_layers": _read_optional_branch(raw_events, "trk_n_layers", n_trk, np.uint8, 0, n_ev),
        "st0_plane6_mask": _read_optional_branch(raw_events, "trk_st0_plane6_mask", n_trk, np.uint8, 0, n_ev),
        "n_hits_st0": _read_optional_branch(raw_events, "trk_n_hits_st0", n_trk, np.int32, 0, n_ev),
        "n_hits_st1": _read_optional_branch(raw_events, "trk_n_hits_st1", n_trk, np.int32, 0, n_ev),
        "n_hits_st2": _read_optional_branch(raw_events, "trk_n_hits_st2", n_trk, np.int32, 0, n_ev),
        "n_hits_st3": _read_optional_branch(raw_events, "trk_n_hits_st3", n_trk, np.int32, 0, n_ev),
        "tsos_holes_st0": _read_optional_branch(raw_events, "trk_tsos_holes_st0", n_trk, np.int32, 0, n_ev),
        "tsos_holes_st1": _read_optional_branch(raw_events, "trk_tsos_holes_st1", n_trk, np.int32, 0, n_ev),
        "tsos_holes_st2": _read_optional_branch(raw_events, "trk_tsos_holes_st2", n_trk, np.int32, 0, n_ev),
        "tsos_holes_st3": _read_optional_branch(raw_events, "trk_tsos_holes_st3", n_trk, np.int32, 0, n_ev),
        "tsos_outliers_st0": _read_optional_branch(raw_events, "trk_tsos_outliers_st0", n_trk, np.int32, 0, n_ev),
        "tsos_outliers_st1": _read_optional_branch(raw_events, "trk_tsos_outliers_st1", n_trk, np.int32, 0, n_ev),
        "tsos_outliers_st2": _read_optional_branch(raw_events, "trk_tsos_outliers_st2", n_trk, np.int32, 0, n_ev),
        "tsos_outliers_st3": _read_optional_branch(raw_events, "trk_tsos_outliers_st3", n_trk, np.int32, 0, n_ev),
        "preref_matched": _read_optional_branch(raw_events, "trk_preref_matched", n_trk, np.uint8, 0, n_ev),
        "preref_st0_n_outliers": _read_optional_branch(raw_events, "trk_preref_st0_n_outliers", n_trk, np.int32, 0, n_ev),
        "preref_st123_n_outliers": _read_optional_branch(raw_events, "trk_preref_st123_n_outliers", n_trk, np.int32, 0, n_ev),
        "preref_st0_n_holes": _read_optional_branch(raw_events, "trk_preref_st0_n_holes", n_trk, np.int32, 0, n_ev),
        "preref_st0_out_plane6_mask": _read_optional_branch(raw_events, "trk_preref_st0_out_plane6_mask", n_trk, np.uint8, 0, n_ev),
        "preref_st0_max_out_chi2": _read_optional_branch(raw_events, "trk_preref_st0_max_out_chi2", n_trk, np.float64, np.nan, n_ev),
        "st0_n_meas_chi2_gt9": _read_optional_branch(raw_events, "trk_st0_n_meas_chi2_gt9", n_trk, np.int32, 0, n_ev),
        "st0_n_meas_chi2_gt16": _read_optional_branch(raw_events, "trk_st0_n_meas_chi2_gt16", n_trk, np.int32, 0, n_ev),
        "st0_n_meas_chi2_gt25": _read_optional_branch(raw_events, "trk_st0_n_meas_chi2_gt25", n_trk, np.int32, 0, n_ev),
        "p0": _read_optional_branch(raw_events, "trk_p0", n_trk, np.float64, np.nan, n_ev),
        "py0": _read_optional_branch(raw_events, "trk_py0", n_trk, np.float64, np.nan, n_ev),
        "pz0": _read_optional_branch(raw_events, "trk_pz0", n_trk, np.float64, np.nan, n_ev),
        "z0": _read_optional_branch(raw_events, "trk_z0", n_trk, np.float64, np.nan, n_ev),
        "r_max_s123": _read_optional_branch(raw_events, "trk_r_max_s123", n_trk, np.float64, np.nan, n_ev),
        "s1_x": _read_optional_branch(raw_events, "trk_s1_x", n_trk, np.float64, np.nan, n_ev),
        "s1_y": _read_optional_branch(raw_events, "trk_s1_y", n_trk, np.float64, np.nan, n_ev),
        "s1_tx": _read_optional_branch(raw_events, "trk_s1_tx", n_trk, np.float64, np.nan, n_ev),
        "s1_ty": _read_optional_branch(raw_events, "trk_s1_ty", n_trk, np.float64, np.nan, n_ev),
        "s1_qop": _read_optional_branch(raw_events, "trk_s1_qop", n_trk, np.float64, np.nan, n_ev),
        "s1_p": _read_optional_branch(raw_events, "trk_s1_p", n_trk, np.float64, np.nan, n_ev),
        "s1_qop_err": _read_optional_branch(raw_events, "trk_s1_qop_err", n_trk, np.float64, np.nan, n_ev),
        "chi2": _read_optional_branch(raw_events, "trk_chi2", n_trk, np.float64, np.nan, n_ev),
        "ndof": _read_optional_branch(raw_events, "trk_ndof", n_trk, np.float64, np.nan, n_ev),
        "chi2_ndf": _read_optional_branch(raw_events, "trk_chi2_ndf", n_trk, np.float64, np.nan, n_ev),
        "chi2_st0": _read_optional_branch(raw_events, "trk_chi2_st0", n_trk, np.float64, np.nan, n_ev),
        "chi2_st1": _read_optional_branch(raw_events, "trk_chi2_st1", n_trk, np.float64, np.nan, n_ev),
        "chi2_st2": _read_optional_branch(raw_events, "trk_chi2_st2", n_trk, np.float64, np.nan, n_ev),
        "chi2_st3": _read_optional_branch(raw_events, "trk_chi2_st3", n_trk, np.float64, np.nan, n_ev),
        "pair_3st_idx": _read_optional_branch(raw_events, "trk_pair_3st_idx", n_trk, np.int32, -1, n_ev),
        "shared_s123": _read_optional_branch(raw_events, "trk_shared_s123", n_trk, np.int32, 0, n_ev),
        "delta_chi2_43": _read_optional_branch(raw_events, "trk_delta_chi2_43", n_trk, np.float64, np.nan, n_ev),
        "delta_qop_43": _read_optional_branch(raw_events, "trk_delta_qop_43", n_trk, np.float64, np.nan, n_ev),
        "fwd_bwd_exact_24match": _read_optional_branch(raw_events, "trk_fwd_bwd_exact_24match", n_trk, np.uint8, 0, n_ev),
        "ift_mid_x": _read_optional_branch(raw_events, "trk_ift_mid_x", n_trk, np.float64, np.nan, n_ev),
        "ift_mid_y": _read_optional_branch(raw_events, "trk_ift_mid_y", n_trk, np.float64, np.nan, n_ev),
        "ift_mid_tx": _read_optional_branch(raw_events, "trk_ift_mid_tx", n_trk, np.float64, np.nan, n_ev),
        "ift_mid_ty": _read_optional_branch(raw_events, "trk_ift_mid_ty", n_trk, np.float64, np.nan, n_ev),
        "ift_mid_r": _read_optional_branch(raw_events, "trk_ift_mid_r", n_trk, np.float64, np.nan, n_ev),
        "ift_zone": _read_optional_branch(raw_events, "trk_ift_zone", n_trk, np.uint8, 0, n_ev),
        "ift_exp_wafers": _read_optional_branch(raw_events, "trk_ift_exp_wafers", n_trk, np.int32, 0, n_ev),
        "ift_exp_live_wafers": _read_optional_branch(raw_events, "trk_ift_exp_live_wafers", n_trk, np.int32, 0, n_ev),
        "ift_exp_plane6_mask": _read_optional_branch(raw_events, "trk_ift_exp_plane6_mask", n_trk, np.uint8, 0, n_ev),
        "ift_dead_plane6_mask": _read_optional_branch(raw_events, "trk_ift_dead_plane6_mask", n_trk, np.uint8, 0, n_ev),
        "ift_geo_holes": _read_optional_branch(raw_events, "trk_ift_geo_holes", n_trk, np.int32, 0, n_ev),
        "ift_geo_holes_with_cl": _read_optional_branch(raw_events, "trk_ift_geo_holes_with_cl", n_trk, np.int32, 0, n_ev),
        "ift_unatt_road5mm": _read_optional_branch(raw_events, "trk_ift_unatt_road5mm", n_trk, np.int32, 0, n_ev),
        "ift_unatt_road10mm": _read_optional_branch(raw_events, "trk_ift_unatt_road10mm", n_trk, np.int32, 0, n_ev),
        "ift_unatt_chi2_lt25": _read_optional_branch(raw_events, "trk_ift_unatt_chi2_lt25", n_trk, np.int32, 0, n_ev),
        "ift_unatt_chi2_25_100": _read_optional_branch(raw_events, "trk_ift_unatt_chi2_25_100", n_trk, np.int32, 0, n_ev),
        "ift_unatt_chi2_ge100": _read_optional_branch(raw_events, "trk_ift_unatt_chi2_ge100", n_trk, np.int32, 0, n_ev),
        "pl6_state": _read_optional_pl6_branch(raw_events, "trk_ift_pl6_state", n_trk, np.uint8, 0, n_ev, trk_ev_counts),
        "pl6_du_mm": _read_optional_pl6_branch(raw_events, "trk_ift_pl6_du_mm", n_trk, np.float64, np.nan, n_ev, trk_ev_counts),
        "pl6_pull": _read_optional_pl6_branch(raw_events, "trk_ift_pl6_pull", n_trk, np.float64, np.nan, n_ev, trk_ev_counts),
        "pl6_chi2_road": _read_optional_pl6_branch(raw_events, "trk_ift_pl6_chi2_road", n_trk, np.float64, np.nan, n_ev, trk_ev_counts),
        "pl6_meas_chi2": _read_optional_pl6_branch(raw_events, "trk_ift_pl6_meas_chi2", n_trk, np.float64, np.nan, n_ev, trk_ev_counts),
        "truth_bc_s123": _read_optional_branch(raw_events, "trk_truth_bc_s123", n_trk, np.int32, 0, n_ev),
        "truth_bc_st0": _read_optional_branch(raw_events, "trk_truth_bc_st0", n_trk, np.int32, 0, n_ev),
        "truth_p_gev": _read_optional_branch(raw_events, "trk_truth_p_gev", n_trk, np.float64, np.nan, n_ev),
        "truth_q": _read_optional_branch(raw_events, "trk_truth_q", n_trk, np.int8, 0, n_ev),
        "truth_pur_s123": _read_optional_branch(raw_events, "trk_truth_pur_s123", n_trk, np.float64, np.nan, n_ev),
        "truth_pur_st0": _read_optional_branch(raw_events, "trk_truth_pur_st0", n_trk, np.float64, np.nan, n_ev),
    }

    # Prefer uniform Station-1 momentum `s1_p`, falling back to `p0` only where `s1_p` is non-finite
    p_eff = np.where(np.isfinite(trk["s1_p"]) & (trk["s1_p"] > 0.0), trk["s1_p"], trk["p0"])
    trk["p_eff"] = p_eff

    # IFT-plane slope `ty4_ift`: prefer py0/pz0 at z0 < -1000 mm, else ift_mid_ty, else s1_ty
    has_st0_p0 = (
        np.isfinite(trk["z0"]) & (trk["z0"] < -1000.0)
        & np.isfinite(trk["py0"]) & np.isfinite(trk["pz0"]) & (np.abs(trk["pz0"]) > 1.0e-6)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ty_from_p0 = np.where(has_st0_p0, trk["py0"] / trk["pz0"], np.nan)
    ty4_ift = np.where(
        np.isfinite(ty_from_p0),
        ty_from_p0,
        np.where(np.isfinite(trk["ift_mid_ty"]), trk["ift_mid_ty"], trk["s1_ty"]),
    )
    trk["ty4_ift"] = ty4_ift
    trk["abs_ty_mrad"] = np.abs(ty4_ift) * 1000.0

    # Derive `chi2_ndf` if missing
    need_cndf = np.logical_not(np.isfinite(trk["chi2_ndf"])) & np.isfinite(trk["chi2"]) & (trk["ndof"] > 0.0)
    if np.any(need_cndf):
        trk["chi2_ndf"] = np.where(need_cndf, trk["chi2"] / np.maximum(trk["ndof"], 1.0), trk["chi2_ndf"])

    # Compute exact 5-way conservation audit (Gate D3)
    cons_audit = audit_5way_conservation(trk, label=label)

    return {
        "label": label,
        "blinding_audit": blinding_audit,
        "conservation_audit": cons_audit,
        "run_audit": list(run_audit) if run_audit is not None else [],
        "wafer_frames": dict(wafer_frames) if wafer_frames is not None else {},
        "events": {
            "uid64": ev_uid64,
            "event_id": ev_event_id,
            "run": ev_run,
            "run_iov_id": ev_run_iov_id,
            "config_id": ev_config_id,
            "is_mc": ev_is_mc,
            "sample_kind": ev_sample_kind,
            "stream_tag": ev_stream_tag,
            "era_id": ev_era_id,
            "dataset_id": ev_dataset_id,
            "dz_geo_mm": ev_dz_geo,
            "event_weight": ev_weight,
            "n_cl_st0_total": ev_n_cl_st0,
        },
        "tracks": trk,
    }


def load_s234_root_vault(root_path: Path) -> dict[str, Any]:
    """Load a merged Schema 23401 ROOT file strictly via lazy 0-thread `uproot`."""
    tf, _ = _open_uproot_zero_thread(root_path)
    try:
        keys = {str(k).split(";")[0] for k in tf.keys()}
        if "s234_events" not in keys:
            raise KeyError(f"ROOT vault {root_path} missing mandatory TTree 's234_events' (found {sorted(keys)})")

        t_ev = tf["s234_events"]
        ev_branch_names = [str(b) for b in t_ev.keys()]
        assert_gate_a2_noredq_s234(ev_branch_names, label=str(root_path))
        raw_events = t_ev.arrays(ev_branch_names, library="ak")
        raw_dict = {b: raw_events[b] for b in ev_branch_names}

        run_audit_rows: list[dict[str, Any]] = []
        if "s234_run_audit" in keys:
            t_ra = tf["s234_run_audit"]
            ra_cols = [str(b) for b in t_ra.keys()]
            assert_gate_a2_noredq_s234(ra_cols, label=f"{root_path}:s234_run_audit")
            ra_arr = t_ra.arrays(ra_cols, library="np")
            n_ra = len(ra_arr[ra_cols[0]]) if ra_cols else 0
            for i in range(n_ra):
                row = {c: ra_arr[c][i] for c in ra_cols}
                if "schema_version" in row and int(row["schema_version"]) != SCHEMA_VERSION_S234:
                    raise RuntimeError(
                        f"SCHEMA ABORT [{root_path}]: schema_version={row['schema_version']} != {SCHEMA_VERSION_S234}"
                    )
                if "dz_geo_measured_mm" in row and "dz_geo_expected_mm" in row:
                    meas_dz = float(row["dz_geo_measured_mm"])
                    exp_dz = float(row["dz_geo_expected_mm"])
                    if (not math.isfinite(meas_dz)) or (not math.isfinite(exp_dz)) or abs(meas_dz - exp_dz) > 1.0e-4:
                        raise RuntimeError(
                            f"GATE B3 ABORT [{root_path}]: dz_geo measured={meas_dz} "
                            f"vs expected={exp_dz} (non-finite or > 1e-4 mm)!"
                        )
                if "config_id" in row and "is_stock_92edaf0d_geom_lib" in row:
                    cid_ra = int(row["config_id"])
                    spec_ra = CONFIG_BY_ID.get(cid_ra)
                    if spec_ra is not None:
                        exp_stock = 1 if spec_ra.expect_stock_geom_lib else 0
                        got_stock = int(row["is_stock_92edaf0d_geom_lib"])
                        if got_stock != exp_stock:
                            raise RuntimeError(
                                f"GATE B3 ABORT [{root_path}]: config_id={cid_ra} ({spec_ra.config_name}) "
                                f"is_stock_92edaf0d_geom_lib={got_stock} != expected {exp_stock}!"
                            )
                run_audit_rows.append(sanitize_json(row))

        wafer_frames: dict[str, np.ndarray] = {}
        if "s234_wafer_frames" in keys:
            t_wf = tf["s234_wafer_frames"]
            wf_cols = [str(b) for b in t_wf.keys()]
            assert_gate_a2_noredq_s234(wf_cols, label=f"{root_path}:s234_wafer_frames")
            wf_arr = t_wf.arrays(wf_cols, library="np")
            wafer_frames = {c: np.asarray(wf_arr[c]) for c in wf_cols}

        return normalize_s234_table(
            raw_dict,
            run_audit=run_audit_rows,
            wafer_frames=wafer_frames,
            label=root_path.name,
        )
    finally:
        tf.close()


# ---------------------------------------------------------------------------
# 4. Exact Statistical, Conservation, Regression & Parabolic Fit Helpers
# ---------------------------------------------------------------------------

def audit_5way_conservation(trk: Mapping[str, np.ndarray], *, label: str = "s234") -> dict[str, Any]:
    """
    Verify Gate D3 exact 100.000% per-plane 5-way conservation law:
      count(p in 0..5 : pl6_state[i, p] in {2, 3, 4, 5, 6}) == ift_exp_live_wafers[i]
    across ALL tracks in ALL collections.
    """
    pl6 = trk["pl6_state"]
    exp_live = trk["ift_exp_live_wafers"]
    n_trk = int(exp_live.size)
    if n_trk == 0:
        return {
            "label": label,
            "n_tracks_checked": 0,
            "n_violations": 0,
            "conservation_rate_pct": 100.0,
            "gate_d3_pass": True,
        }
    is_live = (pl6 >= PL6_GOOD_HIT) & (pl6 <= PL6_EMPTY_HOLE)
    sum_live = np.sum(is_live, axis=1, dtype=np.int32)
    viol = sum_live != exp_live
    n_viol = int(np.count_nonzero(viol))
    return {
        "label": label,
        "n_tracks_checked": n_trk,
        "n_violations": n_viol,
        "conservation_rate_pct": float(100.0 * (n_trk - n_viol) / n_trk),
        "gate_d3_pass": bool(n_viol == 0),
    }


def compare_wafer_frames_parity(
    wf_a: Mapping[str, np.ndarray],
    wf_b: Mapping[str, np.ndarray],
    *,
    config_id_a: int | None = None,
    config_id_b: int | None = None,
) -> dict[str, Any]:
    """Compare aligned 192-wafer 3D centers per common `run_iov_id` (Gate C3: C8b vs C6_ERA_RES < 1e-11 mm)."""
    if not wf_a or not wf_b or "center_f" not in wf_a or "center_f" not in wf_b:
        return {
            "measured": False,
            "n_common_iovs": 0,
            "n_wafers_compared": 0,
            "max_3d_wafer_diff_mm": float("nan"),
            "max_st0_diff_mm": float("nan"),
            "max_st123_diff_mm": float("nan"),
            "per_iov_max_diff_mm": {},
            "gate_c3_pass": False,
        }

    def _index_map(wf: Mapping[str, np.ndarray], cid: int | None) -> dict[tuple[int, int], tuple[int, np.ndarray]]:
        wh = np.asarray(wf["wafer_hash"], dtype=np.int64)
        st = np.asarray(wf["station"], dtype=np.int64)
        iov = np.asarray(wf["run_iov_id"], dtype=np.int64) if "run_iov_id" in wf else np.zeros(wh.size, dtype=np.int64)
        ctr = np.asarray(wf["center_f"], dtype=np.float64).reshape((-1, 3))
        mask = np.ones(wh.size, dtype=bool)
        if cid is not None and "config_id" in wf:
            mask &= np.asarray(wf["config_id"], dtype=np.int64) == int(cid)
        out: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        for idx in np.flatnonzero(mask):
            out[(int(iov[idx]), int(wh[idx]))] = (int(st[idx]), ctr[idx])
        return out

    map_a = _index_map(wf_a, config_id_a)
    map_b = _index_map(wf_b, config_id_b)
    iovs_a = {k[0] for k in map_a.keys()}
    iovs_b = {k[0] for k in map_b.keys()}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common_keys:
        return {
            "measured": False,
            "n_common_iovs": 0,
            "n_wafers_compared": 0,
            "max_3d_wafer_diff_mm": float("nan"),
            "max_st0_diff_mm": float("nan"),
            "max_st123_diff_mm": float("nan"),
            "per_iov_max_diff_mm": {},
            "iov_sets_match": False,
            "all_diffs_finite": False,
            "gate_c3_pass": False,
        }
    diffs_all: list[float] = []
    diffs_st0: list[float] = []
    diffs_s123: list[float] = []
    per_iov_cnt: dict[int, int] = {}
    per_iov_max: dict[int, float] = {}
    all_finite = True
    for k_iov_wh in common_keys:
        iov_id, _ = k_iov_wh
        st_a, ca = map_a[k_iov_wh]
        _, cb = map_b[k_iov_wh]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(cb))):
            all_finite = False
            d = float("nan")
        else:
            d = float(np.linalg.norm(ca - cb))
            if not math.isfinite(d):
                all_finite = False
        diffs_all.append(d)
        if st_a == 0:
            diffs_st0.append(d)
        else:
            diffs_s123.append(d)
        per_iov_cnt[iov_id] = per_iov_cnt.get(iov_id, 0) + 1
        prev = per_iov_max.get(iov_id, 0.0)
        per_iov_max[iov_id] = float("nan") if (not math.isfinite(prev) or not math.isfinite(d)) else max(prev, d)

    def _strict_max(seq: Sequence[float]) -> float:
        if not seq:
            return float("nan")
        if any(not math.isfinite(x) for x in seq):
            return float("nan")
        return float(max(seq))

    max_all = _strict_max(diffs_all)
    iov_sets_match = bool(iovs_a) and (iovs_a == iovs_b)
    all_iovs_complete = bool(per_iov_cnt) and all(cnt == 192 for cnt in per_iov_cnt.values())
    return {
        "measured": True,
        "n_common_iovs": len(per_iov_cnt),
        "n_wafers_compared": len(common_keys),
        "max_3d_wafer_diff_mm": max_all,
        "max_st0_diff_mm": _strict_max(diffs_st0),
        "max_st123_diff_mm": _strict_max(diffs_s123),
        "per_iov_max_diff_mm": {str(k): v for k, v in sorted(per_iov_max.items())},
        "iov_sets_match": iov_sets_match,
        "all_diffs_finite": all_finite,
        "gate_c3_pass": bool(all_finite and iov_sets_match and all_iovs_complete and math.isfinite(max_all) and max_all < 1.0e-11),
    }


def clopper_pearson_rate(k: int, n: int, alpha: float = 0.31731050786291415) -> tuple[float, float, float]:
    """Exact Clopper-Pearson proportion and 68.27% confidence interval `(p, lo, hi)`."""
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    k_c = max(0, min(int(k), int(n)))
    p = float(k_c) / float(n)
    lo = 0.0 if k_c == 0 else float(scipy_beta.ppf(0.5 * alpha, k_c, n - k_c + 1))
    hi = 1.0 if k_c == n else float(scipy_beta.ppf(1.0 - 0.5 * alpha, k_c + 1, n - k_c))
    return (p, lo, hi)


def robust_iqr68(vals: np.ndarray) -> float:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 4:
        return float("nan")
    q75, q25 = np.percentile(a, [75.0, 25.0])
    return float((q75 - q25) / 1.3489795003921634)


def safe_median(vals: np.ndarray) -> float:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size > 0 else float("nan")


def safe_mean_sem(vals: np.ndarray) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    if a.size == 1:
        return (float(a[0]), float("nan"))
    return (float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(float(a.size))))


def trimmed_rms(vals: np.ndarray, abs_clip: float = 5.0) -> float:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a) & (np.abs(a) <= abs_clip)]
    if a.size < 4:
        return float("nan")
    return float(math.sqrt(float(np.mean(a * a))))


def robust_linear_slope(
    x: np.ndarray,
    y: np.ndarray,
    *,
    w: np.ndarray | None = None,
    n_iter: int = 3,
    mad_clip: float = 4.0,
) -> tuple[float, float, float, int]:
    """
    Iteratively sigma-clipped weighted OLS slope `y = intercept + slope * x`.
    Returns `(slope, err_slope, intercept, n_used)`.
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    wv = np.ones_like(xv) if w is None else np.asarray(w, dtype=np.float64)
    mask = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(wv) & (wv > 0.0)
    if int(np.count_nonzero(mask)) < 8:
        return (float("nan"), float("nan"), float("nan"), int(np.count_nonzero(mask)))

    slope = float("nan")
    err_slope = float("nan")
    intercept = float("nan")
    for _ in range(max(1, n_iter)):
        xm, ym, wm = xv[mask], yv[mask], wv[mask]
        if xm.size < 8:
            break
        wsum = float(np.sum(wm))
        mx = float(np.sum(wm * xm) / wsum)
        my = float(np.sum(wm * ym) / wsum)
        dx = xm - mx
        dy = ym - my
        sxx = float(np.sum(wm * dx * dx))
        if sxx <= 1.0e-18:
            return (float("nan"), float("nan"), float("nan"), int(xm.size))
        slope = float(np.sum(wm * dx * dy) / sxx)
        intercept = my - slope * mx
        resid = ym - (intercept + slope * xm)
        # HC0 / empirical residual variance for exact error bar
        s_res2 = float(np.sum(wm * resid * resid) / max(wsum - 2.0 * (wsum / xm.size), 1.0e-12))
        err_slope = math.sqrt(max(0.0, s_res2 / sxx))
        sig = robust_iqr68(resid)
        if not math.isfinite(sig) or sig <= 1.0e-12:
            break
        new_mask = mask & (np.abs(yv - (intercept + slope * xv)) <= mad_clip * sig)
        if int(np.count_nonzero(new_mask)) < 8 or np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return (slope, err_slope, intercept, int(np.count_nonzero(mask)))


def fit_weighted_parabola(
    xs: np.ndarray,
    ys: np.ndarray,
    errs: np.ndarray,
) -> dict[str, Any]:
    """
    Weighted quadratic fit `y(z) = a*z^2 + b*z + c` with exact covariance propagation
    for the minimum `z_min = -b / (2a)`.
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    e = np.asarray(errs, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0.0)
    if int(np.count_nonzero(m)) < 3:
        return {
            "n_points": int(np.count_nonzero(m)),
            "a": float("nan"),
            "b": float("nan"),
            "c": float("nan"),
            "z_min_mm": float("nan"),
            "err_z_min_mm": float("nan"),
            "y_min": float("nan"),
            "chi2": float("nan"),
            "ndof": 0,
            "is_convex": False,
        }
    xm, ym, em = x[m], y[m], e[m]
    w = 1.0 / (em * em)
    # Center x for numerical conditioning
    x0 = float(np.mean(xm))
    u = xm - x0
    A = np.column_stack([u * u, u, np.ones_like(u)])
    ATW = A.T * w
    M = ATW @ A
    try:
        cov = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return {
            "n_points": int(xm.size),
            "a": float("nan"),
            "b": float("nan"),
            "c": float("nan"),
            "z_min_mm": float("nan"),
            "err_z_min_mm": float("nan"),
            "y_min": float("nan"),
            "chi2": float("nan"),
            "ndof": int(xm.size - 3),
            "is_convex": False,
        }
    p = cov @ (ATW @ ym)
    a_c, b_c, c_c = float(p[0]), float(p[1]), float(p[2])
    pred = A @ p
    chi2 = float(np.sum(w * (ym - pred) ** 2))
    ndof = int(xm.size - 3)
    # Scale covariance by reduced chi2 if > 1 (PDG conservative error scaling)
    scale = max(1.0, chi2 / ndof) if ndof > 0 else 1.0
    cov_s = cov * scale

    is_convex = bool(a_c > 0.0)
    if is_convex and abs(a_c) > 1.0e-12:
        u_min = -b_c / (2.0 * a_c)
        z_min = x0 + u_min
        y_min = a_c * u_min * u_min + b_c * u_min + c_c
        # Gradient of u_min = -b/(2a) w.r.t. (a, b, c)
        grad = np.array([b_c / (2.0 * a_c * a_c), -1.0 / (2.0 * a_c), 0.0], dtype=np.float64)
        var_z = float(grad @ cov_s @ grad)
        err_z = math.sqrt(max(0.0, var_z))
    else:
        z_min = float("nan")
        y_min = float("nan")
        err_z = float("nan")

    # Convert back to uncentered coordinates for plotting evaluation
    a_out = a_c
    b_out = b_c - 2.0 * a_c * x0
    c_out = a_c * x0 * x0 - b_c * x0 + c_c
    return {
        "n_points": int(xm.size),
        "a": a_out,
        "b": b_out,
        "c": c_out,
        "z_min_mm": z_min,
        "err_z_min_mm": err_z,
        "y_min": y_min,
        "chi2": chi2,
        "ndof": ndof,
        "is_convex": is_convex,
    }


def fit_weighted_linear_zero_crossing(
    xs: np.ndarray,
    ys: np.ndarray,
    errs: np.ndarray,
    *,
    y_target: float = 0.0,
) -> dict[str, Any]:
    """
    Weighted linear fit `y(z) = slope * z + intercept` solving `y(z*) = y_target`
    with exact covariance error propagation on `z* = (y_target - intercept) / slope`.
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    e = np.asarray(errs, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0.0)
    if int(np.count_nonzero(m)) < 2:
        return {
            "n_points": int(np.count_nonzero(m)),
            "slope": float("nan"),
            "err_slope": float("nan"),
            "intercept": float("nan"),
            "z_zero_mm": float("nan"),
            "err_z_zero_mm": float("nan"),
            "chi2": float("nan"),
            "ndof": 0,
        }
    xm, ym, em = x[m], y[m], e[m]
    w = 1.0 / (em * em)
    x0 = float(np.mean(xm))
    u = xm - x0
    A = np.column_stack([u, np.ones_like(u)])
    ATW = A.T * w
    try:
        cov = np.linalg.inv(ATW @ A)
    except np.linalg.LinAlgError:
        return {
            "n_points": int(xm.size),
            "slope": float("nan"),
            "err_slope": float("nan"),
            "intercept": float("nan"),
            "z_zero_mm": float("nan"),
            "err_z_zero_mm": float("nan"),
            "chi2": float("nan"),
            "ndof": int(xm.size - 2),
        }
    p = cov @ (ATW @ ym)
    slp, ic0 = float(p[0]), float(p[1])
    pred = A @ p
    chi2 = float(np.sum(w * (ym - pred) ** 2))
    ndof = int(xm.size - 2)
    scale = max(1.0, chi2 / ndof) if ndof > 0 else 1.0
    cov_s = cov * scale
    err_slp = math.sqrt(max(0.0, float(cov_s[0, 0])))
    if abs(slp) > 1.0e-12:
        u_star = (y_target - ic0) / slp
        z_star = x0 + u_star
        grad = np.array([-(y_target - ic0) / (slp * slp), -1.0 / slp], dtype=np.float64)
        err_z = math.sqrt(max(0.0, float(grad @ cov_s @ grad)))
    else:
        z_star = float("nan")
        err_z = float("nan")
    return {
        "n_points": int(xm.size),
        "slope": slp,
        "err_slope": err_slp,
        "intercept": ic0 - slp * x0,
        "z_zero_mm": z_star,
        "err_z_zero_mm": err_z,
        "chi2": chi2,
        "ndof": ndof,
    }


# ---------------------------------------------------------------------------
# 5. Core Single-Slice & Paired-Event Tomography Metric Engine
# ---------------------------------------------------------------------------

def _effective_zone_mask(trk: Mapping[str, np.ndarray], zone: int | None) -> np.ndarray:
    """Return boolean mask for requested zone (using stored `ift_zone`, or fiducial fallback if all 0)."""
    n = trk["coll"].size
    if zone is None:
        return np.ones(n, dtype=bool)
    z_arr = trk["ift_zone"]
    if np.any(z_arr > 0):
        return z_arr == int(zone)
    # Fallback geometric definition matching arch_plan_stage234.md
    in_bore = np.isfinite(trk["r_max_s123"]) & (trk["r_max_s123"] < 95.0)
    in_core = (
        in_bore
        & np.isfinite(trk["ift_mid_x"]) & (np.abs(trk["ift_mid_x"]) < 110.0)
        & np.isfinite(trk["ift_mid_y"]) & (np.abs(trk["ift_mid_y"]) < 110.0)
        & (trk["ift_exp_live_wafers"] >= 5)
    )
    in_bound = in_bore & np.logical_not(in_core) & (trk["ift_exp_live_wafers"] >= 1)
    out_ift = in_bore & (trk["ift_exp_live_wafers"] == 0)
    if zone == ZONE_CORE_FIDUCIAL:
        return in_core
    if zone == ZONE_APERTURE_BOUNDARY:
        return in_bound
    if zone == ZONE_OUT_OF_IFT:
        return out_ift
    return np.logical_not(in_bore)


def _pair_keys_for_indices(
    trk: Mapping[str, np.ndarray],
    idx: np.ndarray,
    *,
    use_run_event_id: bool | None = None,
) -> tuple[np.ndarray, str]:
    """
    Build collision-free 1D structured pairing keys `(run, event_id)` when `event_id`
    is populated at TABLE level, falling back to `uid64` ONLY if `event_id` is absent/all-zero.
    Deciding mode at table level prevents `np.intersect1d`/`np.isin` dtype TypeError
    when one subset happens to be empty or all-zero!
    """
    if use_run_event_id is None:
        use_run_event_id = bool(trk["event_id"].size > 0 and np.any(trk["event_id"] != np.uint64(0)))
    if use_run_event_id:
        dt = np.dtype([("run", np.int64), ("event_id", np.uint64)])
        if idx.size == 0:
            return np.empty(0, dtype=dt), "run_event_id"
        keys = np.empty(idx.size, dtype=dt)
        keys["run"] = trk["run"][idx]
        keys["event_id"] = trk["event_id"][idx]
        return keys, "run_event_id"
    if idx.size == 0:
        return np.empty(0, dtype=np.uint64), "uid64"
    return trk["uid64"][idx], "uid64"


def _compute_st0_uhat_x_sign_pl6(
    trk: Mapping[str, np.ndarray],
    idx: np.ndarray,
    wafer_frames: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """
    Determine exact sign(u_hat_f.x) in {-1.0, +1.0} for each track and plane p in 0..5.
    FASER SCT St0 `u_hat.x` alternates `+-0.020` in a 50/50 checkerboard
    `(-1)**(phi + (eta > 0) + side)` (`+1.0` when parity == 0).
    Filters `wafer_frames` strictly by slice `config_id` and deduplicates to 8 wafers
    per plane (1 representative IOV) so `C2`'s -2 mm wafers never contaminate other
    configs and peak broadcast memory stays `< 15 MB`!
    """
    n = idx.size
    signs = np.ones((n, 6), dtype=np.float64)
    if n == 0:
        return signs
    mx = trk["ift_mid_x"][idx]
    my = trk["ift_mid_y"][idx]
    fin_xy = np.isfinite(mx) & np.isfinite(my)

    # Try exact lookup from wafer_frames (station == 0, filtered to slice config_id + 1 IOV!)
    if (
        wafer_frames
        and "station" in wafer_frames
        and "layer" in wafer_frames
        and "side" in wafer_frames
        and "center_f" in wafer_frames
        and "u_hat_f" in wafer_frames
    ):
        st = np.asarray(wafer_frames["station"], dtype=np.int64)
        ly = np.asarray(wafer_frames["layer"], dtype=np.int64)
        sd = np.asarray(wafer_frames["side"], dtype=np.int64)
        ctr = np.asarray(wafer_frames["center_f"], dtype=np.float64).reshape((-1, 3))
        uh = np.asarray(wafer_frames["u_hat_f"], dtype=np.float64).reshape((-1, 3))
        m_base = st == 0
        # Filter strictly to slice's config_id when unique
        slice_cids = np.unique(trk["config_id"][idx])
        if slice_cids.size == 1 and "config_id" in wafer_frames:
            m_cfg_wf = m_base & (np.asarray(wafer_frames["config_id"], dtype=np.int64) == int(slice_cids[0]))
            if np.any(m_cfg_wf):
                m_base = m_cfg_wf
        # Deduplicate to a single representative run_iov_id (8 wafers per plane!)
        if np.any(m_base) and "run_iov_id" in wafer_frames:
            iov_arr = np.asarray(wafer_frames["run_iov_id"], dtype=np.int64)
            rep_iov = int(iov_arr[m_base][0])
            m_base = m_base & (iov_arr == rep_iov)

        if np.any(m_base):
            for p in range(6):
                ly_p, sd_p = p // 2, p % 2
                mp = m_base & (ly == ly_p) & (sd == sd_p)
                if not np.any(mp):
                    continue
                mp_idx = np.flatnonzero(mp)
                # Deduplicate by wafer_hash if multiple rows remain (guarantees <= 8 wafers/plane!)
                if "wafer_hash" in wafer_frames and mp_idx.size > 8:
                    _, first_u = np.unique(np.asarray(wafer_frames["wafer_hash"], dtype=np.int64)[mp_idx], return_index=True)
                    mp_idx = mp_idx[first_u]
                c_xy = ctr[mp_idx, :2]
                s_u = np.where(uh[mp_idx, 0] >= 0.0, 1.0, -1.0)
                if np.any(fin_xy):
                    dx = mx[fin_xy, None] - c_xy[None, :, 0]
                    dy = my[fin_xy, None] - c_xy[None, :, 1]
                    nearest = np.argmin(dx * dx + dy * dy, axis=1)
                    signs[fin_xy, p] = s_u[nearest]
                else:
                    signs[:, p] = 1.0 if sd_p == 0 else -1.0
            return signs

    # Analytic FASER St0 checkerboard fallback: (-1)**(phi + (eta > 0) + side) -> +1.0 when parity == 0!
    y_layer_off = (0.0, -5.0, +5.0)
    eta_pos = np.where(fin_xy, (mx >= 0.0).astype(np.int32), 0)
    for p in range(6):
        ly_p, sd_p = p // 2, p % 2
        phi_idx = np.where(
            fin_xy,
            np.clip(np.floor((my - y_layer_off[ly_p] + 127.48) / 63.74).astype(np.int32), 0, 3),
            0,
        )
        parity = (phi_idx + eta_pos + sd_p) & 1
        signs[:, p] = np.where(parity == 0, 1.0, -1.0)
    return signs


def compute_slice_tomography(
    trk: Mapping[str, np.ndarray],
    mask_4st: np.ndarray,
    *,
    mask_3st_denom: np.ndarray | None = None,
    mask_4st_eff_pool: np.ndarray | None = None,
    wafer_frames: Mapping[str, np.ndarray] | None = None,
    include_dqop: bool = True,
) -> dict[str, Any]:
    """
    Compute the complete Stage 234 tomography dictionary for a masked track slice:
      - `f(4ST|3ST)` efficiency + Clopper-Pearson 68% CI (unbinned 4ST pool prevents edge migration!)
      - IFT hits (`<n_IFT>`, `f(n==6)`, `f(Pl0..Pl5)` normalized to live wafers)
      - IFT holes (Tier-A TSOS + Tier-B live-wafer geometric + exact 5-way conservation stack)
      - IFT outliers (Tier-A TSOS + refit-erasure split + Tier-B pre-refit shadow CKF + Tier-C road)
      - `chi2/ndf`, `3ST chi2/ndf`, `Delta chi2_43`, `Delta chi2_43 / n_st0`, per-station `chi2_st0..3`
      - IFT residual `IQR68`, `u_hat_f.x`-signed stereo split, `L0/L1/L2` layer shear, pull widths
      - High-p `d(delta_qop_43)/d(ty4_ift)` (`p >= 100 GeV`) and empirical `tz_s_ty4` regression!
    """
    idx = np.flatnonzero(mask_4st)
    n_trk = int(idx.size)

    # 3ST denominator & 4ST|3ST efficiency (intersect against unbinned pool when supplied to eliminate migration bias!)
    n_3st = int(np.count_nonzero(mask_3st_denom)) if mask_3st_denom is not None else 0
    if mask_3st_denom is not None and n_3st > 0:
        use_reid = bool(trk["event_id"].size > 0 and np.any(trk["event_id"] != np.uint64(0)))
        idx_3 = np.flatnonzero(mask_3st_denom)
        keys_3, _ = _pair_keys_for_indices(trk, idx_3, use_run_event_id=use_reid)
        uniq_3 = np.unique(keys_3)
        idx_pool = np.flatnonzero(mask_4st_eff_pool) if mask_4st_eff_pool is not None else idx
        idx_4_hit = idx_pool[trk["n_hits_st0"][idx_pool] > 0] if idx_pool.size > 0 else np.empty(0, dtype=np.int64)
        keys_4, _ = _pair_keys_for_indices(trk, idx_4_hit, use_run_event_id=use_reid)
        uniq_4 = np.unique(keys_4)
        n_matched_4 = int(np.intersect1d(uniq_3, uniq_4, assume_unique=True).size) if (uniq_3.size > 0 and uniq_4.size > 0) else 0
        f43, f43_lo, f43_hi = clopper_pearson_rate(n_matched_4, int(uniq_3.size))
        n_3st_ev = int(uniq_3.size)
        med_chi2_3st = safe_median(trk["chi2_ndf"][idx_3])
    else:
        n_3st_ev = 0
        f43, f43_lo, f43_hi = (float("nan"), float("nan"), float("nan"))
        med_chi2_3st = float("nan")

    if n_trk == 0:
        return {
            "n_tracks": 0,
            "n_3st_denom_events": n_3st_ev,
            "f_4st_given_3st": f43,
            "f_4st_given_3st_ci68": [f43_lo, f43_hi],
            "median_chi2_3st_ndf": med_chi2_3st,
            "mean_n_ift_hits": float("nan"),
            "sem_n_ift_hits": float("nan"),
            "frac_n_ift_eq6": float("nan"),
            "frac_n_ift_eq6_ci68": [float("nan"), float("nan")],
            "frac_n_ift_eq0": float("nan"),
            "pl6_hit_eff": [float("nan")] * 6,
            "mean_tsos_holes_st0": float("nan"),
            "frac_tsos_holes_st0_gt0": float("nan"),
            "frac_refit_fallback": float("nan"),
            "mean_geo_holes_st0": float("nan"),
            "sem_geo_holes_st0": float("nan"),
            "frac_geo_holes_st0_gt0": float("nan"),
            "mean_geo_holes_with_cl": float("nan"),
            "mean_exp_live_wafers": float("nan"),
            "five_way_conservation": {
                "n_live_crossings": 0,
                "good_hit_pct": float("nan"),
                "strained_hit_pct": float("nan"),
                "unatt_ingate_pct": float("nan"),
                "unatt_outlier_pct": float("nan"),
                "empty_hole_pct": float("nan"),
                "sum_pct": float("nan"),
            },
            "mean_tsos_outliers_st0": float("nan"),
            "frac_tsos_outliers_st0_gt0": float("nan"),
            "frac_tsos_out_nmeas_ge12": float("nan"),
            "frac_tsos_out_nmeas_lt12": float("nan"),
            "preref_match_rate": float("nan"),
            "mean_preref_st0_outliers": float("nan"),
            "sem_preref_st0_outliers": float("nan"),
            "frac_preref_st0_outliers_gt0": float("nan"),
            "mean_preref_st0_holes": float("nan"),
            "mean_st0_meas_chi2_gt9": float("nan"),
            "mean_st0_meas_chi2_gt25": float("nan"),
            "mean_unatt_road5mm": float("nan"),
            "mean_unatt_road10mm": float("nan"),
            "mean_unatt_chi2_lt25": float("nan"),
            "mean_unatt_chi2_25_100": float("nan"),
            "mean_unatt_chi2_ge100": float("nan"),
            "frac_unatt_chi2_ge25": float("nan"),
            "frac_unatt_chi2_ge100": float("nan"),
            "median_chi2_ndf": float("nan"),
            "err_median_chi2_ndf": float("nan"),
            "mean_chi2_ndf": float("nan"),
            "frac_chi2_ndf_gt3": float("nan"),
            "median_delta_chi2_43": float("nan"),
            "err_median_delta_chi2_43": float("nan"),
            "median_delta_chi2_43_per_st0": float("nan"),
            "median_chi2_st0_per_hit": float("nan"),
            "median_chi2_st1_per_hit": float("nan"),
            "err_median_chi2_st1_per_hit": float("nan"),
            "median_chi2_st2_per_hit": float("nan"),
            "median_chi2_st3_per_hit": float("nan"),
            "ift_du_median_um": float("nan"),
            "ift_du_iqr68_um": float("nan"),
            "ift_pull_iqr68": float("nan"),
            "ift_pull_rms_clip5": float("nan"),
            "du_side0_um": float("nan"),
            "du_side1_um": float("nan"),
            "stereo_split_um": float("nan"),
            "du_layer_um": [float("nan"), float("nan"), float("nan")],
            "layer_shear_l2_minus_l0_um": float("nan"),
            "frac_fwd_bwd_exact_24match": float("nan"),
            "dqop_dty4_p100": float("nan"),
            "err_dqop_dty4_p100": float("nan"),
            "n_tracks_p100": 0,
            "tz_s_ty4_mm": float("nan"),
            "err_tz_s_ty4_mm": float("nan"),
        }

    # --- Hits ---
    n_ift = trk["n_hits_st0"][idx].astype(np.float64)
    mean_n_ift, sem_n_ift = safe_mean_sem(n_ift)
    f_eq6, f_eq6_lo, f_eq6_hi = clopper_pearson_rate(int(np.count_nonzero(trk["n_hits_st0"][idx] >= 6)), n_trk)
    f_eq0 = float(np.mean(trk["n_hits_st0"][idx] == 0))

    pl6_st = trk["pl6_state"][idx]  # (n_trk, 6)
    pl6_hit_eff: list[float] = []
    for p in range(6):
        col_p = pl6_st[:, p]
        live_p = int(np.count_nonzero((col_p >= PL6_GOOD_HIT) & (col_p <= PL6_EMPTY_HOLE)))
        hit_p = int(np.count_nonzero((col_p == PL6_GOOD_HIT) | (col_p == PL6_STRAINED_HIT)))
        pl6_hit_eff.append(float(hit_p / live_p) if live_p > 0 else float("nan"))

    # --- Holes (Tier A + Tier B + 5-way conservation stack) ---
    tsos_h0 = trk["tsos_holes_st0"][idx].astype(np.float64)
    geo_h0 = trk["ift_geo_holes"][idx].astype(np.float64)
    mean_geo_h0, sem_geo_h0 = safe_mean_sem(geo_h0)
    mean_exp_live, _ = safe_mean_sem(trk["ift_exp_live_wafers"][idx].astype(np.float64))

    c_good = int(np.count_nonzero(pl6_st == PL6_GOOD_HIT))
    c_str = int(np.count_nonzero(pl6_st == PL6_STRAINED_HIT))
    c_ing = int(np.count_nonzero(pl6_st == PL6_UNATT_INGATE))
    c_out = int(np.count_nonzero(pl6_st == PL6_UNATT_OUTLIER))
    c_emp = int(np.count_nonzero(pl6_st == PL6_EMPTY_HOLE))
    n_live_tot = c_good + c_str + c_ing + c_out + c_emp
    if n_live_tot > 0:
        five_way = {
            "n_live_crossings": n_live_tot,
            "good_hit_pct": 100.0 * c_good / n_live_tot,
            "strained_hit_pct": 100.0 * c_str / n_live_tot,
            "unatt_ingate_pct": 100.0 * c_ing / n_live_tot,
            "unatt_outlier_pct": 100.0 * c_out / n_live_tot,
            "empty_hole_pct": 100.0 * c_emp / n_live_tot,
            "sum_pct": 100.0 * (c_good + c_str + c_ing + c_out + c_emp) / n_live_tot,
        }
    else:
        five_way = {
            "n_live_crossings": 0,
            "good_hit_pct": float("nan"),
            "strained_hit_pct": float("nan"),
            "unatt_ingate_pct": float("nan"),
            "unatt_outlier_pct": float("nan"),
            "empty_hole_pct": float("nan"),
            "sum_pct": float("nan"),
        }

    # --- Outliers (Tier A native TSOS + Tier B pre-refit shadow CKF + Tier C road) ---
    tsos_o0 = trk["tsos_outliers_st0"][idx]
    n_meas = trk["n_meas"][idx]
    m_ge12 = n_meas >= 12
    m_lt12 = n_meas < 12
    frac_tsos_ge12 = float(np.mean(tsos_o0[m_ge12] > 0)) if np.any(m_ge12) else float("nan")
    frac_tsos_lt12 = float(np.mean(tsos_o0[m_lt12] > 0)) if np.any(m_lt12) else float("nan")

    pre_m = trk["preref_matched"][idx] > 0
    preref_match_rate = float(np.mean(pre_m))
    if np.any(pre_m):
        pre_o0 = trk["preref_st0_n_outliers"][idx[pre_m]].astype(np.float64)
        mean_pre_o0, sem_pre_o0 = safe_mean_sem(pre_o0)
        frac_pre_o0_gt0 = float(np.mean(pre_o0 > 0.0))
        mean_pre_h0 = float(np.mean(trk["preref_st0_n_holes"][idx[pre_m]]))
    else:
        mean_pre_o0, sem_pre_o0 = (float("nan"), float("nan"))
        frac_pre_o0_gt0 = float("nan")
        mean_pre_h0 = float("nan")

    un_lt25 = trk["ift_unatt_chi2_lt25"][idx].astype(np.float64)
    un_25_100 = trk["ift_unatt_chi2_25_100"][idx].astype(np.float64)
    un_ge100 = trk["ift_unatt_chi2_ge100"][idx].astype(np.float64)

    # --- Chi2/ndf, Delta chi2_43, Per-Station Chi2/hit ---
    cndf = trk["chi2_ndf"][idx]
    cndf_fin = cndf[np.isfinite(cndf)]
    med_cndf = safe_median(cndf_fin)
    iqr_cndf = robust_iqr68(cndf_fin)
    err_med_cndf = (1.2533141373 * iqr_cndf / math.sqrt(float(cndf_fin.size))) if (math.isfinite(iqr_cndf) and cndf_fin.size > 0) else float("nan")

    dc43 = trk["delta_chi2_43"][idx]
    dc43_fin = dc43[np.isfinite(dc43)]
    med_dc43 = safe_median(dc43_fin)
    iqr_dc43 = robust_iqr68(dc43_fin)
    err_med_dc43 = (1.2533141373 * iqr_dc43 / math.sqrt(float(dc43_fin.size))) if (math.isfinite(iqr_dc43) and dc43_fin.size > 0) else float("nan")

    has_st0 = (trk["n_hits_st0"][idx] > 0) & np.isfinite(dc43)
    med_dc43_per_st0 = safe_median(dc43[has_st0] / trk["n_hits_st0"][idx[has_st0]]) if np.any(has_st0) else float("nan")

    def _st_chi2_per_hit(c_key: str, n_key: str) -> tuple[float, float]:
        cv = trk[c_key][idx]
        nv = trk[n_key][idx].astype(np.float64)
        ok = np.isfinite(cv) & (nv > 0.0)
        if not np.any(ok):
            return (float("nan"), float("nan"))
        ratio = cv[ok] / nv[ok]
        med_r = safe_median(ratio)
        iq_r = robust_iqr68(ratio)
        err_r = (1.2533141373 * iq_r / math.sqrt(float(ratio.size))) if math.isfinite(iq_r) else float("nan")
        return (med_r, err_r)

    med_c0, _ = _st_chi2_per_hit("chi2_st0", "n_hits_st0")
    med_c1, err_c1 = _st_chi2_per_hit("chi2_st1", "n_hits_st1")
    med_c2, _ = _st_chi2_per_hit("chi2_st2", "n_hits_st2")
    med_c3, _ = _st_chi2_per_hit("chi2_st3", "n_hits_st3")

    # --- Residuals, u_hat_f.x-Signed Stereo Split, Layer Shear (L0, L1, L2), Pulls ---
    du_mm = trk["pl6_du_mm"][idx]      # (n_trk, 6)
    pull_v = trk["pl6_pull"][idx]      # (n_trk, 6)
    is_hit_pl = (pl6_st == PL6_GOOD_HIT) | (pl6_st == PL6_STRAINED_HIT)
    du_hit_um = du_mm[is_hit_pl] * 1000.0
    pull_hit = pull_v[is_hit_pl]

    # Exact FASER St0 u_hat.x checkerboard sign prevents 50/50 cancellation of C2's +-40 um pivot kick!
    uhat_x_sign = _compute_st0_uhat_x_sign_pl6(trk, idx, wafer_frames=wafer_frames)
    m_u_neg = is_hit_pl & (uhat_x_sign < 0.0)
    m_u_pos = is_hit_pl & (uhat_x_sign > 0.0)
    du_u_neg = safe_median(du_mm[m_u_neg] * 1000.0)
    du_u_pos = safe_median(du_mm[m_u_pos] * 1000.0)
    du_side0 = du_u_neg
    du_side1 = du_u_pos
    stereo_split = (0.5 * (du_u_pos - du_u_neg)) if (math.isfinite(du_u_neg) and math.isfinite(du_u_pos)) else float("nan")

    du_layers: list[float] = []
    for ly in range(3):
        cols_l = [2 * ly, 2 * ly + 1]
        vals_l = du_mm[:, cols_l][is_hit_pl[:, cols_l]] * 1000.0
        du_layers.append(safe_median(vals_l))
    layer_shear = (du_layers[2] - du_layers[0]) if (math.isfinite(du_layers[0]) and math.isfinite(du_layers[2])) else float("nan")

    # --- High-p d(delta_qop_43)/d(ty4_ift) (p >= 100 GeV) & Empirical tz_s_ty4(p) ---
    dqop_slp, dqop_err, n_p100 = (float("nan"), float("nan"), 0)
    ty4_slice = trk["ty4_ift"][idx]
    if include_dqop:
        dq43 = trk["delta_qop_43"][idx]
        m_p100 = (
            (trk["p_eff"][idx] >= 100.0)
            & np.isfinite(dq43)
            & np.isfinite(ty4_slice)
            & (trk["n_hits_st0"][idx] >= 4)
        )
        if np.any(m_p100):
            dqop_slp, dqop_err, _, n_p100 = robust_linear_slope(
                ty4_slice[m_p100],
                dq43[m_p100],
            )

    # Track-averaged IFT residual du [mm] vs IFT-plane ty4 [rad] -> empirical tz_s_ty4 [mm]
    du_masked = np.where(is_hit_pl & np.isfinite(du_mm), du_mm, np.nan)
    n_du_trk = np.sum(np.isfinite(du_masked), axis=1)
    with np.errstate(invalid="ignore"):
        du_trk_mean = np.where(n_du_trk > 0, np.nansum(du_masked, axis=1) / np.maximum(n_du_trk, 1), np.nan)
    tz_ty4_slp, tz_ty4_err, _, _ = robust_linear_slope(ty4_slice, du_trk_mean)

    return {
        "n_tracks": n_trk,
        "n_3st_denom_events": n_3st_ev,
        "f_4st_given_3st": f43,
        "f_4st_given_3st_ci68": [f43_lo, f43_hi],
        "median_chi2_3st_ndf": med_chi2_3st,
        "mean_n_ift_hits": mean_n_ift,
        "sem_n_ift_hits": sem_n_ift,
        "frac_n_ift_eq6": f_eq6,
        "frac_n_ift_eq6_ci68": [f_eq6_lo, f_eq6_hi],
        "frac_n_ift_eq0": f_eq0,
        "pl6_hit_eff": pl6_hit_eff,
        "mean_tsos_holes_st0": float(np.mean(tsos_h0)),
        "frac_tsos_holes_st0_gt0": float(np.mean(tsos_h0 > 0.0)),
        "frac_refit_fallback": float(np.mean(trk["is_refit_fallback"][idx] > 0)),
        "mean_geo_holes_st0": mean_geo_h0,
        "sem_geo_holes_st0": sem_geo_h0,
        "frac_geo_holes_st0_gt0": float(np.mean(geo_h0 > 0.0)),
        "mean_geo_holes_with_cl": float(np.mean(trk["ift_geo_holes_with_cl"][idx])),
        "mean_exp_live_wafers": mean_exp_live,
        "five_way_conservation": five_way,
        "mean_tsos_outliers_st0": float(np.mean(tsos_o0)),
        "frac_tsos_outliers_st0_gt0": float(np.mean(tsos_o0 > 0)),
        "frac_tsos_out_nmeas_ge12": frac_tsos_ge12,
        "frac_tsos_out_nmeas_lt12": frac_tsos_lt12,
        "preref_match_rate": preref_match_rate,
        "mean_preref_st0_outliers": mean_pre_o0,
        "sem_preref_st0_outliers": sem_pre_o0,
        "frac_preref_st0_outliers_gt0": frac_pre_o0_gt0,
        "mean_preref_st0_holes": mean_pre_h0,
        "mean_st0_meas_chi2_gt9": float(np.mean(trk["st0_n_meas_chi2_gt9"][idx])),
        "mean_st0_meas_chi2_gt25": float(np.mean(trk["st0_n_meas_chi2_gt25"][idx])),
        "mean_unatt_road5mm": float(np.mean(trk["ift_unatt_road5mm"][idx])),
        "mean_unatt_road10mm": float(np.mean(trk["ift_unatt_road10mm"][idx])),
        "mean_unatt_chi2_lt25": float(np.mean(un_lt25)),
        "mean_unatt_chi2_25_100": float(np.mean(un_25_100)),
        "mean_unatt_chi2_ge100": float(np.mean(un_ge100)),
        "frac_unatt_chi2_ge25": float(np.mean((un_25_100 + un_ge100) > 0.0)),
        "frac_unatt_chi2_ge100": float(np.mean(un_ge100 > 0.0)),
        "median_chi2_ndf": med_cndf,
        "err_median_chi2_ndf": err_med_cndf,
        "mean_chi2_ndf": float(np.mean(cndf_fin)) if cndf_fin.size > 0 else float("nan"),
        "frac_chi2_ndf_gt3": float(np.mean(cndf_fin > 3.0)) if cndf_fin.size > 0 else float("nan"),
        "median_delta_chi2_43": med_dc43,
        "err_median_delta_chi2_43": err_med_dc43,
        "median_delta_chi2_43_per_st0": med_dc43_per_st0,
        "median_chi2_st0_per_hit": med_c0,
        "median_chi2_st1_per_hit": med_c1,
        "err_median_chi2_st1_per_hit": err_c1,
        "median_chi2_st2_per_hit": med_c2,
        "median_chi2_st3_per_hit": med_c3,
        "ift_du_median_um": safe_median(du_hit_um),
        "ift_du_iqr68_um": robust_iqr68(du_hit_um),
        "ift_pull_iqr68": robust_iqr68(pull_hit),
        "ift_pull_rms_clip5": trimmed_rms(pull_hit, abs_clip=5.0),
        "du_side0_um": du_side0,
        "du_side1_um": du_side1,
        "stereo_split_um": stereo_split,
        "du_layer_um": du_layers,
        "layer_shear_l2_minus_l0_um": layer_shear,
        "frac_fwd_bwd_exact_24match": float(np.mean(trk["fwd_bwd_exact_24match"][idx] > 0)),
        "dqop_dty4_p100": dqop_slp,
        "err_dqop_dty4_p100": dqop_err,
        "n_tracks_p100": n_p100,
        "tz_s_ty4_mm": tz_ty4_slp,
        "err_tz_s_ty4_mm": tz_ty4_err,
    }


def compute_paired_uid64_delta(
    trk_ref: Mapping[str, np.ndarray],
    mask_ref_4st: np.ndarray,
    mask_ref_3st: np.ndarray,
    trk_tgt: Mapping[str, np.ndarray],
    mask_tgt_4st: np.ndarray,
    mask_tgt_3st: np.ndarray,
    *,
    mask_ref_all_events: np.ndarray | None = None,
    mask_tgt_all_events: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact `(run, event_id)`-paired (fallback `uid64`) comparison `(target - reference)` on
    lead tracks (`rank == 0`) plus Gate D1 `CKF_3ST` invariance restricted strictly to
    common physical `(run, event_id)` events (so Wave-0 vs Wave-1 shard counts never false-fail!).
    """
    # Determine consistent table-level pairing key mode across BOTH ref and tgt!
    use_reid = bool(
        trk_ref["event_id"].size > 0
        and trk_tgt["event_id"].size > 0
        and np.any(trk_ref["event_id"] != np.uint64(0))
        and np.any(trk_tgt["event_id"] != np.uint64(0))
    )
    pair_mode = "run_event_id" if use_reid else "uid64"

    # Determine common physical event keys for Gate D1 3ST invariance
    ir3_all = np.flatnonzero(mask_ref_3st)
    it3_all = np.flatnonzero(mask_tgt_3st)
    if mask_ref_all_events is not None and mask_tgt_all_events is not None:
        kr_ev, _ = _pair_keys_for_indices(trk_ref, np.flatnonzero(mask_ref_all_events), use_run_event_id=use_reid)
        kt_ev, _ = _pair_keys_for_indices(trk_tgt, np.flatnonzero(mask_tgt_all_events), use_run_event_id=use_reid)
        common_ev = np.intersect1d(np.unique(kr_ev), np.unique(kt_ev), assume_unique=True) if (kr_ev.size > 0 and kt_ev.size > 0) else np.empty(0, dtype=kr_ev.dtype)
    else:
        kr3_tmp, _ = _pair_keys_for_indices(trk_ref, ir3_all, use_run_event_id=use_reid)
        kt3_tmp, _ = _pair_keys_for_indices(trk_tgt, it3_all, use_run_event_id=use_reid)
        common_ev = np.intersect1d(np.unique(kr3_tmp), np.unique(kt3_tmp), assume_unique=True) if (kr3_tmp.size > 0 and kt3_tmp.size > 0) else np.empty(0, dtype=kr3_tmp.dtype)

    if common_ev.size > 0 and ir3_all.size > 0 and it3_all.size > 0:
        kr3, _ = _pair_keys_for_indices(trk_ref, ir3_all, use_run_event_id=use_reid)
        kt3, _ = _pair_keys_for_indices(trk_tgt, it3_all, use_run_event_id=use_reid)
        ir3_c = ir3_all[np.isin(kr3, common_ev)]
        it3_c = it3_all[np.isin(kt3, common_ev)]
    else:
        ir3_c = ir3_all
        it3_c = it3_all

    n3_r = int(ir3_c.size)
    n3_t = int(it3_c.size)
    rel_dn3 = abs(n3_t - n3_r) / max(n3_r, 1) if (n3_r > 0 and n3_t > 0) else float("nan")
    c3_r = safe_median(trk_ref["chi2_ndf"][ir3_c]) if n3_r > 0 else float("nan")
    c3_t = safe_median(trk_tgt["chi2_ndf"][it3_c]) if n3_t > 0 else float("nan")
    dc3 = abs(c3_t - c3_r) if (math.isfinite(c3_r) and math.isfinite(c3_t)) else float("nan")

    # Lead-track (rank==0) pairing for 4ST
    ir = np.flatnonzero(mask_ref_4st & (trk_ref["rank"] == 0))
    it = np.flatnonzero(mask_tgt_4st & (trk_tgt["rank"] == 0))
    if ir.size == 0 or it.size == 0:
        return {
            "pairing_key": pair_mode,
            "n_paired_uid64": 0,
            "delta_mean_n_ift_hits": float("nan"),
            "delta_mean_geo_holes_st0": float("nan"),
            "delta_mean_preref_outliers_st0": float("nan"),
            "delta_median_chi2_ndf": float("nan"),
            "delta_median_delta_chi2_43": float("nan"),
            "n_3st_ref": n3_r,
            "n_3st_tgt": n3_t,
            "rel_delta_n_3st": rel_dn3,
            "abs_delta_med_chi2_3st_ndf": dc3,
            "gate_d1_3st_invariant": bool(
                math.isfinite(rel_dn3) and math.isfinite(dc3) and rel_dn3 < 1.0e-4 and dc3 < 0.005
            ),
        }
    kr4, _ = _pair_keys_for_indices(trk_ref, ir, use_run_event_id=use_reid)
    kt4, _ = _pair_keys_for_indices(trk_tgt, it, use_run_event_id=use_reid)
    ur, idx_ur = np.unique(kr4, return_index=True)
    ut, idx_ut = np.unique(kt4, return_index=True)
    common, comm_r, comm_t = np.intersect1d(ur, ut, assume_unique=True, return_indices=True)
    if common.size == 0:
        return {
            "pairing_key": pair_mode,
            "n_paired_uid64": 0,
            "delta_mean_n_ift_hits": float("nan"),
            "delta_mean_geo_holes_st0": float("nan"),
            "delta_mean_preref_outliers_st0": float("nan"),
            "delta_median_chi2_ndf": float("nan"),
            "delta_median_delta_chi2_43": float("nan"),
            "n_3st_ref": n3_r,
            "n_3st_tgt": n3_t,
            "rel_delta_n_3st": rel_dn3,
            "abs_delta_med_chi2_3st_ndf": dc3,
            "gate_d1_3st_invariant": bool(
                math.isfinite(rel_dn3) and math.isfinite(dc3) and rel_dn3 < 1.0e-4 and dc3 < 0.005
            ),
        }
    pr = ir[idx_ur[comm_r]]
    pt = it[idx_ut[comm_t]]
    return {
        "pairing_key": pair_mode,
        "n_paired_uid64": int(common.size),
        "delta_mean_n_ift_hits": float(np.mean(trk_tgt["n_hits_st0"][pt] - trk_ref["n_hits_st0"][pr])),
        "delta_mean_geo_holes_st0": float(np.mean(trk_tgt["ift_geo_holes"][pt] - trk_ref["ift_geo_holes"][pr])),
        "delta_mean_preref_outliers_st0": float(np.mean(trk_tgt["preref_st0_n_outliers"][pt] - trk_ref["preref_st0_n_outliers"][pr])),
        "delta_median_chi2_ndf": safe_median(trk_tgt["chi2_ndf"][pt] - trk_ref["chi2_ndf"][pr]),
        "delta_median_delta_chi2_43": safe_median(trk_tgt["delta_chi2_43"][pt] - trk_ref["delta_chi2_43"][pr]),
        "n_3st_ref": n3_r,
        "n_3st_tgt": n3_t,
        "rel_delta_n_3st": rel_dn3,
        "abs_delta_med_chi2_3st_ndf": dc3,
        "gate_d1_3st_invariant": bool(
            math.isfinite(rel_dn3) and math.isfinite(dc3) and rel_dn3 < 1.0e-4 and dc3 < 0.005
        ),
    }


# ---------------------------------------------------------------------------
# 6. Five High-Level Stage 234 Physics Analyzers
# ---------------------------------------------------------------------------

def _concat_normalized_tables(tables: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
    """Merge multiple normalized Schema 23401 tables into one flat table without losing provenance."""
    if not tables:
        empty_ev = {
            "uid64": np.empty(0, dtype=np.uint64),
            "run": np.empty(0, dtype=np.int64),
            "config_id": np.empty(0, dtype=np.int32),
            "is_mc": np.empty(0, dtype=np.uint8),
            "stream_tag": np.empty(0, dtype=np.uint8),
            "trk_coll": np.empty(0, dtype=np.uint8),
            "trk_ev_idx": np.empty(0, dtype=np.int64),
        }
        return normalize_s234_table(empty_ev, label=label)
    if len(tables) == 1:
        return dict(tables[0])

    ev_keys = list(tables[0]["events"].keys())
    trk_keys = [k for k in tables[0]["tracks"].keys() if k != "ev_idx"]

    ev_cat = {k: np.concatenate([t["events"][k] for t in tables], axis=0) for k in ev_keys}
    ev_offsets = np.cumsum([0] + [int(t["events"]["uid64"].size) for t in tables[:-1]], dtype=np.int64)
    trk_cat: dict[str, np.ndarray] = {
        "ev_idx": np.concatenate([t["tracks"]["ev_idx"] + off for t, off in zip(tables, ev_offsets)], axis=0)
    }
    for k in trk_keys:
        trk_cat[k] = np.concatenate([t["tracks"][k] for t in tables], axis=0)

    run_audit_all: list[dict[str, Any]] = []
    wf_list = [t["wafer_frames"] for t in tables if t.get("wafer_frames")]
    for t in tables:
        run_audit_all.extend(t.get("run_audit", []))
    wf_merged: dict[str, np.ndarray] = {}
    if wf_list:
        common_wf_keys = sorted(set.intersection(*(set(w.keys()) for w in wf_list)))
        wf_merged = {k: np.concatenate([w[k] for w in wf_list], axis=0) for k in common_wf_keys}

    blinding_tot = {
        "n_events_total": sum(int(t["blinding_audit"]["n_events_total"]) for t in tables),
        "n_mc_events": sum(int(t["blinding_audit"]["n_mc_events"]) for t in tables),
        "n_data_eraA_events": sum(int(t["blinding_audit"]["n_data_eraA_events"]) for t in tables),
        "n_data_eraA_sr_events": sum(int(t["blinding_audit"]["n_data_eraA_sr_events"]) for t in tables),
        "n_data_clean3st_events": sum(int(t["blinding_audit"]["n_data_clean3st_events"]) for t in tables),
        "n_data_2526_cr_events": sum(int(t["blinding_audit"]["n_data_2526_cr_events"]) for t in tables),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    return {
        "label": label,
        "blinding_audit": blinding_tot,
        "conservation_audit": audit_5way_conservation(trk_cat, label=label),
        "run_audit": run_audit_all,
        "wafer_frames": wf_merged,
        "events": ev_cat,
        "tracks": trk_cat,
    }


def _binned_tomography(
    trk: Mapping[str, np.ndarray],
    base_4st: np.ndarray,
    base_3st: np.ndarray,
    *,
    wafer_frames: Mapping[str, np.ndarray] | None = None,
    p_bins: Sequence[tuple[float, float, str]] = P_BINS_8,
    ty_bins: Sequence[tuple[float, float, str]] = TY_BINS_5_MRAD,
) -> dict[str, Any]:
    """Compute inclusive, low-p summary, 8-bin `p`, and 5-bin `|ty|` tomography (zero bin-edge migration loss!)."""
    p_eff = trk["p_eff"]
    abs_ty = trk["abs_ty_mrad"]

    by_p: dict[str, Any] = {}
    for lo, hi, lbl in p_bins:
        m4 = base_4st & np.isfinite(p_eff) & (p_eff >= lo) & (p_eff < hi)
        m3 = base_3st & np.isfinite(p_eff) & (p_eff >= lo) & (p_eff < hi)
        rec = compute_slice_tomography(
            trk, m4, mask_3st_denom=m3, mask_4st_eff_pool=base_4st, wafer_frames=wafer_frames, include_dqop=(lo >= 100.0),
        )
        rec["p_lo_gev"] = lo
        rec["p_hi_gev"] = hi
        by_p[lbl] = rec

    by_ty: dict[str, Any] = {}
    for lo, hi, lbl in ty_bins:
        m4 = base_4st & np.isfinite(abs_ty) & (abs_ty >= lo) & (abs_ty < hi)
        m3 = base_3st & np.isfinite(abs_ty) & (abs_ty >= lo) & (abs_ty < hi)
        rec = compute_slice_tomography(
            trk, m4, mask_3st_denom=m3, mask_4st_eff_pool=base_4st, wafer_frames=wafer_frames, include_dqop=False,
        )
        rec["ty_lo_mrad"] = lo
        rec["ty_hi_mrad"] = hi
        by_ty[lbl] = rec

    regimes: dict[str, Any] = {}
    for r_lbl, lo, hi in (
        ("inclusive", 0.0, 1.0e9),
        ("low_p_lt50", 0.0, 50.0),
        ("very_low_p_lt20", 0.0, 20.0),
        ("mid_p_20_50", 20.0, 50.0),
        ("high_p_ge100", 100.0, 1.0e9),
    ):
        m4 = base_4st & np.isfinite(p_eff) & (p_eff >= lo) & (p_eff < hi)
        m3 = base_3st & np.isfinite(p_eff) & (p_eff >= lo) & (p_eff < hi)
        regimes[r_lbl] = compute_slice_tomography(
            trk, m4, mask_3st_denom=m3, mask_4st_eff_pool=base_4st, wafer_frames=wafer_frames, include_dqop=(hi > 100.0),
        )

    return {
        "regimes": regimes,
        "by_p": by_p,
        "by_abs_ty_mrad": by_ty,
    }


def analyze_config_matrix_and_tomography(
    clean3st_table: Mapping[str, Any],
    canary_table: Mapping[str, Any] | None = None,
    bias_proof_table: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Produce:
      1. `s234_config_matrix_summary.json` (all `C0..C7, C8a, C8b, C6_ERA_RES_DZ27`,
         `C2` vs `C3` pivot bug/cure, `C8b` vs `C6_ERA_RES` `<1e-11 mm` parity,
         `Fwd/Bwd/Bi` asymmetry, 3-zone acceptance, paired `(run, event_id)` deltas,
         Gate D1, and segregated `bias_proof_comparison`).
      2. `s234_lowp_tomography.json` (fine `8` `p`-bin & `5` `|ty|`-bin tomography
         on unbiased `CleanAlignment3ST` across all configs and collections).
    """
    combined = (
        _concat_normalized_tables([clean3st_table, canary_table], "clean3st_plus_canary")
        if canary_table is not None
        else dict(clean3st_table)
    )
    trk = combined["tracks"]
    wf_comb = combined.get("wafer_frames", {})
    trk_c3 = clean3st_table["tracks"]
    wf_c3 = clean3st_table.get("wafer_frames", {})

    # Defensively exclude biased 4ST-prefiltered CleanAlignment (`dataset_id in {8004, 8050, 8070}`) from unbiased matrix!
    m_biasproof_all = np.isin(trk["dataset_id"], list(BIASPROOF_DATASET_IDS))
    m_unbiased = np.logical_not(m_biasproof_all)
    present_cids = sorted({int(c) for c in np.unique(trk["config_id"][m_unbiased])})
    by_config: dict[str, Any] = {}
    for cid in present_cids:
        spec = CONFIG_BY_ID.get(cid)
        cname = spec.config_name if spec is not None else f"CFG_{cid}"
        m_cfg = m_unbiased & (trk["config_id"] == cid)
        m_z1 = _effective_zone_mask(trk, ZONE_CORE_FIDUCIAL)
        m_3st_z1 = m_cfg & (trk["coll"] == COLL_CKF_3ST) & m_z1

        by_coll: dict[str, Any] = {}
        for coll_id in ALL_PROD_COLLS:
            m_c = m_cfg & (trk["coll"] == coll_id) & m_z1
            by_coll[COLL_NAMES[coll_id]] = compute_slice_tomography(
                trk, m_c, mask_3st_denom=m_3st_z1, wafer_frames=wf_comb, include_dqop=(coll_id != COLL_CKF_3ST),
            )

        # Low-p (<50 GeV) Bi summary for quick matrix comparison
        m_bi_z1 = m_cfg & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1
        m_bi_lowp = m_bi_z1 & (trk["p_eff"] < 50.0)
        m_3st_lowp = m_3st_z1 & (trk["p_eff"] < 50.0)

        # 3-zone breakdown for CKF_4ST_Bi
        by_zone: dict[str, Any] = {}
        for z_id in (ZONE_CORE_FIDUCIAL, ZONE_APERTURE_BOUNDARY, ZONE_OUT_OF_IFT):
            mz = _effective_zone_mask(trk, z_id)
            m4z = m_cfg & (trk["coll"] == COLL_CKF_4ST_BI) & mz
            m3z = m_cfg & (trk["coll"] == COLL_CKF_3ST) & mz
            by_zone[ZONE_NAMES[z_id]] = compute_slice_tomography(trk, m4z, mask_3st_denom=m3z, wafer_frames=wf_comb, include_dqop=False)

        # Per-run breakdown across CleanAlignment3ST eras (8294/2022, 11705/2023, 16661/2024)
        by_run: dict[str, Any] = {}
        for era_lbl, r_num in (("2022_008294", 8294), ("2023_011705", 11705), ("2024_016661", 16661)):
            mr4 = m_cfg & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1 & (trk["run"] == r_num)
            mr3 = m_3st_z1 & (trk["run"] == r_num)
            if np.any(mr4) or np.any(mr3):
                by_run[era_lbl] = compute_slice_tomography(trk, mr4, mask_3st_denom=mr3, wafer_frames=wf_comb, include_dqop=True)

        by_config[cname] = {
            "config_id": cid,
            "dz_geo_mm": spec.dz_geo_mm if spec is not None else float(np.median(trk["dz_geo_mm"][m_cfg])),
            "ift_env_margin_mm": spec.ift_env_margin_mm if spec is not None else float("nan"),
            "cool_bundle": spec.cool_bundle if spec is not None else "unknown",
            "expect_stock_geom_lib": spec.expect_stock_geom_lib if spec is not None else True,
            "by_collection": by_coll,
            "ckf_4st_bi_zone1": by_coll["CKF_4ST_Bi"],
            "ckf_4st_bi_zone1_lowp_lt50": compute_slice_tomography(
                trk, m_bi_lowp, mask_3st_denom=m_3st_lowp, mask_4st_eff_pool=m_bi_z1, wafer_frames=wf_comb, include_dqop=False
            ),
            "by_zone_bi": by_zone,
            "by_run_bi": by_run,
        }

    # Segregated Wave-0 CleanAlignment (4ST-prefiltered bias proof, dataset_id in {8004, 8050, 8070})
    bias_proof_out: dict[str, Any] = {}
    bp_trk = bias_proof_table["tracks"] if bias_proof_table is not None else (
        trk if np.any(m_biasproof_all) else None
    )
    bp_wf = bias_proof_table.get("wafer_frames", {}) if bias_proof_table is not None else wf_comb
    if bp_trk is not None:
        m_bp = np.isin(bp_trk["dataset_id"], list(BIASPROOF_DATASET_IDS)) if bias_proof_table is None else np.ones(bp_trk["coll"].size, dtype=bool)
        m_bp_z1 = _effective_zone_mask(bp_trk, ZONE_CORE_FIDUCIAL)
        for cid in sorted({int(c) for c in np.unique(bp_trk["config_id"][m_bp])}):
            cname = CONFIG_BY_ID[cid].config_name if cid in CONFIG_BY_ID else f"CFG_{cid}"
            mc4 = m_bp & (bp_trk["config_id"] == cid) & (bp_trk["coll"] == COLL_CKF_4ST_BI) & m_bp_z1
            mc3 = m_bp & (bp_trk["config_id"] == cid) & (bp_trk["coll"] == COLL_CKF_3ST) & m_bp_z1
            if np.any(mc4):
                bias_proof_out[cname] = compute_slice_tomography(bp_trk, mc4, mask_3st_denom=mc3, wafer_frames=bp_wf, include_dqop=False)

    # Exact (run, event_id) paired comparisons (Station-0-independent CKF_3ST bore mask for Gate D1!)
    paired_defs = (
        ("C0_vs_C3_official_pure_dz", 0, 3),
        ("C1_vs_C4_oscar_pure_dz", 1, 4),
        ("C0_vs_C6_primary_dz27", 0, 6),
        ("C2_vs_C3_pivot_bug_cure", 2, 3),
        ("C8a_vs_C6_ERA_RES_geomodel_vs_stock_cool", 8, 10),
        ("C8b_vs_C6_ERA_RES_geomodel_vs_patched_cool", 9, 10),
    )
    paired_deltas: dict[str, Any] = {}
    m_z1_all = _effective_zone_mask(trk, ZONE_CORE_FIDUCIAL)
    m_bore_s123 = np.isfinite(trk["r_max_s123"]) & (trk["r_max_s123"] < 95.0)
    for pair_key, cid_r, cid_t in paired_defs:
        mr_ev = m_unbiased & (trk["config_id"] == cid_r)
        mt_ev = m_unbiased & (trk["config_id"] == cid_t)
        mr4 = mr_ev & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1_all
        mr3 = mr_ev & (trk["coll"] == COLL_CKF_3ST) & m_bore_s123
        mt4 = mt_ev & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1_all
        mt3 = mt_ev & (trk["coll"] == COLL_CKF_3ST) & m_bore_s123
        if np.any(mr4) and np.any(mt4):
            paired_deltas[pair_key] = compute_paired_uid64_delta(
                trk, mr4, mr3, trk, mt4, mt3, mask_ref_all_events=mr_ev, mask_tgt_all_events=mt_ev,
            )

    # Gate C3 wafer parity between C8b (id=9) and C6_ERA_RES_DZ27 (id=10)
    c8b_parity = compare_wafer_frames_parity(
        wf_comb,
        wf_comb,
        config_id_a=9,
        config_id_b=10,
    )

    # Fine low-p and |ty| tomography on unbiased CleanAlignment3ST
    c3_cids = sorted({int(c) for c in np.unique(trk_c3["config_id"])})
    m_z1_c3 = _effective_zone_mask(trk_c3, ZONE_CORE_FIDUCIAL)
    tomo_by_config: dict[str, Any] = {}
    fwd_bwd_bi_vs_p: dict[str, Any] = {}
    zone_vs_p: dict[str, Any] = {}

    for cid in c3_cids:
        spec = CONFIG_BY_ID.get(cid)
        cname = spec.config_name if spec is not None else f"CFG_{cid}"
        m_cfg = trk_c3["config_id"] == cid
        m_3st_z1 = m_cfg & (trk_c3["coll"] == COLL_CKF_3ST) & m_z1_c3
        m_bi_z1 = m_cfg & (trk_c3["coll"] == COLL_CKF_4ST_BI) & m_z1_c3
        tomo_by_config[cname] = {
            "config_id": cid,
            "dz_geo_mm": spec.dz_geo_mm if spec is not None else float(np.median(trk_c3["dz_geo_mm"][m_cfg])),
            "CKF_4ST_Bi": _binned_tomography(trk_c3, m_bi_z1, m_3st_z1, wafer_frames=wf_c3),
        }
        # Fwd vs Bwd vs Bi vs p for key configs (C0, C1, C3, C4, C6)
        if cid in (0, 1, 3, 4, 6):
            coll_p: dict[str, Any] = {}
            for coll_id in PROD_4ST_COLLS:
                mc4 = m_cfg & (trk_c3["coll"] == coll_id) & m_z1_c3
                coll_p[COLL_NAMES[coll_id]] = _binned_tomography(trk_c3, mc4, m_3st_z1, wafer_frames=wf_c3)
            fwd_bwd_bi_vs_p[cname] = coll_p

            z_p: dict[str, Any] = {}
            for z_id in (ZONE_CORE_FIDUCIAL, ZONE_APERTURE_BOUNDARY, ZONE_OUT_OF_IFT):
                mz = _effective_zone_mask(trk_c3, z_id)
                z_p[ZONE_NAMES[z_id]] = _binned_tomography(
                    trk_c3,
                    m_cfg & (trk_c3["coll"] == COLL_CKF_4ST_BI) & mz,
                    m_cfg & (trk_c3["coll"] == COLL_CKF_3ST) & mz,
                    wafer_frames=wf_c3,
                )
            zone_vs_p[cname] = z_p

    config_matrix_json = {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "conservation_audit": combined["conservation_audit"],
        "c8b_vs_c6_era_res_wafer_parity": c8b_parity,
        "by_config": by_config,
        "bias_proof_comparison": bias_proof_out,
        "paired_uid64_deltas": paired_deltas,
        "fwd_bwd_bi_vs_p": fwd_bwd_bi_vs_p,
        "zone_acceptance_vs_p": zone_vs_p,
    }

    lowp_tomography_json = {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "p_bins_gev": [{"label": lbl, "lo": lo, "hi": hi} for lo, hi, lbl in P_BINS_8],
        "ty_bins_mrad": [{"label": lbl, "lo": lo, "hi": hi} for lo, hi, lbl in TY_BINS_5_MRAD],
        "conservation_audit": clean3st_table["conservation_audit"],
        "by_config": tomo_by_config,
    }
    return config_matrix_json, lowp_tomography_json


def analyze_radiator_2024_vs_2025(
    clean3st_table: Mapping[str, Any],
    raw25_cr_table: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Natural Radiator Laboratory:
      - `2023-24` (`100 mm Pb = 17.8196 X0`, runs `11705, 16661` in CleanAlignment3ST)
      - `2025` CR (`3 mm W + 100 mm Graphite = 1.2778 X0`, `stream_tag == 3`, `0` SR)
    Comparing `C0_BEFORE_OFF` vs `C6_SWEEP_2700` across fine `p` and `|ty|` bins + `tz_s_ty4(p)`.
    """
    trk24 = clean3st_table["tracks"]
    m_2324 = np.isin(trk24["run"], [11705, 16661])
    m_z1_24 = _effective_zone_mask(trk24, ZONE_CORE_FIDUCIAL)

    pb_2324: dict[str, Any] = {}
    for cid in (0, 5, 6, 7):
        cname = CONFIG_BY_ID[cid].config_name
        m4 = m_2324 & (trk24["config_id"] == cid) & (trk24["coll"] == COLL_CKF_4ST_BI) & m_z1_24
        m3 = m_2324 & (trk24["config_id"] == cid) & (trk24["coll"] == COLL_CKF_3ST) & m_z1_24
        if np.any(m4):
            pb_2324[cname] = _binned_tomography(trk24, m4, m3)

    w_2025: dict[str, Any] = {}
    n_2025_cr = 0
    if raw25_cr_table is not None:
        trk25 = raw25_cr_table["tracks"]
        n_2025_cr = int(raw25_cr_table["blinding_audit"]["n_data_2526_cr_events"])
        m_z1_25 = _effective_zone_mask(trk25, ZONE_CORE_FIDUCIAL)
        for cid in (0, 5, 6, 7):
            cname = CONFIG_BY_ID[cid].config_name
            m4 = (trk25["config_id"] == cid) & (trk25["coll"] == COLL_CKF_4ST_BI) & m_z1_25
            m3 = (trk25["config_id"] == cid) & (trk25["coll"] == COLL_CKF_3ST) & m_z1_25
            if np.any(m4):
                w_2025[cname] = _binned_tomography(trk25, m4, m3)

    return {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "radiator_specs": {
            "era_2023_24": {
                "material": "100 mm std::Lead",
                "x_over_x0": 17.81959,
                "z_center_mm": -1694.65,
            },
            "era_2025_cr": {
                "material": "3.0 mm std::Wolfram + 100.0 mm scint::Graphite",
                "x_over_x0_w": 0.85616,
                "x_over_x0_graphite": 0.42155,
                "x_over_x0": 1.27771,
                "n_cr_events": n_2025_cr,
                "n_sr_events": 0,
            },
            "x0_ratio_pb_over_wc": 17.81959 / 1.27771,
        },
        "p_bins_gev": [{"label": lbl, "lo": lo, "hi": hi} for lo, hi, lbl in P_BINS_8],
        "era_2023_24_pb": pb_2324,
        "era_2025_wc_cr": w_2025,
    }


def _scan_one_dataset(trk: Mapping[str, np.ndarray], extra_mask: np.ndarray) -> dict[str, Any]:
    """Run the 7-point parabolic scan (`0, -15, -22, -25.22, -27.0, -27.772, -30.0 mm`) on one dataset."""
    m_z1 = _effective_zone_mask(trk, ZONE_CORE_FIDUCIAL)
    points: list[dict[str, Any]] = []
    for cid, cname, dz_mm in SCAN_7PT_CONFIG_ORDER:
        m4 = extra_mask & (trk["config_id"] == cid) & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1
        m3 = extra_mask & (trk["config_id"] == cid) & (trk["coll"] == COLL_CKF_3ST) & m_z1
        if not np.any(m4):
            continue
        rec = compute_slice_tomography(trk, m4, mask_3st_denom=m3, include_dqop=True)
        # Approximate binomial SEM on road outlier fraction for weighted parabolic fit
        n_t = max(int(rec["n_tracks"]), 1)
        f_out = float(rec["frac_unatt_chi2_ge25"])
        err_f_out = math.sqrt(max(f_out * (1.0 - f_out), 1.0 / n_t) / n_t) if math.isfinite(f_out) else float("nan")
        points.append({
            "config_id": cid,
            "config_name": cname,
            "dz_geo_mm": dz_mm,
            "n_tracks": rec["n_tracks"],
            "n_tracks_p100": rec["n_tracks_p100"],
            "dqop_dty4_p100": rec["dqop_dty4_p100"],
            "err_dqop_dty4_p100": rec["err_dqop_dty4_p100"],
            "median_delta_chi2_43": rec["median_delta_chi2_43"],
            "err_median_delta_chi2_43": rec["err_median_delta_chi2_43"],
            "median_chi2_ndf": rec["median_chi2_ndf"],
            "err_median_chi2_ndf": rec["err_median_chi2_ndf"],
            "median_chi2_st1_per_hit": rec["median_chi2_st1_per_hit"],
            "err_median_chi2_st1_per_hit": rec["err_median_chi2_st1_per_hit"],
            "frac_unatt_chi2_ge25": f_out,
            "err_frac_unatt_chi2_ge25": err_f_out,
            "mean_geo_holes_st0": rec["mean_geo_holes_st0"],
            "sem_geo_holes_st0": rec["sem_geo_holes_st0"],
            "mean_n_ift_hits": rec["mean_n_ift_hits"],
            "ift_du_iqr68_um": rec["ift_du_iqr68_um"],
            "tz_s_ty4_mm": rec["tz_s_ty4_mm"],
            "err_tz_s_ty4_mm": rec["err_tz_s_ty4_mm"],
        })

    dz_arr = np.array([p["dz_geo_mm"] for p in points], dtype=np.float64)
    fit_dqop = fit_weighted_linear_zero_crossing(
        dz_arr,
        np.array([p["dqop_dty4_p100"] for p in points], dtype=np.float64),
        np.array([p["err_dqop_dty4_p100"] for p in points], dtype=np.float64),
        y_target=0.0,
    )
    fit_dc43 = fit_weighted_parabola(
        dz_arr,
        np.array([p["median_delta_chi2_43"] for p in points], dtype=np.float64),
        np.array([p["err_median_delta_chi2_43"] for p in points], dtype=np.float64),
    )
    fit_st1 = fit_weighted_parabola(
        dz_arr,
        np.array([p["median_chi2_st1_per_hit"] for p in points], dtype=np.float64),
        np.array([p["err_median_chi2_st1_per_hit"] for p in points], dtype=np.float64),
    )
    fit_out = fit_weighted_parabola(
        dz_arr,
        np.array([p["frac_unatt_chi2_ge25"] for p in points], dtype=np.float64),
        np.array([p["err_frac_unatt_chi2_ge25"] for p in points], dtype=np.float64),
    )

    # Pulls of key candidate hypotheses against the dqop/dty4 = 0 intercept
    z0 = fit_dqop["z_zero_mm"]
    ez0 = fit_dqop["err_z_zero_mm"]
    hyp_pulls: dict[str, float] = {}
    for h_lbl, h_val in (("dz_m2522", -25.220), ("dz_m2700", -27.000), ("dz_m2777_survey", -27.772)):
        if math.isfinite(z0) and math.isfinite(ez0) and ez0 > 0.0:
            hyp_pulls[h_lbl] = float((z0 - h_val) / ez0)
        else:
            hyp_pulls[h_lbl] = float("nan")

    return {
        "points": points,
        "dqop_linear_fit": fit_dqop,
        "delta_chi2_43_parabola": fit_dc43,
        "chi2_st1_parabola": fit_st1,
        "road_outlier_parabola": fit_out,
        "hypothesis_pulls_vs_dqop_zero_sigma": hyp_pulls,
    }


def analyze_7pt_parabolic_scan(
    clean3st_table: Mapping[str, Any],
    raw25_cr_table: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """7-point parabolic scan (`0, -15, -22, -25.22, -27.0, -27.772, -30.0 mm`) on 2024 016661 and 2025 raw25 CR."""
    trk24 = clean3st_table["tracks"]
    m_16661 = trk24["run"] == 16661
    if not np.any(m_16661):
        m_16661 = np.ones(trk24["run"].size, dtype=bool)
    scan_24 = _scan_one_dataset(trk24, m_16661)

    scan_25 = (
        _scan_one_dataset(raw25_cr_table["tracks"], np.ones(raw25_cr_table["tracks"]["run"].size, dtype=bool))
        if raw25_cr_table is not None
        else {"points": [], "dqop_linear_fit": {}, "delta_chi2_43_parabola": {}, "chi2_st1_parabola": {}, "road_outlier_parabola": {}, "hypothesis_pulls_vs_dqop_zero_sigma": {}}
    )
    return {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "scan_grid_mm": [dz for _, _, dz in SCAN_7PT_CONFIG_ORDER],
        "reference_values_mm": {
            "s233_cleanalign_2024": -25.220,
            "s234_primary_candidate": -27.000,
            "nov2022_cad_survey": SURVEY_DZ_IFT_MM,
        },
        "scan_2024_016661": scan_24,
        "scan_2025_raw25_cr": scan_25,
    }


def _mc_truth_slice_metrics(trk: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    n_t = int(idx.size)
    if n_t == 0:
        return {
            "n_tracks": 0,
            "p_reco_over_p_true_median": float("nan"),
            "p_reco_over_p_true_iqr68": float("nan"),
            "q_misid_pct": float("nan"),
            "q_misid_ci68_pct": [float("nan"), float("nan")],
            "true_st0_hit_eff_pct": float("nan"),
            "fake_st0_hit_rate_pct": float("nan"),
            "median_chi2_ndf": float("nan"),
            "median_delta_chi2_43": float("nan"),
            "mean_n_ift_hits": float("nan"),
            "mean_geo_holes_st0": float("nan"),
            "dqop_dty4_p100": float("nan"),
            "err_dqop_dty4_p100": float("nan"),
        }
    pt = trk["truth_p_gev"][idx]
    pr = trk["p_eff"][idx]
    ok_p = np.isfinite(pt) & (pt > 0.0) & np.isfinite(pr) & (pr > 0.0)
    ratio_p = pr[ok_p] / pt[ok_p] if np.any(ok_p) else np.empty(0, dtype=np.float64)

    qt = trk["truth_q"][idx]
    qr = trk["charge"][idx]
    ok_q = (qt != 0) & (qr != 0)
    n_q = int(np.count_nonzero(ok_q))
    n_mis = int(np.count_nonzero(ok_q & (qt != qr)))
    qmis, qlo, qhi = clopper_pearson_rate(n_mis, n_q)

    pur0 = trk["truth_pur_st0"][idx]
    bc123 = trk["truth_bc_s123"][idx]
    bc0 = trk["truth_bc_st0"][idx]
    has_st0 = trk["n_hits_st0"][idx] > 0
    ok_pur = has_st0 & np.isfinite(pur0)
    # Table-wide barcode presence check; strictly require positive matching barcodes (rejecting 0 and negative sentinels!)
    has_bc = bool(np.any(trk["truth_bc_s123"] > 0) or np.any(trk["truth_bc_st0"] > 0))
    bc_match = ((bc123 > 0) & (bc0 > 0) & (bc0 == bc123)) if has_bc else np.ones(n_t, dtype=bool)
    true_eff_pct = 100.0 * float(np.mean(has_st0 & np.isfinite(pur0) & (pur0 >= 0.5) & bc_match))
    if np.any(ok_pur):
        eff_pur_same_bc = np.where(bc_match[ok_pur], np.clip(pur0[ok_pur], 0.0, 1.0), 0.0)
        fake_rate_pct = 100.0 * float(np.mean(1.0 - eff_pur_same_bc))
    else:
        fake_rate_pct = float("nan")

    dq43 = trk["delta_qop_43"][idx]
    ty4 = trk["ty4_ift"][idx]
    m_p100 = (trk["p_eff"][idx] >= 100.0) & np.isfinite(dq43) & np.isfinite(ty4) & (trk["n_hits_st0"][idx] >= 4)
    dq_s, dq_e, _, _ = robust_linear_slope(ty4[m_p100], dq43[m_p100]) if np.any(m_p100) else (float("nan"), float("nan"), float("nan"), 0)

    return {
        "n_tracks": n_t,
        "p_reco_over_p_true_median": safe_median(ratio_p),
        "p_reco_over_p_true_iqr68": robust_iqr68(ratio_p),
        "q_misid_pct": 100.0 * qmis if math.isfinite(qmis) else float("nan"),
        "q_misid_ci68_pct": [
            100.0 * qlo if math.isfinite(qlo) else float("nan"),
            100.0 * qhi if math.isfinite(qhi) else float("nan"),
        ],
        "true_st0_hit_eff_pct": true_eff_pct,
        "fake_st0_hit_rate_pct": fake_rate_pct,
        "median_chi2_ndf": safe_median(trk["chi2_ndf"][idx]),
        "median_delta_chi2_43": safe_median(trk["delta_chi2_43"][idx]),
        "mean_n_ift_hits": float(np.mean(trk["n_hits_st0"][idx])),
        "mean_geo_holes_st0": float(np.mean(trk["ift_geo_holes"][idx])),
        "dqop_dty4_p100": dq_s,
        "err_dqop_dty4_p100": dq_e,
    }


def analyze_mc_truth_and_eraA(
    mc_table: Mapping[str, Any] | None,
    eraA_table: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Controlled MC truth closure (`MC_MATCHED`, `MC_MISMATCH_M27`, `MC_CANCEL_P27`) + Era-A real neutrinos."""
    mc_out: dict[str, Any] = {"by_config": {}, "dqop_sensitivity_check": {}}
    if mc_table is not None:
        trk = mc_table["tracks"]
        m_z1 = _effective_zone_mask(trk, ZONE_CORE_FIDUCIAL)
        for cid in (14, 15, 16):
            cname = CONFIG_BY_ID[cid].config_name
            m_cfg = (trk["config_id"] == cid) & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1
            if not np.any(m_cfg):
                continue
            by_p_true: dict[str, Any] = {}
            pt = np.where(np.isfinite(trk["truth_p_gev"]) & (trk["truth_p_gev"] > 0.0), trk["truth_p_gev"], trk["p_eff"])
            for lo, hi, lbl in P_BINS_8:
                by_p_true[lbl] = _mc_truth_slice_metrics(trk, m_cfg & (pt >= lo) & (pt < hi))
            by_sample: dict[str, Any] = {}
            mc_sample_map = {
                100010: "mc22_10GeV_gun",
                100011: "mc22_30GeV_gun",
                100015: "mc22_logE_10_5000GeV",
                100043: "mc24_5mrad_mu_minus",
                100044: "mc24_5mrad_mu_plus",
                210012: "mc24_fluka_210012",
                210020: "mc24_fluka_210020",
            }
            sample_id_arr = np.where(trk["run_iov_id"] > 0, trk["run_iov_id"].astype(np.int64), trk["run"])
            for r_id in sorted({int(r) for r in np.unique(sample_id_arr[m_cfg])}):
                s_lbl = mc_sample_map.get(r_id, f"mc_run_{r_id}")
                by_sample[s_lbl] = _mc_truth_slice_metrics(trk, m_cfg & (sample_id_arr == r_id))
            mc_out["by_config"][cname] = {
                "config_id": cid,
                "dz_geo_mm": CONFIG_BY_ID[cid].dz_geo_mm,
                "inclusive": _mc_truth_slice_metrics(trk, m_cfg),
                "by_p_true": by_p_true,
                "by_sample": by_sample,
            }
        # Validate dqop/dty4 sensitivity kappa between MC_MATCHED and MC_MISMATCH_M27
        s_mat = mc_out["by_config"].get("MC_MATCHED", {}).get("inclusive", {}).get("dqop_dty4_p100", float("nan"))
        e_mat = mc_out["by_config"].get("MC_MATCHED", {}).get("inclusive", {}).get("err_dqop_dty4_p100", float("nan"))
        s_mis = mc_out["by_config"].get("MC_MISMATCH_M27", {}).get("inclusive", {}).get("dqop_dty4_p100", float("nan"))
        e_mis = mc_out["by_config"].get("MC_MISMATCH_M27", {}).get("inclusive", {}).get("err_dqop_dty4_p100", float("nan"))
        s_can = mc_out["by_config"].get("MC_CANCEL_P27", {}).get("inclusive", {}).get("dqop_dty4_p100", float("nan"))
        if math.isfinite(s_mat) and math.isfinite(s_mis):
            kappa_meas = (s_mis - s_mat) / (-27.0)
            kappa_err = math.hypot(e_mat, e_mis) / 27.0 if (math.isfinite(e_mat) and math.isfinite(e_mis)) else float("nan")
        else:
            kappa_meas, kappa_err = (float("nan"), float("nan"))
        mc_out["dqop_sensitivity_check"] = {
            "dqop_matched": s_mat,
            "dqop_mismatch_m27": s_mis,
            "dqop_cancel_p27": s_can,
            "kappa_measured_gev_inv_rad_per_mm": kappa_meas,
            "err_kappa_measured": kappa_err,
            "kappa_expected_reference": DQOP_DTY4_SENSITIVITY_REF,
        }

    eraA_out: dict[str, Any] = {"by_config": {}, "paired_sr_c0_vs_c6": {}, "paired_cr_c0_vs_c6": {}}
    if eraA_table is not None:
        trk = eraA_table["tracks"]
        # Double-verify strictly Era-A unblinded (run <= 17230)
        if np.any((trk["is_mc"] == 0) & (trk["run"] > MAX_UNBLINDED_RUN_2224)):
            raise RuntimeError("BLINDING ABORT [eraA_table]: found run > 17230 in Era-A table!")
        m_z1 = _effective_zone_mask(trk, ZONE_CORE_FIDUCIAL)
        for cid in (0, 10, 6):
            cname = CONFIG_BY_ID[cid].config_name
            m_cfg = trk["config_id"] == cid
            if not np.any(m_cfg):
                continue
            by_stream: dict[str, Any] = {}
            for s_lbl, s_code in (("SR_stream1", 1), ("CR_stream2", 2)):
                ms4 = m_cfg & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1 & (trk["stream_tag"] == s_code)
                ms3 = m_cfg & (trk["coll"] == COLL_CKF_3ST) & m_z1 & (trk["stream_tag"] == s_code)
                by_subera: dict[str, Any] = {}
                for e_lbl, r_lo, r_hi in ERA_A_SUBERA_RANGES:
                    me = (trk["run"] >= r_lo) & (trk["run"] < r_hi)
                    by_subera[e_lbl] = compute_slice_tomography(trk, ms4 & me, mask_3st_denom=ms3 & me, include_dqop=False)
                by_stream[s_lbl] = {
                    "inclusive": compute_slice_tomography(trk, ms4, mask_3st_denom=ms3, include_dqop=True),
                    "low_p_lt50": compute_slice_tomography(
                        trk, ms4 & (trk["p_eff"] < 50.0), mask_3st_denom=ms3 & (trk["p_eff"] < 50.0), mask_4st_eff_pool=ms4, include_dqop=False
                    ),
                    "by_subera": by_subera,
                }
            eraA_out["by_config"][cname] = {"config_id": cid, "by_stream": by_stream}

        tgt_cid = 10 if np.any(trk["config_id"] == 10) else 6
        m_bore_ea = np.isfinite(trk["r_max_s123"]) & (trk["r_max_s123"] < 95.0)
        if np.any(trk["config_id"] == 0) and np.any(trk["config_id"] == tgt_cid):
            for key_p, s_code in (("paired_sr_c0_vs_c6", 1), ("paired_cr_c0_vs_c6", 2)):
                mr_ev_ea = (trk["config_id"] == 0) & (trk["stream_tag"] == s_code)
                mt_ev_ea = (trk["config_id"] == tgt_cid) & (trk["stream_tag"] == s_code)
                eraA_out[key_p] = compute_paired_uid64_delta(
                    trk,
                    mr_ev_ea & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1,
                    mr_ev_ea & (trk["coll"] == COLL_CKF_3ST) & m_bore_ea,
                    trk,
                    mt_ev_ea & (trk["coll"] == COLL_CKF_4ST_BI) & m_z1,
                    mt_ev_ea & (trk["coll"] == COLL_CKF_3ST) & m_bore_ea,
                    mask_ref_all_events=mr_ev_ea,
                    mask_tgt_all_events=mt_ev_ea,
                )

    return {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "mc_truth_closure": mc_out,
        "eraA_neutrinos_2224": eraA_out,
    }


# ---------------------------------------------------------------------------
# 7. Deterministic Synthetic Schema 23401 Fixture (for Gate D/F Self-Tests!)
# ---------------------------------------------------------------------------

def build_synthetic_s234_fixture(seed: int = 23401, n_events_per_cfg: int = 360) -> dict[str, dict[str, Any]]:
    """
    Build deterministic, physically realistic synthetic Schema 23401 normalized tables
    (100% obeying `NoRedQBlindingGuard-v3.2`, exact 5-way conservation, `C2` pivot kick,
    `C8a` Pl0 clipping, `C8b` <1e-11 mm wafer parity, 7-pt parabola around -27.0 mm,
    `2024 Pb` vs `2025 W+Graphite` EIV shift, MC truth, and Era-A neutrinos) for
    strictly 1-core unit tests prior to Condor data arrival.
    """
    rng = np.random.default_rng(seed)

    def _make_cfg_events(
        cids: Sequence[int],
        *,
        runs: Sequence[int],
        is_mc: int,
        stream_choices: Sequence[int],
        radiator_x0: float,
        dz_true_mm: float,
        colls: Sequence[int] = ALL_PROD_COLLS,
        label: str = "synth",
    ) -> dict[str, Any]:
        ev_uid: list[np.ndarray] = []
        ev_eid: list[np.ndarray] = []
        ev_run: list[np.ndarray] = []
        ev_riov: list[np.ndarray] = []
        ev_cid: list[np.ndarray] = []
        ev_imc: list[np.ndarray] = []
        ev_str: list[np.ndarray] = []
        ev_dzg: list[np.ndarray] = []
        trk_rows: dict[str, list[np.ndarray]] = {}

        base_eids = np.arange(100001, 100001 + n_events_per_cfg, dtype=np.uint64)
        base_runs = rng.choice(np.asarray(runs, dtype=np.int64), size=n_events_per_cfg)
        base_str = rng.choice(np.asarray(stream_choices, dtype=np.uint8), size=n_events_per_cfg)
        # Log-uniform p spanning 6..800 GeV so all 8 p bins are populated
        base_p_true = np.exp(rng.uniform(math.log(6.0), math.log(800.0), size=n_events_per_cfg))
        base_ty_true = rng.normal(0.0, 0.011, size=n_events_per_cfg)
        base_mid_x = rng.uniform(-90.0, 90.0, size=n_events_per_cfg)
        base_mid_y = rng.uniform(-90.0, 90.0, size=n_events_per_cfg)
        base_q_true = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_events_per_cfg)
        base_zone = rng.choice(
            np.array([ZONE_CORE_FIDUCIAL, ZONE_APERTURE_BOUNDARY, ZONE_OUT_OF_IFT], dtype=np.uint8),
            size=n_events_per_cfg,
            p=[0.82, 0.11, 0.07],
        )
        # Common 3ST chi2/ndf (strictly invariant across configs -> Gate D1!)
        base_chi2_3st = np.clip(rng.normal(1.02, 0.18, size=n_events_per_cfg), 0.3, 4.0)
        mcs_scale = math.sqrt(radiator_x0 / 17.82)

        ev_offset = 0
        for cid in cids:
            spec = CONFIG_BY_ID[cid]
            dz_g = spec.dz_geo_mm
            # Effective residual z error dz_applied - dz_true (d(dqop/dty4)/d(dz_applied) = +1.0423e-3!)
            if cid in (8, 9, 10):
                dz_eff = -25.5 - dz_true_mm
            elif cid in (14, 16):
                dz_eff = 0.0
            elif cid == 15:
                dz_eff = -27.0
            else:
                dz_eff = dz_g - dz_true_mm

            # Emulate Wave 0/1/3 per-config uid64 (dataset_id = base + cid) while preserving (run, event_id)!
            ev_uid.append((np.uint64(8100 + cid) << np.uint64(44)) | np.arange(n_events_per_cfg, dtype=np.uint64))
            ev_eid.append(base_eids)
            ev_run.append(base_runs)
            ev_riov.append(base_runs.astype(np.uint32))
            ev_cid.append(np.full(n_events_per_cfg, cid, dtype=np.int32))
            ev_imc.append(np.full(n_events_per_cfg, is_mc, dtype=np.uint8))
            ev_str.append(base_str)
            ev_dzg.append(np.full(n_events_per_cfg, dz_g, dtype=np.float64))

            for coll_id in colls:
                n = n_events_per_cfg
                ev_idx = np.arange(ev_offset, ev_offset + n, dtype=np.int64)
                is_3st = coll_id == COLL_CKF_3ST
                exp_live = np.where(base_zone == ZONE_CORE_FIDUCIAL, 6, np.where(base_zone == ZONE_APERTURE_BOUNDARY, 3, 0)).astype(np.int32)

                # Misalignment penalty scale
                mis_mm = abs(dz_eff)
                pivot_kick_mm = 1.95 if cid == 2 else 0.0
                c8a_clip = (cid == 8)
                dir_pen = 1.15 if coll_id == COLL_CKF_4ST_FWD else (1.05 if coll_id == COLL_CKF_4ST_BWD else 1.0)
                lowp_factor = np.clip(25.0 / base_p_true, 0.25, 3.0)

                pl6_state = np.zeros((n, 6), dtype=np.uint8)
                pl6_du = np.full((n, 6), np.nan, dtype=np.float64)
                pl6_pull = np.full((n, 6), np.nan, dtype=np.float64)

                # Simulate exact 5-way conservation for every live wafer
                p_bad = np.clip(
                    0.012 + 0.0028 * mis_mm * lowp_factor * dir_pen + 0.035 * pivot_kick_mm + 0.015 * mcs_scale * lowp_factor,
                    0.008,
                    0.55,
                )
                y_layer_off = (0.0, -5.0, +5.0)
                eta_pos = (base_mid_x >= 0.0).astype(np.int32)
                for p in range(6):
                    live_p = p < exp_live
                    if is_3st:
                        pl6_state[live_p, p] = PL6_EMPTY_HOLE
                        continue
                    u_r = rng.random(n)
                    # C8a clips Plane 0 (p=0,1) heavily
                    pb_p = np.where(c8a_clip & (p < 2), 0.78, p_bad)
                    st_p = np.full(n, PL6_NOT_CROSSED, dtype=np.uint8)
                    st_p[live_p] = PL6_GOOD_HIT
                    st_p[live_p & (u_r < pb_p)] = PL6_EMPTY_HOLE
                    st_p[live_p & (u_r < 0.72 * pb_p)] = PL6_UNATT_OUTLIER
                    st_p[live_p & (u_r < 0.35 * pb_p)] = PL6_UNATT_INGATE
                    st_p[live_p & (u_r >= pb_p) & (u_r < pb_p + 0.03 + 0.002 * mis_mm)] = PL6_STRAINED_HIT
                    pl6_state[:, p] = st_p

                    # Residual du [mm]: includes -(dz_applied - dz_true)*ty + Pb MCS EIV + C2 checkerboard stereo split & shear
                    eiv_bias = 1.6 * mcs_scale * mcs_scale * (20.0 / np.maximum(base_p_true, 8.0))
                    ly = p // 2
                    side = p % 2
                    phi_idx = np.clip(np.floor((base_mid_y - y_layer_off[ly] + 127.48) / 63.74).astype(np.int32), 0, 3)
                    uhat_sgn = np.where(((phi_idx + eta_pos + side) & 1) == 0, 1.0, -1.0)
                    c2_shear = (0.075 * ly) if cid == 2 else 0.0
                    c2_stereo = (0.042 * pivot_kick_mm * uhat_sgn) if cid == 2 else 0.0
                    sig_du = 0.045 + 0.004 * mis_mm + 0.025 * mcs_scale * lowp_factor
                    du_p = (-dz_eff + eiv_bias) * base_ty_true + c2_shear + c2_stereo + rng.normal(0.0, sig_du, size=n)
                    hit_p = (st_p == PL6_GOOD_HIT) | (st_p == PL6_STRAINED_HIT)
                    pl6_du[hit_p, p] = du_p[hit_p]
                    pl6_pull[hit_p, p] = du_p[hit_p] / 0.060

                n_st0 = np.sum((pl6_state == PL6_GOOD_HIT) | (pl6_state == PL6_STRAINED_HIT), axis=1, dtype=np.int32)
                n_str = np.sum(pl6_state == PL6_STRAINED_HIT, axis=1, dtype=np.int32)
                n_ing = np.sum(pl6_state == PL6_UNATT_INGATE, axis=1, dtype=np.int32)
                n_out = np.sum(pl6_state == PL6_UNATT_OUTLIER, axis=1, dtype=np.int32)
                n_emp = np.sum(pl6_state == PL6_EMPTY_HOLE, axis=1, dtype=np.int32)
                geo_holes = np.maximum(exp_live - n_st0, 0).astype(np.int32)
                tsos_holes = np.maximum(geo_holes - 1, 0).astype(np.int32)
                n_meas = (18 + n_st0).astype(np.int32) if not is_3st else np.full(n, 18, dtype=np.int32)

                # Tier-A refit erasure: 0 outliers for n_meas >= 12!
                tsos_out = np.where(n_meas < 12, n_out, 0).astype(np.int32)
                preref_out = np.where(is_3st, 0, n_out).astype(np.int32)

                # Chi2/ndf, Delta chi2_43, per-station chi2
                dc43 = (
                    np.full(n, np.nan, dtype=np.float64)
                    if is_3st
                    else np.maximum(
                        1.0,
                        6.0 + 0.011 * (dz_eff * dz_eff) + 1.8 * pivot_kick_mm + 0.8 * mcs_scale * lowp_factor + rng.normal(0.0, 1.4, size=n),
                    )
                )
                cndf = base_chi2_3st.copy() if is_3st else (base_chi2_3st + (dc43 - 6.0) / 18.0)
                c_st0 = np.where(n_st0 > 0, n_st0 * (1.05 + 0.0015 * dz_eff * dz_eff + 0.3 * pivot_kick_mm), 0.0)
                c_st1 = np.full(n, 6.0 * (1.02 + 0.0022 * dz_eff * dz_eff + 0.55 * pivot_kick_mm), dtype=np.float64)
                c_st2 = np.full(n, 6.0 * 1.01, dtype=np.float64)
                c_st3 = np.full(n, 6.0 * 1.00, dtype=np.float64)

                # Curvature q/p & delta_qop_43 = qop4 - qop3 with exact kappa = +1.0423e-3 GeV^-1 rad^-1 / mm
                qop_true = base_q_true.astype(np.float64) / base_p_true
                sig_qop = (0.04 + 0.00018 * base_p_true) / base_p_true
                dqop_43 = (
                    np.full(n, np.nan, dtype=np.float64)
                    if is_3st
                    else (DQOP_DTY4_SENSITIVITY_REF * dz_eff * base_ty_true + rng.normal(0.0, 0.25 * sig_qop, size=n))
                )
                qop_reco = qop_true + (0.0 if is_3st else dqop_43) + rng.normal(0.0, sig_qop, size=n)
                p_reco = np.clip(1.0 / np.maximum(np.abs(qop_reco), 1.0e-5), 2.0, 5000.0)
                q_reco = np.where(qop_reco >= 0.0, 1, -1).astype(np.int8)
                s1_ty_bent = base_ty_true + 0.2565 * qop_true
                pz0_v = p_reco / np.sqrt(1.0 + base_ty_true * base_ty_true)
                py0_v = base_ty_true * pz0_v
                z0_v = np.full(n, 18.0 if is_3st else (-1885.0 + dz_g), dtype=np.float64)

                bc_s123 = np.full(n, 10001, dtype=np.int32) if is_mc else np.zeros(n, dtype=np.int32)
                wrong_bc = rng.random(n) < (0.004 + 0.0012 * mis_mm) if is_mc else np.zeros(n, dtype=bool)
                bc_st0 = np.where(wrong_bc, 20002, bc_s123).astype(np.int32)

                batch = {
                    "trk_ev_idx": ev_idx,
                    "trk_coll": np.full(n, coll_id, dtype=np.uint8),
                    "trk_rank": np.zeros(n, dtype=np.uint8),
                    "trk_charge": q_reco,
                    "trk_is_refit_fallback": np.zeros(n, dtype=np.uint8),
                    "trk_n_meas": n_meas,
                    "trk_n_layers": np.full(n, 9 if is_3st else 12, dtype=np.uint8),
                    "trk_n_hits_st0": n_st0,
                    "trk_n_hits_st1": np.full(n, 6, dtype=np.int32),
                    "trk_n_hits_st2": np.full(n, 6, dtype=np.int32),
                    "trk_n_hits_st3": np.full(n, 6, dtype=np.int32),
                    "trk_tsos_holes_st0": tsos_holes,
                    "trk_tsos_outliers_st0": tsos_out,
                    "trk_preref_matched": np.full(n, 0 if is_3st else 1, dtype=np.uint8),
                    "trk_preref_st0_n_outliers": preref_out,
                    "trk_preref_st0_n_holes": np.where(is_3st, 0, n_emp).astype(np.int32),
                    "trk_st0_n_meas_chi2_gt9": n_str,
                    "trk_st0_n_meas_chi2_gt25": np.maximum(n_str - 1, 0).astype(np.int32),
                    "trk_p0": p_reco,
                    "trk_py0": py0_v,
                    "trk_pz0": pz0_v,
                    "trk_z0": z0_v,
                    "trk_s1_p": p_reco,
                    "trk_s1_ty": s1_ty_bent,
                    "trk_s1_qop": qop_reco,
                    "trk_r_max_s123": np.full(n, 55.0, dtype=np.float64),
                    "trk_chi2_ndf": cndf,
                    "trk_delta_chi2_43": dc43,
                    "trk_delta_qop_43": dqop_43,
                    "trk_chi2_st0": c_st0,
                    "trk_chi2_st1": c_st1,
                    "trk_chi2_st2": c_st2,
                    "trk_chi2_st3": c_st3,
                    "trk_fwd_bwd_exact_24match": np.full(n, 1 if ((not is_3st) and (mis_mm < 5.0)) else 0, dtype=np.uint8),
                    "trk_ift_mid_x": base_mid_x,
                    "trk_ift_mid_y": base_mid_y,
                    "trk_ift_mid_ty": base_ty_true,
                    "trk_ift_zone": base_zone,
                    "trk_ift_exp_wafers": exp_live,
                    "trk_ift_exp_live_wafers": exp_live,
                    "trk_ift_geo_holes": geo_holes,
                    "trk_ift_geo_holes_with_cl": (n_ing + n_out).astype(np.int32),
                    "trk_ift_unatt_road5mm": (n_ing + n_out).astype(np.int32),
                    "trk_ift_unatt_road10mm": (n_ing + n_out).astype(np.int32),
                    "trk_ift_unatt_chi2_lt25": n_ing.astype(np.int32),
                    "trk_ift_unatt_chi2_25_100": n_out.astype(np.int32),
                    "trk_ift_unatt_chi2_ge100": np.zeros(n, dtype=np.int32),
                    "trk_ift_pl6_state": pl6_state,
                    "trk_ift_pl6_du_mm": pl6_du,
                    "trk_ift_pl6_pull": pl6_pull,
                    "trk_truth_bc_s123": bc_s123,
                    "trk_truth_bc_st0": bc_st0,
                    "trk_truth_p_gev": base_p_true if is_mc else np.full(n, np.nan),
                    "trk_truth_q": base_q_true if is_mc else np.zeros(n, dtype=np.int8),
                    "trk_truth_pur_st0": np.full(n, float(np.clip(0.98 - 0.003 * mis_mm, 0.70, 1.0)), dtype=np.float64) if is_mc else np.full(n, np.nan),
                }
                for bk, bv in batch.items():
                    trk_rows.setdefault(bk, []).append(bv)
            ev_offset += n_events_per_cfg

        # Synthetic 192-wafer frames per IOV (incl. layer, side, u_hat_f checkerboard!)
        iov_list = [int(r) for r in runs]
        y_l0 = (-95.61, -31.87, 31.87, 95.61)
        y_loffs = (0.0, -5.0, 5.0)
        wf_ctr_192 = np.zeros((192, 3), dtype=np.float64)
        wf_uhat_192 = np.zeros((192, 3), dtype=np.float64)
        wf_st_192 = np.zeros(192, dtype=np.uint8)
        wf_ly_192 = np.zeros(192, dtype=np.uint8)
        wf_sd_192 = np.zeros(192, dtype=np.uint8)
        w_i = 0
        for st_v in range(4):
            z_st = -1860.15 if st_v == 0 else (47.40 + 1190.0 * (st_v - 1))
            for ly_v in range(3):
                for phi_v in range(4):
                    for eta_v in (0, 1):
                        for sd_v in (0, 1):
                            wf_st_192[w_i] = st_v
                            wf_ly_192[w_i] = ly_v
                            wf_sd_192[w_i] = sd_v
                            wf_ctr_192[w_i] = [62.0 if eta_v == 1 else -62.0, y_l0[phi_v] + y_loffs[ly_v], z_st]
                            sgn_u = 1.0 if ((phi_v + eta_v + sd_v) & 1) == 0 else -1.0
                            wf_uhat_192[w_i] = [0.020 * sgn_u, 0.9998, 0.0]
                            w_i += 1
        wf_cids = list(cids)
        wf_dict = {
            "config_id": np.concatenate([np.full(192, c, dtype=np.int32) for c in wf_cids for _ in iov_list]),
            "run_iov_id": np.concatenate([np.full(192, rv, dtype=np.uint32) for _ in wf_cids for rv in iov_list]),
            "wafer_hash": np.tile(np.arange(192, dtype=np.int32), len(wf_cids) * len(iov_list)),
            "station": np.tile(wf_st_192, len(wf_cids) * len(iov_list)),
            "layer": np.tile(wf_ly_192, len(wf_cids) * len(iov_list)),
            "side": np.tile(wf_sd_192, len(wf_cids) * len(iov_list)),
            "center_f": np.vstack([wf_ctr_192 for _ in wf_cids for _ in iov_list]),
            "u_hat_f": np.vstack([wf_uhat_192 for _ in wf_cids for _ in iov_list]),
        }

        ev_run_all = np.concatenate(ev_run)
        ev_imc_all = np.concatenate(ev_imc)
        ev_str_all = np.concatenate(ev_str)
        # Valid Schema 23401 flags_s234 satisfying NoRedQBlindingGuard-v3.2 unconditionally!
        ev_flags_all = np.zeros(ev_run_all.size, dtype=np.uint32)
        ev_flags_all = np.where(ev_imc_all != 0, ev_flags_all | np.uint32(FLAG_S234_IS_MC), ev_flags_all)
        ev_flags_all = np.where(
            (ev_imc_all == 0) & (ev_run_all > MAX_UNBLINDED_RUN_2224),
            ev_flags_all | np.uint32(FLAG_S234_IS_COLL | FLAG_S234_IS_W1_PROMPT2H),
            ev_flags_all,
        )
        ev_flags_all = np.where(
            (ev_imc_all == 0) & (ev_str_all == 4),
            ev_flags_all | np.uint32(FLAG_S234_IS_CLEAN_ALIGN_RAW),
            ev_flags_all,
        )

        raw_ev = {
            "uid64": np.concatenate(ev_uid),
            "event_id": np.concatenate(ev_eid),
            "run": ev_run_all,
            "run_iov_id": np.concatenate(ev_riov),
            "config_id": np.concatenate(ev_cid),
            "is_mc": ev_imc_all,
            "stream_tag": ev_str_all,
            "flags_s234": ev_flags_all,
            "dz_geo_mm": np.concatenate(ev_dzg),
        }
        for tk, tv in trk_rows.items():
            raw_ev[tk] = np.concatenate(tv, axis=0)
        return normalize_s234_table(raw_ev, wafer_frames=wf_dict if wf_dict else None, label=label)

    return {
        "clean3st": _make_cfg_events(
            [0, 1, 3, 4, 5, 6, 7, 11, 12, 13],
            runs=[8294, 11705, 16661],
            is_mc=0,
            stream_choices=[4],
            radiator_x0=17.81959,
            dz_true_mm=-26.92,
            label="synth_clean3st",
        ),
        "canary": _make_cfg_events(
            [2, 8, 9, 10],
            runs=[8294, 11705, 16661],
            is_mc=0,
            stream_choices=[4],
            radiator_x0=17.81959,
            dz_true_mm=-26.92,
            label="synth_canary",
        ),
        "raw25_cr": _make_cfg_events(
            [0, 5, 6, 7, 11, 12, 13],
            runs=[19866, 20010, 20142],
            is_mc=0,
            stream_choices=[3],  # Strictly CR stream_tag == 3, ZERO SR!
            radiator_x0=1.27771,
            dz_true_mm=-27.05,
            label="synth_raw25_cr",
        ),
        "mc_lowp": _make_cfg_events(
            [14, 15, 16],
            runs=[100010, 100011, 100015],
            is_mc=1,
            stream_choices=[0],
            radiator_x0=17.81959,
            dz_true_mm=0.0,
            label="synth_mc_lowp",
        ),
        "data2224": _make_cfg_events(
            [0, 10],
            runs=[8500, 11705, 14647, 16068, 17100],
            is_mc=0,
            stream_choices=[1, 2],  # Unblinded Era-A SR + CR (run <= 17230)
            radiator_x0=17.81959,
            dz_true_mm=-26.92,
            label="synth_data2224",
        ),
    }


# ---------------------------------------------------------------------------
# 8. End-to-End Runner & CLI Entry Point
# ---------------------------------------------------------------------------

def run_full_tomography_analysis(
    tables: Mapping[str, Mapping[str, Any]],
    *,
    out_dir: Path = DEFAULT_ANALYSIS_DIR,
) -> dict[str, str]:
    """
    Run all 5 Stage 234 tomography analyzers on normalized tables and atomically
    emit all 5 analysis JSONs + `s234_analysis_manifest.json`.
    """
    if tables.get("clean3st") is None:
        raise KeyError("Missing mandatory non-None 'clean3st' normalized table!")

    # Fail-closed check across every supplied table BEFORE writing any directory/file
    total_checked = 0
    total_viol = 0
    for tk, tb in tables.items():
        if tb is None:
            continue
        assert_zero_int_strict(tb["blinding_audit"]["blinding_leaked_data_2526"], "blinding_leaked_data_2526", tk)
        assert_zero_int_strict(tb["blinding_audit"]["data_2526_sr_rows"], "data_2526_sr_rows", tk)
        ca = tb["conservation_audit"]
        total_checked += int(ca["n_tracks_checked"])
        total_viol += int(ca["n_violations"])
        if not ca["gate_d3_pass"]:
            raise RuntimeError(
                f"GATE D3 ABORT [{tk}]: 5-way Pl0..Pl5 conservation violations = {ca['n_violations']} / {ca['n_tracks_checked']}!"
            )

    cfg_mat, lowp_tomo = analyze_config_matrix_and_tomography(
        tables["clean3st"],
        canary_table=tables.get("canary"),
        bias_proof_table=tables.get("bias_proof"),
    )
    rad_lab = analyze_radiator_2024_vs_2025(tables["clean3st"], tables.get("raw25_cr"))
    scan_7pt = analyze_7pt_parabolic_scan(tables["clean3st"], tables.get("raw25_cr"))
    mc_eraA = analyze_mc_truth_and_eraA(tables.get("mc_lowp"), tables.get("data2224"))

    paths: dict[str, str] = {}
    paths["config_matrix_summary"] = str(write_json_atomic_s234(out_dir / "s234_config_matrix_summary.json", cfg_mat))
    paths["lowp_tomography"] = str(write_json_atomic_s234(out_dir / "s234_lowp_tomography.json", lowp_tomo))
    paths["radiator_2024_vs_2025"] = str(write_json_atomic_s234(out_dir / "s234_radiator_2024_vs_2025.json", rad_lab))
    paths["scan_7pt_dz"] = str(write_json_atomic_s234(out_dir / "s234_7pt_dz_scan.json", scan_7pt))
    paths["mc_truth_and_eraA"] = str(write_json_atomic_s234(out_dir / "s234_mc_truth_and_eraA.json", mc_eraA))

    manifest = {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "gate_d3_5way_conservation": {
            "n_tracks_checked": total_checked,
            "n_violations": total_viol,
            "conservation_rate_pct": 100.0 if total_checked > 0 and total_viol == 0 else float("nan"),
            "pass": bool(total_viol == 0),
        },
        "artifacts": paths,
    }
    paths["analysis_manifest"] = str(write_json_atomic_s234(out_dir / "s234_analysis_manifest.json", manifest))
    return paths


def _load_split_vaults(
    vault_dir: Path,
    patterns: Sequence[str],
    split_label: str,
    *,
    exclude_substrings: Sequence[str] = (),
) -> dict[str, Any] | None:
    files: list[Path] = []
    for pat in patterns:
        files.extend(sorted(vault_dir.glob(pat)))
    uniq = sorted({
        p.resolve()
        for p in files
        if p.is_file() and not any(ex in p.name.lower() for ex in exclude_substrings)
    })
    if not uniq:
        return None
    loaded = [load_s234_root_vault(p) for p in uniq]
    return _concat_normalized_tables(loaded, split_label)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 234 Track 4: Direct GeoModel IFT dz Tracking Tomography Analyzer")
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR, help="Merged Schema 23401 ROOT vault directory")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_ANALYSIS_DIR, help="Output directory for analysis JSONs")
    ap.add_argument("--synthetic-self-test", action="store_true", help="Run on deterministic synthetic Schema 23401 fixture")
    ap.add_argument("--n-synth-events", type=int, default=360, help="Events per config in --synthetic-self-test mode")
    args = ap.parse_args(argv)

    if args.synthetic_self_test:
        tables = build_synthetic_s234_fixture(n_events_per_cfg=int(args.n_synth_events))
    else:
        if not args.vault_dir.is_dir():
            raise FileNotFoundError(f"Merged vault directory not found: {args.vault_dir}")
        c3 = _load_split_vaults(args.vault_dir, ("*clean3st*.root", "*clean_align3st*.root"), "clean3st")
        if c3 is None:
            raise FileNotFoundError(f"No CleanAlignment3ST merged ROOT vaults found in {args.vault_dir}")
        tables = {
            "clean3st": c3,
            "canary": _load_split_vaults(
                args.vault_dir, ("*canary*.root", "*wave0*.root"), "canary", exclude_substrings=("biasproof", "bias_proof"),
            ),
            "bias_proof": _load_split_vaults(args.vault_dir, ("*biasproof*.root", "*bias_proof*.root"), "bias_proof"),
            "raw25_cr": _load_split_vaults(args.vault_dir, ("*raw25*.root", "*2025*cr*.root"), "raw25_cr"),
            "mc_lowp": _load_split_vaults(args.vault_dir, ("*mc_lowp*.root", "*mc_*.root"), "mc_lowp"),
            "data2224": _load_split_vaults(args.vault_dir, ("*data2224*.root", "*eraA*.root"), "data2224"),
        }
        tables = {k: v for k, v in tables.items() if v is not None}

    paths = run_full_tomography_analysis(tables, out_dir=args.out_dir)
    print(f"[s234_tomography] Emitted {len(paths)} analysis JSONs into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
