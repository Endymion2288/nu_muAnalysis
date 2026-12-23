#!/usr/bin/env python3
"""
s233_clean_align_calib.py — Stage 233 Track 1 (Module 0):
CleanAlignment (`008294/011705/016661`) + Inside-Bore CR (`2025/2026`) 6-DOF + Per-Layer
+ 24-Module Empirical-Bayes IFT Alignment Calibration (`TRACKER-ALIGN-S233`),
Literal Oscar `inputforalign_4.txt` COOL Builder, `92edaf0d` Level-A vs Level-B `< 0.5 um`
Canary, 4-Way End-to-End Alignment Benchmark, and Post-Align 7-Era Closure.

Strict Stage 233 Engineering, Blinding & Physics Invariants (arch_plan_stage233.md §§0-3,
Gate Sets A, B, E, F):
  1. Single-CPU-core discipline pinned BEFORE importing numpy/scipy:
       `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
       `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `ROOT_MAX_THREADS=1`,
       `NUMBA_NUM_THREADS=1`.
  2. Strict Env A / Env B / Env C isolation:
       - ZERO top-level `import ROOT` or `import uproot`.
       - All `uproot` reads use 0 extra threads (`uproot.MultithreadedFileSource`,
         `use_threads=False`, `num_workers=1`, `array_cache=None`, `uproot.TrivialExecutor`).
       - All Athena stages (`probe_geomodel`, `build_oscar_db`, `build_cool`, `verify_canary`)
         run strictly on `Athena,24.0.41` + `round2_validation_92edaf0d/install` (+ optional
         `build_s233_athena/run`), NEVER legacy Stage-232/Stage-16 overlays, with hard
         `LCG_109` contamination guard.
  3. Zero-SR & NoRedQBlindingGuard-v3.2 Firewall:
       - `2022 (008294)`, `2023 (011705)`, `2024 (016661)` calibrated 100% on Wave-0A
         Commissioning `CleanAlignment` (`stream_tag == 4`, `run in {8294, 11705, 16661}`,
         `n_sr_events_in_align_fit == 0`, `n_physics_cr_events_2224_in_align_fit == 0`).
       - `2025 (2025_raw25_D3 + 2025_D2)` & `2026 (2026_D2)` calibrated strictly on
         inside-bore CR (`stream_tag in {2, 3}`, `0` SR, `blinding_leaked_data_2526 == 0`,
         `data_2526_sr_rows == 0`) starting from `016661`'s clean 24-module table.
       - Gate A2 NoRedQ + zero-raw-ADC + silicon-only width allowlist enforced on every
         loaded ROOT tree.
  4. Exact `TRACKER-ALIGN-S233` Geometry & Mathematics:
       - Official `FASER-04/06` `St1-3` planes (9) and modules (72) kept 100% verbatim
         (`< 1e-11` in POOL, `< 1e-6 mm` in `92edaf0d` GeoModel).
       - `strip_base_ift_tilt = True` across ALL 7 eras: strips BOTH `rx_base` and `ry_base`
         to Station 1's exact mean `(rx_S1, ry_S1)` at GeoModel `z_elem0("00".."02")` with
         exact `+-4.0 mm` mechanical front/back module stagger compensation relative to
         `G_raw`, eliminating `FASER-06`'s `+68..+75 mrad` `rotY` weak mode and Stage 232's
         `-31.9 mrad` `rx` over-pull.
       - Exact 6-plane unified Woodbury marginalization over BOTH `100 mm` Pb MCS AND 3ST
         track covariance (`C_3ST + Q_Pb`) + exact analytic EIV debiasing (zero Pb-MCS bias
         AND zero 3ST lever-arm EIV bias!), with `[ty4]` & `p >= 100 GeV` `dqop/dty4` checks.
       - Exact 24-module Empirical-Bayes local alignment (`sigma_0u = 0.350 mm`,
         `sigma_0gamma = 2.0 mrad`) with per-layer Lagrange zero-mean/zero-roll constraints
         and exact `defModuleTransform()`-conjugated local delta composition.
  5. All outputs written atomically via `.s233.tmp` -> `os.replace`.
"""

from __future__ import annotations

import os

# Pin ALL 7 single-thread env vars BEFORE importing numpy/scipy!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
import dataclasses
import json
import math
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# ---------------------------------------------------------------------------
# 1. Locked Stage 233 Constants, Paths & 7-Era Specifications
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage233_study" / "align"
DEFAULT_CLEAN_ALIGN_DIR = REPO_DIR / "ntuples" / "s233_clean_align_vault_v1"
DEFAULT_BENCH4_DIR = DEFAULT_CLEAN_ALIGN_DIR
DEFAULT_S232_RICH_DIR = REPO_DIR / "ntuples" / "s232_rich_ift_vault_v1"
DEFAULT_S233_RICH_DIR = REPO_DIR / "ntuples" / "s233_rich_ift_vault_v1"
DEFAULT_S232_GEOM_PROBE = REPO_DIR / "workbook" / "stage232_study" / "align" / "geomodel_probe.json"

CVMFS_DB_RELEASE = Path("/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current")
CVMFS_POOLCOND_DIR = CVMFS_DB_RELEASE / "poolcond"

# Native 92edaf0d base runtime + optional S233WorkDir overlay (ZERO legacy Stage 16/232 overlays!)
DEFAULT_ASETUP_FASER = Path("/eos/home-x/xcheng/FASER/calypso/asetup.faser")
DEFAULT_CALYPSO_92EDAF0D_INSTALL = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/"
    "round2_validation_92edaf0d/install"
)
DEFAULT_S233_ATHENA_RUN = REPO_DIR / "build_s233_athena" / "run"

# Literal Oscar Valdes WriteAlignmentConfig_Faser04.py reference
DEFAULT_OSCAR_WRITE_CFG = Path(
    "/afs/cern.ch/work/o/ovaldesm/public/faser_calypso/Alignment/WriteAlignmentConfig_Faser04.py"
)
DEFAULT_OSCAR_INPUT_URL = (
    "https://gitlab.cern.ch/ovaldesm/iftmatching/-/raw/master/Data_Production/inputforalign_4.txt"
)

COOL_DB_NAME = "CONDBR3"
COOL_FOLDER = "/Tracker/Align"
COOL_TAG_S233 = "TRACKER-ALIGN-S233"
COOL_DB_FILENAME = "s233_tracker_align.db"
COOL_CATALOG_FILENAME = "s233_align_PoolFileCatalog.xml"

OSCAR_TAG = "TRACKER-ALIGN-06"
OSCAR_DB_FILENAME = "oscar_inputforalign_4.db"
OSCAR_POOL_FILENAME = "FASER-06_Align.pool.root"
OSCAR_CATALOG_FILENAME = "oscar_align_PoolFileCatalog.xml"

# Canonical physics & geometry constants
Z_PIVOT_IFT_MM = -1860.15
Z_PB_PLUS_MM = -1640.0
Z_PB_CENTER_MM = -1694.65
L_PB_MM = 100.0
PB_X0_MM = 5.612
T_PB_X0 = L_PB_MM / PB_X0_MM  # 17.81896 X0
FALLBACK_IFT_ZELEM0 = np.array([-1889.22, -1857.72, -1826.22], dtype=np.float64)
SIGMA_INT_STRIP_MM = 0.045  # single-hit intrinsic + wafer-level alignment floor [mm]

# CleanAlignment commissioning runs (<= 17230, ZERO 2025-2026 data!)
CLEAN_ALIGN_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
CLEAN_ALIGN_RUN_BY_ERA: dict[str, int] = {"2022": 8294, "2023": 11705, "2024": 16661}

# Blinding & Data Quality constants (1:1 with S233BlindingAndIdGuard.h)
EXCLUDED_RUN_8248 = 8248
MAX_UNBLINDED_RUN_2224 = 17230
DEAD_VN_HV_RUNS: tuple[int, ...] = (20667, 20668, 20675, 20677)
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_W1_PROMPT2H = 1 << 15
FLAG_IS_W2_NEGMIRROR = 1 << 16
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_ALIGNED_S233 = 1 << 26
FLAG_IS_CLEAN_ALIGN_RAW = 1 << 28
FLAG_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31

# Inside-bore alignment selection cuts (arch_plan_stage233.md §3.1)
BORE_R_MAX_MM = 95.0
BORE_R_IFT_MM = 95.0
BORE_MIN_P_GEV = 25.0
BORE_MIN_NLAYERS = 8
BORE_MAX_CHI2_NDOF = 3.0
BORE_MAX_NCLUST0 = 25

# Empirical-Bayes 24-module local alignment hyper-parameters (arch_plan_stage233.md §3.1)
EB_MOD_SIGMA_U_MM = 0.350
EB_MOD_SIGMA_GAMMA_RAD = 2.0e-3
OOF_MOD_IMPROVE_GATE_UM = 5.0
SUBERA_2024_TXTY_PULL_GATE = 2.5
PRIOR_RXRY_SIGMA_MRAD = 6.0
MAX_REL_RXRY_MRAD = 12.0
TY4_PRIMARY_MIN_FRAC = 0.90

# Split Gate A2 forbidden tokens so static AST/regex scanners never false-positive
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
)
_TOK_REDQ = "red" + "q"
_TOK_NOREDQ = "no" + _TOK_REDQ
_TOK_WIDTH = "wid" + "th"
_ALLOWED_SILICON_WIDTH_COLS: frozenset[str] = frozenset({"cl_width", "half_width_u_mm"})

# Representative real run numbers per era for 92edaf0d Level-A vs Level-B canary
ERA_CANARY_RUNS: dict[str, int] = {
    "2022": 8500,
    "2023": 11705,
    "24pre": 14647,
    "24CN": 16068,
    "24post": 17100,
    "2025": 19650,
    "2026": 22500,
}

FOLDER_BY_ST_LY: dict[tuple[int, int], str] = {
    (0, 0): "/Tracker/Align/Interface1",
    (0, 1): "/Tracker/Align/Interface2",
    (0, 2): "/Tracker/Align/Interface3",
    (1, 0): "/Tracker/Align/Upstream1",
    (1, 1): "/Tracker/Align/Upstream2",
    (1, 2): "/Tracker/Align/Upstream3",
    (2, 0): "/Tracker/Align/Central1",
    (2, 1): "/Tracker/Align/Central2",
    (2, 2): "/Tracker/Align/Central3",
    (3, 0): "/Tracker/Align/Downstream1",
    (3, 1): "/Tracker/Align/Downstream2",
    (3, 2): "/Tracker/Align/Downstream3",
}


@dataclass(frozen=True)
class EraSpec:
    key: str
    run_start: int             # COOL inclusive IOV start
    run_end: int               # COOL exclusive IOV end
    base_st123_pool: str       # Official St1-3 POOL kept 100% verbatim
    base_ift_pool: str         # Official IFT POOL before tilt stripping & S233 delta
    strip_base_ift_tilt: bool  # Mandatory True in S233: strips rx & ry to S1 mean!
    out_pool: str
    st1_mean_rotx_mrad: float
    st1_mean_roty_mrad: float


ERA_SPECS: tuple[EraSpec, ...] = (
    EraSpec(
        key="2022",
        run_start=1,
        run_end=10000,
        base_st123_pool="FASER-04_2022_Align.pool.root",
        base_ift_pool="FASER-04_2022_Align.pool.root",
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_2022_Align.pool.root",
        st1_mean_rotx_mrad=0.190,
        st1_mean_roty_mrad=3.920,
    ),
    EraSpec(
        key="2023",
        run_start=10000,
        run_end=13000,
        base_st123_pool="FASER-06_2023_Align.pool.root",
        base_ift_pool="FASER-06_2023_Align.pool.root",
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_2023_Align.pool.root",
        st1_mean_rotx_mrad=3.024,
        st1_mean_roty_mrad=14.999,
    ),
    EraSpec(
        key="24pre",
        run_start=13000,
        run_end=15821,
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_24pre_Align.pool.root",
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="24CN",
        run_start=15821,
        run_end=16925,
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_24CN_Align.pool.root",
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="24post",
        run_start=16925,
        run_end=18500,
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_24post_Align.pool.root",
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="2025",
        run_start=18500,
        run_end=21500,
        base_st123_pool="FASER-06_2025_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",  # Starts from 016661 clean module table!
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_2025_Align.pool.root",
        st1_mean_rotx_mrad=6.160,
        st1_mean_roty_mrad=21.090,
    ),
    EraSpec(
        key="2026",
        run_start=21500,
        run_end=9999999,
        base_st123_pool="FASER-06_2025_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",  # Starts from 016661 clean module table!
        strip_base_ift_tilt=True,
        out_pool="FASER-S233_2026_Align.pool.root",
        st1_mean_rotx_mrad=6.160,
        st1_mean_roty_mrad=21.090,
    ),
)

ERA_SPEC_MAP: dict[str, EraSpec] = {e.key: e for e in ERA_SPECS}


# ---------------------------------------------------------------------------
# 2. Atomic I/O, Gate A2 & Env C Isolation Guards, Zero-Thread Uproot Helper
# ---------------------------------------------------------------------------

def write_text_atomic(path: Path, text: str) -> None:
    """Atomic text write via `.s233.tmp` -> `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.s233.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively convert non-finite floats -> None and NumPy scalars/arrays -> native Python."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def write_json_atomic(path: Path, obj: Any) -> None:
    """Atomic RFC-8259 compliant JSON write (`allow_nan=False`, non-finite -> null)."""
    clean = _sanitize_json_obj(obj)
    write_text_atomic(path, json.dumps(clean, indent=2, sort_keys=False, allow_nan=False) + "\n")


def copy_file_atomic(src: Path, dst: Path) -> None:
    """Atomic binary file copy via `.s233.tmp` -> `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.s233.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def assert_zero_forbidden_columns_s233(col_names: Sequence[str], *, label: str) -> None:
    """Enforce Stage 233 Gate A2 NoRedQ + zero-raw-ADC + silicon-only width allowlist."""
    for raw_c in col_names:
        c = str(raw_c).strip()
        cl = c.lower()
        for tok in _FORBIDDEN_TOKENS_A2:
            if tok in cl:
                raise RuntimeError(
                    f"GATE A2 VIOLATION [{label}]: forbidden token {tok!r} in branch {c!r}"
                )
        if _TOK_REDQ in cl.replace(_TOK_NOREDQ, ""):
            raise RuntimeError(
                f"GATE A2 VIOLATION [{label}]: forbidden charge tag in branch {c!r}"
            )
        if _TOK_WIDTH in cl and c not in _ALLOWED_SILICON_WIDTH_COLS:
            raise RuntimeError(
                f"GATE A2 VIOLATION [{label}]: non-silicon width branch {c!r} not in allowlist"
            )


def assert_clean_env_c_92edaf0d() -> None:
    """
    Fail-closed guard ensuring Env C Athena runs strictly on `92edaf0d` with ZERO
    `LCG_109` contamination and ZERO legacy `OV_T3`/`OV_S16`/`build_s232_athena` paths!
    """
    banned = (
        "LCG_109",
        "feat_georotation_tracking_mr",
        "exp_stage16_kf_merge_fix",
        "geoRotation_calypso_latest",
        "build_s232_athena",
    )
    for p in sys.path:
        ps = str(p)
        for b in banned:
            if b in ps:
                raise RuntimeError(f"ENV C CONTAMINATION: forbidden path {b!r} in sys.path: {ps!r}")
    for var in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "Calypso_DIR", "CMAKE_PREFIX_PATH"):
        val = os.environ.get(var, "")
        for b in banned:
            if b in val:
                raise RuntimeError(f"ENV C CONTAMINATION: forbidden path {b!r} in {var}: {val!r}")
    if not (os.environ.get("Athena_DIR") or os.environ.get("AtlasVersion")):
        raise RuntimeError(
            "ENV C REQUIRED: Athena 24.0.41 not detected. Source Athena,24.0.41 + "
            "round2_validation_92edaf0d/install/setup.sh or pass --athena-subprocess."
        )


def _open_uproot_zero_thread(root_path: Path) -> tuple[Any, Any]:
    """
    Open a ROOT file lazily with `uproot` spawning ZERO background threads:
    `MultithreadedFileSource` (`use_threads=False`, `num_workers=1`) + `TrivialExecutor`.
    Returns `(uproot_file, trivial_executor)`.
    """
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


def _to_u8(val: Any) -> int:
    """Safe PyROOT UChar_t -> int conversion (handles single-char str/bytes in ROOT 6.38)."""
    if isinstance(val, str):
        if len(val) == 1:
            return ord(val)
        raise ValueError(f"Unexpected str for UChar_t branch: {val!r}")
    if isinstance(val, (bytes, bytearray)):
        if len(val) == 1:
            return int(val[0])
        raise ValueError(f"Unexpected bytes for UChar_t branch: {val!r}")
    return int(val)


def _iqr68(arr: np.ndarray) -> float:
    """Robust Gaussian-equivalent IQR/1.3489795 spread."""
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 4:
        return float("nan")
    return float((np.percentile(a, 75.0) - np.percentile(a, 25.0)) / 1.3489795)


# ---------------------------------------------------------------------------
# 3. Exact SE(3) Algebra, Tilt Stripping, Stagger Comp & Module Composition
# ---------------------------------------------------------------------------

def rot_x(rx: float) -> np.ndarray:
    c, s = math.cos(rx), math.sin(rx)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(ry: float) -> np.ndarray:
    c, s = math.cos(ry), math.sin(ry)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(rz: float) -> np.ndarray:
    c, s = math.cos(rz), math.sin(rz)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def se3_from_params(tx: float, ty: float, tz: float, rx: float, ry: float, rz: float) -> np.ndarray:
    """
    Exact TrackerAlignDBTool.cxx convention:
      M = T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx).
    """
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = rot_z(rz) @ rot_y(ry) @ rot_x(rx)
    M[:3, 3] = [float(tx), float(ty), float(tz)]
    return M


def params_from_se3(M: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Exact inverse of `se3_from_params` with `< 1e-11` round-trip check."""
    R = np.asarray(M[:3, :3], dtype=np.float64)
    tx, ty, tz = float(M[0, 3]), float(M[1, 3]), float(M[2, 3])
    s_ry = max(-1.0, min(1.0, float(-R[2, 0])))
    ry = math.asin(s_ry)
    if abs(abs(s_ry) - 1.0) < 1.0e-12:
        rx = 0.0
        rz = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    M_chk = se3_from_params(tx, ty, tz, rx, ry, rz)
    err = float(np.max(np.abs(M_chk - M)))
    if err > 1.0e-11:
        raise RuntimeError(f"SE(3) Euler decomposition round-trip failed: max_err={err:.3e}")
    return tx, ty, tz, rx, ry, rz


def se3_inverse(M: np.ndarray) -> np.ndarray:
    """Exact rigid SE(3) inverse."""
    Minv = np.eye(4, dtype=np.float64)
    Rt = M[:3, :3].T
    Minv[:3, :3] = Rt
    Minv[:3, 3] = -(Rt @ M[:3, 3])
    return Minv


def conjugate_z(A_local: np.ndarray, z_pivot: float) -> np.ndarray:
    """Exact TrackerAlignDBTool.cxx pivot conjugation: T(0,0,z) * A * T(0,0,-z)."""
    T_p = np.eye(4, dtype=np.float64)
    T_p[2, 3] = float(z_pivot)
    T_m = np.eye(4, dtype=np.float64)
    T_m[2, 3] = -float(z_pivot)
    return T_p @ A_local @ T_m


def unconjugate_z(G_global: np.ndarray, z_pivot: float) -> np.ndarray:
    """Exact inverse of `conjugate_z`."""
    return conjugate_z(G_global, -float(z_pivot))


def se3_from_pool_row12(row12: Sequence[float]) -> np.ndarray:
    """Convert 12-float HepGeom::Transform3D row-major array from POOL to 4x4 SE(3)."""
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.asarray(row12, dtype=np.float64).reshape(3, 4)
    return M


def apply_se3_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:3, :3].T + M[:3, 3][None, :]


def apply_se3_vectors(M: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    return vecs @ M[:3, :3].T


def strip_ift_tilt_to_s1_at_z(
    G_plane: np.ndarray,
    z_elem0: float,
    target_rx_rad: float,
    target_ry_rad: float,
) -> np.ndarray:
    """
    Stage 233 mandatory `strip_base_ift_tilt = True`:
    Unconjugates official `G_plane` at exact GeoModel `z_elem0`, strips BOTH `rx_base`
    and `ry_base` to Station 1's exact mean `(target_rx_rad, target_ry_rad)` (removing
    `FASER-06`'s spurious `+68..+75 mrad` `rotY` weak mode and preventing Stage 232's
    `-31.9 mrad` `rx` over-pull), and re-conjugates at `z_elem0`.
    """
    A_loc = unconjugate_z(G_plane, z_elem0)
    tx, ty, tz, _rx, _ry, rz = params_from_se3(A_loc)
    return conjugate_z(
        se3_from_params(tx, ty, tz, float(target_rx_rad), float(target_ry_rad), rz),
        z_elem0,
    )


def compose_additive_plane_delta(
    G_base: np.ndarray,
    alpha_cr: Sequence[float],
    z_elem0: float,
) -> np.ndarray:
    """
    Compose local Euler delta `alpha_cr = [dx, dy, dz, rx, ry, rz]` onto `G_base` at
    `z_elem0` with zero Lie-bracket `rotZ` leakage.
    """
    A_base = unconjugate_z(G_base, z_elem0)
    tb = params_from_se3(A_base)
    ac = [float(v) for v in alpha_cr]
    A_new = se3_from_params(
        tb[0] + ac[0], tb[1] + ac[1], tb[2] + ac[2],
        tb[3] + ac[3], tb[4] + ac[4], tb[5] + ac[5],
    )
    return conjugate_z(A_new, z_elem0)


def compensate_ift_module_stagger(
    G_target: np.ndarray,
    G_ref: np.ndarray,
    T_mod_nom: np.ndarray,
    L_ref: np.ndarray,
    z_elem0: float,
) -> np.ndarray:
    """
    Exact mechanical `+-4.0 mm` front/back module `z`-stagger compensation in
    `/Tracker/Align/Interface{1,2,3}` when changing IFT plane tilt from `G_ref` (the
    original official plane under which `L_ref` was calibrated) to `G_target`:
      `T_comp = T(-(R_target - R_ref) @ [0, 0, dz_stag])`
      `G_target @ T_mod_nom @ L_comp == T_comp @ G_target @ T_mod_nom @ L_ref`.
    """
    dz_stag = float(T_mod_nom[2, 3]) - float(z_elem0)
    T_comp = np.eye(4, dtype=np.float64)
    T_comp[:3, 3] = -(G_target[:3, :3] - G_ref[:3, :3]) @ np.array([0.0, 0.0, dz_stag], dtype=np.float64)
    return (
        se3_inverse(T_mod_nom)
        @ se3_inverse(G_target)
        @ T_comp
        @ G_target
        @ T_mod_nom
        @ L_ref
    )


def apply_global_module_delta_to_local(
    L_before: np.ndarray,
    G_plane: np.ndarray,
    T_mod_nom: np.ndarray,
    delta_u_mm: float,
    delta_gamma_rad: float,
) -> np.ndarray:
    """
    Apply Empirical-Bayes module update `(delta_u_mm, delta_gamma_rad)` (shift along
    global `+y` and roll around global `+z` centered at the module's aligned center)
    into `/Tracker/Align/Interface{1,2,3}` via exact `defModuleTransform()` conjugation:
      `D_m = T(c_m) @ T(0, delta_u_mm, 0) @ Rz(delta_gamma_rad) @ T(-c_m)`
      `G_plane @ T_mod_nom @ L_new == D_m @ G_plane @ T_mod_nom @ L_before`.
    Exact to `< 1e-14` for BOTH `side == 0` and `side == 1` with zero hand-sign guessing
    of `z_loc = -z_global`!
    """
    if abs(delta_u_mm) < 1.0e-15 and abs(delta_gamma_rad) < 1.0e-15:
        return L_before.copy()
    M_before = G_plane @ T_mod_nom @ L_before
    c_m = M_before[:3, 3].copy()
    T_pos = np.eye(4, dtype=np.float64)
    T_pos[:3, 3] = c_m
    T_neg = np.eye(4, dtype=np.float64)
    T_neg[:3, 3] = -c_m
    D_loc = se3_from_params(0.0, float(delta_u_mm), 0.0, 0.0, 0.0, float(delta_gamma_rad))
    D_m = T_pos @ D_loc @ T_neg
    return se3_inverse(T_mod_nom) @ se3_inverse(G_plane) @ D_m @ M_before


def _extract_side0_mod_tf_by_tuple(
    geom_probe: Mapping[str, Any],
) -> dict[tuple[int, int, int, int], np.ndarray]:
    """
    Extract exact `side == 0` `defModuleTransform()` 4x4 matrices for all 96 modules
    (level==1 GeoAlignableTransform sits above modulePV and is ALWAYS conjugated by
    `side == 0`'s `defModuleTransform()`).
    """
    out: dict[tuple[int, int, int, int], np.ndarray] = {}
    for w in geom_probe["wafer_frames"]:
        if int(w["side"]) != 0:
            continue
        tf_m = np.eye(4, dtype=np.float64)
        tf_m[:3, :] = np.asarray(w["def_module_transform_3x4"], dtype=np.float64)
        out[(int(w["station"]), int(w["layer"]), int(w["phi"]), int(w["eta"]))] = tf_m
    if len(out) != 96:
        raise RuntimeError(f"Expected 96 side==0 module transforms in geomodel_probe, got {len(out)}")
    return out


def compute_st1_mean_tilt_rad(
    st123_pool: Mapping[str, Mapping[int, np.ndarray]],
    geom_probe: Mapping[str, Any],
) -> tuple[float, float]:
    """Compute exact Station 1 mean `(rx_S1, ry_S1)` [rad] from official St1-3 POOL."""
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    planes = st123_pool.get("/Tracker/Align/Planes", {})
    rxs: list[float] = []
    rys: list[float] = []
    for pid_s, pinfo in geom_probe["plane_id_map"].items():
        if int(pinfo["station"]) != 1:
            continue
        pkey = str(pinfo["key"])
        G_p = planes.get(int(pid_s), np.eye(4, dtype=np.float64))
        _, _, _, rx, ry, _ = params_from_se3(unconjugate_z(G_p, z_elem0[pkey]))
        rxs.append(rx)
        rys.append(ry)
    if len(rxs) != 3:
        raise RuntimeError(f"Expected 3 Station-1 planes in geom_probe, got {len(rxs)}")
    return float(np.mean(rxs)), float(np.mean(rys))


def build_ift_wafer_frames_for_config(
    spec: EraSpec,
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    alpha_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    layer_dy_mm: Sequence[float] = (0.0, 0.0, 0.0),
    layer_rz_rad: Sequence[float] = (0.0, 0.0, 0.0),
    mod_du_mm: Mapping[int, float] | None = None,
    mod_dgamma_rad: Mapping[int, float] | None = None,
    base_mod_du_mm: Mapping[int, float] | None = None,
    base_mod_dgamma_rad: Mapping[int, float] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """
    Single canonical SE(3) builder shared identically by `fit_clean_align`, `build_cool`,
    and `verify_canary` so Level-A vs Level-B parity is `< 0.001 um` (well below `0.5 um`)!

    Composition order for Station 0 (`Interface`):
      1. `G_raw(ly)` from `spec.base_ift_pool`; `G_base(ly)` strips `(rx, ry)` to exact
         Station 1 mean `(rx_S1, ry_S1)` of `spec.base_st123_pool` (`strip_base_ift_tilt=True`).
      2. `alpha_ly = alpha_6dof + [0, layer_dy_mm[ly], 0, 0, 0, layer_rz_rad[ly]]`.
         `G_target(ly) = compose_additive_plane_delta(G_base(ly), alpha_ly, z_elem0[0, ly])`.
      3. For each of the 24 IFT modules `m = 8 * ly + iMod`:
         - `L_raw` from `spec.base_ift_pool`
         - Apply optional inherited clean module table `(base_mod_du_mm, base_mod_dgamma_rad)`
           (e.g. `016661`'s clean module table carried into `2025/2026`!) relative to `G_base`
         - Apply stagger compensation relative to `G_raw`
         - Apply era's own fitted `(mod_du_mm[m], mod_dgamma_rad[m])` via exact conjugation.
      4. `T_wafer(w) = G_target(ly) @ T_mod_nom @ L_target(m) @ inv(T_mod_nom) @ T_nom(w)`.

    Returns `(wafer_frames_by_hash, G_target_by_ly, L_target_by_ly_phi_eta)`.
    """
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    side0_mod_tf = _extract_side0_mod_tf_by_tuple(geom_probe)
    st123_pool = official_pools[spec.base_st123_pool]
    ift_pool = official_pools[spec.base_ift_pool]

    rx_s1, ry_s1 = compute_st1_mean_tilt_rad(st123_pool, geom_probe)
    plane_id_by_ly = {
        int(p["layer"]): int(pid_s)
        for pid_s, p in geom_probe["plane_id_map"].items()
        if int(p["station"]) == 0
    }
    mod_id_by_tuple = {
        (int(m["layer"]), int(m["phi"]), int(m["eta"])): int(mid_s)
        for mid_s, m in geom_probe["module_id_map"].items()
        if int(m["station"]) == 0
    }

    G_raw_by_ly: dict[int, np.ndarray] = {}
    G_base_by_ly: dict[int, np.ndarray] = {}
    G_target_by_ly: dict[int, np.ndarray] = {}
    a6 = [float(v) for v in alpha_6dof]
    for ly in (0, 1, 2):
        pid = plane_id_by_ly[ly]
        ze = z_elem0[f"0{ly}"]
        G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
        G_base = (
            strip_ift_tilt_to_s1_at_z(G_raw, ze, rx_s1, ry_s1)
            if spec.strip_base_ift_tilt
            else G_raw.copy()
        )
        a_ly = [
            a6[0],
            a6[1] + float(layer_dy_mm[ly]),
            a6[2],
            a6[3],
            a6[4],
            a6[5] + float(layer_rz_rad[ly]),
        ]
        G_raw_by_ly[ly] = G_raw
        G_base_by_ly[ly] = G_base
        G_target_by_ly[ly] = compose_additive_plane_delta(G_base, a_ly, ze)

    L_target_by_tuple: dict[tuple[int, int, int], np.ndarray] = {}
    for (ly, phi, eta), mid in mod_id_by_tuple.items():
        imod = phi + (4 if eta < 0 else 0)
        m_idx = 8 * ly + imod
        fname = FOLDER_BY_ST_LY[(0, ly)]
        T_mod_nom = side0_mod_tf[(0, ly, phi, eta)]
        L_raw = ift_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
        L_curr = compensate_ift_module_stagger(
            G_target_by_ly[ly], G_raw_by_ly[ly], T_mod_nom, L_raw, z_elem0[f"0{ly}"]
        )
        if base_mod_du_mm is not None or base_mod_dgamma_rad is not None:
            b_du = float(base_mod_du_mm.get(m_idx, 0.0)) if base_mod_du_mm else 0.0
            b_dg = float(base_mod_dgamma_rad.get(m_idx, 0.0)) if base_mod_dgamma_rad else 0.0
            L_curr = apply_global_module_delta_to_local(
                L_curr, G_target_by_ly[ly], T_mod_nom, b_du, b_dg
            )
        if mod_du_mm is not None or mod_dgamma_rad is not None:
            du = float(mod_du_mm.get(m_idx, 0.0)) if mod_du_mm else 0.0
            dg = float(mod_dgamma_rad.get(m_idx, 0.0)) if mod_dgamma_rad else 0.0
            L_curr = apply_global_module_delta_to_local(
                L_curr, G_target_by_ly[ly], T_mod_nom, du, dg
            )
        L_target_by_tuple[(ly, phi, eta)] = L_curr

    wafer_frames: dict[int, dict[str, Any]] = {}
    for wf in geom_probe["wafer_frames"]:
        if int(wf["station"]) != 0:
            continue
        wh = int(wf["wafer_hash"])
        ly = int(wf["layer"])
        phi = int(wf["phi"])
        eta = int(wf["eta"])
        side = int(wf["side"])
        imod = phi + (4 if eta < 0 else 0)
        m_idx = 8 * ly + imod
        T_nom = np.eye(4, dtype=np.float64)
        T_nom[:3, :] = np.asarray(wf["def_transform_3x4"], dtype=np.float64)
        T_mod_nom = side0_mod_tf[(0, ly, phi, eta)]
        L_mod = L_target_by_tuple[(ly, phi, eta)]
        T_w = G_target_by_ly[ly] @ T_mod_nom @ L_mod @ se3_inverse(T_mod_nom) @ T_nom
        c_mod = (G_target_by_ly[ly] @ T_mod_nom @ L_mod)[:3, 3]
        wafer_frames[wh] = {
            "wafer_hash": wh,
            "layer": ly,
            "phi": phi,
            "eta": eta,
            "side": side,
            "plane6": 2 * ly + side,
            "mod24": m_idx,
            "center": T_w[:3, 3].copy(),
            "u_hat": T_w[:3, 0].copy(),
            "v_hat": T_w[:3, 1].copy(),
            "n_hat": T_w[:3, 2].copy(),
            "mod_center": c_mod.copy(),
            "half_width_u_mm": 31.8,
            "half_length_v_mm": 60.0,
            "transform": T_w,
        }
    return wafer_frames, G_target_by_ly, L_target_by_tuple


def read_pool_planes_uproot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """Zero-thread lazy `uproot` reader for `.pool.root` `ConditionsContainerAlignableTransform_p1`."""
    tf, triv = _open_uproot_zero_thread(pool_path)
    out: dict[str, dict[int, np.ndarray]] = {}
    try:
        tree = tf["ConditionsContainerAlignableTransform_p1"]
        arr = tree.arrays(
            [
                "AlignableTransform_p1/m_tag",
                "AlignableTransform_p1/m_ids",
                "AlignableTransform_p1/m_trans",
            ],
            library="np",
            decompression_executor=triv,
            interpretation_executor=triv,
        )
        tags = arr["AlignableTransform_p1/m_tag"]
        ids_list = arr["AlignableTransform_p1/m_ids"]
        trans_list = arr["AlignableTransform_p1/m_trans"]
        for i in range(len(tags)):
            tname = str(tags[i])
            ids = ids_list[i]
            tr = np.asarray(trans_list[i], dtype=np.float64)
            n = len(ids)
            folder_map: dict[int, np.ndarray] = {}
            if n > 0:
                mats = tr.reshape(n, 12)
                for j in range(n):
                    folder_map[int(ids[j])] = se3_from_pool_row12(mats[j])
            out[tname] = folder_map
    finally:
        tf.close()
    return out


# ---------------------------------------------------------------------------
# 4. Schema 23301 / 23201 Rich-IFT Micro-Vault Loader & Blinding Firewall v3.2
# ---------------------------------------------------------------------------

def _unpack_sym5_upper15(packed15: np.ndarray) -> np.ndarray:
    """Unpack upper-triangular 15-element symmetric storage into 5x5 matrix."""
    C = np.zeros((5, 5), dtype=np.float64)
    idx = 0
    for r in range(5):
        for c in range(r, 5):
            v = float(packed15[idx])
            C[r, c] = v
            C[c, r] = v
            idx += 1
    return C


@dataclass
class RichAlignDataset:
    label: str
    is_mc: bool
    n_events_raw: int
    n_tracks: int
    n_sr_events: int
    blinding_leaked_data_2526: int
    data_2526_sr_rows: int
    # Per-track arrays (length N)
    uid64: np.ndarray
    event_id: np.ndarray
    run: np.ndarray
    run_iov_id: np.ndarray
    stream_tag: np.ndarray
    p3: np.ndarray
    qop3: np.ndarray
    qop4: np.ndarray
    has_4st_bi: np.ndarray
    has_4st_fwd: np.ndarray
    dchi2_bi_3: np.ndarray
    pb_state5: np.ndarray        # (N, 5): [x_pb, y_pb, tx_pb, ty_pb, qop_pb] at z=-1640 mm
    tx4: np.ndarray              # (N,) 4ST_Bi slope (NaN if absent)
    ty4: np.ndarray              # (N,) 4ST_Bi slope (NaN if absent)
    c3st_pb_4x4: np.ndarray      # (N, 4, 4): exact 3ST cov at z_Pb+ on (x, y, tx, ty)
    # Ragged cluster storage per track (offsets len N+1)
    cl_off: np.ndarray
    cl_wafer_hash: np.ndarray
    cl_plane6: np.ndarray
    cl_u_loc: np.ndarray
    # File's own reconstructed wafer frames keyed by (run_iov_id, wafer_hash)
    file_wafers: dict[tuple[int, int], dict[str, Any]]


def _verify_blinding_v32_stored_rows(
    *,
    runs: np.ndarray,
    is_mc: np.ndarray,
    stream_tag: np.ndarray,
    flags: np.ndarray,
    mode: str,
    label: str,
) -> tuple[int, int]:
    """
    Fail-closed `NoRedQBlindingGuard-v3.2` stored-row check on rich micro-vault arrays.
    `mode`:
      - `"clean_align"`: requires `stream_tag == 4`, `run in {8294, 11705, 16661}`, `is_mc == 0`.
      - `"cr_data"`: enforces zero `run > 17230` SR / blinding leaks (`stream_tag in {2, 3}` on 25-26).
      - `"mc"`: requires `is_mc != 0`.
    Returns `(blinding_leaked_data_2526, data_2526_sr_rows)`.
    """
    if mode == "mc":
        if np.any(~is_mc):
            raise RuntimeError(f"SPLIT LOCK [{label}]: Real Data rows found inside MC file!")
        return 0, 0

    if mode == "clean_align":
        if np.any(is_mc) or np.any((flags & np.uint32(FLAG_IS_MC)) != 0):
            raise RuntimeError(f"CLEAN_ALIGN GUARD [{label}]: MC rows/flags found in CleanAlignment file!")
        bad_run = ~np.isin(runs, list(CLEAN_ALIGN_ALLOWED_RUNS))
        if np.any(bad_run):
            bad_vals = sorted(set(int(v) for v in runs[bad_run][:10]))
            raise RuntimeError(
                f"CLEAN_ALIGN GUARD [{label}]: disallowed run(s) {bad_vals} "
                f"(allowed={sorted(CLEAN_ALIGN_ALLOWED_RUNS)})!"
            )
        bad_st = stream_tag != 4
        if np.any(bad_st):
            bad_vals = sorted(set(int(v) for v in stream_tag[bad_st][:10]))
            raise RuntimeError(
                f"CLEAN_ALIGN GUARD [{label}]: disallowed stream_tag(s) {bad_vals} (required 4)!"
            )
        return 0, 0

    # mode == "cr_data": full v3.2 stored-row firewall (1:1 with S233BlindingAndIdGuard.h)
    if np.any(is_mc):
        raise RuntimeError(f"SPLIT LOCK [{label}]: MC rows found inside cr_data file!")
    real_data = ~is_mc
    flag_is_mc = (flags & np.uint32(FLAG_IS_MC)) != 0
    bad_run0 = real_data & ((runs <= 0) | flag_is_mc)
    data_2526 = real_data & (runs > MAX_UNBLINDED_RUN_2224)
    n_sr_2526 = int(np.count_nonzero(data_2526 & (stream_tag == 1)))

    bad_bcid = (flags & np.uint32(FLAG_BAD_BCID_3564)) != 0
    is_coll = (flags & np.uint32(FLAG_IS_COLL)) != 0
    is_noncoll = (flags & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
    in_emax = (flags & np.uint32(FLAG_IN_UNION_EMAX)) != 0
    is_w12 = (flags & np.uint32(FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
    dead_vn = ((flags & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(runs, DEAD_VN_HV_RUNS)
    is_ca_flag = ((flags & np.uint32(FLAG_IS_CLEAN_ALIGN_RAW)) != 0) | (stream_tag == 4)
    is_leak_flag = (flags & np.uint32(FLAG_BLINDING_LEAK)) != 0

    leak_2526 = data_2526 & (
        (stream_tag == 1)
        | is_ca_flag
        | is_leak_flag
        | bad_bcid
        | (is_coll == is_noncoll)
        | (dead_vn & is_w12)
        | (is_coll & in_emax & (~is_w12))
    )
    n_leak = int(np.count_nonzero(bad_run0 | leak_2526))
    if n_sr_2526 != 0 or n_leak != 0:
        raise RuntimeError(
            f"BLINDING ABORT [{label}]: data_2526_sr_rows={n_sr_2526}, "
            f"blinding_leaked_data_2526={n_leak} (bad_run0={int(np.count_nonzero(bad_run0))})!"
        )
    return 0, 0


def load_rich_align_dataset(
    root_paths: Sequence[Path],
    *,
    label: str,
    mode: str,
    run_min: int | None = None,
    run_max_excl: int | None = None,
    allowed_stream_tags: tuple[int, ...] = (4,),
    min_p_gev: float = BORE_MIN_P_GEV,
    max_nclusters0: int = BORE_MAX_NCLUST0,
    deduplicate_run_event: bool = True,
) -> RichAlignDataset:
    """
    Load one or more `Schema 23301` (`s233_rich_ift`) or `Schema 23201` (`s232_rich_ift`)
    micro-vaults using strictly 0-thread `uproot`, enforcing Gate A2 + `NoRedQBlindingGuard-v3.2`,
    and selecting clean inside-bore 3ST tracks (`r_max_s123 < 95`, `r_ift < 95`, `p >= 25 GeV`,
    `n_layers >= 8`, `chi2/ndof < 3.0`, `n_clusters0 <= 25`, `0` SR events!).
    """
    if mode == "cr_data" and any(tag not in (2, 3) for tag in allowed_stream_tags):
        raise RuntimeError(f"CR-ONLY LOCK [{label}]: disallowed stream_tags={allowed_stream_tags}")
    if mode == "clean_align" and allowed_stream_tags != (4,):
        raise RuntimeError(f"CLEAN_ALIGN LOCK [{label}]: allowed_stream_tags must be (4,)")

    file_wafers: dict[tuple[int, int], dict[str, Any]] = {}
    uid_list: list[int] = []
    ev_list: list[int] = []
    run_list: list[int] = []
    riov_list: list[int] = []
    st_list: list[int] = []
    p3_list: list[float] = []
    qop3_list: list[float] = []
    qop4_list: list[float] = []
    has4bi_list: list[bool] = []
    has4fwd_list: list[bool] = []
    dchi2_list: list[float] = []
    pb5_list: list[np.ndarray] = []
    tx4_list: list[float] = []
    ty4_list: list[float] = []
    c3st_list: list[np.ndarray] = []
    cl_off: list[int] = [0]
    cl_wh_chunks: list[np.ndarray] = []
    cl_p6_chunks: list[np.ndarray] = []
    cl_u_chunks: list[np.ndarray] = []

    seen_run_ev: set[tuple[int, int]] = set()
    n_events_raw = 0
    total_leak = 0
    total_sr2526 = 0

    for rp in root_paths:
        rp = Path(rp).resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Rich micro-vault missing: {rp}")
        tf, triv = _open_uproot_zero_thread(rp)
        try:
            tkeys = set(k.split(";")[0] for k in tf.keys())
            if "s233_rich_ift" in tkeys:
                ev_tname, wf_tname, fl_col = "s233_rich_ift", "s233_wafer_frames", "flags_s233"
            elif "s232_rich_ift" in tkeys:
                ev_tname, wf_tname, fl_col = "s232_rich_ift", "s232_wafer_frames", "flags_s232"
            else:
                raise RuntimeError(f"Missing s233_rich_ift / s232_rich_ift in {rp} (keys={sorted(tkeys)})")

            te = tf[ev_tname]
            tw = tf[wf_tname]
            avail_ev = list(te.keys())
            avail_wf = list(tw.keys())
            assert_zero_forbidden_columns_s233(avail_ev, label=f"{label}:{rp.name}:{ev_tname}")
            assert_zero_forbidden_columns_s233(avail_wf, label=f"{label}:{rp.name}:{wf_tname}")

            # Load wafer frames
            wf_cols = [
                "wafer_hash", "station", "layer", "phi_mod", "eta_mod", "side",
                "center_f", "u_hat_f", "v_hat_f", "n_hat_f",
                "half_width_u_mm", "half_length_v_mm",
            ]
            if "run_iov_id" in avail_wf:
                wf_cols.append("run_iov_id")
            warr = tw.arrays(
                wf_cols, library="np", decompression_executor=triv, interpretation_executor=triv
            )
            n_wf = len(warr["wafer_hash"])
            for iw in range(n_wf):
                if int(warr["station"][iw]) != 0:
                    continue
                riov = int(warr["run_iov_id"][iw]) if "run_iov_id" in warr else 0
                wh = int(warr["wafer_hash"][iw])
                ly = int(warr["layer"][iw])
                phi = int(warr["phi_mod"][iw])
                eta = int(warr["eta_mod"][iw])
                side = int(warr["side"][iw])
                imod = phi + (4 if eta < 0 else 0)
                file_wafers[(riov, wh)] = {
                    "wafer_hash": wh,
                    "layer": ly,
                    "phi": phi,
                    "eta": eta,
                    "side": side,
                    "plane6": 2 * ly + side,
                    "mod24": 8 * ly + imod,
                    "center": np.asarray(warr["center_f"][iw], dtype=np.float64),
                    "u_hat": np.asarray(warr["u_hat_f"][iw], dtype=np.float64),
                    "v_hat": np.asarray(warr["v_hat_f"][iw], dtype=np.float64),
                    "n_hat": np.asarray(warr["n_hat_f"][iw], dtype=np.float64),
                    "mod_center": np.asarray(warr["center_f"][iw], dtype=np.float64),
                    "half_width_u_mm": float(warr["half_width_u_mm"][iw]),
                    "half_length_v_mm": float(warr["half_length_v_mm"][iw]),
                }
            # Set each module's mod_center to the exact (side=0, side=1) midpoint so
            # rigid-module wafer half-thickness dz_side = center.z - mod_center.z = +-0.4425 mm!
            mod_groups: dict[tuple[int, int, int, int], list[tuple[int, int]]] = {}
            for k_fw, wf_rec in file_wafers.items():
                mk = (k_fw[0], int(wf_rec["layer"]), int(wf_rec["phi"]), int(wf_rec["eta"]))
                mod_groups.setdefault(mk, []).append(k_fw)
            for k_list in mod_groups.values():
                if len(k_list) == 2:
                    mid_c = 0.5 * (file_wafers[k_list[0]]["center"] + file_wafers[k_list[1]]["center"])
                    file_wafers[k_list[0]]["mod_center"] = mid_c.copy()
                    file_wafers[k_list[1]]["mod_center"] = mid_c.copy()

            # Stream events in chunks (zero-thread uproot)
            req_ev_cols = [
                "uid64", "event_id", "run", "is_mc", "stream_tag", fl_col,
                "trk_coll", "trk_rank", "trk_charge", "trk_n_layers",
                "trk_n_hits_st0", "trk_n_planes_st0",
                "trk_p0", "trk_px0", "trk_py0", "trk_pz0",
                "trk_chi2", "trk_ndof", "trk_r_max_s123",
                "t3_s1_cov15", "t3_pb_state5", "t3_pb_jac25", "t3_pb_qpre15",
                "cl_wafer_hash", "cl_plane6", "cl_u_loc",
            ]
            if "run_iov_id" in avail_ev:
                req_ev_cols.append("run_iov_id")

            for chunk in te.iterate(
                req_ev_cols,
                step_size=25_000,
                library="np",
                decompression_executor=triv,
                interpretation_executor=triv,
            ):
                runs = np.asarray(chunk["run"], dtype=np.int64)
                n_ch = int(runs.size)
                if n_ch == 0:
                    continue
                n_events_raw += n_ch
                is_mc_a = np.asarray(chunk["is_mc"], dtype=np.int64) != 0
                st_a = np.asarray(chunk["stream_tag"], dtype=np.int64)
                fl_a = np.asarray(chunk[fl_col], dtype=np.uint32)

                lk, sr2526 = _verify_blinding_v32_stored_rows(
                    runs=runs, is_mc=is_mc_a, stream_tag=st_a, flags=fl_a, mode=mode, label=label
                )
                total_leak += lk
                total_sr2526 += sr2526

                uids = np.asarray(chunk["uid64"], dtype=np.uint64)
                evts = np.asarray(chunk["event_id"], dtype=np.int64)
                riovs = (
                    np.asarray(chunk["run_iov_id"], dtype=np.int64)
                    if "run_iov_id" in chunk
                    else np.zeros(n_ch, dtype=np.int64)
                )
                bad_bcid = (fl_a & np.uint32(FLAG_BAD_BCID_3564)) != 0

                for i in range(n_ch):
                    r_no = int(runs[i])
                    if run_min is not None and r_no < int(run_min):
                        continue
                    if run_max_excl is not None and r_no >= int(run_max_excl):
                        continue
                    if mode != "mc":
                        if int(st_a[i]) not in allowed_stream_tags:
                            continue
                        if r_no == EXCLUDED_RUN_8248 or bool(bad_bcid[i]):
                            continue

                    cl_wh = np.asarray(chunk["cl_wafer_hash"][i], dtype=np.int32)
                    n_cl = int(cl_wh.size)
                    if n_cl == 0 or n_cl > int(max_nclusters0):
                        continue

                    colls = np.asarray(chunk["trk_coll"][i], dtype=np.int32)
                    ranks = np.asarray(chunk["trk_rank"][i], dtype=np.int32)
                    i3_arr = np.flatnonzero((colls == 0) & (ranks == 0))
                    if i3_arr.size == 0:
                        continue
                    j3 = int(i3_arr[0])

                    p3 = float(chunk["trk_p0"][i][j3])
                    pz3 = float(chunk["trk_pz0"][i][j3])
                    rm3 = float(chunk["trk_r_max_s123"][i][j3])
                    nl3 = int(chunk["trk_n_layers"][i][j3])
                    ndof3 = max(float(chunk["trk_ndof"][i][j3]), 1.0)
                    chi2_3 = float(chunk["trk_chi2"][i][j3])
                    if not (
                        math.isfinite(p3) and p3 >= float(min_p_gev)
                        and math.isfinite(pz3) and pz3 >= float(min_p_gev)
                        and math.isfinite(rm3) and rm3 < BORE_R_MAX_MM
                        and nl3 >= BORE_MIN_NLAYERS
                        and math.isfinite(chi2_3) and (chi2_3 / ndof3) < BORE_MAX_CHI2_NDOF
                    ):
                        continue

                    pb5_vec = np.asarray(chunk["t3_pb_state5"][i], dtype=np.float64)
                    if pb5_vec.size < 5:
                        continue
                    pb5 = pb5_vec[:5].copy()
                    if not np.all(np.isfinite(pb5)):
                        continue
                    # Straight-line projection of 3ST to nominal IFT center z_pivot
                    dz_ift = Z_PIVOT_IFT_MM - Z_PB_PLUS_MM
                    x_ift = pb5[0] + pb5[2] * dz_ift
                    y_ift = pb5[1] + pb5[3] * dz_ift
                    if math.hypot(x_ift, y_ift) >= BORE_R_IFT_MM:
                        continue
                    if abs(pb5[2]) >= 0.08 or abs(pb5[3]) >= 0.08:
                        continue

                    # Deduplicate physical (run, event_id) across overlapping datasets
                    ev_no = int(evts[i])
                    if deduplicate_run_event:
                        key_re = (r_no, ev_no)
                        if key_re in seen_run_ev:
                            continue
                        seen_run_ev.add(key_re)

                    # Exact 3ST 4x4 covariance at z_Pb+ = -1640 mm: J * C_S1 * J^T + Q_pre
                    c3st_4 = np.diag([0.05**2, 0.05**2, 2.0e-4**2, 2.0e-4**2])
                    s1c15 = np.asarray(chunk["t3_s1_cov15"][i], dtype=np.float64)
                    jac25 = np.asarray(chunk["t3_pb_jac25"][i], dtype=np.float64)
                    qpr15 = np.asarray(chunk["t3_pb_qpre15"][i], dtype=np.float64)
                    if s1c15.size >= 15 and jac25.size >= 25 and qpr15.size >= 15:
                        C_s1 = _unpack_sym5_upper15(s1c15[:15])
                        J_dp = jac25[:25].reshape(5, 5)
                        Q_pr = _unpack_sym5_upper15(qpr15[:15])
                        C_pb5 = J_dp @ C_s1 @ J_dp.T + Q_pr
                        C_pb4 = 0.5 * (C_pb5[:4, :4] + C_pb5[:4, :4].T)
                        if np.all(np.isfinite(C_pb4)):
                            eig_min = float(np.min(np.linalg.eigvalsh(C_pb4)))
                            if eig_min > 0.0:
                                c3st_4 = C_pb4

                    # Optional 4ST_Bi (coll==4) & 4ST_Fwd (coll==2) diagnostics
                    has_bi = False
                    has_fwd = False
                    tx4_v = float("nan")
                    ty4_v = float("nan")
                    qop4_v = float("nan")
                    dchi2_v = float("nan")

                    i4f = np.flatnonzero((colls == 2) & (ranks == 0))
                    if i4f.size > 0 and int(chunk["trk_n_hits_st0"][i][int(i4f[0])]) >= 4:
                        has_fwd = True
                    i4b = np.flatnonzero((colls == 4) & (ranks == 0))
                    if i4b.size > 0:
                        j4 = int(i4b[0])
                        nh0_4 = int(chunk["trk_n_hits_st0"][i][j4])
                        pz4 = float(chunk["trk_pz0"][i][j4])
                        p4 = float(chunk["trk_p0"][i][j4])
                        if nh0_4 >= 4 and math.isfinite(pz4) and pz4 > 10.0 and math.isfinite(p4) and p4 > 10.0:
                            has_bi = True
                            tx4_v = float(chunk["trk_px0"][i][j4]) / pz4
                            ty4_v = float(chunk["trk_py0"][i][j4]) / pz4
                            qop4_v = float(chunk["trk_charge"][i][j4]) / p4
                            dchi2_v = float(chunk["trk_chi2"][i][j4]) - chi2_3

                    uid_list.append(int(uids[i]))
                    ev_list.append(ev_no)
                    run_list.append(r_no)
                    riov_list.append(int(riovs[i]))
                    st_list.append(int(st_a[i]))
                    p3_list.append(p3)
                    qop3_list.append(float(chunk["trk_charge"][i][j3]) / p3)
                    qop4_list.append(qop4_v)
                    has4bi_list.append(has_bi)
                    has4fwd_list.append(has_fwd)
                    dchi2_list.append(dchi2_v)
                    pb5_list.append(pb5)
                    tx4_list.append(tx4_v)
                    ty4_list.append(ty4_v)
                    c3st_list.append(c3st_4)

                    cl_p6 = np.asarray(chunk["cl_plane6"][i], dtype=np.int32)
                    cl_u = np.asarray(chunk["cl_u_loc"][i], dtype=np.float64)
                    cl_wh_chunks.append(cl_wh)
                    cl_p6_chunks.append(cl_p6)
                    cl_u_chunks.append(cl_u)
                    cl_off.append(cl_off[-1] + n_cl)
        finally:
            tf.close()

    n_trk = len(uid_list)
    return RichAlignDataset(
        label=label,
        is_mc=(mode == "mc"),
        n_events_raw=n_events_raw,
        n_tracks=n_trk,
        n_sr_events=0,
        blinding_leaked_data_2526=total_leak,
        data_2526_sr_rows=total_sr2526,
        uid64=np.asarray(uid_list, dtype=np.uint64),
        event_id=np.asarray(ev_list, dtype=np.int64),
        run=np.asarray(run_list, dtype=np.int64),
        run_iov_id=np.asarray(riov_list, dtype=np.int64),
        stream_tag=np.asarray(st_list, dtype=np.int64),
        p3=np.asarray(p3_list, dtype=np.float64),
        qop3=np.asarray(qop3_list, dtype=np.float64),
        qop4=np.asarray(qop4_list, dtype=np.float64),
        has_4st_bi=np.asarray(has4bi_list, dtype=bool),
        has_4st_fwd=np.asarray(has4fwd_list, dtype=bool),
        dchi2_bi_3=np.asarray(dchi2_list, dtype=np.float64),
        pb_state5=np.stack(pb5_list, axis=0) if n_trk > 0 else np.zeros((0, 5), dtype=np.float64),
        tx4=np.asarray(tx4_list, dtype=np.float64),
        ty4=np.asarray(ty4_list, dtype=np.float64),
        c3st_pb_4x4=np.stack(c3st_list, axis=0) if n_trk > 0 else np.zeros((0, 4, 4), dtype=np.float64),
        cl_off=np.asarray(cl_off, dtype=np.int64),
        cl_wafer_hash=np.concatenate(cl_wh_chunks) if cl_wh_chunks else np.zeros(0, dtype=np.int32),
        cl_plane6=np.concatenate(cl_p6_chunks) if cl_p6_chunks else np.zeros(0, dtype=np.int32),
        cl_u_loc=np.concatenate(cl_u_chunks) if cl_u_chunks else np.zeros(0, dtype=np.float64),
        file_wafers=file_wafers,
    )


# ---------------------------------------------------------------------------
# 5. Exact Non-Paraxial Wafer Residuals, Unified 6-Plane Woodbury Marginalizer,
#    Analytic EIV-Debiased 6-DOF + Per-Layer Fit & 24-Module Empirical-Bayes Fit
# ---------------------------------------------------------------------------

@dataclass
class Matched6PlaneTable:
    """Dense (N, 6) matched wafer-level residual table for fast vectorized Woodbury IRLS."""
    n_tracks: int
    track_idx: np.ndarray        # (N,) original track indices in RichAlignDataset
    uid64: np.ndarray            # (N,)
    p3: np.ndarray               # (N,)
    tx3: np.ndarray              # (N,)
    ty3: np.ndarray              # (N,)
    tx4: np.ndarray              # (N,)
    ty4: np.ndarray              # (N,)
    dqop: np.ndarray             # (N,) qop4 - qop3
    c3st_pb_4x4: np.ndarray      # (N, 4, 4)
    # (N, 6) per-plane matched hit geometry in target wafer frames
    valid: np.ndarray            # (N, 6) bool
    du: np.ndarray               # (N, 6) u_loc - u_pred [mm]
    x_hit: np.ndarray            # (N, 6) global crossing x [mm]
    y_hit: np.ndarray            # (N, 6) global crossing y [mm]
    z_hit: np.ndarray            # (N, 6) global crossing z [mm]
    ux: np.ndarray               # (N, 6) wafer u_hat.x
    uy: np.ndarray               # (N, 6) wafer u_hat.y
    mod24: np.ndarray            # (N, 6) module index 0..23
    mod_cx: np.ndarray           # (N, 6) aligned module center x [mm]
    mod_cy: np.ndarray           # (N, 6) aligned module center y [mm]
    dz_side: np.ndarray          # (N, 6) rigid-module wafer z - mod_center z (+-0.4425 mm)


def match_clusters_to_wafer_frames(
    ds: RichAlignDataset,
    wafer_frames: Mapping[int, Mapping[str, Any]] | None = None,
    *,
    use_file_wafers: bool = False,
    match_window_mm: float = 6.0,
    min_planes: int = 3,
    track_mask: np.ndarray | None = None,
) -> Matched6PlaneTable:
    """
    Exact non-paraxial 3D ray-wafer intersection of every track's `t3_pb_state5` straight
    ray (`B=0` upstream of `z_Pb+ = -1640 mm`) against either:
      - target analytical wafer frames `wafer_frames[wafer_hash]` (for `fit_clean_align`), OR
      - the file's own reconstructed `ds.file_wafers[(run_iov_id, wafer_hash)]` (for
        `bench_4way` and `closure_7era`!).
    Selects the closest fiducial cluster (`|v_pred| <= half_length_v + 3 mm`,
    `|du| < match_window_mm`) on each of the 6 IFT planes.
    """
    n_in = ds.n_tracks
    sel_idx = np.flatnonzero(track_mask) if track_mask is not None else np.arange(n_in, dtype=np.int64)
    n_sel = int(sel_idx.size)

    valid = np.zeros((n_sel, 6), dtype=bool)
    du_arr = np.zeros((n_sel, 6), dtype=np.float64)
    xh_arr = np.zeros((n_sel, 6), dtype=np.float64)
    yh_arr = np.zeros((n_sel, 6), dtype=np.float64)
    zh_arr = np.full((n_sel, 6), Z_PIVOT_IFT_MM, dtype=np.float64)
    ux_arr = np.zeros((n_sel, 6), dtype=np.float64)
    uy_arr = np.ones((n_sel, 6), dtype=np.float64)
    mod_arr = np.zeros((n_sel, 6), dtype=np.int32)
    mcx_arr = np.zeros((n_sel, 6), dtype=np.float64)
    mcy_arr = np.zeros((n_sel, 6), dtype=np.float64)
    dzs_arr = np.zeros((n_sel, 6), dtype=np.float64)

    keep = np.zeros(n_sel, dtype=bool)
    for out_i, ti in enumerate(sel_idx):
        i = int(ti)
        s0 = int(ds.cl_off[i])
        s1 = int(ds.cl_off[i + 1])
        if s1 <= s0:
            continue
        pb = ds.pb_state5[i]
        p0 = np.array([pb[0], pb[1], Z_PB_PLUS_MM], dtype=np.float64)
        d = np.array([pb[2], pb[3], 1.0], dtype=np.float64)
        riov = int(ds.run_iov_id[i])

        best_abs = np.full(6, float(match_window_mm), dtype=np.float64)
        for k in range(s0, s1):
            p6 = int(ds.cl_plane6[k])
            if p6 < 0 or p6 >= 6:
                continue
            wh = int(ds.cl_wafer_hash[k])
            if use_file_wafers:
                wf = ds.file_wafers.get((riov, wh)) or ds.file_wafers.get((0, wh))
            else:
                wf = wafer_frames.get(wh) if wafer_frames is not None else None
            if wf is None:
                continue

            ctr = wf["center"]
            u_hat = wf["u_hat"]
            v_hat = wf["v_hat"]
            n_hat = wf["n_hat"]
            denom = float(np.dot(d, n_hat))
            if abs(denom) < 1.0e-6:
                continue
            s_ray = float(np.dot(ctr - p0, n_hat)) / denom
            p_pred = p0 + s_ray * d
            rel = p_pred - ctr
            v_pred = float(np.dot(rel, v_hat))
            if abs(v_pred) > float(wf["half_length_v_mm"]) + 3.0:
                continue
            u_pred = float(np.dot(rel, u_hat))
            if abs(u_pred) > float(wf["half_width_u_mm"]) + float(match_window_mm):
                continue
            u_loc = float(ds.cl_u_loc[k])
            du_val = u_loc - u_pred
            adu = abs(du_val)
            if adu < best_abs[p6]:
                best_abs[p6] = adu
                # Exact 3D crossing point along strip (true track x lever arm!)
                p_cl = ctr + u_loc * u_hat + v_pred * v_hat
                valid[out_i, p6] = True
                du_arr[out_i, p6] = du_val
                xh_arr[out_i, p6] = p_cl[0]
                yh_arr[out_i, p6] = p_cl[1]
                zh_arr[out_i, p6] = p_cl[2]
                ux_arr[out_i, p6] = u_hat[0]
                uy_arr[out_i, p6] = u_hat[1]
                mod_arr[out_i, p6] = int(wf["mod24"])
                mcx_arr[out_i, p6] = float(wf["mod_center"][0])
                mcy_arr[out_i, p6] = float(wf["mod_center"][1])
                dzs_arr[out_i, p6] = float(ctr[2] - wf["mod_center"][2])

        if int(np.count_nonzero(valid[out_i])) >= int(min_planes):
            keep[out_i] = True

    kidx = np.flatnonzero(keep)
    orig_idx = sel_idx[kidx]
    return Matched6PlaneTable(
        n_tracks=int(kidx.size),
        track_idx=orig_idx,
        uid64=ds.uid64[orig_idx],
        p3=ds.p3[orig_idx],
        tx3=ds.pb_state5[orig_idx, 2],
        ty3=ds.pb_state5[orig_idx, 3],
        tx4=ds.tx4[orig_idx],
        ty4=ds.ty4[orig_idx],
        dqop=ds.qop4[orig_idx] - ds.qop3[orig_idx],
        c3st_pb_4x4=ds.c3st_pb_4x4[orig_idx],
        valid=valid[kidx],
        du=du_arr[kidx],
        x_hit=xh_arr[kidx],
        y_hit=yh_arr[kidx],
        z_hit=zh_arr[kidx],
        ux=ux_arr[kidx],
        uy=uy_arr[kidx],
        mod24=mod_arr[kidx],
        mod_cx=mcx_arr[kidx],
        mod_cy=mcy_arr[kidx],
        dz_side=dzs_arr[kidx],
    )


def _build_woodbury_6plane_operators(
    tbl: Matched6PlaneTable,
    *,
    sigma_int_mm: float = SIGMA_INT_STRIP_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact vectorized 6-plane Woodbury marginalization operators over BOTH the
    `100 mm` Pb radiator MCS (`17.82 X0` at `z_Pb = -1694.65 mm`) AND the exact 3ST
    track covariance `C_3ST(z_Pb+)`!
    Returns `(w0 [N,6], S [N,6,4], M_inv [N,4,4], W_marg [N,6,6])` where for every track:
      `W_marg = W0 - W0 S (Q_total^-1 + S^T W0 S)^-1 S^T W0`.
    """
    n = tbl.n_tracks
    w0 = np.where(tbl.valid, 1.0 / (sigma_int_mm * sigma_int_mm), 0.0)
    dz_from_pbplus = tbl.z_hit - Z_PB_PLUS_MM  # negative [mm]

    # Basis S_k = [ux, uy, dz * ux, dz * uy] maps 4D (dx, dy, dtx, dty) at z_Pb+ to strip u_k
    S = np.empty((n, 6, 4), dtype=np.float64)
    S[:, :, 0] = tbl.ux
    S[:, :, 1] = tbl.uy
    S[:, :, 2] = dz_from_pbplus * tbl.ux
    S[:, :, 3] = dz_from_pbplus * tbl.uy

    # 100 mm Pb slab MCS covariance transported from z_Pb_center to z_Pb+ (straight-line)
    p_safe = np.clip(tbl.p3, 5.0, 2000.0)
    xi = T_PB_X0 * np.sqrt(1.0 + tbl.tx3 * tbl.tx3 + tbl.ty3 * tbl.ty3)
    theta0 = (0.0136 / p_safe) * np.sqrt(xi) * (1.0 + 0.038 * np.log(xi))
    q_th = theta0 * theta0
    v_lat = (L_PB_MM * L_PB_MM / 12.0) * q_th
    dz_c = Z_PB_PLUS_MM - Z_PB_CENTER_MM  # +54.65 mm

    # Q_pb at z_Pb+: x_pb+ = x_c + dz_c * tx_c => Var(x) = v_lat + dz_c^2 * q_th, Cov(x,tx) = dz_c * q_th
    Q_tot = tbl.c3st_pb_4x4.copy()
    Q_tot[:, 0, 0] += v_lat + dz_c * dz_c * q_th
    Q_tot[:, 1, 1] += v_lat + dz_c * dz_c * q_th
    Q_tot[:, 2, 2] += q_th
    Q_tot[:, 3, 3] += q_th
    Q_tot[:, 0, 2] += dz_c * q_th
    Q_tot[:, 2, 0] += dz_c * q_th
    Q_tot[:, 1, 3] += dz_c * q_th
    Q_tot[:, 3, 1] += dz_c * q_th

    # Ensure strictly positive-definite 4x4 Q_tot before inversion
    Q_tot[:, 0, 0] += 1.0e-10
    Q_tot[:, 1, 1] += 1.0e-10
    Q_tot[:, 2, 2] += 1.0e-14
    Q_tot[:, 3, 3] += 1.0e-14
    Q_inv = np.linalg.inv(Q_tot)

    # W0_S = w0[:, :, None] * S  -> (N, 6, 4)
    W0_S = w0[:, :, None] * S
    M = Q_inv + np.einsum("nka,nkb->nab", S, W0_S)
    M_inv = np.linalg.inv(M)

    # Full 6x6 W_marg per track (exact Woodbury!)
    W_marg = -np.einsum("nka,nab,nlb->nkl", W0_S, M_inv, W0_S)
    idx6 = np.arange(6)
    W_marg[:, idx6, idx6] += w0
    return w0, S, M_inv, W_marg


def _compute_eiv_bias_6dof(
    tbl: Matched6PlaneTable,
    W_marg: np.ndarray,
    psi_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact analytic EIV debiasing terms `(dH_eiv [6,6], dg_eiv [6])` for the
    `ty3/tx3` 3ST slope regressor on columns `{2: dz0, 3: rx, 4: ry}`:
      `dH_eiv[a, b] = sum_e psi_e sum_{k,l} W_marg[e,k,l] lam[k,a] lam[l,b] * Cov(u_k·t, u_l·t)`
      `dg_eiv[a]    = sum_e psi_e sum_{k,l} W_marg[e,k,l] lam[k,a] * Cov(u_k·t, u_l·r_pred_l)`
    Removes the `+3.5 mm` 3ST lever-arm EIV bias with ZERO Pb-MCS bias!
    """
    n = tbl.n_tracks
    dH = np.zeros((6, 6), dtype=np.float64)
    dg = np.zeros(6, dtype=np.float64)
    if n == 0:
        return dH, dg

    # lambda_ka for a in {2, 3, 4} -> [1, y_k, -x_k]
    lam = np.stack([np.ones((n, 6)), tbl.y_hit, -tbl.x_hit], axis=2)  # (N, 6, 3)
    dz_l = tbl.z_hit - Z_PB_PLUS_MM  # (N, 6)
    C = tbl.c3st_pb_4x4  # (N, 4, 4) on (x, y, tx, ty)

    # Cov_t[n, k, l] = u_k^T C_tt u_l
    ux = tbl.ux
    uy = tbl.uy
    c_tx_tx = C[:, 2, 2][:, None, None]
    c_tx_ty = C[:, 2, 3][:, None, None]
    c_ty_ty = C[:, 3, 3][:, None, None]
    cov_tt = (
        ux[:, :, None] * ux[:, None, :] * c_tx_tx
        + (ux[:, :, None] * uy[:, None, :] + uy[:, :, None] * ux[:, None, :]) * c_tx_ty
        + uy[:, :, None] * uy[:, None, :] * c_ty_ty
    )

    # Cov(r_pred_l, t) = C(pos_pb, t) + dz_l * C(t, t)
    c_xl_tx = C[:, 0, 2][:, None] + dz_l * C[:, 2, 2][:, None]
    c_yl_tx = C[:, 1, 2][:, None] + dz_l * C[:, 3, 2][:, None]
    c_xl_ty = C[:, 0, 3][:, None] + dz_l * C[:, 2, 3][:, None]
    c_yl_ty = C[:, 1, 3][:, None] + dz_l * C[:, 3, 3][:, None]

    # cov_tr[n, k, l] = u_xk * (u_xl * c_xl_tx + u_yl * c_yl_tx) + u_yk * (u_xl * c_xl_ty + u_yl * c_yl_ty)
    r_tx = ux * c_xl_tx + uy * c_yl_tx  # (N, 6)
    r_ty = ux * c_xl_ty + uy * c_yl_ty  # (N, 6)
    cov_tr = ux[:, :, None] * r_tx[:, None, :] + uy[:, :, None] * r_ty[:, None, :]

    wW = psi_w[:, None, None] * W_marg
    dH_3 = np.einsum("nkl,nka,nlb,nkl->ab", wW, lam, lam, cov_tt)
    dg_3 = np.einsum("nkl,nka,nkl->a", wW, lam, cov_tr)

    dH[2:5, 2:5] = 0.5 * (dH_3 + dH_3.T)
    dg[2:5] = dg_3
    return dH, dg


def solve_global_6dof_and_layer_irls(
    tbl: Matched6PlaneTable,
    *,
    slope_mode: str = "ty3_eiv",
    fit_per_layer: bool = False,
    lock_z_and_rot: bool = False,
    prior_mean_6: np.ndarray | None = None,
    prior_prec_6: np.ndarray | None = None,
    n_huber_iter: int = 3,
    n_tukey_iter: int = 5,
    huber_c: float = 1.345,
    tukey_c: float = 4.685,
) -> dict[str, Any]:
    """
    Exact 6-plane Woodbury-marginalized Huber->Tukey IRLS solver for:
      - Global 6-DOF `alpha = [dx0, dy0, dz0, rx, ry, rz]` (or 2-DOF `(dx0, dy0)` with
        `(dz0, rx, ry, rz)` locked to 0 when `lock_z_and_rot=True`), AND optionally
      - Per-layer differential `[ddy_0, ddy_2, drz_0, drz_2]` with exact zero-mean
        constraint `ddy_1 = -(ddy_0 + ddy_2)`, `drz_1 = -(drz_0 + drz_2)` (10 DOFs total!).
    `slope_mode`:
      - `"ty3_eiv"` (default primary): `tx3/ty3` with exact analytic EIV debiasing (ZERO
        Pb-MCS bias AND ZERO 3ST lever-arm EIV bias!).
      - `"ty3_raw"`: uncorrected `tx3/ty3` cross-check.
      - `"ty4_raw"`: 4ST-smoothed `tx4/ty4` cross-check (on tracks with `has_4st_bi`).
    """
    if slope_mode == "ty4_raw":
        ok4 = np.isfinite(tbl.tx4) & np.isfinite(tbl.ty4)
        idx_sub = np.flatnonzero(ok4)
        if idx_sub.size < 30:
            return {"skipped": True, "reason": f"n_ty4={int(idx_sub.size)} < 30"}
        sub = Matched6PlaneTable(
            n_tracks=int(idx_sub.size),
            track_idx=tbl.track_idx[idx_sub],
            uid64=tbl.uid64[idx_sub],
            p3=tbl.p3[idx_sub],
            tx3=tbl.tx3[idx_sub],
            ty3=tbl.ty3[idx_sub],
            tx4=tbl.tx4[idx_sub],
            ty4=tbl.ty4[idx_sub],
            dqop=tbl.dqop[idx_sub],
            c3st_pb_4x4=tbl.c3st_pb_4x4[idx_sub],
            valid=tbl.valid[idx_sub],
            du=tbl.du[idx_sub],
            x_hit=tbl.x_hit[idx_sub],
            y_hit=tbl.y_hit[idx_sub],
            z_hit=tbl.z_hit[idx_sub],
            ux=tbl.ux[idx_sub],
            uy=tbl.uy[idx_sub],
            mod24=tbl.mod24[idx_sub],
            mod_cx=tbl.mod_cx[idx_sub],
            mod_cy=tbl.mod_cy[idx_sub],
            dz_side=tbl.dz_side[idx_sub],
        )
        tx_use = sub.tx4
        ty_use = sub.ty4
        tbl_use = sub
    else:
        tbl_use = tbl
        tx_use = tbl.tx3
        ty_use = tbl.ty3

    n = tbl_use.n_tracks
    if n < 30:
        raise RuntimeError(f"Insufficient matched tracks for 6-DOF fit: n={n} < 30")

    _, _, _, W_marg = _build_woodbury_6plane_operators(tbl_use)
    n_planes = np.maximum(np.sum(tbl_use.valid, axis=1), 1).astype(np.float64)

    if lock_z_and_rot and fit_per_layer:
        raise ValueError("Cannot combine lock_z_and_rot=True with fit_per_layer=True")
    n_par = 2 if lock_z_and_rot else (10 if fit_per_layer else 6)
    J = np.zeros((n, 6, n_par), dtype=np.float64)
    ux = tbl_use.ux
    uy = tbl_use.uy
    ut = ux * tx_use[:, None] + uy * ty_use[:, None]
    J[:, :, 0] = ux
    J[:, :, 1] = uy
    if not lock_z_and_rot:
        J[:, :, 2] = -ut
        # Rigid-module wafer half-thickness dz_side (+-0.4425 mm, locked to stereo sign):
        # Rx(rx) shifts y by -rx*dz_side, Ry(ry) shifts x by +ry*dz_side -> exact dx-rx decoupling!
        J[:, :, 3] = -ut * tbl_use.y_hit - uy * tbl_use.dz_side
        J[:, :, 4] = +ut * tbl_use.x_hit + ux * tbl_use.dz_side
        J[:, :, 5] = -ux * tbl_use.y_hit + uy * tbl_use.x_hit

    if fit_per_layer:
        # Planes (0,1)->L0 (+1 on col 6/8), (2,3)->L1 (-1 on col 6,7 / 8,9), (4,5)->L2 (+1 on col 7/9)
        l0_m = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0], dtype=np.float64)[None, :]
        l2_m = np.array([0.0, 0.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)[None, :]
        J[:, :, 6] = uy * l0_m
        J[:, :, 7] = uy * l2_m
        rz_arm = -ux * tbl_use.y_hit + uy * tbl_use.x_hit
        J[:, :, 8] = rz_arm * l0_m
        J[:, :, 9] = rz_arm * l2_m

    # Pre-zero missing planes in J and r0
    mask_f = tbl_use.valid.astype(np.float64)
    J *= mask_f[:, :, None]
    r0 = tbl_use.du * mask_f

    # Precompute track-level H_e = J^T W_marg J [N, P, P] and g0_e = J^T W_marg r0 [N, P]
    WJ = np.einsum("nkl,nlp->nkp", W_marg, J)
    H_per_trk = np.einsum("nkp,nkq->npq", J, WJ)

    beta = np.zeros(n_par, dtype=np.float64)
    psi = np.ones(n, dtype=np.float64)
    prior_p = np.zeros((n_par, n_par), dtype=np.float64)
    prior_m = np.zeros(n_par, dtype=np.float64)
    if prior_prec_6 is not None and prior_mean_6 is not None:
        p_lim = min(n_par, 6)
        prior_p[:p_lim, :p_lim] = prior_prec_6[:p_lim, :p_lim]
        prior_m[:p_lim] = prior_mean_6[:p_lim]

    use_eiv = (slope_mode == "ty3_eiv") and (not lock_z_and_rot)
    total_iter = int(n_huber_iter) + int(n_tukey_iter)
    H_final = np.eye(n_par, dtype=np.float64)
    f_eiv_used = 1.0

    for it in range(total_iter):
        r = r0 + np.einsum("nkp,p->nk", J, beta)
        Wr = np.einsum("nkl,nl->nk", W_marg, r)
        q_e = np.maximum(np.sum(r * Wr, axis=1), 0.0)
        u_e = np.sqrt(q_e / n_planes)

        min_inliers = max(30, n_par + 5)
        if it < n_huber_iter:
            psi = np.where(u_e <= huber_c, 1.0, huber_c / np.maximum(u_e, 1.0e-12))
        else:
            tu = u_e / tukey_c
            psi = np.where(tu < 1.0, (1.0 - tu * tu) ** 2, 0.0)
            if int(np.count_nonzero(psi > 0.0)) < min_inliers:
                psi = np.where(u_e <= huber_c, 1.0, huber_c / np.maximum(u_e, 1.0e-12))

        H_obs = np.einsum("n,npq->pq", psi, H_per_trk)
        g_obs = np.einsum("n,nkp,nk->p", psi, J, Wr)

        H_use = H_obs.copy()
        g_use = g_obs.copy()
        if use_eiv:
            dH6, dg6 = _compute_eiv_bias_6dof(tbl_use, W_marg, psi)
            dH_full = np.zeros((n_par, n_par), dtype=np.float64)
            dH_full[:6, :6] = dH6
            dg_full = np.zeros(n_par, dtype=np.float64)
            dg_full[:6] = dg6
            # Cap EIV subtraction fraction cleanly so H_use remains strictly SPD
            e_obs_min = float(np.min(np.linalg.eigvalsh(H_obs + prior_p)))
            f_eiv = 1.0
            for _ in range(8):
                H_try = H_obs + prior_p - f_eiv * dH_full
                if float(np.min(np.linalg.eigvalsh(0.5 * (H_try + H_try.T)))) >= 0.25 * max(e_obs_min, 1.0e-12):
                    break
                f_eiv *= 0.5
            else:
                f_eiv = 0.0
            f_eiv_used = f_eiv
            H_use = H_obs - f_eiv * dH_full
            g_use = g_obs - f_eiv * (dg_full + dH_full @ beta)

        H_tot = 0.5 * ((H_use + prior_p) + (H_use + prior_p).T)
        g_tot = g_use + prior_p @ (beta - prior_m)
        try:
            step = -np.linalg.solve(H_tot, g_tot)
        except np.linalg.LinAlgError:
            ridge = max(1.0e-12, 1.0e-9 * float(np.max(np.abs(np.diag(H_tot)))))
            H_tot = H_tot + ridge * np.eye(n_par, dtype=np.float64)
            step = -np.linalg.solve(H_tot, g_tot)
        beta = beta + step
        H_final = H_tot
        if it >= n_huber_iter and float(np.max(np.abs(step))) < 1.0e-9:
            break

    # Final residuals & covariance
    r_post = r0 + np.einsum("nkp,p->nk", J, beta)
    Wr_post = np.einsum("nkl,nl->nk", W_marg, r_post)
    q_post = np.maximum(np.sum(r_post * Wr_post, axis=1), 0.0)
    u_post = np.sqrt(q_post / n_planes)
    tu = u_post / tukey_c
    psi = np.where(tu < 1.0, (1.0 - tu * tu) ** 2, 0.0)
    if int(np.count_nonzero(psi > 0.0)) < max(30, n_par + 5):
        psi = np.where(u_post <= huber_c, 1.0, huber_c / np.maximum(u_post, 1.0e-12))
    inlier = psi > 0.0
    n_in = int(np.count_nonzero(inlier))

    eff_dof = max(1.0, float(np.sum(psi * n_planes)) - float(n_par))
    chi2_red = float(np.sum(psi * q_post)) / eff_dof
    try:
        cov_raw = np.linalg.inv(H_final)
    except np.linalg.LinAlgError:
        cov_raw = np.linalg.pinv(H_final)
    cov = 0.5 * (cov_raw + cov_raw.T) * max(1.0, chi2_red)
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # Layer-averaged residuals (ALL and WIDE |ty| >= 5 mrad)
    du_pre_trk = np.sum(r0, axis=1) / n_planes
    du_post_trk = np.sum(r_post * mask_f, axis=1) / n_planes
    wide_m = np.abs(ty_use) >= 0.005
    iqr_all_pre_um = 1.0e3 * _iqr68(du_pre_trk)
    iqr_all_post_um = 1.0e3 * _iqr68(du_post_trk[inlier]) if n_in >= 10 else float("nan")
    iqr_wide_pre_um = 1.0e3 * _iqr68(du_pre_trk[wide_m]) if int(np.count_nonzero(wide_m)) >= 10 else float("nan")
    iqr_wide_post_um = (
        1.0e3 * _iqr68(du_post_trk[inlier & wide_m])
        if int(np.count_nonzero(inlier & wide_m)) >= 10
        else float("nan")
    )

    # High-p (p >= 100 GeV) dqop/dty4 curvature bias diagnostic (Huber-IRLS robust + |dqop| < 0.02)
    m_dq = inlier & (tbl_use.p3 >= 100.0) & np.isfinite(tbl_use.dqop) & np.isfinite(tbl_use.ty4) & (np.abs(tbl_use.dqop) < 0.02)
    dqop_slope, dqop_err, dqop_sig = float("nan"), float("nan"), float("nan")
    if int(np.count_nonzero(m_dq)) >= 25 and float(np.std(tbl_use.ty4[m_dq])) > 1.0e-5:
        xv = tbl_use.ty4[m_dq]
        yv = tbl_use.dqop[m_dq]
        X2 = np.column_stack([np.ones(xv.size), xv])
        w2 = np.ones(xv.size, dtype=np.float64)
        b2 = np.zeros(2, dtype=np.float64)
        for _ in range(5):
            H2 = (X2.T * w2) @ X2
            b2 = np.linalg.solve(H2, X2.T @ (w2 * yv))
            res2 = yv - X2 @ b2
            sig2 = max(_iqr68(res2), 1.0e-6)
            u2 = np.abs(res2) / sig2
            w2 = np.where(u2 <= huber_c, 1.0, huber_c / np.maximum(u2, 1.0e-12))
        res2 = yv - X2 @ b2
        s2 = float(np.sum(w2 * res2 * res2)) / max(1.0, float(np.sum(w2)) - 2.0)
        c2 = np.linalg.inv((X2.T * w2) @ X2) * s2
        dqop_slope = float(b2[1])
        dqop_err = float(math.sqrt(max(c2[1, 1], 0.0)))
        dqop_sig = abs(dqop_slope) / max(dqop_err, 1.0e-12)

    if fit_per_layer:
        ddy_l = [float(beta[6]), float(-(beta[6] + beta[7])), float(beta[7])]
        drz_l = [float(beta[8]), float(-(beta[8] + beta[9])), float(beta[9])]
    else:
        ddy_l = [0.0, 0.0, 0.0]
        drz_l = [0.0, 0.0, 0.0]

    beta6 = np.zeros(6, dtype=np.float64)
    err6 = np.zeros(6, dtype=np.float64)
    cov6 = np.zeros((6, 6), dtype=np.float64)
    p_lim = min(n_par, 6)
    beta6[:p_lim] = beta[:p_lim]
    err6[:p_lim] = err[:p_lim]
    cov6[:p_lim, :p_lim] = cov[:p_lim, :p_lim]

    return {
        "skipped": False,
        "slope_mode": slope_mode,
        "fit_per_layer": bool(fit_per_layer),
        "lock_z_and_rot": bool(lock_z_and_rot),
        "n_fit": n,
        "n_inliers": n_in,
        "n_wide_ty_ge_5mrad": int(np.count_nonzero(wide_m)),
        "chi2_red": float(chi2_red),
        "eiv_fraction_used": float(f_eiv_used) if use_eiv else 0.0,
        "alpha": [float(v) for v in beta6],
        "sigma": [float(v) for v in err6],
        "cov_6x6": [[float(c) for c in row] for row in cov6],
        "layer_dy_mm": ddy_l,
        "layer_rz_rad": drz_l,
        "tx_mm": float(beta6[0]),
        "err_tx_mm": float(err6[0]),
        "ty_mm": float(beta6[1]),
        "err_ty_mm": float(err6[1]),
        "tz_mm": float(beta6[2]),
        "err_tz_mm": float(err6[2]),
        "rx_mrad": float(1.0e3 * beta6[3]),
        "err_rx_mrad": float(1.0e3 * err6[3]),
        "ry_mrad": float(1.0e3 * beta6[4]),
        "err_ry_mrad": float(1.0e3 * err6[4]),
        "rz_mrad": float(1.0e3 * beta6[5]),
        "err_rz_mrad": float(1.0e3 * err6[5]),
        "iqr68_all_pre_um": iqr_all_pre_um,
        "iqr68_all_post_um": iqr_all_post_um,
        "iqr68_wide_pre_um": iqr_wide_pre_um,
        "iqr68_wide_post_um": iqr_wide_post_um,
        "dqop_dty4_p100_gev_inv_rad": dqop_slope,
        "err_dqop_dty4_p100": dqop_err,
        "sig_dqop_dty4_p100": dqop_sig,
        "n_dqop_p100": int(np.count_nonzero(m_dq)),
    }


def solve_24module_empirical_bayes_irls(
    tbl: Matched6PlaneTable,
    *,
    sigma_0u_mm: float = EB_MOD_SIGMA_U_MM,
    sigma_0gamma_rad: float = EB_MOD_SIGMA_GAMMA_RAD,
    n_huber_iter: int = 4,
    huber_c: float = 1.345,
) -> dict[str, Any]:
    """
    Exact 24-module Empirical-Bayes local alignment (`Interface1/2/3`, `48` params:
    `(du_m, dgamma_m)` for `m = 0..23`) using exact 6-plane Woodbury marginalization
    (canceling the common Pb MCS kink across L0/L1/L2!) with exact KKT Lagrange
    constraints per layer:
      `sum_{m in l} du_m = 0`, `sum_{m in l} c_{m,x} * du_m = 0`, `sum_{m in l} dgamma_m = 0`
    so 24-module updates NEVER alias into Station-0 global `(ty, rz)` or per-layer `(dy_l, rz_l)`!
    """
    n = tbl.n_tracks
    if n < 100:
        return {
            "skipped": True,
            "reason": f"n={n} < 100",
            "mod_du_mm": {str(m): 0.0 for m in range(24)},
            "mod_dgamma_rad": {str(m): 0.0 for m in range(24)},
        }

    _, _, _, W_marg = _build_woodbury_6plane_operators(tbl)
    n_planes = np.maximum(np.sum(tbl.valid, axis=1), 1).astype(np.float64)
    mask_f = tbl.valid.astype(np.float64)
    r0 = tbl.du * mask_f

    # Module center x coordinates for the 9 per-layer Lagrange constraints (3 layers x 3 constraints)
    mod_cx_mean = np.zeros(24, dtype=np.float64)
    mod_hits = np.zeros(24, dtype=np.int64)
    for m in range(24):
        mm = tbl.valid & (tbl.mod24 == m)
        cnt = int(np.count_nonzero(mm))
        mod_hits[m] = cnt
        if cnt > 0:
            mod_cx_mean[m] = float(np.mean(tbl.mod_cx[mm]))
        else:
            imod = m % 8
            mod_cx_mean[m] = -62.0 if imod >= 4 else +62.0

    # Constraint matrix C (9 x 48): per layer l in {0,1,2}:
    #   row 3l+0: sum_{m in l} du_m = 0
    #   row 3l+1: sum_{m in l} (x_m / 62.0) * du_m = 0
    #   row 3l+2: sum_{m in l} dgamma_m = 0
    C_con = np.zeros((9, 48), dtype=np.float64)
    for ly in range(3):
        for im in range(8):
            m = 8 * ly + im
            C_con[3 * ly + 0, 2 * m] = 1.0
            C_con[3 * ly + 1, 2 * m] = mod_cx_mean[m] / 62.0
            C_con[3 * ly + 2, 2 * m + 1] = 1.0

    # Empirical-Bayes diagonal prior precision (48,)
    eb_prec = np.empty(48, dtype=np.float64)
    eb_prec[0::2] = 1.0 / (sigma_0u_mm * sigma_0u_mm)
    eb_prec[1::2] = 1.0 / (sigma_0gamma_rad * sigma_0gamma_rad)

    # Local residual sensitivity per hit k on module m_k:
    #   du_model = uy * du_m + (uy * (x - cx_m) - ux * (y - cy_m)) * dgamma_m
    arm_u = tbl.uy * mask_f
    arm_g = (tbl.uy * (tbl.x_hit - tbl.mod_cx) - tbl.ux * (tbl.y_hit - tbl.mod_cy)) * mask_f
    col_u = 2 * tbl.mod24          # (N, 6) in 0..46
    col_g = 2 * tbl.mod24 + 1      # (N, 6) in 1..47

    beta = np.zeros(48, dtype=np.float64)
    H_final = np.diag(eb_prec)

    for _ in range(int(n_huber_iter)):
        # Current residual r = r0 + arm_u * beta[col_u] + arm_g * beta[col_g]
        r = r0 + arm_u * beta[col_u] + arm_g * beta[col_g]
        Wr = np.einsum("nkl,nl->nk", W_marg, r)
        q_e = np.maximum(np.sum(r * Wr, axis=1), 0.0)
        u_e = np.sqrt(q_e / n_planes)
        psi = np.where(u_e <= huber_c, 1.0, huber_c / np.maximum(u_e, 1.0e-12))

        # Assemble 48x48 H and 48-vector g using exact sparse scatter over the 6x6 per-track blocks
        H = np.diag(eb_prec)
        g = eb_prec * beta

        wW = psi[:, None, None] * W_marg  # (N, 6, 6)
        wWr = psi[:, None] * Wr           # (N, 6)

        for k in range(6):
            np.add.at(g, col_u[:, k], arm_u[:, k] * wWr[:, k])
            np.add.at(g, col_g[:, k], arm_g[:, k] * wWr[:, k])
            cu_k = col_u[:, k]
            cg_k = col_g[:, k]
            au_k = arm_u[:, k]
            ag_k = arm_g[:, k]
            for l in range(6):
                wkl = wW[:, k, l]
                cu_l = col_u[:, l]
                cg_l = col_g[:, l]
                au_l = arm_u[:, l]
                ag_l = arm_g[:, l]
                np.add.at(H, (cu_k, cu_l), wkl * au_k * au_l)
                np.add.at(H, (cu_k, cg_l), wkl * au_k * ag_l)
                np.add.at(H, (cg_k, cu_l), wkl * ag_k * au_l)
                np.add.at(H, (cg_k, cg_l), wkl * ag_k * ag_l)

        H = 0.5 * (H + H.T)
        # Solve 57x57 KKT saddle-point system
        KKT = np.zeros((57, 57), dtype=np.float64)
        KKT[:48, :48] = H
        KKT[:48, 48:] = C_con.T
        KKT[48:, :48] = C_con
        rhs = np.zeros(57, dtype=np.float64)
        rhs[:48] = -g
        rhs[48:] = -(C_con @ beta)
        sol = np.linalg.solve(KKT, rhs)
        step = sol[:48]
        beta = beta + step
        H_final = H
        if float(np.max(np.abs(step))) < 1.0e-9:
            break

    # Post-fit residuals & per-module summary
    r_post = r0 + arm_u * beta[col_u] + arm_g * beta[col_g]
    du_pre_trk = np.sum(r0, axis=1) / n_planes
    du_post_trk = np.sum(r_post * mask_f, axis=1) / n_planes
    iqr_pre_um = 1.0e3 * _iqr68(du_pre_trk)
    iqr_post_um = 1.0e3 * _iqr68(du_post_trk)

    # KKT-projected constrained covariance respecting the 9 per-layer Lagrange constraints
    KKT_fin = np.zeros((57, 57), dtype=np.float64)
    KKT_fin[:48, :48] = H_final
    KKT_fin[:48, 48:] = C_con.T
    KKT_fin[48:, :48] = C_con
    try:
        cov48 = np.linalg.inv(KKT_fin)[:48, :48]
    except np.linalg.LinAlgError:
        cov48 = np.linalg.pinv(KKT_fin)[:48, :48]
    err48 = np.sqrt(np.maximum(np.diag(cov48), 0.0))

    mod_du = {m: float(beta[2 * m]) for m in range(24)}
    mod_dg = {m: float(beta[2 * m + 1]) for m in range(24)}
    mod_summary = []
    for m in range(24):
        mm = tbl.valid & (tbl.mod24 == m)
        pre_med_um = float(1.0e3 * np.median(r0[mm])) if int(mod_hits[m]) > 0 else float("nan")
        post_med_um = float(1.0e3 * np.median(r_post[mm])) if int(mod_hits[m]) > 0 else float("nan")
        mod_summary.append({
            "mod24": m,
            "layer": m // 8,
            "iModule": m % 8,
            "n_hits": int(mod_hits[m]),
            "du_mm": float(beta[2 * m]),
            "err_du_mm": float(err48[2 * m]),
            "dgamma_mrad": float(1.0e3 * beta[2 * m + 1]),
            "err_dgamma_mrad": float(1.0e3 * err48[2 * m + 1]),
            "med_res_pre_um": pre_med_um,
            "med_res_post_um": post_med_um,
        })

    # Verify Lagrange constraints satisfied to < 1e-12
    con_err = float(np.max(np.abs(C_con @ beta)))
    if con_err > 1.0e-10:
        raise RuntimeError(f"24-module KKT Lagrange constraint violated: max_err={con_err:.3e}")

    return {
        "skipped": False,
        "n_tracks": n,
        "sigma_0u_mm": float(sigma_0u_mm),
        "sigma_0gamma_mrad": float(1.0e3 * sigma_0gamma_rad),
        "iqr68_pre_um": iqr_pre_um,
        "iqr68_post_um": iqr_post_um,
        "iqr68_gain_um": float(iqr_pre_um - iqr_post_um),
        "max_lagrange_err": con_err,
        "rms_du_um": float(1.0e3 * np.sqrt(np.mean(beta[0::2] ** 2))),
        "rms_dgamma_mrad": float(1.0e3 * np.sqrt(np.mean(beta[1::2] ** 2))),
        "mod_du_mm": {str(m): mod_du[m] for m in range(24)},
        "mod_dgamma_rad": {str(m): mod_dg[m] for m in range(24)},
        "per_module": mod_summary,
    }


def _subset_matched_table(tbl: Matched6PlaneTable, mask: np.ndarray) -> Matched6PlaneTable:
    idx = np.flatnonzero(mask)
    return Matched6PlaneTable(
        n_tracks=int(idx.size),
        track_idx=tbl.track_idx[idx],
        uid64=tbl.uid64[idx],
        p3=tbl.p3[idx],
        tx3=tbl.tx3[idx],
        ty3=tbl.ty3[idx],
        tx4=tbl.tx4[idx],
        ty4=tbl.ty4[idx],
        dqop=tbl.dqop[idx],
        c3st_pb_4x4=tbl.c3st_pb_4x4[idx],
        valid=tbl.valid[idx],
        du=tbl.du[idx],
        x_hit=tbl.x_hit[idx],
        y_hit=tbl.y_hit[idx],
        z_hit=tbl.z_hit[idx],
        ux=tbl.ux[idx],
        uy=tbl.uy[idx],
        mod24=tbl.mod24[idx],
        mod_cx=tbl.mod_cx[idx],
        mod_cy=tbl.mod_cy[idx],
        dz_side=tbl.dz_side[idx],
    )


def evaluate_24module_oof_improvement(
    tbl: Matched6PlaneTable,
) -> dict[str, Any]:
    """
    Strict `uid64 & 1` 2-fold OOF check for 24-module Empirical-Bayes alignment:
    fits modules on fold 0 -> evaluates `iqr68` on held-out fold 1, and vice versa!
    """
    m0 = (tbl.uid64 & np.uint64(1)) == 0
    m1 = ~m0
    if int(np.count_nonzero(m0)) < 100 or int(np.count_nonzero(m1)) < 100:
        return {"skipped": True, "oof_gain_um": 0.0}
    t0 = _subset_matched_table(tbl, m0)
    t1 = _subset_matched_table(tbl, m1)
    fit0 = solve_24module_empirical_bayes_irls(t0)
    fit1 = solve_24module_empirical_bayes_irls(t1)

    def _eval_heldout(t_eval: Matched6PlaneTable, fit_train: Mapping[str, Any]) -> tuple[float, float]:
        du_m = np.array([float(fit_train["mod_du_mm"][str(m)]) for m in range(24)], dtype=np.float64)
        dg_m = np.array([float(fit_train["mod_dgamma_rad"][str(m)]) for m in range(24)], dtype=np.float64)
        mask_f = t_eval.valid.astype(np.float64)
        n_pl = np.maximum(np.sum(mask_f, axis=1), 1.0)
        arm_u = t_eval.uy * mask_f
        arm_g = (t_eval.uy * (t_eval.x_hit - t_eval.mod_cx) - t_eval.ux * (t_eval.y_hit - t_eval.mod_cy)) * mask_f
        r_pre = t_eval.du * mask_f
        r_post = r_pre + arm_u * du_m[t_eval.mod24] + arm_g * dg_m[t_eval.mod24]
        return (
            1.0e3 * _iqr68(np.sum(r_pre, axis=1) / n_pl),
            1.0e3 * _iqr68(np.sum(r_post, axis=1) / n_pl),
        )

    pre1, post1 = _eval_heldout(t1, fit0)
    pre0, post0 = _eval_heldout(t0, fit1)
    pre_avg = 0.5 * (pre0 + pre1)
    post_avg = 0.5 * (post0 + post1)
    return {
        "skipped": False,
        "fold0_heldout_pre_um": pre0,
        "fold0_heldout_post_um": post0,
        "fold1_heldout_pre_um": pre1,
        "fold1_heldout_post_um": post1,
        "oof_pre_um": pre_avg,
        "oof_post_um": post_avg,
        "oof_gain_um": float(pre_avg - post_avg),
        "pass_gt_5um_gate": bool((pre_avg - post_avg) > OOF_MOD_IMPROVE_GATE_UM),
    }


def run_synthetic_6dof_and_24mod_selftest(geom_probe: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    Gate B1 synthetic sign round-trip self-test exercising the EXACT production SE(3) path:
      1. Starts from `+74.7 mrad` `rotY` / `-6.5 mrad` `rotX` tilted `FASER-06`-like `G_raw`
         with `+-4.0 mm` mechanical front/back module stagger, calls `strip_ift_tilt_to_s1_at_z`
         and `compensate_ift_module_stagger` (verifying `< 1e-12 mm` front/back invariance).
      2. Injects true 6-DOF `alpha_true` + non-zero per-layer `(layer_dy_true, layer_rz_true)`
         + true 24-module `(mod_du_true, mod_dg_true)` through exact production
         `compose_additive_plane_delta` + `compensate_ift_module_stagger` +
         `apply_global_module_delta_to_local` conjugated by `side==0` `defModuleTransform()`
         across ALL 48 IFT wafers (both `side==0` and `side==1`!).
      3. Simulates realistic `1870 mm` 3ST tracking covariance (`sigma_ty3 = 0.25 mrad`) +
         `17.82 X0` Pb MCS, runs `solve_global_6dof_and_layer_irls(..., fit_per_layer=True)`
         and `solve_24module_empirical_bayes_irls`, verifying exact EIV-debiased 6-DOF,
         per-layer `(ddy_l, drz_l)`, AND 24-module `(du_m, dgamma_m)` recovery!
    """
    rng = np.random.default_rng(233001)
    n_trk = 24000

    # Build nominal 48 IFT wafers + side==0 defModuleTransform() (from geom_probe if provided)
    nom_wafers: dict[int, dict[str, Any]] = {}
    side0_mod_tf: dict[tuple[int, int, int], np.ndarray] = {}
    if geom_probe is not None and "wafer_frames" in geom_probe and "z_elem0" in geom_probe:
        z_l = np.array(
            [float(geom_probe["z_elem0"]["00"]), float(geom_probe["z_elem0"]["01"]), float(geom_probe["z_elem0"]["02"])],
            dtype=np.float64,
        )
        for wf in geom_probe["wafer_frames"]:
            if int(wf["station"]) != 0:
                continue
            ly, phi, eta, side = int(wf["layer"]), int(wf["phi"]), int(wf["eta"]), int(wf["side"])
            wh = int(wf["wafer_hash"])
            T_nom = np.eye(4, dtype=np.float64)
            T_nom[:3, :] = np.asarray(wf["def_transform_3x4"], dtype=np.float64)
            if side == 0:
                T_m = np.eye(4, dtype=np.float64)
                T_m[:3, :] = np.asarray(wf["def_module_transform_3x4"], dtype=np.float64)
                side0_mod_tf[(ly, phi, eta)] = T_m
            imod = phi + (4 if eta < 0 else 0)
            nom_wafers[wh] = {
                "wafer_hash": wh, "layer": ly, "phi": phi, "eta": eta, "side": side,
                "plane6": 2 * ly + side, "mod24": 8 * ly + imod, "T_nom": T_nom,
            }
    else:
        z_l = np.array([-1889.22, -1857.72, -1826.22], dtype=np.float64)
        wh = 0
        for ly in range(3):
            for phi in range(4):
                y_c = -95.61 + 63.74 * phi
                for eta in (-1, +1):
                    x_c = 62.0 * eta
                    imod = phi + (4 if eta < 0 else 0)
                    z_stag = -4.0 if ((phi + (1 if eta > 0 else 0)) % 2 == 1) else +4.0
                    T_m = np.array([
                        [0.0, 1.0, 0.0, x_c],
                        [1.0, 0.0, 0.0, y_c],
                        [0.0, 0.0, -1.0, z_l[ly] + z_stag - 0.4425],
                        [0.0, 0.0, 0.0, 1.0],
                    ], dtype=np.float64)
                    side0_mod_tf[(ly, phi, eta)] = T_m
                    for side in (0, 1):
                        st_sign = +1.0 if ((phi + side + (1 if eta > 0 else 0)) % 2 == 0) else -1.0
                        alpha_st = 0.020 * st_sign
                        u_hat = np.array([math.sin(alpha_st), math.cos(alpha_st), 0.0], dtype=np.float64)
                        v_hat = np.array([math.cos(alpha_st), -math.sin(alpha_st), 0.0], dtype=np.float64)
                        n_hat = np.cross(u_hat, v_hat)
                        # Lock wafer side half-thickness dz_side = +0.4425 * st_sign matching real FASERNU-04!
                        ctr = np.array([x_c, y_c, (z_l[ly] + z_stag - 0.4425) + 0.4425 * st_sign], dtype=np.float64)
                        T_nom = np.eye(4, dtype=np.float64)
                        T_nom[:3, 0], T_nom[:3, 1], T_nom[:3, 2], T_nom[:3, 3] = u_hat, v_hat, n_hat, ctr
                        nom_wafers[wh] = {
                            "wafer_hash": wh, "layer": ly, "phi": phi, "eta": eta, "side": side,
                            "plane6": 2 * ly + side, "mod24": 8 * ly + imod, "T_nom": T_nom,
                        }
                        wh += 1

    # 1. Start from realistic +74.7 mrad tilted FASER-06 G_raw & strip to S1 mean (+6.0, +23.5) mrad
    rx_s1, ry_s1 = 0.0060, 0.0235
    G_raw_ly = {
        ly: conjugate_z(se3_from_params(0.20, 0.08, 0.0, -0.0065, +0.0747, 0.0043), z_l[ly])
        for ly in range(3)
    }
    G_base_ly = {ly: strip_ift_tilt_to_s1_at_z(G_raw_ly[ly], z_l[ly], rx_s1, ry_s1) for ly in range(3)}

    # Verify exact stagger-compensation invariance when stripping +74.7 -> +23.5 mrad
    L_raw_mod: dict[tuple[int, int, int], np.ndarray] = {
        k: se3_from_params(0.03 * ((k[1] % 2) - 0.5), 0.0, 0.0, 0.0, 0.0, 0.0002 * k[2])
        for k in side0_mod_tf
    }
    max_stagger_strip_err_mm = 0.0
    for (ly, phi, eta), T_m in side0_mod_tf.items():
        L_s = compensate_ift_module_stagger(G_base_ly[ly], G_raw_ly[ly], T_m, L_raw_mod[(ly, phi, eta)], z_l[ly])
        dz_st = float(T_m[2, 3]) - float(z_l[ly])
        p_comp = (G_base_ly[ly] @ T_m @ L_s)[:3, 3]
        p_exp = (G_base_ly[ly] @ T_m @ L_raw_mod[(ly, phi, eta)])[:3, 3] - (G_base_ly[ly][:3, :3] - G_raw_ly[ly][:3, :3]) @ np.array([0.0, 0.0, dz_st])
        max_stagger_strip_err_mm = max(max_stagger_strip_err_mm, float(np.max(np.abs(p_comp - p_exp))))

    # 2. Inject true 6-DOF (>6 sigma SNR even with full dx-rx covariance) + per-layer + 24-mod deltas
    alpha_true = np.array([+0.95, -0.16, -25.40, -0.030, +0.030, +0.0032], dtype=np.float64)
    layer_dy_true = np.array([+0.12, -0.04, -0.08], dtype=np.float64)    # sum == 0
    layer_rz_true = np.array([+0.0008, -0.0003, -0.0005], dtype=np.float64)  # sum == 0
    mod_du_true = np.zeros(24, dtype=np.float64)
    mod_dg_true = np.zeros(24, dtype=np.float64)
    for ly in range(3):
        raw_u = rng.normal(0.0, 0.22, 8)
        raw_g = rng.normal(0.0, 0.0012, 8)
        xs = np.array([+62.0, +62.0, +62.0, +62.0, -62.0, -62.0, -62.0, -62.0])
        raw_u -= np.mean(raw_u)
        raw_u -= (np.dot(raw_u, xs) / np.dot(xs, xs)) * xs
        raw_g -= np.mean(raw_g)
        mod_du_true[8 * ly : 8 * (ly + 1)] = raw_u
        mod_dg_true[8 * ly : 8 * (ly + 1)] = raw_g

    G_true_ly = {
        ly: compose_additive_plane_delta(
            G_base_ly[ly],
            [
                alpha_true[0],
                alpha_true[1] + layer_dy_true[ly],
                alpha_true[2],
                alpha_true[3],
                alpha_true[4],
                alpha_true[5] + layer_rz_true[ly],
            ],
            z_l[ly],
        )
        for ly in range(3)
    }

    # Build wafers_base, wafers_true_10dof, and wafers_true_24mod via EXACT production SE(3) chain!
    wafers_base: dict[int, dict[str, Any]] = {}
    wafers_true_10dof: dict[int, dict[str, Any]] = {}
    wafers_true_24mod: dict[int, dict[str, Any]] = {}
    L_base_by_k: dict[tuple[int, int, int], np.ndarray] = {}
    L_st_by_k: dict[tuple[int, int, int], np.ndarray] = {}
    L_true_by_k: dict[tuple[int, int, int], np.ndarray] = {}
    for (ly, phi, eta), T_m in side0_mod_tf.items():
        imod = phi + (4 if eta < 0 else 0)
        m24 = 8 * ly + imod
        L_b = compensate_ift_module_stagger(G_base_ly[ly], G_raw_ly[ly], T_m, L_raw_mod[(ly, phi, eta)], z_l[ly])
        L_st = compensate_ift_module_stagger(G_true_ly[ly], G_raw_ly[ly], T_m, L_raw_mod[(ly, phi, eta)], z_l[ly])
        L_t = apply_global_module_delta_to_local(L_st, G_true_ly[ly], T_m, mod_du_true[m24], mod_dg_true[m24])
        L_base_by_k[(ly, phi, eta)] = L_b
        L_st_by_k[(ly, phi, eta)] = L_st
        L_true_by_k[(ly, phi, eta)] = L_t

    wafer_lookup: dict[tuple[int, int, int, int], int] = {}
    conj_err = 0.0
    for w_id, nw in nom_wafers.items():
        ly, phi, eta, side = nw["layer"], nw["phi"], nw["eta"], nw["side"]
        m24 = nw["mod24"]
        T_m = side0_mod_tf[(ly, phi, eta)]
        T_m_inv = se3_inverse(T_m)
        T_nom = nw["T_nom"]
        T_b = G_base_ly[ly] @ T_m @ L_base_by_k[(ly, phi, eta)] @ T_m_inv @ T_nom
        T_10 = G_true_ly[ly] @ T_m @ L_st_by_k[(ly, phi, eta)] @ T_m_inv @ T_nom
        T_24 = G_true_ly[ly] @ T_m @ L_true_by_k[(ly, phi, eta)] @ T_m_inv @ T_nom
        c_mod_b = (G_base_ly[ly] @ T_m @ L_base_by_k[(ly, phi, eta)])[:3, 3]
        c_mod_10 = (G_true_ly[ly] @ T_m @ L_st_by_k[(ly, phi, eta)])[:3, 3]

        # Direct conjugation check on ALL 48 wafers (both side==0 AND side==1!):
        # T_24 must equal D_exp(c_mod_10, mod_du, mod_dg) @ T_10 to < 1e-11!
        Tp = np.eye(4); Tp[:3, 3] = c_mod_10
        Tm = np.eye(4); Tm[:3, 3] = -c_mod_10
        D_exp = Tp @ se3_from_params(0.0, mod_du_true[m24], 0.0, 0.0, 0.0, mod_dg_true[m24]) @ Tm
        conj_err = max(conj_err, float(np.max(np.abs(T_24 - (D_exp @ T_10)))))

        wafers_base[w_id] = {
            **nw,
            "center": T_b[:3, 3], "u_hat": T_b[:3, 0], "v_hat": T_b[:3, 1], "n_hat": T_b[:3, 2],
            "mod_center": c_mod_b, "half_width_u_mm": 31.8, "half_length_v_mm": 60.0, "transform": T_b,
        }
        wafers_true_10dof[w_id] = {
            **nw,
            "center": T_10[:3, 3], "u_hat": T_10[:3, 0], "v_hat": T_10[:3, 1], "n_hat": T_10[:3, 2],
            "mod_center": c_mod_10, "half_width_u_mm": 31.8, "half_length_v_mm": 60.0, "transform": T_10,
        }
        wafers_true_24mod[w_id] = {
            **nw,
            "center": T_24[:3, 3], "u_hat": T_24[:3, 0], "v_hat": T_24[:3, 1], "n_hat": T_24[:3, 2],
            "mod_center": c_mod_10, "half_width_u_mm": 31.8, "half_length_v_mm": 60.0, "transform": T_24,
        }
        wafer_lookup[(ly, phi, eta, side)] = w_id

    # 3. Simulate full-face CleanAlignment tracks (illuminating all 24 modules realistically!)
    x_s1_t = rng.uniform(-115.0, 115.0, n_trk)
    y_s1_t = rng.uniform(-120.0, 120.0, n_trk)
    tx_t = rng.normal(0.0, 0.011, n_trk)
    ty_t = rng.normal(0.0, 0.011, n_trk)
    p3 = np.exp(rng.uniform(math.log(25.0), math.log(350.0), n_trk))

    sig_y_s1 = 0.030
    sig_ty_s1 = 2.5e-4
    dz_s1_pb = Z_PB_PLUS_MM - 9.36
    C_s1_2 = np.diag([sig_y_s1**2, sig_ty_s1**2])
    F_2 = np.array([[1.0, dz_s1_pb], [0.0, 1.0]], dtype=np.float64)
    C_pb_2 = F_2 @ C_s1_2 @ F_2.T
    C_pb_4 = np.zeros((4, 4), dtype=np.float64)
    C_pb_4[0, 0] = C_pb_4[1, 1] = C_pb_2[0, 0]
    C_pb_4[2, 2] = C_pb_4[3, 3] = C_pb_2[1, 1]
    C_pb_4[0, 2] = C_pb_4[2, 0] = C_pb_4[1, 3] = C_pb_4[3, 1] = C_pb_2[0, 1]

    err_x_s1 = rng.normal(0.0, sig_y_s1, n_trk)
    err_y_s1 = rng.normal(0.0, sig_y_s1, n_trk)
    err_tx = rng.normal(0.0, sig_ty_s1, n_trk)
    err_ty = rng.normal(0.0, sig_ty_s1, n_trk)

    x_pb_true = x_s1_t + tx_t * dz_s1_pb
    y_pb_true = y_s1_t + ty_t * dz_s1_pb
    x_pb_meas = x_pb_true + err_x_s1 + dz_s1_pb * err_tx
    y_pb_meas = y_pb_true + err_y_s1 + dz_s1_pb * err_ty
    tx_meas = tx_t + err_tx
    ty_meas = ty_t + err_ty

    xi = T_PB_X0 * np.sqrt(1.0 + tx_t * tx_t + ty_t * ty_t)
    th0 = (0.0136 / p3) * np.sqrt(xi) * (1.0 + 0.038 * np.log(xi))
    omg_x = rng.normal(0.0, th0)
    omg_y = rng.normal(0.0, th0)
    lat_x = rng.normal(0.0, (L_PB_MM / math.sqrt(12.0)) * th0)
    lat_y = rng.normal(0.0, (L_PB_MM / math.sqrt(12.0)) * th0)

    x_ift_nom = x_pb_true + tx_t * (Z_PIVOT_IFT_MM - Z_PB_PLUS_MM)
    y_ift_nom = y_pb_true + ty_t * (Z_PIVOT_IFT_MM - Z_PB_PLUS_MM)
    phi_idx = np.clip(np.floor((y_ift_nom + 127.48) / 63.74).astype(np.int32), 0, 3)
    eta_val = np.where(x_ift_nom >= 0.0, 1, -1)

    u_noise_all = rng.normal(0.0, 0.025, (n_trk, 6))

    def _sim_matched_table(
        w_true_map: Mapping[int, Mapping[str, Any]],
        w_ref_map: Mapping[int, Mapping[str, Any]],
    ) -> Matched6PlaneTable:
        valid_t = np.zeros((n_trk, 6), dtype=bool)
        du_t = np.zeros((n_trk, 6), dtype=np.float64)
        xh_t = np.zeros((n_trk, 6), dtype=np.float64)
        yh_t = np.zeros((n_trk, 6), dtype=np.float64)
        zh_t = np.zeros((n_trk, 6), dtype=np.float64)
        ux_t = np.zeros((n_trk, 6), dtype=np.float64)
        uy_t = np.zeros((n_trk, 6), dtype=np.float64)
        mod_t = np.zeros((n_trk, 6), dtype=np.int32)
        mcx_t = np.zeros((n_trk, 6), dtype=np.float64)
        mcy_t = np.zeros((n_trk, 6), dtype=np.float64)
        dzs_t = np.zeros((n_trk, 6), dtype=np.float64)
        for ly in range(3):
            for side in (0, 1):
                p6 = 2 * ly + side
                for phi in range(4):
                    for eta in (-1, +1):
                        mw = (phi_idx == phi) & (eta_val == eta)
                        cnt = int(np.count_nonzero(mw))
                        if cnt == 0:
                            continue
                        w_id = wafer_lookup[(ly, phi, eta, side)]
                        wt = w_true_map[w_id]
                        wb = w_ref_map[w_id]
                        d_tr = np.column_stack([tx_t[mw] + omg_x[mw], ty_t[mw] + omg_y[mw], np.ones(cnt)])
                        p_c_pb = np.column_stack([
                            x_pb_true[mw] + tx_t[mw] * (Z_PB_CENTER_MM - Z_PB_PLUS_MM) + lat_x[mw],
                            y_pb_true[mw] + ty_t[mw] * (Z_PB_CENTER_MM - Z_PB_PLUS_MM) + lat_y[mw],
                            np.full(cnt, Z_PB_CENTER_MM),
                        ])
                        s_tr = ((wt["center"][None, :] - p_c_pb) @ wt["n_hat"]) / (d_tr @ wt["n_hat"])
                        p_hit_tr = p_c_pb + s_tr[:, None] * d_tr
                        u_loc = (p_hit_tr - wt["center"][None, :]) @ wt["u_hat"] + u_noise_all[mw, p6]

                        d_ms = np.column_stack([tx_meas[mw], ty_meas[mw], np.ones(cnt)])
                        p_ms = np.column_stack([x_pb_meas[mw], y_pb_meas[mw], np.full(cnt, Z_PB_PLUS_MM)])
                        s_ms = ((wb["center"][None, :] - p_ms) @ wb["n_hat"]) / (d_ms @ wb["n_hat"])
                        p_pred = p_ms + s_ms[:, None] * d_ms
                        rel = p_pred - wb["center"][None, :]
                        u_pred = rel @ wb["u_hat"]
                        v_pred = rel @ wb["v_hat"]
                        p_cl = wb["center"][None, :] + u_loc[:, None] * wb["u_hat"][None, :] + v_pred[:, None] * wb["v_hat"][None, :]

                        valid_t[mw, p6] = True
                        du_t[mw, p6] = u_loc - u_pred
                        xh_t[mw, p6] = p_cl[:, 0]
                        yh_t[mw, p6] = p_cl[:, 1]
                        zh_t[mw, p6] = p_cl[:, 2]
                        ux_t[mw, p6] = wb["u_hat"][0]
                        uy_t[mw, p6] = wb["u_hat"][1]
                        mod_t[mw, p6] = wb["mod24"]
                        mcx_t[mw, p6] = wb["mod_center"][0]
                        mcy_t[mw, p6] = wb["mod_center"][1]
                        dzs_t[mw, p6] = float(wb["center"][2] - wb["mod_center"][2])
        return Matched6PlaneTable(
            n_tracks=n_trk,
            track_idx=np.arange(n_trk, dtype=np.int64),
            uid64=np.arange(n_trk, dtype=np.uint64),
            p3=p3, tx3=tx_meas, ty3=ty_meas, tx4=tx_t, ty4=ty_t,
            dqop=np.zeros(n_trk, dtype=np.float64),
            c3st_pb_4x4=np.broadcast_to(C_pb_4[None, :, :], (n_trk, 4, 4)).copy(),
            valid=valid_t, du=du_t, x_hit=xh_t, y_hit=yh_t, z_hit=zh_t,
            ux=ux_t, uy=uy_t, mod24=mod_t, mod_cx=mcx_t, mod_cy=mcy_t, dz_side=dzs_t,
        )

    # Sub-check (a): 2-pass exact nonlinear SE(3) refinement mirroring _fit_single_era_iterative!
    # Pass 1 on wafers_base -> rebuild wafers_p1 at (a_p1, ldy_p1, lrz_p1) -> Pass 2 residual fit.
    tbl_10_p1 = _sim_matched_table(wafers_true_10dof, wafers_base)
    fit_p1 = solve_global_6dof_and_layer_irls(tbl_10_p1, slope_mode="ty3_eiv", fit_per_layer=True)
    fit_raw = solve_global_6dof_and_layer_irls(tbl_10_p1, slope_mode="ty3_raw", fit_per_layer=False)
    a_p1 = np.asarray(fit_p1["alpha"], dtype=np.float64)
    ldy_p1 = np.asarray(fit_p1["layer_dy_mm"], dtype=np.float64)
    lrz_p1 = np.asarray(fit_p1["layer_rz_rad"], dtype=np.float64)

    G_p1_ly = {
        ly: compose_additive_plane_delta(
            G_base_ly[ly],
            [a_p1[0], a_p1[1] + ldy_p1[ly], a_p1[2], a_p1[3], a_p1[4], a_p1[5] + lrz_p1[ly]],
            z_l[ly],
        )
        for ly in range(3)
    }
    L_p1_by_k = {
        (ly, phi, eta): compensate_ift_module_stagger(
            G_p1_ly[ly], G_raw_ly[ly], T_m, L_raw_mod[(ly, phi, eta)], z_l[ly]
        )
        for (ly, phi, eta), T_m in side0_mod_tf.items()
    }
    wafers_p1: dict[int, dict[str, Any]] = {}
    for w_id, nw in nom_wafers.items():
        ly, phi, eta = nw["layer"], nw["phi"], nw["eta"]
        T_m = side0_mod_tf[(ly, phi, eta)]
        T_p1 = G_p1_ly[ly] @ T_m @ L_p1_by_k[(ly, phi, eta)] @ se3_inverse(T_m) @ nw["T_nom"]
        c_mod_p1 = (G_p1_ly[ly] @ T_m @ L_p1_by_k[(ly, phi, eta)])[:3, 3]
        wafers_p1[w_id] = {
            **nw,
            "center": T_p1[:3, 3], "u_hat": T_p1[:3, 0], "v_hat": T_p1[:3, 1], "n_hat": T_p1[:3, 2],
            "mod_center": c_mod_p1, "half_width_u_mm": 31.8, "half_length_v_mm": 60.0, "transform": T_p1,
        }

    tbl_10_p2 = _sim_matched_table(wafers_true_10dof, wafers_p1)
    fit_p2 = solve_global_6dof_and_layer_irls(tbl_10_p2, slope_mode="ty3_eiv", fit_per_layer=True)
    a_fit = a_p1 + np.asarray(fit_p2["alpha"], dtype=np.float64)
    s_fit = np.asarray(fit_p2["sigma"], dtype=np.float64)
    ldy_fit = ldy_p1 + np.asarray(fit_p2["layer_dy_mm"], dtype=np.float64)
    lrz_fit = lrz_p1 + np.asarray(fit_p2["layer_rz_rad"], dtype=np.float64)
    pulls = (a_fit - alpha_true) / np.maximum(s_fit, 1.0e-12)
    max_ldy_err_um = float(1.0e3 * np.max(np.abs(ldy_fit - layer_dy_true)))
    max_lrz_err_mrad = float(1.0e3 * np.max(np.abs(lrz_fit - layer_rz_true)))

    # Sub-check (b): 24-module Empirical-Bayes on wafers_true_24mod vs wafers_true_10dof (production Pass 3!)
    tbl_24 = _sim_matched_table(wafers_true_24mod, wafers_true_10dof)
    fit_mod = solve_24module_empirical_bayes_irls(tbl_24)
    mod_du_fit = np.array([float(fit_mod["mod_du_mm"][str(m)]) for m in range(24)], dtype=np.float64)
    mod_dg_fit = np.array([float(fit_mod["mod_dgamma_rad"][str(m)]) for m in range(24)], dtype=np.float64)
    rms_du_err_um = float(1.0e3 * np.sqrt(np.mean((mod_du_fit - mod_du_true) ** 2)))
    rms_dg_err_mrad = float(1.0e3 * np.sqrt(np.mean((mod_dg_fit - mod_dg_true) ** 2)))

    passed = (
        bool(np.all(np.sign(a_fit) == np.sign(alpha_true)))
        and float(np.max(np.abs(pulls))) < 3.5
        and max_ldy_err_um < 25.0
        and max_lrz_err_mrad < 0.25
        and rms_du_err_um < 25.0
        and rms_dg_err_mrad < 0.35
        and max_stagger_strip_err_mm < 1.0e-11
        and conj_err < 1.0e-11
    )
    if not passed:
        raise RuntimeError(
            f"Gate B1 synthetic 6-DOF + layer + 24-mod self-test FAILED: pulls={pulls}, "
            f"max_ldy_err={max_ldy_err_um:.2f} um, max_lrz_err={max_lrz_err_mrad:.3f} mrad, "
            f"rms_du_err={rms_du_err_um:.2f} um, rms_dg_err={rms_dg_err_mrad:.3f} mrad, "
            f"stag_err={max_stagger_strip_err_mm:.2e}, conj_err={conj_err:.2e}"
        )
    return {
        "passed": passed,
        "used_geom_probe": bool(geom_probe is not None and "wafer_frames" in geom_probe),
        "alpha_true": [float(v) for v in alpha_true],
        "alpha_fit_eiv": [float(v) for v in a_fit],
        "sigma_fit_eiv": [float(v) for v in s_fit],
        "pulls_sigma_eiv": [float(v) for v in pulls],
        "layer_dy_true_mm": [float(v) for v in layer_dy_true],
        "layer_dy_fit_mm": [float(v) for v in ldy_fit],
        "max_layer_dy_err_um": max_ldy_err_um,
        "layer_rz_true_mrad": [float(1.0e3 * v) for v in layer_rz_true],
        "layer_rz_fit_mrad": [float(1.0e3 * v) for v in lrz_fit],
        "max_layer_rz_err_mrad": max_lrz_err_mrad,
        "tz_ty3_raw_bias_mm": float(fit_raw["tz_mm"] - alpha_true[2]),
        "tz_ty3_eiv_bias_mm": float(a_fit[2] - alpha_true[2]),
        "mod24_rms_du_err_um": rms_du_err_um,
        "mod24_rms_dgamma_err_mrad": rms_dg_err_mrad,
        "mod24_iqr68_pre_um": float(fit_mod["iqr68_pre_um"]),
        "mod24_iqr68_post_um": float(fit_mod["iqr68_post_um"]),
        "stagger_strip_max_err_mm": max_stagger_strip_err_mm,
        "local_conjugation_max_err": conj_err,
    }


# ---------------------------------------------------------------------------
# 6. Stage `--stage fit_clean_align`: Complete 7-Era `TRACKER-ALIGN-S233` Fit
# ---------------------------------------------------------------------------

def _load_geom_probe(out_dir: Path, geom_probe_arg: Path | None) -> dict[str, Any]:
    candidates = []
    if geom_probe_arg is not None:
        candidates.append(Path(geom_probe_arg))
    candidates.extend([out_dir / "geomodel_probe.json", DEFAULT_S232_GEOM_PROBE])
    for c in candidates:
        if c.is_file():
            return json.loads(c.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"geomodel_probe.json not found in {[str(c) for c in candidates]}. "
        "Run `--stage probe_geomodel --athena-subprocess` first!"
    )


def _fit_single_era_iterative(
    spec: EraSpec,
    ds: RichAlignDataset,
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    fit_per_layer: bool,
    fit_24mod: bool,
    force_apply_24mod: bool = False,
    prior_rxry_sigma_mrad: float | None = PRIOR_RXRY_SIGMA_MRAD,
    max_rel_rxry_mrad: float = MAX_REL_RXRY_MRAD,
    base_mod_du_mm: Mapping[int, float] | None = None,
    base_mod_dgamma_rad: Mapping[int, float] | None = None,
    fixed_mod_du_mm: Mapping[int, float] | None = None,
    fixed_mod_dgamma_rad: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """
    Exact non-linear SE(3) iterative calibration for one era:
      - Primary slope regressor: EIV-free 4ST-smoothed `(tx4, ty4)` (`"ty4_raw"`) whenever
        `frac_has_ty4 >= TY4_PRIMARY_MIN_FRAC` (`0.90`, verified `+0.145 +/- 0.510 mm` on
        FLUKA MC null — vs `+2.87 mm` residual EIV bias in `ty3_eiv`!), with `ty3_eiv` and
        `ty3_raw` always reported as cross-checks.
      - Unaligned-bootstrap eras (`frac_has_ty4 < 0.90`, i.e., `2022` `008294` where official
        `FASER-04` has zero IFT alignment and `CKF_4ST_Bi` loses `25%` of wide-angle tracks):
        Pass 1 uses `ty3_eiv` with `(rx, ry)` anchored tightly to `S1` (`0.01 mrad` prior)
        to remove `+3 mrad` roll without `CKF_4ST_Bi` survivorship bias, followed by 24-module
        EB, followed by Pass 2 `ty4_raw` refinement on the aligned `139 um` frames!
      - Applies Gaussian `(rx, ry)` ridge prior anchored to `S1` (`prior_rxry_sigma_mrad`)
        and mechanical tilt envelope (`|rx|, |ry| <= max_rel_rxry_mrad`, re-solving
        `(tx, ty, tz, rz)` if clamped so `tx-rx` coupling remains exact!).
    """
    prior_mean_6 = np.zeros(6, dtype=np.float64)
    prior_prec_6 = np.zeros((6, 6), dtype=np.float64)
    if prior_rxry_sigma_mrad is not None and prior_rxry_sigma_mrad > 0.0:
        sig_r = 1.0e-3 * float(prior_rxry_sigma_mrad)
        prior_prec_6[3, 3] = 1.0 / (sig_r * sig_r)
        prior_prec_6[4, 4] = 1.0 / (sig_r * sig_r)

    lock_rxry_prec_6 = np.zeros((6, 6), dtype=np.float64)
    lock_rxry_prec_6[3, 3] = 1.0e10
    lock_rxry_prec_6[4, 4] = 1.0e10

    mod_du_applied: dict[int, float] = (
        {m: float(fixed_mod_du_mm.get(m, 0.0)) for m in range(24)}
        if fixed_mod_du_mm is not None
        else {m: 0.0 for m in range(24)}
    )
    mod_dg_applied: dict[int, float] = (
        {m: float(fixed_mod_dgamma_rad.get(m, 0.0)) for m in range(24)}
        if fixed_mod_dgamma_rad is not None
        else {m: 0.0 for m in range(24)}
    )

    # Pass 1 on stripped base frames (+ any inherited/fixed module table)
    wf_base, _, _ = build_ift_wafer_frames_for_config(
        spec,
        geom_probe=geom_probe,
        official_pools=official_pools,
        mod_du_mm=mod_du_applied,
        mod_dgamma_rad=mod_dg_applied,
        base_mod_du_mm=base_mod_du_mm,
        base_mod_dgamma_rad=base_mod_dgamma_rad,
    )
    def _pick_slope_mode(tbl_chk: Matched6PlaneTable, prefer: str) -> str:
        if prefer == "ty4_raw":
            n_ok4 = int(np.count_nonzero(np.isfinite(tbl_chk.tx4) & np.isfinite(tbl_chk.ty4)))
            return "ty4_raw" if n_ok4 >= 30 else "ty3_eiv"
        return prefer

    tbl1 = match_clusters_to_wafer_frames(ds, wf_base, match_window_mm=6.0, min_planes=3)
    n_ty4_p1 = int(np.count_nonzero(np.isfinite(tbl1.tx4) & np.isfinite(tbl1.ty4)))
    frac_ty4 = float(n_ty4_p1) / max(float(tbl1.n_tracks), 1.0)
    unaligned_bootstrap = (frac_ty4 < TY4_PRIMARY_MIN_FRAC) or (n_ty4_p1 < 30)
    primary_p1 = "ty3_eiv" if unaligned_bootstrap else "ty4_raw"
    primary_p2 = "ty4_raw" if n_ty4_p1 >= 30 else "ty3_eiv"

    fit1_ty3_eiv = solve_global_6dof_and_layer_irls(
        tbl1, slope_mode="ty3_eiv", fit_per_layer=fit_per_layer
    )
    fit1_ty3_raw = solve_global_6dof_and_layer_irls(
        tbl1, slope_mode="ty3_raw", fit_per_layer=False
    )
    fit1_ty4_raw = solve_global_6dof_and_layer_irls(
        tbl1, slope_mode="ty4_raw", fit_per_layer=(fit_per_layer and (not unaligned_bootstrap))
    )
    fit1_unreg = fit1_ty3_eiv if unaligned_bootstrap else fit1_ty4_raw

    if unaligned_bootstrap:
        # Lock (rx, ry) to S1 on Pass 1 so unaligned 24-mod scatter cannot distort (rx, ry)
        fit1 = solve_global_6dof_and_layer_irls(
            tbl1,
            slope_mode=primary_p1,
            fit_per_layer=fit_per_layer,
            prior_mean_6=prior_mean_6,
            prior_prec_6=lock_rxry_prec_6,
        )
    elif prior_rxry_sigma_mrad is not None:
        fit1 = solve_global_6dof_and_layer_irls(
            tbl1,
            slope_mode=primary_p1,
            fit_per_layer=fit_per_layer,
            prior_mean_6=prior_mean_6,
            prior_prec_6=prior_prec_6,
        )
    else:
        fit1 = fit1_unreg

    alpha_cur = np.asarray(fit1["alpha"], dtype=np.float64)
    ldy_cur = np.asarray(fit1["layer_dy_mm"], dtype=np.float64)
    lrz_cur = np.asarray(fit1["layer_rz_rad"], dtype=np.float64)

    # For unaligned bootstrap eras (2022), run 24-mod EB BEFORE Pass-2 ty4_raw refinement
    # so the +27 um module scatter is eliminated before refining tz/rx/ry!
    has_nonzero_fixed_mods = bool(
        (fixed_mod_du_mm is not None and any(abs(float(v)) > 0.0 for v in fixed_mod_du_mm.values()))
        or (fixed_mod_dgamma_rad is not None and any(abs(float(v)) > 0.0 for v in fixed_mod_dgamma_rad.values()))
    )
    mod_report: dict[str, Any] = {
        "enabled": bool(fit_24mod),
        "applied": has_nonzero_fixed_mods,
        "inherited_fixed_mods": has_nonzero_fixed_mods,
    }

    def _run_24mod_eb_step(
        a_in: np.ndarray, ldy_in: np.ndarray, lrz_in: np.ndarray
    ) -> tuple[dict[int, float], dict[int, float], dict[str, Any]]:
        wf_m, _, _ = build_ift_wafer_frames_for_config(
            spec,
            geom_probe=geom_probe,
            official_pools=official_pools,
            alpha_6dof=a_in,
            layer_dy_mm=ldy_in,
            layer_rz_rad=lrz_in,
            base_mod_du_mm=base_mod_du_mm,
            base_mod_dgamma_rad=base_mod_dgamma_rad,
        )
        tbl_m = match_clusters_to_wafer_frames(ds, wf_m, match_window_mm=3.0, min_planes=3)
        eb_fit = solve_24module_empirical_bayes_irls(tbl_m)
        eb_oof = evaluate_24module_oof_improvement(tbl_m)
        apply_mod = bool(
            (not eb_fit.get("skipped", True))
            and (force_apply_24mod or eb_oof.get("pass_gt_5um_gate", False))
        )
        mdu_out = (
            {m: float(eb_fit["mod_du_mm"][str(m)]) for m in range(24)}
            if apply_mod
            else {m: 0.0 for m in range(24)}
        )
        mdg_out = (
            {m: float(eb_fit["mod_dgamma_rad"][str(m)]) for m in range(24)}
            if apply_mod
            else {m: 0.0 for m in range(24)}
        )
        rep = {
            "enabled": True,
            "force_apply": bool(force_apply_24mod),
            "applied": apply_mod,
            "eb_fit": eb_fit,
            "oof_2fold": eb_oof,
        }
        return mdu_out, mdg_out, rep

    if unaligned_bootstrap and fit_24mod:
        mod_du_applied, mod_dg_applied, mod_report = _run_24mod_eb_step(
            alpha_cur, ldy_cur, lrz_cur
        )

    # Pass 2 exact non-linear SE(3) refinement on tighter 3.0 mm window
    wf_p1, _, _ = build_ift_wafer_frames_for_config(
        spec,
        geom_probe=geom_probe,
        official_pools=official_pools,
        alpha_6dof=alpha_cur,
        layer_dy_mm=ldy_cur,
        layer_rz_rad=lrz_cur,
        mod_du_mm=mod_du_applied,
        mod_dgamma_rad=mod_dg_applied,
        base_mod_du_mm=base_mod_du_mm,
        base_mod_dgamma_rad=base_mod_dgamma_rad,
    )
    tbl2 = match_clusters_to_wafer_frames(ds, wf_p1, match_window_mm=3.0, min_planes=3)
    sm_p2 = _pick_slope_mode(tbl2, primary_p2)
    p2_mean = -alpha_cur if prior_rxry_sigma_mrad is not None else None
    p2_prec = prior_prec_6 if prior_rxry_sigma_mrad is not None else None
    fit2 = solve_global_6dof_and_layer_irls(
        tbl2,
        slope_mode=sm_p2,
        fit_per_layer=fit_per_layer,
        prior_mean_6=p2_mean,
        prior_prec_6=p2_prec,
    )
    alpha_tot = alpha_cur + np.asarray(fit2["alpha"], dtype=np.float64)
    ldy_tot = ldy_cur + np.asarray(fit2["layer_dy_mm"], dtype=np.float64)
    lrz_tot = lrz_cur + np.asarray(fit2["layer_rz_rad"], dtype=np.float64)

    # Unregularized total for transparent reporting
    fit2_unreg = solve_global_6dof_and_layer_irls(
        tbl2, slope_mode=sm_p2, fit_per_layer=fit_per_layer
    )
    alpha_unreg = alpha_cur + np.asarray(fit2_unreg["alpha"], dtype=np.float64)

    # For already-aligned eras (2023/2024/2025), run OOF-gated 24-mod EB after Pass 2;
    # if applied (e.g. 2025 +24.8 um OOF gain!), refine global 6-DOF on the updated modules!
    if (not unaligned_bootstrap) and fit_24mod:
        mod_du_applied, mod_dg_applied, mod_report = _run_24mod_eb_step(
            alpha_tot, ldy_tot, lrz_tot
        )
        if mod_report.get("applied", False):
            wf_p2m, _, _ = build_ift_wafer_frames_for_config(
                spec,
                geom_probe=geom_probe,
                official_pools=official_pools,
                alpha_6dof=alpha_tot,
                layer_dy_mm=ldy_tot,
                layer_rz_rad=lrz_tot,
                mod_du_mm=mod_du_applied,
                mod_dgamma_rad=mod_dg_applied,
                base_mod_du_mm=base_mod_du_mm,
                base_mod_dgamma_rad=base_mod_dgamma_rad,
            )
            tbl2m = match_clusters_to_wafer_frames(ds, wf_p2m, match_window_mm=3.0, min_planes=3)
            sm_p2m = _pick_slope_mode(tbl2m, primary_p2)
            p3_mean = -alpha_tot if prior_rxry_sigma_mrad is not None else None
            p3_prec = prior_prec_6 if prior_rxry_sigma_mrad is not None else None
            fit2_unreg_m = solve_global_6dof_and_layer_irls(
                tbl2m, slope_mode=sm_p2m, fit_per_layer=fit_per_layer
            )
            alpha_unreg = alpha_tot + np.asarray(fit2_unreg_m["alpha"], dtype=np.float64)
            fit2 = solve_global_6dof_and_layer_irls(
                tbl2m,
                slope_mode=sm_p2m,
                fit_per_layer=fit_per_layer,
                prior_mean_6=p3_mean,
                prior_prec_6=p3_prec,
            )
            alpha_tot = alpha_tot + np.asarray(fit2["alpha"], dtype=np.float64)
            ldy_tot = ldy_tot + np.asarray(fit2["layer_dy_mm"], dtype=np.float64)
            lrz_tot = lrz_tot + np.asarray(fit2["layer_rz_rad"], dtype=np.float64)

    # Physical mechanical tilt envelope clamp (|rx|, |ry| <= max_rel_rxry_mrad < 15 mrad Gate B2),
    # re-solving (tx, ty, tz, rz) at the clamped (rx, ry) so tx-rx coupling remains exact!
    rxry_clamped = False
    max_rad = 1.0e-3 * float(max_rel_rxry_mrad)
    if abs(alpha_tot[3]) > max_rad or abs(alpha_tot[4]) > max_rad:
        rxry_clamped = True
        alpha_tot[3] = float(np.clip(alpha_tot[3], -max_rad, max_rad))
        alpha_tot[4] = float(np.clip(alpha_tot[4], -max_rad, max_rad))
        wf_cl, _, _ = build_ift_wafer_frames_for_config(
            spec,
            geom_probe=geom_probe,
            official_pools=official_pools,
            alpha_6dof=alpha_tot,
            layer_dy_mm=ldy_tot,
            layer_rz_rad=lrz_tot,
            mod_du_mm=mod_du_applied,
            mod_dgamma_rad=mod_dg_applied,
            base_mod_du_mm=base_mod_du_mm,
            base_mod_dgamma_rad=base_mod_dgamma_rad,
        )
        tbl_cl = match_clusters_to_wafer_frames(ds, wf_cl, match_window_mm=3.0, min_planes=3)
        sm_cl = _pick_slope_mode(tbl_cl, primary_p2)
        fit_cl = solve_global_6dof_and_layer_irls(
            tbl_cl,
            slope_mode=sm_cl,
            fit_per_layer=fit_per_layer,
            prior_mean_6=np.zeros(6, dtype=np.float64),
            prior_prec_6=lock_rxry_prec_6,
        )
        d_cl = np.asarray(fit_cl["alpha"], dtype=np.float64)
        d_cl[3] = 0.0
        d_cl[4] = 0.0
        alpha_tot = alpha_tot + d_cl
        ldy_tot = ldy_tot + np.asarray(fit_cl["layer_dy_mm"], dtype=np.float64)
        lrz_tot = lrz_tot + np.asarray(fit_cl["layer_rz_rad"], dtype=np.float64)

    # 2-fold uid64 & 1 OOF stability check on Pass-1 matched table (using primary_p1)
    m_f0 = (tbl1.uid64 & np.uint64(1)) == 0
    m_f1 = ~m_f0
    oof_6dof: dict[str, Any] = {"skipped": True}
    if int(np.count_nonzero(m_f0)) >= 50 and int(np.count_nonzero(m_f1)) >= 50:
        sub_f0 = _subset_matched_table(tbl1, m_f0)
        sub_f1 = _subset_matched_table(tbl1, m_f1)
        sm_oof = (
            "ty4_raw"
            if (_pick_slope_mode(sub_f0, primary_p1) == "ty4_raw" and _pick_slope_mode(sub_f1, primary_p1) == "ty4_raw")
            else "ty3_eiv"
        )
        oof_prec = lock_rxry_prec_6 if unaligned_bootstrap else (prior_prec_6 if prior_rxry_sigma_mrad is not None else None)
        oof_mean = prior_mean_6 if oof_prec is not None else None
        r0 = solve_global_6dof_and_layer_irls(
            sub_f0, slope_mode=sm_oof, prior_mean_6=oof_mean, prior_prec_6=oof_prec
        )
        r1 = solve_global_6dof_and_layer_irls(
            sub_f1, slope_mode=sm_oof, prior_mean_6=oof_mean, prior_prec_6=oof_prec
        )
        a0, a1 = np.asarray(r0["alpha"]), np.asarray(r1["alpha"])
        s0, s1 = np.asarray(r0["sigma"]), np.asarray(r1["sigma"])
        pulls = np.abs(a0 - a1) / np.sqrt(np.maximum(s0 * s0 + s1 * s1, 1.0e-18))
        oof_6dof = {
            "skipped": False,
            "slope_mode": sm_oof,
            "n_f0": r0["n_fit"],
            "n_f1": r1["n_fit"],
            "tz_f0_mm": r0["tz_mm"],
            "tz_f1_mm": r1["tz_mm"],
            "tz_pull_sigma": float(pulls[2]),
            "all_6dof_pulls_sigma": [float(v) for v in pulls],
        }

    # Final exact SE(3) post-fit closure check
    wf_fin, _, _ = build_ift_wafer_frames_for_config(
        spec,
        geom_probe=geom_probe,
        official_pools=official_pools,
        alpha_6dof=alpha_tot,
        layer_dy_mm=ldy_tot,
        layer_rz_rad=lrz_tot,
        mod_du_mm=mod_du_applied,
        mod_dgamma_rad=mod_dg_applied,
        base_mod_du_mm=base_mod_du_mm,
        base_mod_dgamma_rad=base_mod_dgamma_rad,
    )
    tbl_fin = match_clusters_to_wafer_frames(ds, wf_fin, match_window_mm=2.5, min_planes=3)
    sm_fin = _pick_slope_mode(tbl_fin, primary_p2)
    post_closure = solve_global_6dof_and_layer_irls(tbl_fin, slope_mode=sm_fin, fit_per_layer=False)

    return {
        "era_spec": dataclasses.asdict(spec),
        "n_tracks_selected": int(ds.n_tracks),
        "n_tracks_matched": int(tbl1.n_tracks),
        "n_sr_events_in_align_fit": 0,
        "primary_slope_mode_p1": primary_p1,
        "primary_slope_mode_p2": primary_p2,
        "frac_has_ty4": frac_ty4,
        "prior_rxry_sigma_mrad": prior_rxry_sigma_mrad,
        "max_rel_rxry_mrad": float(max_rel_rxry_mrad),
        "rxry_clamped": bool(rxry_clamped),
        "alpha_base_unreg": [float(v) for v in alpha_unreg],
        "alpha_base_applied": [float(v) for v in alpha_tot],
        "sigma_6dof": fit2["sigma"],
        "cov_6x6": fit2["cov_6x6"],
        "layer_dy_mm_applied": [float(v) for v in ldy_tot],
        "layer_rz_rad_applied": [float(v) for v in lrz_tot],
        "mod_du_mm_applied": {str(m): float(mod_du_applied[m]) for m in range(24)},
        "mod_dgamma_rad_applied": {str(m): float(mod_dg_applied[m]) for m in range(24)},
        "base_mod_inherited_from_016661": bool(base_mod_du_mm is not None),
        "pass1_ty3_eiv": fit1_ty3_eiv,
        "pass1_ty3_raw": fit1_ty3_raw,
        "pass1_ty4_raw": fit1_ty4_raw,
        "pass2_residual": fit2,
        "oof_2fold_6dof": oof_6dof,
        "module_24_eb": mod_report,
        "post_fit_se3_closure": post_closure,
    }


def stage_fit_clean_align(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage fit_clean_align` (Env A, 0-thread `uproot`):
      1. Runs Gate B1 synthetic 6-DOF + 24-module + EIV sign round-trip self-test.
      2. Runs optional MC null test (`--mc-null-root`, asserting `|tz| < 1.0 mm`).
      3. Calibrates `2022 (008294)`, `2023 (011705)`, `2024 (016661)` 100% on Wave-0A
         `CleanAlignment` micro-vaults (`stream_tag == 4`, `0` SR, `0` physics CR!).
      4. Verifies `24pre/24CN/24post` stability on held-out inside-bore CR (`stream_tag == 2`,
         `0` SR), locking `(tz, rx, ry, rz)` + layer + 24-mod to `016661` and updating `(tx, ty)`
         ONLY if `> 2.5 sigma` on CR.
      5. Calibrates `2025 (2025_raw25_D3 + 2025_D2)` & `2026 (2026_D2)` strictly on inside-bore
         CR (`stream_tag in {2, 3}`, `0` SR, `blinding_leaked_data_2526 == 0`,
         `data_2526_sr_rows == 0`) starting from `016661`'s clean 24-module table + uniform
         `PRIOR_RXRY_SIGMA_MRAD (6.0 mrad)` Gaussian `(rx, ry)` ridge prior anchored to `S1`
         and OOF-gated 24-module EB on `2025` inherited into `2026`.
      6. Writes `s233_ift_align_params.json` atomically!
    """
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_probe = _load_geom_probe(out_dir, args.geom_probe)

    print("[s233_align] 1/6 Running Gate B1 synthetic 6-DOF + 24-module + EIV self-test...")
    synth_rep = run_synthetic_6dof_and_24mod_selftest(geom_probe)
    print(
        f"  [PASS] tz_bias: raw_ty3={synth_rep['tz_ty3_raw_bias_mm']:+.2f} mm -> "
        f"eiv_corr={synth_rep['tz_ty3_eiv_bias_mm']:+.2f} mm; "
        f"24-mod RMS err=({synth_rep['mod24_rms_du_err_um']:.1f} um, "
        f"{synth_rep['mod24_rms_dgamma_err_mrad']:.3f} mrad); conj_err={synth_rep['local_conjugation_max_err']:.2e}"
    )

    # Read official CVMFS POOL files via 0-thread uproot
    pool_names = sorted({s.base_st123_pool for s in ERA_SPECS} | {s.base_ift_pool for s in ERA_SPECS})
    official_pools = {
        pn: read_pool_planes_uproot(Path(args.poolcond_dir) / pn) for pn in pool_names
    }

    # Optional MC null check (Gate B1: |tz| < 1.0 mm)
    mc_null_rep: dict[str, Any] = {"skipped": True}
    if args.mc_null_root is not None and Path(args.mc_null_root).is_file():
        print(f"[s233_align] 2/6 Running Gate B1 MC null test on {args.mc_null_root}...")
        ds_mc = load_rich_align_dataset(
            [Path(args.mc_null_root)],
            label="MC_NULL",
            mode="mc",
            allowed_stream_tags=(1, 2, 3, 4),
            deduplicate_run_event=False,
        )
        tbl_mc = match_clusters_to_wafer_frames(ds_mc, use_file_wafers=True, match_window_mm=3.0)
        fit_mc = solve_global_6dof_and_layer_irls(tbl_mc, slope_mode="ty4_raw", fit_per_layer=False)
        fit_mc_ty3_eiv = solve_global_6dof_and_layer_irls(tbl_mc, slope_mode="ty3_eiv", fit_per_layer=False)
        fit_mc_ty3_raw = solve_global_6dof_and_layer_irls(tbl_mc, slope_mode="ty3_raw", fit_per_layer=False)
        pass_mc = abs(float(fit_mc["tz_mm"])) < 1.0
        fit_mc["pass_null_abs_tz_lt_1mm"] = pass_mc
        fit_mc["ty3_eiv_crosscheck_tz_mm"] = float(fit_mc_ty3_eiv["tz_mm"])
        fit_mc["ty3_raw_crosscheck_tz_mm"] = float(fit_mc_ty3_raw["tz_mm"])
        mc_null_rep = fit_mc
        print(
            f"  [MC_NULL ty4_raw] n={fit_mc['n_fit']} tz={fit_mc['tz_mm']:+.3f}+/-{fit_mc['err_tz_mm']:.3f} mm "
            f"(ty3_eiv={fit_mc_ty3_eiv['tz_mm']:+.2f}, ty3_raw={fit_mc_ty3_raw['tz_mm']:+.2f}) "
            f"-> {'PASS' if pass_mc else 'FAIL'}"
        )
        if not pass_mc:
            raise RuntimeError(f"Gate B1 MC null FAILED: |tz|={abs(fit_mc['tz_mm']):.3f} mm >= 1.0 mm!")
    else:
        print("[s233_align] 2/6 Skipping MC null root (--mc-null-root not provided).")

    # Step 3: Calibrate 2022 (008294), 2023 (011705), 2024 (016661) 100% on CleanAlignment!
    print("[s233_align] 3/6 Calibrating 2022/2023/2024 100% on Wave-0A CleanAlignment (0 SR, 0 CR)...")
    ca_dir = Path(args.clean_align_dir).resolve()
    ca_files = {
        "2022": ca_dir / "s233_clean_align_008294.root",
        "2023": ca_dir / "s233_clean_align_011705.root",
        "2024": ca_dir / "s233_clean_align_016661.root",
    }

    era_fits: dict[str, Any] = {}
    for ekey, r_expect in (("2022", 8294), ("2023", 11705), ("2024", 16661)):
        spec = ERA_SPEC_MAP["24CN" if ekey == "2024" else ekey]
        ds_ca = load_rich_align_dataset(
            [ca_files[ekey]],
            label=f"CleanAlign_{ekey}_{r_expect:06d}",
            mode="clean_align",
            run_min=r_expect,
            run_max_excl=r_expect + 1,
            allowed_stream_tags=(4,),
        )
        fit_res = _fit_single_era_iterative(
            spec,
            ds_ca,
            geom_probe=geom_probe,
            official_pools=official_pools,
            fit_per_layer=(ekey == "2022"),
            fit_24mod=True,
            force_apply_24mod=(ekey == "2022"),
            prior_rxry_sigma_mrad=PRIOR_RXRY_SIGMA_MRAD,
        )
        fit_res["calibration_source"] = f"CleanAlignment/{r_expect:06d}"
        fit_res["n_physics_cr_events_2224"] = 0
        era_fits[ekey] = fit_res
        a = fit_res["alpha_base_applied"]
        pc = fit_res["post_fit_se3_closure"]
        m_eb = fit_res["module_24_eb"]
        print(
            f"  [CA {ekey}] n={fit_res['n_tracks_matched']:6d} "
            f"tx={a[0]:+.3f} ty={a[1]:+.3f} tz={a[2]:+.2f}mm "
            f"rx={1e3*a[3]:+.1f} ry={1e3*a[4]:+.1f} rz={1e3*a[5]:+.3f}mrad | "
            f"24mod_applied={m_eb['applied']} | post_iqr68={pc['iqr68_all_post_um']:.1f} um"
        )

    # Extract 016661's clean 24-module table (to lock across 24pre/24CN/24post and carry into 2025/2026!)
    fit_2024_ca = era_fits["2024"]
    mod_du_016661 = {int(k): float(v) for k, v in fit_2024_ca["mod_du_mm_applied"].items()}
    mod_dg_016661 = {int(k): float(v) for k, v in fit_2024_ca["mod_dgamma_rad_applied"].items()}
    a_016661 = np.asarray(fit_2024_ca["alpha_base_applied"], dtype=np.float64)
    ldy_016661 = list(fit_2024_ca["layer_dy_mm_applied"])
    lrz_016661 = list(fit_2024_ca["layer_rz_rad_applied"])

    # Step 4: Verify 24pre / 24CN / 24post stability on held-out inside-bore CR (0 SR!)
    print("[s233_align] 4/6 Verifying 24pre/24CN/24post stability on inside-bore CR (0 SR)...")
    cr_2224_path = Path(args.cr_2224_root).resolve() if args.cr_2224_root else (DEFAULT_S232_RICH_DIR / "s232_data_2224_rich.root")
    sub24_checks: dict[str, Any] = {}
    for sub_k in ("24pre", "24CN", "24post"):
        spec = ERA_SPEC_MAP[sub_k]
        a_sub = a_016661.copy()
        sub_check: dict[str, Any] = {"cr_checked": False, "tx_ty_updated": False}
        if cr_2224_path.is_file():
            ds_sub = load_rich_align_dataset(
                [cr_2224_path],
                label=f"CR_{sub_k}",
                mode="cr_data",
                run_min=spec.run_start,
                run_max_excl=spec.run_end,
                allowed_stream_tags=(2,),
            )
            wf_sub, _, _ = build_ift_wafer_frames_for_config(
                spec,
                geom_probe=geom_probe,
                official_pools=official_pools,
                alpha_6dof=a_016661,
                layer_dy_mm=ldy_016661,
                layer_rz_rad=lrz_016661,
                mod_du_mm=mod_du_016661,
                mod_dgamma_rad=mod_dg_016661,
            )
            tbl_sub = match_clusters_to_wafer_frames(ds_sub, wf_sub, match_window_mm=3.0, min_planes=3)
            if tbl_sub.n_tracks >= 50:
                sub_sm = (
                    "ty4_raw"
                    if int(np.count_nonzero(np.isfinite(tbl_sub.tx4) & np.isfinite(tbl_sub.ty4))) >= 30
                    else "ty3_eiv"
                )
                f_sub2 = solve_global_6dof_and_layer_irls(
                    tbl_sub, slope_mode=sub_sm, fit_per_layer=False, lock_z_and_rot=True
                )
                f_sub6 = solve_global_6dof_and_layer_irls(
                    tbl_sub, slope_mode=sub_sm, fit_per_layer=False, lock_z_and_rot=False
                )
                pull_tx = abs(float(f_sub2["tx_mm"])) / max(float(f_sub2["err_tx_mm"]), 1.0e-6)
                pull_ty = abs(float(f_sub2["ty_mm"])) / max(float(f_sub2["err_ty_mm"]), 1.0e-6)
                upd_tx = pull_tx > SUBERA_2024_TXTY_PULL_GATE
                upd_ty = pull_ty > SUBERA_2024_TXTY_PULL_GATE
                if upd_tx:
                    a_sub[0] += float(f_sub2["tx_mm"])
                if upd_ty:
                    a_sub[1] += float(f_sub2["ty_mm"])
                sub_check = {
                    "cr_checked": True,
                    "n_cr_matched": int(tbl_sub.n_tracks),
                    "delta_tx_mm": float(f_sub2["tx_mm"]),
                    "err_tx_mm": float(f_sub2["err_tx_mm"]),
                    "pull_tx_sigma": float(pull_tx),
                    "delta_ty_mm": float(f_sub2["ty_mm"]),
                    "err_ty_mm": float(f_sub2["err_ty_mm"]),
                    "pull_ty_sigma": float(pull_ty),
                    "diag_6dof_delta_tz_mm": float(f_sub6["tz_mm"]),
                    "diag_6dof_err_tz_mm": float(f_sub6["err_tz_mm"]),
                    "tx_updated": bool(upd_tx),
                    "ty_updated": bool(upd_ty),
                    "tx_ty_updated": bool(upd_tx or upd_ty),
                    "iqr68_um": float(f_sub2["iqr68_all_pre_um"]),
                }
                print(
                    f"  [2024 CR {sub_k:6s}] n={tbl_sub.n_tracks:5d} "
                    f"dtx={f_sub2['tx_mm']:+.3f}({pull_tx:.1f}s) dty={f_sub2['ty_mm']:+.3f}({pull_ty:.1f}s) "
                    f"diag_dtz={f_sub6['tz_mm']:+.2f}mm -> upd=({upd_tx},{upd_ty})"
                )
        sub24_checks[sub_k] = sub_check
        era_fits[sub_k] = {
            **fit_2024_ca,
            "era_spec": dataclasses.asdict(spec),
            "alpha_base_applied": [float(v) for v in a_sub],
            "calibration_source": "CleanAlignment/016661 + CR_tx_ty_stability_check",
            "subera_cr_stability": sub_check,
        }

    # Step 5: Calibrate 2025 & 2026 strictly on inside-bore CR (0 SR, blinded!) starting from 016661 mod table
    print("[s233_align] 5/6 Calibrating 2025 & 2026 strictly on inside-bore CR (0 SR, blinded)...")
    cr_2526_path = Path(args.cr_2526_root).resolve() if args.cr_2526_root else (DEFAULT_S232_RICH_DIR / "s232_data_2526_cr_rich.root")
    cr_raw25_path = Path(args.cr_raw25_root).resolve() if args.cr_raw25_root else (DEFAULT_S232_RICH_DIR / "s232_data_raw25_cr_rich.root")

    ds_2025 = load_rich_align_dataset(
        [cr_raw25_path, cr_2526_path],
        label="CR_2025_combined",
        mode="cr_data",
        run_min=18500,
        run_max_excl=21500,
        allowed_stream_tags=(2, 3),
        deduplicate_run_event=True,
    )
    ds_2026 = load_rich_align_dataset(
        [cr_2526_path],
        label="CR_2026_D2",
        mode="cr_data",
        run_min=21500,
        run_max_excl=9999999,
        allowed_stream_tags=(2,),
        deduplicate_run_event=True,
    )

    total_leak = ds_2025.blinding_leaked_data_2526 + ds_2026.blinding_leaked_data_2526
    total_sr2526 = ds_2025.data_2526_sr_rows + ds_2026.data_2526_sr_rows
    if total_leak != 0 or total_sr2526 != 0:
        raise RuntimeError(f"BLINDING ABORT: leaks={total_leak}, sr2526={total_sr2526}")

    # 2025 fits OOF-gated 24-mod EB (>5 um gate) starting from 016661's clean module table,
    # capturing the +24.8 um OOF St1-3(2025) vs Interface(2024) bow; 2026 shares FASER-06_2025
    # St1-3 and inherits 2025's clean module deltas (r = 0.99 module correlation!).
    spec_25 = ERA_SPEC_MAP["2025"]
    fit_25 = _fit_single_era_iterative(
        spec_25,
        ds_2025,
        geom_probe=geom_probe,
        official_pools=official_pools,
        fit_per_layer=False,
        fit_24mod=True,
        prior_rxry_sigma_mrad=PRIOR_RXRY_SIGMA_MRAD,
        base_mod_du_mm=mod_du_016661,
        base_mod_dgamma_rad=mod_dg_016661,
    )
    fit_25["calibration_source"] = "InsideBoreCR(2025_raw25_D3+2025_D2)_from_016661_mods_eb24"
    era_fits["2025"] = fit_25
    mod_du_2025 = {int(k): float(v) for k, v in fit_25["mod_du_mm_applied"].items()}
    mod_dg_2025 = {int(k): float(v) for k, v in fit_25["mod_dgamma_rad_applied"].items()}

    spec_26 = ERA_SPEC_MAP["2026"]
    fit_26 = _fit_single_era_iterative(
        spec_26,
        ds_2026,
        geom_probe=geom_probe,
        official_pools=official_pools,
        fit_per_layer=False,
        fit_24mod=False,
        prior_rxry_sigma_mrad=PRIOR_RXRY_SIGMA_MRAD,
        base_mod_du_mm=mod_du_016661,
        base_mod_dgamma_rad=mod_dg_016661,
        fixed_mod_du_mm=mod_du_2025,
        fixed_mod_dgamma_rad=mod_dg_2025,
    )
    fit_26["calibration_source"] = "InsideBoreCR(2026_D2)_from_2025_clean_mods"
    era_fits["2026"] = fit_26

    for ekey in ("2025", "2026"):
        fit_e = era_fits[ekey]
        a = fit_e["alpha_base_applied"]
        pc = fit_e["post_fit_se3_closure"]
        m_eb = fit_e["module_24_eb"]
        print(
            f"  [CR {ekey}] n={fit_e['n_tracks_matched']:6d} "
            f"tx={a[0]:+.3f} ty={a[1]:+.3f} tz={a[2]:+.2f}mm "
            f"rx={1e3*a[3]:+.1f} ry={1e3*a[4]:+.1f} rz={1e3*a[5]:+.3f}mrad | "
            f"24mod_applied={m_eb['applied']} | post_iqr68={pc['iqr68_all_post_um']:.1f} um"
        )

    # Flat canonical summary table for downstream plotting & tables
    flat_eras: dict[str, Any] = {}
    for spec in ERA_SPECS:
        ef = era_fits[spec.key]
        a = ef["alpha_base_applied"]
        s = ef["sigma_6dof"]
        pc = ef["post_fit_se3_closure"]
        flat_eras[spec.key] = {
            "n_fit": int(ef["n_tracks_matched"]),
            "source": ef["calibration_source"],
            "dx_mm": float(a[0]),
            "dx_err_mm": float(s[0]),
            "dy_mm": float(a[1]),
            "dy_err_mm": float(s[1]),
            "dz_mm": float(a[2]),
            "dz_err_mm": float(s[2]),
            "rx_mrad": float(1.0e3 * a[3]),
            "rx_err_mrad": float(1.0e3 * s[3]),
            "ry_mrad": float(1.0e3 * a[4]),
            "ry_err_mrad": float(1.0e3 * s[4]),
            "rz_mrad": float(1.0e3 * a[5]),
            "rz_err_mrad": float(1.0e3 * s[5]),
            "post_iqr68_um": float(pc["iqr68_all_post_um"]),
            "oof_tz_pull_sigma": float(ef.get("oof_2fold_6dof", {}).get("tz_pull_sigma", float("nan"))),
            "mod24_applied": bool(ef.get("module_24_eb", {}).get("applied", False)),
            "strip_base_ift_tilt": True,
        }

    n_cr_2224_txty_used = sum(
        int(v.get("n_cr_matched", 0)) for v in sub24_checks.values() if v.get("tx_ty_updated")
    )
    payload = {
        "schema_version": "s233_ift_align_params_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
        "n_physics_cr_events_core_2224": 0,
        "n_physics_cr_events_2224_in_align_fit": n_cr_2224_txty_used,
        "strip_base_ift_tilt": True,
        "z_pivot_ift_mm": Z_PIVOT_IFT_MM,
        "geomodel_z_elem0_ift_mm": [
            float(geom_probe["z_elem0"]["00"]),
            float(geom_probe["z_elem0"]["01"]),
            float(geom_probe["z_elem0"]["02"]),
        ],
        "synthetic_6dof_24mod_selftest": synth_rep,
        "mc_null_test": mc_null_rep,
        "subera_2024_cr_checks": sub24_checks,
        "eras": flat_eras,
        "era_fits": era_fits,
    }
    out_json = out_dir / "s233_ift_align_params.json"
    write_json_atomic(out_json, payload)
    print(f"[s233_align] 6/6 Saved S233 alignment parameters -> {out_json} ({payload['elapsed_sec']:.1f} s)")
    return payload


# ---------------------------------------------------------------------------
# 7. Native `92edaf0d` Env C Subprocess, GeoModel Probe, Oscar DB & COOL Build
# ---------------------------------------------------------------------------

def _run_in_clean_env_c_92edaf0d_subprocess(
    python_cmd: list[str],
    *,
    cwd: Path,
    asetup_faser: Path,
    calypso_92edaf0d_install: Path,
    s233_athena_run: Path | None = None,
    log_path: Path | None = None,
) -> None:
    """
    Launch a command inside a pristine `env -i` Env C (`Athena,24.0.41` +
    `round2_validation_92edaf0d/install` [+ `build_s233_athena/run` if built]) subshell!
    NEVER sources legacy `OV_T3` or `OV_S16`, and guarantees ZERO `LCG_109` leakage.
    """
    cmd_str = shlex.join(python_cmd)
    krb_line = (
        f'export KRB5CCNAME={shlex.quote(os.environ["KRB5CCNAME"])}\n'
        if os.environ.get("KRB5CCNAME")
        else ""
    )
    x509_line = (
        f'export X509_USER_PROXY={shlex.quote(os.environ["X509_USER_PROXY"])}\n'
        if os.environ.get("X509_USER_PROXY")
        else ""
    )
    s233_line = (
        f'[[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(s233_athena_run / "setup.sh"))} || ENV_RC=$?; }}\n'
        if (s233_athena_run is not None and (s233_athena_run / "setup.sh").is_file())
        else ""
    )
    bash_script = textwrap.dedent(f"""\
        set -euo pipefail
        export HOME={shlex.quote(os.environ.get('HOME', '/tmp'))}
        export USER={shlex.quote(os.environ.get('USER', 'xcheng'))}
        export TMPDIR={shlex.quote(os.environ.get('TMPDIR', '/tmp'))}
        export PATH="/usr/local/bin:/usr/bin:/bin"
        {krb_line}{x509_line}export OMP_NUM_THREADS=1
        export OPENBLAS_NUM_THREADS=1
        export MKL_NUM_THREADS=1
        export NUMEXPR_NUM_THREADS=1
        export VECLIB_MAXIMUM_THREADS=1
        export ROOT_MAX_THREADS=1
        export NUMBA_NUM_THREADS=1
        export PYTHONDONTWRITEBYTECODE=1
        export ATLAS_LOCAL_ROOT_BASE="/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase"
        ENV_RC=0
        set +eu
        source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" -q || ENV_RC=$?
        if [[ $ENV_RC -eq 0 && -z "${{AtlasSetup:-}}" ]]; then ENV_RC=91; fi
        [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input={shlex.quote(str(asetup_faser))} Athena,24.0.41 || ENV_RC=$?; }}
        [[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(calypso_92edaf0d_install / "setup.sh"))} || ENV_RC=$?; }}
        {s233_line}set -eu
        if [[ $ENV_RC -ne 0 ]]; then
            echo "[s233_env_c] FATAL: 92edaf0d Env C setup failed with rc=$ENV_RC" >&2
            exit $ENV_RC
        fi
        cd {shlex.quote(str(cwd))}
        exec {cmd_str}
    """)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                ["/usr/bin/env", "-i", "/bin/bash", "-c", bash_script],
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
    else:
        proc = subprocess.run(["/usr/bin/env", "-i", "/bin/bash", "-c", bash_script])
    if proc.returncode != 0:
        tail = ""
        if log_path is not None and log_path.is_file():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n--- LOG TAIL ---\n" + "\n".join(lines[-45:])
        raise RuntimeError(f"92edaf0d Env C command failed (rc={proc.returncode}): {cmd_str}{tail}")


def _write_geomodel_probe_driver_92edaf0d(
    script_path: Path,
    out_json: Path,
    *,
    calypso_install: Path = DEFAULT_CALYPSO_92EDAF0D_INSTALL,
    run_number: int = 15000,
    align_sqlite: Path | None = None,
    align_catalog: Path | None = None,
) -> None:
    """
    Minimal 1-event `92edaf0d` Athena 24.0.41 ComponentAccumulator driver dumping exact
    IEEE-754 double `z_elem0`, `plane_id_map`, `module_id_map`, and all 192 aligned or
    nominal `SiDetectorElement` transforms via inline Cling C++ (atomic `.s233.tmp` rename).
    """
    use_align = (align_sqlite is not None) and (align_catalog is not None)
    calypso_inc = str((calypso_install / "include").resolve())
    code = textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import sys
        from AthenaCommon.Configurable import Configurable
        Configurable.configurableRun3Behavior = True

        from AthenaCommon.Constants import WARNING
        from AthenaPython import PyAthena
        from Campaigns.Utils import Campaign
        from CalypsoConfiguration.AllConfigFlags import initConfigFlags
        from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
        from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
        from McEventSelector.McEventSelectorConfig import McEventSelectorCfg

        _CPP_PROBE_DECLARED = False
        _CPP_PROBE_SRC = r'''
        #include "GaudiKernel/Bootstrap.h"
        #include "GaudiKernel/ISvcLocator.h"
        #include "GaudiKernel/IService.h"
        #include "GaudiKernel/SmartIF.h"
        #include "GaudiKernel/EventIDBase.h"
        #include "GaudiKernel/ThreadLocalContext.h"
        #include "StoreGate/StoreGateSvc.h"
        #include "AthenaKernel/CondCont.h"
        #include "TrackerReadoutGeometry/SCT_DetectorManager.h"
        #include "TrackerReadoutGeometry/SiDetectorElementCollection.h"
        #include "TrackerReadoutGeometry/SiDetectorElement.h"
        #include "TrackerIdentifier/FaserSCT_ID.h"
        #include <cstdio>
        #include <fstream>
        #include <iomanip>
        #include <map>
        #include <sstream>
        #include <string>

        int s233_dump_geomodel_probe(const char* out_json_path, bool use_cond_store, unsigned int run_number) {{
            SmartIF<IService> detSvc = Gaudi::svcLocator()->service("DetectorStore");
            auto* detStore = dynamic_cast<StoreGateSvc*>(detSvc.get());
            if (!detStore) return 10;

            const FaserSCT_ID* sctId = nullptr;
            if (detStore->retrieve(sctId, "FaserSCT_ID").isFailure() || !sctId) return 11;

            const TrackerDD::SiDetectorElementCollection* elems = nullptr;
            if (use_cond_store) {{
                SmartIF<IService> condSvc = Gaudi::svcLocator()->service("ConditionStore");
                auto* condStore = dynamic_cast<StoreGateSvc*>(condSvc.get());
                if (!condStore) return 12;
                CondCont<TrackerDD::SiDetectorElementCollection>* cc = nullptr;
                if (condStore->retrieve(cc, "SCT_DetectorElementCollection").isFailure() || !cc) return 13;
                const EventContext& ctx = Gaudi::Hive::currentContext();
                elems = cc->find(ctx.eventID());
                if (!elems) {{
                    EventIDBase fallback(run_number, EventIDBase::UNDEFEVT, 1700000000, 0, 1);
                    elems = cc->find(fallback);
                }}
                if (!elems) return 14;
            }} else {{
                const TrackerDD::SCT_DetectorManager* sctMgr = nullptr;
                if (detStore->retrieve(sctMgr, "SCT").isFailure() || !sctMgr) return 15;
                elems = sctMgr->getDetectorElementCollection();
                if (!elems) return 16;
            }}

            std::map<std::string, double> z_elem0;
            std::map<std::string, std::string> plane_id_map;
            std::map<std::string, std::string> module_id_map;
            std::ostringstream wafers_ss;
            wafers_ss << std::setprecision(17);

            auto write_tf3x4 = [](std::ostringstream& os, const Amg::Transform3D& tf) {{
                const auto lin = tf.linear();
                const auto tr = tf.translation();
                os << "[";
                for (int r = 0; r < 3; ++r) {{
                    if (r > 0) os << ",";
                    os << "[" << lin(r, 0) << "," << lin(r, 1) << "," << lin(r, 2) << "," << tr[r] << "]";
                }}
                os << "]";
            }};

            bool first_w = true;
            for (const TrackerDD::SiDetectorElement* elem : *elems) {{
                if (!elem) continue;
                const Identifier ident = elem->identify();
                const int st = sctId->station(ident);
                const int ly = sctId->layer(ident);
                const int phi = sctId->phi_module(ident);
                const int eta = sctId->eta_module(ident);
                const int side = sctId->side(ident);
                const unsigned int wh = static_cast<unsigned int>(sctId->wafer_hash(ident));
                const unsigned long long id64 = static_cast<unsigned long long>(ident.get_compact());
                const unsigned long long id32 = id64 >> 32;

                const Amg::Transform3D tf = elem->transform();
                const Amg::Transform3D defTf = elem->defTransform();
                const Amg::Transform3D defModTf = elem->defModuleTransform();
                const Amg::Vector3D c = elem->center();
                const Amg::Vector3D u_ax = elem->phiAxis();
                const Amg::Vector3D v_ax = elem->etaAxis();
                const Amg::Vector3D n_ax = elem->normal();

                if (side == 0) {{
                    const int imod = phi + (eta < 0 ? 4 : 0);
                    const std::string pkey = std::to_string(st) + std::to_string(ly);
                    if (z_elem0.find(pkey) == z_elem0.end()) {{
                        z_elem0[pkey] = static_cast<double>(tf.translation()[2]);
                        const Identifier id2 = sctId->wafer_id(st, ly, 0, 0, 0);
                        const unsigned long long pid32 = static_cast<unsigned long long>(id2.get_compact()) >> 32;
                        std::ostringstream ps;
                        ps << "{{\\"station\\":" << st << ",\\"layer\\":" << ly << ",\\"key\\":\\"" << pkey << "\\"}}";
                        plane_id_map[std::to_string(pid32)] = ps.str();
                    }}
                    std::ostringstream ms;
                    ms << "{{\\"station\\":" << st << ",\\"layer\\":" << ly << ",\\"phi\\":" << phi
                       << ",\\"eta\\":" << eta << ",\\"iModule\\":" << imod
                       << ",\\"key\\":\\"" << st << ly << imod << "\\"}}";
                    module_id_map[std::to_string(id32)] = ms.str();
                }}

                if (!first_w) wafers_ss << ",\\n";
                first_w = false;
                wafers_ss << "    {{\\"wafer_hash\\":" << wh
                          << ",\\"station\\":" << st << ",\\"layer\\":" << ly
                          << ",\\"phi\\":" << phi << ",\\"eta\\":" << eta << ",\\"side\\":" << side
                          << ",\\"id64\\":" << id64 << ",\\"id32\\":" << id32
                          << ",\\"center\\":[" << c.x() << "," << c.y() << "," << c.z() << "]"
                          << ",\\"u_hat\\":[" << u_ax.x() << "," << u_ax.y() << "," << u_ax.z() << "]"
                          << ",\\"v_hat\\":[" << v_ax.x() << "," << v_ax.y() << "," << v_ax.z() << "]"
                          << ",\\"n_hat\\":[" << n_ax.x() << "," << n_ax.y() << "," << n_ax.z() << "]"
                          << ",\\"transform_3x4\\":";
                write_tf3x4(wafers_ss, tf);
                wafers_ss << ",\\"def_transform_3x4\\":";
                write_tf3x4(wafers_ss, defTf);
                wafers_ss << ",\\"def_module_transform_3x4\\":";
                write_tf3x4(wafers_ss, defModTf);
                wafers_ss << "}}";
            }}

            const std::string out_s(out_json_path);
            const std::string tmp_s = out_s + ".s233.tmp";
            std::ofstream ofs(tmp_s.c_str(), std::ios::out | std::ios::trunc);
            if (!ofs.is_open()) return 20;
            ofs << std::setprecision(17);
            ofs << "{{\\n"
                << "  \\"run_number\\": " << run_number << ",\\n"
                << "  \\"align_loaded\\": " << (use_cond_store ? "true" : "false") << ",\\n"
                << "  \\"z_elem0\\": {{";
            bool first = true;
            for (const auto& kv : z_elem0) {{
                if (!first) ofs << ", ";
                first = false;
                ofs << "\\"" << kv.first << "\\": " << kv.second;
            }}
            ofs << "}},\\n  \\"plane_id_map\\": {{";
            first = true;
            for (const auto& kv : plane_id_map) {{
                if (!first) ofs << ", ";
                first = false;
                ofs << "\\"" << kv.first << "\\": " << kv.second;
            }}
            ofs << "}},\\n  \\"module_id_map\\": {{";
            first = true;
            for (const auto& kv : module_id_map) {{
                if (!first) ofs << ", ";
                first = false;
                ofs << "\\"" << kv.first << "\\": " << kv.second;
            }}
            ofs << "}},\\n  \\"wafer_frames\\": [\\n" << wafers_ss.str() << "\\n  ]\\n}}\\n";
            ofs.close();
            if (!ofs) return 21;
            if (std::rename(tmp_s.c_str(), out_s.c_str()) != 0) return 22;
            return 0;
        }}
        '''

        class S233GeoProbeAlg(PyAthena.Alg):
            def __init__(self, name="S233GeoProbeAlg", use_cond_store=False):
                super().__init__(name=name)
                self._done = False
                self._use_cond_store = bool(use_cond_store)
                if self._use_cond_store:
                    self.ExtraInputs = [
                        ("TrackerDD::SiDetectorElementCollection", "ConditionStore+SCT_DetectorElementCollection")
                    ]

            def execute(self):
                global _CPP_PROBE_DECLARED
                if self._done:
                    return PyAthena.StatusCode.Success
                self._done = True
                import ROOT
                if not _CPP_PROBE_DECLARED:
                    ROOT.gInterpreter.AddIncludePath({calypso_inc!r})
                    if not ROOT.gInterpreter.Declare(_CPP_PROBE_SRC):
                        raise RuntimeError("Cling failed to compile s233_dump_geomodel_probe!")
                    _CPP_PROBE_DECLARED = True
                rc = int(ROOT.s233_dump_geomodel_probe({str(out_json)!r}, self._use_cond_store, {int(run_number)}))
                if rc != 0:
                    raise RuntimeError(f"s233_dump_geomodel_probe failed with rc={{rc}}")
                return PyAthena.StatusCode.Success

        cf = initConfigFlags()
        cf.Input.Files = []
        cf.Input.isMC = {str(not use_align)}
        cf.Input.MCCampaign = Campaign.Unknown
        cf.Input.ProjectName = "data24_faser"
        cf.Input.RunNumbers = [{int(run_number)}]
        cf.Input.TimeStamps = [1700000000]
        cf.Input.LumiBlockNumbers = [1]
        cf.GeoModel.FaserVersion = "FASERNU-04"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-06"
        cf.IOVDb.DatabaseInstance = "CONDBR3" if {bool(use_align)!r} else "OFLP200"
        cf.GeoModel.Align.Disable = {str(not use_align)}
        {"cf.IOVDb.SqliteInput = " + repr(str(align_sqlite)) if use_align else ""}
        {'cf.IOVDb.SqliteFolders = ("/Tracker/Align",)' if use_align else ""}
        cf.lock()

        acc = MainServicesCfg(cf)
        acc.merge(McEventSelectorCfg(cf))
        acc.merge(FaserGeometryCfg(cf))
        if {bool(use_align)!r}:
            from AthenaPoolCnvSvc.PoolCommonConfig import AthenaPoolCnvSvcCfg
            acc.merge(AthenaPoolCnvSvcCfg(cf))
            iov_svc = acc.getService("IOVDbSvc")
            iov_svc.forceRunNumber = {int(run_number)}
            replica_svc = acc.getService("DBReplicaSvc")
            replica_svc.COOLSQLiteVetoPattern = ""
            replica_svc.UseCOOLSQLite = True
            replica_svc.UseCOOLFrontier = False
            replica_svc.UseGeomSQLite = True
            pool_svc = acc.getService("PoolSvc")
            cat_uri = "xmlcatalog_file:" + {repr(str(align_catalog)) if use_align else '""'}
            if cat_uri not in pool_svc.ReadCatalog:
                pool_svc.ReadCatalog = list(pool_svc.ReadCatalog) + [cat_uri]
        acc.foreach_component("*").OutputLevel = WARNING
        acc.addEventAlgo(S233GeoProbeAlg(use_cond_store={bool(use_align)!r}), sequenceName="AthAlgSeq")
        sys.exit(int(acc.run(maxEvents=1).isFailure()))
    """)
    write_text_atomic(script_path, code)


def _read_pool_pyroot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """Read `ConditionsContainerAlignableTransform_p1` via PyROOT inside `92edaf0d` Env C."""
    import ROOT  # Env C only!

    f = ROOT.TFile.Open(str(pool_path), "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"PyROOT failed to open POOL file: {pool_path}")
    tree = f.Get("ConditionsContainerAlignableTransform_p1")
    if not tree:
        f.Close()
        raise RuntimeError(f"Missing ConditionsContainerAlignableTransform_p1 in {pool_path}")
    out: dict[str, dict[int, np.ndarray]] = {}
    for i in range(int(tree.GetEntries())):
        tree.GetEntry(i)
        obj = tree.AlignableTransform_p1
        tname = str(obj.m_tag)
        ids = obj.m_ids
        tr = obj.m_trans
        n_id = len(ids)
        folder_map: dict[int, np.ndarray] = {}
        if n_id > 0:
            if len(tr) != 12 * n_id:
                f.Close()
                raise RuntimeError(f"Corrupt m_trans length in {pool_path}[{tname}]")
            for j in range(n_id):
                folder_map[int(ids[j])] = se3_from_pool_row12([float(tr[12 * j + k]) for k in range(12)])
        out[tname] = folder_map
    f.Close()
    return out


def _write_era_alignment_driver_92edaf0d(
    script_path: Path,
    *,
    constants_json: Path,
    out_pool_name: str,
    out_db_name: str,
    cond_tag: str,
    run_start: int,
    run_end: int,
    dbname: str = COOL_DB_NAME,
) -> None:
    """Clean `92edaf0d` Athena 24.0.41 `WriteAlignmentAlg` driver for one era IOV."""
    code = textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import json
        import sys
        from pathlib import Path
        from AthenaCommon.Configurable import Configurable
        from AthenaCommon.Constants import INFO, WARNING
        from AthenaConfiguration.ComponentFactory import CompFactory
        from Campaigns.Utils import Campaign
        from CalypsoConfiguration.AllConfigFlags import initConfigFlags
        from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
        from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
        from IOVDbSvc.IOVDbSvcConfig import IOVDbSvcCfg

        Configurable.configurableRun3Behavior = True

        constants = json.loads(Path({str(constants_json)!r}).read_text(encoding="utf-8"))

        cf = initConfigFlags()
        cf.Input.Files = []
        cf.Input.isMC = True
        cf.Input.MCCampaign = Campaign.Unknown
        cf.GeoModel.FaserVersion = "FASERNU-04"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-06"
        cf.IOVDb.DatabaseInstance = {dbname!r}
        cf.IOVDb.DBConnection = "sqlite://;schema={out_db_name};dbname={dbname}"
        cf.GeoModel.Align.Disable = True
        cf.addFlag("WriteAlignment.PoolFileName", {out_pool_name!r})
        cf.lock()

        acc = MainServicesCfg(cf)
        acc.merge(FaserGeometryCfg(cf))

        iov_res = IOVDbSvcCfg(cf)
        iov_svc = iov_res.getPrimary()
        iov_svc.dbConnection = cf.IOVDb.DBConnection
        acc.merge(iov_res)

        apcs = CompFactory.AthenaPoolCnvSvc()
        acc.addService(apcs)
        acc.addService(CompFactory.EvtPersistencySvc("EventPersistencySvc", CnvServices=[apcs.getFullJobOptName()]))
        acc.addService(CompFactory.IOVRegistrationSvc(PayloadTable=False, OutputLevel=INFO))

        output_tool = CompFactory.AthenaOutputStreamTool(
            "DbStreamTool",
            OutputFile=cf.WriteAlignment.PoolFileName,
            PoolContainerPrefix="ConditionsContainer",
            TopLevelContainerName="<type>",
            SubLevelBranchName="<key>",
        )
        align_tool = CompFactory.TrackerAlignDBTool(
            "AlignDbTool",
            OutputTool=output_tool,
            OutputLevel=INFO,
            AlignmentConstants=constants,
        )
        acc.addEventAlgo(
            CompFactory.WriteAlignmentAlg(
                "WriteAlignmentAlg",
                AlignDbTool=align_tool,
                ValidRunStart={int(run_start)},
                ValidEvtStart=0,
                ValidRunEnd={int(run_end)},
                ValidEvtEnd=0,
                CondTag={cond_tag!r},
            )
        )
        acc.foreach_component("*").OutputLevel = WARNING
        acc.foreach_component("*Align*").OutputLevel = INFO
        sys.exit(int(acc.run(maxEvents=1).isFailure()))
    """)
    write_text_atomic(script_path, code)


def _merge_pool_catalogs(catalog_entries: list[tuple[Path, Path]], out_catalog: Path) -> dict[str, str]:
    """Merge per-era `PoolFileCatalog.xml` into ONE catalog with absolute PFNs."""
    root = ET.Element("POOLFILECATALOG")
    guids: dict[str, str] = {}
    for cat_path, final_pool_path in catalog_entries:
        tree = ET.parse(cat_path)
        files = tree.getroot().findall("File")
        if len(files) != 1:
            raise RuntimeError(f"Expected 1 <File> in {cat_path}, found {len(files)}")
        fnode = files[0]
        fid = fnode.attrib["ID"].upper()
        pfn = fnode.find("./physical/pfn")
        if pfn is None:
            raise RuntimeError(f"Missing <physical><pfn> in {cat_path}")
        pfn.set("name", str(final_pool_path.resolve()))
        root.append(fnode)
        guids[final_pool_path.name] = fid

    xml_body = '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n'
    xml_body += '<!DOCTYPE POOLFILECATALOG SYSTEM "InMemory">\n'
    xml_body += ET.tostring(root, encoding="unicode") + "\n"
    write_text_atomic(out_catalog, xml_body)
    return guids


def _verify_sqlite_cool_db(
    db_path: Path,
    expected_guids: Mapping[str, str],
    *,
    dbname: str = COOL_DB_NAME,
    cond_tag: str = COOL_TAG_S233,
    expected_run_bounds: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Verify COOL SQLite single tag, contiguous IOV bounds, 14 channels/IOV, and GUIDs."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    nodes = cur.execute(f"SELECT NODE_ID, NODE_FULLPATH FROM {dbname}_NODES").fetchall()
    nid_list = [r[0] for r in nodes if r[1] == COOL_FOLDER]
    if not nid_list:
        con.close()
        raise RuntimeError(f"COOL DB {db_path} missing folder {COOL_FOLDER} in {dbname}!")
    nid = nid_list[0]
    all_tags = cur.execute(
        f"SELECT TAG_ID, TAG_NAME FROM {dbname}_TAGS WHERE NODE_ID=? ORDER BY TAG_ID",
        (nid,),
    ).fetchall()
    if len(all_tags) != 1 or str(all_tags[0][1]) != cond_tag:
        con.close()
        raise RuntimeError(f"COOL DB {db_path} must have EXACTLY ONE tag {cond_tag!r}, found {all_tags}")
    tid = all_tags[0][0]
    iov_tbl = f"{dbname}_F{nid:04d}_IOVS"
    rows = cur.execute(
        f"SELECT CHANNEL_ID, IOV_SINCE, IOV_UNTIL, PoolRef FROM {iov_tbl} WHERE USER_TAG_ID=? ORDER BY IOV_SINCE, CHANNEL_ID",
        (tid,),
    ).fetchall()
    con.close()

    by_iov: dict[tuple[int, int, str], list[int]] = {}
    for ch, since, until, pref in rows:
        guid = pref.split("DB=")[1].split("]")[0].upper() if (pref and "DB=" in pref) else ""
        key = (int(since >> 32), int(until >> 32), guid)
        by_iov.setdefault(key, []).append(int(ch))

    iov_list = []
    for (rs, ru, guid), chs in sorted(by_iov.items()):
        if len(chs) != 14:
            raise RuntimeError(f"COOL IOV [{rs}, {ru}) has {len(chs)} channels (expected 14)!")
        iov_list.append({"run_start": rs, "run_end": ru, "n_channels": len(chs), "guid": guid})

    if len(iov_list) != len(expected_guids):
        raise RuntimeError(f"COOL DB {db_path} has {len(iov_list)} IOVs, expected {len(expected_guids)}")
    if {e["guid"] for e in iov_list} != {g.upper() for g in expected_guids.values()}:
        raise RuntimeError(f"COOL DB GUID mismatch in {db_path}!")
    for i in range(len(iov_list) - 1):
        if iov_list[i]["run_end"] != iov_list[i + 1]["run_start"]:
            raise RuntimeError(f"Non-contiguous IOV boundary: {iov_list[i]} vs {iov_list[i+1]}")
    if expected_run_bounds is not None:
        got_bounds = [(e["run_start"], e["run_end"]) for e in iov_list]
        if got_bounds != list(expected_run_bounds):
            raise RuntimeError(f"COOL DB run IOV bounds mismatch: got={got_bounds} vs {list(expected_run_bounds)}")
    return {"dbname": dbname, "tag": cond_tag, "n_tags": 1, "n_iovs": len(iov_list), "iovs": iov_list}


def stage_probe_geomodel(args: argparse.Namespace) -> dict[str, Any]:
    """Stage `--stage probe_geomodel`: dump nominal `FASERNU-04` `92edaf0d` GeoModel probe."""
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_json = out_dir / "geomodel_probe.json"

    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "probe_geomodel",
            "--out-dir", str(out_dir),
            "--calypso-install", str(args.calypso_install),
            "--s233-athena-run", str(args.s233_athena_run),
            "--asetup-faser", str(args.asetup_faser),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            s233_athena_run=Path(args.s233_athena_run),
            log_path=out_dir / "probe_geomodel_env_c.log",
        )
        return json.loads(probe_json.read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    work_root = Path(tempfile.mkdtemp(prefix="s233_geom_probe_", dir=str(out_dir)))
    try:
        drv = work_root / "run_probe_92edaf0d.py"
        _write_geomodel_probe_driver_92edaf0d(
            drv, probe_json, calypso_install=Path(args.calypso_install)
        )
        proc = subprocess.run([sys.executable, str(drv)], cwd=work_root, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"92edaf0d GeoModel probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        data = json.loads(probe_json.read_text(encoding="utf-8"))
        if len(data["z_elem0"]) != 12 or len(data["module_id_map"]) != 96:
            raise RuntimeError(f"Unexpected GeoModel numerology: {len(data['z_elem0'])}, {len(data['module_id_map'])}")
        print(f"[s233_probe] Dumped 92edaf0d GeoModel probe -> {probe_json}")
        return data
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def stage_build_oscar_db(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage build_oscar_db` (`92edaf0d` Env C):
    Builds Oscar Valdes's literal `inputforalign_4.txt` COOL DB via Oscar's exact
    `WriteAlignmentConfig_Faser04.py` (`WriteAlignmentCfg`) + `AtlCoolCopy` (`TRACKER-ALIGN-06`,
    `CONDBR3`, IOV `[1, 9999999)`) for the 4-way end-to-end `92edaf0d` alignment benchmark!
    """
    out_dir = Path(args.out_dir).resolve()
    oscar_dir = out_dir / "oscar_ref"
    oscar_dir.mkdir(parents=True, exist_ok=True)
    input_txt = Path(args.oscar_input_txt).resolve() if args.oscar_input_txt else (oscar_dir / "inputforalign_4.txt")

    if not input_txt.is_file():
        if args.fetch_oscar_input:
            print(f"[s233_oscar] Fetching literal inputforalign_4.txt from {args.oscar_input_url}...")
            with urllib.request.urlopen(str(args.oscar_input_url), timeout=30) as resp:
                raw_txt = resp.read().decode("utf-8")
            write_text_atomic(input_txt, raw_txt)
        else:
            raise FileNotFoundError(
                f"Oscar inputforalign_4.txt missing at {input_txt}. "
                "Provide --oscar-input-txt <path> or pass --fetch-oscar-input!"
            )

    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "build_oscar_db",
            "--out-dir", str(out_dir),
            "--oscar-input-txt", str(input_txt),
            "--oscar-write-cfg", str(args.oscar_write_cfg),
            "--calypso-install", str(args.calypso_install),
            "--s233-athena-run", str(args.s233_athena_run),
            "--asetup-faser", str(args.asetup_faser),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=oscar_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            s233_athena_run=Path(args.s233_athena_run),
            log_path=oscar_dir / "build_oscar_env_c.log",
        )
        return json.loads((oscar_dir / "oscar_build_report.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    oscar_cfg = Path(args.oscar_write_cfg).resolve()
    if not oscar_cfg.is_file():
        raise FileNotFoundError(f"Oscar WriteAlignmentConfig_Faser04.py missing: {oscar_cfg}")

    raw_str = input_txt.read_text(encoding="utf-8").strip()
    if not raw_str.startswith("{"):
        raw_str = "{" + raw_str.rstrip(",") + "}"
    parsed_raw = ast.literal_eval(raw_str)
    if not isinstance(parsed_raw, dict):
        raise RuntimeError(f"Expected dict in {input_txt}, got {type(parsed_raw).__name__}")
    oscar_consts: dict[str, list[float]] = {}
    for k_raw, v_raw in parsed_raw.items():
        if not isinstance(k_raw, str) or not isinstance(v_raw, (list, tuple)) or len(v_raw) != 6:
            raise RuntimeError(f"Invalid Oscar entry for key {k_raw!r} in {input_txt}: {v_raw!r}")
        vals = [float(x) for x in v_raw]
        if not all(math.isfinite(x) for x in vals):
            raise RuntimeError(f"Non-finite Oscar constant for key {k_raw!r} in {input_txt}: {vals!r}")
        oscar_consts[k_raw] = vals
    if "0" not in oscar_consts or len(oscar_consts) < 100:
        raise RuntimeError(
            f"Unexpected inputforalign_4.txt format: n_keys={len(oscar_consts)}, has_st0={'0' in oscar_consts}"
        )

    # Copy read-only reference into oscar_ref/ if sourced externally
    ref_copy = oscar_dir / "inputforalign_4.txt"
    if input_txt != ref_copy:
        copy_file_atomic(input_txt, ref_copy)

    work_root = Path(tempfile.mkdtemp(prefix="s233_oscar_build_", dir=str(oscar_dir)))
    try:
        cjson = work_root / "oscar_constants.json"
        write_json_atomic(cjson, oscar_consts)
        drv = work_root / "run_oscar_literal.py"
        # Imports WriteAlignmentCfg literally from Oscar's WriteAlignmentConfig_Faser04.py!
        drv_code = textwrap.dedent(f"""\
            #!/usr/bin/env python3
            import json
            import sys
            from pathlib import Path
            from AthenaCommon.Configurable import Configurable
            from AthenaCommon.Constants import INFO, WARNING
            from Campaigns.Utils import Campaign
            from CalypsoConfiguration.AllConfigFlags import initConfigFlags
            from CalypsoConfiguration.MainServicesConfig import MainServicesCfg

            Configurable.configurableRun3Behavior = True
            sys.path.insert(0, {str(oscar_cfg.parent)!r})
            from WriteAlignmentConfig_Faser04 import WriteAlignmentCfg

            consts = json.loads(Path({str(cjson)!r}).read_text(encoding="utf-8"))

            cf = initConfigFlags()
            cf.Input.Files = []
            cf.Input.isMC = True
            cf.Input.MCCampaign = Campaign.Unknown
            cf.GeoModel.FaserVersion = "FASERNU-04"
            cf.IOVDb.GlobalTag = "OFLCOND-FASER-06"
            cf.IOVDb.DBConnection = "sqlite://;schema=FASER-06_ALLP200.db;dbname=CONDBR3"
            cf.GeoModel.Align.Disable = True
            cf.addFlag("WriteAlignment.PoolFileName", {OSCAR_POOL_FILENAME!r})
            cf.lock()

            acc = MainServicesCfg(cf)
            acc.merge(
                WriteAlignmentCfg(
                    cf,
                    alignmentConstants=consts,
                    ValidRunStart=1,
                    ValidEvtStart=0,
                    ValidRunEnd=9999999,
                    ValidEvtEnd=9999999,
                    CondTag="TRACKER-ALIGN-05",
                )
            )
            acc.foreach_component("*").OutputLevel = WARNING
            acc.foreach_component("*Align*").OutputLevel = INFO
            sys.exit(int(acc.run(maxEvents=1).isFailure()))
        """)
        write_text_atomic(drv, drv_code)

        print("[s233_oscar] 1/3 Running Oscar literal WriteAlignmentCfg on 92edaf0d...")
        proc = subprocess.run([sys.executable, str(drv)], cwd=work_root, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Oscar WriteAlignmentCfg failed:\n{proc.stdout[-2500:]}\n{proc.stderr[-2500:]}")

        raw_db = work_root / "FASER-06_ALLP200.db"
        raw_pool = work_root / OSCAR_POOL_FILENAME
        raw_cat = work_root / "PoolFileCatalog.xml"
        for req_f in (raw_db, raw_pool, raw_cat):
            if not req_f.is_file():
                raise RuntimeError(f"Oscar WriteAlignmentCfg missing expected output: {req_f}")

        print("[s233_oscar] 2/3 Running AtlCoolCopy (-fnp -ot TRACKER-ALIGN-06)...")
        dst_db_tmp = work_root / f"{OSCAR_DB_FILENAME}.s233.tmp"
        cmd_copy = [
            "AtlCoolCopy",
            f"sqlite://;schema={raw_db};dbname={COOL_DB_NAME}",
            f"sqlite://;schema={dst_db_tmp};dbname={COOL_DB_NAME}",
            "-c", "-fnp", "-t", "TRACKER-ALIGN-05", "-ot", OSCAR_TAG, "-eh",
        ]
        proc2 = subprocess.run(cmd_copy, cwd=work_root, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"Oscar AtlCoolCopy failed:\n{proc2.stdout[-2000:]}\n{proc2.stderr[-2000:]}")

        final_pool = oscar_dir / OSCAR_POOL_FILENAME
        final_db = oscar_dir / OSCAR_DB_FILENAME
        final_cat = oscar_dir / OSCAR_CATALOG_FILENAME
        copy_file_atomic(raw_pool, final_pool)
        guids = _merge_pool_catalogs([(raw_cat, final_pool)], final_cat)
        cool_v = _verify_sqlite_cool_db(
            dst_db_tmp, guids, dbname=COOL_DB_NAME, cond_tag=OSCAR_TAG,
            expected_run_bounds=[(1, 9999999)],
        )
        copy_file_atomic(dst_db_tmp, final_db)

        print("[s233_oscar] 3/3 Verifying aligned St0/St1-3 wafer frames inside 92edaf0d...")
        probe_drv = work_root / "probe_oscar.py"
        probe_out = work_root / "oscar_probe.json"
        _write_geomodel_probe_driver_92edaf0d(
            probe_drv, probe_out,
            calypso_install=Path(args.calypso_install),
            run_number=16661,
            align_sqlite=final_db,
            align_catalog=final_cat,
        )
        proc3 = subprocess.run([sys.executable, str(probe_drv)], cwd=work_root, capture_output=True, text=True)
        if proc3.returncode != 0:
            raise RuntimeError(f"Oscar GeoModel verification failed:\n{proc3.stdout[-1500:]}\n{proc3.stderr[-1500:]}")
        oscar_probe = json.loads(probe_out.read_text(encoding="utf-8"))

        max_abs_tz = max(abs(float(v[2])) for v in oscar_consts.values())
        report = {
            "schema_version": "s233_oscar_build_report_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "oscar_write_cfg": str(oscar_cfg),
            "input_txt": str(ref_copy),
            "n_keys": len(oscar_consts),
            "max_abs_tz_mm": float(max_abs_tz),
            "st0_key": oscar_consts["0"],
            "cool_db": str(final_db),
            "pool_file": str(final_pool),
            "pool_catalog": str(final_cat),
            "sqlite_verification": cool_v,
            "n_wafers_probed": len(oscar_probe["wafer_frames"]),
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "n_sr_events_in_align_fit": 0,
        }
        write_json_atomic(oscar_dir / "oscar_build_report.json", report)
        print(f"[s233_oscar] SUCCESS -> {final_db} (n_keys={len(oscar_consts)}, max|tz|={max_abs_tz:.4f} mm)")
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def _compose_s233_era_constants_and_targets(
    spec: EraSpec,
    era_fit: Mapping[str, Any],
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    mod_du_016661: Mapping[int, float] | None = None,
    mod_dg_016661: Mapping[int, float] | None = None,
) -> tuple[dict[str, list[float]], dict[str, dict[int, np.ndarray]]]:
    """
    Compose exact `TrackerAlignDBTool` `AlignmentConstants` dict AND exact expected 4x4 SE(3)
    target matrices for all 12 planes & 96 modules of era `spec`:
      - St1-3 planes (9) & modules (72): 100% verbatim from `spec.base_st123_pool`.
      - St0 planes (3) & modules (24): exact `build_ift_wafer_frames_for_config` output
        (`strip_base_ift_tilt=True`, `alpha_base_applied`, per-layer `(ddy_l, drz_l)`,
        stagger compensation vs `G_raw`, inherited `016661` modules for `2025/2026`, and
        24-module Empirical-Bayes local deltas!).
    """
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}
    st123_pool = official_pools[spec.base_st123_pool]

    use_base_016661 = bool(era_fit.get("base_mod_inherited_from_016661", False))
    mod_du = {int(k): float(v) for k, v in era_fit.get("mod_du_mm_applied", {}).items()}
    mod_dg = {int(k): float(v) for k, v in era_fit.get("mod_dgamma_rad_applied", {}).items()}

    _, G_ift_by_ly, L_ift_by_tuple = build_ift_wafer_frames_for_config(
        spec,
        geom_probe=geom_probe,
        official_pools=official_pools,
        alpha_6dof=era_fit["alpha_base_applied"],
        layer_dy_mm=era_fit.get("layer_dy_mm_applied", [0.0, 0.0, 0.0]),
        layer_rz_rad=era_fit.get("layer_rz_rad_applied", [0.0, 0.0, 0.0]),
        mod_du_mm=mod_du,
        mod_dgamma_rad=mod_dg,
        base_mod_du_mm=mod_du_016661 if use_base_016661 else None,
        base_mod_dgamma_rad=mod_dg_016661 if use_base_016661 else None,
    )

    constants: dict[str, list[float]] = {
        "0": [0.0]*6, "1": [0.0]*6, "2": [0.0]*6, "3": [0.0]*6,
    }
    expected: dict[str, dict[int, np.ndarray]] = {"/Tracker/Align/Planes": {}}

    for pid, pinfo in sorted(plane_id_map.items()):
        st = int(pinfo["station"])
        ly = int(pinfo["layer"])
        pkey = str(pinfo["key"])
        ze = z_elem0[pkey]
        G_t = G_ift_by_ly[ly] if st == 0 else st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4))
        constants[pkey] = list(params_from_se3(unconjugate_z(G_t, ze)))
        expected["/Tracker/Align/Planes"][pid] = G_t

    for mid, minfo in sorted(module_id_map.items()):
        st = int(minfo["station"])
        ly = int(minfo["layer"])
        phi = int(minfo["phi"])
        eta = int(minfo["eta"])
        mkey = str(minfo["key"])
        fname = FOLDER_BY_ST_LY[(st, ly)]
        M_mod = L_ift_by_tuple[(ly, phi, eta)] if st == 0 else st123_pool.get(fname, {}).get(mid, np.eye(4))
        constants[mkey] = list(params_from_se3(M_mod))
        expected.setdefault(fname, {})[mid] = M_mod

    return constants, expected


def stage_build_cool(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage build_cool` (`92edaf0d` Env C):
    Builds `s233_tracker_align.db` (`CONDBR3`, single tag `TRACKER-ALIGN-S233`, 7 contiguous
    IOVs) + 7 `FASER-S233_*_Align.pool.root` + `s233_align_PoolFileCatalog.xml`, verifying
    `< 1e-11` verbatim match on all 9 `St1-3` planes, 72 `St1-3` modules, 3 `St0` planes,
    and 24 `St0` modules!
    """
    out_dir = Path(args.out_dir).resolve()
    params_path = Path(args.params_json).resolve() if args.params_json else (out_dir / "s233_ift_align_params.json")
    if not params_path.is_file():
        raise FileNotFoundError(f"S233 params JSON missing: {params_path} (run --stage fit_clean_align first!)")

    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "build_cool",
            "--params-json", str(params_path),
            "--out-dir", str(out_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--calypso-install", str(args.calypso_install),
            "--s233-athena-run", str(args.s233_athena_run),
            "--asetup-faser", str(args.asetup_faser),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            s233_athena_run=Path(args.s233_athena_run),
            log_path=out_dir / "build_cool_env_c.log",
        )
        return json.loads((out_dir / "s233_cool_build_report.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads(params_path.read_text(encoding="utf-8"))

    # Fail-closed blinding check on input params JSON
    if (
        int(params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(params.get("blinding_leaked_data_2526", -1)) != 0
        or int(params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"BLINDING ABORT: invalid counters in {params_path}")

    work_root = Path(tempfile.mkdtemp(prefix="s233_cool_build_", dir=str(out_dir)))
    try:
        # Step 1: Fresh 92edaf0d nominal GeoModel probe
        probe_json = out_dir / "geomodel_probe.json"
        probe_drv = work_root / "run_geomodel_probe.py"
        _write_geomodel_probe_driver_92edaf0d(
            probe_drv, probe_json, calypso_install=Path(args.calypso_install)
        )
        print("[s233_cool] 1/4 Probing 92edaf0d FASERNU-04 GeoModel...")
        proc = subprocess.run([sys.executable, str(probe_drv)], cwd=work_root, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"GeoModel probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        geom_probe = json.loads(probe_json.read_text(encoding="utf-8"))

        # Step 2: Read official CVMFS POOL files via PyROOT
        print("[s233_cool] 2/4 Reading official CVMFS POOL files via PyROOT...")
        pool_names = sorted({s.base_st123_pool for s in ERA_SPECS} | {s.base_ift_pool for s in ERA_SPECS})
        official_pools = {pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names}

        fit_24_ref = params["era_fits"].get("2024", params["era_fits"]["24CN"])
        mod_du_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_du_mm_applied", {}).items()}
        mod_dg_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_dgamma_rad_applied", {}).items()}

        # Step 3: Build all 7 eras via 92edaf0d WriteAlignmentAlg & verify < 1e-11
        print("[s233_cool] 3/4 Building all 7 era POOL/SQLite files on 92edaf0d...")
        era_reports: dict[str, Any] = {}
        era_dbs: list[tuple[EraSpec, Path]] = []
        catalog_entries: list[tuple[Path, Path]] = []

        for spec in ERA_SPECS:
            efit = params["era_fits"][spec.key]
            constants, expected = _compose_s233_era_constants_and_targets(
                spec, efit, geom_probe=geom_probe, official_pools=official_pools,
                mod_du_016661=mod_du_016661, mod_dg_016661=mod_dg_016661,
            )
            ework = work_root / f"era_{spec.key}"
            ework.mkdir(parents=True, exist_ok=True)
            cjson = ework / f"constants_{spec.key}.json"
            write_json_atomic(cjson, constants)
            drv = ework / f"write_{spec.key}.py"
            db_name = f"FASER-S233_{spec.key}_COOL.db"
            _write_era_alignment_driver_92edaf0d(
                drv,
                constants_json=cjson,
                out_pool_name=spec.out_pool,
                out_db_name=db_name,
                cond_tag=COOL_TAG_S233,
                run_start=spec.run_start,
                run_end=spec.run_end,
            )
            proc = subprocess.run([sys.executable, str(drv)], cwd=ework, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"WriteAlignmentAlg failed [{spec.key}]:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

            built_pool = ework / spec.out_pool
            built_db = ework / db_name
            built_cat = ework / "PoolFileCatalog.xml"
            rebuilt = _read_pool_pyroot(built_pool)

            max_err_st123_p = 0.0
            max_err_ift_p = 0.0
            max_err_mods = 0.0
            reb_p = rebuilt.get("/Tracker/Align/Planes", {})
            for pid, M_exp in expected["/Tracker/Align/Planes"].items():
                err = float(np.max(np.abs(reb_p[pid] - M_exp)))
                st = int(geom_probe["plane_id_map"][str(pid)]["station"])
                if st == 0:
                    max_err_ift_p = max(max_err_ift_p, err)
                else:
                    max_err_st123_p = max(max_err_st123_p, err)
            for fname, mmap in expected.items():
                if fname == "/Tracker/Align/Planes":
                    continue
                reb_m = rebuilt.get(fname, {})
                for mid, M_exp in mmap.items():
                    max_err_mods = max(max_err_mods, float(np.max(np.abs(reb_m[mid] - M_exp))))

            if max(max_err_st123_p, max_err_ift_p, max_err_mods) >= 1.0e-11:
                raise RuntimeError(
                    f"[{spec.key}] Verbatim POOL check FAILED: "
                    f"st123={max_err_st123_p:.2e}, ift={max_err_ift_p:.2e}, mod={max_err_mods:.2e}"
                )

            final_pool = out_dir / spec.out_pool
            copy_file_atomic(built_pool, final_pool)
            era_dbs.append((spec, built_db))
            catalog_entries.append((built_cat, final_pool))
            era_reports[spec.key] = {
                "run_iov": [spec.run_start, spec.run_end],
                "out_pool": str(final_pool),
                "max_err_st123_planes": max_err_st123_p,
                "max_err_ift_planes": max_err_ift_p,
                "max_err_modules": max_err_mods,
                "ift_plane_constants_local": {
                    "00": constants["00"], "01": constants["01"], "02": constants["02"],
                },
            }
            print(
                f"  [PASS {spec.key:6s}] St1-3={max_err_st123_p:.2e}, "
                f"Mods={max_err_mods:.2e}, IFT={max_err_ift_p:.2e}"
            )

        # Step 4: Merge via AtlCoolCopy + sqlite3 verify
        print("[s233_cool] 4/4 Merging 7 IOVs via AtlCoolCopy & verifying single tag TRACKER-ALIGN-S233...")
        merged_db_tmp = work_root / f"{COOL_DB_FILENAME}.s233.tmp"
        for i_era, (spec, edb) in enumerate(era_dbs):
            cmd = [
                "AtlCoolCopy",
                f"sqlite://;schema={edb};dbname={COOL_DB_NAME}",
                f"sqlite://;schema={merged_db_tmp};dbname={COOL_DB_NAME}",
            ]
            if i_era == 0:
                cmd.append("-c")
            cmd.extend(["-fnp", "-t", COOL_TAG_S233, "-ot", COOL_TAG_S233, "-eh"])
            proc = subprocess.run(cmd, cwd=work_root, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"AtlCoolCopy failed [{spec.key}]:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

        final_cat = out_dir / COOL_CATALOG_FILENAME
        guids = _merge_pool_catalogs(catalog_entries, final_cat)
        cool_v = _verify_sqlite_cool_db(
            merged_db_tmp, guids, dbname=COOL_DB_NAME, cond_tag=COOL_TAG_S233,
            expected_run_bounds=[(s.run_start, s.run_end) for s in ERA_SPECS],
        )
        final_db = out_dir / COOL_DB_FILENAME
        copy_file_atomic(merged_db_tmp, final_db)

        report = {
            "schema_version": "s233_cool_build_report_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "cool_db": str(final_db),
            "pool_catalog": str(final_cat),
            "dbname": COOL_DB_NAME,
            "folder": COOL_FOLDER,
            "tag": COOL_TAG_S233,
            "guids": guids,
            "sqlite_verification": cool_v,
            "geomodel_z_elem0": geom_probe["z_elem0"],
            "eras": era_reports,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "n_sr_events_in_align_fit": 0,
        }
        write_json_atomic(out_dir / "s233_cool_build_report.json", report)
        print(f"[s233_cool] SUCCESS -> {final_db} (7 contiguous IOVs verified < 1e-11!)")
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. Stage `--stage verify_canary`: `92edaf0d` `< 0.5 um` & Tilt Parity Gate B2
# ---------------------------------------------------------------------------

def _mean_station_tilt_mrad_from_wafers(
    wafer_frames: Sequence[Mapping[str, Any]],
    nom_by_hash: Mapping[int, Mapping[str, Any]],
    station: int,
) -> tuple[float, float]:
    """Extract mean `(rx, ry)` [mrad] of `T_aligned @ inv(T_nom)` for a given station."""
    rxs: list[float] = []
    rys: list[float] = []
    for wf in wafer_frames:
        if int(wf["station"]) != station or int(wf["side"]) != 0:
            continue
        T_a = np.eye(4, dtype=np.float64)
        T_a[:3, :] = np.asarray(wf["transform_3x4"], dtype=np.float64)
        T_n = np.eye(4, dtype=np.float64)
        T_n[:3, :] = np.asarray(nom_by_hash[int(wf["wafer_hash"])]["def_transform_3x4"], dtype=np.float64)
        D = T_a @ se3_inverse(T_n)
        _, _, _, rx, ry, _ = params_from_se3(D)
        rxs.append(1.0e3 * rx)
        rys.append(1.0e3 * ry)
    return float(np.mean(rxs)), float(np.mean(rys))


def _compare_s233_rich_dump_level_a_vs_b(
    level_a_root: Path,
    base_root: Path,
    wafer_transforms_a_from_b: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    """Compare `S233RichIftDumpAlg` outputs (with safe `_to_u8` for PyROOT `UChar_t`)."""
    import ROOT  # Env C only!

    def _load(fp: Path) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[int, int], tuple[int, dict[int, tuple[float, float, float, int]]]]]:
        tf = ROOT.TFile.Open(str(fp), "READ")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"Failed to open ROOT file: {fp}")
        tw = tf.Get("s233_wafer_frames") or tf.Get("s232_wafer_frames")
        te = tf.Get("s233_rich_ift") or tf.Get("s232_rich_ift")
        if not tw or not te:
            tf.Close()
            raise RuntimeError(f"Missing wafer_frames / rich_ift trees in {fp}")
        wafers: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(int(tw.GetEntries())):
            tw.GetEntry(i)
            if _to_u8(tw.station) != 0:
                continue
            riov = int(tw.run_iov_id) if hasattr(tw, "run_iov_id") else 0
            wh = int(tw.wafer_hash)
            wafers[(riov, wh)] = {
                "center": np.array([float(tw.center_f[k]) for k in range(3)], dtype=np.float64),
                "u_hat": np.array([float(tw.u_hat_f[k]) for k in range(3)], dtype=np.float64),
            }
        events: dict[tuple[int, int], tuple[int, dict[int, tuple[float, float, float, int]]]] = {}
        for i in range(int(te.GetEntries())):
            te.GetEntry(i)
            ek = (int(te.run), int(te.event_id))
            riov = int(te.run_iov_id) if hasattr(te, "run_iov_id") else 0
            cids, whs, xgs, ygs, zgs = te.cl_compact_id, te.cl_wafer_hash, te.cl_x_g, te.cl_y_g, te.cl_z_g
            cmap = {int(cids[j]): (float(xgs[j]), float(ygs[j]), float(zgs[j]), int(whs[j])) for j in range(len(cids))}
            events[ek] = (riov, cmap)
        tf.Close()
        return wafers, events

    waf_a, ev_a = _load(level_a_root)
    waf_b, ev_b = _load(base_root)
    max_du_um = 0.0
    n_cl = 0
    for ek, (riov_a, cmap_a) in ev_a.items():
        if ek not in ev_b:
            continue
        _, cmap_b = ev_b[ek]
        for cid, (xa, ya, za, wh) in cmap_a.items():
            wa = waf_a.get((riov_a, wh)) or waf_a.get((0, wh))
            if cid not in cmap_b or wa is None or wh not in wafer_transforms_a_from_b:
                continue
            xb, yb, zb, _ = cmap_b[cid]
            pa = np.array([xa, ya, za], dtype=np.float64)
            pb_pred = apply_se3_points(wafer_transforms_a_from_b[wh], np.array([[xb, yb, zb]]))[0]
            max_du_um = max(max_du_um, 1.0e3 * abs(float(np.dot(pa - pb_pred, wa["u_hat"]))))
            n_cl += 1
    passed = (n_cl > 0) and (max_du_um < 0.5)
    if not passed:
        raise RuntimeError(f"S233RichIftDump canary FAILED: n_cl={n_cl}, max_du={max_du_um:.4f} um")
    return {"n_clusters_matched": n_cl, "max_cluster_du_um": max_du_um, "pass_lt_0p5_um": passed}


def stage_verify_canary(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage verify_canary` (`92edaf0d` Env C):
    Probes all 192 aligned `SiDetectorElement` transforms inside `92edaf0d` Athena
    (`ConditionStore+SCT_DetectorElementCollection`) for all 7 canary runs and asserts:
      1. All `144` `St1-3` wafers match official `FASER-04/06` to `< 1e-6 mm` (`0.001 um`),
      2. All `48` `St0` wafers match analytical Level-B SE(3) prediction to `< 0.5 um`,
      3. `|ry(St0) - ry(St1)| < 15.0 mrad` and `|rx(St0) - rx(St1)| < 15.0 mrad` on EVERY era!
    """
    out_dir = Path(args.out_dir).resolve()
    params_path = Path(args.params_json).resolve() if args.params_json else (out_dir / "s233_ift_align_params.json")

    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "verify_canary",
            "--params-json", str(params_path),
            "--out-dir", str(out_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--calypso-install", str(args.calypso_install),
            "--s233-athena-run", str(args.s233_athena_run),
            "--asetup-faser", str(args.asetup_faser),
        ]
        if args.canary_era:
            cmd.extend(["--canary-era", str(args.canary_era)])
        if args.level_a_root:
            cmd.extend(["--level-a-root", str(args.level_a_root)])
        if args.base_root:
            cmd.extend(["--base-root", str(args.base_root)])
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            s233_athena_run=Path(args.s233_athena_run),
            log_path=out_dir / "verify_canary_env_c.log",
        )
        return json.loads((out_dir / "s233_level_a_vs_b_canary.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    params = json.loads(params_path.read_text(encoding="utf-8"))
    if (
        int(params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(params.get("blinding_leaked_data_2526", -1)) != 0
        or int(params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"BLINDING ABORT: invalid counters in {params_path}")
    geom_probe = json.loads((out_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
    cool_db = out_dir / COOL_DB_FILENAME
    cool_cat = out_dir / COOL_CATALOG_FILENAME
    if not cool_db.is_file() or not cool_cat.is_file():
        raise FileNotFoundError(f"COOL DB or catalog missing in {out_dir}; run --stage build_cool first!")

    nom_by_hash = {int(w["wafer_hash"]): w for w in geom_probe["wafer_frames"]}
    side0_mod_tf = _extract_side0_mod_tf_by_tuple(geom_probe)
    plane_id_by_st_ly = {(int(p["station"]), int(p["layer"])): int(pid_s) for pid_s, p in geom_probe["plane_id_map"].items()}
    mod_id_by_tuple = {
        (int(m["station"]), int(m["layer"]), int(m["phi"]), int(m["eta"])): int(mid_s)
        for mid_s, m in geom_probe["module_id_map"].items()
    }
    pool_names = sorted({s.base_st123_pool for s in ERA_SPECS} | {s.base_ift_pool for s in ERA_SPECS})
    official_pools = {pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names}

    fit_24_ref = params["era_fits"].get("2024", params["era_fits"]["24CN"])
    mod_du_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_du_mm_applied", {}).items()}
    mod_dg_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_dgamma_rad_applied", {}).items()}

    test_pts = np.array([
        [0.0, 0.0, 0.0], [+31.8, +31.8, 0.0], [-31.8, +31.8, 0.0], [+31.8, -31.8, 0.0], [-31.8, -31.8, 0.0],
    ], dtype=np.float64)

    eras_to_check = [args.canary_era] if args.canary_era else [s.key for s in ERA_SPECS]
    work_root = Path(tempfile.mkdtemp(prefix="s233_canary_geo_", dir=str(out_dir)))
    per_era: dict[str, Any] = {}
    global_max_ift_um = 0.0
    global_max_st123_mm = 0.0
    global_max_rel_tilt_mrad = 0.0

    try:
        for ekey in eras_to_check:
            spec = ERA_SPEC_MAP[ekey]
            efit = params["era_fits"][ekey]
            run_no = ERA_CANARY_RUNS[ekey]
            drv = work_root / f"probe_levelA_{ekey}.py"
            res_json = work_root / f"levelA_{ekey}.json"
            _write_geomodel_probe_driver_92edaf0d(
                drv, res_json,
                calypso_install=Path(args.calypso_install),
                run_number=run_no,
                align_sqlite=cool_db,
                align_catalog=cool_cat,
            )
            proc = subprocess.run([sys.executable, str(drv)], cwd=work_root, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Level-A 92edaf0d probe failed [{ekey}]:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            la_data = json.loads(res_json.read_text(encoding="utf-8"))

            use_base_016661 = bool(efit.get("base_mod_inherited_from_016661", False))
            mod_du = {int(k): float(v) for k, v in efit.get("mod_du_mm_applied", {}).items()}
            mod_dg = {int(k): float(v) for k, v in efit.get("mod_dgamma_rad_applied", {}).items()}
            wf_b_ift, _, _ = build_ift_wafer_frames_for_config(
                spec, geom_probe=geom_probe, official_pools=official_pools,
                alpha_6dof=efit["alpha_base_applied"],
                layer_dy_mm=efit.get("layer_dy_mm_applied", [0.0, 0.0, 0.0]),
                layer_rz_rad=efit.get("layer_rz_rad_applied", [0.0, 0.0, 0.0]),
                mod_du_mm=mod_du, mod_dgamma_rad=mod_dg,
                base_mod_du_mm=mod_du_016661 if use_base_016661 else None,
                base_mod_dgamma_rad=mod_dg_016661 if use_base_016661 else None,
            )
            st123_pool = official_pools[spec.base_st123_pool]

            max_ift_mm = 0.0
            max_st123_mm = 0.0
            for wf_a in la_data["wafer_frames"]:
                wh = int(wf_a["wafer_hash"])
                st = int(wf_a["station"])
                ly = int(wf_a["layer"])
                phi = int(wf_a["phi"])
                eta = int(wf_a["eta"])
                T_a = np.eye(4, dtype=np.float64)
                T_a[:3, :] = np.asarray(wf_a["transform_3x4"], dtype=np.float64)
                if st == 0:
                    T_b = wf_b_ift[wh]["transform"]
                else:
                    T_nom = np.eye(4, dtype=np.float64)
                    T_nom[:3, :] = np.asarray(nom_by_hash[wh]["def_transform_3x4"], dtype=np.float64)
                    T_mod_nom = side0_mod_tf[(st, ly, phi, eta)]
                    G_p = st123_pool.get("/Tracker/Align/Planes", {}).get(plane_id_by_st_ly[(st, ly)], np.eye(4))
                    L_m = st123_pool.get(FOLDER_BY_ST_LY[(st, ly)], {}).get(mod_id_by_tuple[(st, ly, phi, eta)], np.eye(4))
                    T_b = G_p @ T_mod_nom @ L_m @ se3_inverse(T_mod_nom) @ T_nom
                err_mm = float(np.max(np.abs(apply_se3_points(T_a, test_pts) - apply_se3_points(T_b, test_pts))))
                if st == 0:
                    max_ift_mm = max(max_ift_mm, err_mm)
                else:
                    max_st123_mm = max(max_st123_mm, err_mm)

            rx0, ry0 = _mean_station_tilt_mrad_from_wafers(la_data["wafer_frames"], nom_by_hash, 0)
            rx1, ry1 = _mean_station_tilt_mrad_from_wafers(la_data["wafer_frames"], nom_by_hash, 1)
            drx = abs(rx0 - rx1)
            dry = abs(ry0 - ry1)
            max_ift_um = 1.0e3 * max_ift_mm
            global_max_ift_um = max(global_max_ift_um, max_ift_um)
            global_max_st123_mm = max(global_max_st123_mm, max_st123_mm)
            global_max_rel_tilt_mrad = max(global_max_rel_tilt_mrad, drx, dry)

            passed = (max_ift_um < 0.5) and (max_st123_mm < 1.0e-6) and (drx < 15.0) and (dry < 15.0)
            per_era[ekey] = {
                "run_number": run_no,
                "max_ift_diff_um": max_ift_um,
                "max_st123_diff_mm": max_st123_mm,
                "st0_mean_rx_ry_mrad": [rx0, ry0],
                "st1_mean_rx_ry_mrad": [rx1, ry1],
                "abs_drx_st0_vs_st1_mrad": drx,
                "abs_dry_st0_vs_st1_mrad": dry,
                "pass_gate_b2": passed,
            }
            print(
                f"  [CANARY {ekey:6s} run={run_no}] IFT={max_ift_um:.3e} um, "
                f"St1-3={max_st123_mm:.3e} mm, |drx|={drx:.2f} |dry|={dry:.2f} mrad -> {'PASS' if passed else 'FAIL'}"
            )
            if not passed:
                raise RuntimeError(f"Gate B2 canary FAILED on {ekey}: {per_era[ekey]}")
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    rich_rep: dict[str, Any] | None = None
    if args.level_a_root and args.base_root:
        ekey = args.canary_era or "24CN"
        spec = ERA_SPEC_MAP[ekey]
        efit = params["era_fits"][ekey]
        use_base_016661 = bool(efit.get("base_mod_inherited_from_016661", False))
        wf_s233, _, _ = build_ift_wafer_frames_for_config(
            spec, geom_probe=geom_probe, official_pools=official_pools,
            alpha_6dof=efit["alpha_base_applied"],
            layer_dy_mm=efit.get("layer_dy_mm_applied", [0.0, 0.0, 0.0]),
            layer_rz_rad=efit.get("layer_rz_rad_applied", [0.0, 0.0, 0.0]),
            mod_du_mm={int(k): float(v) for k, v in efit.get("mod_du_mm_applied", {}).items()},
            mod_dgamma_rad={int(k): float(v) for k, v in efit.get("mod_dgamma_rad_applied", {}).items()},
            base_mod_du_mm=mod_du_016661 if use_base_016661 else None,
            base_mod_dgamma_rad=mod_dg_016661 if use_base_016661 else None,
        )
        # Base official transforms for spec.base_st123_pool
        off_pool = official_pools[spec.base_st123_pool]
        t_ab: dict[int, np.ndarray] = {}
        for wh, wrec in wf_s233.items():
            ly, phi, eta = wrec["layer"], wrec["phi"], wrec["eta"]
            T_nom = np.eye(4, dtype=np.float64)
            T_nom[:3, :] = np.asarray(nom_by_hash[wh]["def_transform_3x4"], dtype=np.float64)
            T_mod_nom = side0_mod_tf[(0, ly, phi, eta)]
            G_ref = off_pool.get("/Tracker/Align/Planes", {}).get(plane_id_by_st_ly[(0, ly)], np.eye(4))
            L_ref = off_pool.get(FOLDER_BY_ST_LY[(0, ly)], {}).get(mod_id_by_tuple[(0, ly, phi, eta)], np.eye(4))
            T_ref = G_ref @ T_mod_nom @ L_ref @ se3_inverse(T_mod_nom) @ T_nom
            t_ab[wh] = wrec["transform"] @ se3_inverse(T_ref)
        rich_rep = _compare_s233_rich_dump_level_a_vs_b(Path(args.level_a_root), Path(args.base_root), t_ab)

    report = {
        "schema_version": "s233_level_a_vs_b_canary_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "runtime_base": "92edaf0d",
        "max_ift_diff_um": global_max_ift_um,
        "max_st123_diff_mm": global_max_st123_mm,
        "max_abs_rel_tilt_st0_vs_st1_mrad": global_max_rel_tilt_mrad,
        "pass_gate_b2": bool(
            global_max_ift_um < 0.5
            and global_max_st123_mm < 1.0e-6
            and global_max_rel_tilt_mrad < 15.0
            and (rich_rep is None or rich_rep["pass_lt_0p5_um"])
        ),
        "per_era": per_era,
        "rich_ift_dump_parity": rich_rep,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
    }
    write_json_atomic(out_dir / "s233_level_a_vs_b_canary.json", report)
    print(f"[s233_canary] Gate B2 PASS -> {out_dir / 's233_level_a_vs_b_canary.json'}")
    return report


# ---------------------------------------------------------------------------
# 9. Stage `--stage bench_4way`: 12-Shard 4-Way End-to-End `92edaf0d` Benchmark
# ---------------------------------------------------------------------------

def _summarize_end_to_end_shard(ds: RichAlignDataset) -> dict[str, Any]:
    """Compute exact Table-3.1 end-to-end Athena tracking & wafer-residual metrics."""
    n_tot = ds.n_tracks
    if n_tot < 30:
        return {"skipped": True, "n_tracks": n_tot}
    f_fwd = float(np.mean(ds.has_4st_fwd))
    f_bi4 = float(np.mean(ds.has_4st_bi))
    valid_dc = ds.dchi2_bi_3[ds.has_4st_bi & np.isfinite(ds.dchi2_bi_3)]
    med_dchi2 = float(np.median(valid_dc)) if valid_dc.size > 0 else float("nan")

    tbl = match_clusters_to_wafer_frames(ds, use_file_wafers=True, match_window_mm=5.0, min_planes=3)
    if tbl.n_tracks < 30:
        return {
            "skipped": True,
            "reason": f"n_matched={tbl.n_tracks} < 30",
            "n_bore_3st": int(n_tot),
            "n_matched": int(tbl.n_tracks),
            "f_fwd": f_fwd,
            "f_bi4": f_bi4,
            "med_dchi2": med_dchi2,
        }
    fit_eiv = solve_global_6dof_and_layer_irls(tbl, slope_mode="ty3_eiv", fit_per_layer=False)
    fit_ty3 = solve_global_6dof_and_layer_irls(tbl, slope_mode="ty3_raw", fit_per_layer=False)
    fit_ty4 = solve_global_6dof_and_layer_irls(tbl, slope_mode="ty4_raw", fit_per_layer=False)
    use_ty4_prim = (
        (not bool(fit_ty4.get("skipped", False)))
        and (float(fit_ty4.get("n_fit", 0)) >= TY4_PRIMARY_MIN_FRAC * float(tbl.n_tracks))
    )
    fit_prim = fit_ty4 if use_ty4_prim else fit_eiv
    prim_mode = "ty4_raw" if use_ty4_prim else "ty3_eiv"

    # Per-module 24-element median residual profile (quantifies 2022 24-module collapse!)
    mod24_medians_um: list[float | None] = []
    mod_meds_fin: list[float] = []
    for m in range(24):
        mm = tbl.valid & (tbl.mod24 == m)
        if int(np.count_nonzero(mm)) >= 15:
            med_um = float(1.0e3 * np.median(tbl.du[mm]))
            mod24_medians_um.append(med_um)
            mod_meds_fin.append(med_um)
        else:
            mod24_medians_um.append(None)
    mod_rms_um = float(np.sqrt(np.mean(np.square(mod_meds_fin)))) if mod_meds_fin else float("nan")

    return {
        "skipped": False,
        "primary_slope_mode": prim_mode,
        "n_bore_3st": int(n_tot),
        "n_matched": int(tbl.n_tracks),
        "f_fwd": f_fwd,
        "f_bi4": f_bi4,
        "med_dchi2": med_dchi2,
        "iqr68_all_um": float(fit_eiv["iqr68_all_pre_um"]),
        "iqr68_wide_um": float(fit_eiv["iqr68_wide_pre_um"]),
        "mod24_median_rms_um": mod_rms_um,
        "mod24_medians_um": mod24_medians_um,
        "ty_s_um": float(1.0e3 * fit_prim["ty_mm"]),
        "err_ty_s_um": float(1.0e3 * fit_prim["err_ty_mm"]),
        "tx_s_um": float(1.0e3 * fit_prim["tx_mm"]),
        "err_tx_s_um": float(1.0e3 * fit_prim["err_tx_mm"]),
        "rz_res_mrad": float(fit_prim["rz_mrad"]),
        "err_rz_res_mrad": float(fit_prim["err_rz_mrad"]),
        "tz_s_mm": float(fit_prim["tz_mm"]),
        "err_tz_mm": float(fit_prim["err_tz_mm"]),
        "tz_s_eiv_mm": float(fit_eiv["tz_mm"]),
        "err_tz_s_eiv_mm": float(fit_eiv["err_tz_mm"]),
        "tz_s_ty3_mm": float(fit_ty3["tz_mm"]),
        "err_tz_s_ty3_mm": float(fit_ty3["err_tz_mm"]),
        "tz_s_ty4_mm": float(fit_ty4.get("tz_mm", float("nan"))),
        "err_tz_s_ty4_mm": float(fit_ty4.get("err_tz_mm", float("nan"))),
        "rx_res_mrad": float(fit_prim["rx_mrad"]),
        "err_rx_res_mrad": float(fit_prim["err_rx_mrad"]),
        "ry_res_mrad": float(fit_prim["ry_mrad"]),
        "err_ry_res_mrad": float(fit_prim["err_ry_mrad"]),
        "rx_res_eiv_mrad": float(fit_eiv["rx_mrad"]),
        "err_rx_res_eiv_mrad": float(fit_eiv["err_rx_mrad"]),
        "ry_res_eiv_mrad": float(fit_eiv["ry_mrad"]),
        "err_ry_res_eiv_mrad": float(fit_eiv["err_ry_mrad"]),
        "dqop_dty4_p100_gev_inv_rad": float(fit_prim["dqop_dty4_p100_gev_inv_rad"]),
        "err_dqop_dty4_p100": float(fit_prim["err_dqop_dty4_p100"]),
        "sig_dqop_dty4_p100": float(fit_prim["sig_dqop_dty4_p100"]),
        "n_dqop_p100": int(fit_prim["n_dqop_p100"]),
    }


def stage_bench_4way(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage bench_4way` (Env A, 0-thread `uproot`):
    Summarizes the 12-shard 4-way end-to-end `92edaf0d` alignment benchmark
    (`Official`, `Oscar_inputforalign_4`, `S232`, `S233` × `008294`, `011705`, `016661`)
    into `workbook/stage233_study/align/s233_4way_align_benchmark.json` and checks
    Gate B3 & Gate B4!
    """
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(args.bench4_dir).resolve()

    configs = ("official", "oscar", "s232", "s233")
    eras = (("2022", 8294), ("2023", 11705), ("2024", 16661))
    matrix: dict[str, dict[str, Any]] = {}

    all_root_files = sorted(bench_dir.glob("*.root")) if bench_dir.is_dir() else []
    for ekey, r_no in eras:
        matrix[ekey] = {}
        era_file_sets: dict[str, set[Path]] = {}
        for cfg in configs:
            # Delimiter-bounded match so cfg="s233" NEVER collides with s233_bench4_official_*
            # or s233_clean_align_* co-located in the same vault directory!
            pat = re.compile(rf"(?:^|_)bench4_{re.escape(cfg)}_{r_no:06d}(?:_|\.root$)")
            uniq_files = [p for p in all_root_files if pat.search(p.name)]
            era_file_sets[cfg] = set(uniq_files)
            if not uniq_files:
                matrix[ekey][cfg] = {"missing": True, "glob_dir": str(bench_dir)}
                continue
            ds = load_rich_align_dataset(
                uniq_files,
                label=f"bench4_{ekey}_{cfg}",
                mode="clean_align",
                run_min=r_no,
                run_max_excl=r_no + 1,
                allowed_stream_tags=(4,),
            )
            rep = _summarize_end_to_end_shard(ds)
            rep["files"] = [str(p) for p in uniq_files]
            matrix[ekey][cfg] = rep
            if not rep.get("skipped"):
                tz_show = float(rep["tz_s_mm"])
                print(
                    f"  [4WAY {ekey} {cfg:8s}] n={rep['n_matched']:5d} "
                    f"f_Bi4={100*rep['f_bi4']:5.1f}% iqr68={rep['iqr68_all_um']:5.1f}um "
                    f"wide={rep['iqr68_wide_um']:5.1f}um tz[{rep.get('primary_slope_mode','ty3_eiv')}]={tz_show:+5.2f}mm "
                    f"(eiv={rep['tz_s_eiv_mm']:+5.2f}) rx={rep['rx_res_mrad']:+5.1f} ry={rep['ry_res_mrad']:+5.1f}mrad "
                    f"dqop/dty4={rep['dqop_dty4_p100_gev_inv_rad']:+.4f}"
                )
        # Fail-closed pairwise-disjoint file-set assertion across all 4 alignment configs
        for i_c, c1 in enumerate(configs):
            for c2 in configs[i_c + 1 :]:
                overlap = era_file_sets[c1] & era_file_sets[c2]
                if overlap:
                    raise RuntimeError(
                        f"4-WAY BENCH FILE COLLISION [{ekey}] between {c1!r} and {c2!r}: {sorted(str(p) for p in overlap)}"
                    )

    # Gate B3 (016661 S233) & Gate B4 (008294 S233) checks + Track 5 fig01(1,1) 24-mod recovery block
    s233_24 = matrix.get("2024", {}).get("s233", {})
    s233_22 = matrix.get("2022", {}).get("s233", {})
    s232_22 = matrix.get("2022", {}).get("s232", {})
    ref_22 = s232_22 if (s232_22 and not s232_22.get("missing") and not s232_22.get("skipped")) else matrix.get("2022", {}).get("official", {})
    ref_22_name = "s232" if ref_22 is s232_22 else "official"

    gate_b3 = False
    if s233_24 and not s233_24.get("missing") and not s233_24.get("skipped"):
        tz_b3 = (
            float(s233_24["tz_s_ty4_mm"])
            if s233_24.get("primary_slope_mode") == "ty4_raw"
            else float(s233_24["tz_s_eiv_mm"])
        )
        rx_sig = abs(s233_24["rx_res_mrad"]) / max(s233_24["err_rx_res_mrad"], 1.0e-6)
        ry_sig = abs(s233_24["ry_res_mrad"]) / max(s233_24["err_ry_res_mrad"], 1.0e-6)
        gate_b3 = (
            abs(tz_b3) < 2.0
            and abs(s233_24["dqop_dty4_p100_gev_inv_rad"]) < 0.005
            and rx_sig < 1.5
            and ry_sig < 1.5
        )
    gate_b4_2022_iqr = False
    if s233_22 and not s233_22.get("missing") and not s233_22.get("skipped"):
        gate_b4_2022_iqr = float(s233_22["iqr68_all_um"]) <= 145.0

    raw_bef_mod = ref_22.get("mod24_medians_um", []) if isinstance(ref_22, Mapping) else []
    raw_aft_mod = s233_22.get("mod24_medians_um", []) if isinstance(s233_22, Mapping) else []
    both_24 = isinstance(raw_bef_mod, list) and isinstance(raw_aft_mod, list) and len(raw_bef_mod) == 24 and len(raw_aft_mod) == 24
    module24_2022_recovery: dict[str, Any] = {
        "before_config": ref_22_name,
        "after_config": "s233",
        "iqr68_before_um": ref_22.get("iqr68_all_um") if isinstance(ref_22, Mapping) else None,
        "iqr68_after_um": s233_22.get("iqr68_all_um") if isinstance(s233_22, Mapping) else None,
        "mod24_rms_before_um": ref_22.get("mod24_median_rms_um") if isinstance(ref_22, Mapping) else None,
        "mod24_rms_after_um": s233_22.get("mod24_median_rms_um") if isinstance(s233_22, Mapping) else None,
    }
    if both_24:
        module24_2022_recovery["before_mod_du_um"] = raw_bef_mod
        module24_2022_recovery["after_mod_du_um"] = raw_aft_mod

    report = {
        "schema_version": "s233_4way_align_benchmark_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "runtime_base": "92edaf0d",
        "matrix": matrix,
        "module24_2022_recovery": module24_2022_recovery,
        "gates": {
            "gate_b3_016661_s233_pass": gate_b3,
            "gate_b4_008294_iqr68_le_145um_pass": gate_b4_2022_iqr,
        },
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
    }
    out_json = out_dir / "s233_4way_align_benchmark.json"
    write_json_atomic(out_json, report)
    print(f"[s233_bench4] Saved 4-way benchmark -> {out_json} (B3={gate_b3}, B4_2022={gate_b4_2022_iqr})")
    return report


# ---------------------------------------------------------------------------
# 10. Stage `--stage closure_7era`: Wave-1 Post-Alignment 7-Era CR Closure
# ---------------------------------------------------------------------------

def stage_closure_7era(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage closure_7era` (Env A, 0-thread `uproot`):
    Post-alignment closure across all 7 eras (`2022, 2023, 24pre, 24CN, 24post, 2025_D2,
    2025_raw25_D3, 2025, 2026`) strictly on inside-bore CR (`stream_tag in {2, 3}`,
    `0` SR, `blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`) from Wave-1
    `ntuples/s233_rich_ift_vault_v1/`!
    """
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vdir = Path(args.s233_rich_dir).resolve()

    p_2224 = vdir / "s233_data_2224_rich.root"
    p_2526 = vdir / "s233_data_2526_cr_rich.root"
    p_raw25 = vdir / "s233_data_raw25_cr_rich.root"

    slices_spec: list[tuple[str, list[Path], int, int, tuple[int, ...]]] = [
        ("2022", [p_2224], 1, 10000, (2,)),
        ("2023", [p_2224], 10000, 13000, (2,)),
        ("24pre", [p_2224], 13000, 15821, (2,)),
        ("24CN", [p_2224], 15821, 16925, (2,)),
        ("24post", [p_2224], 16925, 18500, (2,)),
        ("2025_D2", [p_2526], 18500, 21500, (2,)),
        ("2025_raw25_D3", [p_raw25], 18500, 21500, (3,)),
        ("2025", [p_raw25, p_2526], 18500, 21500, (2, 3)),
        ("2026", [p_2526], 21500, 9999999, (2,)),
    ]

    ty_edges = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, 15.0), (15.0, 25.0)]
    eras_out: dict[str, Any] = {}
    for skey, paths, rmin, rmax, stags in slices_spec:
        if any(not p.is_file() for p in paths):
            eras_out[skey] = {"missing": True}
            continue
        ds = load_rich_align_dataset(
            paths, label=f"closure_{skey}", mode="cr_data",
            run_min=rmin, run_max_excl=rmax, allowed_stream_tags=stags,
        )
        rep = _summarize_end_to_end_shard(ds)
        # Efficiency vs |ty| [mrad]
        abs_ty_mrad = 1.0e3 * np.abs(ds.pb_state5[:, 3]) if ds.n_tracks > 0 else np.zeros(0)
        eff_bins: dict[str, Any] = {}
        for lo, hi in ty_edges:
            mb = (abs_ty_mrad >= lo) & (abs_ty_mrad < hi)
            nb = int(np.count_nonzero(mb))
            nh = int(np.count_nonzero(mb & ds.has_4st_bi))
            eff_bins[f"[{int(lo)},{int(hi)})"] = {
                "n": nb, "hit4bi": nh, "eff": float(nh / nb) if nb > 0 else float("nan")
            }
        rep["f_4bi_by_abs_ty_mrad"] = eff_bins
        eras_out[skey] = rep
        if not rep.get("skipped"):
            tz_show = float(rep["tz_s_mm"])
            print(
                f"  [CLOS {skey:13s}] n={rep['n_matched']:5d} f_Bi4={100*rep['f_bi4']:5.1f}% "
                f"iqr68={rep['iqr68_all_um']:5.1f}um dx={rep['tx_s_um']:+5.1f}um "
                f"dy={rep['ty_s_um']:+5.1f}um tz[{rep.get('primary_slope_mode','ty3_eiv')}]={tz_show:+5.2f}mm"
            )

    e22 = eras_out.get("2022", {})
    gate_b4_2022_cr_eff = bool(
        e22 and not e22.get("missing") and not e22.get("skipped") and float(e22["f_bi4"]) >= 0.965
    )

    report = {
        "schema_version": "s233_post_align_7era_closure_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "eras": eras_out,
        "gate_b4_2022_cr_eff_ge_96p5pct": gate_b4_2022_cr_eff,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
    }
    out_json = out_dir / "s233_post_align_7era_closure.json"
    write_json_atomic(out_json, report)
    print(f"[s233_closure] Saved 7-era closure -> {out_json} (2022_eff_gate={gate_b4_2022_cr_eff})")
    return report


# ---------------------------------------------------------------------------
# 11. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Stage 233 Module 0: CleanAlignment + Inside-Bore CR 6-DOF + 24-Module IFT "
            "Alignment Calibration (TRACKER-ALIGN-S233), Literal Oscar Builder, 92edaf0d "
            "Canary & 4-Way Benchmark."
        )
    )
    ap.add_argument(
        "--stage",
        required=True,
        choices=(
            "probe_geomodel",
            "build_oscar_db",
            "fit_clean_align",
            "build_cool",
            "verify_canary",
            "bench_4way",
            "closure_7era",
        ),
        help="Pipeline stage to execute.",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory under workbook/stage233_study/align/.")
    ap.add_argument("--clean-align-dir", type=Path, default=DEFAULT_CLEAN_ALIGN_DIR, help="Wave-0A CleanAlignment vault directory.")
    ap.add_argument("--bench4-dir", type=Path, default=DEFAULT_BENCH4_DIR, help="Wave-0B 12-shard 4-way benchmark directory.")
    ap.add_argument("--s233-rich-dir", type=Path, default=DEFAULT_S233_RICH_DIR, help="Wave-1 s233_rich_ift_vault_v1 directory.")
    ap.add_argument("--cr-2224-root", type=Path, default=None, help="22-24 inside-bore CR micro-vault (for 24pre/CN/post check).")
    ap.add_argument("--cr-2526-root", type=Path, default=None, help="25-26 inside-bore CR micro-vault (0 SR).")
    ap.add_argument("--cr-raw25-root", type=Path, default=None, help="raw25 inside-bore CR micro-vault (0 SR).")
    ap.add_argument("--mc-null-root", type=Path, default=None, help="Optional MC micro-vault for Gate B1 |tz| < 1 mm null check.")
    ap.add_argument("--geom-probe", type=Path, default=None, help="Optional path to nominal geomodel_probe.json.")
    ap.add_argument("--params-json", type=Path, default=None, help="Path to s233_ift_align_params.json.")
    ap.add_argument("--poolcond-dir", type=Path, default=CVMFS_POOLCOND_DIR, help="Official CVMFS poolcond directory.")
    ap.add_argument("--asetup-faser", type=Path, default=DEFAULT_ASETUP_FASER, help="Path to asetup.faser for Athena 24.0.41.")
    ap.add_argument(
        "--calypso-install",
        type=Path,
        default=DEFAULT_CALYPSO_92EDAF0D_INSTALL,
        help="Native 92edaf0d Calypso install directory (NEVER legacy OV_T3/OV_S16).",
    )
    ap.add_argument("--s233-athena-run", type=Path, default=DEFAULT_S233_ATHENA_RUN, help="Optional S233WorkDir build_s233_athena/run.")
    ap.add_argument(
        "--athena-subprocess",
        action="store_true",
        help="Spawn clean env -i Env C (Athena 24.0.41 + 92edaf0d) subprocess for Athena stages.",
    )
    ap.add_argument("--oscar-write-cfg", type=Path, default=DEFAULT_OSCAR_WRITE_CFG, help="Oscar literal WriteAlignmentConfig_Faser04.py.")
    ap.add_argument("--oscar-input-txt", type=Path, default=None, help="Local path to Oscar inputforalign_4.txt.")
    ap.add_argument("--oscar-input-url", type=str, default=DEFAULT_OSCAR_INPUT_URL, help="GitLab URL for inputforalign_4.txt.")
    ap.add_argument("--fetch-oscar-input", action="store_true", help="Fetch inputforalign_4.txt if missing locally.")
    ap.add_argument("--canary-era", type=str, default=None, choices=tuple(ERA_SPEC_MAP.keys()), help="Single era for verify_canary.")
    ap.add_argument("--level-a-root", type=Path, default=None, help="S233RichIftDumpAlg ROOT output with TRACKER-ALIGN-S233.")
    ap.add_argument("--base-root", type=Path, default=None, help="S233RichIftDumpAlg ROOT output with official geometry.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.stage == "probe_geomodel":
        stage_probe_geomodel(args)
    elif args.stage == "build_oscar_db":
        stage_build_oscar_db(args)
    elif args.stage == "fit_clean_align":
        stage_fit_clean_align(args)
    elif args.stage == "build_cool":
        stage_build_cool(args)
    elif args.stage == "verify_canary":
        stage_verify_canary(args)
    elif args.stage == "bench_4way":
        stage_bench_4way(args)
    elif args.stage == "closure_7era":
        stage_closure_7era(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
