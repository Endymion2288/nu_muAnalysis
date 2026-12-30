#!/usr/bin/env python3
"""
s235_geom_align_builder.py — Stage 235 Track 1 (Geometry & Station-Rigid Alignment Builder):
  1. Station-Rigid `±31.5 mm` Pivot 5-DOF + 24-Module Calibration (`--stage calibrate_rigid5`):
     - Calibrates `TRACKER-ALIGN-S235-RIGID5` at `dz_geo = -27.000 mm` (`z_pivot = -1887.15 mm`)
       on ZERO-SR data ONLY (`2022 008294`, `2023 011705`, `2024 016661`, `2025 raw25 CR`,
       `2026 data_2526_cr`), enforcing `NoRedQBlindingGuard-v3.2` fail-closed (`0` 25-26 SR,
       `0` Era-A SR).
     - Explicitly refreshes `2022` 24-module Empirical-Bayes local constants + station-rigid `rz`
       roll on `008294` (curing Stage 233's `Mod 0/8/16 = -152/-152/-119 um` & `rz_res = +0.296 mrad`).
     - Exports `solve_station_rigid_woodbury(...)`, `solve_24module_eb_irls(...)`,
       `analyze_fisher_6x6(...)`, and `compose_rigid_se3_update(...)` for Track 2 Exp 2B.
     - Writes `workbook/stage235_study/geom_align/s235_rigid5_align_params.json` (including
       `cov_6x6_rigid`, `cov_6x6_rigid_plus_yets` with `sigma_YETS = 0.75 mm`, eigenmodes `e0..e5`)
       and `workbook/stage235_study/geom_align/s235_fisher_6x6_atlas.json` (Exp 2C 6x6 atlas).
  2. GeoModel SQLite Builder (`--stage geomdb`):
     - Builds all Pillar 1 (`0000`, `m2700`, `opt22..opt26`, MC fine `m0200..p0200`) and Pillar 3
       (`G4-1..G4-6` + `G4-6b`) `geomDB_sqlite` files under `geomdb/`, verifying exact SQL row
       mutations, zero unintended schema/table drift, and analytical sub-volume clearances.
  3. Mode-1 Rotated Material Map Builder (`--stage matmaps`):
     - Builds BOTH `FASERNU-04` (24-surf) and `FASERNU-05` (25-surf: `3.0 mm W` at `-1744.65 mm`
       + `100.0 mm C` at `-1693.15 mm`) uncompressed rotated JSON maps for every `dz_geo` grid point,
       verifying `|x_app1 - (-1885.1075 + dz_geo)| < 1e-6 mm` and official `RotatedMaterialMap`.
  4. Exact `z_elem0`-Conjugated COOL `/Tracker/Align` Builder (`--stage cool` &
     `build_cool_bundle_from_params(...)`):
     - Builds Scheme A/B/C/C'/D + Exp 2A 19-point Data (`CONDBR3`) & MC (`OFLP200`) COOL bundles
       inside pristine `env -i` Env C (`Athena,24.0.41` + stock `round2_validation_92edaf0d/install`).
     - Exposes `build_cool_bundle_from_params(...)` for Track 2's 5-iteration alignment loop.
  5. Fail-Closed Wafer-Frame Conjugation Verifier (`--stage verify_conjugation`):
     - Runs 1-event Env C geometry dumps across Schemes A/B/C/D and asserts `< 1e-12 mm` transverse
       invariance, `< 1e-14` strip-axis invariance, and `< 1e-12 mm` Scheme C vs Scheme D `z` match.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread env vars BEFORE importing numpy!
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

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent


# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Constants, Paths, Grids & Physics Parameters
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage235_study" / "geom_align"
DEFAULT_GEOMDB_DIR = DEFAULT_OUT_DIR / "geomdb"
DEFAULT_MATMAP_DIR = DEFAULT_OUT_DIR / "matmaps"
DEFAULT_COOL_DIR = DEFAULT_OUT_DIR / "cool"

DEFAULT_S233_ALIGN_DIR = REPO_DIR / "workbook" / "stage233_study" / "align"
DEFAULT_S234_VAULT_DIR = REPO_DIR / "ntuples" / "s234_geomodel_vault_v1"
DEFAULT_S233_VAULT_DIR = REPO_DIR / "ntuples" / "s233_rich_ift_vault_v1"
DEFAULT_ASETUP_FASER = Path("/eos/home-x/xcheng/FASER/calypso/asetup.faser")
DEFAULT_CALYPSO_92EDAF0D_INSTALL = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/"
    "round2_validation_92edaf0d/install"
)
DEFAULT_CALYPSO_SOURCE = Path("/eos/home-x/xcheng/FASER/geoRotation_calypso_latest")

CVMFS_DB_RELEASE = Path("/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current")
DEFAULT_CVMFS_GEOMDB = CVMFS_DB_RELEASE / "geomDB" / "geomDB_sqlite"
DEFAULT_CVMFS_POOLCOND = CVMFS_DB_RELEASE / "poolcond"
DEFAULT_REF_MATMAP_FASERNU04 = (
    REPO_DIR
    / "build_s233_athena"
    / "run"
    / "data"
    / "material-maps-fasernu04-complete-rotated-rowmajor.json"
)

# Exact physical Nov 2022 CAD survey IFT rotation [rad] (audit_s235_acts_stability.md §3.2)
# Produces exact ACTS v32.0.2 cliffs: [-1.01, +0.73] mm at env=2.0 mm, [-6.01, +5.73] mm at env=7.0 mm!
PHYSICAL_SURVEY_IFT_ROT_RAD: tuple[float, float, float] = (
    +4.061e-3,   # rx [rad]
    -7.756e-3,   # ry [rad]
    +2.998e-3,   # rz [rad]
)
Z_PB_PLUS_MM = -1640.0  # Unbiased 3ST t3_pb_state5 reference plane (Schema 23301)

# Blinding & calibration guard constants (NoRedQBlindingGuard-v3.2)
UNBLINDED_MAX_RUN = 17230
BLINDING_GUARD_VERSION = "NoRedQBlindingGuard-v3.2"

# Exact unbiased 5-year dz_opt(year) from audit_s235_yearopt_corr.md (direct 2026 CR = -27.460)
S235_DZ_GEO_REF_MM = -27.000
S235_SIGMA_YETS_MM = 0.75
S235_DZ_OPT_BY_YEAR_MM: dict[str, float] = {
    "2022": -26.479,
    "2023": -27.773,
    "2024": -25.986,
    "2025": -26.935,
    "2026": -27.460,
}
S235_DZ_COOL_BY_YEAR_MM: dict[str, float] = {
    yr: round(dz - S235_DZ_GEO_REF_MM, 6) for yr, dz in S235_DZ_OPT_BY_YEAR_MM.items()
}
S235_DZ_COOL_BY_ERA_MM: dict[str, float] = {
    "2022": S235_DZ_COOL_BY_YEAR_MM["2022"],
    "2023": S235_DZ_COOL_BY_YEAR_MM["2023"],
    "24pre": S235_DZ_COOL_BY_YEAR_MM["2024"],
    "24CN": S235_DZ_COOL_BY_YEAR_MM["2024"],
    "24post": S235_DZ_COOL_BY_YEAR_MM["2024"],
    "2025": S235_DZ_COOL_BY_YEAR_MM["2025"],
    "2026": S235_DZ_COOL_BY_YEAR_MM["2026"],
}

# Pillar 1 & MC fine dz_geo grid (tags -> exact dz_geo [mm])
S235_DZ_GRID: tuple[tuple[str, float], ...] = (
    ("0000", 0.000),
    ("m2700", -27.000),
    ("opt22", S235_DZ_OPT_BY_YEAR_MM["2022"]),
    ("opt23", S235_DZ_OPT_BY_YEAR_MM["2023"]),
    ("opt24", S235_DZ_OPT_BY_YEAR_MM["2024"]),
    ("opt25", S235_DZ_OPT_BY_YEAR_MM["2025"]),
    ("opt26", S235_DZ_OPT_BY_YEAR_MM["2026"]),
    ("m0200", -2.000),
    ("m0150", -1.500),
    ("m0100", -1.000),
    ("m0050", -0.500),
    ("p0050", +0.500),
    ("p0100", +1.000),
    ("p0150", +1.500),
    ("p0200", +2.000),
)
S235_DZ_GRID_MAP: dict[str, float] = dict(S235_DZ_GRID)

# Exp 2A 19-point COOL dz_cool scan grid
S235_EXP2A_DZ_COOL_GRID: tuple[tuple[str, float], ...] = (
    ("m1150", -11.500),
    ("m1000", -10.000),
    ("m0650", -6.500),
    ("m0500", -5.000),
    ("m0300", -3.000),
    ("m0200", -2.000),
    ("m0150", -1.500),
    ("m0100", -1.000),
    ("m0050", -0.500),
    ("0000", 0.000),
    ("p0050", +0.500),
    ("p0100", +1.000),
    ("p0150", +1.500),
    ("p0200", +2.000),
    ("p0300", +3.000),
    ("p0500", +5.000),
    ("p0650", +6.500),
    ("p1000", +10.000),
    ("p1150", +11.500),
)
S235_EXP2A_DZ_COOL_GRID_MM: tuple[float, ...] = tuple(v for _, v in S235_EXP2A_DZ_COOL_GRID)
S235_MC_INJ_DZ_GRID_MM: tuple[float, ...] = (
    -27.0, -2.0, -1.5, -1.0, -0.5, 0.0, +0.5, +1.0, +1.5, +2.0
)

# Nominal GeoModel table IDs & coordinates (verified on CVMFS DBRelease/current/geomDB/geomDB_sqlite)
SCT_TOPLEVEL_SCT_ID = 8
SCT_TOPLEVEL_INTERFACE_ID = 9
EMULSION_TOPLEVEL_FN03_ID = 2
EMULSION_TOPLEVEL_FN04_ID = 3
CALONU_TOPLEVEL_ID = 0
VETONU_TOPLEVEL_ID = 0

NOMINAL_SCT_POSZ_MM = 1237.40
NOMINAL_INTERFACE_POSZ_MM = -3097.55
NOMINAL_Z_IFT_MM = NOMINAL_SCT_POSZ_MM + NOMINAL_INTERFACE_POSZ_MM  # -1860.150 mm
NOMINAL_EMUL_FN03_POSZ_MM = -2510.27
NOMINAL_EMUL_FN04_POSZ_MM = -2505.68
NOMINAL_CALONU_POSZ_MM = -2505.68
NOMINAL_VETONU_POSZ_MM = -3112.00

# Sub-volume envelope constants (audit_s235_emulsion_g4.md §1.3)
TRENCH_WALL_Z_MAX_MM = -3162.7618
VETONU_HALF_DZ_MM = 20.5050           # outer box thickness 41.010 mm
EMUL_HALF_DZ_MM = 580.0000            # outer box thickness 1160.000 mm (same for CaloNu00.gdml)
IFT_OUTER_HALF_DZ_MM = 47.4050        # outer box thickness 94.810 mm (-1907.555 to -1812.745)
IFT_WRAPPINGA_REL_ZMIN_MM = -47.4000  # -1907.550 - (-1860.150)
IFT_FRAME0_REL_ZMIN_MM = -47.0000     # -1907.150 - (-1860.150)
IFT_HYBRID0_REL_ZMIN_MM = -39.4080    # -1899.558 - (-1860.150)
IFT_SI0_REL_ZMIN_MM = -38.0425        # -1898.1925 - (-1860.150)
VETO_ST_A_Z_MIN_MM = -1800.9050

# Exact Pillar 3 G4-1..G4-6 (+ G4-6b) GeoModel DB specifications (audit_s235_emulsion_g4.md §1.5, §3.1)
@dataclass(frozen=True)
class G4GeomDBSpec:
    name: str
    filename: str
    description: str
    dz_geo_mm: float
    sct_interface_posz: float
    emul_fn04_posz: float
    emul_fn03_posz: float
    calonu_posz: float
    vetonu_posz: float
    expected_overlap_free_fn04: bool


S235_G4_GEOMDB_SPECS: tuple[G4GeomDBSpec, ...] = (
    G4GeomDBSpec(
        name="G4_1_nom",
        filename="geomDB_G4_1_nom.sqlite",
        description="Nominal untouched CVMFS DBRelease/current baseline (dz_geo = 0.000 mm)",
        dz_geo_mm=0.000,
        sct_interface_posz=-3097.550,
        emul_fn04_posz=-2505.680,
        emul_fn03_posz=-2510.270,
        calonu_posz=-2505.680,
        vetonu_posz=-3112.000,
        expected_overlap_free_fn04=True,
    ),
    G4GeomDBSpec(
        name="G4_2_unmit_m27",
        filename="geomDB_G4_2_unmit_m27.sqlite",
        description="Unmitigated IFT-only dz_geo=-27.000 mm (covers G4-2 FASERNU-04 & G4-3 FASERNU-CALONU)",
        dz_geo_mm=-27.000,
        sct_interface_posz=-3124.550,
        emul_fn04_posz=-2505.680,
        emul_fn03_posz=-2510.270,
        calonu_posz=-2505.680,
        vetonu_posz=-3112.000,
        expected_overlap_free_fn04=False,
    ),
    G4GeomDBSpec(
        name="G4_3b_emulonly_m10",
        filename="geomDB_G4_3b_emulonly_m10.sqlite",
        description="Broken single-move control: IFT -27, Emulsion -10, VetoNu untouched (BoxFront<->VetoNu overlap!)",
        dz_geo_mm=-27.000,
        sct_interface_posz=-3124.550,
        emul_fn04_posz=-2515.680,
        emul_fn03_posz=-2520.270,
        calonu_posz=-2515.680,
        vetonu_posz=-3112.000,
        expected_overlap_free_fn04=False,
    ),
    G4GeomDBSpec(
        name="G4_4_coshift_m27",
        filename="geomDB_G4_4_coshift_m27.sqlite",
        description="Option B full co-shift -27.000 mm (Nov22Survey pattern; 0 overlaps for G4-4/4b/5!)",
        dz_geo_mm=-27.000,
        sct_interface_posz=-3124.550,
        emul_fn04_posz=-2532.680,
        emul_fn03_posz=-2537.270,
        calonu_posz=-2532.680,
        vetonu_posz=-3139.000,
        expected_overlap_free_fn04=True,
    ),
    G4GeomDBSpec(
        name="G4_6_minimal_coshift",
        filename="geomDB_G4_6_minimal_coshift.sqlite",
        description="Option A minimal co-shift: IFT -27, Emul/CaloNu -10, VetoNu -5 (0 overlaps!)",
        dz_geo_mm=-27.000,
        sct_interface_posz=-3124.550,
        emul_fn04_posz=-2515.680,
        emul_fn03_posz=-2520.270,
        calonu_posz=-2515.680,
        vetonu_posz=-3117.000,
        expected_overlap_free_fn04=True,
    ),
    G4GeomDBSpec(
        name="G4_6b_31984fix",
        filename="geomDB_G4_6b_31984fix.sqlite",
        description="Option A + 31984eee -4.59 mm m_zShift bug fix: IFT -27, Emul/CaloNu -14.59, VetoNu -10 (0 overlaps!)",
        dz_geo_mm=-27.000,
        sct_interface_posz=-3124.550,
        emul_fn04_posz=-2520.270,
        emul_fn03_posz=-2520.270,
        calonu_posz=-2520.270,
        vetonu_posz=-3122.000,
        expected_overlap_free_fn04=True,
    ),
)

# Material map constants (exact match to Stage 234 verified FASERNU-04/05 Mode-1)
NOMINAL_Z_ELEM0_IFT_MM: tuple[float, float, float] = (-1889.22, -1857.72, -1826.22)
NOMINAL_ACTS_ST0_APP1_BEAM_MM: tuple[float, float, float] = (
    -1885.1075,
    -1853.6075,
    -1822.1075,
)
ACTS_BEAM_COORD_TOL_MM = 15.0
FASERNU05_WOLFRAM_Z_MM = -1744.65
FASERNU05_WOLFRAM_HALF_XY_MM = 150.0
FASERNU05_WOLFRAM_THICKNESS_MM = 3.0
FASERNU05_WOLFRAM_MATERIAL: tuple[float, float, float, float, float] = (
    3.504,
    99.46,
    183.85,
    74.0,
    19.3 / (183.85 * 1000.0),
)
FASERNU05_GRAPHITE_Z_MM = -1693.15
FASERNU05_GRAPHITE_HALF_XY_MM = 150.0
FASERNU05_GRAPHITE_THICKNESS_MM = 100.0
FASERNU05_GRAPHITE_MATERIAL: tuple[float, float, float, float, float] = (
    237.22222222222223,
    476.6666666666667,
    12.011,
    6.0,
    1.80 / (12.011 * 1000.0),
)
ROTATED_ROWMAJOR_MATRIX: tuple[float, ...] = (
    0.0, 0.0, 1.0,
    0.0, 1.0, 0.0,
    -1.0, 0.0, 0.0,
)

# COOL DB constants
COOL_FOLDER = "/Tracker/Align"
COOL_DB_DATA = "CONDBR3"
COOL_DB_MC = "OFLP200"
MC_IOV_RUN_START = 0
MC_IOV_RUN_END = 2147483647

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

DOF_NAMES: tuple[str, ...] = ("tx", "ty", "tz", "rx", "ry", "rz")
DOF_5_IDX: tuple[int, ...] = (0, 1, 3, 4, 5)
EB_MOD_SIGMA_U_MM = 0.050        # 50 um Empirical-Bayes prior on 24-module du
EB_MOD_SIGMA_GAMMA_RAD = 0.0020  # 2 mrad Empirical-Bayes prior on 24-module dgamma


@dataclass(frozen=True)
class EraSpec:
    key: str
    year: str
    run_start: int
    run_end: int
    base_st123_pool: str
    base_ift_pool: str
    x_over_x0: float
    strip_base_ift_tilt: bool = True


ERA_SPECS_7: tuple[EraSpec, ...] = (
    EraSpec("2022", "2022", 1, 10000, "FASER-04_2022_Align.pool.root", "FASER-04_2022_Align.pool.root", 17.8196, True),
    EraSpec("2023", "2023", 10000, 13000, "FASER-06_2023_Align.pool.root", "FASER-06_2023_Align.pool.root", 17.8196, True),
    EraSpec("24pre", "2024", 13000, 15821, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", 17.8196, True),
    EraSpec("24CN", "2024", 15821, 16925, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", 17.8196, True),
    EraSpec("24post", "2024", 16925, 18500, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", 17.8196, True),
    EraSpec("2025", "2025", 18500, 21500, "FASER-06_2025_Align.pool.root", "FASER-06_2024_Align.pool.root", 1.2777, True),
    EraSpec("2026", "2026", 21500, 9999999, "FASER-06_2025_Align.pool.root", "FASER-06_2024_Align.pool.root", 1.2777, True),
)
ERA_SPEC_MAP: dict[str, EraSpec] = {s.key: s for s in ERA_SPECS_7}
ERA_KEY_ALIAS: dict[str, str] = {"2024": "24CN"}

def _resolve_era_key(ekey: str) -> str:
    return ERA_KEY_ALIAS.get(str(ekey), str(ekey))

YEAR_TO_ERAS: dict[str, tuple[str, ...]] = {
    "2022": ("2022",),
    "2023": ("2023",),
    "2024": ("24pre", "24CN", "24post"),
    "2025": ("2025",),
    "2026": ("2026",),
}
YEAR_TO_CANARY_RUN: dict[str, int] = {
    "2022": 8294,
    "2023": 11705,
    "2024": 16661,
    "2025": 19650,
    "2026": 22500,
}


# ---------------------------------------------------------------------------
# 2. Atomic I/O, JSON Sanitization, Blinding & Env C Isolation Helpers
# ---------------------------------------------------------------------------

def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and reject/sanitize non-finite values cleanly."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.s235.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_json_atomic(path: Path, obj: Any, *, indent: int = 2) -> None:
    payload = json.dumps(sanitize_json(obj), indent=indent, allow_nan=False) + "\n"
    write_text_atomic(path, payload)


def copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.s235.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fin:
        for chunk in iter(lambda: fin.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_zero_sr_blinding_v32(
    run_arr: np.ndarray,
    stream_tag_arr: np.ndarray,
    *,
    is_mc: bool = False,
    forbid_era_a_sr: bool = True,
    context: str = "",
) -> dict[str, int]:
    """Fail-closed NoRedQBlindingGuard-v3.2 check (0 25-26 SR, and 0 Era-A SR in alignment)."""
    if is_mc:
        return {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "era_a_sr_rows": 0}
    run_i = np.asarray(run_arr, dtype=np.int64)
    st_i = np.asarray(stream_tag_arr, dtype=np.int64)
    sr_2526 = int(np.count_nonzero((run_i > UNBLINDED_MAX_RUN) & (st_i == 1)))
    if sr_2526 > 0:
        raise RuntimeError(
            f"BLINDING VIOLATION [{BLINDING_GUARD_VERSION}] in {context}: "
            f"{sr_2526} 2025-2026 SR rows (run > {UNBLINDED_MAX_RUN} & stream_tag == 1)!"
        )
    disallowed_2526 = int(np.count_nonzero((run_i > UNBLINDED_MAX_RUN) & (~np.isin(st_i, (2, 3)))))
    if disallowed_2526 > 0:
        raise RuntimeError(
            f"BLINDING VIOLATION [{BLINDING_GUARD_VERSION}] in {context}: "
            f"{disallowed_2526} 2025-2026 real-data rows outside strict stream_tag in {{2, 3}} allowlist!"
        )
    sr_era_a = int(np.count_nonzero((run_i <= UNBLINDED_MAX_RUN) & (st_i == 1)))
    if forbid_era_a_sr and sr_era_a > 0:
        raise RuntimeError(
            f"CALIBRATION SR VIOLATION [{BLINDING_GUARD_VERSION}] in {context}: "
            f"{sr_era_a} Era-A SR rows (stream_tag == 1) forbidden in alignment calibration!"
        )
    return {
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "era_a_sr_rows": sr_era_a,
    }


def assert_clean_env_c_92edaf0d() -> None:
    """Fail-closed guard: require stock Athena 24.0.41 + 92edaf0d, zero LCG/legacy overlays."""
    banned = (
        "LCG_109",
        "LCG_108",
        "build_s232_athena",
        "build_s233_athena",
        "build_s234_athena",
        "geoRotation_calypso_latest",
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


def _run_in_clean_env_c_92edaf0d_subprocess(
    python_cmd: Sequence[str],
    *,
    cwd: Path,
    asetup_faser: Path,
    calypso_92edaf0d_install: Path,
    log_path: Path | None = None,
) -> None:
    """Launch a command in pristine `env -i` stock `92edaf0d` Env C (ZERO legacy overlays)."""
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
    coral_xml_dir = str((calypso_92edaf0d_install / "XML" / "FaserAuthentication").resolve())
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
        export BLIS_NUM_THREADS=1
        export PYTHONDONTWRITEBYTECODE=1
        export ATLAS_LOCAL_ROOT_BASE="/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase"
        ENV_RC=0
        set +eu
        source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" -q || ENV_RC=$?
        if [[ $ENV_RC -eq 0 && -z "${{AtlasSetup:-}}" ]]; then ENV_RC=91; fi
        [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input={shlex.quote(str(asetup_faser))} Athena,24.0.41 || ENV_RC=$?; }}
        [[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(calypso_92edaf0d_install / "setup.sh"))} || ENV_RC=$?; }}
        set -eu
        if [[ $ENV_RC -ne 0 ]]; then
            echo "[s235_env_c] FATAL: stock 92edaf0d Env C setup failed (rc=$ENV_RC)" >&2
            exit $ENV_RC
        fi
        export CORAL_DBLOOKUP_PATH={shlex.quote(coral_xml_dir)}:${{CORAL_DBLOOKUP_PATH:-}}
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
            tail = "\n--- LOG TAIL ---\n" + "\n".join(lines[-50:])
        raise RuntimeError(f"Stock 92edaf0d Env C command failed (rc={proc.returncode}): {cmd_str}{tail}")


def _stage_geomdb_in_cwd(work_dir: Path, geomdb_path: Path | None, dz_geo_mm: float) -> Path | None:
    """
    Per-job GeoModel SQLite isolation:
      - When `abs(dz_geo_mm) > 1e-6`: stages `work_dir/data/geomDB/geomDB_sqlite`.
      - When `abs(dz_geo_mm) <= 1e-6`: guarantees `work_dir/data/geomDB/geomDB_sqlite`
        DOES NOT EXIST so CORAL falls through to CVMFS!
    """
    dst = work_dir / "data" / "geomDB" / "geomDB_sqlite"
    if abs(float(dz_geo_mm)) <= 1.0e-6:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if dst.exists() or dst.is_symlink():
            raise RuntimeError(f"FAIL-CLOSED GEOMDB GUARD: {dst} still exists for dz_geo=0.0!")
        return None
    if geomdb_path is None or not Path(geomdb_path).is_file():
        raise FileNotFoundError(
            f"Shifted geomDB_sqlite required for dz_geo={dz_geo_mm:.3f} mm, missing: {geomdb_path}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(Path(geomdb_path), dst)
    return dst


# ---------------------------------------------------------------------------
# 3. Exact SE(3) Algebra & `z_elem0` Pivot Re-Conjugation Primitives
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


def translate_z(dz_mm: float) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[2, 3] = float(dz_mm)
    return M


def se3_from_params(tx: float, ty: float, tz: float, rx: float, ry: float, rz: float) -> np.ndarray:
    """Exact TrackerAlignDBTool.cxx convention: T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx)."""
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
    Minv = np.eye(4, dtype=np.float64)
    Rt = M[:3, :3].T
    Minv[:3, :3] = Rt
    Minv[:3, 3] = -(Rt @ M[:3, 3])
    return Minv


def conjugate_z(A_local: np.ndarray, z_pivot: float) -> np.ndarray:
    """Exact TrackerAlignDBTool.cxx pivot conjugation: T(0,0,z) @ A @ T(0,0,-z)."""
    return translate_z(z_pivot) @ A_local @ translate_z(-z_pivot)


def unconjugate_z(G_global: np.ndarray, z_pivot: float) -> np.ndarray:
    return conjugate_z(G_global, -float(z_pivot))


def se3_from_pool_row12(row12: Sequence[float]) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.asarray(row12, dtype=np.float64).reshape(3, 4)
    return M


def apply_se3_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:3, :3].T + M[:3, 3][None, :]


def reconjugate_plane_wafer_equiv(
    G_plane: np.ndarray,
    dz_geo_new_mm: float,
    dz_geo_old_mm: float = 0.0,
) -> np.ndarray:
    """
    Formula A — Exact Wafer-Invariant Re-Conjugation (arch_plan_stage235.md §3.1.B):
      G_plane' = G_plane @ T(0, 0, dz_geo_old - dz_geo_new)
    Satisfies `G_plane' @ T_def(dz_geo_new) == G_plane @ T_def(dz_geo_old)` to `< 1e-12 mm`.
    """
    return np.asarray(G_plane, dtype=np.float64) @ translate_z(float(dz_geo_old_mm) - float(dz_geo_new_mm))


def reconjugate_plane_pure_dz_shift(
    G_plane: np.ndarray,
    dz_tot_delta_mm: float,
    dz_geo_old_mm: float = 0.0,
    dz_geo_new_mm: float | None = None,
) -> np.ndarray:
    """
    Formula B — Pure Longitudinal Shift Preserving Identical Transverse `(x, y)` & Orientation:
      G_plane' = T(0, 0, dz_tot_delta) @ G_plane @ T(0, 0, dz_geo_old - dz_geo_new)
    When `dz_geo_new_mm is None`, defaults to `dz_geo_old_mm + dz_tot_delta_mm` (pure GeoModel shift).
    Satisfies `G_plane' @ T_def(dz_geo_new) == T(0, 0, dz_tot_delta) @ G_plane @ T_def(dz_geo_old)`.
    """
    dz_new = float(dz_geo_old_mm) + float(dz_tot_delta_mm) if dz_geo_new_mm is None else float(dz_geo_new_mm)
    return (
        translate_z(float(dz_tot_delta_mm))
        @ np.asarray(G_plane, dtype=np.float64)
        @ translate_z(float(dz_geo_old_mm) - dz_new)
    )


def compose_rigid_se3_update(
    G_old_by_ly: Mapping[int, np.ndarray],
    delta_alpha_6: Sequence[float],
    z_pivot_mm: float,
) -> dict[int, np.ndarray]:
    """
    Compose an exact station-rigid SE(3) update `delta_alpha_6 = [tx, ty, tz, rx, ry, rz]`
    (mm, rad) pivoted at `(0, 0, z_pivot_mm)` onto existing plane transforms:
      G_new[ly] = Delta_T(z_pivot_mm) @ G_old[ly].
    """
    da = [float(v) for v in delta_alpha_6]
    if len(da) != 6:
        raise ValueError(f"delta_alpha_6 must have length 6, got {len(da)}")
    Delta_T = conjugate_z(se3_from_params(*da), float(z_pivot_mm))
    return {int(ly): Delta_T @ np.asarray(G_old, dtype=np.float64) for ly, G_old in G_old_by_ly.items()}


def strip_ift_tilt_to_s1_at_z(
    G_plane: np.ndarray,
    z_elem0: float,
    target_rx_rad: float,
    target_ry_rad: float,
    *,
    zero_tz: bool = False,
) -> np.ndarray:
    A_loc = unconjugate_z(G_plane, z_elem0)
    tx, ty, tz, _rx, _ry, rz = params_from_se3(A_loc)
    tz_use = 0.0 if zero_tz else tz
    return conjugate_z(
        se3_from_params(tx, ty, tz_use, float(target_rx_rad), float(target_ry_rad), rz),
        z_elem0,
    )


def compose_additive_plane_delta(
    G_base: np.ndarray,
    alpha_cr: Sequence[float],
    z_elem0: float,
) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# 4. Station-Rigid `±31.5 mm` Woodbury MCS Fisher Solver & 24-Module EB IRLS
# ---------------------------------------------------------------------------

def _iqr68(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 4:
        return float("nan")
    q16, q84 = np.percentile(a, [15.865525, 84.134475])
    return 0.5 * float(q84 - q16)


def analyze_fisher_6x6(cov_6x6_mm_rad: np.ndarray, label: str = "") -> dict[str, Any]:
    """
    Exact 6x6 Fisher / VIF / Eigenmode / 5-DOF vs 6-DOF analyzer for
    `alpha = [tx(mm), ty(mm), tz(mm), rx(rad), ry(rad), rz(rad)]`.
    """
    C = 0.5 * (np.asarray(cov_6x6_mm_rad, dtype=np.float64) + np.asarray(cov_6x6_mm_rad, dtype=np.float64).T)
    H = np.linalg.inv(C)
    H = 0.5 * (H + H.T)

    # Physical scaling [mm, mm, mm, mrad, mrad, mrad]
    S = np.diag([1.0, 1.0, 1.0, 1.0e3, 1.0e3, 1.0e3])
    Sinv = np.diag([1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3])
    C_phys = 0.5 * (S @ C @ S + (S @ C @ S).T)
    H_phys = 0.5 * (Sinv @ H @ Sinv + (Sinv @ H @ Sinv).T)

    sig_phys = np.sqrt(np.maximum(np.diag(C_phys), 1.0e-30))
    R = C_phys / np.outer(sig_phys, sig_phys)
    R = 0.5 * (R + R.T)
    vif_6dof = np.diag(np.linalg.inv(R))

    H_55_phys = H_phys[np.ix_(DOF_5_IDX, DOF_5_IDX)]
    C_55_phys = 0.5 * (np.linalg.inv(H_55_phys) + np.linalg.inv(H_55_phys).T)
    sig_5dof_phys = np.sqrt(np.maximum(np.diag(C_55_phys), 1.0e-30))
    R_55 = C_55_phys / np.outer(sig_5dof_phys, sig_5dof_phys)
    R_55 = 0.5 * (R_55 + R_55.T)
    vif_5dof = np.diag(np.linalg.inv(R_55))

    infl_ratio = sig_phys[list(DOF_5_IDX)] / sig_5dof_phys
    slope_from_C = C_phys[list(DOF_5_IDX), 2] / C_phys[2, 2]

    eval_H_phys, evec_H_phys = np.linalg.eigh(H_phys)
    eval_H5_phys = np.linalg.eigvalsh(H_55_phys)
    eval_R = np.linalg.eigvalsh(R)
    eval_R5 = np.linalg.eigvalsh(R_55)

    # Raw [mm, rad] covariance eigenmodes e_m = sqrt(lambda_m) * v_m (sorted largest -> smallest variance)
    eval_C, evec_C = np.linalg.eigh(C)
    order_desc = np.argsort(eval_C)[::-1]
    eval_C_desc = np.maximum(eval_C[order_desc], 0.0)
    evec_C_desc = evec_C[:, order_desc]
    eigenmodes_6x6 = [
        [float(x) for x in (math.sqrt(float(eval_C_desc[m])) * evec_C_desc[:, m])]
        for m in range(6)
    ]

    return {
        "label": label,
        "sigma_6dof_phys": {n: float(v) for n, v in zip(DOF_NAMES, sig_phys)},
        "sigma_5dof_phys": {DOF_NAMES[i]: float(v) for i, v in zip(DOF_5_IDX, sig_5dof_phys)},
        "sigma_inflation_6vs5": {DOF_NAMES[i]: float(v) for i, v in zip(DOF_5_IDX, infl_ratio)},
        "corr_6x6": [[float(x) for x in row] for row in R],
        "corr_with_dz": {n: float(R[i, 2]) for i, n in enumerate(DOF_NAMES)},
        "vif_6dof": {n: float(v) for n, v in zip(DOF_NAMES, vif_6dof)},
        "vif_5dof": {DOF_NAMES[i]: float(v) for i, v in zip(DOF_5_IDX, vif_5dof)},
        "shift_per_plus1mm_dz": {
            "tx_um_per_mm": float(slope_from_C[0] * 1.0e3),
            "ty_um_per_mm": float(slope_from_C[1] * 1.0e3),
            "rx_mrad_per_mm": float(slope_from_C[2]),
            "ry_mrad_per_mm": float(slope_from_C[3]),
            "rz_mrad_per_mm": float(slope_from_C[4]),
        },
        "cond_H_phys": float(eval_H_phys[-1] / max(eval_H_phys[0], 1.0e-30)),
        "cond_H5_phys": float(eval_H5_phys[-1] / max(eval_H5_phys[0], 1.0e-30)),
        "cond_R": float(eval_R[-1] / max(eval_R[0], 1.0e-30)),
        "cond_R5": float(eval_R5[-1] / max(eval_R5[0], 1.0e-30)),
        "eigvals_H_phys": [float(v) for v in eval_H_phys],
        "eigvals_R": [float(v) for v in eval_R],
        "weakest_eigvec_H_phys": {n: float(v) for n, v in zip(DOF_NAMES, evec_H_phys[:, 0])},
        "eigenvalues_cov_desc": [float(v) for v in eval_C_desc],
        "eigenmodes_6x6": eigenmodes_6x6,
    }


def _build_rank2_woodbury_precision(
    ux: np.ndarray,
    uy: np.ndarray,
    valid: np.ndarray,
    p_gev: np.ndarray,
    *,
    x_over_x0: float,
    l_rad_mm: float,
    sigma_cl_mm: float = 0.025,
    sigma_3st_mm: float = 0.060,
    use_woodbury: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build exact rank-2 Woodbury MCS inverse operators for per-track 6-plane covariance:
      C_e = sigma_cl^2 * I_m + sigma_eff^2(p_e) * (U_e U_e^T),
      W_e = (1/s2) * [I - U_e ((s2/sigma_eff^2) I_2 + U_e^T U_e)^{-1} U_e^T].
    Returns `(U [N,6,2], M2inv [N,2,2], s2)`.
    """
    mask_f = np.asarray(valid, dtype=np.float64)
    s2 = float(sigma_cl_mm) ** 2
    U = np.stack([ux * mask_f, uy * mask_f], axis=2)  # (N, 6, 2)
    n = ux.shape[0]
    if not use_woodbury:
        return U, np.zeros((n, 2, 2), dtype=np.float64), s2

    p_clip = np.maximum(np.asarray(p_gev, dtype=np.float64), 2.0)
    x0 = max(float(x_over_x0), 1.0e-6)
    theta0 = (0.0136 / p_clip) * math.sqrt(x0) * (1.0 + 0.038 * math.log(x0))
    sig_mcs = abs(float(l_rad_mm)) * theta0
    sig_eff2 = sig_mcs * sig_mcs + float(sigma_3st_mm) ** 2

    UtU = np.einsum("nka,nkb->nab", U, U)
    M2 = UtU + (s2 / sig_eff2)[:, None, None] * np.eye(2, dtype=np.float64)[None, :, :]
    det = np.maximum(M2[:, 0, 0] * M2[:, 1, 1] - M2[:, 0, 1] * M2[:, 1, 0], 1.0e-30)
    M2inv = np.empty_like(M2)
    M2inv[:, 0, 0] = M2[:, 1, 1] / det
    M2inv[:, 1, 1] = M2[:, 0, 0] / det
    M2inv[:, 0, 1] = -M2[:, 0, 1] / det
    M2inv[:, 1, 0] = -M2[:, 1, 0] / det
    return U, M2inv, s2


def solve_station_rigid_woodbury(
    ux: np.ndarray,
    uy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    x_hit: np.ndarray,
    y_hit: np.ndarray,
    z_hit: np.ndarray,
    du_mm: np.ndarray,
    valid: np.ndarray,
    p_gev: np.ndarray,
    *,
    z_pivot_mm: float,
    x_over_x0: float = 17.8196,
    mode: str = "fixed5_rigid",
    dz_side_mm: np.ndarray | None = None,
    fixed_dz_mm: float = 0.0,
    dqop_dty4: float | None = None,
    kappa_fd: float | None = None,
    sigma_cl_mm: float = 0.025,
    sigma_3st_mm: float = 0.060,
    z_rad_center_mm: float = -1694.65,
    n_huber_iter: int = 5,
    huber_c: float = 1.345,
    prior_rxry_sigma_mrad: float | None = None,
    use_woodbury: bool = True,
) -> dict[str, Any]:
    """
    Exact Station-Rigid (`±31.5 mm` pivot) or Legacy Plane-Local (`±0.4425 mm`)
    6-plane Woodbury-MCS Huber-IRLS alignment solver (arch_plan_stage235.md §3.1.A).

    Residual convention (verified against S234GeoModelStudyAlg.cxx:2133 & S232PbDafCore.h:538):
      r_0 = du_mm = u_meas - u_pred
      r(delta_alpha) = r_0 + J @ delta_alpha
      J_k = [u_x, u_y, -u_t, -u_t*y - u_y*dz_lever, +u_t*x + u_x*dz_lever, -u_x*y + u_y*x]
      with dz_lever = (z_hit - z_pivot_mm) for rigid modes, or dz_side_mm for legacy_local_rx.

    Supported `mode` values:
      - `"fixed5_rigid"`    : Station-rigid 5-DOF (`tx,ty,rx,ry,rz`), `delta_tz = fixed_dz_mm` (default 0.0).
      - `"free6_rigid_raw"` : Station-rigid 6-DOF track-residual fit (`tx,ty,tz,rx,ry,rz` free).
      - `"free6_rigid_dqop"`: Station-rigid 5-DOF + curvature-anchored `delta_tz = -dqop_dty4 / kappa_fd`
                              (or `fixed_dz_mm` if `dqop_dty4` is None).
      - `"legacy_local_rx"` : Plane-local `dz_side` (`±0.4425 mm`) 5-DOF fit (reproduces weak mode).
    """
    valid_modes = ("fixed5_rigid", "free6_rigid_raw", "free6_rigid_dqop", "legacy_local_rx")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {valid_modes}")

    ux_a = np.asarray(ux, dtype=np.float64)
    uy_a = np.asarray(uy, dtype=np.float64)
    tx_a = np.asarray(tx, dtype=np.float64)
    ty_a = np.asarray(ty, dtype=np.float64)
    xh_a = np.asarray(x_hit, dtype=np.float64)
    yh_a = np.asarray(y_hit, dtype=np.float64)
    zh_a = np.asarray(z_hit, dtype=np.float64)
    du_a = np.asarray(du_mm, dtype=np.float64)
    val_a = np.asarray(valid, dtype=bool)
    p_a = np.asarray(p_gev, dtype=np.float64)

    n = int(ux_a.shape[0])
    if n < 30:
        raise RuntimeError(f"Insufficient tracks for alignment fit (mode={mode}): n={n} < 30")

    if mode == "legacy_local_rx":
        if dz_side_mm is None:
            raise ValueError("mode='legacy_local_rx' requires dz_side_mm (plane-local +-0.4425 mm)")
        dz_lever = np.asarray(dz_side_mm, dtype=np.float64)
    else:
        dz_lever = zh_a - float(z_pivot_mm)

    mask_f = val_a.astype(np.float64)
    ut = ux_a * tx_a[:, None] + uy_a * ty_a[:, None]

    J6 = np.zeros((n, 6, 6), dtype=np.float64)
    J6[:, :, 0] = ux_a
    J6[:, :, 1] = uy_a
    J6[:, :, 2] = -ut
    J6[:, :, 3] = -ut * yh_a - uy_a * dz_lever
    J6[:, :, 4] = +ut * xh_a + ux_a * dz_lever
    J6[:, :, 5] = -ux_a * yh_a + uy_a * xh_a
    J6 *= mask_f[:, :, None]

    r0 = np.where(val_a, du_a, 0.0)
    l_rad_mm = abs(float(z_pivot_mm) - float(z_rad_center_mm))
    U, M2inv, s2 = _build_rank2_woodbury_precision(
        ux_a, uy_a, val_a, p_a,
        x_over_x0=x_over_x0,
        l_rad_mm=l_rad_mm,
        sigma_cl_mm=sigma_cl_mm,
        sigma_3st_mm=sigma_3st_mm,
        use_woodbury=use_woodbury,
    )

    # Determine fixed tz update for fixed5 / dqop / legacy modes
    dz_fixed = float(fixed_dz_mm)
    if mode == "free6_rigid_dqop" and dqop_dty4 is not None:
        if kappa_fd is None or abs(float(kappa_fd)) < 1.0e-12:
            raise ValueError("free6_rigid_dqop with dqop_dty4 requires non-zero kappa_fd")
        dz_fixed = -float(dqop_dty4) / float(kappa_fd)

    # Optional weak-mode prior on (rx, ry) (used ONLY when explicitly requested, e.g., legacy_local_rx)
    P6 = np.zeros((6, 6), dtype=np.float64)
    if prior_rxry_sigma_mrad is not None and float(prior_rxry_sigma_mrad) > 0.0:
        sig_rad = 1.0e-3 * float(prior_rxry_sigma_mrad)
        P6[3, 3] = 1.0 / (sig_rad * sig_rad)
        P6[4, 4] = 1.0 / (sig_rad * sig_rad)

    n_pl = np.maximum(np.sum(mask_f, axis=1), 1.0)
    beta = np.zeros(6, dtype=np.float64)
    if mode != "free6_rigid_raw":
        beta[2] = dz_fixed

    H6_final = np.eye(6, dtype=np.float64)
    psi = np.ones(n, dtype=np.float64)

    def _apply_W(vec_nk: np.ndarray) -> np.ndarray:
        if not use_woodbury:
            return vec_nk / s2
        Utr = np.einsum("nka,nk->na", U, vec_nk)
        MUtr = np.einsum("nab,nb->na", M2inv, Utr)
        return (vec_nk - np.einsum("nka,na->nk", U, MUtr)) / s2

    UtJ6 = np.einsum("nka,nkp->nap", U, J6)

    for _ in range(max(1, int(n_huber_iter))):
        r = r0 + np.einsum("nkp,p->nk", J6, beta)
        Wr = _apply_W(r)
        q_e = np.maximum(np.sum(r * Wr, axis=1), 0.0)
        u_e = np.sqrt(q_e / n_pl)
        psi = np.where(u_e <= huber_c, 1.0, huber_c / np.maximum(u_e, 1.0e-12))

        JtJ = np.einsum("n,nkp,nkq->pq", psi, J6, J6)
        if use_woodbury:
            t2 = np.einsum("n,nap,nab,nbq->pq", psi, UtJ6, M2inv, UtJ6)
            H6 = (JtJ - t2) / s2 + P6
        else:
            H6 = JtJ / s2 + P6
        H6 = 0.5 * (H6 + H6.T)
        g6 = np.einsum("n,nkp,nk->p", psi, J6, Wr) + P6 @ beta

        if mode == "free6_rigid_raw":
            try:
                step6 = -np.linalg.solve(H6, g6)
            except np.linalg.LinAlgError:
                ridge = max(1.0e-12, 1.0e-9 * float(np.max(np.abs(np.diag(H6)))))
                step6 = -np.linalg.solve(H6 + ridge * np.eye(6), g6)
            beta = beta + step6
        else:
            H55 = H6[np.ix_(DOF_5_IDX, DOF_5_IDX)]
            g5 = g6[list(DOF_5_IDX)]
            try:
                step5 = -np.linalg.solve(H55, g5)
            except np.linalg.LinAlgError:
                ridge = max(1.0e-12, 1.0e-9 * float(np.max(np.abs(np.diag(H55)))))
                step5 = -np.linalg.solve(H55 + ridge * np.eye(5), g5)
            step6 = np.zeros(6, dtype=np.float64)
            for idx_k, j_k in enumerate(DOF_5_IDX):
                step6[j_k] = step5[idx_k]
            beta = beta + step6
            beta[2] = dz_fixed

        H6_final = H6
        if float(np.max(np.abs(step6))) < 1.0e-10:
            break

    r_post = r0 + np.einsum("nkp,p->nk", J6, beta)
    Wr_post = _apply_W(r_post)
    q_post = np.maximum(np.sum(r_post * Wr_post, axis=1), 0.0)
    u_post = np.sqrt(q_post / n_pl)
    psi_post = np.where(u_post <= huber_c, 1.0, huber_c / np.maximum(u_post, 1.0e-12))
    n_par = 6 if mode == "free6_rigid_raw" else 5
    eff_dof = max(1.0, float(np.sum(psi_post * n_pl)) - float(n_par))
    chi2_red = float(np.sum(psi_post * q_post)) / eff_dof

    try:
        cov_raw = np.linalg.inv(H6_final)
    except np.linalg.LinAlgError:
        cov_raw = np.linalg.pinv(H6_final)
    cov_6x6 = 0.5 * (cov_raw + cov_raw.T) * max(1.0, chi2_red)
    sigma_6 = np.sqrt(np.maximum(np.diag(cov_6x6), 0.0))

    du_pre_trk = np.sum(r0, axis=1) / n_pl
    du_post_trk = np.sum(r_post * mask_f, axis=1) / n_pl
    iqr_pre_um = 1.0e3 * _iqr68(du_pre_trk)
    iqr_post_um = 1.0e3 * _iqr68(du_post_trk)

    atlas = analyze_fisher_6x6(cov_6x6, label=f"{mode}")
    return {
        "mode": mode,
        "n_tracks": n,
        "z_pivot_mm": float(z_pivot_mm),
        "x_over_x0": float(x_over_x0),
        "l_rad_mm": float(l_rad_mm),
        "delta_alpha_6": [float(v) for v in beta],
        "sigma_6": [float(v) for v in sigma_6],
        "cov_6x6": [[float(x) for x in row] for row in cov_6x6],
        "H_6x6": [[float(x) for x in row] for row in H6_final],
        "chi2_red": float(chi2_red),
        "iqr68_pre_um": float(iqr_pre_um),
        "iqr68_post_um": float(iqr_post_um),
        "cond_H_phys": atlas["cond_H_phys"],
        "cond_H5_phys": atlas["cond_H5_phys"],
        "cond_R": atlas["cond_R"],
        "vif_6dof": atlas["vif_6dof"],
        "vif_5dof": atlas["vif_5dof"],
        "corr_6x6": atlas["corr_6x6"],
        "eigenvalues_cov_desc": atlas["eigenvalues_cov_desc"],
        "eigenmodes_6x6": atlas["eigenmodes_6x6"],
        "fisher_analysis": atlas,
    }


def solve_24module_eb_irls(
    ux: np.ndarray,
    uy: np.ndarray,
    x_hit: np.ndarray,
    y_hit: np.ndarray,
    mod24: np.ndarray,
    mod_cx: np.ndarray,
    mod_cy: np.ndarray,
    du_mm: np.ndarray,
    valid: np.ndarray,
    p_gev: np.ndarray,
    *,
    x_over_x0: float = 17.8196,
    l_rad_mm: float = 192.5,
    sigma_0u_mm: float = EB_MOD_SIGMA_U_MM,
    sigma_0gamma_rad: float = EB_MOD_SIGMA_GAMMA_RAD,
    n_huber_iter: int = 4,
    huber_c: float = 1.345,
) -> dict[str, Any]:
    """
    24-module Empirical-Bayes local alignment (`48` params `(du_m, dgamma_m)` for `m = 0..23`)
    with heteroscedastic diagonal per-track MCS inverse-variance weights
    `w_diag = mask_f / (sigma_cl^2 + sigma_eff(p)^2)` (preserving full sensitivity to
    tower-coherent `(phi, eta)` shifts across L0/L1/L2 such as `2022` `Mod 0/8/16`, unlike
    rank-2 Woodbury common-mode projection!) plus exact 9 per-layer KKT Lagrange constraints
    (`sum du_m = 0`, `sum (c_{m,x}/62) du_m = 0`, `sum dgamma_m = 0`) so local constants
    NEVER alias into Station-0 global `(ty, rz)`!
    """
    n = int(ux.shape[0])
    if n < 100:
        return {
            "skipped": True,
            "reason": f"n={n} < 100",
            "mod_du_mm": {str(m): 0.0 for m in range(24)},
            "mod_dgamma_rad": {str(m): 0.0 for m in range(24)},
        }

    mask_f = np.asarray(valid, dtype=np.float64)
    r0 = np.where(valid, du_mm, 0.0)
    n_pl = np.maximum(np.sum(mask_f, axis=1), 1.0)

    # Heteroscedastic diagonal per-track MCS inverse-variance weights (N, 6)
    p_clip = np.maximum(np.asarray(p_gev, dtype=np.float64), 2.0)
    x0 = max(float(x_over_x0), 1.0e-6)
    theta0 = (0.0136 / p_clip) * math.sqrt(x0) * (1.0 + 0.038 * math.log(x0))
    sig_mcs = abs(float(l_rad_mm)) * theta0
    sig_eff2 = sig_mcs * sig_mcs + 0.060 ** 2
    s2 = 0.025 ** 2
    w_diag = mask_f / (s2 + sig_eff2[:, None])

    mod_cx_mean = np.zeros(24, dtype=np.float64)
    mod_pre_med_um = np.zeros(24, dtype=np.float64)
    mod_counts = np.zeros(24, dtype=np.int64)
    for m in range(24):
        mm = valid & (mod24 == m)
        cnt = int(np.count_nonzero(mm))
        mod_counts[m] = cnt
        if cnt > 0:
            mod_cx_mean[m] = float(np.mean(mod_cx[mm]))
            mod_pre_med_um[m] = float(np.median(du_mm[mm]) * 1.0e3)
        else:
            imod = m % 8
            mod_cx_mean[m] = -62.0 if imod >= 4 else +62.0

    C_con = np.zeros((9, 48), dtype=np.float64)
    for ly in range(3):
        for im in range(8):
            m = 8 * ly + im
            C_con[3 * ly + 0, 2 * m] = 1.0
            C_con[3 * ly + 1, 2 * m] = mod_cx_mean[m] / 62.0
            C_con[3 * ly + 2, 2 * m + 1] = 1.0

    eb_prec = np.empty(48, dtype=np.float64)
    eb_prec[0::2] = 1.0 / (sigma_0u_mm * sigma_0u_mm)
    eb_prec[1::2] = 1.0 / (sigma_0gamma_rad * sigma_0gamma_rad)

    arm_u = uy * mask_f
    arm_g = (uy * (x_hit - mod_cx) - ux * (y_hit - mod_cy)) * mask_f
    mod24_safe = np.clip(mod24, 0, 23)
    col_u = 2 * mod24_safe
    col_g = 2 * mod24_safe + 1

    beta = np.zeros(48, dtype=np.float64)
    for _ in range(int(n_huber_iter)):
        r = r0 + arm_u * beta[col_u] + arm_g * beta[col_g]
        Wr = w_diag * r
        q_e = np.maximum(np.sum(r * Wr, axis=1), 0.0)
        u_e = np.sqrt(q_e / n_pl)
        psi = np.where(u_e <= huber_c, 1.0, huber_c / np.maximum(u_e, 1.0e-12))

        H = np.diag(eb_prec)
        g = eb_prec * beta
        w_eff = psi[:, None] * w_diag
        wWr = w_eff * r

        for k in range(6):
            cu_k, cg_k = col_u[:, k], col_g[:, k]
            au_k, ag_k = arm_u[:, k], arm_g[:, k]
            wk = w_eff[:, k]
            np.add.at(g, cu_k, au_k * wWr[:, k])
            np.add.at(g, cg_k, ag_k * wWr[:, k])
            np.add.at(H, (cu_k, cu_k), wk * au_k * au_k)
            np.add.at(H, (cu_k, cg_k), wk * au_k * ag_k)
            np.add.at(H, (cg_k, cu_k), wk * ag_k * au_k)
            np.add.at(H, (cg_k, cg_k), wk * ag_k * ag_k)

        H = 0.5 * (H + H.T)
        KKT = np.zeros((57, 57), dtype=np.float64)
        KKT[:48, :48] = H
        KKT[:48, 48:] = C_con.T
        KKT[48:, :48] = C_con
        rhs = np.zeros(57, dtype=np.float64)
        rhs[:48] = -g
        rhs[48:] = -(C_con @ beta)
        step = np.linalg.solve(KKT, rhs)[:48]
        beta = beta + step
        if float(np.max(np.abs(step))) < 1.0e-9:
            break

    r_post = r0 + arm_u * beta[col_u] + arm_g * beta[col_g]
    mod_post_med_um = np.zeros(24, dtype=np.float64)
    for m in range(24):
        mm = valid & (mod24 == m)
        if np.any(mm):
            mod_post_med_um[m] = float(np.median(r_post[mm]) * 1.0e3)

    du_pre_trk = np.sum(r0, axis=1) / n_pl
    du_post_trk = np.sum(r_post * mask_f, axis=1) / n_pl
    active_m = mod_counts >= 20
    return {
        "skipped": False,
        "n_tracks": n,
        "weight_model": "diagonal_mcs_inverse_variance",
        "mod_du_mm": {str(m): float(beta[2 * m]) for m in range(24)},
        "mod_dgamma_rad": {str(m): float(beta[2 * m + 1]) for m in range(24)},
        "mod_counts": {str(m): int(mod_counts[m]) for m in range(24)},
        "mod_pre_med_um": {str(m): float(mod_pre_med_um[m]) for m in range(24)},
        "mod_post_med_um": {str(m): float(mod_post_med_um[m]) for m in range(24)},
        "pre_mod24_rms_um": float(np.sqrt(np.mean(mod_pre_med_um[active_m] ** 2))) if np.any(active_m) else 0.0,
        "post_mod24_rms_um": float(np.sqrt(np.mean(mod_post_med_um[active_m] ** 2))) if np.any(active_m) else 0.0,
        "iqr68_pre_um": float(1.0e3 * _iqr68(du_pre_trk)),
        "iqr68_post_um": float(1.0e3 * _iqr68(du_post_trk)),
    }


# ---------------------------------------------------------------------------
# 5. Vault Track Loaders (Zero-Thread uproot, Schema 23401 & Schema 23301)
# ---------------------------------------------------------------------------

def _open_uproot_zero_thread(root_path: Path):
    import uproot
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


def _load_align_table_from_vault(
    root_path: Path,
    *,
    min_run: int | None = None,
    max_run: int | None = None,
    allowed_stream_tags: Sequence[int] | None = None,
    label: str = "",
) -> dict[str, Any]:
    """
    Load matched 6-plane track table from either Schema 23401 (`s234_events` + `s234_wafer_frames`)
    or Schema 23301 (`s233_rich_ift` + `s233_wafer_frames`), enforcing `NoRedQBlindingGuard-v3.2`
    fail-closed (`0` 25-26 SR, `0` Era-A SR)!
    """
    rp = Path(root_path).resolve()
    if not rp.is_file():
        raise FileNotFoundError(f"Calibration vault missing: {rp}")

    tf, triv = _open_uproot_zero_thread(rp)
    try:
        tkeys = {k.split(";")[0] for k in tf.keys()}
        if "s234_events" in tkeys and "s234_wafer_frames" in tkeys:
            return _load_schema23401_table(
                tf, triv, min_run=min_run, max_run=max_run,
                allowed_stream_tags=allowed_stream_tags, label=label or rp.name,
            )
        if "s233_rich_ift" in tkeys and "s233_wafer_frames" in tkeys:
            return _load_schema23301_table(
                tf, triv, min_run=min_run, max_run=max_run,
                allowed_stream_tags=allowed_stream_tags, label=label or rp.name,
            )
        raise RuntimeError(f"Unsupported vault schema in {rp}: trees={sorted(tkeys)}")
    finally:
        tf.close()


def _load_schema23401_table(
    tf: Any,
    triv: Any,
    *,
    min_run: int | None,
    max_run: int | None,
    allowed_stream_tags: Sequence[int] | None,
    label: str,
) -> dict[str, Any]:
    wf = tf["s234_wafer_frames"].arrays(
        ["station", "layer", "phi_mod", "eta_mod", "side", "run_iov_id", "center_f", "u_hat_f"],
        library="np",
        decompression_executor=triv,
        interpretation_executor=triv,
    )
    ev = tf["s234_events"].arrays(
        [
            "run", "event_id", "stream_tag", "dz_geo_mm",
            "trk_coll", "trk_rank", "trk_ift_zone",
            "trk_x0", "trk_y0", "trk_z0", "trk_px0", "trk_py0", "trk_pz0",
            "trk_ift_mid_x", "trk_ift_mid_y", "trk_ift_mid_tx", "trk_ift_mid_ty",
            "trk_s1_p", "trk_p0",
            "trk_ift_pl6_state", "trk_ift_pl6_du_mm",
        ],
        library="np",
        decompression_executor=triv,
        interpretation_executor=triv,
    )
    run_ev = np.asarray(ev["run"], dtype=np.int64)
    st_ev = np.asarray(ev["stream_tag"], dtype=np.int64)
    assert_zero_sr_blinding_v32(run_ev, st_ev, is_mc=False, forbid_era_a_sr=True, context=label)

    m_ev = np.ones(run_ev.size, dtype=bool)
    if min_run is not None:
        m_ev &= run_ev >= int(min_run)
    if max_run is not None:
        m_ev &= run_ev <= int(max_run)
    if allowed_stream_tags is not None:
        m_ev &= np.isin(st_ev, np.asarray(list(allowed_stream_tags), dtype=np.int64))

    # Deduplicate 48 Station-0 wafers on first matching IOV
    m_st0 = wf["station"] == 0
    rep_iov = int(wf["run_iov_id"][m_st0][0])
    m_wf = m_st0 & (wf["run_iov_id"] == rep_iov)
    wf_layer = wf["layer"][m_wf].astype(np.int64)
    wf_phi = wf["phi_mod"][m_wf].astype(np.int64)
    wf_eta = wf["eta_mod"][m_wf].astype(np.int64)
    wf_side = wf["side"][m_wf].astype(np.int64)
    wf_ctr = wf["center_f"][m_wf].astype(np.float64).reshape(-1, 3)
    wf_u = wf["u_hat_f"][m_wf].astype(np.float64).reshape(-1, 3)

    # Module indexing matches TrackerAlignDBTool: imod = phi + (4 if eta < 0 else 0), mod24 = 8*layer + imod
    wf_mod24 = wf_layer * 8 + wf_phi + np.where(wf_eta < 0, 4, 0)
    keys = wf_mod24 * 10 + wf_side
    _, uniq_i = np.unique(keys, return_index=True)
    wf_layer, wf_side = wf_layer[uniq_i], wf_side[uniq_i]
    wf_mod24, wf_ctr, wf_u = wf_mod24[uniq_i], wf_ctr[uniq_i], wf_u[uniq_i]

    mod_z_mean = np.zeros(24, dtype=np.float64)
    mod_cx_ref = np.zeros(24, dtype=np.float64)
    mod_cy_ref = np.zeros(24, dtype=np.float64)
    for m_id in range(24):
        mm = wf_mod24 == m_id
        if np.any(mm):
            mod_z_mean[m_id] = float(np.mean(wf_ctr[mm, 2]))
            mod_cx_ref[m_id] = float(np.mean(wf_ctr[mm, 0]))
            mod_cy_ref[m_id] = float(np.mean(wf_ctr[mm, 1]))
    wf_dz_side = wf_ctr[:, 2] - mod_z_mean[wf_mod24]

    # Flatten track arrays across selected events
    is_jagged = ev["trk_coll"].dtype == object
    if is_jagged:
        sel_idx = np.flatnonzero(m_ev)
        lens = np.array([len(ev["trk_coll"][i]) for i in sel_idx], dtype=np.int64)
        flat = {}
        for k, v in ev.items():
            if k in ("run", "event_id", "stream_tag", "dz_geo_mm"):
                continue
            flat[k] = np.concatenate([v[i] for i in sel_idx]) if sel_idx.size > 0 else np.empty(0)
        flat["run"] = np.repeat(run_ev[sel_idx], lens)
        flat["event_id"] = np.repeat(ev["event_id"][sel_idx], lens)
    else:
        flat = {k: v[m_ev] for k, v in ev.items()}

    n_all = int(len(flat["trk_coll"]))
    for k6 in ("trk_ift_pl6_state", "trk_ift_pl6_du_mm"):
        if flat[k6].ndim == 1 and flat[k6].size == n_all * 6:
            flat[k6] = flat[k6].reshape(n_all, 6)

    m = (flat["trk_coll"] == 3) & (flat["trk_rank"] == 0) & (flat["trk_ift_zone"] == 1)
    d = {k: v[m] for k, v in flat.items()}
    n = int(len(d["run"]))

    z0 = d["trk_z0"].astype(np.float64)
    px0 = d["trk_px0"].astype(np.float64)
    py0 = d["trk_py0"].astype(np.float64)
    pz0 = d["trk_pz0"].astype(np.float64)
    has_p0 = np.isfinite(z0) & (z0 < -1000.0) & np.isfinite(px0) & np.isfinite(py0) & np.isfinite(pz0) & (np.abs(pz0) > 1.0e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx_p0 = np.where(has_p0, px0 / pz0, np.nan)
        ty_p0 = np.where(has_p0, py0 / pz0, np.nan)
    tx = np.where(np.isfinite(tx_p0), tx_p0, d["trk_ift_mid_tx"].astype(np.float64))
    ty = np.where(np.isfinite(ty_p0), ty_p0, d["trk_ift_mid_ty"].astype(np.float64))

    z_mid = float(np.mean(wf_ctr[:, 2]))
    x_ref = np.where(has_p0, d["trk_x0"].astype(np.float64), d["trk_ift_mid_x"].astype(np.float64))
    y_ref = np.where(has_p0, d["trk_y0"].astype(np.float64), d["trk_ift_mid_y"].astype(np.float64))
    z_ref = np.where(has_p0, z0, z_mid)
    p0 = d["trk_p0"].astype(np.float64)
    p1 = d["trk_s1_p"].astype(np.float64)
    p_eff = np.where(np.isfinite(p1) & (p1 > 0.0), p1, p0)

    pl6_st = d["trk_ift_pl6_state"]
    pl6_du = d["trk_ift_pl6_du_mm"].astype(np.float64)
    valid = (
        ((pl6_st == 2) | (pl6_st == 3))
        & np.isfinite(pl6_du)
        & (np.isfinite(tx) & np.isfinite(ty) & np.isfinite(x_ref) & np.isfinite(y_ref))[:, None]
    )

    xh = np.zeros((n, 6), dtype=np.float64)
    yh = np.zeros((n, 6), dtype=np.float64)
    zh = np.zeros((n, 6), dtype=np.float64)
    ux = np.zeros((n, 6), dtype=np.float64)
    uy = np.zeros((n, 6), dtype=np.float64)
    dzs = np.zeros((n, 6), dtype=np.float64)
    mod24 = np.full((n, 6), -1, dtype=np.int32)
    mcx = np.zeros((n, 6), dtype=np.float64)
    mcy = np.zeros((n, 6), dtype=np.float64)

    for p in range(6):
        ly_p, sd_p = p // 2, p % 2
        mp = (wf_layer == ly_p) & (wf_side == sd_p)
        ctrs_p = wf_ctr[mp]
        us_p = wf_u[mp]
        dzs_p = wf_dz_side[mp]
        mods_p = wf_mod24[mp]
        z_pl = float(np.mean(ctrs_p[:, 2]))
        xp = x_ref + tx * (z_pl - z_ref)
        yp = y_ref + ty * (z_pl - z_ref)
        dx_w = xp[:, None] - ctrs_p[None, :, 0]
        dy_w = yp[:, None] - ctrs_p[None, :, 1]
        best = np.argmin(dx_w * dx_w + dy_w * dy_w, axis=1)
        zh_p = ctrs_p[best, 2]
        xh[:, p] = x_ref + tx * (zh_p - z_ref)
        yh[:, p] = y_ref + ty * (zh_p - z_ref)
        zh[:, p] = zh_p
        ux[:, p] = us_p[best, 0]
        uy[:, p] = us_p[best, 1]
        dzs[:, p] = dzs_p[best]
        m_sel = mods_p[best]
        mod24[:, p] = m_sel
        mcx[:, p] = mod_cx_ref[m_sel]
        mcy[:, p] = mod_cy_ref[m_sel]

    ok = (np.sum(valid, axis=1) >= 4) & np.isfinite(p_eff) & (p_eff > 1.0)
    return {
        "schema": "23401",
        "n": int(np.count_nonzero(ok)),
        "z_mid": z_mid,
        "p": p_eff[ok],
        "tx": tx[ok],
        "ty": ty[ok],
        "xh": xh[ok],
        "yh": yh[ok],
        "zh": zh[ok],
        "ux": ux[ok],
        "uy": uy[ok],
        "dz_side": dzs[ok],
        "mod24": mod24[ok],
        "mod_cx": mcx[ok],
        "mod_cy": mcy[ok],
        "valid": valid[ok],
        "du": pl6_du[ok],
    }


def _load_schema23301_table(
    tf: Any,
    triv: Any,
    *,
    min_run: int | None,
    max_run: int | None,
    allowed_stream_tags: Sequence[int] | None,
    label: str,
) -> dict[str, Any]:
    """
    Load unbiased matched 6-plane track table from Schema 23301 (`s233_rich_ift` + `s233_wafer_frames`):
      - Uses unbiased `CKF_3ST` (`trk_coll == 0, trk_rank == 0`) `t3_pb_state5` at `z_Pb+ = -1640.0 mm`
        (`p_vec = [pb5[0], pb5[1], -1640.0]`, `d_vec = [pb5[2], pb5[3], 1.0]`) and `p0` from `CKF_3ST`
        (matching `s233_clean_align_calib.py:1166-1197` — NEVER biased 4ST-fitted `trk_coll == 3`!).
      - Uses `CKF_4ST_Bi` (`trk_coll == 4, trk_rank == 0`, fallback `trk_coll == 3`) ONLY to pick
        `trk_st0_ids` cluster association (`|du| < 5.0 mm`).
    """
    wf = tf["s233_wafer_frames"].arrays(
        ["run_iov_id", "wafer_hash", "station", "layer", "phi_mod", "eta_mod", "side",
         "center_f", "u_hat_f", "n_hat_f"],
        library="np",
        decompression_executor=triv,
        interpretation_executor=triv,
    )
    te = tf["s233_rich_ift"]
    avail_ev = set(te.keys())
    want_ev = [
        "run", "event_id", "stream_tag", "run_iov_id",
        "trk_coll", "trk_rank", "trk_p0", "trk_pz0",
        "trk_r_max_s123", "trk_n_layers", "trk_chi2", "trk_ndof",
        "trk_st0_off", "trk_st0_len", "trk_st0_ids",
        "t3_pb_state5",
        "cl_compact_id", "cl_wafer_hash", "cl_plane6", "cl_u_loc",
    ]
    if "t3_pb_state5" not in avail_ev:
        raise RuntimeError(f"Schema 23301 vault ({label}) missing required unbiased 3ST branch 't3_pb_state5'!")
    ev = te.arrays(
        [c for c in want_ev if c in avail_ev],
        library="np",
        decompression_executor=triv,
        interpretation_executor=triv,
    )
    run_ev = np.asarray(ev["run"], dtype=np.int64)
    st_ev = np.asarray(ev["stream_tag"], dtype=np.int64)
    assert_zero_sr_blinding_v32(run_ev, st_ev, is_mc=False, forbid_era_a_sr=True, context=label)

    # Index Station-0 wafers per run_iov_id
    m_st0 = wf["station"] == 0
    wf_by_iov: dict[int, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float]]] = {}
    st0_z_vals: list[float] = []
    iov_ids = np.unique(wf["run_iov_id"][m_st0])
    for iov in iov_ids:
        mi = m_st0 & (wf["run_iov_id"] == iov)
        ly_i = wf["layer"][mi].astype(np.int64)
        phi_i = wf["phi_mod"][mi].astype(np.int64)
        eta_i = wf["eta_mod"][mi].astype(np.int64)
        wh_i = wf["wafer_hash"][mi].astype(np.int64)
        ctr_i = wf["center_f"][mi].astype(np.float64).reshape(-1, 3)
        uh_i = wf["u_hat_f"][mi].astype(np.float64).reshape(-1, 3)
        nh_i = wf["n_hat_f"][mi].astype(np.float64).reshape(-1, 3)
        mod_i = ly_i * 8 + phi_i + np.where(eta_i < 0, 4, 0)
        mz = np.zeros(24, dtype=np.float64)
        mcx_i = np.zeros(24, dtype=np.float64)
        mcy_i = np.zeros(24, dtype=np.float64)
        for m_id in range(24):
            mm = mod_i == m_id
            if np.any(mm):
                mz[m_id] = float(np.mean(ctr_i[mm, 2]))
                mcx_i[m_id] = float(np.mean(ctr_i[mm, 0]))
                mcy_i[m_id] = float(np.mean(ctr_i[mm, 1]))
        dmap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float]] = {}
        for j in range(wh_i.size):
            m_id = int(mod_i[j])
            dmap[int(wh_i[j])] = (
                ctr_i[j], uh_i[j], nh_i[j], m_id,
                float(ctr_i[j, 2] - mz[m_id]), float(mcx_i[m_id]), float(mcy_i[m_id]),
            )
            st0_z_vals.append(float(ctr_i[j, 2]))
        wf_by_iov[int(iov)] = dmap
    default_iov = int(iov_ids[0])
    z_mid = float(np.mean(st0_z_vals)) if st0_z_vals else NOMINAL_Z_IFT_MM

    rows_p, rows_tx, rows_ty = [], [], []
    rows_xh, rows_yh, rows_zh = [], [], []
    rows_ux, rows_uy, rows_dzs = [], [], []
    rows_mod24, rows_mcx, rows_mcy = [], [], []
    rows_val, rows_du = [], []

    n_ev = int(run_ev.size)
    allowed_set = set(int(x) for x in allowed_stream_tags) if allowed_stream_tags is not None else None
    has_rmax = "trk_r_max_s123" in ev
    has_nlay = "trk_n_layers" in ev
    has_chi2 = "trk_chi2" in ev and "trk_ndof" in ev

    for i in range(n_ev):
        r_i = int(run_ev[i])
        if min_run is not None and r_i < int(min_run):
            continue
        if max_run is not None and r_i > int(max_run):
            continue
        if allowed_set is not None and int(st_ev[i]) not in allowed_set:
            continue

        colls = ev["trk_coll"][i]
        ranks = ev["trk_rank"][i]
        i3_idx = -1
        i4bi_idx = -1
        i4bwd_idx = -1
        for k in range(len(colls)):
            rk = int(ranks[k])
            if rk != 0:
                continue
            cc = int(colls[k])
            if cc == 0 and i3_idx < 0:
                i3_idx = k
            elif cc == 4 and i4bi_idx < 0:
                i4bi_idx = k
            elif cc == 3 and i4bwd_idx < 0:
                i4bwd_idx = k
        if i3_idx < 0:
            continue
        i4_idx = i4bi_idx if i4bi_idx >= 0 else i4bwd_idx
        if i4_idx < 0:
            continue

        # Unbiased 3ST track quality & momentum (CKF_3ST coll == 0)
        p3 = float(ev["trk_p0"][i][i3_idx])
        pz3 = float(ev["trk_pz0"][i][i3_idx])
        if not (math.isfinite(p3) and p3 > 1.0 and math.isfinite(pz3) and pz3 > 1.0):
            continue
        if has_rmax:
            rm3 = float(ev["trk_r_max_s123"][i][i3_idx])
            if not (math.isfinite(rm3) and rm3 < 108.0):
                continue
        if has_nlay and int(ev["trk_n_layers"][i][i3_idx]) < 7:
            continue
        if has_chi2:
            c2 = float(ev["trk_chi2"][i][i3_idx])
            nd = max(float(ev["trk_ndof"][i][i3_idx]), 1.0)
            if not (math.isfinite(c2) and (c2 / nd) < 5.0):
                continue

        # Unbiased 3ST state at z_Pb+ = -1640.0 mm
        pb5 = np.asarray(ev["t3_pb_state5"][i], dtype=np.float64)
        if pb5.size < 5 or not np.all(np.isfinite(pb5[:5])):
            continue
        tx_v = float(pb5[2])
        ty_v = float(pb5[3])
        if abs(tx_v) >= 0.08 or abs(ty_v) >= 0.08:
            continue
        p_vec = np.array([float(pb5[0]), float(pb5[1]), Z_PB_PLUS_MM], dtype=np.float64)
        d_vec = np.array([tx_v, ty_v, 1.0], dtype=np.float64)

        # Pick St0 clusters ONLY via 4ST association (coll == 4, fallback coll == 3), |du| < 5.0 mm
        off = int(ev["trk_st0_off"][i][i4_idx])
        ln = int(ev["trk_st0_len"][i][i4_idx])
        if ln < 4:
            continue
        st0_ids = set(int(v) for v in ev["trk_st0_ids"][i][off:off + ln])
        iov = int(ev["run_iov_id"][i])
        wmap = wf_by_iov.get(iov, wf_by_iov[default_iov])

        xh_6 = np.zeros(6, dtype=np.float64)
        yh_6 = np.zeros(6, dtype=np.float64)
        zh_6 = np.zeros(6, dtype=np.float64)
        ux_6 = np.zeros(6, dtype=np.float64)
        uy_6 = np.zeros(6, dtype=np.float64)
        dzs_6 = np.zeros(6, dtype=np.float64)
        m24_6 = np.full(6, -1, dtype=np.int32)
        mcx_6 = np.zeros(6, dtype=np.float64)
        mcy_6 = np.zeros(6, dtype=np.float64)
        val_6 = np.zeros(6, dtype=bool)
        du_6 = np.zeros(6, dtype=np.float64)

        cl_ids = ev["cl_compact_id"][i]
        cl_whs = ev["cl_wafer_hash"][i]
        cl_pl6 = ev["cl_plane6"][i]
        cl_u = ev["cl_u_loc"][i]

        for cj in range(len(cl_ids)):
            if int(cl_ids[cj]) not in st0_ids:
                continue
            p6 = int(cl_pl6[cj])
            if p6 < 0 or p6 >= 6 or val_6[p6]:
                continue
            winfo = wmap.get(int(cl_whs[cj]))
            if winfo is None:
                continue
            ctr, u_hat, n_hat, m_id, dzs_v, mcx_v, mcy_v = winfo
            dn = float(np.dot(d_vec, n_hat))
            if abs(dn) < 1.0e-6:
                continue
            s_hit = float(np.dot(ctr - p_vec, n_hat)) / dn
            r_hit = p_vec + s_hit * d_vec
            u_pred = float(np.dot(r_hit - ctr, u_hat))
            du_v = float(cl_u[cj]) - u_pred
            if not (math.isfinite(du_v) and abs(du_v) < 5.0):
                continue
            xh_6[p6], yh_6[p6], zh_6[p6] = float(r_hit[0]), float(r_hit[1]), float(r_hit[2])
            ux_6[p6], uy_6[p6] = float(u_hat[0]), float(u_hat[1])
            dzs_6[p6] = dzs_v
            m24_6[p6] = m_id
            mcx_6[p6], mcy_6[p6] = mcx_v, mcy_v
            du_6[p6] = du_v
            val_6[p6] = True

        if int(np.count_nonzero(val_6)) >= 4:
            rows_p.append(p3)
            rows_tx.append(tx_v)
            rows_ty.append(ty_v)
            rows_xh.append(xh_6)
            rows_yh.append(yh_6)
            rows_zh.append(zh_6)
            rows_ux.append(ux_6)
            rows_uy.append(uy_6)
            rows_dzs.append(dzs_6)
            rows_mod24.append(m24_6)
            rows_mcx.append(mcx_6)
            rows_mcy.append(mcy_6)
            rows_val.append(val_6)
            rows_du.append(du_6)

    n = len(rows_p)
    if n == 0:
        raise RuntimeError(f"Zero matched >=4-plane unbiased 3ST tracks in Schema 23301 vault ({label})")
    return {
        "schema": "23301",
        "n": n,
        "z_mid": z_mid,
        "p": np.asarray(rows_p, dtype=np.float64),
        "tx": np.asarray(rows_tx, dtype=np.float64),
        "ty": np.asarray(rows_ty, dtype=np.float64),
        "xh": np.vstack(rows_xh),
        "yh": np.vstack(rows_yh),
        "zh": np.vstack(rows_zh),
        "ux": np.vstack(rows_ux),
        "uy": np.vstack(rows_uy),
        "dz_side": np.vstack(rows_dzs),
        "mod24": np.vstack(rows_mod24),
        "mod_cx": np.vstack(rows_mcx),
        "mod_cy": np.vstack(rows_mcy),
        "valid": np.vstack(rows_val),
        "du": np.vstack(rows_du),
    }


# ---------------------------------------------------------------------------
# 6. Stage 1 (`--stage calibrate_rigid5`): `TRACKER-ALIGN-S235-RIGID5` + Exp 2C Atlas
# ---------------------------------------------------------------------------

def stage_calibrate_rigid5(args: argparse.Namespace) -> dict[str, Any]:
    """
    Calibrate canonical Stage 235 station-rigid pose `TRACKER-ALIGN-S235-RIGID5` at
    `dz_geo = -27.000 mm` (`z_pivot = -1887.15 mm`) using ZERO-SR calibration samples ONLY,
    refreshing `2022` 24-module EB local constants + `rz` roll, and producing:
      - `workbook/stage235_study/geom_align/s235_rigid5_align_params.json`
      - `workbook/stage235_study/geom_align/s235_fisher_6x6_atlas.json` (Exp 2C atlas)
    """
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    s233_dir = Path(args.s233_align_dir).resolve()
    s234_vdir = Path(args.s234_vault_dir).resolve()
    s233_vdir = Path(args.s233_vault_dir).resolve()

    s233_params_path = s233_dir / "s233_ift_align_params.json"
    if not s233_params_path.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 233 align params: {s233_params_path}")
    s233_params = json.loads(s233_params_path.read_text(encoding="utf-8"))
    if (
        int(s233_params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(s233_params.get("blinding_leaked_data_2526", -1)) != 0
        or int(s233_params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"BLINDING ABORT: invalid counters in {s233_params_path}")

    vault_paths: dict[str, tuple[Path, float, dict[str, Any]]] = {
        "2022": (
            Path(args.vault_2022) if args.vault_2022 else (s234_vdir / "s234_clean3st_C6_SWEEP_2700_008294.root"),
            17.8196,
            {"min_run": 8294, "max_run": 8294, "allowed_stream_tags": (4,)},
        ),
        "2023": (
            Path(args.vault_2023) if args.vault_2023 else (s234_vdir / "s234_clean3st_C6_SWEEP_2700_011705.root"),
            17.8196,
            {"min_run": 11705, "max_run": 11705, "allowed_stream_tags": (4,)},
        ),
        "2024": (
            Path(args.vault_2024) if args.vault_2024 else (s234_vdir / "s234_clean3st_C6_SWEEP_2700_016661.root"),
            17.8196,
            {"min_run": 16661, "max_run": 16661, "allowed_stream_tags": (4,)},
        ),
        "2025": (
            Path(args.vault_2025) if args.vault_2025 else (s234_vdir / "s234_raw25_cr_C6_SWEEP_2700.root"),
            1.2777,
            {"min_run": 19635, "max_run": 21499, "allowed_stream_tags": (3,)},
        ),
        "2026": (
            Path(args.vault_2026) if args.vault_2026 else (s233_vdir / "s233_data_2526_cr_rich.root"),
            1.2777,
            {"min_run": 21500, "max_run": None, "allowed_stream_tags": (2,)},
        ),
    }

    z_pivot_ref = NOMINAL_Z_IFT_MM + S235_DZ_GEO_REF_MM  # -1887.150 mm
    yets_var = S235_SIGMA_YETS_MM ** 2

    year_calibs: dict[str, Any] = {}
    atlas_by_year: dict[str, Any] = {}
    era_2022_refresh_audit: dict[str, Any] = {}

    for yr, (vpath, x0_val, filt_kw) in vault_paths.items():
        tbl = _load_align_table_from_vault(vpath, label=f"calib_{yr}", **filt_kw)
        z_piv_use = float(tbl["z_mid"])

        fit5_rigid = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="fixed5_rigid",
            fixed_dz_mm=0.0, use_woodbury=True,
        )
        fit6_rigid = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="free6_rigid_raw",
            use_woodbury=True,
        )
        fit6_rigid_diag = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="free6_rigid_raw",
            use_woodbury=False,
        )
        fit5_local_unreg = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="legacy_local_rx",
            dz_side_mm=tbl["dz_side"], prior_rxry_sigma_mrad=None, use_woodbury=True,
        )
        fit5_local_reg6 = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="legacy_local_rx",
            dz_side_mm=tbl["dz_side"], prior_rxry_sigma_mrad=6.0, use_woodbury=True,
        )
        fit5_local_diag = solve_station_rigid_woodbury(
            tbl["ux"], tbl["uy"], tbl["tx"], tbl["ty"],
            tbl["xh"], tbl["yh"], tbl["zh"], tbl["du"], tbl["valid"], tbl["p"],
            z_pivot_mm=z_piv_use, x_over_x0=x0_val, mode="legacy_local_rx",
            dz_side_mm=tbl["dz_side"], prior_rxry_sigma_mrad=None, use_woodbury=False,
        )

        # Build cov_6x6_rigid_plus_yets (folding sigma_YETS = 0.75 mm into cov[2, 2] for Scheme B)
        cov_rigid = np.asarray(fit6_rigid["cov_6x6"], dtype=np.float64)
        cov_yets = cov_rigid.copy()
        cov_yets[2, 2] += yets_var
        atlas_yets = analyze_fisher_6x6(cov_yets, label=f"{yr}_rigid_plus_yets")

        # Refresh 24-module EB local residuals after subtracting station-rigid 5-DOF update
        da5 = np.asarray(fit5_rigid["delta_alpha_6"], dtype=np.float64)
        ut = tbl["ux"] * tbl["tx"][:, None] + tbl["uy"] * tbl["ty"][:, None]
        dz_lev = tbl["zh"] - z_piv_use
        du_after_5dof = tbl["du"] + (
            tbl["ux"] * da5[0]
            + tbl["uy"] * da5[1]
            + (-ut * tbl["yh"] - tbl["uy"] * dz_lev) * da5[3]
            + (+ut * tbl["xh"] + tbl["ux"] * dz_lev) * da5[4]
            + (-tbl["ux"] * tbl["yh"] + tbl["uy"] * tbl["xh"]) * da5[5]
        )
        mod24_eb = solve_24module_eb_irls(
            tbl["ux"], tbl["uy"], tbl["xh"], tbl["yh"],
            tbl["mod24"], tbl["mod_cx"], tbl["mod_cy"],
            du_after_5dof, tbl["valid"], tbl["p"],
            x_over_x0=x0_val,
            l_rad_mm=abs(z_piv_use - (-1694.65)),
        )

        # Explicitly apply 24-module refresh on 2022 (and fail-closed assert RMS cure!)
        refresh_24mod = (yr == "2022") and (not mod24_eb.get("skipped", True))
        if refresh_24mod:
            pre_rms = float(mod24_eb.get("pre_mod24_rms_um", 0.0))
            post_rms = float(mod24_eb.get("post_mod24_rms_um", 0.0))
            if not (post_rms < pre_rms):
                raise RuntimeError(
                    f"FAIL-CLOSED 2022 24-MOD REFRESH CHECK FAILED: "
                    f"post_mod24_rms_um={post_rms:.2f} >= pre_mod24_rms_um={pre_rms:.2f}!"
                )
        if yr == "2022":
            era_2022_refresh_audit = {
                "vault": str(vpath),
                "n_tracks": int(tbl["n"]),
                "delta_rz_rigid_mrad": float(da5[5] * 1.0e3),
                "delta_alpha_5dof_rigid": [float(x) for x in da5],
                "pre_mod24_rms_um": float(mod24_eb.get("pre_mod24_rms_um", 0.0)),
                "post_mod24_rms_um": float(mod24_eb.get("post_mod24_rms_um", 0.0)),
                "mod_0_8_16_pre_um": {
                    str(m): float(mod24_eb.get("mod_pre_med_um", {}).get(str(m), 0.0))
                    for m in (0, 8, 16)
                },
                "mod_0_8_16_post_um": {
                    str(m): float(mod24_eb.get("mod_post_med_um", {}).get(str(m), 0.0))
                    for m in (0, 8, 16)
                },
                "iqr68_pre_um": float(fit5_rigid["iqr68_pre_um"]),
                "iqr68_after_5dof_um": float(fit5_rigid["iqr68_post_um"]),
                "iqr68_after_24mod_um": float(mod24_eb.get("iqr68_post_um", fit5_rigid["iqr68_post_um"])),
                "applied_24mod_refresh": bool(refresh_24mod),
            }

        year_calibs[yr] = {
            "source_vault": str(vpath),
            "source_schema": tbl["schema"],
            "n_tracks": int(tbl["n"]),
            "x_over_x0": float(x0_val),
            "z_pivot_measured_mm": z_piv_use,
            "delta_alpha_5dof_rigid": fit5_rigid["delta_alpha_6"],
            "sigma_5dof_rigid": fit5_rigid["sigma_6"],
            "delta_alpha_6dof_rigid": fit6_rigid["delta_alpha_6"],
            "sigma_6dof_rigid": fit6_rigid["sigma_6"],
            "cov_6x6_rigid": fit6_rigid["cov_6x6"],
            "cov_6x6_rigid_plus_yets": [[float(x) for x in row] for row in cov_yets],
            "eigenmodes_rigid_6x6": fit6_rigid["eigenmodes_6x6"],
            "eigenmodes_rigid_plus_yets_6x6": atlas_yets["eigenmodes_6x6"],
            "cond_H_phys": fit6_rigid["cond_H_phys"],
            "cond_H5_phys": fit6_rigid["cond_H5_phys"],
            "cond_R": fit6_rigid["cond_R"],
            "vif_5dof": fit6_rigid["vif_5dof"],
            "vif_6dof": fit6_rigid["vif_6dof"],
            "iqr68_pre_um": fit5_rigid["iqr68_pre_um"],
            "iqr68_post_5dof_um": fit5_rigid["iqr68_post_um"],
            "mod24_eb_delta_applied": bool(refresh_24mod),
            "mod24_eb_delta_du_mm": (
                mod24_eb["mod_du_mm"] if refresh_24mod else {str(m): 0.0 for m in range(24)}
            ),
            "mod24_eb_delta_dgamma_rad": (
                mod24_eb["mod_dgamma_rad"] if refresh_24mod else {str(m): 0.0 for m in range(24)}
            ),
            "mod24_refresh_report": mod24_eb,
        }

        atlas_by_year[yr] = {
            "source_vault": str(vpath),
            "n_tracks": int(tbl["n"]),
            "x_over_x0": float(x0_val),
            "z_pivot_mm": z_piv_use,
            "station_rigid_woodbury_unreg": fit6_rigid["fisher_analysis"],
            "station_rigid_woodbury_plus_yets": atlas_yets,
            "station_rigid_diag_unreg": fit6_rigid_diag["fisher_analysis"],
            "plane_local_woodbury_unreg": fit5_local_unreg["fisher_analysis"],
            "plane_local_woodbury_reg6mrad": fit5_local_reg6["fisher_analysis"],
            "plane_local_diag_unreg": fit5_local_diag["fisher_analysis"],
            "kappa_reduction_factor_rigid_vs_local": float(
                fit5_local_unreg["cond_H_phys"] / max(fit6_rigid["cond_H_phys"], 1.0e-12)
            ),
        }
        print(
            f"[s235_calib] {yr}: n={tbl['n']:6d} | kappa(H_phys)={fit6_rigid['cond_H_phys']:.2e} "
            f"(local={fit5_local_unreg['cond_H_phys']:.2e}, {atlas_by_year[yr]['kappa_reduction_factor_rigid_vs_local']:.1f}x) | "
            f"VIF(tz)={fit6_rigid['vif_6dof']['tz']:.3f} | "
            f"da5=({da5[0]*1e3:+.1f}um, {da5[1]*1e3:+.1f}um, {da5[3]*1e3:+.2f}, {da5[4]*1e3:+.2f}, {da5[5]*1e3:+.3f} mrad)"
        )

    # Scheme C' (016661 5-DOF re-fit at dz_opt(2024) = -25.986 mm)
    scheme_cp_fit: dict[str, Any] = {"dz_target_mm": S235_DZ_OPT_BY_YEAR_MM["2024"]}
    v_016661_c5 = s234_vdir / "s234_clean3st_C5_SWEEP_2522_016661.root"
    v_016661_c6 = vault_paths["2024"][0]
    if args.vault_016661_opt24 and Path(args.vault_016661_opt24).is_file():
        t_cp = _load_align_table_from_vault(
            Path(args.vault_016661_opt24), min_run=16661, max_run=16661,
            allowed_stream_tags=(4,), label="schemeCp_016661",
        )
        f_cp = solve_station_rigid_woodbury(
            t_cp["ux"], t_cp["uy"], t_cp["tx"], t_cp["ty"],
            t_cp["xh"], t_cp["yh"], t_cp["zh"], t_cp["du"], t_cp["valid"], t_cp["p"],
            z_pivot_mm=float(t_cp["z_mid"]), x_over_x0=17.8196, mode="fixed5_rigid", fixed_dz_mm=0.0,
        )
        scheme_cp_fit["method"] = "direct_opt24_vault"
        scheme_cp_fit["delta_alpha_5dof_rigid"] = f_cp["delta_alpha_6"]
        scheme_cp_fit["sigma_5dof_rigid"] = f_cp["sigma_6"]
    elif v_016661_c5.is_file():
        t_c5 = _load_align_table_from_vault(
            v_016661_c5, min_run=16661, max_run=16661, allowed_stream_tags=(4,), label="schemeCp_c5_016661"
        )
        f_c5 = solve_station_rigid_woodbury(
            t_c5["ux"], t_c5["uy"], t_c5["tx"], t_c5["ty"],
            t_c5["xh"], t_c5["yh"], t_c5["zh"], t_c5["du"], t_c5["valid"], t_c5["p"],
            z_pivot_mm=float(t_c5["z_mid"]), x_over_x0=17.8196, mode="fixed5_rigid", fixed_dz_mm=0.0,
        )
        # Exact linear interpolation between C6 (-27.000) and C5 (-25.220) to -25.986 mm
        w_c5 = (S235_DZ_OPT_BY_YEAR_MM["2024"] - (-27.000)) / ((-25.220) - (-27.000))
        a_c6 = np.asarray(year_calibs["2024"]["delta_alpha_5dof_rigid"], dtype=np.float64)
        a_c5 = np.asarray(f_c5["delta_alpha_6"], dtype=np.float64)
        a_cp = (1.0 - w_c5) * a_c6 + w_c5 * a_c5
        a_cp[2] = 0.0
        scheme_cp_fit["method"] = "linear_interp_C6_C5_exact"
        scheme_cp_fit["w_c5"] = float(w_c5)
        scheme_cp_fit["delta_alpha_5dof_rigid"] = [float(x) for x in a_cp]
        scheme_cp_fit["sigma_5dof_rigid"] = year_calibs["2024"]["sigma_5dof_rigid"]
    else:
        scheme_cp_fit["method"] = "fallback_2024_C6"
        scheme_cp_fit["delta_alpha_5dof_rigid"] = list(year_calibs["2024"]["delta_alpha_5dof_rigid"])
        scheme_cp_fit["sigma_5dof_rigid"] = list(year_calibs["2024"]["sigma_5dof_rigid"])

    # Expand 5-year calibrations into 7-era COOL IOV table (2022, 2023, 24pre, 24CN, 24post, 2025, 2026)
    fit_24_s233 = s233_params["era_fits"].get("2024", s233_params["era_fits"]["24CN"])
    mod_du_016661_s233 = {int(k): float(v) for k, v in fit_24_s233.get("mod_du_mm_applied", {}).items()}
    mod_dg_016661_s233 = {int(k): float(v) for k, v in fit_24_s233.get("mod_dgamma_rad_applied", {}).items()}

    era_fits_7: dict[str, Any] = {}
    for spec in ERA_SPECS_7:
        ekey = spec.key
        yc = year_calibs[spec.year]
        s233_ef = s233_params["era_fits"][ekey]

        # Base 24-module constants from Stage 233 + Stage 235 refresh delta (explicitly nonzero on 2022!)
        use_inh = bool(s233_ef.get("base_mod_inherited_from_016661", False))
        base_du_s233 = {int(k): float(v) for k, v in s233_ef.get("mod_du_mm_applied", {}).items()}
        base_dg_s233 = {int(k): float(v) for k, v in s233_ef.get("mod_dgamma_rad_applied", {}).items()}
        s233_mod_du_base: dict[str, float] = {}
        s233_mod_dg_base: dict[str, float] = {}
        tot_mod_du: dict[str, float] = {}
        tot_mod_dg: dict[str, float] = {}
        for m in range(24):
            du_base_m = (mod_du_016661_s233.get(m, 0.0) if use_inh else 0.0) + base_du_s233.get(m, 0.0)
            dg_base_m = (mod_dg_016661_s233.get(m, 0.0) if use_inh else 0.0) + base_dg_s233.get(m, 0.0)
            s233_mod_du_base[str(m)] = float(du_base_m)
            s233_mod_dg_base[str(m)] = float(dg_base_m)
            du_m = du_base_m
            dg_m = dg_base_m
            if yc["mod24_eb_delta_applied"]:
                du_m += float(yc["mod24_eb_delta_du_mm"][str(m)])
                dg_m += float(yc["mod24_eb_delta_dgamma_rad"][str(m)])
            tot_mod_du[str(m)] = float(du_m)
            tot_mod_dg[str(m)] = float(dg_m)

        # Note: for 2026 loaded from s233_data_2526_cr_rich.root (dz_applied = -24.185),
        # keep incremental rigid5 delta at 0 unless a direct -27.0 mm 2026 vault was provided,
        # while STILL populating exact 2026 station-rigid covariance & VIF!
        apply_rigid_delta = (spec.year != "2026") or bool(args.vault_2026)
        delta_applied = (
            list(yc["delta_alpha_5dof_rigid"]) if apply_rigid_delta else [0.0] * 6
        )

        era_fits_7[ekey] = {
            "era_key": ekey,
            "year": spec.year,
            "run_start": spec.run_start,
            "run_end": spec.run_end,
            "source_vault": yc["source_vault"],
            "n_tracks": yc["n_tracks"],
            "x_over_x0": spec.x_over_x0,
            "dz_geo_ref_mm": S235_DZ_GEO_REF_MM,
            "dz_opt_year_mm": S235_DZ_OPT_BY_YEAR_MM[spec.year],
            "dz_cool_year_mm": S235_DZ_COOL_BY_YEAR_MM[spec.year],
            "s233_alpha_base_zero_tz": [
                float(s233_ef["alpha_base_applied"][0]),
                float(s233_ef["alpha_base_applied"][1]),
                0.0,
                float(s233_ef["alpha_base_applied"][3]),
                float(s233_ef["alpha_base_applied"][4]),
                float(s233_ef["alpha_base_applied"][5]),
            ],
            "delta_alpha_5dof_rigid_at_m27": delta_applied,
            "alpha_5dof_rigid_raw_fit": yc["delta_alpha_5dof_rigid"],
            "alpha_6dof_rigid_raw_fit": yc["delta_alpha_6dof_rigid"],
            "sigma_5dof_rigid": yc["sigma_5dof_rigid"],
            "sigma_6dof_rigid": yc["sigma_6dof_rigid"],
            "cov_6x6_rigid": yc["cov_6x6_rigid"],
            "cov_6x6_rigid_plus_yets": yc["cov_6x6_rigid_plus_yets"],
            "eigenmodes_rigid_6x6": yc["eigenmodes_rigid_6x6"],
            "eigenmodes_rigid_plus_yets_6x6": yc["eigenmodes_rigid_plus_yets_6x6"],
            "cond_H_phys": yc["cond_H_phys"],
            "cond_H5_phys": yc["cond_H5_phys"],
            "cond_R": yc["cond_R"],
            "vif_5dof": yc["vif_5dof"],
            "vif_6dof": yc["vif_6dof"],
            "layer_dy_mm_applied": [float(x) for x in s233_ef.get("layer_dy_mm_applied", [0.0, 0.0, 0.0])],
            "layer_rz_rad_applied": [float(x) for x in s233_ef.get("layer_rz_rad_applied", [0.0, 0.0, 0.0])],
            "s233_mod_du_mm_base": s233_mod_du_base,
            "s233_mod_dgamma_rad_base": s233_mod_dg_base,
            "mod_du_mm_applied": tot_mod_du,
            "mod_dgamma_rad_applied": tot_mod_dg,
            "mod24_eb_delta_applied": yc["mod24_eb_delta_applied"],
            "mod24_eb_delta_du_mm": yc["mod24_eb_delta_du_mm"],
            "mod24_eb_delta_dgamma_rad": yc["mod24_eb_delta_dgamma_rad"],
            "mod24_refresh_report": yc["mod24_refresh_report"],
        }

    # Emit top-level canonical 24CN covariance & eigenmodes e0..e5 BEFORE era_fits so flat JSON
    # parsers (s235_m8_gsf_spa_engine.cxx) always pick canonical Era-A 2024 instead of 2022!
    canon_era = era_fits_7["24CN"]
    canon_modes_yets = canon_era["eigenmodes_rigid_plus_yets_6x6"]
    canon_modes_rigid = canon_era["eigenmodes_rigid_6x6"]
    params_out = {
        "schema_version": "s235_rigid5_align_params_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
        "dz_geo_ref_mm": S235_DZ_GEO_REF_MM,
        "z_pivot_ref_mm": z_pivot_ref,
        "sigma_yets_mm": S235_SIGMA_YETS_MM,
        "canonical_cov_era": "24CN",
        "cov_6x6_rigid": canon_era["cov_6x6_rigid"],
        "cov_6x6_rigid_plus_yets": canon_era["cov_6x6_rigid_plus_yets"],
        "eigenmodes_rigid_6x6": canon_modes_rigid,
        "eigenmodes_rigid_plus_yets_6x6": canon_modes_yets,
        "e0": canon_modes_yets[0],
        "e1": canon_modes_yets[1],
        "e2": canon_modes_yets[2],
        "e3": canon_modes_yets[3],
        "e4": canon_modes_yets[4],
        "e5": canon_modes_yets[5],
        "e0_rigid": canon_modes_rigid[0],
        "e1_rigid": canon_modes_rigid[1],
        "e2_rigid": canon_modes_rigid[2],
        "e3_rigid": canon_modes_rigid[3],
        "e4_rigid": canon_modes_rigid[4],
        "e5_rigid": canon_modes_rigid[5],
        "dz_opt_by_year_mm": S235_DZ_OPT_BY_YEAR_MM,
        "dz_cool_by_year_mm": S235_DZ_COOL_BY_YEAR_MM,
        "era_2022_refresh_audit": era_2022_refresh_audit,
        "scheme_cp_016661_fit": scheme_cp_fit,
        "era_fits": era_fits_7,
    }
    atlas_out = {
        "schema_version": "s235_fisher_6x6_atlas_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
        "dof_names": list(DOF_NAMES),
        "sigma_yets_mm": S235_SIGMA_YETS_MM,
        "rigid_2024_corr_6x6": atlas_by_year["2024"]["station_rigid_woodbury_unreg"]["corr_6x6"],
        "by_year": atlas_by_year,
    }

    write_json_atomic(out_dir / "s235_rigid5_align_params.json", params_out)
    write_json_atomic(out_dir / "s235_fisher_6x6_atlas.json", atlas_out)
    print(f"[s235_calib] Wrote s235_rigid5_align_params.json & s235_fisher_6x6_atlas.json in {time.time() - t0:.1f}s")
    return params_out


# ---------------------------------------------------------------------------
# 7. Stage 2 (`--stage geomdb`): All Stage 235 Pillar 1 + Pillar 3 `geomDB_sqlite` Files
# ---------------------------------------------------------------------------

def compute_analytical_clearances(
    *,
    sct_interface_posz: float,
    emul_fn04_posz: float,
    calonu_posz: float,
    vetonu_posz: float,
) -> dict[str, float]:
    """Exact analytical sub-volume clearances [mm] (audit_s235_emulsion_g4.md §1.3-1.5)."""
    z_ift = NOMINAL_SCT_POSZ_MM + float(sct_interface_posz)
    ift_zmin = z_ift - IFT_OUTER_HALF_DZ_MM
    ift_zmax = z_ift + IFT_OUTER_HALF_DZ_MM
    wrap_zmin = z_ift + IFT_WRAPPINGA_REL_ZMIN_MM
    frame_zmin = z_ift + IFT_FRAME0_REL_ZMIN_MM
    hybrid_zmin = z_ift + IFT_HYBRID0_REL_ZMIN_MM
    si_zmin = z_ift + IFT_SI0_REL_ZMIN_MM

    emul_zmin = float(emul_fn04_posz) - EMUL_HALF_DZ_MM
    emul_zmax = float(emul_fn04_posz) + EMUL_HALF_DZ_MM
    calonu_zmin = float(calonu_posz) - EMUL_HALF_DZ_MM
    calonu_zmax = float(calonu_posz) + EMUL_HALF_DZ_MM

    vn_zmin = float(vetonu_posz) - VETONU_HALF_DZ_MM
    vn_zmax = float(vetonu_posz) + VETONU_HALF_DZ_MM

    return {
        "z_ift_mm": z_ift,
        "dz_geo_mm": z_ift - NOMINAL_Z_IFT_MM,
        "gap_trench_to_vetonu_mm": vn_zmin - TRENCH_WALL_Z_MAX_MM,
        "gap_vetonu_to_emul_fn04_mm": emul_zmin - vn_zmax,
        "gap_vetonu_to_calonu_mm": calonu_zmin - vn_zmax,
        "gap_emul_fn04_to_ift_outer_mm": ift_zmin - emul_zmax,
        "gap_calonu_to_ift_outer_mm": ift_zmin - calonu_zmax,
        "gap_emul_fn04_to_wrappingA_mm": wrap_zmin - emul_zmax,
        "gap_emul_fn04_to_frame0_mm": frame_zmin - emul_zmax,
        "gap_emul_fn04_to_hybrid0_mm": hybrid_zmin - emul_zmax,
        "gap_emul_fn04_to_si0_mm": si_zmin - emul_zmax,
        "gap_ift_to_veto_sta_mm": VETO_ST_A_Z_MIN_MM - ift_zmax,
        "overlap_free_fn04": bool(
            (vn_zmin > TRENCH_WALL_Z_MAX_MM)
            and (emul_zmin > vn_zmax)
            and (ift_zmin > emul_zmax)
            and (VETO_ST_A_Z_MIN_MM > ift_zmax)
        ),
        "overlap_free_calonu": bool(
            (vn_zmin > TRENCH_WALL_Z_MAX_MM)
            and (calonu_zmin > vn_zmax)
            and (ift_zmin > calonu_zmax)
            and (VETO_ST_A_Z_MIN_MM > ift_zmax)
        ),
    }


def _sqlite_schema_and_table_hashes(
    db_path: Path,
    *,
    excluded_rows: Mapping[str, Sequence[tuple[str, int]]] | None = None,
) -> tuple[str, dict[str, str]]:
    """Compute canonical schema digest and per-table SHA-256 excluding specified mutated PK rows."""
    excl = excluded_rows or {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        schema_rows = cur.execute(
            "SELECT type, name, tbl_name, COALESCE(sql, '') "
            "FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        schema_hash = hashlib.sha256(repr(schema_rows).encode("utf-8")).hexdigest()

        tables = [r[1] for r in schema_rows if r[0] == "table"]
        table_hashes: dict[str, str] = {}
        for tbl in tables:
            h = hashlib.sha256()
            if tbl in excl and excl[tbl]:
                pk_col = excl[tbl][0][0]
                ids = tuple(int(v) for _, v in excl[tbl])
                q_marks = ",".join("?" for _ in ids)
                rows = cur.execute(
                    f'SELECT * FROM "{tbl}" WHERE "{pk_col}" NOT IN ({q_marks}) ORDER BY "{pk_col}"',
                    ids,
                ).fetchall()
            else:
                rows = cur.execute(f'SELECT * FROM "{tbl}"').fetchall()
            for r in rows:
                h.update(repr(r).encode("utf-8"))
                h.update(b"\n")
            table_hashes[tbl] = h.hexdigest()
        return schema_hash, table_hashes
    finally:
        con.close()


def build_patched_geomdb_custom(
    src_geomdb: Path,
    dst_geomdb: Path,
    *,
    sct_interface_posz: float,
    emul_fn04_posz: float = NOMINAL_EMUL_FN04_POSZ_MM,
    emul_fn03_posz: float = NOMINAL_EMUL_FN03_POSZ_MM,
    calonu_posz: float = NOMINAL_CALONU_POSZ_MM,
    vetonu_posz: float = NOMINAL_VETONU_POSZ_MM,
) -> dict[str, Any]:
    """
    Create a patched `geomDB_sqlite` atomically from `src_geomdb`, updating only the exact
    requested `POSZ` rows and verifying zero schema drift and zero unintended table/column changes!
    """
    if not src_geomdb.is_file():
        raise FileNotFoundError(f"Source geomDB_sqlite missing: {src_geomdb}")

    mutations: list[tuple[str, str, int, str, float, float]] = [
        ("SCTTOPLEVEL_DATA", "SCTTOPLEVEL_DATA_ID", SCT_TOPLEVEL_INTERFACE_ID, "Interface",
         NOMINAL_INTERFACE_POSZ_MM, float(sct_interface_posz)),
        ("EMULSIONTOPLEVEL_DATA", "EMULSIONTOPLEVEL_DATA_ID", EMULSION_TOPLEVEL_FN04_ID, "Emulsion",
         NOMINAL_EMUL_FN04_POSZ_MM, float(emul_fn04_posz)),
        ("EMULSIONTOPLEVEL_DATA", "EMULSIONTOPLEVEL_DATA_ID", EMULSION_TOPLEVEL_FN03_ID, "Emulsion",
         NOMINAL_EMUL_FN03_POSZ_MM, float(emul_fn03_posz)),
        ("CALONUTOPLEVEL_DATA", "CALONUTOPLEVEL_DATA_ID", CALONU_TOPLEVEL_ID, "CaloNu",
         NOMINAL_CALONU_POSZ_MM, float(calonu_posz)),
        ("VETONUTOPLEVEL_DATA", "VETONUTOPLEVEL_DATA_ID", VETONU_TOPLEVEL_ID, "VetoNu",
         NOMINAL_VETONU_POSZ_MM, float(vetonu_posz)),
    ]

    excl_rows: dict[str, list[tuple[str, int]]] = {}
    for tbl, pk, row_id, _lbl, _nom, _new in mutations:
        excl_rows.setdefault(tbl, []).append((pk, row_id))

    ref_schema_hash, ref_table_hashes = _sqlite_schema_and_table_hashes(
        src_geomdb, excluded_rows=excl_rows
    )

    dst_geomdb.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = dst_geomdb.with_name(f"{dst_geomdb.name}.s235.{os.getpid()}.tmp")
    try:
        shutil.copy2(src_geomdb, tmp_db)
        os.chmod(tmp_db, 0o644)

        con = sqlite3.connect(str(tmp_db))
        try:
            cur = con.cursor()
            for tbl, pk, row_id, lbl, nom_z, new_z in mutations:
                if abs(new_z - nom_z) > 1.0e-12:
                    cur.execute(
                        f'UPDATE "{tbl}" SET POSZ = ? WHERE "{pk}" = ? AND LABEL = ?',
                        (new_z, row_id, lbl),
                    )
                    if cur.rowcount != 1:
                        raise RuntimeError(
                            f"Expected rowcount==1 updating {tbl} {pk}={row_id} ({lbl}), got {cur.rowcount}"
                        )
            con.commit()
        finally:
            con.close()

        # Fail-closed read-only verification of all mutated rows (and exact non-POSZ columns!)
        con_src = sqlite3.connect(f"file:{src_geomdb}?mode=ro", uri=True)
        con_new = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
        verified_rows: dict[str, Any] = {}
        try:
            for tbl, pk, row_id, lbl, _nom, exp_z in mutations:
                cols = [r[1] for r in con_new.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                posz_idx = cols.index("POSZ")
                r_src = con_src.execute(f'SELECT * FROM "{tbl}" WHERE "{pk}" = ?', (row_id,)).fetchone()
                r_new = con_new.execute(f'SELECT * FROM "{tbl}" WHERE "{pk}" = ?', (row_id,)).fetchone()
                if r_src is None or r_new is None:
                    raise RuntimeError(f"Missing row {tbl}[{row_id}] in {tmp_db}")
                for ci, (vs, vn) in enumerate(zip(r_src, r_new)):
                    if ci == posz_idx:
                        continue
                    if vs != vn:
                        raise RuntimeError(
                            f"Unintended non-POSZ mutation on {tbl}[{row_id}].{cols[ci]}: {vn!r} != {vs!r}"
                        )
                got_z = float(r_new[posz_idx])
                if abs(got_z - exp_z) > 1.0e-12:
                    raise RuntimeError(f"POSZ verify failed on {tbl}[{row_id}]: got {got_z:.15f} != {exp_z:.15f}")
                verified_rows[f"{tbl}_ID{row_id}"] = {"label": lbl, "posz_mm": got_z}
        finally:
            con_src.close()
            con_new.close()

        new_schema_hash, new_table_hashes = _sqlite_schema_and_table_hashes(
            tmp_db, excluded_rows=excl_rows
        )
        if new_schema_hash != ref_schema_hash:
            raise RuntimeError(f"Schema drift detected in {dst_geomdb}!")
        if dict(new_table_hashes) != dict(ref_table_hashes):
            diff = [k for k in set(new_table_hashes) | set(ref_table_hashes) if new_table_hashes.get(k) != ref_table_hashes.get(k)]
            raise RuntimeError(f"Unintended table mutation in {dst_geomdb}: {diff}")

        os.replace(tmp_db, dst_geomdb)
    finally:
        if tmp_db.exists():
            try:
                tmp_db.unlink()
            except OSError:
                pass

    clearances = compute_analytical_clearances(
        sct_interface_posz=sct_interface_posz,
        emul_fn04_posz=emul_fn04_posz,
        calonu_posz=calonu_posz,
        vetonu_posz=vetonu_posz,
    )
    return {
        "path": str(dst_geomdb),
        "size_bytes": int(dst_geomdb.stat().st_size),
        "sha256": file_sha256(dst_geomdb),
        "verified_rows": verified_rows,
        "clearances": clearances,
        "n_tables_verified_identical": len(new_table_hashes),
        "zero_schema_drift": True,
    }


def stage_geomdb(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    geomdb_dir = out_dir / "geomdb"
    geomdb_dir.mkdir(parents=True, exist_ok=True)
    src_geomdb = Path(args.cvmfs_geomdb).resolve()

    p1_entries: dict[str, Any] = {}
    for tag, dz in S235_DZ_GRID:
        dst = geomdb_dir / f"geomDB_dz_{tag}.sqlite"
        rec = build_patched_geomdb_custom(
            src_geomdb,
            dst,
            sct_interface_posz=NOMINAL_INTERFACE_POSZ_MM + float(dz),
        )
        p1_entries[tag] = rec
        print(
            f"[s235_geomdb] P1 {tag:6s} dz={dz:+8.3f} mm -> "
            f"z_IFT={rec['clearances']['z_ift_mm']:+10.4f} mm PASS"
        )

    g4_entries: dict[str, Any] = {}
    for spec in S235_G4_GEOMDB_SPECS:
        dst = geomdb_dir / spec.filename
        rec = build_patched_geomdb_custom(
            src_geomdb,
            dst,
            sct_interface_posz=spec.sct_interface_posz,
            emul_fn04_posz=spec.emul_fn04_posz,
            emul_fn03_posz=spec.emul_fn03_posz,
            calonu_posz=spec.calonu_posz,
            vetonu_posz=spec.vetonu_posz,
        )
        cl = rec["clearances"]
        if bool(cl["overlap_free_fn04"]) != bool(spec.expected_overlap_free_fn04):
            raise RuntimeError(
                f"Analytical clearance mismatch for {spec.name}: "
                f"got overlap_free={cl['overlap_free_fn04']}, expected={spec.expected_overlap_free_fn04}"
            )
        rec["spec_name"] = spec.name
        rec["description"] = spec.description
        g4_entries[spec.name] = rec
        print(
            f"[s235_geomdb] G4 {spec.name:20s} | Tr->VN={cl['gap_trench_to_vetonu_mm']:+6.2f} "
            f"VN->Em={cl['gap_vetonu_to_emul_fn04_mm']:+6.2f} "
            f"Em->IFT={cl['gap_emul_fn04_to_ift_outer_mm']:+6.2f} mm | "
            f"overlap_free={cl['overlap_free_fn04']}"
        )

    manifest = {
        "schema_version": "s235_geomdb_manifest_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_geomdb": str(src_geomdb),
        "source_sha256": file_sha256(src_geomdb),
        "nominal_z_ift_mm": NOMINAL_Z_IFT_MM,
        "p1_dz_entries": p1_entries,
        "g4_overlap_entries": g4_entries,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(geomdb_dir / "s235_geomdb_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 8. Stage 3 (`--stage matmaps`): `FASERNU-04` (24) & `FASERNU-05` (25) Mode-1 Maps
# ---------------------------------------------------------------------------

def _make_2x2_slab_entry(
    *,
    volume: int,
    layer: int,
    sensitive: int,
    beam_x_mm: float,
    half_x_mm: float,
    half_y_mm: float,
    material_vec5: Sequence[float],
    thickness_mm: float,
) -> dict[str, Any]:
    cell = {
        "material": [float(x) for x in material_vec5],
        "thickness": float(thickness_mm),
    }
    return {
        "layer": int(layer),
        "sensitive": int(sensitive),
        "value": {
            "material": {
                "binUtility": {
                    "binningdata": [
                        {
                            "bins": 2,
                            "max": float(half_x_mm),
                            "min": -float(half_x_mm),
                            "option": "open",
                            "type": "equidistant",
                            "value": "binX",
                        },
                        {
                            "bins": 2,
                            "max": float(half_y_mm),
                            "min": -float(half_y_mm),
                            "option": "open",
                            "type": "equidistant",
                            "value": "binY",
                        },
                    ],
                    "transform": {
                        "rotation": list(ROTATED_ROWMAJOR_MATRIX),
                        "translation": [float(beam_x_mm), 0.0, 0.0],
                    },
                },
                "data": [
                    [copy.deepcopy(cell), copy.deepcopy(cell)],
                    [copy.deepcopy(cell), copy.deepcopy(cell)],
                ],
                "mapMaterial": True,
                "mappingType": "Default",
                "type": "binned",
            }
        },
        "volume": int(volume),
    }


def build_fasernu04_matmap_dict(base_doc: Mapping[str, Any], dz_geo_mm: float) -> dict[str, Any]:
    doc = copy.deepcopy(dict(base_doc))
    entries = doc["Surfaces"]["entries"]
    if len(entries) != 24:
        raise RuntimeError(f"Expected 24 entries in base FASERNU-04 material map, got {len(entries)}")
    shifted_layers: list[int] = []
    dz = float(dz_geo_mm)
    for ent in entries:
        if ent.get("volume") == 2 and ent.get("approach") == 1 and ent.get("layer") in (2, 4, 6):
            tr = ent["value"]["material"]["binUtility"]["transform"]["translation"]
            tr[0] = float(tr[0]) + dz
            shifted_layers.append(int(ent["layer"]))
    if sorted(shifted_layers) != [2, 4, 6]:
        raise RuntimeError(f"Expected to shift vol=2 layers [2,4,6], shifted {shifted_layers}")
    return doc


def build_fasernu05_matmap_dict(base_doc: Mapping[str, Any], dz_geo_mm: float) -> dict[str, Any]:
    doc = copy.deepcopy(dict(base_doc))
    orig_entries = doc["Surfaces"]["entries"]
    if len(orig_entries) != 24:
        raise RuntimeError(f"Expected 24 entries in base FASERNU-04 material map, got {len(orig_entries)}")
    dz = float(dz_geo_mm)
    new_entries: list[dict[str, Any]] = []
    shifted_layers: list[int] = []
    saw_vol9 = False
    for ent in orig_entries:
        vol = int(ent["volume"])
        if vol == 2 and ent.get("approach") == 1 and ent.get("layer") in (2, 4, 6):
            tr = ent["value"]["material"]["binUtility"]["transform"]["translation"]
            tr[0] = float(tr[0]) + dz
            shifted_layers.append(int(ent["layer"]))
            new_entries.append(ent)
        elif vol == 9:
            saw_vol9 = True
            new_entries.append(
                _make_2x2_slab_entry(
                    volume=9, layer=2, sensitive=1,
                    beam_x_mm=FASERNU05_WOLFRAM_Z_MM,
                    half_x_mm=FASERNU05_WOLFRAM_HALF_XY_MM,
                    half_y_mm=FASERNU05_WOLFRAM_HALF_XY_MM,
                    material_vec5=FASERNU05_WOLFRAM_MATERIAL,
                    thickness_mm=FASERNU05_WOLFRAM_THICKNESS_MM,
                )
            )
            new_entries.append(
                _make_2x2_slab_entry(
                    volume=10, layer=2, sensitive=1,
                    beam_x_mm=FASERNU05_GRAPHITE_Z_MM,
                    half_x_mm=FASERNU05_GRAPHITE_HALF_XY_MM,
                    half_y_mm=FASERNU05_GRAPHITE_HALF_XY_MM,
                    material_vec5=FASERNU05_GRAPHITE_MATERIAL,
                    thickness_mm=FASERNU05_GRAPHITE_THICKNESS_MM,
                )
            )
        elif vol >= 11:
            ent["volume"] = vol + 1
            new_entries.append(ent)
        else:
            new_entries.append(ent)

    if not saw_vol9 or sorted(shifted_layers) != [2, 4, 6] or len(new_entries) != 25:
        raise RuntimeError(
            f"FASERNU-05 build invariant failed: saw_vol9={saw_vol9}, shifted={shifted_layers}, n={len(new_entries)}"
        )
    si_vols = sorted({int(e["volume"]) for e in new_entries if e.get("approach") == 1})
    if si_vols != [2, 26, 28, 30]:
        raise RuntimeError(f"Unexpected FASERNU-05 silicon volumes: {si_vols}")
    doc["Surfaces"]["entries"] = new_entries
    return doc


def _load_official_verify_material_map_frame(
    calypso_install: Path | None = None,
    calypso_source: Path | None = None,
):
    candidates: list[Path] = []
    if calypso_install is not None:
        candidates.append(calypso_install / "python" / "FaserActsGeometry" / "RotatedMaterialMap.py")
    if calypso_source is not None:
        candidates.append(
            calypso_source / "Tracking" / "Acts" / "FaserActsGeometry" / "python" / "RotatedMaterialMap.py"
        )
    for cand in candidates:
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_s235_rotated_matmap", str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "verifyMaterialMapFrame"):
                    return mod.verifyMaterialMapFrame, str(cand)
    return None, None


def validate_matmap_file(
    path: Path,
    *,
    expected_surfaces: int,
    expected_si_vols: Sequence[int],
    dz_geo_mm: float,
    calypso_install: Path | None = DEFAULT_CALYPSO_92EDAF0D_INSTALL,
    calypso_source: Path | None = DEFAULT_CALYPSO_SOURCE,
) -> dict[str, Any]:
    raw_head = path.read_bytes()[:4]
    if raw_head[:2] == b"\x1f\x8b" or not raw_head.lstrip().startswith(b"{"):
        raise RuntimeError(f"Material map must be uncompressed JSON: {path}")

    verify_fn, verify_src = _load_official_verify_material_map_frame(calypso_install, calypso_source)
    if verify_fn is None:
        raise RuntimeError("FAIL-CLOSED MATMAP AUDIT: RotatedMaterialMap.verifyMaterialMapFrame missing")
    verify_fn(str(path), geometry_rotation=True)

    doc = json.loads(path.read_text(encoding="utf-8"))
    entries = doc["Surfaces"]["entries"]
    if len(entries) != int(expected_surfaces):
        raise RuntimeError(f"{path}: expected {expected_surfaces} surfaces, got {len(entries)}")
    si_vols = sorted({int(e["volume"]) for e in entries if e.get("approach") == 1})
    if si_vols != sorted(int(v) for v in expected_si_vols):
        raise RuntimeError(f"{path}: silicon volumes {si_vols} != {list(expected_si_vols)}")

    st0_beams: dict[int, float] = {}
    rad_x0_by_vol: dict[int, float] = {}
    rad_beam_by_vol: dict[int, float] = {}
    for ent in entries:
        tr = ent["value"]["material"]["binUtility"]["transform"]
        rot = tr.get("rotation")
        if not (isinstance(rot, list) and len(rot) == 9 and np.allclose(rot, ROTATED_ROWMAJOR_MATRIX, atol=1e-6)):
            raise RuntimeError(f"{path}: entry vol={ent.get('volume')} not rotated_rowmajor!")
        tx = float(tr["translation"][0])
        tz = float(tr["translation"][2])
        if math.hypot(tx, tz) > 1.0 and abs(tx) <= abs(tz):
            raise RuntimeError(f"{path}: half-rotated translation {tr['translation']}")
        if ent.get("volume") == 2 and ent.get("approach") == 1:
            st0_beams[int(ent["layer"])] = tx
        if ent.get("volume") in (9, 10) and ent.get("sensitive") == 1:
            cell = ent["value"]["material"]["data"][0][0]
            rad_x0_by_vol[int(ent["volume"])] = float(cell["thickness"]) / float(cell["material"][0])
            rad_beam_by_vol[int(ent["volume"])] = tx

    if sorted(st0_beams.keys()) != [2, 4, 6]:
        raise RuntimeError(f"{path}: missing Station-0 layers: {st0_beams}")

    max_beam_err = 0.0
    for lay, nom_b in zip((2, 4, 6), NOMINAL_ACTS_ST0_APP1_BEAM_MM):
        exp_b = nom_b + float(dz_geo_mm)
        max_beam_err = max(max_beam_err, abs(st0_beams[lay] - exp_b))
    if max_beam_err >= 1.0e-6:
        raise RuntimeError(f"{path}: Station-0 app=1 beam error {max_beam_err:.3e} mm >= 1e-6 mm")

    for margin_mm in (2.0, 7.0):
        max_d = max(
            abs((nom_b + float(dz_geo_mm) + margin_mm) - st0_beams[lay])
            for lay, nom_b in zip((2, 4, 6), NOMINAL_ACTS_ST0_APP1_BEAM_MM)
        )
        if max_d > ACTS_BEAM_COORD_TOL_MM:
            raise RuntimeError(f"{path}: Mode-1 |deltaBeam|={max_d:.4f} mm exceeds {ACTS_BEAM_COORD_TOL_MM} mm")

    if int(expected_surfaces) == 25:
        if 9 not in rad_beam_by_vol or 10 not in rad_beam_by_vol:
            raise RuntimeError(f"{path}: FASERNU-05 missing vol=9/10 passive slabs")
        if abs(rad_beam_by_vol[9] - FASERNU05_WOLFRAM_Z_MM) > 1.0e-6 or abs(rad_beam_by_vol[10] - FASERNU05_GRAPHITE_Z_MM) > 1.0e-6:
            raise RuntimeError(f"{path}: FASERNU-05 radiator z mismatch: {rad_beam_by_vol}")

    return {
        "path": str(path),
        "n_surfaces": len(entries),
        "silicon_volumes": si_vols,
        "dz_geo_mm": float(dz_geo_mm),
        "st0_app1_beam_mm": [st0_beams[2], st0_beams[4], st0_beams[6]],
        "max_beam_err_mm": max_beam_err,
        "radiator_total_x0": float(sum(rad_x0_by_vol.values())),
        "verify_source": verify_src,
        "pass_mode1": True,
    }


def stage_matmaps(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    mat_dir = out_dir / "matmaps"
    mat_dir.mkdir(parents=True, exist_ok=True)
    ref_map = Path(args.ref_matmap_fasernu04).resolve()
    if not ref_map.is_file():
        raise FileNotFoundError(f"Reference FASERNU-04 material map missing: {ref_map}")

    base_doc = json.loads(ref_map.read_text(encoding="utf-8"))
    fn04_rep: dict[str, Any] = {}
    fn05_rep: dict[str, Any] = {}

    for tag, dz in S235_DZ_GRID:
        doc04 = build_fasernu04_matmap_dict(base_doc, dz)
        p04 = mat_dir / f"matmap_fasernu04_dz_{tag}.json"
        write_text_atomic(p04, json.dumps(doc04, separators=(",", ":"), allow_nan=False) + "\n")
        fn04_rep[tag] = validate_matmap_file(
            p04, expected_surfaces=24, expected_si_vols=[2, 25, 27, 29],
            dz_geo_mm=dz, calypso_install=Path(args.calypso_install),
            calypso_source=Path(args.calypso_source),
        )

        doc05 = build_fasernu05_matmap_dict(base_doc, dz)
        p05 = mat_dir / f"matmap_fasernu05_dz_{tag}.json"
        write_text_atomic(p05, json.dumps(doc05, separators=(",", ":"), allow_nan=False) + "\n")
        fn05_rep[tag] = validate_matmap_file(
            p05, expected_surfaces=25, expected_si_vols=[2, 26, 28, 30],
            dz_geo_mm=dz, calypso_install=Path(args.calypso_install),
            calypso_source=Path(args.calypso_source),
        )
        print(
            f"[s235_matmaps] {tag:6s} dz={dz:+8.3f} mm -> "
            f"FN04(24, err={fn04_rep[tag]['max_beam_err_mm']:.1e}) & "
            f"FN05(25, err={fn05_rep[tag]['max_beam_err_mm']:.1e}) PASS"
        )

    report = {
        "schema_version": "s235_matmaps_build_report_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_map": str(ref_map),
        "fasernu04": fn04_rep,
        "fasernu05": fn05_rep,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(mat_dir / "matmaps_build_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 9. Env C Athena Drivers (`WriteAlignmentAlg` & 192-Wafer `SiDetectorElement` Probe)
# ---------------------------------------------------------------------------

def _read_pool_pyroot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """Read `ConditionsContainerAlignableTransform_p1` via PyROOT inside stock `92edaf0d` Env C."""
    assert_clean_env_c_92edaf0d()
    import ROOT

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
                folder_map[int(ids[j])] = se3_from_pool_row12(
                    [float(tr[12 * j + k]) for k in range(12)]
                )
        out[tname] = folder_map
    f.Close()
    return out


def _extract_side0_mod_tf_by_tuple(
    geom_probe: Mapping[str, Any],
) -> dict[tuple[int, int, int, int], np.ndarray]:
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


def _write_era_alignment_driver_92edaf0d(
    script_path: Path,
    *,
    constants_json: Path,
    out_pool_name: str,
    out_db_name: str,
    cond_tag: str,
    run_start: int,
    run_end: int,
    dbname: str = COOL_DB_DATA,
    faser_version: str = "FASERNU-04",
) -> None:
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
        cf.GeoModel.FaserVersion = {faser_version!r}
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


def _write_geomodel_probe_driver_92edaf0d(
    script_path: Path,
    out_json: Path,
    *,
    calypso_install: Path = DEFAULT_CALYPSO_92EDAF0D_INSTALL,
    run_number: int = 16661,
    is_mc: bool = False,
    global_tag: str = "OFLCOND-FASER-06",
    align_sqlite: Path | None = None,
    align_catalog: Path | None = None,
    use_cond_store: bool = True,
) -> None:
    use_sqlite = (align_sqlite is not None) and (align_catalog is not None)
    db_inst = COOL_DB_MC if is_mc else COOL_DB_DATA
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
        #include <sstream>
        #include <string>

        int s235_dump_geomodel_probe(const char* out_json_path, bool use_cond_store, unsigned int run_number) {{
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

                const Amg::Transform3D tf = elem->transform();
                const Amg::Transform3D defTf = elem->defTransform();
                const Amg::Vector3D c = elem->center();
                const Amg::Vector3D u_ax = elem->phiAxis();
                const Amg::Vector3D v_ax = elem->etaAxis();
                const Amg::Vector3D n_ax = elem->normal();

                if (!first_w) wafers_ss << ",\\n";
                first_w = false;
                wafers_ss << "    {{\\"wafer_hash\\":" << wh
                          << ",\\"station\\":" << st << ",\\"layer\\":" << ly
                          << ",\\"phi\\":" << phi << ",\\"eta\\":" << eta << ",\\"side\\":" << side
                          << ",\\"center\\":[" << c.x() << "," << c.y() << "," << c.z() << "]"
                          << ",\\"u_hat\\":[" << u_ax.x() << "," << u_ax.y() << "," << u_ax.z() << "]"
                          << ",\\"v_hat\\":[" << v_ax.x() << "," << v_ax.y() << "," << v_ax.z() << "]"
                          << ",\\"n_hat\\":[" << n_ax.x() << "," << n_ax.y() << "," << n_ax.z() << "]"
                          << ",\\"transform_3x4\\":";
                write_tf3x4(wafers_ss, tf);
                wafers_ss << ",\\"def_transform_3x4\\":";
                write_tf3x4(wafers_ss, defTf);
                wafers_ss << "}}";
            }}

            const std::string out_s(out_json_path);
            const std::string tmp_s = out_s + ".s235.tmp";
            std::ofstream ofs(tmp_s.c_str(), std::ios::out | std::ios::trunc);
            if (!ofs.is_open()) return 20;
            ofs << "{{\\n  \\"run_number\\": " << run_number
                << ",\\n  \\"wafer_frames\\": [\\n" << wafers_ss.str() << "\\n  ]\\n}}\\n";
            ofs.close();
            if (!ofs) return 21;
            if (std::rename(tmp_s.c_str(), out_s.c_str()) != 0) return 22;
            return 0;
        }}
        '''

        class S235GeoProbeAlg(PyAthena.Alg):
            def __init__(self, name="S235GeoProbeAlg", use_cond_store=False):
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
                        raise RuntimeError("Cling failed to compile s235_dump_geomodel_probe!")
                    _CPP_PROBE_DECLARED = True
                rc = int(ROOT.s235_dump_geomodel_probe({str(out_json)!r}, self._use_cond_store, {int(run_number)}))
                if rc != 0:
                    raise RuntimeError(f"s235_dump_geomodel_probe failed with rc={{rc}}")
                return PyAthena.StatusCode.Success

        cf = initConfigFlags()
        cf.Input.Files = []
        cf.Input.isMC = {bool(is_mc)!r}
        cf.Input.MCCampaign = Campaign.Unknown
        cf.Input.ProjectName = "mc24_faser" if {bool(is_mc)!r} else "data24_faser"
        cf.Input.RunNumbers = [{int(run_number)}]
        cf.Input.TimeStamps = [1700000000]
        cf.Input.LumiBlockNumbers = [1]
        cf.GeoModel.FaserVersion = "FASERNU-04"
        cf.IOVDb.GlobalTag = {global_tag!r}
        cf.IOVDb.DatabaseInstance = {db_inst!r}
        cf.GeoModel.Align.Disable = {bool(not use_cond_store)!r}
        {"cf.IOVDb.SqliteInput = " + repr(str(align_sqlite)) if use_sqlite else ""}
        {'cf.IOVDb.SqliteFolders = ("/Tracker/Align",)' if use_sqlite else ""}
        cf.lock()

        acc = MainServicesCfg(cf)
        acc.merge(McEventSelectorCfg(cf))
        acc.merge(FaserGeometryCfg(cf))
        if {bool(use_cond_store)!r}:
            from AthenaPoolCnvSvc.PoolCommonConfig import AthenaPoolCnvSvcCfg
            acc.merge(AthenaPoolCnvSvcCfg(cf))
            iov_svc = acc.getService("IOVDbSvc")
            iov_svc.forceRunNumber = {int(run_number)}
            replica_svc = acc.getService("DBReplicaSvc")
            replica_svc.COOLSQLiteVetoPattern = ""
            replica_svc.UseCOOLSQLite = True
            replica_svc.UseCOOLFrontier = False
            replica_svc.UseGeomSQLite = True
            if {bool(use_sqlite)!r}:
                pool_svc = acc.getService("PoolSvc")
                cat_uri = "xmlcatalog_file:" + {repr(str(align_catalog)) if use_sqlite else '""'}
                if cat_uri not in pool_svc.ReadCatalog:
                    pool_svc.ReadCatalog = list(pool_svc.ReadCatalog) + [cat_uri]
        acc.foreach_component("*").OutputLevel = WARNING
        acc.addEventAlgo(S235GeoProbeAlg(use_cond_store={bool(use_cond_store)!r}), sequenceName="AthAlgSeq")
        sys.exit(int(acc.run(maxEvents=1).isFailure()))
    """)
    write_text_atomic(script_path, code)


def _merge_pool_catalogs(catalog_entries: list[tuple[Path, Path]], out_catalog: Path) -> dict[str, str]:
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
    dbname: str,
    cond_tag: str,
    expected_run_bounds: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        nodes = cur.execute(f"SELECT NODE_ID, NODE_FULLPATH FROM {dbname}_NODES").fetchall()
        nid_list = [r[0] for r in nodes if r[1] == COOL_FOLDER]
        if not nid_list:
            raise RuntimeError(f"COOL DB {db_path} missing folder {COOL_FOLDER} in {dbname}!")
        nid = nid_list[0]
        all_tags = cur.execute(
            f"SELECT TAG_ID, TAG_NAME FROM {dbname}_TAGS WHERE NODE_ID=? ORDER BY TAG_ID",
            (nid,),
        ).fetchall()
        if len(all_tags) != 1 or str(all_tags[0][1]) != cond_tag:
            raise RuntimeError(f"COOL DB {db_path} must have 1 tag {cond_tag!r}, got {all_tags}")
        tid = all_tags[0][0]
        iov_tbl = f"{dbname}_F{nid:04d}_IOVS"
        rows = cur.execute(
            f"SELECT CHANNEL_ID, IOV_SINCE, IOV_UNTIL, PoolRef FROM {iov_tbl} "
            "WHERE USER_TAG_ID=? ORDER BY IOV_SINCE, CHANNEL_ID",
            (tid,),
        ).fetchall()
    finally:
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
        raise RuntimeError(f"COOL DB {db_path}: {len(iov_list)} IOVs vs {len(expected_guids)} GUIDs")
    if {e["guid"] for e in iov_list} != {g.upper() for g in expected_guids.values()}:
        raise RuntimeError(f"COOL DB GUID mismatch in {db_path}!")
    for i in range(len(iov_list) - 1):
        if iov_list[i]["run_end"] != iov_list[i + 1]["run_start"]:
            raise RuntimeError(f"Non-contiguous IOV boundary: {iov_list[i]} vs {iov_list[i + 1]}")
    got_bounds = [(e["run_start"], e["run_end"]) for e in iov_list]
    if got_bounds != list(expected_run_bounds):
        raise RuntimeError(f"IOV bounds mismatch: got={got_bounds} vs expected={list(expected_run_bounds)}")
    return {"dbname": dbname, "tag": cond_tag, "n_tags": 1, "n_iovs": len(iov_list), "iovs": iov_list}


def _constants_from_targets(
    expected_planes: Mapping[int, np.ndarray],
    expected_modules: Mapping[str, Mapping[int, np.ndarray]],
    *,
    geom_probe: Mapping[str, Any],
    dz_geo_mm: float,
) -> dict[str, list[float]]:
    """
    Map target global plane transforms & local module transforms to exact
    `TrackerAlignDBTool::createDB()` `AlignmentConstants` by unconjugating
    Station-0 planes around `z_elem0(dz_geo) = z_elem0_nom + dz_geo_mm`!
    """
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}

    constants: dict[str, list[float]] = {
        "0": [0.0] * 6, "1": [0.0] * 6, "2": [0.0] * 6, "3": [0.0] * 6,
    }
    for pid, pinfo in sorted(plane_id_map.items()):
        st = int(pinfo["station"])
        pkey = str(pinfo["key"])
        ze_shifted = z_elem0[pkey] + (float(dz_geo_mm) if st == 0 else 0.0)
        G_t = expected_planes.get(pid, np.eye(4, dtype=np.float64))
        constants[pkey] = list(params_from_se3(unconjugate_z(G_t, ze_shifted)))

    for mid, minfo in sorted(module_id_map.items()):
        st = int(minfo["station"])
        ly = int(minfo["layer"])
        mkey = str(minfo["key"])
        fname = FOLDER_BY_ST_LY[(st, ly)]
        M_mod = expected_modules.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
        constants[mkey] = list(params_from_se3(M_mod))

    return constants


def _build_one_cool_bundle_env_c(
    bundle_dir: Path,
    *,
    bundle_name: str,
    db_filename: str,
    catalog_filename: str,
    cond_tag: str,
    dbname: str,
    dz_geo_mm: float,
    geomdb_path: Path | None,
    geom_probe: Mapping[str, Any],
    iov_specs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build one COOL SQLite bundle + POOL files + PoolFileCatalog.xml in Env C."""
    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix=f"s235_cool_{bundle_name}_", dir=str(bundle_dir)))
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    try:
        era_dbs: list[tuple[str, Path]] = []
        catalog_entries: list[tuple[Path, Path]] = []
        written_pools: list[str] = []
        iov_reports: dict[str, Any] = {}
        global_max_err = 0.0

        for spec in iov_specs:
            ekey = str(spec["key"])
            run_start = int(spec["run_start"])
            run_end = int(spec["run_end"])
            out_pool_name = str(spec["out_pool"])
            exp_planes: dict[int, np.ndarray] = spec["expected_planes"]
            exp_modules: dict[str, dict[int, np.ndarray]] = spec["expected_modules"]

            constants = _constants_from_targets(
                exp_planes, exp_modules, geom_probe=geom_probe, dz_geo_mm=dz_geo_mm
            )
            ework = work_root / f"iov_{ekey}"
            ework.mkdir(parents=True, exist_ok=True)
            _stage_geomdb_in_cwd(ework, geomdb_path, dz_geo_mm)

            cjson = ework / f"constants_{ekey}.json"
            write_json_atomic(cjson, constants)
            drv = ework / f"write_{ekey}.py"
            db_part = f"{bundle_name}_{ekey}_part.db"
            _write_era_alignment_driver_92edaf0d(
                drv,
                constants_json=cjson,
                out_pool_name=out_pool_name,
                out_db_name=db_part,
                cond_tag=cond_tag,
                run_start=run_start,
                run_end=run_end,
                dbname=dbname,
            )
            proc = subprocess.run([sys.executable, str(drv)], cwd=ework, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"WriteAlignmentAlg failed [{bundle_name}/{ekey}]:\n"
                    f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
                )

            built_pool = ework / out_pool_name
            built_db = ework / db_part
            built_cat = ework / "PoolFileCatalog.xml"
            rebuilt = _read_pool_pyroot(built_pool)

            max_err_st = 0.0
            for _sid, M_st in rebuilt.get("/Tracker/Align/Stations", {}).items():
                max_err_st = max(max_err_st, float(np.max(np.abs(M_st - np.eye(4, dtype=np.float64)))))

            max_err_st0 = 0.0
            max_err_st123 = 0.0
            max_err_mod = 0.0
            reb_p = rebuilt.get("/Tracker/Align/Planes", {})
            for pid, M_exp in exp_planes.items():
                err = float(np.max(np.abs(reb_p[pid] - M_exp)))
                if int(plane_id_map[pid]["station"]) == 0:
                    max_err_st0 = max(max_err_st0, err)
                else:
                    max_err_st123 = max(max_err_st123, err)
            for fname, mmap in exp_modules.items():
                reb_m = rebuilt.get(fname, {})
                for mid, M_exp in mmap.items():
                    max_err_mod = max(max_err_mod, float(np.max(np.abs(reb_m[mid] - M_exp))))

            max_here = max(max_err_st, max_err_st0, max_err_st123, max_err_mod)
            global_max_err = max(global_max_err, max_here)
            if max_here >= 1.0e-11:
                raise RuntimeError(
                    f"[{bundle_name}/{ekey}] POOL matrix verification FAILED: "
                    f"st={max_err_st:.2e}, st0={max_err_st0:.2e}, st123={max_err_st123:.2e}, mod={max_err_mod:.2e}"
                )

            final_pool = bundle_dir / out_pool_name
            copy_file_atomic(built_pool, final_pool)
            written_pools.append(str(final_pool))
            era_dbs.append((ekey, built_db))
            catalog_entries.append((built_cat, final_pool))
            iov_reports[ekey] = {
                "run_iov": [run_start, run_end],
                "out_pool": str(final_pool),
                "max_err_st0_planes": max_err_st0,
                "max_err_st123_planes": max_err_st123,
                "max_err_modules": max_err_mod,
                "ift_plane_constants_local": {
                    "00": constants["00"], "01": constants["01"], "02": constants["02"],
                },
            }

        merged_db_tmp = work_root / f"{db_filename}.s235.tmp"
        for idx, (ekey, edb) in enumerate(era_dbs):
            cmd = [
                "AtlCoolCopy",
                f"sqlite://;schema={edb};dbname={dbname}",
                f"sqlite://;schema={merged_db_tmp};dbname={dbname}",
            ]
            if idx == 0:
                cmd.append("-c")
            cmd.extend(["-fnp", "-t", cond_tag, "-ot", cond_tag, "-eh"])
            proc = subprocess.run(cmd, cwd=work_root, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"AtlCoolCopy failed [{bundle_name}/{ekey}]:\n"
                    f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
                )

        final_cat = bundle_dir / catalog_filename
        guids = _merge_pool_catalogs(catalog_entries, final_cat)
        cool_v = _verify_sqlite_cool_db(
            merged_db_tmp,
            guids,
            dbname=dbname,
            cond_tag=cond_tag,
            expected_run_bounds=[(int(s["run_start"]), int(s["run_end"])) for s in iov_specs],
        )
        final_db = bundle_dir / db_filename
        copy_file_atomic(merged_db_tmp, final_db)

        report_path = bundle_dir / "build_report.json"
        report = {
            "schema_version": "s235_cool_bundle_report_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "bundle_name": bundle_name,
            "bundle_dir": str(bundle_dir),
            "db": str(final_db),
            "cool_db": str(final_db),
            "catalog": str(final_cat),
            "pool_catalog": str(final_cat),
            "pools": written_pools,
            "dbname": dbname,
            "folder": COOL_FOLDER,
            "cond_tag": cond_tag,
            "tag": cond_tag,
            "dz_geo_mm": float(dz_geo_mm),
            "geomdb_used": str(geomdb_path) if geomdb_path is not None else None,
            "guids": guids,
            "max_pool_matrix_err": global_max_err,
            "sqlite_verification": cool_v,
            "iovs": iov_reports,
            "report_json": str(report_path),
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
        }
        write_json_atomic(report_path, report)
        print(
            f"[s235_cool] {bundle_name:34s} dz={dz_geo_mm:+8.3f} mm -> "
            f"{final_db.name} (n_iov={len(iov_specs)}, max_err={global_max_err:.2e}) PASS"
        )
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. Pose Builders & Track-2 Shared Importable API (`build_cool_bundle_from_params`)
# ---------------------------------------------------------------------------

def build_s235_rigid5_ift_pose_at_m27(
    spec: EraSpec,
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    era_fit: Mapping[str, Any],
    extra_rigid_delta_6: Sequence[float] | None = None,
) -> tuple[dict[int, np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """
    Construct the canonical Stage 235 `TRACKER-ALIGN-S235-RIGID5` Station-0 pose at
    `dz_geo_ref = -27.000 mm` (`z_pivot = -1887.150 mm`):
      1. Start from stripped S233 base pose with `tz = 0` at nominal `z_elem0`,
         re-conjugated via Formula B to `dz_geo = -27.000 mm`.
      2. Compose station-rigid 5-DOF update `delta_alpha_5dof_rigid_at_m27` (plus optional
         `extra_rigid_delta_6` for Scheme C' or Exp 2B iterations!) around `z_pivot = -1887.150 mm`.
      3. Apply exact stagger compensation and full 24-module local constants (`mod_du_mm_applied`,
         `mod_dgamma_rad_applied`, explicitly including `2022` 24-module EB refresh!).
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

    alpha_s233_z0 = [float(v) for v in era_fit["s233_alpha_base_zero_tz"]]
    layer_dy = [float(v) for v in era_fit.get("layer_dy_mm_applied", [0.0, 0.0, 0.0])]
    layer_rz = [float(v) for v in era_fit.get("layer_rz_rad_applied", [0.0, 0.0, 0.0])]
    mod_du = {int(k): float(v) for k, v in era_fit.get("mod_du_mm_applied", {}).items()}
    mod_dg = {int(k): float(v) for k, v in era_fit.get("mod_dgamma_rad_applied", {}).items()}

    G_raw_by_ly: dict[int, np.ndarray] = {}
    G_nom_by_ly: dict[int, np.ndarray] = {}
    for ly in (0, 1, 2):
        pid = plane_id_by_ly[ly]
        ze = z_elem0[f"0{ly}"]
        G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
        G_base = (
            strip_ift_tilt_to_s1_at_z(G_raw, ze, rx_s1, ry_s1, zero_tz=True)
            if spec.strip_base_ift_tilt
            else conjugate_z(
                se3_from_params(*(*params_from_se3(unconjugate_z(G_raw, ze))[:2], 0.0, *params_from_se3(unconjugate_z(G_raw, ze))[3:])),
                ze,
            )
        )
        a_ly = [
            alpha_s233_z0[0],
            alpha_s233_z0[1] + layer_dy[ly],
            0.0,
            alpha_s233_z0[3],
            alpha_s233_z0[4],
            alpha_s233_z0[5] + layer_rz[ly],
        ]
        G_raw_by_ly[ly] = G_raw
        G_nom_by_ly[ly] = compose_additive_plane_delta(G_base, a_ly, ze)

    # Shift base pose via Formula B to dz_geo_ref = -27.000 mm
    G_m27_by_ly = {
        ly: reconjugate_plane_pure_dz_shift(G_nom_by_ly[ly], S235_DZ_GEO_REF_MM, 0.0, S235_DZ_GEO_REF_MM)
        for ly in (0, 1, 2)
    }

    # Compose Stage 235 station-rigid 5-DOF update around z_pivot_ref = -1887.150 mm
    z_piv_m27 = NOMINAL_Z_IFT_MM + S235_DZ_GEO_REF_MM
    delta_rigid = [float(v) for v in era_fit.get("delta_alpha_5dof_rigid_at_m27", [0.0] * 6)]
    if any(abs(v) > 1.0e-15 for v in delta_rigid):
        G_m27_by_ly = compose_rigid_se3_update(G_m27_by_ly, delta_rigid, z_piv_m27)
    if extra_rigid_delta_6 is not None and any(abs(float(v)) > 1.0e-15 for v in extra_rigid_delta_6):
        G_m27_by_ly = compose_rigid_se3_update(G_m27_by_ly, extra_rigid_delta_6, z_piv_m27)

    # Compute local module transforms L_mod (invariant under Formula A/B longitudinal translations!):
    # CRITICAL: Compensate stagger ONLY against pre-delta_rigid `G_nom_by_ly[ly]` (which `delta_rigid`
    # was fitted on top of!), NEVER against post-delta_rigid `G_equiv_nom_by_ly[ly]` (which would
    # cancel rigid station rotation on staggered modules!). Apply S233 base mod24 on `G_nom_by_ly[ly]`
    # and S235 EB refresh delta on `G_equiv_nom_by_ly[ly]`.
    G_equiv_nom_by_ly = {
        ly: reconjugate_plane_pure_dz_shift(G_m27_by_ly[ly], -S235_DZ_GEO_REF_MM, S235_DZ_GEO_REF_MM, 0.0)
        for ly in (0, 1, 2)
    }
    has_split_mod = ("s233_mod_du_mm_base" in era_fit) and ("mod24_eb_delta_du_mm" in era_fit)
    base_mod_du = {int(k): float(v) for k, v in era_fit.get("s233_mod_du_mm_base", mod_du).items()}
    base_mod_dg = {int(k): float(v) for k, v in era_fit.get("s233_mod_dgamma_rad_base", mod_dg).items()}
    eb_delta_du = (
        {int(k): float(v) for k, v in era_fit.get("mod24_eb_delta_du_mm", {}).items()}
        if (has_split_mod and bool(era_fit.get("mod24_eb_delta_applied", False)))
        else {}
    )
    eb_delta_dg = (
        {int(k): float(v) for k, v in era_fit.get("mod24_eb_delta_dgamma_rad", {}).items()}
        if (has_split_mod and bool(era_fit.get("mod24_eb_delta_applied", False)))
        else {}
    )
    L_target_by_tuple: dict[tuple[int, int, int], np.ndarray] = {}
    for (ly, phi, eta), mid in mod_id_by_tuple.items():
        imod = phi + (4 if eta < 0 else 0)
        m_idx = 8 * ly + imod
        fname = FOLDER_BY_ST_LY[(0, ly)]
        T_mod_nom = side0_mod_tf[(0, ly, phi, eta)]
        L_raw = ift_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
        L_curr = compensate_ift_module_stagger(
            G_nom_by_ly[ly], G_raw_by_ly[ly], T_mod_nom, L_raw, z_elem0[f"0{ly}"]
        )
        du_b = float(base_mod_du.get(m_idx, 0.0))
        dg_b = float(base_mod_dg.get(m_idx, 0.0))
        L_curr = apply_global_module_delta_to_local(L_curr, G_nom_by_ly[ly], T_mod_nom, du_b, dg_b)
        du_e = float(eb_delta_du.get(m_idx, 0.0))
        dg_e = float(eb_delta_dg.get(m_idx, 0.0))
        if abs(du_e) > 1.0e-15 or abs(dg_e) > 1.0e-15:
            L_curr = apply_global_module_delta_to_local(L_curr, G_equiv_nom_by_ly[ly], T_mod_nom, du_e, dg_e)
        L_target_by_tuple[(ly, phi, eta)] = L_curr

    return G_m27_by_ly, L_target_by_tuple


def _build_cool_bundle_from_params_env_c(
    out_dir: Path,
    bundle_name: str,
    *,
    dz_geo_mm: float,
    params_by_era: Mapping[str, Mapping[str, Any]],
    geomdb_path: Path | None,
    cond_tag: str,
    is_mc: bool,
    z_pivot_ref_mm: float,
    s233_align_dir: Path,
    s235_params_path: Path | None,
    poolcond_dir: Path,
) -> dict[str, Any]:
    """Internal Env C implementation of `build_cool_bundle_from_params`."""
    assert_clean_env_c_92edaf0d()
    geom_probe = json.loads((s233_align_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}
    side0_mod_tf = _extract_side0_mod_tf_by_tuple(geom_probe)

    s235_params = None
    if s235_params_path is not None and s235_params_path.is_file():
        s235_params = json.loads(s235_params_path.read_text(encoding="utf-8"))

    # Determine required official POOL files (only needed for non-MC / non-identity bases)
    official_pools: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    if not is_mc:
        needed_pools = sorted(
            {ERA_SPEC_MAP[_resolve_era_key(ek)].base_st123_pool for ek in params_by_era if _resolve_era_key(ek) in ERA_SPEC_MAP}
            | {ERA_SPEC_MAP[_resolve_era_key(ek)].base_ift_pool for ek in params_by_era if _resolve_era_key(ek) in ERA_SPEC_MAP}
        )
        for pn in needed_pools:
            official_pools[pn] = _read_pool_pyroot(poolcond_dir / pn)

    iov_specs: list[dict[str, Any]] = []
    for ekey, ecfg in params_by_era.items():
        ekey_res = _resolve_era_key(ekey)
        base_mode = str(ecfg.get("base_pose_mode", "identity" if is_mc else "s235_rigid5"))
        dz_cool = float(ecfg.get("dz_cool_mm", 0.0))
        if is_mc:
            r_start = int(ecfg.get("run_start", MC_IOV_RUN_START))
            r_end = int(ecfg.get("run_end", MC_IOV_RUN_END))
        else:
            es = ERA_SPEC_MAP.get(ekey_res)
            r_start = int(ecfg.get("run_start", es.run_start if es else 1))
            r_end = int(ecfg.get("run_end", es.run_end if es else 9999999))

        # 1. Base Station-0 plane transforms at target dz_geo_mm
        if "absolute_plane_transforms_by_ly" in ecfg and ecfg["absolute_plane_transforms_by_ly"] is not None:
            G_st0 = {
                int(ly): np.asarray(M, dtype=np.float64)
                for ly, M in ecfg["absolute_plane_transforms_by_ly"].items()
            }
            L_st0: dict[tuple[int, int, int], np.ndarray] = {}
        elif base_mode == "identity":
            G_st0 = {0: np.eye(4, dtype=np.float64), 1: np.eye(4, dtype=np.float64), 2: np.eye(4, dtype=np.float64)}
            L_st0 = {}
        elif base_mode == "official":
            es = ERA_SPEC_MAP[ekey_res]
            ift_pool = official_pools[es.base_ift_pool]
            G_st0 = {}
            for pid, pinfo in plane_id_map.items():
                if int(pinfo["station"]) == 0:
                    G_old = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
                    G_st0[int(pinfo["layer"])] = reconjugate_plane_pure_dz_shift(G_old, dz_geo_mm, 0.0, dz_geo_mm)
            L_st0 = {}
            for mid, minfo in module_id_map.items():
                if int(minfo["station"]) == 0:
                    ly, phi, eta = int(minfo["layer"]), int(minfo["phi"]), int(minfo["eta"])
                    L_st0[(ly, phi, eta)] = ift_pool.get(FOLDER_BY_ST_LY[(0, ly)], {}).get(mid, np.eye(4)).copy()
        elif base_mode == "s235_rigid5":
            if s235_params is None:
                raise FileNotFoundError(
                    f"base_pose_mode='s235_rigid5' requires s235_rigid5_align_params.json ({s235_params_path})"
                )
            es = ERA_SPEC_MAP[ekey_res]
            G_m27, L_st0 = build_s235_rigid5_ift_pose_at_m27(
                es, geom_probe=geom_probe, official_pools=official_pools,
                era_fit=s235_params["era_fits"][ekey_res],
            )
            # Formula B shift from reference dz_geo = -27.000 to target dz_geo_mm
            G_st0 = {
                ly: reconjugate_plane_pure_dz_shift(
                    G_m27[ly], float(dz_geo_mm) - S235_DZ_GEO_REF_MM, S235_DZ_GEO_REF_MM, float(dz_geo_mm)
                )
                for ly in (0, 1, 2)
            }
        else:
            raise ValueError(f"Unsupported base_pose_mode={base_mode!r}")

        # 2. Compose cumulative SE(3) perturbation onto base pose (NEVER double-apply alpha_6
        #    when plane_transforms_by_ly already encodes the accumulated SE(3) update!)
        if "plane_transforms_by_ly" in ecfg and ecfg["plane_transforms_by_ly"] is not None:
            G_delta = {
                int(ly): np.asarray(M, dtype=np.float64)
                for ly, M in ecfg["plane_transforms_by_ly"].items()
            }
            G_st0 = {ly: G_delta[ly] @ G_st0[ly] for ly in (0, 1, 2)}
        else:
            alpha_in = ecfg.get("alpha_6", ecfg.get("delta_alpha_6"))
            if alpha_in is not None:
                alpha_vec = [float(v) for v in alpha_in]
                if any(abs(v) > 1.0e-15 for v in alpha_vec):
                    G_st0 = compose_rigid_se3_update(G_st0, alpha_vec, float(z_pivot_ref_mm))

        # 3. Optional per-layer (dy, rz) offsets
        ldy = ecfg.get("layer_dy_mm")
        lrz = ecfg.get("layer_rz_rad")
        if ldy is not None or lrz is not None:
            z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
            for ly in (0, 1, 2):
                dy_v = float(ldy[ly]) if ldy is not None else 0.0
                rz_v = float(lrz[ly]) if lrz is not None else 0.0
                if abs(dy_v) > 1.0e-15 or abs(rz_v) > 1.0e-15:
                    G_st0[ly] = compose_additive_plane_delta(
                        G_st0[ly], [0.0, dy_v, 0.0, 0.0, 0.0, rz_v], z_elem0[f"0{ly}"] + float(dz_geo_mm)
                    )

        # 4. Optional pure longitudinal COOL shift dz_cool_mm (Formula B at fixed dz_geo_mm!)
        if abs(dz_cool) > 1.0e-15:
            G_st0 = {
                ly: reconjugate_plane_pure_dz_shift(G_st0[ly], dz_cool, float(dz_geo_mm), float(dz_geo_mm))
                for ly in (0, 1, 2)
            }

        # 5. Assemble full 12-plane and 96-module target transforms
        st123_pool = (
            official_pools[ERA_SPEC_MAP[ekey_res].base_st123_pool]
            if (not is_mc and ekey_res in ERA_SPEC_MAP)
            else {}
        )
        exp_planes: dict[int, np.ndarray] = {}
        for pid, pinfo in plane_id_map.items():
            st, ly = int(pinfo["station"]), int(pinfo["layer"])
            if st == 0:
                exp_planes[pid] = G_st0[ly]
            elif is_mc:
                exp_planes[pid] = np.eye(4, dtype=np.float64)
            else:
                exp_planes[pid] = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4)).copy()

        mod_du_extra = {int(k): float(v) for k, v in (ecfg.get("mod_du_mm") or {}).items()}
        mod_dg_extra = {int(k): float(v) for k, v in (ecfg.get("mod_dgamma_rad") or {}).items()}
        exp_mods: dict[str, dict[int, np.ndarray]] = {}
        for mid, minfo in module_id_map.items():
            st, ly = int(minfo["station"]), int(minfo["layer"])
            phi, eta = int(minfo["phi"]), int(minfo["eta"])
            fname = FOLDER_BY_ST_LY[(st, ly)]
            if st == 0:
                L_curr = L_st0.get((ly, phi, eta), np.eye(4, dtype=np.float64)).copy()
                imod = phi + (4 if eta < 0 else 0)
                m_idx = 8 * ly + imod
                if m_idx in mod_du_extra or m_idx in mod_dg_extra:
                    T_mod_shifted = translate_z(float(dz_geo_mm)) @ side0_mod_tf[(0, ly, phi, eta)]
                    L_curr = apply_global_module_delta_to_local(
                        L_curr, G_st0[ly], T_mod_shifted,
                        mod_du_extra.get(m_idx, 0.0), mod_dg_extra.get(m_idx, 0.0),
                    )
                exp_mods.setdefault(fname, {})[mid] = L_curr
            elif is_mc:
                exp_mods.setdefault(fname, {})[mid] = np.eye(4, dtype=np.float64)
            else:
                exp_mods.setdefault(fname, {})[mid] = st123_pool.get(fname, {}).get(mid, np.eye(4)).copy()

        iov_specs.append({
            "key": ekey,
            "run_start": r_start,
            "run_end": r_end,
            "out_pool": f"FASER-{cond_tag}_{ekey}_Align.pool.root",
            "expected_planes": exp_planes,
            "expected_modules": exp_mods,
        })

    iov_specs.sort(key=lambda s: int(s["run_start"]))
    bdir = out_dir / bundle_name
    return _build_one_cool_bundle_env_c(
        bdir,
        bundle_name=bundle_name,
        db_filename=f"{bundle_name}.db",
        catalog_filename=f"{bundle_name}_PoolFileCatalog.xml",
        cond_tag=cond_tag,
        dbname=COOL_DB_MC if is_mc else COOL_DB_DATA,
        dz_geo_mm=float(dz_geo_mm),
        geomdb_path=geomdb_path,
        geom_probe=geom_probe,
        iov_specs=iov_specs,
    )


def build_cool_bundle_from_params(
    out_dir: str | Path,
    bundle_name: str,
    *,
    dz_geo_mm: float,
    params_by_era: Mapping[str, Mapping[str, Any]],
    geomdb_path: str | Path | None = None,
    cond_tag: str | None = None,
    is_mc: bool = False,
    z_pivot_ref_mm: float | None = None,
    s233_align_dir: str | Path = DEFAULT_S233_ALIGN_DIR,
    s235_params_path: str | Path | None = None,
    poolcond_dir: str | Path = DEFAULT_CVMFS_POOLCOND,
    calypso_install: str | Path = DEFAULT_CALYPSO_92EDAF0D_INSTALL,
    asetup_faser: str | Path = DEFAULT_ASETUP_FASER,
    athena_subprocess: bool = True,
) -> dict[str, Any]:
    """
    Shared Track 1 -> Track 2 public API (`s235_multi_iter_align.py` Exp 2B & general COOL minting).
    Works seamlessly from pure Python / Env A (by spawning pristine `env -i` Env C subprocess when
    `athena_subprocess=True`) OR directly inside an active Env C process (`athena_subprocess=False`).
    """
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    tag_use = cond_tag or f"TRACKER-ALIGN-S235-{bundle_name.upper().replace('-', '_')[:24]}"
    z_piv = (NOMINAL_Z_IFT_MM + float(dz_geo_mm)) if z_pivot_ref_mm is None else float(z_pivot_ref_mm)
    gdb_p = Path(geomdb_path).resolve() if geomdb_path is not None else None
    s235_pp = (
        Path(s235_params_path).resolve()
        if s235_params_path is not None
        else (DEFAULT_OUT_DIR / "s235_rigid5_align_params.json")
    )

    if not athena_subprocess:
        return _build_cool_bundle_from_params_env_c(
            out_p,
            bundle_name,
            dz_geo_mm=float(dz_geo_mm),
            params_by_era=params_by_era,
            geomdb_path=gdb_p,
            cond_tag=tag_use,
            is_mc=bool(is_mc),
            z_pivot_ref_mm=z_piv,
            s233_align_dir=Path(s233_align_dir).resolve(),
            s235_params_path=s235_pp if s235_pp.is_file() else None,
            poolcond_dir=Path(poolcond_dir).resolve(),
        )

    # Serialize request payload atomically and run inside pristine env -i Env C
    req_dir = out_p / bundle_name
    req_dir.mkdir(parents=True, exist_ok=True)
    req_json = req_dir / "_cool_request.json"
    req_payload = {
        "out_dir": str(out_p),
        "bundle_name": bundle_name,
        "dz_geo_mm": float(dz_geo_mm),
        "params_by_era": sanitize_json(dict(params_by_era)),
        "geomdb_path": str(gdb_p) if gdb_p is not None else None,
        "cond_tag": tag_use,
        "is_mc": bool(is_mc),
        "z_pivot_ref_mm": z_piv,
        "s233_align_dir": str(Path(s233_align_dir).resolve()),
        "s235_params_path": str(s235_pp) if s235_pp.is_file() else None,
        "poolcond_dir": str(Path(poolcond_dir).resolve()),
    }
    write_json_atomic(req_json, req_payload)
    try:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "_build_cool_request",
            "--cool-request-json", str(req_json),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=req_dir,
            asetup_faser=Path(asetup_faser).resolve(),
            calypso_92edaf0d_install=Path(calypso_install).resolve(),
            log_path=req_dir / "build_cool_env_c.log",
        )
        return json.loads((req_dir / "build_report.json").read_text(encoding="utf-8"))
    finally:
        if req_json.exists():
            try:
                req_json.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 11. Stage 4 (`--stage cool`): Build ALL Stage 235 Scheme A/B/C/C'/D & Exp 2A Bundles
# ---------------------------------------------------------------------------

def stage_build_cool_bundles(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build all Stage 235 COOL `/Tracker/Align` bundles in pristine stock `92edaf0d` Env C:
      1. Scheme A (`s235_rigid5_schemeA_geo0_cool0`): `dz_geo=0.0, dz_cool=0.0` (Formula B pure `+27 mm` from RIGID5)
      2. Scheme B (`s235_rigid5_schemeB_geom27_cool0`): `dz_geo=-27.0, dz_cool=0.0` (`TRACKER-ALIGN-S235-RIGID5`)
      3. Scheme C (`s235_rigid5_schemeC_geom27_coolyr`): `dz_geo=-27.0, dz_cool(y)` (identical 5-DOF+24-mod pose)
      4. Scheme C' (`s235_rigid5_schemeCp_016661`): `016661` 5-DOF re-fit at `dz_opt(2024)=-25.986 mm`
      5. Scheme D (`s235_rigid5_schemeD_geoyr_cool0_{22,23,24,25,26}`): 5 per-year bundles at `dz_geo=dz_opt(y), dz_cool=0`
         matching Scheme C wafers to `< 1e-12 mm`!
      6. Exp 2A 19-pt Data (`s235_exp2a_cool_<tag>`, `CONDBR3`, `dz_geo=-27.0 mm`) &
         19-pt MC (`s235_exp2a_mc_cool_<tag>`, `OFLP200`, `dz_geo=0.0 mm`, physical survey tilt + `dz_cool`)!
    """
    out_dir = Path(args.out_dir).resolve()
    cool_root = out_dir / "cool"
    cool_root.mkdir(parents=True, exist_ok=True)

    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "cool",
            "--out-dir", str(out_dir),
            "--s233-align-dir", str(args.s233_align_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--calypso-install", str(args.calypso_install),
            "--asetup-faser", str(args.asetup_faser),
        ]
        if args.only_bundles:
            cmd.extend(["--only-bundles", str(args.only_bundles)])
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=cool_root,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            log_path=cool_root / "build_cool_env_c.log",
        )
        return json.loads((cool_root / "s235_cool_bundles_manifest.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    s233_dir = Path(args.s233_align_dir).resolve()
    params_path = out_dir / "s235_rigid5_align_params.json"
    probe_path = s233_dir / "geomodel_probe.json"
    if not params_path.is_file() or not probe_path.is_file():
        raise FileNotFoundError(
            f"Missing inputs for stage cool: params={params_path.is_file()}, probe={probe_path.is_file()}"
        )

    s235_params = json.loads(params_path.read_text(encoding="utf-8"))
    if (
        int(s235_params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(s235_params.get("blinding_leaked_data_2526", -1)) != 0
        or int(s235_params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"BLINDING ABORT: invalid counters in {params_path}")

    geom_probe = json.loads(probe_path.read_text(encoding="utf-8"))
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}
    geomdb_dir = out_dir / "geomdb"

    pool_names = sorted({s.base_st123_pool for s in ERA_SPECS_7} | {s.base_ift_pool for s in ERA_SPECS_7})
    official_pools = {pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names}
    for pn, pdict in official_pools.items():
        for sid, M_st in pdict.get("/Tracker/Align/Stations", {}).items():
            if float(np.max(np.abs(M_st - np.eye(4, dtype=np.float64)))) >= 1.0e-12:
                raise RuntimeError(f"FAIL-CLOSED STATIONS GUARD: non-identity Stations[{sid}] in {pn}")

    # Precompute canonical RIGID5 poses at dz_geo_ref = -27.000 mm for all 7 eras
    rigid5_m27_by_era: dict[str, tuple[dict[int, np.ndarray], dict[tuple[int, int, int], np.ndarray]]] = {}
    for spec in ERA_SPECS_7:
        rigid5_m27_by_era[spec.key] = build_s235_rigid5_ift_pose_at_m27(
            spec,
            geom_probe=geom_probe,
            official_pools=official_pools,
            era_fit=s235_params["era_fits"][spec.key],
        )

    want_filter: set[str] | None = (
        {s.strip() for s in str(args.only_bundles).split(",") if s.strip()}
        if args.only_bundles
        else None
    )

    def _want(name: str) -> bool:
        return want_filter is None or name in want_filter

    manifest_path = cool_root / "s235_cool_bundles_manifest.json"
    manifest_bundles: dict[str, Any] = {}
    if want_filter is not None and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(prev.get("bundles"), dict):
            manifest_bundles.update(prev["bundles"])

    def _assemble_7era_iovs(
        *,
        cond_tag: str,
        dz_geo_target: float,
        dz_tot_delta_by_era: Mapping[str, float],
        era_subset: Sequence[EraSpec] = ERA_SPECS_7,
        override_G_m27_by_era: Mapping[str, dict[int, np.ndarray]] | None = None,
    ) -> list[dict[str, Any]]:
        iovs: list[dict[str, Any]] = []
        for spec in era_subset:
            G_m27, L_m27 = rigid5_m27_by_era[spec.key]
            if override_G_m27_by_era and spec.key in override_G_m27_by_era:
                G_m27 = override_G_m27_by_era[spec.key]
            st123_pool = official_pools[spec.base_st123_pool]
            dz_tot_delta = float(dz_tot_delta_by_era[spec.key])
            exp_planes: dict[int, np.ndarray] = {}
            exp_mods: dict[str, dict[int, np.ndarray]] = {}
            for pid, pinfo in plane_id_map.items():
                st, ly = int(pinfo["station"]), int(pinfo["layer"])
                if st == 0:
                    exp_planes[pid] = reconjugate_plane_pure_dz_shift(
                        G_m27[ly], dz_tot_delta, S235_DZ_GEO_REF_MM, float(dz_geo_target)
                    )
                else:
                    exp_planes[pid] = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4)).copy()
            for mid, minfo in module_id_map.items():
                st, ly = int(minfo["station"]), int(minfo["layer"])
                phi, eta = int(minfo["phi"]), int(minfo["eta"])
                fname = FOLDER_BY_ST_LY[(st, ly)]
                if st == 0:
                    exp_mods.setdefault(fname, {})[mid] = L_m27[(ly, phi, eta)].copy()
                else:
                    exp_mods.setdefault(fname, {})[mid] = st123_pool.get(fname, {}).get(mid, np.eye(4)).copy()
            iovs.append({
                "key": spec.key,
                "run_start": spec.run_start,
                "run_end": spec.run_end,
                "out_pool": f"FASER-{cond_tag}_{spec.key}_Align.pool.root",
                "expected_planes": exp_planes,
                "expected_modules": exp_mods,
            })
        return iovs

    # 1. Scheme A: dz_geo = 0.000, dz_cool = 0.000 (Formula B +27.000 mm from RIGID5)
    b_a = "s235_rigid5_schemeA_geo0_cool0"
    if _want(b_a):
        manifest_bundles[b_a] = _build_one_cool_bundle_env_c(
            cool_root / b_a,
            bundle_name=b_a,
            db_filename=f"{b_a}.db",
            catalog_filename=f"{b_a}_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S235-SCHEMEA",
            dbname=COOL_DB_DATA,
            dz_geo_mm=0.000,
            geomdb_path=None,
            geom_probe=geom_probe,
            iov_specs=_assemble_7era_iovs(
                cond_tag="S235-SCHEMEA",
                dz_geo_target=0.000,
                dz_tot_delta_by_era={s.key: -S235_DZ_GEO_REF_MM for s in ERA_SPECS_7},
            ),
        )

    # 2. Scheme B: dz_geo = -27.000, dz_cool = 0.000 (canonical TRACKER-ALIGN-S235-RIGID5)
    b_b = "s235_rigid5_schemeB_geom27_cool0"
    if _want(b_b):
        manifest_bundles[b_b] = _build_one_cool_bundle_env_c(
            cool_root / b_b,
            bundle_name=b_b,
            db_filename=f"{b_b}.db",
            catalog_filename=f"{b_b}_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S235-RIGID5",
            dbname=COOL_DB_DATA,
            dz_geo_mm=S235_DZ_GEO_REF_MM,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=_assemble_7era_iovs(
                cond_tag="S235-RIGID5",
                dz_geo_target=S235_DZ_GEO_REF_MM,
                dz_tot_delta_by_era={s.key: 0.0 for s in ERA_SPECS_7},
            ),
        )

    # 3. Scheme C: dz_geo = -27.000, dz_cool(y) = {22:+0.521, 23:-0.773, 24:+1.014, 25:+0.065, 26:-0.460}
    b_c = "s235_rigid5_schemeC_geom27_coolyr"
    if _want(b_c):
        manifest_bundles[b_c] = _build_one_cool_bundle_env_c(
            cool_root / b_c,
            bundle_name=b_c,
            db_filename=f"{b_c}.db",
            catalog_filename=f"{b_c}_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S235-SCHEMEC",
            dbname=COOL_DB_DATA,
            dz_geo_mm=S235_DZ_GEO_REF_MM,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=_assemble_7era_iovs(
                cond_tag="S235-SCHEMEC",
                dz_geo_target=S235_DZ_GEO_REF_MM,
                dz_tot_delta_by_era=S235_DZ_COOL_BY_ERA_MM,
            ),
        )

    # 4. Scheme C': 016661 5-DOF re-fit at dz_opt(2024) = -25.986 mm (dz_geo=-27.0, dz_cool=+1.014)
    b_cp = "s235_rigid5_schemeCp_016661"
    if _want(b_cp):
        a_cp = np.asarray(s235_params["scheme_cp_016661_fit"]["delta_alpha_5dof_rigid"], dtype=np.float64)
        a_24 = np.asarray(s235_params["era_fits"]["24CN"]["delta_alpha_5dof_rigid_at_m27"], dtype=np.float64)
        d_extra = (a_cp - a_24).tolist()
        d_extra[2] = 0.0
        z_piv_m27 = NOMINAL_Z_IFT_MM + S235_DZ_GEO_REF_MM
        override_cp = {
            ek: compose_rigid_se3_update(rigid5_m27_by_era[ek][0], d_extra, z_piv_m27)
            for ek in ("24pre", "24CN", "24post")
        }
        manifest_bundles[b_cp] = _build_one_cool_bundle_env_c(
            cool_root / b_cp,
            bundle_name=b_cp,
            db_filename=f"{b_cp}.db",
            catalog_filename=f"{b_cp}_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S235-SCHEMECP",
            dbname=COOL_DB_DATA,
            dz_geo_mm=S235_DZ_GEO_REF_MM,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=_assemble_7era_iovs(
                cond_tag="S235-SCHEMECP",
                dz_geo_target=S235_DZ_GEO_REF_MM,
                dz_tot_delta_by_era=S235_DZ_COOL_BY_ERA_MM,
                override_G_m27_by_era=override_cp,
            ),
        )

    # 5. Scheme D: 5 per-year bundles at dz_geo = dz_opt(y), dz_cool = 0.000 (exact wafer match to Scheme C!)
    for yr_short, yr_full in (("22", "2022"), ("23", "2023"), ("24", "2024"), ("25", "2025"), ("26", "2026")):
        b_d = f"s235_rigid5_schemeD_geoyr_cool0_{yr_short}"
        if not _want(b_d):
            continue
        dz_yr = S235_DZ_OPT_BY_YEAR_MM[yr_full]
        dz_delta_yr = dz_yr - S235_DZ_GEO_REF_MM
        manifest_bundles[b_d] = _build_one_cool_bundle_env_c(
            cool_root / b_d,
            bundle_name=b_d,
            db_filename=f"{b_d}.db",
            catalog_filename=f"{b_d}_PoolFileCatalog.xml",
            cond_tag=f"TRACKER-ALIGN-S235-SCHEMED{yr_short}",
            dbname=COOL_DB_DATA,
            dz_geo_mm=dz_yr,
            geomdb_path=geomdb_dir / f"geomDB_dz_opt{yr_short}.sqlite",
            geom_probe=geom_probe,
            iov_specs=_assemble_7era_iovs(
                cond_tag=f"S235-SCHEMED{yr_short}",
                dz_geo_target=dz_yr,
                dz_tot_delta_by_era={s.key: dz_delta_yr for s in ERA_SPECS_7},
            ),
        )

    # 6. Exp 2A 19-point COOL dz_cool scan bundles:
    #    (a) Data CONDBR3 at dz_geo = -27.000 mm with TRACKER-ALIGN-S235-RIGID5
    #    (b) MC OFLP200 at dz_geo = 0.000 mm with explicit Nov 2022 physical survey tilt
    #        `PHYSICAL_SURVEY_IFT_ROT_RAD = (+4.061e-3, -7.756e-3, +2.998e-3)` rad per layer
    #        (matching audit_s235_acts_stability.md §3.2 exact [-1.01,+0.73] & [-6.01,+5.73] mm cliffs!)
    G_mc_tilt_nom: dict[int, np.ndarray] = {}
    for ly in (0, 1, 2):
        z_ly_nom = NOMINAL_Z_IFT_MM + (ly - 1) * 31.5
        G_mc_tilt_nom[ly] = conjugate_z(
            se3_from_params(0.0, 0.0, 0.0, *PHYSICAL_SURVEY_IFT_ROT_RAD),
            z_ly_nom,
        )

    for tag, dz_c in S235_EXP2A_DZ_COOL_GRID:
        # (a) Data CONDBR3
        b_2a_d = f"s235_exp2a_cool_{tag}"
        if _want(b_2a_d):
            manifest_bundles[b_2a_d] = _build_one_cool_bundle_env_c(
                cool_root / b_2a_d,
                bundle_name=b_2a_d,
                db_filename=f"{b_2a_d}.db",
                catalog_filename=f"{b_2a_d}_PoolFileCatalog.xml",
                cond_tag=f"TRACKER-ALIGN-S235-E2A-{tag.upper()}",
                dbname=COOL_DB_DATA,
                dz_geo_mm=S235_DZ_GEO_REF_MM,
                geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
                geom_probe=geom_probe,
                iov_specs=_assemble_7era_iovs(
                    cond_tag=f"S235-E2A-{tag.upper()}",
                    dz_geo_target=S235_DZ_GEO_REF_MM,
                    dz_tot_delta_by_era={s.key: float(dz_c) for s in ERA_SPECS_7},
                ),
            )

        # (b) MC OFLP200 (dz_geo = 0.000 mm + physical survey tilt + dz_cool)
        b_2a_mc = f"s235_exp2a_mc_cool_{tag}"
        if _want(b_2a_mc):
            exp_planes_mc: dict[int, np.ndarray] = {}
            exp_mods_mc: dict[str, dict[int, np.ndarray]] = {}
            for pid, pinfo in plane_id_map.items():
                st, ly = int(pinfo["station"]), int(pinfo["layer"])
                if st == 0:
                    exp_planes_mc[pid] = reconjugate_plane_pure_dz_shift(G_mc_tilt_nom[ly], float(dz_c), 0.0, 0.0)
                else:
                    exp_planes_mc[pid] = np.eye(4, dtype=np.float64)
            for mid, minfo in module_id_map.items():
                fname = FOLDER_BY_ST_LY[(int(minfo["station"]), int(minfo["layer"]))]
                exp_mods_mc.setdefault(fname, {})[mid] = np.eye(4, dtype=np.float64)
            manifest_bundles[b_2a_mc] = _build_one_cool_bundle_env_c(
                cool_root / b_2a_mc,
                bundle_name=b_2a_mc,
                db_filename=f"{b_2a_mc}.db",
                catalog_filename=f"{b_2a_mc}_PoolFileCatalog.xml",
                cond_tag=f"TRACKER-ALIGN-S235-MC2A-{tag.upper()}",
                dbname=COOL_DB_MC,
                dz_geo_mm=0.000,
                geomdb_path=None,
                geom_probe=geom_probe,
                iov_specs=[{
                    "key": "mc",
                    "run_start": MC_IOV_RUN_START,
                    "run_end": MC_IOV_RUN_END,
                    "out_pool": f"FASER-S235-MC2A-{tag.upper()}_Align.pool.root",
                    "expected_planes": exp_planes_mc,
                    "expected_modules": exp_mods_mc,
                }],
            )

    manifest = {
        "schema_version": "s235_cool_bundles_manifest_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "bundles": manifest_bundles,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# 12. Stage 5 (`--stage verify_conjugation`): Live 92edaf0d `< 1e-12 mm` Proof
# ---------------------------------------------------------------------------

def _run_probe_case_env_c(
    work_root: Path,
    case_name: str,
    *,
    calypso_install: Path,
    run_number: int,
    dz_geo_mm: float,
    geomdb_path: Path | None,
    align_sqlite: Path,
    align_catalog: Path,
) -> dict[str, Any]:
    cdir = work_root / f"probe_{case_name}"
    cdir.mkdir(parents=True, exist_ok=True)
    _stage_geomdb_in_cwd(cdir, geomdb_path, dz_geo_mm)
    drv = cdir / f"run_{case_name}.py"
    out_json = cdir / f"{case_name}.json"
    _write_geomodel_probe_driver_92edaf0d(
        drv, out_json,
        calypso_install=calypso_install,
        run_number=run_number,
        is_mc=False,
        global_tag="OFLCOND-FASER-06" if run_number >= 10000 else "OFLCOND-FASER-04",
        align_sqlite=align_sqlite,
        align_catalog=align_catalog,
        use_cond_store=True,
    )
    proc = subprocess.run([sys.executable, str(drv)], cwd=cdir, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Live 92edaf0d probe failed [{case_name}]:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _compare_wafer_probes(
    probe_s: Mapping[str, Any],
    probe_ref: Mapping[str, Any],
    *,
    expected_st0_dz_mm: float,
) -> dict[str, float]:
    """Verify transverse `< 1e-12 mm`, u-axis `< 1e-14`, and longitudinal `z` match across all 48 St0 wafers."""
    by_hash_ref = {int(w["wafer_hash"]): w for w in probe_ref["wafer_frames"]}
    max_rperp_mm = 0.0
    max_z_err_mm = 0.0
    max_uhat_diff = 0.0
    max_st123_3d_mm = 0.0

    for ws in probe_s["wafer_frames"]:
        wh = int(ws["wafer_hash"])
        st = int(ws["station"])
        wr = by_hash_ref[wh]
        cs = np.asarray(ws["center"], dtype=np.float64)
        cr = np.asarray(wr["center"], dtype=np.float64)
        us = np.asarray(ws["u_hat"], dtype=np.float64)
        ur = np.asarray(wr["u_hat"], dtype=np.float64)
        if st == 0:
            max_rperp_mm = max(max_rperp_mm, float(math.hypot(cs[0] - cr[0], cs[1] - cr[1])))
            max_z_err_mm = max(max_z_err_mm, abs(float(cs[2] - cr[2]) - float(expected_st0_dz_mm)))
            max_uhat_diff = max(max_uhat_diff, float(np.linalg.norm(us - ur)))
        else:
            max_st123_3d_mm = max(max_st123_3d_mm, float(np.linalg.norm(cs - cr)))

    return {
        "max_st0_rperp_diff_mm": max_rperp_mm,
        "max_st0_z_err_mm": max_z_err_mm,
        "max_st0_uhat_diff": max_uhat_diff,
        "max_st123_3d_diff_mm": max_st123_3d_mm,
        "pass_rperp_lt_1e12": max_rperp_mm < 1.0e-12,
        "pass_z_lt_1e12": max_z_err_mm < 1.0e-12,
        "pass_uhat_lt_1e14": max_uhat_diff < 1.0e-14,
        "pass_st123_lt_1e12": max_st123_3d_mm < 1.0e-12,
    }


def stage_verify_conjugation(args: argparse.Namespace) -> dict[str, Any]:
    """
    Fail-closed 1-event Env C geometry conjugation verifier across Schemes A/B/C/D for all 5 years:
      - max_w ||r_perp^(S) - r_perp^(B)|| < 1e-12 mm
      - max_w ||u_hat^(S) - u_hat^(B)|| < 1e-14
      - max_w |z_w^(C) - z_w^(D)| < 1e-12 mm
    Writes `workbook/stage235_study/geom_align/s235_conjugation_audit.json`.
    """
    out_dir = Path(args.out_dir).resolve()
    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "verify_conjugation",
            "--out-dir", str(out_dir),
            "--calypso-install", str(args.calypso_install),
            "--asetup-faser", str(args.asetup_faser),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            log_path=out_dir / "verify_conjugation_env_c.log",
        )
        return json.loads((out_dir / "s235_conjugation_audit.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    geomdb_dir = out_dir / "geomdb"
    cool_root = out_dir / "cool"
    calypso_inst = Path(args.calypso_install).resolve()

    def _db_cat(bname: str) -> tuple[Path, Path]:
        return cool_root / bname / f"{bname}.db", cool_root / bname / f"{bname}_PoolFileCatalog.xml"

    work_root = Path(tempfile.mkdtemp(prefix="s235_conj_", dir=str(out_dir)))
    try:
        per_year: dict[str, Any] = {}
        global_pass = True
        for yr_short, yr_full in (("22", "2022"), ("23", "2023"), ("24", "2024"), ("25", "2025"), ("26", "2026")):
            run_no = YEAR_TO_CANARY_RUN[yr_full]
            dz_yr = S235_DZ_OPT_BY_YEAR_MM[yr_full]
            dz_c = S235_DZ_COOL_BY_YEAR_MM[yr_full]

            db_a, cat_a = _db_cat("s235_rigid5_schemeA_geo0_cool0")
            db_b, cat_b = _db_cat("s235_rigid5_schemeB_geom27_cool0")
            db_c, cat_c = _db_cat("s235_rigid5_schemeC_geom27_coolyr")
            db_d, cat_d = _db_cat(f"s235_rigid5_schemeD_geoyr_cool0_{yr_short}")

            p_a = _run_probe_case_env_c(
                work_root, f"A_{yr_full}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=0.0, geomdb_path=None,
                align_sqlite=db_a, align_catalog=cat_a,
            )
            p_b = _run_probe_case_env_c(
                work_root, f"B_{yr_full}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=S235_DZ_GEO_REF_MM,
                geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
                align_sqlite=db_b, align_catalog=cat_b,
            )
            p_c = _run_probe_case_env_c(
                work_root, f"C_{yr_full}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=S235_DZ_GEO_REF_MM,
                geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
                align_sqlite=db_c, align_catalog=cat_c,
            )
            p_d = _run_probe_case_env_c(
                work_root, f"D_{yr_full}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=dz_yr,
                geomdb_path=geomdb_dir / f"geomDB_dz_opt{yr_short}.sqlite",
                align_sqlite=db_d, align_catalog=cat_d,
            )

            cmp_a_b = _compare_wafer_probes(p_a, p_b, expected_st0_dz_mm=+27.000)
            cmp_c_b = _compare_wafer_probes(p_c, p_b, expected_st0_dz_mm=dz_c)
            cmp_d_b = _compare_wafer_probes(p_d, p_b, expected_st0_dz_mm=dz_c)
            cmp_c_d = _compare_wafer_probes(p_c, p_d, expected_st0_dz_mm=0.000)

            yr_pass = all(
                c["pass_rperp_lt_1e12"]
                and c["pass_z_lt_1e12"]
                and c["pass_uhat_lt_1e14"]
                and c["pass_st123_lt_1e12"]
                for c in (cmp_a_b, cmp_c_b, cmp_d_b, cmp_c_d)
            )
            global_pass = global_pass and yr_pass
            per_year[yr_full] = {
                "run_number": run_no,
                "dz_opt_mm": dz_yr,
                "dz_cool_mm": dz_c,
                "A_vs_B": cmp_a_b,
                "C_vs_B": cmp_c_b,
                "D_vs_B": cmp_d_b,
                "C_vs_D": cmp_c_d,
                "pass": yr_pass,
            }
            print(
                f"[s235_conj] {yr_full}: A-vs-B rperp={cmp_a_b['max_st0_rperp_diff_mm']:.2e} | "
                f"C-vs-D z={cmp_c_d['max_st0_z_err_mm']:.2e} uhat={cmp_c_d['max_st0_uhat_diff']:.2e} -> "
                f"{'PASS' if yr_pass else 'FAIL'}"
            )
            if not yr_pass:
                raise RuntimeError(f"Conjugation check FAILED for {yr_full}: {per_year[yr_full]}")

        report = {
            "schema_version": "s235_conjugation_audit_v1",
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "all_5yr_pass": global_pass,
            "per_year": per_year,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
        }
        write_json_atomic(out_dir / "s235_conjugation_audit.json", report)
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 235 Track 1: Station-Rigid Alignment Calibrator, GeoModel SQLite, Matmaps & COOL Builder"
    )
    p.add_argument(
        "--stage",
        required=True,
        choices=(
            "calibrate_rigid5",
            "geomdb",
            "matmaps",
            "cool",
            "verify_conjugation",
            "all",
            "_build_cool_request",
        ),
        help="Execution stage",
    )
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output root under workbook/stage235_study/geom_align")
    p.add_argument("--cvmfs-geomdb", default=str(DEFAULT_CVMFS_GEOMDB), help="Reference CVMFS geomDB_sqlite")
    p.add_argument("--ref-matmap-fasernu04", default=str(DEFAULT_REF_MATMAP_FASERNU04), help="Frozen uncompressed FASERNU-04 rotated JSON")
    p.add_argument("--s233-align-dir", default=str(DEFAULT_S233_ALIGN_DIR), help="Read-only Stage 233 align dir")
    p.add_argument("--s234-vault-dir", default=str(DEFAULT_S234_VAULT_DIR), help="Read-only Stage 234 vault dir")
    p.add_argument("--s233-vault-dir", default=str(DEFAULT_S233_VAULT_DIR), help="Read-only Stage 233 vault dir")
    p.add_argument("--poolcond-dir", default=str(DEFAULT_CVMFS_POOLCOND), help="CVMFS poolcond dir")
    p.add_argument("--calypso-install", default=str(DEFAULT_CALYPSO_92EDAF0D_INSTALL), help="Stock 92edaf0d install dir")
    p.add_argument("--calypso-source", default=str(DEFAULT_CALYPSO_SOURCE), help="Read-only 92edaf0d Calypso source")
    p.add_argument("--asetup-faser", default=str(DEFAULT_ASETUP_FASER), help="asetup.faser path")
    p.add_argument("--vault-2022", default="", help="Optional override 2022 calibration vault (0 SR)")
    p.add_argument("--vault-2023", default="", help="Optional override 2023 calibration vault (0 SR)")
    p.add_argument("--vault-2024", default="", help="Optional override 2024 calibration vault (0 SR)")
    p.add_argument("--vault-2025", default="", help="Optional override 2025 CR calibration vault (0 SR)")
    p.add_argument("--vault-2026", default="", help="Optional override 2026 CR calibration vault (0 SR)")
    p.add_argument("--vault-016661-opt24", default="", help="Optional direct -25.986 mm 016661 vault for Scheme C'")
    p.add_argument("--only-bundles", default="", help="Optional comma-separated COOL bundle filter")
    p.add_argument("--cool-request-json", default="", help="Internal JSON request path for build_cool_bundle_from_params")
    p.add_argument(
        "--athena-subprocess",
        action="store_true",
        help="Spawn clean env -i stock 92edaf0d Env C subprocess for cool / verify_conjugation stages",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stage == "calibrate_rigid5":
        stage_calibrate_rigid5(args)
    elif args.stage == "geomdb":
        stage_geomdb(args)
    elif args.stage == "matmaps":
        stage_matmaps(args)
    elif args.stage == "cool":
        stage_build_cool_bundles(args)
    elif args.stage == "verify_conjugation":
        stage_verify_conjugation(args)
    elif args.stage == "_build_cool_request":
        req = json.loads(Path(args.cool_request_json).read_text(encoding="utf-8"))
        _build_cool_bundle_from_params_env_c(
            Path(req["out_dir"]),
            str(req["bundle_name"]),
            dz_geo_mm=float(req["dz_geo_mm"]),
            params_by_era=req["params_by_era"],
            geomdb_path=Path(req["geomdb_path"]) if req.get("geomdb_path") else None,
            cond_tag=str(req["cond_tag"]),
            is_mc=bool(req["is_mc"]),
            z_pivot_ref_mm=float(req["z_pivot_ref_mm"]),
            s233_align_dir=Path(req["s233_align_dir"]),
            s235_params_path=Path(req["s235_params_path"]) if req.get("s235_params_path") else None,
            poolcond_dir=Path(req["poolcond_dir"]),
        )
    elif args.stage == "all":
        stage_calibrate_rigid5(args)
        stage_geomdb(args)
        stage_matmaps(args)
        stage_build_cool_bundles(args)
        stage_verify_conjugation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
