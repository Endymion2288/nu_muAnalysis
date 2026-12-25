#!/usr/bin/env python3
"""
s234_geomodel_and_align_builder.py — Stage 234 Track 1 (Builder):
Zero-Rebuild Direct GeoModel Station-0 (IFT) `geomDB_sqlite` Patcher, Companion
Mode-1 Rotated Material Map Generator (`FASERNU-04` 24-surf & `FASERNU-05` 25-surf),
Exact COOL `/Tracker/Align` Pivot Re-Conjugator (`off_reconj_dz27`,
`s234_fixedpose_dz*`, `s234_erares_dz2700`, `mc_cancel_p27`), and `92edaf0d`
7-Era Level-A vs Level-B `< 0.5 um` & `< 1e-11 mm` Wafer-Equivalence Canary.

Strict Stage 234 Engineering, Physics & Safety Invariants (arch_plan_stage234.md §2.1):
  1. Single-CPU-core discipline pinned BEFORE importing numpy:
       `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
       `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `ROOT_MAX_THREADS=1`,
       `NUMBA_NUM_THREADS=1`.
  2. Strict Env isolation:
       - ZERO top-level `ROOT`, `uproot`, or external GBDT/explainer ML imports.
       - Stages `geomdb` and `matmaps` run in pure Python / Env B (no Athena needed).
       - Stages `cool` and `verify_canary` run inside pristine `env -i` Env C
         (`Athena,24.0.41` + stock `round2_validation_92edaf0d/install`, ZERO
         `build_s233_athena` / `build_s232_athena` / `LCG_109` contamination!).
  3. Exact SE(3) Re-Conjugation Algebra (verified to `< 1e-12 mm`):
       Under a direct GeoModel Station-0 shift `T_3' = T(0, 0, dz_geo) @ T_3`:
         - Formula A (Wafer-Invariant Residual Re-Conjugation, used by
           `s234_erares_dz2700` & `mc_cancel_p27` where `G_old` already encodes
           the desired physical `z` pose):
             `G_plane' = G_old @ T(0, 0, -dz_geo)`,  `L_mod' = L_mod`
             => `G_plane' @ T(+dz_geo) @ T_def == G_old @ T_def` (exact `< 1e-12 mm`!).
         - Formula B (Pure `dz_geo` Shift Preserving Transverse `(x, y)` & Orientation,
           used by `off_reconj_dz27` [`C3_GEO27_OFF_RECONJ`] & `s234_fixedpose_dz*`
           [`C5, C6, C7, SCAN_*`] where `G_old` is defined at `z_old` with `tz ≈ 0`
           and every wafer must shift by exact `(0, 0, +dz_geo)` with ZERO pivot kick):
             `G_plane' = T(0, 0, +dz_geo) @ G_old @ T(0, 0, -dz_geo)`,  `L_mod' = L_mod`
             => `G_plane' @ T(+dz_geo) @ T_def == T(+dz_geo) @ G_old @ T_def`!
       Note: Naive unmodified `FASER-06` (`C2`) leaves `(R_plane - I) @ [0, 0, dz_geo]`
       (`Δx ≈ -1.84..-2.01 mm`, `149 μm` L0->L2 shear). Formula B eliminates it to
       `< 1e-12 mm` while delivering exact `Δz = -27.000000 mm`!
  4. Zero `2025-2026` SR data access (`NoRedQBlindingGuard-v3.2`), zero frozen
     Stage 231/232/233 edits, atomic `.s234.tmp` -> `os.replace` writes, strict
     `allow_nan=False` JSON serialization.
"""

from __future__ import annotations

import os

# Pin ALL 6+1 (+BLIS) single-thread CPU env vars BEFORE importing numpy!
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
# 1. Locked Stage 234 Constants, Grid & Paths
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage234_study" / "geom_align"
DEFAULT_S233_ALIGN_DIR = REPO_DIR / "workbook" / "stage233_study" / "align"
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

# Exact 7-point GeoModel dz_geo sweep grid (arch_plan_stage234.md §2.1.A)
DZ_GRID: tuple[tuple[str, float], ...] = (
    ("0000", 0.000),
    ("m1500", -15.000),
    ("m2200", -22.000),
    ("m2522", -25.220),
    ("m2700", -27.000),
    ("m2777", -27.772),
    ("m3000", -30.000),
)
DZ_GRID_MAP: dict[str, float] = dict(DZ_GRID)

# Nominal GeoModel SCTTopLevel-02 constants (verified on CVMFS geomDB_sqlite)
SCT_TOPLEVEL_SCT_ID = 8
SCT_TOPLEVEL_INTERFACE_ID = 9
NOMINAL_SCT_POSZ_MM = 1237.40
NOMINAL_INTERFACE_POSZ_MM = -3097.55
NOMINAL_Z_IFT_MM = NOMINAL_SCT_POSZ_MM + NOMINAL_INTERFACE_POSZ_MM  # -1860.150000 mm
NOMINAL_Z_ELEM0_IFT_MM: tuple[float, float, float] = (-1889.22, -1857.72, -1826.22)
NOMINAL_ACTS_ST0_APP1_BEAM_MM: tuple[float, float, float] = (
    -1885.1075,
    -1853.6075,
    -1822.1075,
)
ACTS_BEAM_COORD_TOL_MM = 15.0

# Exact FASERNU-05 Veto.Radiator (3.0 mm std::Wolfram) & Veto.Absorber (100.0 mm scint::Graphite)
# ACTS Material 5-vector: [X0_mm, L0_mm, Ar, Z, molarDensity_mol_per_mm3]
FASERNU05_WOLFRAM_Z_MM = -1744.65  # -1694.65 - 50.0
FASERNU05_WOLFRAM_HALF_XY_MM = 150.0
FASERNU05_WOLFRAM_THICKNESS_MM = 3.0
FASERNU05_WOLFRAM_MATERIAL: tuple[float, float, float, float, float] = (
    3.504,
    99.46,
    183.85,
    74.0,
    19.3 / (183.85 * 1000.0),  # 0.00010497688332880066 mol/mm^3
)
FASERNU05_GRAPHITE_Z_MM = -1693.15  # -1694.65 + 1.5
FASERNU05_GRAPHITE_HALF_XY_MM = 150.0
FASERNU05_GRAPHITE_THICKNESS_MM = 100.0
FASERNU05_GRAPHITE_MATERIAL: tuple[float, float, float, float, float] = (
    237.22222222222223,  # 42.70 g/cm^2 / 1.80 g/cm^3 * 10
    476.6666666666667,   # 85.80 g/cm^2 / 1.80 g/cm^3 * 10
    12.011,
    6.0,
    1.80 / (12.011 * 1000.0),  # 0.0001498626259262343 mol/mm^3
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
MC_IOV_RUN_END = 2147483647  # max int32 for WriteAlignmentAlg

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
    run_start: int
    run_end: int
    base_st123_pool: str
    base_ift_pool: str
    strip_base_ift_tilt: bool = True


ERA_SPECS_7: tuple[EraSpec, ...] = (
    EraSpec("2022", 1, 10000, "FASER-04_2022_Align.pool.root", "FASER-04_2022_Align.pool.root", True),
    EraSpec("2023", 10000, 13000, "FASER-06_2023_Align.pool.root", "FASER-06_2023_Align.pool.root", True),
    EraSpec("24pre", 13000, 15821, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", True),
    EraSpec("24CN", 15821, 16925, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", True),
    EraSpec("24post", 16925, 18500, "FASER-06_2024_Align.pool.root", "FASER-06_2024_Align.pool.root", True),
    EraSpec("2025", 18500, 21500, "FASER-06_2025_Align.pool.root", "FASER-06_2024_Align.pool.root", True),
    EraSpec("2026", 21500, 9999999, "FASER-06_2025_Align.pool.root", "FASER-06_2024_Align.pool.root", True),
)
ERA_SPEC_MAP: dict[str, EraSpec] = {s.key: s for s in ERA_SPECS_7}

# Official 4-year IOV specs for off_reconj_dz27 (contiguous across 2022-2025+)
OFF_RECONJ_SPECS: tuple[tuple[str, int, int, str], ...] = (
    ("2022", 1, 10000, "FASER-04_2022_Align.pool.root"),
    ("2023", 10000, 14000, "FASER-06_2023_Align.pool.root"),
    ("2024", 14000, 18500, "FASER-06_2024_Align.pool.root"),
    ("2025", 18500, 9999999, "FASER-06_2025_Align.pool.root"),
)

ERA_CANARY_RUNS: dict[str, int] = {
    "2022": 8500,
    "2023": 11705,
    "24pre": 14647,
    "24CN": 16068,
    "24post": 17100,
    "2025": 19650,
    "2026": 22500,
}


# ---------------------------------------------------------------------------
# 2. Atomic I/O, JSON Sanitization & Clean Env C Utilities
# ---------------------------------------------------------------------------

def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats with None."""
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
    tmp = path.with_name(f"{path.name}.s234.{os.getpid()}.tmp")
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
    tmp = dst.with_name(f"{dst.name}.s234.{os.getpid()}.tmp")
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
        set -eu
        if [[ $ENV_RC -ne 0 ]]; then
            echo "[s234_env_c] FATAL: stock 92edaf0d Env C setup failed (rc=$ENV_RC)" >&2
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
        raise RuntimeError(f"Stock 92edaf0d Env C command failed (rc={proc.returncode}): {cmd_str}{tail}")


def _stage_geomdb_in_cwd(work_dir: Path, geomdb_path: Path | None, dz_geo_mm: float) -> Path | None:
    """
    Per-job GeoModel SQLite isolation (arch_plan_stage234.md §2.1.A):
      - When `abs(dz_geo_mm) > 1e-6`: stages `work_dir/data/geomDB/geomDB_sqlite`
        so CORAL's `dblookup.xml` picks it up BEFORE CVMFS.
      - When `abs(dz_geo_mm) <= 1e-6`: asserts `work_dir/data/geomDB/geomDB_sqlite`
        does NOT exist (forcing pure CVMFS fallback!).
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
# 3. Exact SE(3) Algebra & GeoModel/COOL Pivot Re-Conjugation Primitives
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


def reconjugate_plane_wafer_equiv(G_plane: np.ndarray, dz_geo_mm: float) -> np.ndarray:
    """
    Formula A — Exact Wafer-Invariant Residual Re-Conjugation (audit_geomodel_234.md §4.2):
      `G_plane' = G_plane @ T(0, 0, -dz_geo_mm)`
    Satisfies `G_plane' @ T(0, 0, +dz_geo_mm) @ T_def == G_plane @ T_def` to `< 1e-12 mm`.
    Use when `G_plane` already encodes the desired physical `z` pose (e.g., `s234_erares_dz2700`
    matching `TRACKER-ALIGN-S233`, or `mc_cancel_p27` matching nominal MC `G_plane = I`).
    """
    return np.asarray(G_plane, dtype=np.float64) @ translate_z(-float(dz_geo_mm))


def reconjugate_plane_pure_dz_shift(G_plane: np.ndarray, dz_geo_mm: float) -> np.ndarray:
    """
    Formula B — Exact Pure-`dz_geo` Pivot-Shift Re-Conjugation:
      `G_plane' = T(0, 0, +dz_geo_mm) @ G_plane @ T(0, 0, -dz_geo_mm)`
    Satisfies `G_plane' @ T(0, 0, +dz_geo_mm) @ T_def == T(0, 0, +dz_geo_mm) @ G_plane @ T_def`
    to `< 1e-12 mm`. Every wafer moves by exact `(0, 0, +dz_geo_mm)` with ZERO transverse
    pivot-arm kick `(R_plane - I) @ [0, 0, dz_geo_mm]`.
    Use for `off_reconj_dz27` (`C3_GEO27_OFF_RECONJ`: `C0 -> C3` pure `-27 mm` shift on
    Official `FASER-06`) and `s234_fixedpose_dz*` (`C5, C6, C7, SCAN_*`).
    """
    dz = float(dz_geo_mm)
    return translate_z(dz) @ np.asarray(G_plane, dtype=np.float64) @ translate_z(-dz)


def reconjugate_station_and_plane_wafer_equiv(
    G_station: np.ndarray,
    G_plane: np.ndarray,
    dz_geo_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """General Level-3 + Level-2 exact wafer-invariant re-conjugation (audit_geomodel_234.md §4.2)."""
    dz = float(dz_geo_mm)
    G_st_new = np.asarray(G_station, dtype=np.float64) @ translate_z(-dz)
    G_pl_new = translate_z(dz) @ np.asarray(G_plane, dtype=np.float64) @ translate_z(-dz)
    return G_st_new, G_pl_new


def compute_pivot_arm_leak(G_plane: np.ndarray, dz_geo_mm: float) -> np.ndarray:
    """
    Analytic spurious displacement `(R_plane - I) @ [0, 0, dz_geo_mm]` [mm] injected if an
    unmodified COOL plane transform `G_plane` is loaded on top of shifted GeoModel `dz_geo_mm`.
    """
    R = np.asarray(G_plane, dtype=np.float64)[:3, :3]
    dv = np.array([0.0, 0.0, float(dz_geo_mm)], dtype=np.float64)
    return (R - np.eye(3, dtype=np.float64)) @ dv


def strip_ift_tilt_to_s1_at_z(
    G_plane: np.ndarray,
    z_elem0: float,
    target_rx_rad: float,
    target_ry_rad: float,
    *,
    zero_tz: bool = False,
) -> np.ndarray:
    """Strip `(rx, ry)` of `G_plane` at `z_elem0` to Station 1 mean `(target_rx, target_ry)`."""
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


def build_s234_ift_pose_at_nom(
    spec: EraSpec,
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    era_fit: Mapping[str, Any],
    mod_du_016661: Mapping[int, float] | None = None,
    mod_dg_016661: Mapping[int, float] | None = None,
    zero_tz: bool = False,
) -> tuple[dict[int, np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """
    Construct Station-0 `(G_target_by_ly, L_target_by_ly_phi_eta)` at nominal GeoModel `z_elem0`:
      - `zero_tz=False`: reproduces exact `TRACKER-ALIGN-S233` 48-wafer pose (`dz = dz_S233(era)`).
      - `zero_tz=True`: holds identical stripped transverse/rotation/24-module pose while
        forcing `tz_local == 0.000000 mm` on all 3 IFT planes (for `s234_fixedpose_dz*`).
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

    alpha_6dof = [float(v) for v in era_fit["alpha_base_applied"]]
    if zero_tz:
        alpha_6dof[2] = 0.0
    layer_dy = [float(v) for v in era_fit.get("layer_dy_mm_applied", [0.0, 0.0, 0.0])]
    layer_rz = [float(v) for v in era_fit.get("layer_rz_rad_applied", [0.0, 0.0, 0.0])]
    use_base_016661 = bool(era_fit.get("base_mod_inherited_from_016661", False))
    mod_du = {int(k): float(v) for k, v in era_fit.get("mod_du_mm_applied", {}).items()}
    mod_dg = {int(k): float(v) for k, v in era_fit.get("mod_dgamma_rad_applied", {}).items()}
    base_du = mod_du_016661 if use_base_016661 else None
    base_dg = mod_dg_016661 if use_base_016661 else None

    G_raw_by_ly: dict[int, np.ndarray] = {}
    G_target_by_ly: dict[int, np.ndarray] = {}
    for ly in (0, 1, 2):
        pid = plane_id_by_ly[ly]
        ze = z_elem0[f"0{ly}"]
        G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
        if spec.strip_base_ift_tilt:
            G_base = strip_ift_tilt_to_s1_at_z(G_raw, ze, rx_s1, ry_s1, zero_tz=zero_tz)
        elif zero_tz:
            tx_r, ty_r, _tz_r, rx_r, ry_r, rz_r = params_from_se3(unconjugate_z(G_raw, ze))
            G_base = conjugate_z(se3_from_params(tx_r, ty_r, 0.0, rx_r, ry_r, rz_r), ze)
        else:
            G_base = G_raw.copy()
        a_ly = [
            alpha_6dof[0],
            alpha_6dof[1] + layer_dy[ly],
            alpha_6dof[2],
            alpha_6dof[3],
            alpha_6dof[4],
            alpha_6dof[5] + layer_rz[ly],
        ]
        G_raw_by_ly[ly] = G_raw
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
        if base_du is not None or base_dg is not None:
            b_du = float(base_du.get(m_idx, 0.0)) if base_du else 0.0
            b_dg = float(base_dg.get(m_idx, 0.0)) if base_dg else 0.0
            L_curr = apply_global_module_delta_to_local(
                L_curr, G_target_by_ly[ly], T_mod_nom, b_du, b_dg
            )
        du = float(mod_du.get(m_idx, 0.0))
        dg = float(mod_dg.get(m_idx, 0.0))
        L_curr = apply_global_module_delta_to_local(L_curr, G_target_by_ly[ly], T_mod_nom, du, dg)
        L_target_by_tuple[(ly, phi, eta)] = L_curr

    return G_target_by_ly, L_target_by_tuple


# ---------------------------------------------------------------------------
# 4. Stage 1 (`--stage geomdb`): Patched `geomDB_sqlite` Builder & Verifier
# ---------------------------------------------------------------------------

def _sqlite_schema_and_table_hashes(
    db_path: Path,
    *,
    exclude_sct_interface_row: bool = True,
) -> tuple[str, dict[str, str]]:
    """Compute canonical schema digest and per-table content SHA-256 (read-only)."""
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
            if exclude_sct_interface_row and tbl == "SCTTOPLEVEL_DATA":
                rows = cur.execute(
                    "SELECT * FROM SCTTOPLEVEL_DATA WHERE SCTTOPLEVEL_DATA_ID != ? "
                    "ORDER BY SCTTOPLEVEL_DATA_ID",
                    (SCT_TOPLEVEL_INTERFACE_ID,),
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


def build_patched_geomdb_one(
    src_geomdb: Path,
    dst_geomdb: Path,
    dz_geo_mm: float,
    *,
    ref_schema_hash: str | None = None,
    ref_table_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """
    Create one patched `geomDB_sqlite` copy with `SCTTOPLEVEL_DATA.POSZ` for
    `SCTTOPLEVEL_DATA_ID = 9 ('Interface')` updated to `-3097.55 + dz_geo_mm`,
    verifying exact `z_IFT` delta (`< 1e-12 mm`) and ZERO schema/table drift!
    """
    if not src_geomdb.is_file():
        raise FileNotFoundError(f"Source geomDB_sqlite missing: {src_geomdb}")

    if ref_schema_hash is None or ref_table_hashes is None:
        ref_schema_hash, ref_table_hashes = _sqlite_schema_and_table_hashes(
            src_geomdb, exclude_sct_interface_row=True
        )

    dst_geomdb.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = dst_geomdb.with_name(f"{dst_geomdb.name}.s234.{os.getpid()}.tmp")
    try:
        shutil.copy2(src_geomdb, tmp_db)
        # Ensure writable mode on temporary copy (CVMFS files are read-only 0444)
        os.chmod(tmp_db, 0o644)

        dz = float(dz_geo_mm)
        expected_posz = NOMINAL_INTERFACE_POSZ_MM + dz
        expected_z_ift = NOMINAL_Z_IFT_MM + dz

        if abs(dz) > 0.0:
            con = sqlite3.connect(str(tmp_db))
            try:
                cur = con.cursor()
                cur.execute(
                    "UPDATE SCTTOPLEVEL_DATA SET POSZ = ? "
                    "WHERE SCTTOPLEVEL_DATA_ID = ? AND LABEL = 'Interface'",
                    (expected_posz, SCT_TOPLEVEL_INTERFACE_ID),
                )
                if cur.rowcount != 1:
                    raise RuntimeError(
                        f"Expected rowcount==1 updating SCTTOPLEVEL_DATA ID=9, got {cur.rowcount}"
                    )
                con.commit()
            finally:
                con.close()

        # Fail-closed read-only verification (including ALL non-POSZ columns on ID=9!)
        con_src = sqlite3.connect(f"file:{src_geomdb}?mode=ro", uri=True)
        try:
            src_row_ift_full = con_src.execute(
                "SELECT * FROM SCTTOPLEVEL_DATA WHERE SCTTOPLEVEL_DATA_ID = ?",
                (SCT_TOPLEVEL_INTERFACE_ID,),
            ).fetchone()
        finally:
            con_src.close()

        con_v = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
        try:
            cur_v = con_v.cursor()
            row_sct = cur_v.execute(
                "SELECT POSX, POSY, POSZ, LABEL FROM SCTTOPLEVEL_DATA WHERE SCTTOPLEVEL_DATA_ID = ?",
                (SCT_TOPLEVEL_SCT_ID,),
            ).fetchone()
            row_ift_full = cur_v.execute(
                "SELECT * FROM SCTTOPLEVEL_DATA WHERE SCTTOPLEVEL_DATA_ID = ?",
                (SCT_TOPLEVEL_INTERFACE_ID,),
            ).fetchone()
            row_ift = cur_v.execute(
                "SELECT POSX, POSY, POSZ, LABEL FROM SCTTOPLEVEL_DATA WHERE SCTTOPLEVEL_DATA_ID = ?",
                (SCT_TOPLEVEL_INTERFACE_ID,),
            ).fetchone()
        finally:
            con_v.close()

        if row_sct is None or row_sct[3] != "SCT":
            raise RuntimeError(f"Unexpected SCT row in {tmp_db}: {row_sct}")
        if row_ift is None or row_ift[3] != "Interface" or src_row_ift_full is None or row_ift_full is None:
            raise RuntimeError(f"Unexpected Interface row in {tmp_db}: {row_ift}")
        # Verify every column on ID=9 EXCEPT POSZ (index 3) is bit-identical to source DB
        if len(row_ift_full) != len(src_row_ift_full):
            raise RuntimeError(f"Column count drift on SCTTOPLEVEL_DATA ID=9 in {tmp_db}")
        for col_i, (v_new, v_src) in enumerate(zip(row_ift_full, src_row_ift_full)):
            if col_i == 3:  # POSZ
                continue
            if v_new != v_src:
                raise RuntimeError(
                    f"Unintended non-POSZ mutation on SCTTOPLEVEL_DATA ID=9 col {col_i}: "
                    f"got {v_new!r} vs source {v_src!r}"
                )

        sct_posz = float(row_sct[2])
        ift_posz = float(row_ift[2])
        z_ift_actual = sct_posz + ift_posz
        if abs(ift_posz - expected_posz) > 1.0e-12:
            raise RuntimeError(f"POSZ mismatch: got {ift_posz:.15f}, expected {expected_posz:.15f}")
        if abs(z_ift_actual - expected_z_ift) > 1.0e-12:
            raise RuntimeError(f"z_IFT mismatch: got {z_ift_actual:.15f}, expected {expected_z_ift:.15f}")

        new_schema_hash, new_table_hashes = _sqlite_schema_and_table_hashes(
            tmp_db, exclude_sct_interface_row=True
        )
        if new_schema_hash != ref_schema_hash:
            raise RuntimeError(f"Schema drift detected in {dst_geomdb}!")
        if dict(new_table_hashes) != dict(ref_table_hashes):
            diff_tbls = [
                k for k in set(new_table_hashes) | set(ref_table_hashes)
                if new_table_hashes.get(k) != ref_table_hashes.get(k)
            ]
            raise RuntimeError(f"Unintended table mutation in {dst_geomdb}: {diff_tbls}")

        os.replace(tmp_db, dst_geomdb)
    finally:
        if tmp_db.exists():
            try:
                tmp_db.unlink()
            except OSError:
                pass

    return {
        "path": str(dst_geomdb),
        "size_bytes": int(dst_geomdb.stat().st_size),
        "sha256": file_sha256(dst_geomdb),
        "dz_geo_mm": float(dz_geo_mm),
        "sct_posz_mm": sct_posz,
        "interface_posz_mm": ift_posz,
        "z_ift_mm": z_ift_actual,
        "dz_ift_verified_mm": z_ift_actual - NOMINAL_Z_IFT_MM,
        "n_tables_verified_identical": len(new_table_hashes),
        "zero_schema_drift": True,
    }


def stage_geomdb(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    geomdb_dir = out_dir / "geomdb"
    geomdb_dir.mkdir(parents=True, exist_ok=True)
    src_geomdb = Path(args.cvmfs_geomdb).resolve()

    ref_schema_hash, ref_table_hashes = _sqlite_schema_and_table_hashes(
        src_geomdb, exclude_sct_interface_row=True
    )
    entries: dict[str, Any] = {}
    for tag, dz in DZ_GRID:
        dst = geomdb_dir / f"geomDB_dz_{tag}.sqlite"
        rec = build_patched_geomdb_one(
            src_geomdb,
            dst,
            dz,
            ref_schema_hash=ref_schema_hash,
            ref_table_hashes=ref_table_hashes,
        )
        entries[tag] = rec
        print(
            f"[s234_geomdb] {tag:5s} dz={dz:+8.3f} mm -> z_IFT={rec['z_ift_mm']:+10.4f} mm "
            f"({rec['n_tables_verified_identical']} tables identical)"
        )

    report = {
        "schema_version": "s234_geomdb_build_report_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_geomdb": str(src_geomdb),
        "source_sha256": file_sha256(src_geomdb),
        "nominal_z_ift_mm": NOMINAL_Z_IFT_MM,
        "entries": entries,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(geomdb_dir / "geomdb_build_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 5. Stage 2 (`--stage matmaps`): `FASERNU-04` (24) & `FASERNU-05` (25) Mode-1 Maps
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
    """
    Build `FASERNU-04` (`24` surfaces) Mode-1 companion rotated material map by shifting
    `binUtility.transform.translation[0]` (`x_A`) on `(vol=2, lay in {2,4,6}, app=1)` by `+dz_geo_mm`.
    """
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
    """
    Build `FASERNU-05` (`25` surfaces, `TI12Data05` / `2025`) Mode-1 native rotated material map:
      - `vol=2, lay in {2,4,6}, app=1`: shift `translation[0]` by `+dz_geo_mm`.
      - `vol in {4, 7}` (`Veto.StationA`): unchanged.
      - `vol=9, lay=2, sen=1` (`Veto.Radiator`): `3.0 mm std::Wolfram` at `x_A = -1744.65 mm`,
        `±150 mm` (`t/X0 = 0.8562`).
      - NEW `vol=10, lay=2, sen=1` (`Veto.Absorber`): `100.0 mm scint::Graphite` at
        `x_A = -1693.15 mm`, `±150 mm` (`t/X0 = 0.4216`).
      - All original `FASERNU-04` entries with `volume >= 11`: increment `volume += 1`
        so active silicon becomes `vol in {2, 26, 28, 30}` and total surfaces = `25`!
    """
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
                    volume=9,
                    layer=2,
                    sensitive=1,
                    beam_x_mm=FASERNU05_WOLFRAM_Z_MM,
                    half_x_mm=FASERNU05_WOLFRAM_HALF_XY_MM,
                    half_y_mm=FASERNU05_WOLFRAM_HALF_XY_MM,
                    material_vec5=FASERNU05_WOLFRAM_MATERIAL,
                    thickness_mm=FASERNU05_WOLFRAM_THICKNESS_MM,
                )
            )
            new_entries.append(
                _make_2x2_slab_entry(
                    volume=10,
                    layer=2,
                    sensitive=1,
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

    if not saw_vol9:
        raise RuntimeError("Base FASERNU-04 material map missing vol=9 (Veto.Radiator)!")
    if sorted(shifted_layers) != [2, 4, 6]:
        raise RuntimeError(f"Expected to shift vol=2 layers [2,4,6], shifted {shifted_layers}")
    if len(new_entries) != 25:
        raise RuntimeError(f"Expected 25 surfaces in FASERNU-05 map, got {len(new_entries)}")

    si_vols = sorted({int(e["volume"]) for e in new_entries if e.get("approach") == 1})
    if si_vols != [2, 26, 28, 30]:
        raise RuntimeError(f"Unexpected FASERNU-05 silicon volumes: {si_vols} (expected [2,26,28,30])")

    doc["Surfaces"]["entries"] = new_entries
    return doc


def _load_official_verify_material_map_frame(
    calypso_install: Path | None = None,
    calypso_source: Path | None = None,
):
    """Load official `92edaf0d` `RotatedMaterialMap.verifyMaterialMapFrame` dynamically."""
    candidates: list[Path] = []
    if calypso_install is not None:
        candidates.append(calypso_install / "python" / "FaserActsGeometry" / "RotatedMaterialMap.py")
    if calypso_source is not None:
        candidates.append(
            calypso_source / "Tracking" / "Acts" / "FaserActsGeometry" / "python" / "RotatedMaterialMap.py"
        )
    for cand in candidates:
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_s234_rotated_matmap", str(cand))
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
    """
    Fail-closed Mode-1 material map audit:
      1. Uncompressed JSON (first byte `{`, not gzip `\\x1f\\x8b`).
      2. Passes `92edaf0d` `RotatedMaterialMap.verifyMaterialMapFrame(..., geometry_rotation=True)`.
      3. Exact surface count, silicon volumes, and Station-0 `translation[0] == nom + dz_geo_mm`.
      4. Mode-1 `|deltaBeam|` check at both `envMargin = 2.0 mm` and `7.0 mm` (`<= 15.0 mm`).
    """
    raw_head = path.read_bytes()[:4]
    if raw_head[:2] == b"\x1f\x8b" or not raw_head.lstrip().startswith(b"{"):
        raise RuntimeError(f"Material map must be uncompressed JSON: {path}")

    verify_fn, verify_src = _load_official_verify_material_map_frame(calypso_install, calypso_source)
    if verify_fn is None:
        raise RuntimeError(
            "FAIL-CLOSED MATMAP AUDIT: RotatedMaterialMap.verifyMaterialMapFrame could not be loaded "
            f"from calypso_install={calypso_install} or calypso_source={calypso_source}"
        )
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
            raise RuntimeError(f"{path}: half-rotated translation {tr['translation']} on vol={ent.get('volume')}")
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
    if max_beam_err > 1.0e-9:
        raise RuntimeError(f"{path}: Station-0 beam coord error {max_beam_err:.3e} mm")

    # Verify Mode-1 actual |surfBeamMm - mapBeamMm| <= 15.0 mm for both margin=2.0 and 7.0 mm
    mode1_deltas: dict[float, float] = {}
    for margin_mm in (2.0, 7.0):
        max_delta = 0.0
        for lay, nom_b in zip((2, 4, 6), NOMINAL_ACTS_ST0_APP1_BEAM_MM):
            surf_beam_mm = nom_b + float(dz_geo_mm) + margin_mm
            max_delta = max(max_delta, abs(surf_beam_mm - st0_beams[lay]))
        if max_delta > ACTS_BEAM_COORD_TOL_MM:
            raise RuntimeError(
                f"{path}: Mode-1 |deltaBeam|={max_delta:.4f} mm at margin={margin_mm} exceeds {ACTS_BEAM_COORD_TOL_MM} mm"
            )
        mode1_deltas[margin_mm] = max_delta

    # Fail-closed passive radiator verification for FASERNU-04 (24 surf) & FASERNU-05 (25 surf)
    if int(expected_surfaces) == 25:
        exp_w_x0 = FASERNU05_WOLFRAM_THICKNESS_MM / FASERNU05_WOLFRAM_MATERIAL[0]
        exp_g_x0 = FASERNU05_GRAPHITE_THICKNESS_MM / FASERNU05_GRAPHITE_MATERIAL[0]
        if 9 not in rad_x0_by_vol or 10 not in rad_x0_by_vol:
            raise RuntimeError(f"{path}: FASERNU-05 missing vol=9/10 passive radiator/absorber: {rad_x0_by_vol}")
        if abs(rad_beam_by_vol[9] - FASERNU05_WOLFRAM_Z_MM) > 1.0e-9:
            raise RuntimeError(f"{path}: FASERNU-05 vol=9 beam {rad_beam_by_vol[9]} != {FASERNU05_WOLFRAM_Z_MM}")
        if abs(rad_beam_by_vol[10] - FASERNU05_GRAPHITE_Z_MM) > 1.0e-9:
            raise RuntimeError(f"{path}: FASERNU-05 vol=10 beam {rad_beam_by_vol[10]} != {FASERNU05_GRAPHITE_Z_MM}")
        if abs(rad_x0_by_vol[9] - exp_w_x0) > 1.0e-6:
            raise RuntimeError(f"{path}: FASERNU-05 vol=9 t/X0 {rad_x0_by_vol[9]:.6f} != {exp_w_x0:.6f}")
        if abs(rad_x0_by_vol[10] - exp_g_x0) > 1.0e-6:
            raise RuntimeError(f"{path}: FASERNU-05 vol=10 t/X0 {rad_x0_by_vol[10]:.6f} != {exp_g_x0:.6f}")
    elif int(expected_surfaces) == 24:
        if 9 not in rad_x0_by_vol or abs(rad_beam_by_vol[9] - (-1694.65)) > 1.0e-9:
            raise RuntimeError(f"{path}: FASERNU-04 vol=9 Pb radiator check failed: {rad_beam_by_vol}")
        if abs(rad_x0_by_vol[9] - (100.0 / 5.61180141356803)) > 1.0e-4:
            raise RuntimeError(f"{path}: FASERNU-04 vol=9 Pb t/X0 mismatch: {rad_x0_by_vol[9]:.6f}")

    return {
        "path": str(path),
        "n_surfaces": len(entries),
        "silicon_volumes": si_vols,
        "dz_geo_mm": float(dz_geo_mm),
        "st0_app1_beam_mm": [st0_beams[2], st0_beams[4], st0_beams[6]],
        "radiator_beam_by_vol": rad_beam_by_vol,
        "radiator_x0_by_vol": rad_x0_by_vol,
        "radiator_total_x0": float(sum(rad_x0_by_vol.values())),
        "verified_by_official_RotatedMaterialMap": True,
        "verify_source": verify_src,
        "mode1_delta_at_margin2_mm": mode1_deltas[2.0],
        "mode1_delta_at_margin7_mm": mode1_deltas[7.0],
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
    fasernu04_rep: dict[str, Any] = {}
    fasernu05_rep: dict[str, Any] = {}

    for tag, dz in DZ_GRID:
        doc04 = build_fasernu04_matmap_dict(base_doc, dz)
        p04 = mat_dir / f"matmap_fasernu04_dz_{tag}.json"
        write_text_atomic(p04, json.dumps(doc04, separators=(",", ":"), allow_nan=False) + "\n")
        v04 = validate_matmap_file(
            p04,
            expected_surfaces=24,
            expected_si_vols=[2, 25, 27, 29],
            dz_geo_mm=dz,
            calypso_install=Path(args.calypso_install),
            calypso_source=Path(args.calypso_source),
        )
        fasernu04_rep[tag] = v04

        doc05 = build_fasernu05_matmap_dict(base_doc, dz)
        p05 = mat_dir / f"matmap_fasernu05_dz_{tag}.json"
        write_text_atomic(p05, json.dumps(doc05, separators=(",", ":"), allow_nan=False) + "\n")
        v05 = validate_matmap_file(
            p05,
            expected_surfaces=25,
            expected_si_vols=[2, 26, 28, 30],
            dz_geo_mm=dz,
            calypso_install=Path(args.calypso_install),
            calypso_source=Path(args.calypso_source),
        )
        fasernu05_rep[tag] = v05
        print(
            f"[s234_matmaps] {tag:5s} dz={dz:+8.3f} mm -> "
            f"FN04(24, rad={v04['radiator_total_x0']:.4f} X0) & "
            f"FN05(25, rad={v05['radiator_total_x0']:.4f} X0) PASS"
        )

    report = {
        "schema_version": "s234_matmaps_build_report_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_map": str(ref_map),
        "fasernu04": fasernu04_rep,
        "fasernu05": fasernu05_rep,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(mat_dir / "matmaps_build_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 6. Env C Athena Drivers (`WriteAlignmentAlg` & 192-Wafer `SiDetectorElement` Probe)
# ---------------------------------------------------------------------------

def _read_pool_pyroot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """Read `ConditionsContainerAlignableTransform_p1` via PyROOT inside stock `92edaf0d` Env C."""
    assert_clean_env_c_92edaf0d()
    import ROOT  # Lazy import: Env C ONLY!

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
    """Clean stock `92edaf0d` Athena 24.0.41 `WriteAlignmentAlg` driver for one IOV."""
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
    """
    1-event stock `92edaf0d` Athena driver dumping all 192 aligned/default `SiDetectorElement`
    transforms via inline Cling C++ (atomic `.s234.tmp` rename).
    """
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
        #include <map>
        #include <sstream>
        #include <string>

        int s234_dump_geomodel_probe(const char* out_json_path, bool use_cond_store, unsigned int run_number) {{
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
                        z_elem0[pkey] = static_cast<double>(defTf.translation()[2]);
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
            const std::string tmp_s = out_s + ".s234.tmp";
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

        class S234GeoProbeAlg(PyAthena.Alg):
            def __init__(self, name="S234GeoProbeAlg", use_cond_store=False):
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
                        raise RuntimeError("Cling failed to compile s234_dump_geomodel_probe!")
                    _CPP_PROBE_DECLARED = True
                rc = int(ROOT.s234_dump_geomodel_probe({str(out_json)!r}, self._use_cond_store, {int(run_number)}))
                if rc != 0:
                    raise RuntimeError(f"s234_dump_geomodel_probe failed with rc={{rc}}")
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
            if not {bool(is_mc)!r}:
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
        acc.addEventAlgo(S234GeoProbeAlg(use_cond_store={bool(use_cond_store)!r}), sequenceName="AthAlgSeq")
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


# ---------------------------------------------------------------------------
# 7. Stage 3 (`--stage cool`): Build All Stage 234 COOL DB Bundles in Env C
# ---------------------------------------------------------------------------

def _constants_from_targets(
    expected_planes: Mapping[int, np.ndarray],
    expected_modules: Mapping[str, Mapping[int, np.ndarray]],
    *,
    geom_probe: Mapping[str, Any],
    dz_geo_mm: float,
) -> dict[str, list[float]]:
    """
    Convert target global plane transforms (for shifted GeoModel `dz_geo_mm`) and local
    module transforms into `TrackerAlignDBTool` `AlignmentConstants` dict, unconjugating
    Station-0 planes around `z_elem0_shifted = z_elem0_nom + dz_geo_mm`!
    """
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}

    constants: dict[str, list[float]] = {
        "0": [0.0] * 6,
        "1": [0.0] * 6,
        "2": [0.0] * 6,
        "3": [0.0] * 6,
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
    """
    Build one multi-IOV (or single-IOV) COOL SQLite bundle + POOL files + PoolFileCatalog.xml
    running `WriteAlignmentAlg` inside an isolated CWD with `geomDB_dz_<tag>.sqlite` staged!
    Verifies `< 1e-11` matrix match on every plane and module in every IOV.
    """
    t0 = time.time()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix=f"s234_cool_{bundle_name}_", dir=str(bundle_dir)))
    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    try:
        era_dbs: list[tuple[str, Path]] = []
        catalog_entries: list[tuple[Path, Path]] = []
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

            max_err_stations = 0.0
            for _sid, M_st in rebuilt.get("/Tracker/Align/Stations", {}).items():
                max_err_stations = max(max_err_stations, float(np.max(np.abs(M_st - np.eye(4, dtype=np.float64)))))

            max_err_st0_p = 0.0
            max_err_st123_p = 0.0
            max_err_mods = 0.0
            reb_p = rebuilt.get("/Tracker/Align/Planes", {})
            for pid, M_exp in exp_planes.items():
                err = float(np.max(np.abs(reb_p[pid] - M_exp)))
                st = int(plane_id_map[pid]["station"])
                if st == 0:
                    max_err_st0_p = max(max_err_st0_p, err)
                else:
                    max_err_st123_p = max(max_err_st123_p, err)
            for fname, mmap in exp_modules.items():
                reb_m = rebuilt.get(fname, {})
                for mid, M_exp in mmap.items():
                    max_err_mods = max(max_err_mods, float(np.max(np.abs(reb_m[mid] - M_exp))))

            max_here = max(max_err_stations, max_err_st0_p, max_err_st123_p, max_err_mods)
            global_max_err = max(global_max_err, max_here)
            if max_here >= 1.0e-11:
                raise RuntimeError(
                    f"[{bundle_name}/{ekey}] POOL matrix verification FAILED: "
                    f"stations={max_err_stations:.2e}, st0={max_err_st0_p:.2e}, "
                    f"st123={max_err_st123_p:.2e}, mod={max_err_mods:.2e}"
                )

            final_pool = bundle_dir / out_pool_name
            copy_file_atomic(built_pool, final_pool)
            era_dbs.append((ekey, built_db))
            catalog_entries.append((built_cat, final_pool))
            iov_reports[ekey] = {
                "run_iov": [run_start, run_end],
                "out_pool": str(final_pool),
                "max_err_st0_planes": max_err_st0_p,
                "max_err_st123_planes": max_err_st123_p,
                "max_err_modules": max_err_mods,
                "ift_plane_constants_local": {
                    "00": constants["00"],
                    "01": constants["01"],
                    "02": constants["02"],
                },
            }

        merged_db_tmp = work_root / f"{db_filename}.s234.tmp"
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

        report = {
            "schema_version": "s234_cool_bundle_report_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "bundle_name": bundle_name,
            "dz_geo_mm": float(dz_geo_mm),
            "geomdb_used": str(geomdb_path) if geomdb_path is not None else None,
            "cool_db": str(final_db),
            "pool_catalog": str(final_cat),
            "dbname": dbname,
            "folder": COOL_FOLDER,
            "tag": cond_tag,
            "guids": guids,
            "max_pool_matrix_err": global_max_err,
            "sqlite_verification": cool_v,
            "iovs": iov_reports,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
        }
        write_json_atomic(bundle_dir / "build_report.json", report)
        print(
            f"[s234_cool] {bundle_name:24s} dz={dz_geo_mm:+8.3f} mm -> "
            f"{final_db.name} (n_iov={len(iov_specs)}, max_err={global_max_err:.2e}) PASS"
        )
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def stage_build_cool_bundles(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage cool` (stock `92edaf0d` Env C):
    Builds all Stage 234 COOL DB bundles:
      - `off_reconj_dz27` (`C3_GEO27_OFF_RECONJ`, pure `-27.0 mm` shift on Official COOL)
      - `s234_fixedpose_dz_<tag>` (all 7 `DZ_GRID` points, stripped `S233` fixed transverse pose, `tz_res == 0`)
      - `s234_erares_dz2700` (`C6_ERA_RES_DZ27`, exact `< 1e-11 mm` residual `TRACKER-ALIGN-S233` on `dz=-27.0 mm`)
      - `mc_cancel_p27` (`MC_CANCEL_P27`, `OFLP200` `tz=+27.0 mm` cancelling MC `dz_geo=-27.0 mm`)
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
        return json.loads((cool_root / "s234_cool_bundles_manifest.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    s233_dir = Path(args.s233_align_dir).resolve()
    params_path = s233_dir / "s233_ift_align_params.json"
    probe_path = s233_dir / "geomodel_probe.json"
    if not params_path.is_file() or not probe_path.is_file():
        raise FileNotFoundError(
            f"Read-only Stage 233 align inputs missing in {s233_dir}: "
            f"params={params_path.is_file()}, probe={probe_path.is_file()}"
        )

    params = json.loads(params_path.read_text(encoding="utf-8"))
    if (
        int(params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(params.get("blinding_leaked_data_2526", -1)) != 0
        or int(params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"BLINDING ABORT: invalid counters in {params_path}")
    geom_probe = json.loads(probe_path.read_text(encoding="utf-8"))

    pool_names = sorted(
        {s.base_st123_pool for s in ERA_SPECS_7}
        | {s.base_ift_pool for s in ERA_SPECS_7}
        | {p for _, _, _, p in OFF_RECONJ_SPECS}
    )
    official_pools = {pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names}
    # Fail-closed check: verify official POOL /Tracker/Align/Stations is empty/identity (< 1e-12)
    for pn, pdict in official_pools.items():
        for sid, M_st in pdict.get("/Tracker/Align/Stations", {}).items():
            err_st = float(np.max(np.abs(M_st - np.eye(4, dtype=np.float64))))
            if err_st >= 1.0e-12:
                raise RuntimeError(
                    f"FAIL-CLOSED STATIONS GUARD: official POOL {pn} has non-identity "
                    f"/Tracker/Align/Stations[{sid}] (max_err={err_st:.3e} >= 1e-12)!"
                )

    fit_24_ref = params["era_fits"].get("2024", params["era_fits"]["24CN"])
    mod_du_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_du_mm_applied", {}).items()}
    mod_dg_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_dgamma_rad_applied", {}).items()}

    plane_id_map = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map = {int(k): v for k, v in geom_probe["module_id_map"].items()}
    geomdb_dir = out_dir / "geomdb"

    want_filter: set[str] | None = None
    if args.only_bundles:
        want_filter = {s.strip() for s in str(args.only_bundles).split(",") if s.strip()}

    def _want(name: str) -> bool:
        return want_filter is None or name in want_filter

    manifest_path = cool_root / "s234_cool_bundles_manifest.json"
    manifest_bundles: dict[str, Any] = {}
    if want_filter is not None and manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(prev_manifest.get("bundles"), dict):
            manifest_bundles.update(prev_manifest["bundles"])

    # 1. `off_reconj_dz27`: Pure -27.0 mm shift on Official COOL (C3_GEO27_OFF_RECONJ)
    if _want("off_reconj_dz27"):
        dz_off = -27.000
        iov_specs_off: list[dict[str, Any]] = []
        for ykey, r_start, r_end, base_pool_name in OFF_RECONJ_SPECS:
            base_pool = official_pools[base_pool_name]
            exp_planes: dict[int, np.ndarray] = {}
            exp_mods: dict[str, dict[int, np.ndarray]] = {}
            for pid, pinfo in plane_id_map.items():
                st = int(pinfo["station"])
                G_old = base_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
                # Formula B: preserves (x, y) & orientation at z_piv - 27.0 with exact tz_total = dz_old - 27.0!
                exp_planes[pid] = (
                    reconjugate_plane_pure_dz_shift(G_old, dz_off) if st == 0 else G_old.copy()
                )
            for mid, minfo in module_id_map.items():
                fname = FOLDER_BY_ST_LY[(int(minfo["station"]), int(minfo["layer"]))]
                L_old = base_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
                exp_mods.setdefault(fname, {})[mid] = L_old.copy()
            iov_specs_off.append({
                "key": ykey,
                "run_start": r_start,
                "run_end": r_end,
                "out_pool": f"FASER-S234-OFF27_{ykey}_Align.pool.root",
                "expected_planes": exp_planes,
                "expected_modules": exp_mods,
            })
        manifest_bundles["off_reconj_dz27"] = _build_one_cool_bundle_env_c(
            cool_root / "off_reconj_dz27",
            bundle_name="off_reconj_dz27",
            db_filename="s234_off_reconj_dz27.db",
            catalog_filename="s234_off_reconj_dz27_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S234-OFF27",
            dbname=COOL_DB_DATA,
            dz_geo_mm=dz_off,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=iov_specs_off,
        )

    # 2. `s234_fixedpose_dz_<tag>`: Fixed stripped S233 transverse pose (tz_res == 0) across all 7 dz_geo
    fixed_nom_by_era: dict[str, tuple[dict[int, np.ndarray], dict[tuple[int, int, int], np.ndarray]]] = {}
    for tag, dz in DZ_GRID:
        bname = f"s234_fixedpose_dz_{tag}"
        if not _want(bname):
            continue
        if not fixed_nom_by_era:
            for spec in ERA_SPECS_7:
                fixed_nom_by_era[spec.key] = build_s234_ift_pose_at_nom(
                    spec,
                    geom_probe=geom_probe,
                    official_pools=official_pools,
                    era_fit=params["era_fits"][spec.key],
                    mod_du_016661=mod_du_016661,
                    mod_dg_016661=mod_dg_016661,
                    zero_tz=True,
                )
        iov_specs_fp: list[dict[str, Any]] = []
        for spec in ERA_SPECS_7:
            G_ift_nom, L_ift_nom = fixed_nom_by_era[spec.key]
            st123_pool = official_pools[spec.base_st123_pool]
            exp_planes = {}
            exp_mods: dict[str, dict[int, np.ndarray]] = {}
            for pid, pinfo in plane_id_map.items():
                st = int(pinfo["station"])
                ly = int(pinfo["layer"])
                if st == 0:
                    exp_planes[pid] = reconjugate_plane_pure_dz_shift(G_ift_nom[ly], dz)
                else:
                    exp_planes[pid] = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4)).copy()
            for mid, minfo in module_id_map.items():
                st = int(minfo["station"])
                ly = int(minfo["layer"])
                phi = int(minfo["phi"])
                eta = int(minfo["eta"])
                fname = FOLDER_BY_ST_LY[(st, ly)]
                if st == 0:
                    exp_mods.setdefault(fname, {})[mid] = L_ift_nom[(ly, phi, eta)].copy()
                else:
                    exp_mods.setdefault(fname, {})[mid] = st123_pool.get(fname, {}).get(mid, np.eye(4)).copy()
            iov_specs_fp.append({
                "key": spec.key,
                "run_start": spec.run_start,
                "run_end": spec.run_end,
                "out_pool": f"FASER-S234-FP-{tag.upper()}_{spec.key}_Align.pool.root",
                "expected_planes": exp_planes,
                "expected_modules": exp_mods,
            })
        manifest_bundles[bname] = _build_one_cool_bundle_env_c(
            cool_root / bname,
            bundle_name=bname,
            db_filename=f"{bname}.db",
            catalog_filename=f"{bname}_PoolFileCatalog.xml",
            cond_tag=f"TRACKER-ALIGN-S234-FP-{tag.upper()}",
            dbname=COOL_DB_DATA,
            dz_geo_mm=dz,
            geomdb_path=(geomdb_dir / f"geomDB_dz_{tag}.sqlite") if abs(dz) > 1.0e-6 else None,
            geom_probe=geom_probe,
            iov_specs=iov_specs_fp,
        )

    # 3. `s234_erares_dz2700`: Exact residual TRACKER-ALIGN-S233 on dz_geo=-27.0 mm (< 1e-11 mm wafer equiv!)
    if _want("s234_erares_dz2700"):
        dz_er = -27.000
        iov_specs_er: list[dict[str, Any]] = []
        for spec in ERA_SPECS_7:
            G_s233, L_s233 = build_s234_ift_pose_at_nom(
                spec,
                geom_probe=geom_probe,
                official_pools=official_pools,
                era_fit=params["era_fits"][spec.key],
                mod_du_016661=mod_du_016661,
                mod_dg_016661=mod_dg_016661,
                zero_tz=False,
            )
            st123_pool = official_pools[spec.base_st123_pool]
            exp_planes = {}
            exp_mods = {}
            for pid, pinfo in plane_id_map.items():
                st = int(pinfo["station"])
                ly = int(pinfo["layer"])
                if st == 0:
                    # Formula A: G_plane' = G_S233 @ T(0, 0, -(-27.0)) -> exact wafer identity with S233!
                    exp_planes[pid] = reconjugate_plane_wafer_equiv(G_s233[ly], dz_er)
                else:
                    exp_planes[pid] = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4)).copy()
            for mid, minfo in module_id_map.items():
                st = int(minfo["station"])
                ly = int(minfo["layer"])
                phi = int(minfo["phi"])
                eta = int(minfo["eta"])
                fname = FOLDER_BY_ST_LY[(st, ly)]
                if st == 0:
                    exp_mods.setdefault(fname, {})[mid] = L_s233[(ly, phi, eta)].copy()
                else:
                    exp_mods.setdefault(fname, {})[mid] = st123_pool.get(fname, {}).get(mid, np.eye(4)).copy()
            iov_specs_er.append({
                "key": spec.key,
                "run_start": spec.run_start,
                "run_end": spec.run_end,
                "out_pool": f"FASER-S234-ERARES27_{spec.key}_Align.pool.root",
                "expected_planes": exp_planes,
                "expected_modules": exp_mods,
            })
        manifest_bundles["s234_erares_dz2700"] = _build_one_cool_bundle_env_c(
            cool_root / "s234_erares_dz2700",
            bundle_name="s234_erares_dz2700",
            db_filename="s234_erares_dz2700.db",
            catalog_filename="s234_erares_dz2700_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S234-ERARES27",
            dbname=COOL_DB_DATA,
            dz_geo_mm=dz_er,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=iov_specs_er,
        )

    # 4. `mc_cancel_p27`: OFLP200 tz=+27.0 mm cancelling MC dz_geo=-27.0 mm
    if _want("mc_cancel_p27"):
        dz_mc = -27.000
        exp_planes_mc: dict[int, np.ndarray] = {}
        exp_mods_mc: dict[str, dict[int, np.ndarray]] = {}
        for pid, pinfo in plane_id_map.items():
            st = int(pinfo["station"])
            exp_planes_mc[pid] = (
                reconjugate_plane_wafer_equiv(np.eye(4, dtype=np.float64), dz_mc)
                if st == 0
                else np.eye(4, dtype=np.float64)
            )
        for mid, minfo in module_id_map.items():
            fname = FOLDER_BY_ST_LY[(int(minfo["station"]), int(minfo["layer"]))]
            exp_mods_mc.setdefault(fname, {})[mid] = np.eye(4, dtype=np.float64)
        manifest_bundles["mc_cancel_p27"] = _build_one_cool_bundle_env_c(
            cool_root / "mc_cancel_p27",
            bundle_name="mc_cancel_p27",
            db_filename="s234_mc_cancel_p27.db",
            catalog_filename="s234_mc_cancel_p27_PoolFileCatalog.xml",
            cond_tag="TRACKER-ALIGN-S234-MCCANCEL27",
            dbname=COOL_DB_MC,
            dz_geo_mm=dz_mc,
            geomdb_path=geomdb_dir / "geomDB_dz_m2700.sqlite",
            geom_probe=geom_probe,
            iov_specs=[{
                "key": "mc",
                "run_start": MC_IOV_RUN_START,
                "run_end": MC_IOV_RUN_END,
                "out_pool": "FASER-S234-MCCANCEL27_Align.pool.root",
                "expected_planes": exp_planes_mc,
                "expected_modules": exp_mods_mc,
            }],
        )

    manifest = {
        "schema_version": "s234_cool_bundles_manifest_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "bundles": manifest_bundles,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(cool_root / "s234_cool_bundles_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 8. Stage 4 (`--stage verify_canary`): Live 92edaf0d `< 0.5 um` & `< 1e-11 mm` Proof
# ---------------------------------------------------------------------------

def _run_probe_case_env_c(
    work_root: Path,
    case_name: str,
    *,
    calypso_install: Path,
    run_number: int,
    dz_geo_mm: float,
    geomdb_path: Path | None,
    is_mc: bool = False,
    global_tag: str = "OFLCOND-FASER-06",
    align_sqlite: Path | None = None,
    align_catalog: Path | None = None,
    use_cond_store: bool = True,
) -> dict[str, Any]:
    cdir = work_root / f"probe_{case_name}"
    cdir.mkdir(parents=True, exist_ok=True)
    _stage_geomdb_in_cwd(cdir, geomdb_path, dz_geo_mm)
    drv = cdir / f"run_{case_name}.py"
    out_json = cdir / f"{case_name}.json"
    _write_geomodel_probe_driver_92edaf0d(
        drv,
        out_json,
        calypso_install=calypso_install,
        run_number=run_number,
        is_mc=is_mc,
        global_tag=global_tag,
        align_sqlite=align_sqlite,
        align_catalog=align_catalog,
        use_cond_store=use_cond_store,
    )
    proc = subprocess.run([sys.executable, str(drv)], cwd=cdir, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Live 92edaf0d probe failed [{case_name}]:\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def _compare_192_wafers(
    probe_a: Mapping[str, Any],
    probe_b: Mapping[str, Any],
    *,
    expected_st0_shift_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, float]:
    """Compare all 192 wafers at 5 local corners per wafer (center + 4 corners)."""
    by_hash_b = {int(w["wafer_hash"]): w for w in probe_b["wafer_frames"]}
    test_pts = np.array([
        [0.0, 0.0, 0.0],
        [+31.8, +31.8, 0.0],
        [-31.8, +31.8, 0.0],
        [+31.8, -31.8, 0.0],
        [-31.8, -31.8, 0.0],
    ], dtype=np.float64)
    exp_shift = np.asarray(expected_st0_shift_xyz_mm, dtype=np.float64)

    max_st0_3d_mm = 0.0
    max_st0_xy_mm = 0.0
    max_st0_z_mm = 0.0
    max_st123_3d_mm = 0.0
    st0_raw_diffs: list[np.ndarray] = []

    for wa in probe_a["wafer_frames"]:
        wh = int(wa["wafer_hash"])
        st = int(wa["station"])
        wb = by_hash_b[wh]
        Ta = np.eye(4, dtype=np.float64)
        Ta[:3, :] = np.asarray(wa["transform_3x4"], dtype=np.float64)
        Tb = np.eye(4, dtype=np.float64)
        Tb[:3, :] = np.asarray(wb["transform_3x4"], dtype=np.float64)
        pa = apply_se3_points(Ta, test_pts)
        pb = apply_se3_points(Tb, test_pts)
        diff = pa - pb
        if st == 0:
            st0_raw_diffs.append(diff[0])
            res = diff - exp_shift[None, :]
            max_st0_xy_mm = max(max_st0_xy_mm, float(np.max(np.abs(res[:, :2]))))
            max_st0_z_mm = max(max_st0_z_mm, float(np.max(np.abs(res[:, 2]))))
            max_st0_3d_mm = max(max_st0_3d_mm, float(np.max(np.linalg.norm(res, axis=1))))
        else:
            max_st123_3d_mm = max(max_st123_3d_mm, float(np.max(np.linalg.norm(diff, axis=1))))

    mean_raw = np.mean(np.vstack(st0_raw_diffs), axis=0)
    return {
        "max_st0_3d_diff_mm": max_st0_3d_mm,
        "max_st0_xy_diff_mm": max_st0_xy_mm,
        "max_st0_z_diff_mm": max_st0_z_mm,
        "max_st123_3d_diff_mm": max_st123_3d_mm,
        "max_all_192_3d_diff_mm": max(max_st0_3d_mm, max_st123_3d_mm),
        "mean_st0_raw_dxyz_mm": [float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2])],
    }


def stage_verify_canary(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage verify_canary` (stock `92edaf0d` Env C):
      1. 7-era Level-A vs Level-B `< 0.5 um` canary AND live `s234_erares_dz2700` vs
         `s233_orig` `< 1e-11 mm` 192-wafer equivalence proof (`C6_ERA_RES_DZ27` vs `C8b`).
      2. `off_reconj_dz27` (`C3`) vs `C0` pure `(0, 0, -27.0 mm)` proof (`< 1e-11 mm`) +
         `C2` naive `FASER-06` pivot-trap measurement (`2023` & `2024`).
      3. `mc_cancel_p27` (`OFLP200`) vs nominal MC `< 1e-11 mm` 192-wafer cancellation proof.
      4. `s234_fixedpose` transverse invariance check (`m2522` vs `m2700` vs `m2777`).
    """
    out_dir = Path(args.out_dir).resolve()
    if args.athena_subprocess:
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--stage", "verify_canary",
            "--out-dir", str(out_dir),
            "--s233-align-dir", str(args.s233_align_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--calypso-install", str(args.calypso_install),
            "--asetup-faser", str(args.asetup_faser),
        ]
        _run_in_clean_env_c_92edaf0d_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            calypso_92edaf0d_install=Path(args.calypso_install),
            log_path=out_dir / "verify_canary_env_c.log",
        )
        return json.loads((out_dir / "s234_level_a_vs_b_canary.json").read_text(encoding="utf-8"))

    assert_clean_env_c_92edaf0d()
    t0 = time.time()
    s233_dir = Path(args.s233_align_dir).resolve()
    geomdb_dir = out_dir / "geomdb"
    cool_root = out_dir / "cool"

    params = json.loads((s233_dir / "s233_ift_align_params.json").read_text(encoding="utf-8"))
    if (
        int(params.get("n_sr_events_in_align_fit", -1)) != 0
        or int(params.get("blinding_leaked_data_2526", -1)) != 0
        or int(params.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError("BLINDING ABORT: invalid counters in s233_ift_align_params.json")

    geom_probe_nom = json.loads((s233_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
    nom_by_hash = {int(w["wafer_hash"]): w for w in geom_probe_nom["wafer_frames"]}
    side0_mod_tf = _extract_side0_mod_tf_by_tuple(geom_probe_nom)
    plane_id_by_st_ly = {
        (int(p["station"]), int(p["layer"])): int(pid_s)
        for pid_s, p in geom_probe_nom["plane_id_map"].items()
    }
    mod_id_by_tuple = {
        (int(m["station"]), int(m["layer"]), int(m["phi"]), int(m["eta"])): int(mid_s)
        for mid_s, m in geom_probe_nom["module_id_map"].items()
    }
    pool_names = sorted({s.base_st123_pool for s in ERA_SPECS_7} | {s.base_ift_pool for s in ERA_SPECS_7})
    official_pools = {pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names}
    fit_24_ref = params["era_fits"].get("2024", params["era_fits"]["24CN"])
    mod_du_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_du_mm_applied", {}).items()}
    mod_dg_016661 = {int(k): float(v) for k, v in fit_24_ref.get("mod_dgamma_rad_applied", {}).items()}

    db_erares = cool_root / "s234_erares_dz2700" / "s234_erares_dz2700.db"
    cat_erares = cool_root / "s234_erares_dz2700" / "s234_erares_dz2700_PoolFileCatalog.xml"
    db_s233 = s233_dir / "s233_tracker_align.db"
    cat_s233 = s233_dir / "s233_align_PoolFileCatalog.xml"
    db_off27 = cool_root / "off_reconj_dz27" / "s234_off_reconj_dz27.db"
    cat_off27 = cool_root / "off_reconj_dz27" / "s234_off_reconj_dz27_PoolFileCatalog.xml"
    db_mc27 = cool_root / "mc_cancel_p27" / "s234_mc_cancel_p27.db"
    cat_mc27 = cool_root / "mc_cancel_p27" / "s234_mc_cancel_p27_PoolFileCatalog.xml"
    gdb_m2700 = geomdb_dir / "geomDB_dz_m2700.sqlite"
    gdb_m2522 = geomdb_dir / "geomDB_dz_m2522.sqlite"
    gdb_m2777 = geomdb_dir / "geomDB_dz_m2777.sqlite"

    work_root = Path(tempfile.mkdtemp(prefix="s234_canary_", dir=str(out_dir)))
    calypso_inst = Path(args.calypso_install).resolve()
    test_pts = np.array([
        [0.0, 0.0, 0.0], [+31.8, +31.8, 0.0], [-31.8, +31.8, 0.0],
        [+31.8, -31.8, 0.0], [-31.8, -31.8, 0.0],
    ], dtype=np.float64)

    try:
        # 1. 7-Era Level-A vs Level-B AND C6_ERA_RES_DZ27 vs S233_orig (< 1e-11 mm)
        per_era_canary: dict[str, Any] = {}
        global_max_level_ab_mm = 0.0
        global_max_c8_equiv_mm = 0.0
        for spec in ERA_SPECS_7:
            ekey = spec.key
            run_no = ERA_CANARY_RUNS[ekey]
            probe_s234 = _run_probe_case_env_c(
                work_root,
                f"erares27_{ekey}",
                calypso_install=calypso_inst,
                run_number=run_no,
                dz_geo_mm=-27.000,
                geomdb_path=gdb_m2700,
                align_sqlite=db_erares,
                align_catalog=cat_erares,
            )
            probe_s233 = _run_probe_case_env_c(
                work_root,
                f"s233orig_{ekey}",
                calypso_install=calypso_inst,
                run_number=run_no,
                dz_geo_mm=0.000,
                geomdb_path=None,
                align_sqlite=db_s233,
                align_catalog=cat_s233,
            )

            # Verify unaligned GeoModel def_transform shift == -27.000000 mm
            st0_def_z = [
                float(w["def_transform_3x4"][2][3])
                for w in probe_s234["wafer_frames"]
                if int(w["station"]) == 0
            ]
            dz_geo_meas = float(np.mean(st0_def_z)) - NOMINAL_Z_IFT_MM
            if abs(dz_geo_meas - (-27.000)) > 1.0e-6:
                raise RuntimeError(f"[{ekey}] Shifted geomDB def_z mismatch: dz={dz_geo_meas:.8f}")

            # Compare live S234 (dz_geo=-27 + erares) vs analytic Level-B
            G_s233, L_s233 = build_s234_ift_pose_at_nom(
                spec,
                geom_probe=geom_probe_nom,
                official_pools=official_pools,
                era_fit=params["era_fits"][ekey],
                mod_du_016661=mod_du_016661,
                mod_dg_016661=mod_dg_016661,
                zero_tz=False,
            )
            st123_pool = official_pools[spec.base_st123_pool]
            max_ab_mm = 0.0
            for wa in probe_s234["wafer_frames"]:
                wh = int(wa["wafer_hash"])
                st = int(wa["station"])
                ly = int(wa["layer"])
                phi = int(wa["phi"])
                eta = int(wa["eta"])
                Ta = np.eye(4, dtype=np.float64)
                Ta[:3, :] = np.asarray(wa["transform_3x4"], dtype=np.float64)
                T_nom = np.eye(4, dtype=np.float64)
                T_nom[:3, :] = np.asarray(nom_by_hash[wh]["def_transform_3x4"], dtype=np.float64)
                T_mod_nom = side0_mod_tf[(st, ly, phi, eta)]
                if st == 0:
                    Tb = G_s233[ly] @ T_mod_nom @ L_s233[(ly, phi, eta)] @ se3_inverse(T_mod_nom) @ T_nom
                else:
                    Gp = st123_pool.get("/Tracker/Align/Planes", {}).get(plane_id_by_st_ly[(st, ly)], np.eye(4))
                    Lm = st123_pool.get(FOLDER_BY_ST_LY[(st, ly)], {}).get(mod_id_by_tuple[(st, ly, phi, eta)], np.eye(4))
                    Tb = Gp @ T_mod_nom @ Lm @ se3_inverse(T_mod_nom) @ T_nom
                err = float(np.max(np.linalg.norm(apply_se3_points(Ta, test_pts) - apply_se3_points(Tb, test_pts), axis=1)))
                max_ab_mm = max(max_ab_mm, err)

            # Live 192-wafer comparison against s233_orig (C6_ERA_RES_DZ27 vs C8b equivalence!)
            c8_cmp = _compare_192_wafers(probe_s234, probe_s233, expected_st0_shift_xyz_mm=(0.0, 0.0, 0.0))
            max_c8_mm = float(c8_cmp["max_all_192_3d_diff_mm"])
            global_max_level_ab_mm = max(global_max_level_ab_mm, max_ab_mm)
            global_max_c8_equiv_mm = max(global_max_c8_equiv_mm, max_c8_mm)

            passed = (max_ab_mm < 5.0e-4) and (max_c8_mm < 1.0e-11)
            per_era_canary[ekey] = {
                "run_number": run_no,
                "dz_geo_measured_mm": dz_geo_meas,
                "max_3d_wafer_diff_level_a_vs_b_mm": max_ab_mm,
                "max_3d_wafer_diff_level_a_vs_b_um": 1.0e3 * max_ab_mm,
                "max_3d_wafer_diff_vs_s233_orig_mm": max_c8_mm,
                "pass_lt_0p5_um": max_ab_mm < 5.0e-4,
                "pass_lt_1e11_mm": max_c8_mm < 1.0e-11,
            }
            print(
                f"  [CANARY {ekey:6s}] dz_geo={dz_geo_meas:+8.4f} mm | "
                f"A-vs-B={max_ab_mm:.3e} mm | S234-vs-S233={max_c8_mm:.3e} mm -> {'PASS' if passed else 'FAIL'}"
            )
            if not passed:
                raise RuntimeError(f"Gate C2/C3 canary FAILED on {ekey}: {per_era_canary[ekey]}")

        # 2. C3 (off_reconj_dz27) vs C0 pure (0,0,-27) & C2 naive pivot-trap proof (all 4 years: 2022-2025)
        off_reconj_checks: dict[str, Any] = {}
        for ykey, run_no, gtag_yr in (
            ("2022", 8294, "OFLCOND-FASER-04"),
            ("2023", 11705, "OFLCOND-FASER-06"),
            ("2024", 16661, "OFLCOND-FASER-06"),
            ("2025", 19650, "OFLCOND-FASER-06"),
        ):
            p_c0 = _run_probe_case_env_c(
                work_root, f"c0_{ykey}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=0.0, geomdb_path=None,
                global_tag=gtag_yr, align_sqlite=None, align_catalog=None,
            )
            p_c2 = _run_probe_case_env_c(
                work_root, f"c2_{ykey}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=-27.0, geomdb_path=gdb_m2700,
                global_tag=gtag_yr, align_sqlite=None, align_catalog=None,
            )
            p_c3 = _run_probe_case_env_c(
                work_root, f"c3_{ykey}", calypso_install=calypso_inst,
                run_number=run_no, dz_geo_mm=-27.0, geomdb_path=gdb_m2700,
                global_tag=gtag_yr, align_sqlite=db_off27, align_catalog=cat_off27,
            )
            cmp_c3 = _compare_192_wafers(p_c3, p_c0, expected_st0_shift_xyz_mm=(0.0, 0.0, -27.0))
            cmp_c2 = _compare_192_wafers(p_c2, p_c0, expected_st0_shift_xyz_mm=(0.0, 0.0, -27.0))
            if cmp_c3["max_all_192_3d_diff_mm"] >= 1.0e-11:
                raise RuntimeError(f"C3 off_reconj_dz27 pure-shift check FAILED [{ykey}]: {cmp_c3}")
            off_reconj_checks[ykey] = {
                "run_number": run_no,
                "global_tag": gtag_yr,
                "c3_vs_c0_pure_dz27_check": cmp_c3,
                "c2_naive_vs_c0_pivot_leak": cmp_c2,
                "pass_c3_lt_1e11_mm": cmp_c3["max_all_192_3d_diff_mm"] < 1.0e-11,
            }

        # 3. MC cancellation proof (OFLP200: geomDB -27 mm + mc_cancel_p27 vs nominal MC)
        p_mc_nom = _run_probe_case_env_c(
            work_root, "mc_nom", calypso_install=calypso_inst,
            run_number=100010, dz_geo_mm=0.0, geomdb_path=None,
            is_mc=True, global_tag="OFLCOND-FASER-06", use_cond_store=False,
        )
        p_mc_cancel = _run_probe_case_env_c(
            work_root, "mc_cancel_p27", calypso_install=calypso_inst,
            run_number=100010, dz_geo_mm=-27.0, geomdb_path=gdb_m2700,
            is_mc=True, global_tag="OFLCOND-FASER-06",
            align_sqlite=db_mc27, align_catalog=cat_mc27, use_cond_store=True,
        )
        cmp_mc = _compare_192_wafers(p_mc_cancel, p_mc_nom, expected_st0_shift_xyz_mm=(0.0, 0.0, 0.0))
        if cmp_mc["max_all_192_3d_diff_mm"] >= 1.0e-11:
            raise RuntimeError(f"MC mc_cancel_p27 cancellation check FAILED: {cmp_mc}")

        # 4. Fixed-pose transverse invariance check across m2522 / m2700 / m2777
        p_fp2522 = _run_probe_case_env_c(
            work_root, "fp_m2522", calypso_install=calypso_inst,
            run_number=16661, dz_geo_mm=-25.220, geomdb_path=gdb_m2522,
            align_sqlite=cool_root / "s234_fixedpose_dz_m2522" / "s234_fixedpose_dz_m2522.db",
            align_catalog=cool_root / "s234_fixedpose_dz_m2522" / "s234_fixedpose_dz_m2522_PoolFileCatalog.xml",
        )
        p_fp2700 = _run_probe_case_env_c(
            work_root, "fp_m2700", calypso_install=calypso_inst,
            run_number=16661, dz_geo_mm=-27.000, geomdb_path=gdb_m2700,
            align_sqlite=cool_root / "s234_fixedpose_dz_m2700" / "s234_fixedpose_dz_m2700.db",
            align_catalog=cool_root / "s234_fixedpose_dz_m2700" / "s234_fixedpose_dz_m2700_PoolFileCatalog.xml",
        )
        p_fp2777 = _run_probe_case_env_c(
            work_root, "fp_m2777", calypso_install=calypso_inst,
            run_number=16661, dz_geo_mm=-27.772, geomdb_path=gdb_m2777,
            align_sqlite=cool_root / "s234_fixedpose_dz_m2777" / "s234_fixedpose_dz_m2777.db",
            align_catalog=cool_root / "s234_fixedpose_dz_m2777" / "s234_fixedpose_dz_m2777_PoolFileCatalog.xml",
        )
        cmp_fp_27_25 = _compare_192_wafers(p_fp2700, p_fp2522, expected_st0_shift_xyz_mm=(0.0, 0.0, -27.000 - (-25.220)))
        cmp_fp_277_27 = _compare_192_wafers(p_fp2777, p_fp2700, expected_st0_shift_xyz_mm=(0.0, 0.0, -27.772 - (-27.000)))
        if max(cmp_fp_27_25["max_all_192_3d_diff_mm"], cmp_fp_277_27["max_all_192_3d_diff_mm"]) >= 1.0e-11:
            raise RuntimeError(f"Fixed-pose transverse invariance FAILED: {cmp_fp_27_25}, {cmp_fp_277_27}")

        report = {
            "schema_version": "s234_level_a_vs_b_canary_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "runtime_base": "92edaf0d_stock",
            "max_3d_wafer_diff_mm": global_max_level_ab_mm,
            "max_3d_wafer_diff_um": 1.0e3 * global_max_level_ab_mm,
            "max_c6_erares_vs_s233_orig_192_wafer_diff_mm": global_max_c8_equiv_mm,
            "pass_gate_c2_lt_0p5_um": global_max_level_ab_mm < 5.0e-4,
            "pass_gate_c3_lt_1e11_mm": global_max_c8_equiv_mm < 1.0e-11,
            "per_era_erares_dz2700": per_era_canary,
            "off_reconj_dz27_checks": off_reconj_checks,
            "mc_cancel_p27_check": {
                **cmp_mc,
                "pass_lt_1e11_mm": cmp_mc["max_all_192_3d_diff_mm"] < 1.0e-11,
            },
            "fixedpose_invariance_checks": {
                "m2700_vs_m2522": cmp_fp_27_25,
                "m2777_vs_m2700": cmp_fp_277_27,
                "pass_lt_1e11_mm": True,
            },
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
        }
        write_json_atomic(out_dir / "s234_level_a_vs_b_canary.json", report)
        print(
            f"[s234_canary] ALL PASS: max A-vs-B={global_max_level_ab_mm:.3e} mm, "
            f"C6_ERA_RES vs S233_orig={global_max_c8_equiv_mm:.3e} mm, "
            f"MC_CANCEL={cmp_mc['max_all_192_3d_diff_mm']:.3e} mm"
        )
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 234 Track 1: Patched geomDB_sqlite, Mode-1 Material Maps, COOL Re-Conjugator & Canary"
    )
    p.add_argument(
        "--stage",
        required=True,
        choices=("geomdb", "matmaps", "cool", "verify_canary", "all"),
        help="Execution stage",
    )
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory under workbook/stage234_study/geom_align")
    p.add_argument("--cvmfs-geomdb", default=str(DEFAULT_CVMFS_GEOMDB), help="Reference CVMFS geomDB_sqlite")
    p.add_argument("--ref-matmap-fasernu04", default=str(DEFAULT_REF_MATMAP_FASERNU04), help="Frozen uncompressed FASERNU-04 rotated JSON")
    p.add_argument("--s233-align-dir", default=str(DEFAULT_S233_ALIGN_DIR), help="Read-only Stage 233 align directory")
    p.add_argument("--poolcond-dir", default=str(DEFAULT_CVMFS_POOLCOND), help="CVMFS poolcond directory")
    p.add_argument("--calypso-install", default=str(DEFAULT_CALYPSO_92EDAF0D_INSTALL), help="Stock 92edaf0d install directory")
    p.add_argument("--calypso-source", default=str(DEFAULT_CALYPSO_SOURCE), help="Read-only 92edaf0d Calypso source tree")
    p.add_argument("--asetup-faser", default=str(DEFAULT_ASETUP_FASER), help="asetup.faser path")
    p.add_argument("--only-bundles", default="", help="Optional comma-separated COOL bundle filter")
    p.add_argument(
        "--athena-subprocess",
        action="store_true",
        help="Spawn clean env -i stock 92edaf0d Env C subprocess for cool / verify_canary stages",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stage == "geomdb":
        stage_geomdb(args)
    elif args.stage == "matmaps":
        stage_matmaps(args)
    elif args.stage == "cool":
        stage_build_cool_bundles(args)
    elif args.stage == "verify_canary":
        stage_verify_canary(args)
    elif args.stage == "all":
        stage_geomdb(args)
        stage_matmaps(args)
        stage_build_cool_bundles(args)
        stage_verify_canary(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
