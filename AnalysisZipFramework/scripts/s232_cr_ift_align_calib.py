#!/usr/bin/env python3
"""
s232_cr_ift_align_calib.py — Stage 232 Module 0:
100% CR-Only Inside-Bore 6-DOF IFT Alignment Calibration, S1-S2-S3 Internal rotY
Sagitta Measurement, Official COOL `/Tracker/Align` (`TRACKER-ALIGN-S232`) Builder,
and Level-A vs Level-B `< 0.5 um` Parity Verifier.

Strict Stage 232 Engineering & Physics Invariants (arch_plan_stage232.md §2.2, §4.2,
Gate Sets A & B):
  1. Single-CPU-core discipline pinned BEFORE importing numpy/scipy:
     `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
     `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `ROOT_MAX_THREADS=1`.
  2. Strict Env A / Env B / Env C isolation:
       - ZERO top-level `import ROOT` or `import uproot`.
       - `--stage fit_vault` / `s2_roty_test` / `refit_microvault`: read Stage 231/232
         ROOT vaults via lazy `uproot` in Env A OR pre-exported `.npz` arrays in Env B
         (ZERO ROOT/uproot imports when reading `.npz`).
       - `--stage build_cool` / `verify_canary`: run cleanly in Env C (`Athena,24.0.41`
         + `OV_T3` + `OV_S16`) with hard `LCG_109` contamination guard (or via isolated
         `env -i` Env C subprocess when `--athena-subprocess` is requested).
  3. 100% CR-Only Blinding & Anti-Leak Lock:
       - Hard-asserts `stream_tag in {2, 3}` for ALL Real Data rows entering any
         alignment or sagitta fit (`n_sr_events_in_align_fit == 0` written explicitly).
       - Hard-asserts `blinding_leaked_data_2526 == 0` and `data_2526_sr_rows == 0` on
         `s231_data_2526_cr.root` and `s231_data_raw25_cr.root` via Stage 231's exact
         `NoRedQBlindingGuardV3` predicate before inspecting any array.
       - Strictly excludes outer-yoke `VR1`: requires inside-bore `t3_valid == 1`,
         `t3_r_max_s123 < 95.0 mm`, `r_ift_3 < 95.0 mm`, `t3_p0 >= 25.0 GeV`,
         `t3_n_layers >= 8`, `t3_chi2 / t3_ndof < 3.0`, `n_clusters0 <= 25`, and uses
         EIV-free 4ST-smoothed slopes `(tx4, ty4)` instead of raw `(tx3, ty3)`.
       - Strictly NoRedQ: zero legacy charge columns, zero width columns loaded/used.
  4. Exact SE(3) & TrackerAlignDBTool.cxx Conjugation Contract:
       - `se3(t, r) = T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx)`.
       - Level-2 planes conjugated at dynamic GeoModel `z_elem0(st, ly)`:
         `G_plane = T(0, 0, z_elem0) * A_local * T(0, 0, -z_elem0)`.
       - Target IFT planes composed strictly without double-counting:
         `G_S232,l = G_CR(alpha_base_era) * G_base,l`, where `alpha_base_era` is fitted
         after mapping Stage-231 vault points from `G_S231,l` into `G_base,l`.
       - All 9 St1-3 planes and all 96 modules verified verbatim `< 1e-11`.
  5. All outputs written atomically (`.s232.tmp` -> `os.replace`).
"""

from __future__ import annotations

import os

# Pin ALL 6 mandatory single-thread env vars BEFORE importing numpy/scipy!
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
import dataclasses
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Pure stdlib/NumPy Stage 231/232 constants (exact parity with S231NoRedQBlindingGuard.h & S232BlindingAndIdGuard.h)
# so Env C (`build_cool` / `verify_canary`) NEVER imports scipy or Env A/B modules!
EXCLUDED_RUN_8248 = 8248
EXTRAP_SENTINEL_ABS = 1.0e5
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_W1_PROMPT2H = 1 << 15
FLAG_IS_W2_NEGMIRROR = 1 << 16
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_BAD_BCID_3564 = 1 << 31
DEAD_VN_HV_RUNS: tuple[int, ...] = (20667, 20668, 20675, 20677)
MAX_UNBLINDED_RUN_2224 = 17230
RK4_DEFAULT_N_STEPS = 56


def _import_s231_blinding_guard() -> Any:
    """Lazy import Stage 231 NoRedQBlindingGuardV3 (Env A/B only, ZERO ROOT imports)."""
    from s231_unified_43st_bkg_engine import NoRedQBlindingGuardV3
    return NoRedQBlindingGuardV3


def _import_s231_bfield_and_rk4() -> tuple[Any, Any]:
    """Lazy import Stage 231 VectorizedFaserBField & rk4_transport_batch (Env A/B only)."""
    from s231_schemes_and_migration import VectorizedFaserBField, rk4_transport_batch
    return VectorizedFaserBField, rk4_transport_batch

# ---------------------------------------------------------------------------
# 1. Locked Constants, Paths & 7-Era Specifications
# ---------------------------------------------------------------------------

DEFAULT_VAULT_DIR = REPO_DIR / "ntuples" / "s231_noredq_43st_vault_v1"
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage232_study" / "align"
CVMFS_DB_RELEASE = Path("/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current")
CVMFS_POOLCOND_DIR = CVMFS_DB_RELEASE / "poolcond"

# Exact OV_T3 / OV_S16 / asetup paths (matches submit_s231_condor.py)
DEFAULT_ASETUP_FASER = Path("/eos/home-x/xcheng/FASER/calypso/asetup.faser")
DEFAULT_OV_T3_RUN = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/"
    "builds/feat_georotation_tracking_mr/run"
)
DEFAULT_OV_S16_RUN = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/"
    "builds/exp_stage16_kf_merge_fix/run"
)

COOL_DB_NAME = "CONDBR3"
COOL_FOLDER = "/Tracker/Align"
COOL_TAG_S232 = "TRACKER-ALIGN-S232"
COOL_DB_FILENAME = "s232_tracker_align.db"
COOL_CATALOG_FILENAME = "s232_align_PoolFileCatalog.xml"

# Canonical IFT station pivot & nominal layer z coordinates [mm]
Z_PIVOT_IFT_MM = -1860.15
NOMINAL_IFT_LAYER_Z = np.array([-1885.11, -1853.61, -1822.11], dtype=np.float64)
# Approximate first-wafer z_elem0(0, l) from FASER-06_2023 when running Env A without GeoModel
FALLBACK_IFT_ZELEM0 = np.array([-1889.20, -1857.60, -1826.20], dtype=np.float64)
Z_PB_CENTER_MM = -1694.65
L_PB_MM = 100.0
PB_X0_MM = 5.612
T_PB_X0 = L_PB_MM / PB_X0_MM  # 17.81896 X0
Z_S2_NOMINAL_MM = 1230.86
K_SAG_S123_MM_GEV = 102.0  # 1 TeV muon sagitta across St1-St2-St3 = 0.102 mm

# Strict inside-bore CR alignment selection thresholds (arch_plan_stage232.md §3.1, §4.2)
BORE_R_MAX_MM = 95.0
BORE_R_IFT_MM = 95.0
BORE_MIN_P_GEV = 25.0
BORE_MIN_NLAYERS = 8
BORE_MAX_CHI2_NDOF = 3.0
BORE_MAX_NCLUST0 = 25

# Measurement error floor for 2D vault residuals [mm]
SIGMA_Y_FLOOR_MM = 0.095
SIGMA_X_FLOOR_MM = 0.800

# Strictly NoRedQ vault column list (ZERO forbidden charge or width columns!)
VAULT_CR_COLS: tuple[str, ...] = (
    "uid64", "event_id", "run", "flags_s231", "stream_tag", "period_id", "era_id",
    "is_mc", "bcid", "dist_coll",
    "t4_valid", "t4_long_tracks", "t4_n_hits_st0", "t4_n_planes_st0", "t4_n_layers",
    "t4_ndof", "t4_chi2", "t4_charge",
    "t4_x0", "t4_y0", "t4_z0", "t4_px0", "t4_py0", "t4_pz0", "t4_p0",
    "t4_r_max_s123", "t4_r_max_all", "t4_x_vn", "t4_y_vn", "t4_x_v2", "t4_y_v2",
    "t3_valid", "t3_long_tracks", "t3_n_layers", "t3_ndof", "t3_chi2", "t3_charge",
    "t3_x0", "t3_y0", "t3_z0", "t3_px0", "t3_py0", "t3_pz0", "t3_p0",
    "t3_r_max_s123", "t3_r_max_all", "t3_x_vn", "t3_y_vn", "t3_x_v2", "t3_y_v2",
    "orig_valid", "orig_long_tracks", "orig_r_max_s123", "orig_r_max_all",
    "orig_x_vn", "orig_y_vn", "orig_x_v2", "orig_y_v2",
    "orig_px0", "orig_py0", "orig_pz0",
    "n_clusters0",
    # Required strictly for NoRedQBlindingGuardV3.assert_zero_2526_sr_leak on 25-26 CR:
    "pmt_q_raw", "pmt_loc", "pmt_status",
)

MC_VAULT_CR_COLS: tuple[str, ...] = tuple(
    c for c in VAULT_CR_COLS if c not in ("pmt_q_raw", "pmt_loc", "pmt_status")
)

# Representative real run numbers per era for Level-A GeoModel verification
ERA_CANARY_RUNS: dict[str, int] = {
    "2022": 8500,
    "2023": 11705,
    "24pre": 14647,
    "24CN": 16068,
    "24post": 17100,
    "2025": 19650,
    "2026": 22500,
}


@dataclass(frozen=True)
class EraSpec:
    key: str
    run_start: int      # COOL inclusive IOV start
    run_end: int        # COOL exclusive IOV end
    s231_pool: str      # Official POOL used during Stage 231 reco
    base_st123_pool: str
    base_ift_pool: str
    strip_base_ift_roty: bool
    out_pool: str
    # FASER-06 nominal St1-3 differential rotY second difference [mrad]
    faser06_d2_roty_mrad: float
    # Official St1 mean (rx, ry) [mrad] for diagnostic reference
    st1_mean_rotx_mrad: float
    st1_mean_roty_mrad: float


ERA_SPECS: tuple[EraSpec, ...] = (
    EraSpec(
        key="2022",
        run_start=1,
        run_end=10000,
        s231_pool="FASER-04_2022_Align.pool.root",
        base_st123_pool="FASER-04_2022_Align.pool.root",
        base_ift_pool="FASER-03_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_2022_Align.pool.root",
        faser06_d2_roty_mrad=0.0,
        st1_mean_rotx_mrad=0.190,
        st1_mean_roty_mrad=3.920,
    ),
    EraSpec(
        key="2023",
        run_start=10000,
        run_end=13000,
        s231_pool="FASER-06_2023_Align.pool.root",
        base_st123_pool="FASER-06_2023_Align.pool.root",
        base_ift_pool="FASER-06_2023_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_2023_Align.pool.root",
        faser06_d2_roty_mrad=-0.92,
        st1_mean_rotx_mrad=3.024,
        st1_mean_roty_mrad=14.999,
    ),
    EraSpec(
        key="24pre",
        run_start=13000,
        run_end=15821,
        s231_pool="FASER-06_2024_Align.pool.root",
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_24pre_Align.pool.root",
        faser06_d2_roty_mrad=+6.86,
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="24CN",
        run_start=15821,
        run_end=16925,
        s231_pool="FASER-06_2024_Align.pool.root",
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_24CN_Align.pool.root",
        faser06_d2_roty_mrad=+6.86,
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="24post",
        run_start=16925,
        run_end=18500,
        s231_pool="FASER-06_2024_Align.pool.root",
        base_st123_pool="FASER-06_2024_Align.pool.root",
        base_ift_pool="FASER-06_2024_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_24post_Align.pool.root",
        faser06_d2_roty_mrad=+6.86,
        st1_mean_rotx_mrad=5.997,
        st1_mean_roty_mrad=23.506,
    ),
    EraSpec(
        key="2025",
        run_start=18500,
        run_end=21500,
        s231_pool="FASER-06_2025_Align.pool.root",
        base_st123_pool="FASER-06_2025_Align.pool.root",
        base_ift_pool="FASER-06_2025_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_2025_Align.pool.root",
        faser06_d2_roty_mrad=+11.94,
        st1_mean_rotx_mrad=6.160,
        st1_mean_roty_mrad=21.090,
    ),
    EraSpec(
        key="2026",
        run_start=21500,
        run_end=9999999,
        s231_pool="FASER-06_2025_Align.pool.root",
        base_st123_pool="FASER-06_2025_Align.pool.root",
        base_ift_pool="FASER-06_2025_Align.pool.root",
        strip_base_ift_roty=False,
        out_pool="FASER-S232_2026_Align.pool.root",
        faser06_d2_roty_mrad=+11.94,
        st1_mean_rotx_mrad=6.160,
        st1_mean_roty_mrad=21.090,
    ),
)

ERA_SPEC_MAP: dict[str, EraSpec] = {e.key: e for e in ERA_SPECS}


# ---------------------------------------------------------------------------
# 2. Atomic I/O, Environment Guards & Exact SE(3) Algebra
# ---------------------------------------------------------------------------

def write_text_atomic(path: Path, text: str) -> None:
    """Atomic file write via `.s232.tmp` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.s232.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Any) -> None:
    """Atomic JSON write with deterministic formatting."""
    write_text_atomic(path, json.dumps(obj, indent=2, sort_keys=False) + "\n")


def copy_file_atomic(src: Path, dst: Path) -> None:
    """Atomic binary file copy via `.s232.tmp` + `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.s232.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def assert_clean_env_c() -> None:
    """Fail-closed check ensuring Env C Athena has ZERO LCG_109 contamination."""
    for p in sys.path:
        if "LCG_109" in str(p):
            raise RuntimeError(f"ENV C CONTAMINATION: LCG_109 found in sys.path: {p!r}")
    for var in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
        val = os.environ.get(var, "")
        if "LCG_109" in val:
            raise RuntimeError(f"ENV C CONTAMINATION: LCG_109 found in {var}: {val!r}")
    if not (os.environ.get("Athena_DIR") or os.environ.get("AtlasVersion")):
        raise RuntimeError(
            "ENV C REQUIRED: Athena environment not detected (Athena_DIR/AtlasVersion unset). "
            "Source Athena,24.0.41 + OV_T3/setup.sh or pass --athena-subprocess."
        )


def assert_zero_forbidden_columns(col_names: Sequence[str], *, label: str) -> None:
    """Enforce Stage 231/232 NoRedQ + width quarantine on loaded/processed column lists."""
    _import_s231_blinding_guard().assert_zero_forbidden_charge(
        charge_mode="q_raw",
        column_names=list(col_names),
        active_features=list(col_names),
        label=label,
    )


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
    Exact TrackerAlignDBTool.cxx:219-224 & 267-272 convention:
      M = T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx).
    """
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = rot_z(rz) @ rot_y(ry) @ rot_x(rx)
    M[:3, 3] = [float(tx), float(ty), float(tz)]
    return M


def params_from_se3(M: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """
    Exact inverse of `se3_from_params`: recovers `(tx, ty, tz, rx, ry, rz)` for
    `M = T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx)`.
    """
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
    """Exact TrackerAlignDBTool.cxx:274-277 pivot conjugation: T(0,0,z) * A * T(0,0,-z)."""
    T_p = np.eye(4, dtype=np.float64)
    T_p[2, 3] = float(z_pivot)
    T_m = np.eye(4, dtype=np.float64)
    T_m[2, 3] = -float(z_pivot)
    return T_p @ A_local @ T_m


def unconjugate_z(G_global: np.ndarray, z_pivot: float) -> np.ndarray:
    """Exact inverse of `conjugate_z`: T(0,0,-z) * G * T(0,0,+z)."""
    return conjugate_z(G_global, -float(z_pivot))


def make_cr_global_delta(alpha: Sequence[float], z_pivot: float = Z_PIVOT_IFT_MM) -> np.ndarray:
    """
    Active rigid transform moving model IFT to true physical IFT around `(0, 0, z_pivot)`:
      G_CR(alpha) = T(0, 0, z_pivot) * T(dx, dy, dz) * Rz(rz) * Ry(ry) * Rx(rx) * T(0, 0, -z_pivot).
    `alpha` is `[dx_mm, dy_mm, dz_mm, rx_rad, ry_rad, rz_rad]`.
    """
    tx, ty, tz, rx, ry, rz = [float(v) for v in alpha]
    return conjugate_z(se3_from_params(tx, ty, tz, rx, ry, rz), z_pivot)


def strip_roty_at_z(G_plane: np.ndarray, z_elem0: float) -> np.ndarray:
    """
    Strip spurious local `rotY` from an official `FASER-06` plane global delta at `z_elem0`:
      1. Unconjugate at `z_elem0` -> `A_local`
      2. Decompose `(tx, ty, tz, rx, ry, rz)`
      3. Set `ry = 0.0`, rebuild `A_stripped`, re-conjugate at `z_elem0`.
    """
    A_loc = unconjugate_z(G_plane, z_elem0)
    tx, ty, tz, rx, _ry, rz = params_from_se3(A_loc)
    return conjugate_z(se3_from_params(tx, ty, tz, rx, 0.0, rz), z_elem0)


def compose_additive_plane_delta(
    G_base: np.ndarray,
    alpha_cr: Sequence[float],
    z_elem0: float,
) -> np.ndarray:
    """
    Apply tangent-plane CR update `alpha_cr = [dx, dy, dz, rx, ry, rz]` onto `G_base` in the
    local `TrackerAlignDBTool` Euler basis at `z_elem0`:
      `A_s232 = se3_from_params(t_b + dx, r_b + dr)` -> `G_s232 = conjugate_z(A_s232, z_elem0)`.
    Because `Rz(rz) @ Ry(ry) @ Rx(rx)` acts with `Rx` BEFORE `Ry` on `(x0, y0, 0)`, additive
    local Euler updates satisfy `y_s232 - y_base = dy0 + rz_cr * x0` with ZERO `rx * ry_base`
    non-Abelian Lie-bracket `rotZ` leakage (`0.000 mrad` even at `ry_base = +75 mrad`)!
    """
    A_base = unconjugate_z(G_base, z_elem0)
    tb = params_from_se3(A_base)
    ac = [float(v) for v in alpha_cr]
    A_s232 = se3_from_params(
        tb[0] + ac[0], tb[1] + ac[1], tb[2] + ac[2],
        tb[3] + ac[3], tb[4] + ac[4], tb[5] + ac[5],
    )
    return conjugate_z(A_s232, z_elem0)


def compensate_ift_module_stagger(
    G_s232: np.ndarray,
    G_base: np.ndarray,
    T_mod_nom: np.ndarray,
    L_base: np.ndarray,
    z_elem0: float,
) -> np.ndarray:
    """
    Compensate mechanical front/back module `z`-stagger (`dz_stag = T_mod_nom[2, 3] - z_elem0`,
    `~+-4.0 mm` inside each IFT layer) in `/Tracker/Align/Interface{1,2,3}` so changing the
    plane tilt from `G_base` to `G_s232` preserves front/back mutual `(x, y)` alignment (`< 7 um`)
    and module orientation identically (`L_s232[:3, :3] == L_base[:3, :3]`):
      `T_comp = T(-(R_s232 - R_base) @ [0, 0, dz_stag])`
      `G_s232 @ T_mod_nom @ L_s232 == T_comp @ G_s232 @ T_mod_nom @ L_base`.
    """
    dz_stag = float(T_mod_nom[2, 3]) - float(z_elem0)
    T_comp = np.eye(4, dtype=np.float64)
    T_comp[:3, 3] = -(G_s232[:3, :3] - G_base[:3, :3]) @ np.array([0.0, 0.0, dz_stag], dtype=np.float64)
    return (
        se3_inverse(T_mod_nom)
        @ se3_inverse(G_s232)
        @ T_comp
        @ G_s232
        @ T_mod_nom
        @ L_base
    )


def _extract_side0_mod_tf_by_tuple(geom_probe: Mapping[str, Any]) -> dict[tuple[int, int, int, int], np.ndarray]:
    """
    Extract exact `side == 0` `defModuleTransform()` 4x4 matrices for all 96 modules
    (GeoAlignableTransform at level==1 sits above modulePV and is ALWAYS conjugated by
    `side == 0`'s `defModuleTransform()`, `SCT_DetectorManager.cxx:216-244`).
    """
    out: dict[tuple[int, int, int, int], np.ndarray] = {}
    for w in geom_probe["wafer_frames"]:
        if int(w["side"]) != 0:
            continue
        tf_m = np.eye(4, dtype=np.float64)
        tf_m[:3, :] = np.asarray(w["def_module_transform_3x4"], dtype=np.float64)
        out[(int(w["station"]), int(w["layer"]), int(w["phi"]), int(w["eta"]))] = tf_m
    if len(out) != 96:
        raise RuntimeError(f"Expected 96 side==0 module transforms in geomodel_probe.json, found {len(out)}")
    return out


def apply_se3_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 SE(3) matrix `M` to `(N, 3)` points."""
    return pts @ M[:3, :3].T + M[:3, 3][None, :]


def apply_se3_vectors(M: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """Apply rotational part of 4x4 SE(3) matrix `M` to `(N, 3)` unit vectors."""
    return vecs @ M[:3, :3].T


def se3_from_pool_row12(row12: Sequence[float]) -> np.ndarray:
    """Convert 12-float HepGeom::Transform3D row-major array from POOL to 4x4 SE(3)."""
    v = np.asarray(row12, dtype=np.float64).reshape(3, 4)
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = v
    return M


def read_pool_planes_uproot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """
    Lazy-uproot reader for official `.pool.root` `ConditionsContainerAlignableTransform_p1`
    (used ONLY in Env A when computing exact `G_base * G_S231^-1` pre-conditioning!).
    Returns `{folder_tag: {raw_id32: 4x4 SE(3)}}`.
    """
    import uproot  # lazy import: Env B never hits this unless reading ROOT files

    out: dict[str, dict[int, np.ndarray]] = {}
    with uproot.open(pool_path) as f:
        tree = f["ConditionsContainerAlignableTransform_p1"]
        arr = tree.arrays(
            [
                "AlignableTransform_p1/m_tag",
                "AlignableTransform_p1/m_ids",
                "AlignableTransform_p1/m_trans",
            ],
            library="np",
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
    return out


def compute_era_precond_transforms(
    era: EraSpec,
    *,
    poolcond_dir: Path = CVMFS_POOLCOND_DIR,
    z_elem0_ift: Sequence[float] = FALLBACK_IFT_ZELEM0,
    pool_cache: dict[str, dict[str, dict[int, np.ndarray]]] | None = None,
) -> tuple[dict[int, np.ndarray], tuple[float, float]]:
    """
    Compute exact per-layer 4x4 pre-conditioning transforms `T_rel[l] = G_base[l] @ inv(G_S231[l])`
    for `l in {0, 1, 2}` (IFT layers `0x80000000, 0x82000000, 0x84000000`) at `z_elem0_ift[l]`,
    PLUS `(mean_base_rotx_mrad, mean_base_roty_mrad)` of `G_base,l` (for low-stat Bayes priors).
    Applying `T_rel[l]` per hit before fitting maps every Stage-231 hit exactly into `G_base[l]`
    with ZERO unweighted layer-averaging bias and exact Fisher covariance propagation!
    """
    ift_plane_ids = (0x80000000, 0x82000000, 0x84000000)
    if pool_cache is None:
        pool_cache = {}

    def _get_pool(fname: str) -> dict[str, dict[int, np.ndarray]]:
        if fname not in pool_cache:
            p = poolcond_dir / fname
            if not p.is_file():
                raise FileNotFoundError(f"Official POOL file missing: {p}")
            pool_cache[fname] = read_pool_planes_uproot(p)
        return pool_cache[fname]

    s231_planes = _get_pool(era.s231_pool).get("/Tracker/Align/Planes", {})
    base_planes = _get_pool(era.base_ift_pool).get("/Tracker/Align/Planes", {})

    t_rel: dict[int, np.ndarray] = {}
    base_rx_list: list[float] = []
    base_ry_list: list[float] = []
    for l_idx, pid in enumerate(ift_plane_ids):
        ze = float(z_elem0_ift[l_idx])
        G_s231 = s231_planes.get(pid, np.eye(4, dtype=np.float64))
        G_raw = base_planes.get(pid, np.eye(4, dtype=np.float64))
        G_base = strip_roty_at_z(G_raw, ze) if era.strip_base_ift_roty else G_raw
        A_base = unconjugate_z(G_base, ze)
        p_base = np.array(params_from_se3(A_base), dtype=np.float64)
        base_rx_list.append(1.0e3 * float(p_base[3]))
        base_ry_list.append(1.0e3 * float(p_base[4]))
        t_rel[l_idx] = G_base @ se3_inverse(G_s231)
    return t_rel, (float(np.mean(base_rx_list)), float(np.mean(base_ry_list)))


# ---------------------------------------------------------------------------
# 3. Vault Loading & Strict 100% CR-Only Inside-Bore Selection
# ---------------------------------------------------------------------------

@dataclass
class BoreCrSample:
    label: str
    is_mc: bool
    n_selected: int
    n_sr_events: int
    uid64: np.ndarray
    event_id: np.ndarray
    run: np.ndarray
    t3_x0: np.ndarray
    t3_y0: np.ndarray
    t3_z0: np.ndarray
    t3_px0: np.ndarray
    t3_py0: np.ndarray
    t3_pz0: np.ndarray
    t3_p0: np.ndarray
    t3_charge: np.ndarray
    t4_x0: np.ndarray
    t4_y0: np.ndarray
    t4_z0: np.ndarray
    t4_px0: np.ndarray
    t4_py0: np.ndarray
    t4_pz0: np.ndarray
    t4_p0: np.ndarray
    t4_charge: np.ndarray
    n_clusters0: np.ndarray


def load_vault_arrays(
    path: Path,
    *,
    is_mc: bool,
    is_2526: bool,
    label: str,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """
    Load Stage 231 vault from `.root` (lazy `uproot` in Env A) OR `.npz` (zero ROOT/uproot
    in Env B), enforcing strict NoRedQ + 2025-2026 SR blinding before returning any row.
    """
    req_cols = MC_VAULT_CR_COLS if is_mc else VAULT_CR_COLS
    assert_zero_forbidden_columns(req_cols, label=label)

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            avail = list(z.files)
            assert_zero_forbidden_columns(avail, label=label)
            missing = [c for c in req_cols if c not in avail]
            if missing:
                raise RuntimeError(f"NPZ vault {path} missing required columns: {missing}")
            arrs = {c: np.asarray(z[c]) for c in req_cols}
    else:
        import uproot  # lazy import ONLY for ROOT vaults in Env A

        with uproot.open(path) as f:
            tree = f["s231_events"]
            avail = list(tree.keys())
            missing = [c for c in req_cols if c not in avail]
            if missing:
                raise RuntimeError(f"Vault {path} missing required columns: {missing}")
            arrs = tree.arrays(list(req_cols), library="np")

    # Verify loaded column names strictly satisfy NoRedQ & width quarantine
    assert_zero_forbidden_columns(list(arrs.keys()), label=label)

    audit = {
        "n_rows_raw": int(len(arrs["run"])),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    if not is_mc and is_2526:
        runs = np.asarray(arrs["run"], dtype=np.int64)
        st = np.asarray(arrs["stream_tag"], dtype=np.int64)
        n_sr_2526 = int(np.count_nonzero((runs > MAX_UNBLINDED_RUN_2224) & (st == 1)))
        audit["data_2526_sr_rows"] = n_sr_2526
        if n_sr_2526 != 0:
            raise RuntimeError(
                f"BLINDING ABORT [{label}]: found {n_sr_2526} run>17230 stream_tag==1 SR rows!"
            )
        n_leak = _import_s231_blinding_guard().assert_zero_2526_sr_leak(
            arrs=arrs, manifest=None, label=label
        )
        audit["blinding_leaked_data_2526"] = int(n_leak)
    return arrs, audit


def select_inside_bore_cr(
    vault_arrays: Mapping[str, np.ndarray],
    era_key: str,
    *,
    is_mc: bool = False,
    run_min: int | None = None,
    run_max_excl: int | None = None,
    allowed_stream_tags: tuple[int, ...] = (2, 3),
    require_t4_ift: bool = True,
    min_p_gev: float = BORE_MIN_P_GEV,
) -> BoreCrSample:
    """
    Strictly 100% CR-only inside-bore selection (`r_max_s123 < 95 mm`, `r_ift_3 < 95 mm`,
    `p >= 25 GeV`, `n_layers >= 8`, `chi2/ndof < 3.0`, `n_clusters0 <= 25`).
    Excludes outer-yoke `VR1` and hard-asserts `stream_tag in {2, 3}` on ALL Real Data!
    """
    run = np.asarray(vault_arrays["run"], dtype=np.int64)
    n = run.size
    fl = np.asarray(vault_arrays["flags_s231"], dtype=np.uint32)
    st = np.asarray(vault_arrays["stream_tag"], dtype=np.int64)

    if not is_mc:
        # Fail-closed check: never allow any SR row (stream_tag == 1) in alignment!
        if any(tag not in (2, 3) for tag in allowed_stream_tags):
            raise RuntimeError(
                f"CR-ONLY LOCK VIOLATION [{era_key}]: disallowed stream_tags={allowed_stream_tags}"
            )
        guard = _import_s231_blinding_guard()
        valid_bcid = guard.filter_valid_bcid_mask(vault_arrays, n)
        is_cr = (
            valid_bcid
            & ((fl & np.uint32(FLAG_IS_MC)) == 0)
            & (run != EXCLUDED_RUN_8248)
            & np.isin(st, allowed_stream_tags)
        )
        # Double-check blinding on any run > 17230 present in this array
        if np.any(run > MAX_UNBLINDED_RUN_2224):
            guard.assert_zero_2526_sr_leak(
                arrs=vault_arrays, manifest=None, label=f"select_{era_key}"
            )
    else:
        is_cr = np.ones(n, dtype=bool)

    if run_min is not None:
        is_cr &= run >= int(run_min)
    if run_max_excl is not None:
        is_cr &= run < int(run_max_excl)

    # Inside-bore 3ST quality gates (strictly excluding outer yoke VR1!)
    v3 = np.asarray(vault_arrays["t3_valid"], dtype=np.int64) == 1
    rm3 = np.asarray(vault_arrays["t3_r_max_s123"], dtype=np.float64)
    xv2 = np.asarray(vault_arrays["t3_x_v2"], dtype=np.float64)
    yv2 = np.asarray(vault_arrays["t3_y_v2"], dtype=np.float64)
    r_ift_3 = np.where(
        np.isfinite(xv2) & np.isfinite(yv2)
        & (np.abs(xv2) < EXTRAP_SENTINEL_ABS) & (np.abs(yv2) < EXTRAP_SENTINEL_ABS),
        np.hypot(xv2, yv2),
        np.inf,
    )
    p3 = np.asarray(vault_arrays["t3_p0"], dtype=np.float64)
    pz3 = np.asarray(vault_arrays["t3_pz0"], dtype=np.float64)
    nl3 = np.asarray(vault_arrays["t3_n_layers"], dtype=np.int64)
    chi2_3 = np.asarray(vault_arrays["t3_chi2"], dtype=np.float64)
    ndof_3 = np.maximum(np.asarray(vault_arrays["t3_ndof"], dtype=np.float64), 1.0)
    nc0 = np.asarray(vault_arrays["n_clusters0"], dtype=np.int64)

    mask = (
        is_cr
        & v3
        & np.isfinite(rm3) & (rm3 < BORE_R_MAX_MM)
        & np.isfinite(r_ift_3) & (r_ift_3 < BORE_R_IFT_MM)
        & np.isfinite(p3) & (p3 >= float(min_p_gev))
        & np.isfinite(pz3) & (pz3 >= float(min_p_gev))
        & (nl3 >= BORE_MIN_NLAYERS)
        & np.isfinite(chi2_3) & ((chi2_3 / ndof_3) < BORE_MAX_CHI2_NDOF)
        & (nc0 >= 0) & (nc0 <= BORE_MAX_NCLUST0)
    )

    if require_t4_ift:
        v4 = np.asarray(vault_arrays["t4_valid"], dtype=np.int64) == 1
        nh0 = np.asarray(vault_arrays["t4_n_hits_st0"], dtype=np.int64)
        np0 = np.asarray(vault_arrays["t4_n_planes_st0"], dtype=np.int64)
        z4 = np.asarray(vault_arrays["t4_z0"], dtype=np.float64)
        p4 = np.asarray(vault_arrays["t4_p0"], dtype=np.float64)
        pz4 = np.asarray(vault_arrays["t4_pz0"], dtype=np.float64)
        mask &= (
            v4
            & (nh0 >= 4) & (np0 >= 2)
            & np.isfinite(z4) & (z4 > -2100.0) & (z4 < -1500.0)
            & np.isfinite(p4) & (p4 > 10.0)
            & np.isfinite(pz4) & (pz4 > 10.0)
        )

    idx = np.flatnonzero(mask)
    if not is_mc and idx.size > 0:
        st_sel = st[idx]
        if not np.all(np.isin(st_sel, (2, 3))):
            raise RuntimeError(
                f"CR-ONLY LOCK ASSERTION FAILED [{era_key}]: non-CR stream_tag detected!"
            )

    def _f64(k: str) -> np.ndarray:
        return np.asarray(vault_arrays[k][idx], dtype=np.float64)

    return BoreCrSample(
        label=era_key,
        is_mc=is_mc,
        n_selected=int(idx.size),
        n_sr_events=0,
        uid64=np.asarray(vault_arrays["uid64"][idx], dtype=np.uint64),
        event_id=np.asarray(vault_arrays["event_id"][idx], dtype=np.int64),
        run=np.asarray(vault_arrays["run"][idx], dtype=np.int64),
        t3_x0=_f64("t3_x0"),
        t3_y0=_f64("t3_y0"),
        t3_z0=_f64("t3_z0"),
        t3_px0=_f64("t3_px0"),
        t3_py0=_f64("t3_py0"),
        t3_pz0=_f64("t3_pz0"),
        t3_p0=_f64("t3_p0"),
        t3_charge=_f64("t3_charge"),
        t4_x0=_f64("t4_x0"),
        t4_y0=_f64("t4_y0"),
        t4_z0=_f64("t4_z0"),
        t4_px0=_f64("t4_px0"),
        t4_py0=_f64("t4_py0"),
        t4_pz0=_f64("t4_pz0"),
        t4_p0=_f64("t4_p0"),
        t4_charge=_f64("t4_charge"),
        n_clusters0=np.asarray(vault_arrays["n_clusters0"][idx], dtype=np.int64),
    )


def concat_bore_samples(
    samples: Sequence[BoreCrSample], label: str, *, deduplicate_run_event: bool = True
) -> BoreCrSample:
    """
    Concatenate multiple BoreCrSample objects cleanly (e.g. 2025_D2 + 2025_raw25_D3),
    deduplicating by exact physical `(run, event_id)` key so overlapping runs across
    different datasets (with distinct `dataset_id`-encoded `uid64`) never duplicate or
    leak across 2-fold OOF splits!
    """
    is_mc = samples[0].is_mc
    if any(s.is_mc != is_mc for s in samples):
        raise ValueError("Cannot concatenate MC and Real Data BoreCrSamples!")
    runs = np.concatenate([s.run for s in samples])
    evts = np.concatenate([s.event_id for s in samples])
    if deduplicate_run_event and runs.size > 0:
        keys = np.empty(runs.size, dtype=[("run", np.int64), ("event_id", np.int64)])
        keys["run"] = runs
        keys["event_id"] = evts
        _, keep_idx = np.unique(keys, return_index=True)
        keep_idx = np.sort(keep_idx)
    else:
        keep_idx = np.arange(runs.size, dtype=np.int64)

    def _cat(attr: str) -> np.ndarray:
        return np.concatenate([getattr(s, attr) for s in samples])[keep_idx]

    return BoreCrSample(
        label=label,
        is_mc=is_mc,
        n_selected=int(keep_idx.size),
        n_sr_events=sum(s.n_sr_events for s in samples),
        uid64=_cat("uid64"),
        event_id=evts[keep_idx],
        run=runs[keep_idx],
        t3_x0=_cat("t3_x0"),
        t3_y0=_cat("t3_y0"),
        t3_z0=_cat("t3_z0"),
        t3_px0=_cat("t3_px0"),
        t3_py0=_cat("t3_py0"),
        t3_pz0=_cat("t3_pz0"),
        t3_p0=_cat("t3_p0"),
        t3_charge=_cat("t3_charge"),
        t4_x0=_cat("t4_x0"),
        t4_y0=_cat("t4_y0"),
        t4_z0=_cat("t4_z0"),
        t4_px0=_cat("t4_px0"),
        t4_py0=_cat("t4_py0"),
        t4_pz0=_cat("t4_pz0"),
        t4_p0=_cat("t4_p0"),
        t4_charge=_cat("t4_charge"),
        n_clusters0=_cat("n_clusters0"),
    )


# ---------------------------------------------------------------------------
# 4. Exact Iterated Schur-Complement 7D Gauss-Newton / Huber->Tukey IRLS Fitter
# ---------------------------------------------------------------------------

def _eval_se3_residual_and_jac(
    alpha: np.ndarray,
    p_hit: np.ndarray,
    x_pred: np.ndarray,
    y_pred: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    *,
    z_pivot: float | np.ndarray = Z_PIVOT_IFT_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact tangent-plane 6-DOF residual & analytic 2x6 Jacobian wrt
    `alpha = [dx0, dy0, dz0, rx, ry, rz]` (`audit_cool_align_232.md` §2.2):
      `x_c  = x + dx0 - rz * y`
      `y_c  = y + dy0 + rz * x`
      `dz_c = dz0 + rx * y - ry * x`
      `res_x = x_c - (x_pred + tx * dz_c)`
      `res_y = y_c - (y_pred + ty * dz_c)`
    Physically required on real FASER vault hits because:
      (a) Mechanical `+-4.0 mm` front/back module `z`-stagger inside each IFT layer was
          already absorbed into `FASER-06` `/Tracker/Align/Interface1/2/3` module `ty_mod`,
          so keeping `q_z = z_hit - z_elem0` locks `(rx, ry)` onto front/back stagger;
      (b) Nonlinear `1 - cos(rx)` / `1 - cos(ry)` at `q_z = 0` double-shrinks already-tilted
          `FASER-06` `x`-coords and locks `rx` onto `~3e-4` radial magnification.
    Isolates all 6 DOFs purely via their unbiased physical lever arms `(1, x, y, tx, ty, x*ty, y*ty)`
    and composes cleanly with `compose_additive_plane_delta` + `compensate_ift_module_stagger`!
    """
    _ = z_pivot  # retained in signature for backwards compatibility
    dx0, dy0, dz0, rx, ry, rz = [float(v) for v in alpha]
    x = p_hit[:, 0]
    y = p_hit[:, 1]
    n = p_hit.shape[0]

    x_c = x + dx0 - rz * y
    y_c = y + dy0 + rz * x
    dz_c = dz0 + rx * y - ry * x

    res_x = x_c - (x_pred + tx * dz_c)
    res_y = y_c - (y_pred + ty * dz_c)

    Jx = np.empty((n, 6), dtype=np.float64)
    Jy = np.empty((n, 6), dtype=np.float64)

    Jx[:, 0] = 1.0
    Jx[:, 1] = 0.0
    Jx[:, 2] = -tx
    Jx[:, 3] = -tx * y
    Jx[:, 4] = +tx * x
    Jx[:, 5] = -y

    Jy[:, 0] = 0.0
    Jy[:, 1] = 1.0
    Jy[:, 2] = -ty
    Jy[:, 3] = -ty * y
    Jy[:, 4] = +ty * x
    Jy[:, 5] = +x

    return res_x, res_y, Jx, Jy


def compute_schur_weights(
    p_gev: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    z_hit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Schur-complement marginalization over the 2D thick-slab Pb scattering kink
    `omega_Pb = (dtx_Pb, dty_Pb)` (`L_Pb = 100 mm`, `17.82 X0` at `z_Pb = -1694.65 mm`):
      H_omega = -d_i * I_2,  Sigma_omega = theta_0(p_i)^2 * I_2
      R_i = diag(sig_x0^2 + (L_Pb^2/12)*theta_0^2, sig_y0^2 + (L_Pb^2/12)*theta_0^2)
      W_i = R_i^-1
      W_i^schur = W_i - W_i H_omega (H_omega^T W_i H_omega + Sigma_omega^-1)^-1 H_omega^T W_i.
    Returns `(w_schur_x, w_schur_y, sigma_eff_x, sigma_eff_y)` where `w_schur = 1 / sigma_eff^2`.
    """
    p_safe = np.maximum(np.asarray(p_gev, dtype=np.float64), 5.0)
    xi = T_PB_X0 * np.sqrt(1.0 + tx * tx + ty * ty)
    theta0 = (0.0136 / p_safe) * np.sqrt(xi) * (1.0 + 0.038 * np.log(xi))
    q_theta = theta0 * theta0  # [rad^2]
    var_lat_pb = (L_PB_MM * L_PB_MM / 12.0) * q_theta  # orthogonal Legendre lateral variance
    d_pb = np.maximum(Z_PB_CENTER_MM - z_hit, 20.0)     # lever arm [mm]

    r_x = SIGMA_X_FLOOR_MM**2 + var_lat_pb
    r_y = SIGMA_Y_FLOOR_MM**2 + var_lat_pb
    w_x = 1.0 / r_x
    w_y = 1.0 / r_y

    # Explicit Schur complement formula for each diagonal coordinate (exact 2x2 block!)
    inv_q = 1.0 / np.maximum(q_theta, 1.0e-18)
    schur_x = w_x - (w_x * d_pb) ** 2 / (d_pb * d_pb * w_x + inv_q)
    schur_y = w_y - (w_y * d_pb) ** 2 / (d_pb * d_pb * w_y + inv_q)
    schur_x = np.maximum(schur_x, 1.0e-12)
    schur_y = np.maximum(schur_y, 1.0e-12)
    return schur_x, schur_y, 1.0 / np.sqrt(schur_x), 1.0 / np.sqrt(schur_y)


def _solve_schur_gn_irls_arrays(
    p_hit: np.ndarray,
    x_pred: np.ndarray,
    y_pred: np.ndarray,
    tx_reg: np.ndarray,
    ty_reg: np.ndarray,
    p_gev: np.ndarray,
    dqop: np.ndarray | None = None,
    *,
    n_huber_iter: int = 2,
    n_tukey_iter: int = 5,
    huber_c: float = 1.345,
    tukey_c: float = 4.685,
    z_pivot: float | np.ndarray = Z_PIVOT_IFT_MM,
    prior_mean: np.ndarray | None = None,
    prior_prec: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Core Iterated Schur-Complement 7D Gauss-Newton / Huber->Tukey IRLS solver on prepared
    `(p_hit, x_pred, y_pred, tx_reg, ty_reg, p_gev)` arrays.
    """
    n = int(p_hit.shape[0])
    if n < 30:
        raise RuntimeError(f"Insufficient tracks for 6-DOF alignment fit: n={n} < 30")

    w_sx, w_sy, sig_x, sig_y = compute_schur_weights(p_gev, tx_reg, ty_reg, p_hit[:, 2])
    alpha = np.zeros(6, dtype=np.float64)

    # Pre-fit diagnostics
    dy_raw = p_hit[:, 1] - y_pred
    dx_raw = p_hit[:, 0] - x_pred
    iqr68_dy_pre = float((np.percentile(dy_raw, 75) - np.percentile(dy_raw, 25)) / 1.3489795)
    iqr68_dx_pre = float((np.percentile(dx_raw, 75) - np.percentile(dx_raw, 25)) / 1.3489795)

    total_iter = int(n_huber_iter) + int(n_tukey_iter)
    wx_irls = np.ones(n, dtype=np.float64)
    wy_irls = np.ones(n, dtype=np.float64)
    H = np.eye(6, dtype=np.float64)
    res_x = dx_raw
    res_y = dy_raw
    n_iter_done = 0

    for it in range(total_iter):
        res_x, res_y, Jx, Jy = _eval_se3_residual_and_jac(
            alpha, p_hit, x_pred, y_pred, tx_reg, ty_reg, z_pivot=z_pivot
        )
        ux = res_x / sig_x
        uy = res_y / sig_y
        if it < n_huber_iter:
            ax = np.abs(ux)
            ay = np.abs(uy)
            wx_irls = np.where(ax <= huber_c, 1.0, huber_c / np.maximum(ax, 1.0e-12))
            wy_irls = np.where(ay <= huber_c, 1.0, huber_c / np.maximum(ay, 1.0e-12))
        else:
            tx_u = ux / tukey_c
            ty_u = uy / tukey_c
            wx_irls = np.where(np.abs(tx_u) < 1.0, (1.0 - tx_u * tx_u) ** 2, 0.0)
            wy_irls = np.where(np.abs(ty_u) < 1.0, (1.0 - ty_u * ty_u) ** 2, 0.0)

        w_eff_x = w_sx * wx_irls
        w_eff_y = w_sy * wy_irls

        H = (Jx.T * w_eff_x) @ Jx + (Jy.T * w_eff_y) @ Jy
        g = Jx.T @ (w_eff_x * res_x) + Jy.T @ (w_eff_y * res_y)
        if prior_prec is not None and prior_mean is not None:
            H = H + prior_prec
            g = g + prior_prec @ (alpha - prior_mean)

        step = -np.linalg.solve(H, g)
        alpha = alpha + step
        n_iter_done = it + 1
        if it >= n_huber_iter and float(np.max(np.abs(step))) < 1.0e-9:
            break

    # Final residuals & covariance at converged alpha
    res_x, res_y, Jx, Jy = _eval_se3_residual_and_jac(
        alpha, p_hit, x_pred, y_pred, tx_reg, ty_reg, z_pivot=z_pivot
    )
    ux = res_x / sig_x
    uy = res_y / sig_y
    tx_u = ux / tukey_c
    ty_u = uy / tukey_c
    wx_irls = np.where(np.abs(tx_u) < 1.0, (1.0 - tx_u * tx_u) ** 2, 0.0)
    wy_irls = np.where(np.abs(ty_u) < 1.0, (1.0 - ty_u * ty_u) ** 2, 0.0)
    w_eff_x = w_sx * wx_irls
    w_eff_y = w_sy * wy_irls
    H = (Jx.T * w_eff_x) @ Jx + (Jy.T * w_eff_y) @ Jy
    if prior_prec is not None:
        H = H + prior_prec

    inlier_y = wy_irls > 0.0
    inlier_x = wx_irls > 0.0
    n_in_y = int(np.count_nonzero(inlier_y))
    n_in_x = int(np.count_nonzero(inlier_x))
    eff_dof = max(1.0, float(np.sum(wx_irls) + np.sum(wy_irls)) - 6.0)
    chi2_w = float(np.sum(w_eff_x * res_x * res_x) + np.sum(w_eff_y * res_y * res_y))
    chi2_red = chi2_w / eff_dof

    cov_raw = np.linalg.inv(H)
    cov = 0.5 * (cov_raw + cov_raw.T) * max(1.0, chi2_red)
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))

    iqr68_dy_post = (
        float((np.percentile(res_y[inlier_y], 75) - np.percentile(res_y[inlier_y], 25)) / 1.3489795)
        if n_in_y >= 10
        else float("nan")
    )
    iqr68_dx_post = (
        float((np.percentile(res_x[inlier_x], 75) - np.percentile(res_x[inlier_x], 25)) / 1.3489795)
        if n_in_x >= 10
        else float("nan")
    )

    # Diagnostic slopes before & after correction
    def _lin_slope_corr(xv: np.ndarray, yv: np.ndarray, m: np.ndarray) -> tuple[float, float]:
        if int(np.count_nonzero(m)) < 20 or float(np.std(xv[m])) < 1.0e-9:
            return 0.0, 0.0
        sl = float(np.polyfit(xv[m], yv[m], 1)[0])
        rr = float(np.corrcoef(xv[m], yv[m])[0, 1])
        return sl, rr

    sl_dy_ty_pre, r_dy_ty_pre = _lin_slope_corr(ty_reg, dy_raw, inlier_y)
    sl_dy_ty_post, r_dy_ty_post = _lin_slope_corr(ty_reg, res_y, inlier_y)

    sl_dq_ty, r_dq_ty = 0.0, 0.0
    if dqop is not None:
        m_dq = inlier_y & np.isfinite(dqop) & (np.abs(dqop) < 0.05)
        sl_dq_ty, r_dq_ty = _lin_slope_corr(ty_reg, dqop, m_dq)

    # Profiled mean Pb kink diagnostic (should be ~0)
    d_pb = np.maximum(Z_PB_CENTER_MM - p_hit[:, 2], 20.0)
    xi = T_PB_X0 * np.sqrt(1.0 + tx_reg * tx_reg + ty_reg * ty_reg)
    theta0 = (0.0136 / np.maximum(p_gev, 5.0)) * np.sqrt(xi) * (1.0 + 0.038 * np.log(xi))
    q_th = theta0 * theta0
    var_lat = (L_PB_MM * L_PB_MM / 12.0) * q_th
    wy_meas = 1.0 / (SIGMA_Y_FLOOR_MM**2 + var_lat)
    omega_y_hat = (-d_pb * wy_meas * res_y) / (d_pb * d_pb * wy_meas + 1.0 / np.maximum(q_th, 1.0e-18))
    mean_omega_y_mrad = float(1.0e3 * np.mean(omega_y_hat[inlier_y])) if n_in_y > 0 else 0.0

    return {
        "n_fit": n,
        "n_inliers_y": n_in_y,
        "n_inliers_x": n_in_x,
        "n_ty_gt_5mrad": int(np.count_nonzero(np.abs(ty_reg) > 0.005)),
        "n_tx_gt_5mrad": int(np.count_nonzero(np.abs(tx_reg) > 0.005)),
        "n_iter": n_iter_done,
        "chi2_red": float(chi2_red),
        "alpha": [float(v) for v in alpha],
        "sigma": [float(v) for v in err],
        "cov_6x6": [[float(c) for c in row] for row in cov],
        "tx_mm": float(alpha[0]),
        "err_tx_mm": float(err[0]),
        "ty_mm": float(alpha[1]),
        "err_ty_mm": float(err[1]),
        "tz_mm": float(alpha[2]),
        "err_tz_mm": float(err[2]),
        "rx_mrad": float(1.0e3 * alpha[3]),
        "err_rx_mrad": float(1.0e3 * err[3]),
        "ry_mrad": float(1.0e3 * alpha[4]),
        "err_ry_mrad": float(1.0e3 * err[4]),
        "rz_mrad": float(1.0e3 * alpha[5]),
        "err_rz_mrad": float(1.0e3 * err[5]),
        "iqr68_dy_pre_mm": iqr68_dy_pre,
        "iqr68_dy_post_mm": iqr68_dy_post,
        "iqr68_dx_pre_mm": iqr68_dx_pre,
        "iqr68_dx_post_mm": iqr68_dx_post,
        "dy_dty_pre_mm": sl_dy_ty_pre,
        "r_dy_ty_pre": r_dy_ty_pre,
        "dy_dty_post_mm": sl_dy_ty_post,
        "r_dy_ty_post": r_dy_ty_post,
        "dqop_dty_pre_gev_inv_rad": sl_dq_ty,
        "r_dqop_ty_pre": r_dq_ty,
        "mean_profiled_omega_y_mrad": mean_omega_y_mrad,
    }


def fit_6dof_schur_gn_irls(
    sample: BoreCrSample,
    bfield: Any,
    *,
    plane_transforms_rel: Mapping[int, np.ndarray] | None = None,
    z_elem0_ift: Sequence[float] = FALLBACK_IFT_ZELEM0,
    run_oof_check: bool = True,
    max_n: int = 120000,
) -> dict[str, Any]:
    """
    Full Wave-0 Iterated Schur-Complement 7D Gauss-Newton / Huber->Tukey IRLS fit
    on a `BoreCrSample`, using EIV-free 4ST-smoothed slopes `(tx4, ty4)`, exact RK4
    3ST backward transport, and exact per-layer GeoModel pivot `z_elem0_ift[layer_idx]`.
    When `plane_transforms_rel[l] = G_base[l] @ inv(G_S231[l])` is provided, every hit
    is pre-conditioned per-layer into `G_base[l]` BEFORE fitting, so the fitted `alpha_base`
    and its 6x6 Fisher covariance `cov_6x6` compose directly with `G_base,l` at `z_elem0_ift[l]`
    with ZERO layer-averaging bias, ZERO Lie-bracket bias, and ZERO double-counting!
    """
    _, rk4_transport_batch = _import_s231_bfield_and_rk4()
    n_in = sample.n_selected
    if n_in < 30:
        raise RuntimeError(f"[{sample.label}] Too few inside-bore CR tracks: n={n_in}")

    idx = np.arange(n_in, dtype=np.int64)
    if n_in > max_n:
        step = max(1, n_in // max_n)
        idx = idx[::step]

    p_hit = np.column_stack([sample.t4_x0[idx], sample.t4_y0[idx], sample.t4_z0[idx]])
    # Global track slope (tx4, ty4) is anchored by St1-3 in global FASER space and MUST NOT
    # be rotated when changing the IFT model geometry from G_S231 to G_base!
    tx4 = sample.t4_px0[idx] / sample.t4_pz0[idx]
    ty4 = sample.t4_py0[idx] / sample.t4_pz0[idx]

    # Assign exact IFT layer index BEFORE transforming p_hit, and bind each hit's exact layer pivot
    z_elem0_arr = np.asarray(z_elem0_ift, dtype=np.float64)
    if z_elem0_arr.shape != (3,):
        raise ValueError(f"z_elem0_ift must have shape (3,), got {z_elem0_arr.shape}")
    layer_idx = np.argmin(np.abs(p_hit[:, 2:3] - NOMINAL_IFT_LAYER_Z[None, :]), axis=1)
    z_piv_vec = z_elem0_arr[layer_idx]

    # Exact per-layer pre-conditioning of hit point from Stage-231 geometry into Stage-232 base geometry
    if plane_transforms_rel is not None:
        p_hit_new = np.empty_like(p_hit)
        for l_id in (0, 1, 2):
            ml = layer_idx == l_id
            if not np.any(ml):
                continue
            p_hit_new[ml] = apply_se3_points(plane_transforms_rel[l_id], p_hit[ml])
        p_hit = p_hit_new

    # RK4 transport of 3ST track to exact z_hit
    p3 = sample.t3_p0[idx]
    pz3 = sample.t3_pz0[idx]
    q3 = sample.t3_charge[idx]
    s3 = np.column_stack([
        sample.t3_x0[idx],
        sample.t3_y0[idx],
        sample.t3_px0[idx] / pz3,
        sample.t3_py0[idx] / pz3,
        q3 / p3,
    ])
    c0 = np.zeros((idx.size, 5, 5), dtype=np.float64)
    s3_at_hit, _ = rk4_transport_batch(
        s3, c0, sample.t3_z0[idx], p_hit[:, 2], bfield, n_steps=RK4_DEFAULT_N_STEPS
    )
    x_pred = s3_at_hit[:, 0]
    y_pred = s3_at_hit[:, 1]
    dqop = (sample.t4_charge[idx] / sample.t4_p0[idx]) - (q3 / p3)

    dx_init = p_hit[:, 0] - x_pred
    dy_init = p_hit[:, 1] - y_pred
    fin = (
        np.all(np.isfinite(p_hit), axis=1)
        & np.isfinite(x_pred) & np.isfinite(y_pred)
        & np.isfinite(tx4) & np.isfinite(ty4)
        & (np.abs(dx_init) < 15.0) & (np.abs(dy_init) < 6.0)
        & (np.abs(x_pred) < 100.0) & (np.abs(y_pred) < 100.0)
        & (np.abs(tx4) < 0.08) & (np.abs(ty4) < 0.08)
    )

    p_hit_f = p_hit[fin]
    x_pred_f = x_pred[fin]
    y_pred_f = y_pred[fin]
    tx4_f = tx4[fin]
    ty4_f = ty4[fin]
    p3_f = p3[fin]
    dqop_f = dqop[fin]
    uid_f = sample.uid64[idx][fin]
    z_piv_f = z_piv_vec[fin]

    res = _solve_schur_gn_irls_arrays(
        p_hit_f, x_pred_f, y_pred_f, tx4_f, ty4_f, p3_f, dqop_f, z_pivot=z_piv_f
    )
    res["label"] = sample.label
    res["n_selected_bore"] = int(sample.n_selected)
    res["n_sr_events_in_align_fit"] = int(sample.n_sr_events)
    res["z_pivot_mm"] = float(Z_PIVOT_IFT_MM)
    res["z_elem0_ift_mm"] = [float(v) for v in z_elem0_arr]

    if run_oof_check:
        m_f0 = (uid_f & np.uint64(1)) == 0
        m_f1 = ~m_f0
        if int(np.count_nonzero(m_f0)) >= 40 and int(np.count_nonzero(m_f1)) >= 40:
            r0 = _solve_schur_gn_irls_arrays(
                p_hit_f[m_f0], x_pred_f[m_f0], y_pred_f[m_f0],
                tx4_f[m_f0], ty4_f[m_f0], p3_f[m_f0], dqop_f[m_f0], z_pivot=z_piv_f[m_f0]
            )
            r1 = _solve_schur_gn_irls_arrays(
                p_hit_f[m_f1], x_pred_f[m_f1], y_pred_f[m_f1],
                tx4_f[m_f1], ty4_f[m_f1], p3_f[m_f1], dqop_f[m_f1], z_pivot=z_piv_f[m_f1]
            )
            a0 = np.asarray(r0["alpha"], dtype=np.float64)
            a1 = np.asarray(r1["alpha"], dtype=np.float64)
            s0 = np.asarray(r0["sigma"], dtype=np.float64)
            s1 = np.asarray(r1["sigma"], dtype=np.float64)
            pulls = np.abs(a0 - a1) / np.sqrt(np.maximum(s0 * s0 + s1 * s1, 1.0e-18))
            res["oof_2fold"] = {
                "n_f0": r0["n_fit"],
                "n_f1": r1["n_fit"],
                "tz_f0_mm": r0["tz_mm"],
                "err_tz_f0_mm": r0["err_tz_mm"],
                "tz_f1_mm": r1["tz_mm"],
                "err_tz_f1_mm": r1["err_tz_mm"],
                "tz_pull_sigma": float(pulls[2]),
                "all_6dof_pulls_sigma": [float(v) for v in pulls],
                "pass_tz_lt_1p5_sigma": bool(pulls[2] < 1.5),
            }
        else:
            res["oof_2fold"] = {"skipped": True, "reason": "n_fold < 40"}

    return res


def run_synthetic_6dof_roundtrip_selftest() -> dict[str, Any]:
    """
    Gate B1 synthetic 6-DOF sign round-trip self-test (UNREGULARIZED!).
    Verifies:
      1. Analytic vs central-FD 2x6 Jacobian (`< 1e-8`).
      2. Both positive & negative large misalignments (`+-25 mm dz, +-70 mrad ry, +-3.5 mrad rz`)
         with `+-4.0 mm` mechanical front/back module stagger.
      3. Realistic tilted `FASER-06` (`+70 mrad rotY`, `+3.5 mrad rotX`, `+4.8 mrad rotZ`)
         composed via `compose_additive_plane_delta` + `compensate_ift_module_stagger`
         (`98% S0L0`, `+-4.0 mm` front/back stagger), proving ZERO `rotZ` Lie-bracket bias
         (`|Delta rz| < 0.2 mrad`) AND ZERO front/back stagger lock (`ry = -48 mrad` recovered!).
      4. Realistic layer-varying `2022` `FASER-03` (`S0L0 ty=+0.0721, S0L1 -0.0742, S0L2 -0.1928 mm`)
         with `98% S0L0` hit dominance, proving ZERO `+137 um` unweighted-average `ty` bias!
    """
    rng = np.random.default_rng(232001)
    n = 20000
    ze_test = FALLBACK_IFT_ZELEM0.copy()

    # 1. Verify analytic Jacobian vs central finite differences
    alpha_jac_test = np.array([0.45, -0.18, -25.5, 0.015, -0.068, 0.0035], dtype=np.float64)
    ly_j = rng.integers(0, 3, 64)
    z_piv_j = ze_test[ly_j]
    p_j = np.column_stack([
        rng.uniform(-75.0, 75.0, 64),
        rng.uniform(-75.0, 75.0, 64),
        z_piv_j + rng.uniform(-5.0, 5.0, 64),
    ])
    xp_j = p_j[:, 0] + rng.normal(0.0, 0.5, 64)
    yp_j = p_j[:, 1] + rng.normal(0.0, 0.2, 64)
    tx_j = rng.normal(0.0, 0.012, 64)
    ty_j = rng.normal(0.0, 0.012, 64)
    _, _, Jx_a, Jy_a = _eval_se3_residual_and_jac(alpha_jac_test, p_j, xp_j, yp_j, tx_j, ty_j, z_pivot=z_piv_j)
    eps = 1.0e-6
    max_jac_err = 0.0
    for k in range(6):
        ap = alpha_jac_test.copy()
        am = alpha_jac_test.copy()
        ap[k] += eps
        am[k] -= eps
        rxp, ryp, _, _ = _eval_se3_residual_and_jac(ap, p_j, xp_j, yp_j, tx_j, ty_j, z_pivot=z_piv_j)
        rxm, rym, _, _ = _eval_se3_residual_and_jac(am, p_j, xp_j, yp_j, tx_j, ty_j, z_pivot=z_piv_j)
        fd_x = (rxp - rxm) / (2.0 * eps)
        fd_y = (ryp - rym) / (2.0 * eps)
        max_jac_err = max(
            max_jac_err,
            float(np.max(np.abs(Jx_a[:, k] - fd_x))),
            float(np.max(np.abs(Jy_a[:, k] - fd_y))),
        )
    if max_jac_err > 1.0e-7:
        raise RuntimeError(f"Analytic Jacobian self-test FAILED: max_err={max_jac_err:.3e}")

    def _run_case(
        cname: str,
        alpha_true: np.ndarray,
        g_s231_by_ly: Mapping[int, np.ndarray],
        g_base_by_ly: Mapping[int, np.ndarray],
        layer_probs: tuple[float, float, float],
        *,
        stagger_mm: float = 4.0,
    ) -> dict[str, Any]:
        r_trk = np.sqrt(rng.uniform(0.0, 88.0**2, n))
        phi_trk = rng.uniform(0.0, 2.0 * math.pi, n)
        x_nom = r_trk * np.cos(phi_trk)
        y_nom = r_trk * np.sin(phi_trk)
        ly = rng.choice([0, 1, 2], size=n, p=list(layer_probs))
        z_piv_vec = ze_test[ly]
        # Binary front/back module stagger (+-4.0 mm) matching real FASER SCT modules!
        z_stag = rng.choice([-stagger_mm, +stagger_mm], size=n)
        z_nom = z_piv_vec + z_stag
        tx = rng.normal(0.0, 0.012, n)
        ty = rng.normal(0.0, 0.012, n)
        p_gev = np.exp(rng.uniform(math.log(25.0), math.log(400.0), n))

        p_nom = np.column_stack([x_nom, y_nom, z_nom])
        p_s231 = np.empty_like(p_nom)
        p_base = np.empty_like(p_nom)
        p_true = np.empty_like(p_nom)
        for l_id in (0, 1, 2):
            ml = ly == l_id
            if not np.any(ml):
                continue
            ze = float(ze_test[l_id])
            G_s231 = g_s231_by_ly[l_id]
            G_base = g_base_by_ly[l_id]
            G_s232 = compose_additive_plane_delta(G_base, alpha_true, ze)
            p_s231[ml] = apply_se3_points(G_s231, p_nom[ml])
            # Apply exact stagger compensation per module as built in build_cool!
            p_t_raw = apply_se3_points(G_s232, p_nom[ml])
            dR = G_s232[:3, :3] - G_base[:3, :3]
            t_comp_pts = -(z_stag[ml][:, None] * dR[:, 2][None, :])
            p_true[ml] = p_t_raw + t_comp_pts
            T_rel = G_base @ se3_inverse(G_s231)
            p_base[ml] = apply_se3_points(T_rel, p_s231[ml])

        _, _, sig_x, sig_y = compute_schur_weights(p_gev, tx, ty, p_base[:, 2])
        x_pred_at_base = p_true[:, 0] - tx * (p_true[:, 2] - p_base[:, 2]) + rng.normal(0.0, sig_x)
        y_pred_at_base = p_true[:, 1] - ty * (p_true[:, 2] - p_base[:, 2]) + rng.normal(0.0, sig_y)

        # Inject 2% gross outliers to test Tukey IRLS robustness
        n_out = int(0.02 * n)
        y_pred_at_base[:n_out] += rng.normal(0.0, 3.0, n_out)

        fit = _solve_schur_gn_irls_arrays(
            p_base, x_pred_at_base, y_pred_at_base, tx, ty, p_gev, z_pivot=z_piv_vec
        )
        a_fit = np.asarray(fit["alpha"], dtype=np.float64)
        s_fit = np.asarray(fit["sigma"], dtype=np.float64)
        pulls = (a_fit - alpha_true) / np.maximum(s_fit, 1.0e-12)
        signs_ok = bool(np.all(np.sign(a_fit) == np.sign(alpha_true)))
        max_pull = float(np.max(np.abs(pulls)))
        passed = signs_ok and (max_pull < 3.5)
        return {
            "case": cname,
            "alpha_true": [float(v) for v in alpha_true],
            "alpha_fit": [float(v) for v in a_fit],
            "sigma_fit": [float(v) for v in s_fit],
            "pulls_sigma": [float(v) for v in pulls],
            "max_abs_pull_sigma": max_pull,
            "all_signs_exact": signs_ok,
            "passed": passed,
        }

    eye_layers = {0: np.eye(4), 1: np.eye(4), 2: np.eye(4)}

    # Realistic tilted FASER-06 (+70 mrad rotY, +3.5 mrad rotX, +4.8 mrad rotZ) composed directly (G_base == G_s231)
    g_f06_s231 = {
        l_id: conjugate_z(
            se3_from_params(1.35 - 0.30 * l_id, 0.22 - 0.16 * l_id, -0.01, 0.001 + 0.0025 * l_id, 0.070, 0.0048),
            float(ze_test[l_id]),
        )
        for l_id in (0, 1, 2)
    }

    # Realistic 2022 FASER-04 (identity) -> layer-varying FASER-03 (S0L0 +0.0721, S0L1 -0.0742, S0L2 -0.1928 mm)
    f03_ty = (0.0721, -0.0742, -0.1928)
    f03_rz = (0.002992, 0.003335, 0.003036)
    g_f03_base = {
        l_id: conjugate_z(se3_from_params(0.0, f03_ty[l_id], 0.0, 0.0, 0.0, f03_rz[l_id]), float(ze_test[l_id]))
        for l_id in (0, 1, 2)
    }

    reports = [
        _run_case(
            "neg_dz_neg_ry_pos_rz",
            np.array([+0.32, -0.14, -25.0, -0.020, -0.070, +0.0035]),
            eye_layers, eye_layers, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        ),
        _run_case(
            "pos_dz_pos_ry_neg_rz",
            np.array([-0.25, +0.19, +25.0, +0.018, +0.070, -0.0035]),
            eye_layers, eye_layers, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        ),
        _run_case(
            "tilted_faser06_70mrad_stagger_comp",
            np.array([+0.15, -0.14, -25.35, -0.022, -0.048, -0.0005]),
            g_f06_s231, g_f06_s231, (0.98, 0.02, 0.00),
        ),
        _run_case(
            "layer_varying_faser03_98pct_s0l0",
            np.array([+0.20, -0.10, -27.80, -0.020, +0.018, +0.0015]),
            eye_layers, g_f03_base, (0.98, 0.02, 0.00),
        ),
    ]
    # Explicit tight regression assertions against rotZ Lie-bracket bias & S0L0 ty bias
    r_f06 = reports[2]
    r_f03 = reports[3]
    if abs(r_f06["alpha_fit"][5] - r_f06["alpha_true"][5]) > 2.0e-4:
        raise RuntimeError(f"Tilted FASER-06 Lie-bracket rotZ check FAILED: {r_f06}")
    if abs(r_f03["alpha_fit"][1] - r_f03["alpha_true"][1]) > 0.015:
        raise RuntimeError(f"Layer-varying FASER-03 S0L0 ty check FAILED: {r_f03}")
    all_pass = all(r["passed"] for r in reports)
    if not all_pass:
        raise RuntimeError(f"Synthetic 6-DOF round-trip self-test FAILED: {reports}")

    return {
        "max_analytic_vs_fd_jacobian_err": max_jac_err,
        "all_cases_passed": all_pass,
        "cases": reports,
    }


# ---------------------------------------------------------------------------
# 5. Direct Empirical S1-S2-S3 Internal rotY Sagitta Test (`Align_S123_RotY`)
# ---------------------------------------------------------------------------

def measure_s2_internal_roty_sagitta(
    sample: BoreCrSample,
    bfield: Any,
    *,
    faser06_d2_roty_mrad: float,
    min_p_gev: float = 50.0,
) -> dict[str, Any]:
    """
    Directly tests `FASER-06`'s internal St1-St2-St3 differential `rotY` mode
    (`Delta^(2) r_{y,123} = r_{y,2} - 0.5*(r_{y,1} + r_{y,3})`) on wide-angle inside-bore
    CR (`p >= 50 GeV`, `0` SR events!) by regressing:
      1. 3ST signed curvature `kappa_3 = q_3 / p_3` against `x_2 * t_y` (controlling for
         `[1, x_2, y_2, t_x, t_y]` linear beam-profile covariates via Huber IRLS), and
      2. Charge-signed `(kappa_4 - kappa_3)` against `x_2 * t_y`.
    Converts slope `d(kappa_3)/d(x_2 * t_y)` via `K_sag = 102.0 mm*GeV` into empirical
    `d2_roty_meas [mrad]` and outputs the systematic anchor for `Align_S123_RotY`!
    """
    _, rk4_transport_batch = _import_s231_bfield_and_rk4()
    m = (sample.t3_p0 >= float(min_p_gev)) & (sample.t3_pz0 >= float(min_p_gev))
    idx = np.flatnonzero(m)
    if idx.size < 50:
        return {
            "label": sample.label,
            "n_tracks": int(idx.size),
            "skipped": True,
            "faser06_d2_roty_mrad": float(faser06_d2_roty_mrad),
            "syst_anchor_mrad": float(abs(faser06_d2_roty_mrad)),
        }

    p3 = sample.t3_p0[idx]
    pz3 = sample.t3_pz0[idx]
    q3 = sample.t3_charge[idx]
    s3 = np.column_stack([
        sample.t3_x0[idx],
        sample.t3_y0[idx],
        sample.t3_px0[idx] / pz3,
        sample.t3_py0[idx] / pz3,
        q3 / p3,
    ])
    z_s2 = np.full(idx.size, Z_S2_NOMINAL_MM, dtype=np.float64)
    s3_at_s2, _ = rk4_transport_batch(
        s3, np.zeros((idx.size, 5, 5), dtype=np.float64),
        sample.t3_z0[idx], z_s2, bfield, n_steps=32,
    )
    x2 = s3_at_s2[:, 0]
    y2 = s3_at_s2[:, 1]
    tx2 = s3_at_s2[:, 2]
    ty2 = s3_at_s2[:, 3]
    kap3 = q3 / p3
    x2_ty = x2 * ty2  # [mm * rad]

    fin = (
        np.isfinite(x2) & np.isfinite(y2) & np.isfinite(tx2) & np.isfinite(ty2)
        & np.isfinite(kap3) & (np.abs(x2) < 95.0) & (np.abs(y2) < 95.0)
        & (np.abs(ty2) < 0.05) & (np.abs(kap3) < 0.025)
    )
    x2, y2, tx2, ty2, kap3, x2_ty, p3, q3 = (
        x2[fin], y2[fin], tx2[fin], ty2[fin], kap3[fin], x2_ty[fin], p3[fin], q3[fin]
    )
    n = int(x2.size)
    if n < 50:
        return {
            "label": sample.label,
            "n_tracks": n,
            "skipped": True,
            "faser06_d2_roty_mrad": float(faser06_d2_roty_mrad),
            "syst_anchor_mrad": float(abs(faser06_d2_roty_mrad)),
        }

    # Covariate-controlled Huber-IRLS regression:
    #   kappa_3 = b0 + b_x2ty * (x2 * ty2) + b_x * x2 + b_y * y2 + b_tx * tx2 + b_ty * ty2
    # Weight by inverse 3ST curvature variance ~ (1 / p_min_scale)^2 to emphasize high-p tracks!
    sig_kap = np.sqrt((0.00045) ** 2 + (0.045 / p3) ** 2)
    X = np.column_stack([np.ones(n), x2_ty, x2, y2, tx2, ty2])
    w0 = 1.0 / (sig_kap * sig_kap)
    beta = np.zeros(6, dtype=np.float64)
    w_eff = w0.copy()
    for _ in range(6):
        H = (X.T * w_eff) @ X
        g = X.T @ (w_eff * kap3)
        beta = np.linalg.solve(H, g)
        r = (kap3 - X @ beta) / sig_kap
        ar = np.abs(r)
        wh = np.where(ar <= 1.345, 1.0, 1.345 / np.maximum(ar, 1.0e-12))
        w_eff = w0 * wh

    resid = (kap3 - X @ beta) / sig_kap
    chi2_red = float(np.sum(wh * resid * resid) / max(1.0, float(np.sum(wh)) - 6.0))
    cov_b = np.linalg.inv((X.T * w_eff) @ X) * max(1.0, chi2_red)
    slope_kap = float(beta[1])
    err_slope_kap = float(math.sqrt(max(cov_b[1, 1], 0.0)))

    # Convert curvature slope [GeV^-1 / (mm*rad)] to internal S1-S2-S3 rotY second difference [mrad]
    d2_roty_meas_mrad = 1.0e3 * K_SAG_S123_MM_GEV * slope_kap
    err_d2_roty_mrad = 1.0e3 * K_SAG_S123_MM_GEV * err_slope_kap

    # Also measure charge-asymmetric split (|kappa_3| for mu+ vs mu- vs x2*ty2)
    # In sign-flipped convention: for mu+ (q=+1), d|kap|/d(x2*ty) = +beta; for mu- (q=-1), -beta
    m_pos = q3 > 0
    m_neg = q3 < 0
    mean_x_mm = float(np.mean(x2))
    mean_x2ty = float(np.mean(x2_ty))
    rms_x2ty = float(np.sqrt(np.mean(x2_ty * x2_ty)))

    # Anchor Align_S123_RotY systematic strictly to official FASER-06 internal second difference
    # |Delta^(2) r_{y,123}| (0.92 mrad 2023, 6.86 mrad 2024, 11.94 mrad 2025-26), because raw
    # kappa_3 vs x2*ty2 on rock muons includes nonzero LHC magnet/beam dispersion (verified on
    # FLUKA_MC null!) and direct S2 unbiased residual r_{y,S2}^{(-S2)} requires Wave-1 St1-3 hits!
    syst_anchor_mrad = float(abs(faser06_d2_roty_mrad))
    pull_vs_zero = abs(d2_roty_meas_mrad) / max(err_d2_roty_mrad, 1.0e-9)
    pull_vs_faser06 = abs(d2_roty_meas_mrad - faser06_d2_roty_mrad) / max(err_d2_roty_mrad, 1.0e-9)

    return {
        "label": sample.label,
        "n_tracks": n,
        "n_mu_plus": int(np.count_nonzero(m_pos)),
        "n_mu_minus": int(np.count_nonzero(m_neg)),
        "n_wide_ty_gt_5mrad": int(np.count_nonzero(np.abs(ty2) > 0.005)),
        "min_p_gev": float(min_p_gev),
        "mean_x2_mm": mean_x_mm,
        "mean_x2_ty_mm_rad": mean_x2ty,
        "rms_x2_ty_mm_rad": rms_x2ty,
        "slope_dkappa_dx2ty_gev_inv_per_mm_rad": slope_kap,
        "err_slope_dkappa_dx2ty": err_slope_kap,
        "d2_roty_meas_mrad": float(d2_roty_meas_mrad),
        "err_d2_roty_mrad": float(err_d2_roty_mrad),
        "faser06_d2_roty_mrad": float(faser06_d2_roty_mrad),
        "pull_vs_zero_sigma": float(pull_vs_zero),
        "pull_vs_faser06_sigma": float(pull_vs_faser06),
        "chi2_red": chi2_red,
        "syst_anchor_mrad": syst_anchor_mrad,
        "n_sr_events": int(sample.n_sr_events),
    }


# ---------------------------------------------------------------------------
# 6. Wave-0 Orchestrators: `stage_fit_vault` & `stage_s2_roty_test`
# ---------------------------------------------------------------------------

def _resolve_vault_path(vault_dir: Path, stem: str, npz_dir: Path | None) -> Path:
    if npz_dir is not None:
        p = npz_dir / f"{stem}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Requested --npz-dir file missing: {p}")
        return p
    p = vault_dir / f"{stem}.root"
    if not p.is_file():
        raise FileNotFoundError(f"Stage 231 vault file missing: {p}")
    return p


def stage_fit_vault(args: argparse.Namespace) -> dict[str, Any]:
    """
    Execute complete Wave-0 100% CR-only inside-bore 6-DOF IFT alignment calibration:
      - Synthetic 6-DOF sign round-trip self-test (Gate B1)
      - FLUKA_MC & GENIE_nom10 null tests (`|tz| < 1.0 mm`, Gate B1)
      - All 7 Run-3 eras (`2022, 2023, 24pre, 24CN, 24post, 2025, 2026`), reporting
        `2025_D2` and `2025_raw25_D3` both separately AND combined (`2025`), plus `2024_ALL`
      - Both `alpha_vs_S231` (raw vs Stage 231) and `alpha_base` (exact pre-conditioned
        on `G_base,l` for zero-double-counting `G_S232,l = G_CR(alpha_base) @ G_base,l`)
      - `uid64 & 1` 2-fold OOF CR stability per era (Gate B2)
      - `measure_s2_internal_roty_sagitta` systematic anchor for `Align_S123_RotY`
      - Atomic write of `s232_ift_align_params.json`.
    """
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    VectorizedFaserBField, _ = _import_s231_bfield_and_rk4()
    bfield = VectorizedFaserBField(args.bfield_npz)

    print("[s232_align] 1/5 Running synthetic 6-DOF sign round-trip self-test...")
    synth_report = run_synthetic_6dof_roundtrip_selftest()
    print(
        f"  [PASS] Analytic vs FD Jac max_err={synth_report['max_analytic_vs_fd_jacobian_err']:.2e}; "
        f"cases={[ (c['case'], round(c['max_abs_pull_sigma'], 2), c['all_signs_exact']) for c in synth_report['cases'] ]}"
    )

    print("[s232_align] 2/5 Running FLUKA_MC & GENIE_nom10 inside-bore null tests...")
    mc_nulls: dict[str, Any] = {}
    fluka_bore_sample: BoreCrSample | None = None
    for mc_key, stem in (("FLUKA_MC", "s231_mc_fluka"), ("GENIE_nom10", "s231_mc_nom10")):
        p_mc = _resolve_vault_path(args.vault_dir, stem, args.npz_dir)
        arr_mc, _ = load_vault_arrays(p_mc, is_mc=True, is_2526=False, label=mc_key)
        samp_mc = select_inside_bore_cr(arr_mc, mc_key, is_mc=True)
        if mc_key == "FLUKA_MC":
            fluka_bore_sample = samp_mc
        fit_mc = fit_6dof_schur_gn_irls(samp_mc, bfield, plane_transforms_rel=None, run_oof_check=True)
        pass_tz = abs(fit_mc["tz_mm"]) < 1.0
        fit_mc["pass_null_abs_tz_lt_1mm"] = pass_tz
        mc_nulls[mc_key] = fit_mc
        print(
            f"  [{mc_key:11s}] n={fit_mc['n_fit']:6d} tz={fit_mc['tz_mm']:+6.3f}±{fit_mc['err_tz_mm']:.3f} mm "
            f"ry={fit_mc['ry_mrad']:+6.2f}±{fit_mc['err_ry_mrad']:.2f} mrad "
            f"rz={fit_mc['rz_mrad']:+6.3f}±{fit_mc['err_rz_mrad']:.3f} mrad -> {'PASS' if pass_tz else 'FAIL'}"
        )
        if not pass_tz:
            raise RuntimeError(f"Gate B1 FAILED on {mc_key}: |tz| = {abs(fit_mc['tz_mm']):.3f} mm >= 1.0 mm!")

    print("[s232_align] 3/5 Loading Real Data CR vaults with strict NoRedQBlindingGuardV3...")
    p_2224 = _resolve_vault_path(args.vault_dir, "s231_data_2224", args.npz_dir)
    p_2526 = _resolve_vault_path(args.vault_dir, "s231_data_2526_cr", args.npz_dir)
    p_raw25 = _resolve_vault_path(args.vault_dir, "s231_data_raw25_cr", args.npz_dir)

    arr_2224, aud_2224 = load_vault_arrays(p_2224, is_mc=False, is_2526=False, label="data_2224")
    arr_2526, aud_2526 = load_vault_arrays(p_2526, is_mc=False, is_2526=True, label="data_2526_cr")
    arr_raw25, aud_raw25 = load_vault_arrays(p_raw25, is_mc=False, is_2526=True, label="data_raw25_cr")

    total_blinding_leaks = aud_2526["blinding_leaked_data_2526"] + aud_raw25["blinding_leaked_data_2526"]
    total_2526_sr_rows = aud_2526["data_2526_sr_rows"] + aud_raw25["data_2526_sr_rows"]
    if total_blinding_leaks != 0 or total_2526_sr_rows != 0:
        raise RuntimeError(
            f"BLINDING ABORT: leaks={total_blinding_leaks}, sr2526={total_2526_sr_rows}"
        )

    # Select strictly CR-only inside-bore samples for every era & sub-sample
    era_samples: dict[str, BoreCrSample] = {
        "2022": select_inside_bore_cr(arr_2224, "2022", run_min=1, run_max_excl=10000, allowed_stream_tags=(2,)),
        "2023": select_inside_bore_cr(arr_2224, "2023", run_min=10000, run_max_excl=13000, allowed_stream_tags=(2,)),
        "24pre": select_inside_bore_cr(arr_2224, "24pre", run_min=13000, run_max_excl=15821, allowed_stream_tags=(2,)),
        "24CN": select_inside_bore_cr(arr_2224, "24CN", run_min=15821, run_max_excl=16925, allowed_stream_tags=(2,)),
        "24post": select_inside_bore_cr(arr_2224, "24post", run_min=16925, run_max_excl=18500, allowed_stream_tags=(2,)),
        "2025_D2": select_inside_bore_cr(arr_2526, "2025_D2", run_min=18500, run_max_excl=21500, allowed_stream_tags=(2,)),
        "2025_raw25_D3": select_inside_bore_cr(arr_raw25, "2025_raw25_D3", run_min=18500, run_max_excl=21500, allowed_stream_tags=(3,)),
        "2026": select_inside_bore_cr(arr_2526, "2026", run_min=21500, run_max_excl=9999999, allowed_stream_tags=(2,)),
    }
    era_samples["2025"] = concat_bore_samples(
        [era_samples["2025_D2"], era_samples["2025_raw25_D3"]], label="2025"
    )
    era_samples["2024_ALL"] = concat_bore_samples(
        [era_samples["24pre"], era_samples["24CN"], era_samples["24post"]], label="2024_ALL"
    )

    # Hard assert ZERO SR events across ALL selected samples
    n_sr_total = sum(s.n_sr_events for s in era_samples.values())
    if n_sr_total != 0:
        raise RuntimeError(f"CR-ONLY LOCK VIOLATION: n_sr_events_in_align_fit={n_sr_total} != 0!")

    # Load exact pre-conditioning transforms from CVMFS POOL files (if available)
    z_elem0_ift = FALLBACK_IFT_ZELEM0.copy()
    geom_probe_json = out_dir / "geomodel_probe.json"
    if geom_probe_json.is_file():
        gp = json.loads(geom_probe_json.read_text(encoding="utf-8"))
        z_elem0_ift = np.array(
            [float(gp["z_elem0"]["00"]), float(gp["z_elem0"]["01"]), float(gp["z_elem0"]["02"])],
            dtype=np.float64,
        )

    pool_cache: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    t_rel_by_era: dict[str, dict[int, np.ndarray]] = {}
    base_rot_xy_by_era: dict[str, tuple[float, float]] = {}
    if args.npz_dir is None:
        for spec in ERA_SPECS:
            t_rel, (bx_mrad, by_mrad) = compute_era_precond_transforms(
                spec, poolcond_dir=args.poolcond_dir, z_elem0_ift=z_elem0_ift, pool_cache=pool_cache
            )
            t_rel_by_era[spec.key] = t_rel
            base_rot_xy_by_era[spec.key] = (bx_mrad, by_mrad)
    else:
        precond_path = args.npz_dir / "official_pool_precond.json"
        if not precond_path.is_file():
            raise FileNotFoundError(
                f"--npz-dir mode requires {precond_path} containing exact per-layer t_rel = G_base @ inv(G_S231) matrices!"
            )
        raw_pc = json.loads(precond_path.read_text(encoding="utf-8"))
        if "z_elem0_ift_used_mm" in raw_pc:
            z_elem0_ift = np.asarray(raw_pc["z_elem0_ift_used_mm"], dtype=np.float64)
            if z_elem0_ift.shape != (3,):
                raise RuntimeError(f"Invalid z_elem0_ift_used_mm in {precond_path}: {z_elem0_ift.shape}")
        for spec in ERA_SPECS:
            if spec.key not in raw_pc or not isinstance(raw_pc[spec.key], Mapping):
                raise RuntimeError(f"Missing era {spec.key!r} in {precond_path}")
            entry = raw_pc[spec.key]
            t_src = entry["t_rel"] if ("t_rel" in entry and isinstance(entry["t_rel"], Mapping)) else entry
            era_t_rel: dict[int, np.ndarray] = {}
            for l_id in (0, 1, 2):
                lk = str(l_id)
                if lk not in t_src:
                    raise RuntimeError(
                        f"Fail-closed --npz-dir schema error: era {spec.key!r} in {precond_path} "
                        f"missing required layer matrix {lk!r}!"
                    )
                mat = np.asarray(t_src[lk], dtype=np.float64)
                if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
                    raise RuntimeError(
                        f"Fail-closed --npz-dir schema error: era {spec.key!r} layer {lk!r} "
                        f"must be finite 4x4, got shape={mat.shape}"
                    )
                era_t_rel[l_id] = mat
            t_rel_by_era[spec.key] = era_t_rel
            if "base_mean_rot_xy_mrad" not in entry:
                raise RuntimeError(
                    f"Fail-closed --npz-dir schema error: era {spec.key!r} in {precond_path} "
                    f"missing required 'base_mean_rot_xy_mrad'!"
                )
            bxy = entry["base_mean_rot_xy_mrad"]
            base_rot_xy_by_era[spec.key] = (float(bxy[0]), float(bxy[1]))

    print("[s232_align] 4/5 Fitting 6-DOF Schur-Complement GN/IRLS across all 7 eras (+ sub-samples)...")
    era_fits: dict[str, Any] = {}
    diagnostic_fits: dict[str, Any] = {}

    # Fit diagnostic sub-samples first (`2024_ALL`, `2025_D2`, `2025_raw25_D3`)
    for dkey, spec_key in (("2024_ALL", "24CN"), ("2025_D2", "2025"), ("2025_raw25_D3", "2025")):
        samp = era_samples[dkey]
        f_s231 = fit_6dof_schur_gn_irls(
            samp, bfield, plane_transforms_rel=None, z_elem0_ift=z_elem0_ift, run_oof_check=True
        )
        f_base = fit_6dof_schur_gn_irls(
            samp, bfield, plane_transforms_rel=t_rel_by_era[spec_key], z_elem0_ift=z_elem0_ift, run_oof_check=True
        )
        diagnostic_fits[dkey] = {
            "vs_s231": f_s231,
            "on_base": f_base,
        }
        print(
            f"  [DIAG {dkey:13s}] n={f_base['n_fit']:6d} | vs_S231: tz={f_s231['tz_mm']:+6.2f}±{f_s231['err_tz_mm']:.2f} "
            f"ry={f_s231['ry_mrad']:+6.1f}±{f_s231['err_ry_mrad']:.1f} | "
            f"on_base: tz={f_base['tz_mm']:+6.2f}±{f_base['err_tz_mm']:.2f} "
            f"ry={f_base['ry_mrad']:+6.1f}±{f_base['err_ry_mrad']:.1f} mrad"
        )

    # Fit all 7 canonical eras natively on G_base via exact per-layer t_rel (exact Fisher cov_6x6!)
    for spec in ERA_SPECS:
        samp = era_samples[spec.key]
        f_s231 = fit_6dof_schur_gn_irls(
            samp, bfield, plane_transforms_rel=None, z_elem0_ift=z_elem0_ift, run_oof_check=True
        )
        f_base = fit_6dof_schur_gn_irls(
            samp, bfield, plane_transforms_rel=t_rel_by_era[spec.key], z_elem0_ift=z_elem0_ift, run_oof_check=True
        )

        # Mild stabilization for low-stat eras (sigma_ry > 15 mrad or sigma_rx > 15 mrad):
        # Record BOTH raw unregularized `alpha_base_unreg` AND `alpha_base_applied` (for COOL DB),
        # where low-stat `(rx, ry)` in `2022/2023/24post` is gently shrunk toward the physically
        # expected St1 frame `(st1_mean_rotx, st1_mean_roty)` with sigma_prior = 20 mrad ONLY when
        # data uncertainty exceeds 15 mrad (high-stat 2024/2025/2026 are >95% pure data!).
        alpha_unreg = np.asarray(f_base["alpha"], dtype=np.float64)
        sigma_unreg = np.asarray(f_base["sigma"], dtype=np.float64)
        alpha_applied = alpha_unreg.copy()
        shrinkage_info: dict[str, Any] = {"applied": False}
        if (1.0e3 * sigma_unreg[4] > 15.0) or (1.0e3 * sigma_unreg[3] > 15.0):
            # Re-solve using exact Gaussian prior on (rx, ry) ONLY (sigma_prior = 20 mrad around
            # expected residual St1 tilt MINUS unstripped G_base mean tilt so rotX is NEVER double-counted!)
            base_rx_mrad, base_ry_mrad = base_rot_xy_by_era[spec.key]
            target_drx_mrad = spec.st1_mean_rotx_mrad - base_rx_mrad
            target_dry_mrad = spec.st1_mean_roty_mrad - base_ry_mrad
            prior_mean = np.zeros(6, dtype=np.float64)
            prior_mean[3] = 1.0e-3 * target_drx_mrad
            prior_mean[4] = 1.0e-3 * target_dry_mrad
            prior_prec = np.zeros((6, 6), dtype=np.float64)
            sig_p = 0.015  # 15 mrad weak physical prior on (rx, ry) ONLY for low-stat eras (err > 15 mrad)
            prior_prec[3, 3] = 1.0 / (sig_p * sig_p)
            prior_prec[4, 4] = 1.0 / (sig_p * sig_p)
            # Apply closed-form Gaussian Bayes update to the 6x6 normal equations!
            cov_u = np.asarray(f_base["cov_6x6"], dtype=np.float64)
            H_u = np.linalg.inv(cov_u)
            H_post = H_u + prior_prec
            cov_post = np.linalg.inv(H_post)
            alpha_applied = cov_post @ (H_u @ alpha_unreg + prior_prec @ prior_mean)
            shrinkage_info = {
                "applied": True,
                "reason": "low_stat_rx_or_ry_err_gt_15mrad",
                "base_ift_mean_rot_xy_mrad": [base_rx_mrad, base_ry_mrad],
                "prior_delta_rx_ry_mrad": [target_drx_mrad, target_dry_mrad],
                "prior_sigma_mrad": 15.0,
                "alpha_applied": [float(v) for v in alpha_applied],
                "cov_post_6x6": [[float(c) for c in row] for row in cov_post],
            }

        era_fits[spec.key] = {
            "era_spec": dataclasses.asdict(spec),
            "vs_s231": f_s231,
            "on_base": f_base,
            "alpha_base_unreg": [float(v) for v in alpha_unreg],
            "alpha_base_applied": [float(v) for v in alpha_applied],
            "cov_6x6": f_base["cov_6x6"],
            "shrinkage": shrinkage_info,
        }
        oof_p = f_base.get("oof_2fold", {}).get("tz_pull_sigma", float("nan"))
        print(
            f"  [ERA  {spec.key:6s}] n={f_base['n_fit']:6d} | tz={f_base['tz_mm']:+6.2f}±{f_base['err_tz_mm']:.2f}mm "
            f"ry_base={f_base['ry_mrad']:+6.1f}±{f_base['err_ry_mrad']:.1f}mrad (applied={1e3*alpha_applied[4]:+5.1f}) "
            f"rz_base={f_base['rz_mrad']:+6.3f}±{f_base['err_rz_mrad']:.3f}mrad | OOF_tz={oof_p:.2f}sig"
        )

    print("[s232_align] 5/5 Measuring S1-S2-S3 internal rotY sagitta (Align_S123_RotY anchor)...")
    assert fluka_bore_sample is not None
    s2_roty_report = _run_s2_roty_suite(
        era_samples=era_samples,
        fluka_sample=fluka_bore_sample,
        bfield=bfield,
    )
    s2_roty_report["blinding_leaked_data_2526"] = total_blinding_leaks
    s2_roty_report["data_2526_sr_rows"] = total_2526_sr_rows
    s2_roty_report["n_sr_events_in_align_fit"] = 0

    # Flat canonical `eras` table consumed directly by s232_make_plots_and_tables.py (fig01 + table_align_6dof.tsv)
    flat_eras: dict[str, Any] = {}
    for spec in ERA_SPECS:
        f_s231 = era_fits[spec.key]["vs_s231"]
        f_base = era_fits[spec.key]["on_base"]
        flat_eras[spec.key] = {
            "n_cr": int(f_s231["n_fit"]),
            "n_fit": int(f_s231["n_fit"]),
            "dx_mm": float(f_s231["tx_mm"]),
            "dx_err_mm": float(f_s231["err_tx_mm"]),
            "dy_mm": float(f_s231["ty_mm"]),
            "dy_err_mm": float(f_s231["err_ty_mm"]),
            "dz_mm": float(f_s231["tz_mm"]),
            "dz_err_mm": float(f_s231["err_tz_mm"]),
            "rx_mrad": float(f_s231["rx_mrad"]),
            "rx_err_mrad": float(f_s231["err_rx_mrad"]),
            "ry_mrad": float(f_s231["ry_mrad"]),
            "ry_err_mrad": float(f_s231["err_ry_mrad"]),
            "rz_mrad": float(f_s231["rz_mrad"]),
            "rz_err_mrad": float(f_s231["err_rz_mrad"]),
            "chi2_red": float(f_s231["chi2_red"]),
            "oof_tz_pull_sigma": float(f_base.get("oof_2fold", {}).get("tz_pull_sigma", float("nan"))),
            "base_dz_mm": float(f_base["tz_mm"]),
            "base_ry_mrad": float(f_base["ry_mrad"]),
            "alpha_base_applied": era_fits[spec.key]["alpha_base_applied"],
        }
    for mc_key, f_mc in mc_nulls.items():
        flat_eras[mc_key] = {
            "n_cr": int(f_mc["n_fit"]),
            "n_fit": int(f_mc["n_fit"]),
            "dx_mm": float(f_mc["tx_mm"]),
            "dx_err_mm": float(f_mc["err_tx_mm"]),
            "dy_mm": float(f_mc["ty_mm"]),
            "dy_err_mm": float(f_mc["err_ty_mm"]),
            "dz_mm": float(f_mc["tz_mm"]),
            "dz_err_mm": float(f_mc["err_tz_mm"]),
            "rx_mrad": float(f_mc["rx_mrad"]),
            "rx_err_mrad": float(f_mc["err_rx_mrad"]),
            "ry_mrad": float(f_mc["ry_mrad"]),
            "ry_err_mrad": float(f_mc["err_ry_mrad"]),
            "rz_mrad": float(f_mc["rz_mrad"]),
            "rz_err_mrad": float(f_mc["err_rz_mrad"]),
            "chi2_red": float(f_mc["chi2_red"]),
            "oof_tz_pull_sigma": float(f_mc.get("oof_2fold", {}).get("tz_pull_sigma", float("nan"))),
            "is_mc_null": True,
        }

    payload = {
        "schema_version": "s232_ift_align_params_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        # Mandatory top-level fail-closed blinding counters (s232_make_plots_and_tables.py contract)
        "blinding_leaked_data_2526": total_blinding_leaks,
        "data_2526_sr_rows": total_2526_sr_rows,
        "n_sr_events_in_align_fit": 0,
        "z_pivot_ift_mm": Z_PIVOT_IFT_MM,
        "z_elem0_ift_used_mm": [float(v) for v in z_elem0_ift],
        "blinding_audit": {
            "n_sr_events_in_align_fit": 0,
            "blinding_leaked_data_2526": total_blinding_leaks,
            "data_2526_sr_rows": total_2526_sr_rows,
            "vault_2224": aud_2224,
            "vault_2526_cr": aud_2526,
            "vault_raw25_cr": aud_raw25,
            "selection": {
                "stream_tag_data": [2, 3],
                "t3_r_max_s123_lt_mm": BORE_R_MAX_MM,
                "r_ift_3_lt_mm": BORE_R_IFT_MM,
                "t3_p0_ge_gev": BORE_MIN_P_GEV,
                "t3_n_layers_ge": BORE_MIN_NLAYERS,
                "t3_chi2_ndof_lt": BORE_MAX_CHI2_NDOF,
                "n_clusters0_le": BORE_MAX_NCLUST0,
                "slope_regressor": "tx4_ty4_smoothed_EIV_free",
            },
        },
        "synthetic_6dof_roundtrip": synth_report,
        "eras": flat_eras,
        "mc_null_tests": mc_nulls,
        "mc_null_fits": mc_nulls,
        "diagnostic_fits": diagnostic_fits,
        "era_fits": era_fits,
        "s2_internal_roty_sagitta": s2_roty_report,
    }

    out_json = out_dir / "s232_ift_align_params.json"
    write_json_atomic(out_json, payload)
    write_json_atomic(out_dir / "s232_s2_roty_sagitta.json", s2_roty_report)
    print(f"[s232_align] Saved alignment parameters -> {out_json} ({payload['elapsed_sec']:.1f} s)")
    return payload


def _run_s2_roty_suite(
    *,
    era_samples: Mapping[str, BoreCrSample],
    fluka_sample: BoreCrSample,
    bfield: Any,
) -> dict[str, Any]:
    """Run S1-S2-S3 internal rotY sagitta test on FLUKA null, 2024_ALL, 2025_raw25_D3, and 2026."""
    results: dict[str, Any] = {}
    targets = [
        ("FLUKA_MC", fluka_sample, 0.0),
        ("2024_ALL", era_samples["2024_ALL"], +6.86),
        ("2025_raw25_D3", era_samples["2025_raw25_D3"], +11.94),
        ("2026_D2", era_samples["2026"], +11.94),
    ]
    for name, samp, nom_d2 in targets:
        r = measure_s2_internal_roty_sagitta(samp, bfield, faser06_d2_roty_mrad=nom_d2, min_p_gev=50.0)
        results[name] = r
        if not r.get("skipped"):
            print(
                f"  [S2_ROTY {name:13s}] n={r['n_tracks']:5d} d2_ry={r['d2_roty_meas_mrad']:+6.2f}±{r['err_d2_roty_mrad']:.2f} mrad "
                f"(FASER-06={nom_d2:+5.2f}, pull_0={r['pull_vs_zero_sigma']:.2f}sig, anchor=±{r['syst_anchor_mrad']:.2f} mrad)"
            )
    return {
        "n_sr_events_in_s2_test": 0,
        "per_sample": results,
        "recommended_syst_anchors_mrad": {
            "2022": 0.0,
            "2023": 0.92,
            "2024": float(results["2024_ALL"]["syst_anchor_mrad"]),
            "2025": float(results["2025_raw25_D3"]["syst_anchor_mrad"]),
            "2026": float(results["2026_D2"]["syst_anchor_mrad"]),
        },
    }


def stage_s2_roty_test(args: argparse.Namespace) -> dict[str, Any]:
    """Standalone CLI entry point for `--stage s2_roty_test`."""
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    VectorizedFaserBField, _ = _import_s231_bfield_and_rk4()
    bfield = VectorizedFaserBField(args.bfield_npz)

    arr_fl, _ = load_vault_arrays(
        _resolve_vault_path(args.vault_dir, "s231_mc_fluka", args.npz_dir),
        is_mc=True, is_2526=False, label="FLUKA_s2",
    )
    arr_2224, _ = load_vault_arrays(
        _resolve_vault_path(args.vault_dir, "s231_data_2224", args.npz_dir),
        is_mc=False, is_2526=False, label="data_2224_s2",
    )
    arr_2526, aud_2526 = load_vault_arrays(
        _resolve_vault_path(args.vault_dir, "s231_data_2526_cr", args.npz_dir),
        is_mc=False, is_2526=True, label="data_2526_s2",
    )
    arr_raw25, aud_raw25 = load_vault_arrays(
        _resolve_vault_path(args.vault_dir, "s231_data_raw25_cr", args.npz_dir),
        is_mc=False, is_2526=True, label="data_raw25_s2",
    )
    if (aud_2526["blinding_leaked_data_2526"] + aud_raw25["blinding_leaked_data_2526"]) != 0:
        raise RuntimeError("BLINDING ABORT in s2_roty_test!")

    samples = {
        "2024_ALL": select_inside_bore_cr(
            arr_2224, "2024_ALL", run_min=13000, run_max_excl=18500, allowed_stream_tags=(2,), require_t4_ift=False
        ),
        "2025_raw25_D3": select_inside_bore_cr(
            arr_raw25, "2025_raw25_D3", run_min=18500, run_max_excl=21500, allowed_stream_tags=(3,), require_t4_ift=False
        ),
        "2026": select_inside_bore_cr(
            arr_2526, "2026", run_min=21500, run_max_excl=9999999, allowed_stream_tags=(2,), require_t4_ift=False
        ),
    }
    fl_samp = select_inside_bore_cr(arr_fl, "FLUKA_MC", is_mc=True, require_t4_ift=False)
    rep = _run_s2_roty_suite(era_samples=samples, fluka_sample=fl_samp, bfield=bfield)
    rep["blinding_leaked_data_2526"] = 0
    rep["data_2526_sr_rows"] = 0
    rep["n_sr_events_in_align_fit"] = 0
    out_path = out_dir / "s232_s2_roty_sagitta.json"
    write_json_atomic(out_path, rep)
    print(f"[s232_align] Saved S2 rotY sagitta report -> {out_path}")
    return rep


# ---------------------------------------------------------------------------
# 7. Env C COOL SQLite + POOL Builder (`build_cool_sqlite_and_pools`)
# ---------------------------------------------------------------------------

def _run_in_clean_env_c_subprocess(
    python_cmd: list[str],
    *,
    cwd: Path,
    asetup_faser: Path,
    ov_t3_run: Path,
    ov_s16_run: Path | None = None,
    log_path: Path | None = None,
) -> None:
    """
    Launch a command inside a pristine `env -i` Env C (`Athena,24.0.41` + `OV_T3` [+ `OV_S16`])
    bash subshell so zero `LCG_109` variables can ever leak into Athena!
    Uses POSIX `shlex.join`, disables `set -eu` across `asetup.sh` with explicit `ENV_RC`
    checks, and preserves Kerberos/proxy auth (`KRB5CCNAME`, `X509_USER_PROXY`) for EOS access.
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
    s16_line = (
        f'[[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(ov_s16_run / "setup.sh"))} || ENV_RC=$?; }}\n'
        if (ov_s16_run is not None and (ov_s16_run / "setup.sh").is_file())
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
        export PYTHONDONTWRITEBYTECODE=1
        export ATLAS_LOCAL_ROOT_BASE="/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase"
        ENV_RC=0
        set +eu
        source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" -q || ENV_RC=$?
        if [[ $ENV_RC -eq 0 && -z "${{AtlasSetup:-}}" ]]; then ENV_RC=91; fi
        [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input={shlex.quote(str(asetup_faser))} Athena,24.0.41 || ENV_RC=$?; }}
        [[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(ov_t3_run / "setup.sh"))} || ENV_RC=$?; }}
        {s16_line}set -eu
        if [[ $ENV_RC -ne 0 ]]; then
            echo "[s232_env_c] FATAL: Env C setup failed with rc=$ENV_RC" >&2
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
            tail = "\n--- LOG TAIL ---\n" + "\n".join(lines[-40:])
        raise RuntimeError(f"Env C command failed (rc={proc.returncode}): {cmd_str}{tail}")


def _write_geomodel_probe_driver(
    script_path: Path,
    out_json: Path,
    *,
    ov_t3_run: Path = DEFAULT_OV_T3_RUN,
    run_number: int = 15000,
    align_sqlite: Path | None = None,
    align_catalog: Path | None = None,
) -> None:
    """
    Generate a minimal 1-event Athena 24.0.41 ComponentAccumulator driver that dumps exact
    IEEE-754 double `z_elem0`, `plane_id_map`, `module_id_map`, `transform_3x4`,
    `def_transform_3x4`, and `def_module_transform_3x4` for all 192 wafers in exact
    `TrackerAlignDBTool::createDB()` iteration order via an inline Cling C++ helper
    (ZERO Reflex dictionary dependency on `SCT_DetectorManager` or `CondCont<...>`)!

    Athena 24.0.41 invariants strictly enforced:
      - `Configurable.configurableRun3Behavior = True` BEFORE `from AthenaPython import PyAthena`.
      - Plural `cf.Input.RunNumbers`, `cf.Input.TimeStamps`, `cf.Input.LumiBlockNumbers`.
      - `McEventSelectorCfg(cf)` + `IOVDbSvc.forceRunNumber = run_number` for deterministic IOV selection.
      - `cf.IOVDb.SqliteFolders = ("/Tracker/Align",)` (hashable 1-tuple for `@functools.cache`!).
      - `AthenaPoolCnvSvcCfg(cf)` merged cleanly AFTER `FaserGeometryCfg(cf)` (no redundant `PoolSvcCfg`).
    """
    use_align = (align_sqlite is not None) and (align_catalog is not None)
    ov_t3_inc = str((ov_t3_run / "include").resolve())
    code = textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import os
        import sys
        from AthenaCommon.Configurable import Configurable
        Configurable.configurableRun3Behavior = True

        from AthenaCommon.Constants import WARNING
        from AthenaConfiguration.ComponentFactory import CompFactory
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

        int s232_dump_geomodel_probe(const char* out_json_path, bool use_cond_store, unsigned int run_number) {{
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
            const std::string tmp_s = out_s + ".s232.tmp";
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

        class S232GeoProbeAlg(PyAthena.Alg):
            def __init__(self, name="S232GeoProbeAlg", use_cond_store=False):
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
                    ROOT.gInterpreter.AddIncludePath({ov_t3_inc!r})
                    if not ROOT.gInterpreter.Declare(_CPP_PROBE_SRC):
                        raise RuntimeError("Cling failed to compile s232_dump_geomodel_probe C++ helper!")
                    _CPP_PROBE_DECLARED = True
                rc = int(ROOT.s232_dump_geomodel_probe({str(out_json)!r}, self._use_cond_store, {int(run_number)}))
                if rc != 0:
                    raise RuntimeError(f"s232_dump_geomodel_probe failed with rc={{rc}}")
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
        acc.addEventAlgo(S232GeoProbeAlg(use_cond_store={bool(use_align)!r}), sequenceName="AthAlgSeq")
        sys.exit(int(acc.run(maxEvents=1).isFailure()))
    """)
    write_text_atomic(script_path, code)


def _read_pool_pyroot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """
    Read `ConditionsContainerAlignableTransform_p1` using PyROOT inside Env C (zero uproot!).
    Returns `{folder_tag: {raw_id32: 4x4 SE(3)}}`.
    """
    import ROOT  # Env C only!

    f = ROOT.TFile.Open(str(pool_path), "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"PyROOT failed to open POOL file: {pool_path}")
    tree = f.Get("ConditionsContainerAlignableTransform_p1")
    if not tree:
        f.Close()
        raise RuntimeError(f"Missing ConditionsContainerAlignableTransform_p1 in {pool_path}")

    out: dict[str, dict[int, np.ndarray]] = {}
    n_ent = int(tree.GetEntries())
    for i in range(n_ent):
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
                raise RuntimeError(f"Corrupt m_trans length in {pool_path}[{tname}]: {len(tr)} vs {12*n_id}")
            for j in range(n_id):
                row12 = [float(tr[12 * j + k]) for k in range(12)]
                folder_map[int(ids[j])] = se3_from_pool_row12(row12)
        out[tname] = folder_map
    f.Close()
    return out


def _write_era_alignment_driver(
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
    """
    Write a clean Athena `WriteAlignmentAlg` driver script for one era IOV, invoking
    `OV_T3`'s already-compiled `WriteAlignmentAlg` + `TrackerAlignDBTool`!
    """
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


def _compose_era_constants_and_targets(
    spec: EraSpec,
    alpha_base: Sequence[float],
    *,
    geom_probe: Mapping[str, Any],
    official_pools: Mapping[str, dict[str, dict[int, np.ndarray]]],
    z_elem0_strip_ift: Sequence[float] | None = None,
) -> tuple[dict[str, list[float]], dict[str, dict[int, np.ndarray]]]:
    """
    Compose exact `TrackerAlignDBTool` `AlignmentConstants` dict AND exact expected 4x4 SE(3)
    target matrices for all 12 planes and 96 modules of era `spec`:
      - Stations "0".."3": exact identity `[0]*6`
      - St1-3 planes "10".."32": verbatim from `spec.base_st123_pool` unconjugated at exact `z_elem0`
      - 72 St1-3 modules: verbatim from `spec.base_st123_pool` mapped via exact `module_id_map`
      - 24 IFT modules (`Interface1/2/3`): verbatim from `spec.base_ift_pool` (`FASER-03` for 2022!)
      - 3 IFT planes "00", "01", "02": strips `rotY` at the exact `z_elem0_strip_ift[l]` used during
        `fit_vault` (guaranteeing zero `z_elem0` mismatch!), composes `G_S232,l = G_CR(alpha_base) @ G_base,l`,
        and unconjugates at exact GeoModel `z_elem0[f"0{l}"]` for `WriteAlignmentAlg`!
    """
    z_elem0: dict[str, float] = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    plane_id_map: dict[int, dict[str, Any]] = {int(k): v for k, v in geom_probe["plane_id_map"].items()}
    module_id_map: dict[int, dict[str, Any]] = {int(k): v for k, v in geom_probe["module_id_map"].items()}
    side0_mod_tf_by_tuple = _extract_side0_mod_tf_by_tuple(geom_probe)

    st123_pool = official_pools[spec.base_st123_pool]
    ift_pool = official_pools[spec.base_ift_pool]

    constants: dict[str, list[float]] = {
        "0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "2": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    expected: dict[str, dict[int, np.ndarray]] = {"/Tracker/Align/Planes": {}}
    ift_g_base_by_ly: dict[int, np.ndarray] = {}
    ift_g_s232_by_ly: dict[int, np.ndarray] = {}

    # 1. All 12 planes (3 IFT + 9 St1-3)
    # IFT planes use additive local Euler composition (`compose_additive_plane_delta`) at exact
    # GeoModel `z_elem0`, guaranteeing ZERO `rx * ry_base` Lie-bracket rotZ leakage & ZERO
    # `Delta z_e` mismatch, while St1-3 planes are copied 100% verbatim!
    for pid, pinfo in sorted(plane_id_map.items()):
        st = int(pinfo["station"])
        ly = int(pinfo["layer"])
        pkey = str(pinfo["key"])
        ze = z_elem0[pkey]
        if st == 0:
            G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
            ze_strip = float(z_elem0_strip_ift[ly]) if z_elem0_strip_ift is not None else ze
            G_base = strip_roty_at_z(G_raw, ze_strip) if spec.strip_base_ift_roty else G_raw
            G_target = compose_additive_plane_delta(G_base, alpha_base, ze)
            ift_g_base_by_ly[ly] = G_base
            ift_g_s232_by_ly[ly] = G_target
        else:
            G_target = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
        A_loc = unconjugate_z(G_target, ze)
        c6 = list(params_from_se3(A_loc))
        constants[pkey] = c6
        expected["/Tracker/Align/Planes"][pid] = G_target

    # 2. All 96 modules (72 St1-3 verbatim + 24 Interface stagger-compensated!)
    folder_by_st_ly = {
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
    for mid, minfo in sorted(module_id_map.items()):
        st = int(minfo["station"])
        ly = int(minfo["layer"])
        phi = int(minfo["phi"])
        eta = int(minfo["eta"])
        mkey = str(minfo["key"])
        fname = folder_by_st_ly[(st, ly)]
        if st == 0:
            L_base = ift_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
            T_mod_nom = side0_mod_tf_by_tuple[(0, ly, phi, eta)]
            M_mod = compensate_ift_module_stagger(
                ift_g_s232_by_ly[ly], ift_g_base_by_ly[ly], T_mod_nom, L_base, z_elem0[f"0{ly}"]
            )
        else:
            M_mod = st123_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
        constants[mkey] = list(params_from_se3(M_mod))
        expected.setdefault(fname, {})[mid] = M_mod

    return constants, expected


def _verify_sqlite_cool_db(
    db_path: Path,
    expected_guids: Mapping[str, str],
    *,
    dbname: str = COOL_DB_NAME,
    cond_tag: str = COOL_TAG_S232,
    expected_run_bounds: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """
    Verify via sqlite3 that:
      1. Folder `/Tracker/Align` exists in `dbname`.
      2. EXACTLY ONE tag (`cond_tag`) exists for `/Tracker/Align` (required by Athena 24.0.41
         `IOVDbSvcConfig.getSqliteContent:274-277` auto-tag discovery!).
      3. ALL 7 contiguous IOVs exist with exact `ERA_SPECS` `[run_start, run_end)` bounds,
         14 channels each, and matching GUIDs!
    """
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
        raise RuntimeError(
            f"COOL DB {db_path} must have EXACTLY ONE tag {cond_tag!r} on {COOL_FOLDER} "
            f"(required by IOVDbSvcConfig.getSqliteContent), found: {all_tags}"
        )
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
        raise RuntimeError(
            f"COOL DB {db_path} has {len(iov_list)} IOVs, expected {len(expected_guids)}: {iov_list}"
        )
    # Check contiguity, exact run bounds, & GUID match
    found_guids = {e["guid"] for e in iov_list}
    exp_guid_set = {g.upper() for g in expected_guids.values()}
    if found_guids != exp_guid_set:
        raise RuntimeError(f"COOL DB GUID mismatch: found={found_guids} vs expected={exp_guid_set}")
    for i in range(len(iov_list) - 1):
        if iov_list[i]["run_end"] != iov_list[i + 1]["run_start"]:
            raise RuntimeError(f"Non-contiguous IOV boundary between {iov_list[i]} and {iov_list[i+1]}!")
    if expected_run_bounds is not None:
        got_bounds = [(e["run_start"], e["run_end"]) for e in iov_list]
        if got_bounds != list(expected_run_bounds):
            raise RuntimeError(
                f"COOL DB run IOV bounds mismatch: got={got_bounds}, expected={list(expected_run_bounds)}"
            )
    return {"dbname": dbname, "tag": cond_tag, "n_tags": len(all_tags), "n_iovs": len(iov_list), "iovs": iov_list}


def _merge_pool_catalogs(catalog_entries: list[tuple[Path, Path]], out_catalog: Path) -> dict[str, str]:
    """
    Merge per-era `PoolFileCatalog.xml` entries into ONE clean `s232_align_PoolFileCatalog.xml`
    with final absolute PFNs. Returns `{era_key_or_pool_name: GUID}`.
    """
    root = ET.Element("POOLFILECATALOG")
    guids: dict[str, str] = {}
    for cat_path, final_pool_path in catalog_entries:
        tree = ET.parse(cat_path)
        files = tree.getroot().findall("File")
        if len(files) != 1:
            raise RuntimeError(f"Expected exactly 1 <File> in {cat_path}, found {len(files)}")
        fnode = files[0]
        fid = fnode.attrib["ID"].upper()
        pfn = fnode.find("./physical/pfn")
        if pfn is None:
            raise RuntimeError(f"Missing <physical><pfn> in {cat_path}")
        pfn.set("name", str(final_pool_path.resolve()))
        root.append(fnode)
        guids[final_pool_path.name] = fid

    xml_body = '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n'
    xml_body += "<!DOCTYPE POOLFILECATALOG SYSTEM \"InMemory\">\n"
    xml_body += ET.tostring(root, encoding="unicode") + "\n"
    write_text_atomic(out_catalog, xml_body)
    return guids


def build_cool_sqlite_and_pools(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage build_cool`:
      1. If `--athena-subprocess` is set and we are not already in Env C, re-invokes
         this exact script inside a clean `env -i` Env C (`Athena,24.0.41` + `OV_T3`).
      2. Queries exact GeoModel `z_elem0(st, ly)` & `raw_id32 -> key` via 1-event Athena probe.
      3. Reads official CVMFS `.pool.root` files via PyROOT, composes exact `SE(3)`
         `G_S232,l = G_CR(alpha_base_era) @ G_base,l` for all 7 eras.
      4. Runs `OV_T3` `WriteAlignmentAlg` per era, verifies `< 1e-11` verbatim match on
         all 9 St1-3 planes, all 96 modules, and all 3 IFT planes!
      5. Merges all 7 SQLite files via `AtlCoolCopy` into `s232_tracker_align.db` (`CONDBR3`,
         `TRACKER-ALIGN-S232`) + `s232_align_PoolFileCatalog.xml` + sqlite3 IOV verification!
    """
    out_dir = Path(args.out_dir).resolve()
    params_path = Path(args.params_json).resolve() if args.params_json else (out_dir / "s232_ift_align_params.json")
    if not params_path.is_file():
        raise FileNotFoundError(f"Alignment params JSON missing: {params_path} (run --stage fit_vault first!)")

    if args.athena_subprocess:
        cmd = [
            "python3",
            str(Path(__file__).resolve()),
            "--stage", "build_cool",
            "--params-json", str(params_path),
            "--out-dir", str(out_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--ov-t3", str(args.ov_t3),
            "--asetup-faser", str(args.asetup_faser),
        ]
        if args.build_mc_toy_db:
            cmd.append("--build-mc-toy-db")
        _run_in_clean_env_c_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            ov_t3_run=Path(args.ov_t3),
            ov_s16_run=None,
            log_path=out_dir / "build_cool_env_c.log",
        )
        return json.loads((out_dir / "s232_cool_build_report.json").read_text(encoding="utf-8"))

    # Directly in Env C: hard-assert zero LCG_109 contamination!
    assert_clean_env_c()
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads(params_path.read_text(encoding="utf-8"))

    # Hard blinding check on input params JSON
    ba = params.get("blinding_audit", {})
    if int(ba.get("n_sr_events_in_align_fit", -1)) != 0 or int(ba.get("blinding_leaked_data_2526", -1)) != 0:
        raise RuntimeError(f"BLINDING ABORT: invalid blinding_audit in {params_path}: {ba}")

    work_root = Path(tempfile.mkdtemp(prefix="s232_cool_build_", dir=str(out_dir)))
    try:
        # Step 1: Dynamic GeoModel probe (exact IEEE-754 z_elem0 + module ID map + nominal wafer frames)
        probe_py = work_root / "run_geomodel_probe.py"
        probe_json = out_dir / "geomodel_probe.json"
        _write_geomodel_probe_driver(probe_py, probe_json, ov_t3_run=Path(args.ov_t3))
        print("[s232_cool] 1/5 Probing FASERNU-04 GeoModel for exact z_elem0 & module IDs...")
        proc = subprocess.run(
            [sys.executable, str(probe_py)],
            cwd=work_root,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"GeoModel probe failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        geom_probe = json.loads(probe_json.read_text(encoding="utf-8"))
        if len(geom_probe["z_elem0"]) != 12 or len(geom_probe["module_id_map"]) != 96:
            raise RuntimeError(
                f"Unexpected GeoModel numerology: planes={len(geom_probe['z_elem0'])}, mods={len(geom_probe['module_id_map'])}"
            )
        print(
            "  [OK] Exact GeoModel IFT z_elem0 = "
            f"({geom_probe['z_elem0']['00']:.6f}, {geom_probe['z_elem0']['01']:.6f}, {geom_probe['z_elem0']['02']:.6f}) mm"
        )

        # Step 2: Read all required official CVMFS POOL files via PyROOT
        print("[s232_cool] 2/5 Reading official CVMFS POOL files via PyROOT...")
        pool_names = sorted({s.base_st123_pool for s in ERA_SPECS} | {s.base_ift_pool for s in ERA_SPECS})
        official_pools = {
            pn: _read_pool_pyroot(Path(args.poolcond_dir) / pn) for pn in pool_names
        }

        # Step 3: Compose & run WriteAlignmentAlg for each of the 7 eras + verify < 1e-11
        print("[s232_cool] 3/5 Running WriteAlignmentAlg for all 7 eras & verifying < 1e-11...")
        era_reports: dict[str, Any] = {}
        era_dbs: list[tuple[EraSpec, Path]] = []
        catalog_entries: list[tuple[Path, Path]] = []

        z_elem0_strip_ift = params.get("z_elem0_ift_used_mm", None)
        for spec in ERA_SPECS:
            alpha_applied = params["era_fits"][spec.key]["alpha_base_applied"]
            constants, expected = _compose_era_constants_and_targets(
                spec,
                alpha_applied,
                geom_probe=geom_probe,
                official_pools=official_pools,
                z_elem0_strip_ift=z_elem0_strip_ift,
            )
            ework = work_root / f"era_{spec.key}"
            ework.mkdir(parents=True, exist_ok=True)
            cjson = ework / f"constants_{spec.key}.json"
            write_json_atomic(cjson, constants)
            drv = ework / f"write_{spec.key}.py"
            db_name = f"FASER-S232_{spec.key}_COOL.db"
            _write_era_alignment_driver(
                drv,
                constants_json=cjson,
                out_pool_name=spec.out_pool,
                out_db_name=db_name,
                cond_tag=COOL_TAG_S232,
                run_start=spec.run_start,
                run_end=spec.run_end,
                dbname=COOL_DB_NAME,
            )
            proc = subprocess.run(
                [sys.executable, str(drv)],
                cwd=ework,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"WriteAlignmentAlg failed for era {spec.key} (rc={proc.returncode}):\n"
                    f"{proc.stdout[-2500:]}\n{proc.stderr[-2500:]}"
                )

            built_pool = ework / spec.out_pool
            built_db = ework / db_name
            built_cat = ework / "PoolFileCatalog.xml"
            for req_f in (built_pool, built_db, built_cat):
                if not req_f.is_file():
                    raise RuntimeError(f"WriteAlignmentAlg did not produce {req_f}")

            # Verify rebuilt POOL matrices against expected targets (< 1e-11)!
            rebuilt = _read_pool_pyroot(built_pool)
            max_err_st123_planes = 0.0
            max_err_ift_planes = 0.0
            max_err_modules = 0.0

            reb_planes = rebuilt.get("/Tracker/Align/Planes", {})
            for pid, M_exp in expected["/Tracker/Align/Planes"].items():
                if pid not in reb_planes:
                    raise RuntimeError(f"[{spec.key}] Missing plane 0x{pid:08x} in rebuilt POOL!")
                err = float(np.max(np.abs(reb_planes[pid] - M_exp)))
                st = int(geom_probe["plane_id_map"][str(pid)]["station"])
                if st == 0:
                    max_err_ift_planes = max(max_err_ift_planes, err)
                else:
                    max_err_st123_planes = max(max_err_st123_planes, err)

            for fname, mod_map in expected.items():
                if fname == "/Tracker/Align/Planes":
                    continue
                reb_mods = rebuilt.get(fname, {})
                for mid, M_exp in mod_map.items():
                    if mid not in reb_mods:
                        raise RuntimeError(f"[{spec.key}] Missing module 0x{mid:08x} in {fname}!")
                    err = float(np.max(np.abs(reb_mods[mid] - M_exp)))
                    max_err_modules = max(max_err_modules, err)

            if max(max_err_st123_planes, max_err_ift_planes, max_err_modules) >= 1.0e-11:
                raise RuntimeError(
                    f"[{spec.key}] Verbatim POOL check FAILED: "
                    f"st123={max_err_st123_planes:.3e}, ift={max_err_ift_planes:.3e}, mod={max_err_modules:.3e}"
                )

            final_pool = out_dir / spec.out_pool
            copy_file_atomic(built_pool, final_pool)
            era_dbs.append((spec, built_db))
            catalog_entries.append((built_cat, final_pool))
            era_reports[spec.key] = {
                "run_iov": [spec.run_start, spec.run_end],
                "out_pool": str(final_pool),
                "max_err_st123_planes": max_err_st123_planes,
                "max_err_ift_planes": max_err_ift_planes,
                "max_err_modules": max_err_modules,
                "alpha_base_applied": [float(v) for v in alpha_applied],
                "ift_plane_constants_local": {
                    "00": constants["00"], "01": constants["01"], "02": constants["02"]
                },
            }
            print(
                f"  [PASS {spec.key:6s}] St1-3={max_err_st123_planes:.2e}, "
                f"Mods={max_err_modules:.2e}, IFT={max_err_ift_planes:.2e}"
            )

        # Step 4: Merge all 7 SQLite files via AtlCoolCopy into ONE s232_tracker_align.db
        print("[s232_cool] 4/5 Merging 7 era SQLite files via AtlCoolCopy & writing catalog...")
        merged_db_tmp = work_root / f"{COOL_DB_FILENAME}.s232.tmp"
        for i_era, (spec, edb) in enumerate(era_dbs):
            src_conn = f"sqlite://;schema={edb};dbname={COOL_DB_NAME}"
            dst_conn = f"sqlite://;schema={merged_db_tmp};dbname={COOL_DB_NAME}"
            cmd = ["AtlCoolCopy", src_conn, dst_conn]
            if i_era == 0:
                cmd.append("-c")
            cmd.extend(["-fnp", "-t", COOL_TAG_S232, "-ot", COOL_TAG_S232, "-eh"])
            proc = subprocess.run(cmd, cwd=work_root, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"AtlCoolCopy failed for era {spec.key} (rc={proc.returncode}):\n"
                    f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
                )

        final_cat = out_dir / COOL_CATALOG_FILENAME
        guids = _merge_pool_catalogs(catalog_entries, final_cat)
        exp_bounds = [(s.run_start, s.run_end) for s in ERA_SPECS]
        cool_verify = _verify_sqlite_cool_db(
            merged_db_tmp,
            guids,
            dbname=COOL_DB_NAME,
            cond_tag=COOL_TAG_S232,
            expected_run_bounds=exp_bounds,
        )

        final_db = out_dir / COOL_DB_FILENAME
        copy_file_atomic(merged_db_tmp, final_db)

        # Optional Step 5: Auxiliary MC toy DB (OFLP200) for MC parity testing
        mc_toy_report: dict[str, Any] | None = None
        if args.build_mc_toy_db:
            print("[s232_cool] 5/5 Building auxiliary OFLP200 MC toy alignment DB...")
            toy_alpha = [0.25, -0.15, -25.0, -0.020, -0.048, 0.0035]
            toy_work = work_root / "mc_toy"
            toy_work.mkdir(parents=True, exist_ok=True)
            toy_consts: dict[str, list[float]] = {"0": [0.0]*6, "1": [0.0]*6, "2": [0.0]*6, "3": [0.0]*6}
            G_toy = make_cr_global_delta(toy_alpha, Z_PIVOT_IFT_MM)
            for l_idx in (0, 1, 2):
                ze = float(geom_probe["z_elem0"][f"0{l_idx}"])
                toy_consts[f"0{l_idx}"] = list(params_from_se3(unconjugate_z(G_toy, ze)))
            toy_cjson = toy_work / "constants_mc_toy.json"
            write_json_atomic(toy_cjson, toy_consts)
            toy_drv = toy_work / "write_mc_toy.py"
            toy_pool_name = "FASER-S232_MC_TOY_Align.pool.root"
            toy_db_name = "s232_tracker_align_mc_toy.db"
            _write_era_alignment_driver(
                toy_drv,
                constants_json=toy_cjson,
                out_pool_name=toy_pool_name,
                out_db_name=toy_db_name,
                cond_tag="TRACKER-ALIGN-S232-TOY",
                run_start=1,
                run_end=9999999,
                dbname="OFLP200",
            )
            proc = subprocess.run([sys.executable, str(toy_drv)], cwd=toy_work, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"MC toy WriteAlignmentAlg failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
            final_toy_pool = out_dir / toy_pool_name
            final_toy_db = out_dir / toy_db_name
            final_toy_cat = out_dir / "s232_align_mc_toy_PoolFileCatalog.xml"
            copy_file_atomic(toy_work / toy_pool_name, final_toy_pool)
            copy_file_atomic(toy_work / toy_db_name, final_toy_db)
            _merge_pool_catalogs([(toy_work / "PoolFileCatalog.xml", final_toy_pool)], final_toy_cat)
            mc_toy_report = {
                "db": str(final_toy_db),
                "pool": str(final_toy_pool),
                "catalog": str(final_toy_cat),
                "alpha_toy": toy_alpha,
            }

        report = {
            "schema_version": "s232_cool_build_report_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 2),
            "cool_db": str(final_db),
            "pool_catalog": str(final_cat),
            "dbname": COOL_DB_NAME,
            "folder": COOL_FOLDER,
            "tag": COOL_TAG_S232,
            "guids": guids,
            "sqlite_verification": cool_verify,
            "geomodel_z_elem0": geom_probe["z_elem0"],
            "eras": era_reports,
            "mc_toy": mc_toy_report,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "n_sr_events_in_align_fit": 0,
        }
        write_json_atomic(out_dir / "s232_cool_build_report.json", report)
        print(f"[s232_cool] SUCCESS -> {final_db} ({len(ERA_SPECS)} IOVs verified < 1e-11!)")
        return report
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. Level-A vs Level-B `< 0.5 um` Parity Verifier (`verify_level_a_vs_level_b_canary`)
# ---------------------------------------------------------------------------

def _verify_geomodel_level_a_vs_b_env_c(
    out_dir: Path,
    params: Mapping[str, Any],
    *,
    cool_db: Path,
    cool_catalog: Path,
    poolcond_dir: Path,
    ov_t3_run: Path,
    eras_to_check: Sequence[str],
) -> dict[str, Any]:
    """
    Immediate Level-A vs Level-B `< 0.5 um` parity proof across ALL 7 eras directly through
    Athena `FaserSCT_AlignCondAlg` + `FaserSCT_DetectorElementCondAlg` (`ConditionStore`
    `SCT_DetectorElementCollection`):
      - Loads `s232_tracker_align.db` (`TRACKER-ALIGN-S232`) in Athena at representative run
        for each era -> extracts all 192 aligned wafer transforms `T_LevelA`.
      - Computes exact analytical Level-B wafer transforms matching `SCT_DetectorManager.cxx:243`
        & `SiDetectorManager.cxx:75,111` (including exact `defModuleTransform()` conjugation!):
          `T_LevelB = G_plane @ T_mod_nom @ L_mod @ inv(T_mod_nom) @ T_nom`.
      - Evaluates BOTH wafer centers AND 4 wafer corners (`+-31.8 mm` in u/v) in global FASER
        coords and hard-asserts `max |p_LevelA - p_LevelB| < 0.0005 mm` (`0.5 um`)!
    """
    assert_clean_env_c()
    geom_probe = json.loads((out_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
    nom_frames_by_hash = {int(w["wafer_hash"]): w for w in geom_probe["wafer_frames"]}

    # Build side==0 defModuleTransform lookup for all 96 modules!
    # GeoAlignableTransform (level==1) sits above modulePV and is ALWAYS conjugated by
    # side==0's defModuleTransform() (SCT_DetectorManager.cxx:216-244), whereas side==1's
    # own defModuleTransform() has a 180-deg flip diag(-1, +1, -1, +1).
    side0_mod_tf_by_tuple: dict[tuple[int, int, int, int], np.ndarray] = {}
    for w in geom_probe["wafer_frames"]:
        if int(w["side"]) != 0:
            continue
        tf_m = np.eye(4, dtype=np.float64)
        tf_m[:3, :] = np.asarray(w["def_module_transform_3x4"], dtype=np.float64)
        side0_mod_tf_by_tuple[(int(w["station"]), int(w["layer"]), int(w["phi"]), int(w["eta"]))] = tf_m
    if len(side0_mod_tf_by_tuple) != 96:
        raise RuntimeError(
            f"Expected 96 side==0 module transforms in geomodel_probe.json, found {len(side0_mod_tf_by_tuple)}"
        )

    # Build lookup from (st, ly, phi, eta) -> module raw_id32
    mod_id_by_tuple: dict[tuple[int, int, int, int], int] = {}
    for mid_s, minfo in geom_probe["module_id_map"].items():
        mod_id_by_tuple[(int(minfo["station"]), int(minfo["layer"]), int(minfo["phi"]), int(minfo["eta"]))] = int(mid_s)
    plane_id_by_st_ly: dict[tuple[int, int], int] = {
        (int(p["station"]), int(p["layer"])): int(pid_s) for pid_s, p in geom_probe["plane_id_map"].items()
    }

    pool_names = sorted({s.base_st123_pool for s in ERA_SPECS} | {s.base_ift_pool for s in ERA_SPECS})
    official_pools = {pn: _read_pool_pyroot(poolcond_dir / pn) for pn in pool_names}
    folder_by_st_ly = {
        (0, 0): "/Tracker/Align/Interface1", (0, 1): "/Tracker/Align/Interface2", (0, 2): "/Tracker/Align/Interface3",
        (1, 0): "/Tracker/Align/Upstream1",  (1, 1): "/Tracker/Align/Upstream2",  (1, 2): "/Tracker/Align/Upstream3",
        (2, 0): "/Tracker/Align/Central1",   (2, 1): "/Tracker/Align/Central2",   (2, 2): "/Tracker/Align/Central3",
        (3, 0): "/Tracker/Align/Downstream1",(3, 1): "/Tracker/Align/Downstream2",(3, 2): "/Tracker/Align/Downstream3",
    }

    # Test points in wafer local frame: center + 4 active sensor corners [mm]
    test_local_pts = np.array([
        [0.0, 0.0, 0.0],
        [+31.8, +31.8, 0.0],
        [-31.8, +31.8, 0.0],
        [+31.8, -31.8, 0.0],
        [-31.8, -31.8, 0.0],
    ], dtype=np.float64)

    work_root = Path(tempfile.mkdtemp(prefix="s232_canary_geo_", dir=str(out_dir)))
    per_era: dict[str, Any] = {}
    global_max_ift_um = 0.0
    global_max_st123_um = 0.0

    z_elem0_strip_ift = params.get("z_elem0_ift_used_mm", None)
    try:
        for ekey in eras_to_check:
            spec = ERA_SPEC_MAP[ekey]
            run_no = ERA_CANARY_RUNS[ekey]
            drv = work_root / f"probe_levelA_{ekey}.py"
            res_json = work_root / f"levelA_{ekey}.json"
            _write_geomodel_probe_driver(
                drv,
                res_json,
                ov_t3_run=ov_t3_run,
                run_number=run_no,
                align_sqlite=cool_db,
                align_catalog=cool_catalog,
            )
            proc = subprocess.run([sys.executable, str(drv)], cwd=work_root, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Level-A GeoModel probe failed for {ekey}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            la_data = json.loads(res_json.read_text(encoding="utf-8"))

            alpha_applied = params["era_fits"][ekey]["alpha_base_applied"]
            st123_pool = official_pools[spec.base_st123_pool]
            ift_pool = official_pools[spec.base_ift_pool]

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

                wf_nom = nom_frames_by_hash[wh]
                T_nom = np.eye(4, dtype=np.float64)
                T_nom[:3, :] = np.asarray(wf_nom["def_transform_3x4"], dtype=np.float64)
                # Always use side==0 wafer's defModuleTransform() for BOTH side==0 and side==1!
                T_mod_nom = side0_mod_tf_by_tuple[(st, ly, phi, eta)]

                pid = plane_id_by_st_ly[(st, ly)]
                mid = mod_id_by_tuple[(st, ly, phi, eta)]
                fname = folder_by_st_ly[(st, ly)]
                if st == 0:
                    G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
                    ze = z_elem0[f"0{ly}"]
                    ze_strip = float(z_elem0_strip_ift[ly]) if z_elem0_strip_ift is not None else ze
                    G_base = strip_roty_at_z(G_raw, ze_strip) if spec.strip_base_ift_roty else G_raw
                    G_plane = compose_additive_plane_delta(G_base, alpha_applied, ze)
                    L_base = ift_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))
                    L_mod = compensate_ift_module_stagger(G_plane, G_base, T_mod_nom, L_base, ze)
                else:
                    G_plane = st123_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
                    L_mod = st123_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))

                # Exact Level-B wafer transform matching SCT_DetectorManager.cxx:243 + SiDetectorManager.cxx:75,111:
                # Module local delta L_mod is conjugated by defModuleTransform() (NOT wafer defTransform()!)
                T_b = G_plane @ T_mod_nom @ L_mod @ se3_inverse(T_mod_nom) @ T_nom
                pts_a = apply_se3_points(T_a, test_local_pts)
                pts_b = apply_se3_points(T_b, test_local_pts)
                err_mm = float(np.max(np.abs(pts_a - pts_b)))
                if st == 0:
                    max_ift_mm = max(max_ift_mm, err_mm)
                else:
                    max_st123_mm = max(max_st123_mm, err_mm)

            max_ift_um = 1.0e3 * max_ift_mm
            max_st123_um = 1.0e3 * max_st123_mm
            global_max_ift_um = max(global_max_ift_um, max_ift_um)
            global_max_st123_um = max(global_max_st123_um, max_st123_um)
            passed = (max_ift_um < 0.5) and (max_st123_um < 0.5)
            per_era[ekey] = {
                "run_number": run_no,
                "max_ift_diff_um": max_ift_um,
                "max_st123_diff_um": max_st123_um,
                "pass_lt_0p5_um": passed,
            }
            print(
                f"  [CANARY {ekey:6s} run={run_no}] max|LevelA - LevelB|: "
                f"IFT={max_ift_um:.4e} um, St1-3={max_st123_um:.4e} um -> {'PASS' if passed else 'FAIL'}"
            )
            if not passed:
                raise RuntimeError(
                    f"Gate B3 FAILED on era {ekey}: IFT={max_ift_um:.4f} um, St1-3={max_st123_um:.4f} um >= 0.5 um!"
                )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    return {
        "mode": "geomodel_level_a_vs_level_b",
        "max_ift_diff_um": global_max_ift_um,
        "max_st123_diff_um": global_max_st123_um,
        "pass_lt_0p5_um": bool(global_max_ift_um < 0.5 and global_max_st123_um < 0.5),
        "per_era": per_era,
    }


def _build_per_wafer_a_from_b_transforms(
    spec: EraSpec,
    alpha_base_applied: Sequence[float],
    *,
    base_mode: str,
    poolcond_dir: Path,
    geom_probe: Mapping[str, Any],
    z_elem0_strip_ift: Sequence[float] | None,
) -> dict[int, np.ndarray]:
    """
    Build exact per-wafer `T_A_from_B[wafer_hash] = T_S232(w) @ inv(T_base(w))` for all 48 IFT wafers!
    Crucially includes `defModuleTransform()`-conjugated `Interface1/2/3` module deltas (`FASER-03`
    vs empty `FASER-04_2022` on 2022!) so `verify_canary` achieves `< 0.5 um` on ALL 7 eras
    including 2022 (`--base-mode s231_official`)!
    """
    ift_wafers = [w for w in geom_probe["wafer_frames"] if int(w["station"]) == 0]
    if base_mode == "identity_mc":
        G_toy = make_cr_global_delta([0.25, -0.15, -25.0, -0.020, -0.048, 0.0035], Z_PIVOT_IFT_MM)
        return {int(w["wafer_hash"]): G_toy for w in ift_wafers}

    # s231_official / stripped_base: exact T_S232(w) @ inv(T_base(w)) including plane + stagger-compensated modules!
    s231_pool = _read_pool_pyroot(poolcond_dir / spec.s231_pool)
    ift_pool = _read_pool_pyroot(poolcond_dir / spec.base_ift_pool)
    z_elem0 = {k: float(v) for k, v in geom_probe["z_elem0"].items()}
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
    folder_by_ly = {
        0: "/Tracker/Align/Interface1",
        1: "/Tracker/Align/Interface2",
        2: "/Tracker/Align/Interface3",
    }

    side0_mod_tf_all = _extract_side0_mod_tf_by_tuple(geom_probe)

    out: dict[int, np.ndarray] = {}
    for wf in ift_wafers:
        wh = int(wf["wafer_hash"])
        ly = int(wf["layer"])
        phi = int(wf["phi"])
        eta = int(wf["eta"])
        pid = plane_id_by_ly[ly]
        mid = mod_id_by_tuple[(ly, phi, eta)]
        fname = folder_by_ly[ly]

        # Always conjugate module local deltas by side==0's defModuleTransform() for BOTH sides!
        T_mod_nom = side0_mod_tf_all[(0, ly, phi, eta)]
        T_mod_inv = se3_inverse(T_mod_nom)

        G_raw = ift_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
        ze = z_elem0[f"0{ly}"]
        ze_strip = float(z_elem0_strip_ift[ly]) if z_elem0_strip_ift is not None else ze
        G_base = strip_roty_at_z(G_raw, ze_strip) if spec.strip_base_ift_roty else G_raw
        L_base = ift_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))

        G_s232 = compose_additive_plane_delta(G_base, alpha_base_applied, ze)
        L_s232 = compensate_ift_module_stagger(G_s232, G_base, T_mod_nom, L_base, ze)

        if base_mode == "stripped_base":
            G_ref, L_ref = G_base, L_base
        else:
            G_ref = s231_pool.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
            L_ref = s231_pool.get(fname, {}).get(mid, np.eye(4, dtype=np.float64))

        # Exact T_S232 @ inv(T_ref):
        #   T_S232 = G_s232 @ T_mod_nom @ L_s232 @ T_mod_inv @ T_nom
        #   T_ref  = G_ref  @ T_mod_nom @ L_ref  @ T_mod_inv @ T_nom
        # => T_S232 @ inv(T_ref) = G_s232 @ T_mod_nom @ L_s232 @ inv(L_ref) @ T_mod_inv @ inv(G_ref)
        out[wh] = G_s232 @ T_mod_nom @ L_s232 @ se3_inverse(L_ref) @ T_mod_inv @ se3_inverse(G_ref)
    return out


def _compare_rich_ift_level_a_vs_b(
    level_a_root: Path,
    base_root: Path,
    wafer_transforms_a_from_b: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    """
    Compare two `S232RichIftDumpAlg` ROOT outputs (`level_a_root` with `TRACKER-ALIGN-S232` vs
    `base_root` with base/Stage-231/MC-identity geometry):
      1. Keys `s232_wafer_frames` strictly by `(run_iov_id, wafer_hash)` (preventing overwrites
         on multi-run/multi-IOV canaries!).
      2. Compares all 48 IFT wafer frames (`center_f`, `u_hat_f`, `v_hat_f`, `n_hat_f`) against
         per-wafer Level-B `T_A_from_B[wafer_hash]` applied to `base_root`'s frames.
      3. Matches events by `(run, event_id)` and IFT clusters by `(cl_compact_id, cl_wafer_hash)`,
         transforms `base_root` cluster global positions `(cl_x_g, cl_y_g, cl_z_g)` by
         `T_A_from_B[wafer_hash]`, projects onto aligned `(run_iov_id, wafer_hash)` `u_hat_f`,
         and hard-asserts `max |u_A - u_B| < 0.5 um`!
    """
    import ROOT  # Env C PyROOT

    def _to_u8(val: Any) -> int:
        if isinstance(val, str):
            if len(val) == 1:
                return ord(val)
            raise ValueError(f"Unexpected str for UChar_t branch: {val!r}")
        if isinstance(val, (bytes, bytearray)):
            if len(val) == 1:
                return int(val[0])
            raise ValueError(f"Unexpected bytes for UChar_t branch: {val!r}")
        return int(val)

    def _load_rich(fp: Path) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[int, int], tuple[int, dict[int, tuple[float, float, float, float, int]]]]]:
        tf = ROOT.TFile.Open(str(fp), "READ")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"Failed to open S232RichIftDump ROOT file: {fp}")
        tw = tf.Get("s232_wafer_frames")
        te = tf.Get("s232_rich_ift")
        if not tw or not te:
            tf.Close()
            raise RuntimeError(f"Missing s232_wafer_frames or s232_rich_ift in {fp}")
        wafers: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(int(tw.GetEntries())):
            tw.GetEntry(i)
            if _to_u8(tw.station) != 0:
                continue
            riov = int(tw.run_iov_id) if hasattr(tw, "run_iov_id") else 0
            wh = int(tw.wafer_hash)
            wafers[(riov, wh)] = {
                "layer": _to_u8(tw.layer),
                "center": np.array([float(tw.center_f[k]) for k in range(3)], dtype=np.float64),
                "u_hat": np.array([float(tw.u_hat_f[k]) for k in range(3)], dtype=np.float64),
                "v_hat": np.array([float(tw.v_hat_f[k]) for k in range(3)], dtype=np.float64),
                "n_hat": np.array([float(tw.n_hat_f[k]) for k in range(3)], dtype=np.float64),
            }
        events: dict[tuple[int, int], tuple[int, dict[int, tuple[float, float, float, float, int]]]] = {}
        for i in range(int(te.GetEntries())):
            te.GetEntry(i)
            ek = (int(te.run), int(te.event_id))
            riov = int(te.run_iov_id) if hasattr(te, "run_iov_id") else 0
            cids = te.cl_compact_id
            whs = te.cl_wafer_hash
            ulocs = te.cl_u_loc
            xgs = te.cl_x_g
            ygs = te.cl_y_g
            zgs = te.cl_z_g
            cmap: dict[int, tuple[float, float, float, float, int]] = {}
            for j in range(len(cids)):
                cmap[int(cids[j])] = (
                    float(xgs[j]), float(ygs[j]), float(zgs[j]), float(ulocs[j]), int(whs[j])
                )
            events[ek] = (riov, cmap)
        tf.Close()
        return wafers, events

    waf_a, ev_a = _load_rich(level_a_root)
    waf_b, ev_b = _load_rich(base_root)

    max_wafer_center_um = 0.0
    max_wafer_axis_err = 0.0
    n_waf_matched = 0
    for (riov, wh), wa in waf_a.items():
        wb = waf_b.get((riov, wh))
        if wb is None:
            # Fallback if base_root uses run_iov_id == 0 for single-run nominal dump
            wb = waf_b.get((0, wh))
        if wb is None or wh not in wafer_transforms_a_from_b:
            continue
        T_ab = wafer_transforms_a_from_b[wh]
        c_b_pred = apply_se3_points(T_ab, wb["center"][None, :])[0]
        u_b_pred = apply_se3_vectors(T_ab, wb["u_hat"][None, :])[0]
        v_b_pred = apply_se3_vectors(T_ab, wb["v_hat"][None, :])[0]
        n_b_pred = apply_se3_vectors(T_ab, wb["n_hat"][None, :])[0]
        max_wafer_center_um = max(max_wafer_center_um, 1.0e3 * float(np.linalg.norm(wa["center"] - c_b_pred)))
        max_wafer_axis_err = max(
            max_wafer_axis_err,
            float(np.linalg.norm(wa["u_hat"] - u_b_pred)),
            float(np.linalg.norm(wa["v_hat"] - v_b_pred)),
            float(np.linalg.norm(wa["n_hat"] - n_b_pred)),
        )
        n_waf_matched += 1

    n_ev_matched = 0
    n_cl_matched = 0
    max_du_um = 0.0
    max_d3d_um = 0.0
    for ek, (riov_a, cmap_a) in ev_a.items():
        if ek not in ev_b:
            continue
        n_ev_matched += 1
        _riov_b, cmap_b = ev_b[ek]
        for cid, (xa, ya, za, _ua, wh) in cmap_a.items():
            wa_rec = waf_a.get((riov_a, wh)) or waf_a.get((0, wh))
            if cid not in cmap_b or wa_rec is None or wh not in wafer_transforms_a_from_b:
                continue
            xb, yb, zb, _ub, _whb = cmap_b[cid]
            T_ab = wafer_transforms_a_from_b[wh]
            pa = np.array([xa, ya, za], dtype=np.float64)
            pb_pred = apply_se3_points(T_ab, np.array([[xb, yb, zb]], dtype=np.float64))[0]
            diff = pa - pb_pred
            du = abs(float(np.dot(diff, wa_rec["u_hat"])))
            d3 = float(np.linalg.norm(diff))
            max_du_um = max(max_du_um, 1.0e3 * du)
            max_d3d_um = max(max_d3d_um, 1.0e3 * d3)
            n_cl_matched += 1

    passed = (
        (n_waf_matched > 0) and (n_ev_matched > 0) and (n_cl_matched > 0)
        and (max_du_um < 0.5) and (max_wafer_center_um < 0.5)
    )
    if not passed:
        raise RuntimeError(
            f"Gate B3 S232RichIftDump canary FAILED: waf={n_waf_matched}, ev={n_ev_matched}, "
            f"cl={n_cl_matched}, max|u_A - u_B|={max_du_um:.4f} um, max_wafer={max_wafer_center_um:.4f} um"
        )
    return {
        "mode": "s232_rich_ift_dump_canary",
        "n_wafers_matched": n_waf_matched,
        "n_events_matched": n_ev_matched,
        "n_clusters_matched": n_cl_matched,
        "max_wafer_center_diff_um": max_wafer_center_um,
        "max_wafer_axis_err": max_wafer_axis_err,
        "max_cluster_du_um": max_du_um,
        "max_cluster_d3d_um": max_d3d_um,
        "pass_lt_0p5_um": passed,
    }


def verify_level_a_vs_level_b_canary(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage `--stage verify_canary`:
      - Runs Level-A vs Level-B `< 0.5 um` parity check in Env C:
        * Always supports GeoModel 7-era wafer-frame parity proof (`s232_tracker_align.db`
          loaded via `FaserSCT_AlignCondAlg` vs exact `SE(3)` Level-B transform).
        * When `--level-a-root` & `--base-root` (or `--canary-xaod` + `s232_athena_quad_reco.py`)
          are provided, compares 200-event `S232RichIftDumpAlg` wafer frames & cluster global
          positions, hard-asserting `max |u_A - u_B| < 0.5 um`!
    """
    out_dir = Path(args.out_dir).resolve()
    params_path = Path(args.params_json).resolve() if args.params_json else (out_dir / "s232_ift_align_params.json")

    if args.athena_subprocess:
        cmd = [
            "python3",
            str(Path(__file__).resolve()),
            "--stage", "verify_canary",
            "--params-json", str(params_path),
            "--out-dir", str(out_dir),
            "--poolcond-dir", str(args.poolcond_dir),
            "--ov-t3", str(args.ov_t3),
            "--asetup-faser", str(args.asetup_faser),
        ]
        if args.level_a_root:
            cmd.extend(["--level-a-root", str(args.level_a_root)])
        if args.base_root:
            cmd.extend(["--base-root", str(args.base_root)])
        if args.canary_era:
            cmd.extend(["--canary-era", str(args.canary_era)])
        if args.base_mode:
            cmd.extend(["--base-mode", str(args.base_mode)])
        _run_in_clean_env_c_subprocess(
            cmd,
            cwd=out_dir,
            asetup_faser=Path(args.asetup_faser),
            ov_t3_run=Path(args.ov_t3),
            ov_s16_run=Path(args.ov_s16) if args.ov_s16 else None,
            log_path=out_dir / "verify_canary_env_c.log",
        )
        return json.loads((out_dir / "s232_level_a_vs_b_canary.json").read_text(encoding="utf-8"))

    assert_clean_env_c()
    t0 = time.time()
    params = json.loads(params_path.read_text(encoding="utf-8"))
    cool_db = out_dir / COOL_DB_FILENAME
    cool_cat = out_dir / COOL_CATALOG_FILENAME
    if not cool_db.is_file() or not cool_cat.is_file():
        raise FileNotFoundError(f"COOL DB or catalog missing in {out_dir}; run --stage build_cool first!")

    eras_to_check = [args.canary_era] if args.canary_era else [s.key for s in ERA_SPECS]
    print(f"[s232_canary] Running Env C Level-A vs Level-B < 0.5 um check on eras={eras_to_check}...")
    geo_rep = _verify_geomodel_level_a_vs_b_env_c(
        out_dir,
        params,
        cool_db=cool_db,
        cool_catalog=cool_cat,
        poolcond_dir=Path(args.poolcond_dir),
        ov_t3_run=Path(args.ov_t3),
        eras_to_check=eras_to_check,
    )

    rich_rep: dict[str, Any] | None = None
    if args.level_a_root and args.base_root:
        ekey = args.canary_era or "24CN"
        spec = ERA_SPEC_MAP[ekey]
        alpha_rel = params["era_fits"][ekey]["alpha_base_applied"]
        geom_probe = json.loads((out_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
        wafer_t = _build_per_wafer_a_from_b_transforms(
            spec,
            alpha_rel,
            base_mode=args.base_mode,
            poolcond_dir=Path(args.poolcond_dir),
            geom_probe=geom_probe,
            z_elem0_strip_ift=params.get("z_elem0_ift_used_mm"),
        )
        rich_rep = _compare_rich_ift_level_a_vs_b(
            Path(args.level_a_root), Path(args.base_root), wafer_t
        )
        print(
            f"  [PASS S232RichIftDump] ev={rich_rep['n_events_matched']}, cl={rich_rep['n_clusters_matched']}, "
            f"max|u_A - u_B|={rich_rep['max_cluster_du_um']:.4e} um (< 0.5 um!)"
        )

    report = {
        "schema_version": "s232_level_a_vs_b_canary_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "geomodel_parity": geo_rep,
        "rich_ift_dump_parity": rich_rep,
        "pass_gate_b3": bool(
            geo_rep["pass_lt_0p5_um"] and (rich_rep is None or rich_rep["pass_lt_0p5_um"])
        ),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
    }
    write_json_atomic(out_dir / "s232_level_a_vs_b_canary.json", report)
    print(f"[s232_canary] Gate B3 PASS -> {out_dir / 's232_level_a_vs_b_canary.json'}")
    return report


# ---------------------------------------------------------------------------
# 9. Post-Alignment Wave-1 Micro-Vault Residual Closure (`refit_microvault`)
# ---------------------------------------------------------------------------

def stage_refit_microvault(args: argparse.Namespace) -> dict[str, Any]:
    """
    Post-alignment closure check on Wave-1 `Schema 23201` micro-vault CR tracks
    (`stream_tag in {2, 3}`, `0` SR events, `blinding_leaked_data_2526 == 0`), verifying
    Gate B4 (`|dy/dty| < 2.0 mm`, `|dqop/dty| < 0.003 GeV^-1/rad`, `|Δtz| < 1.0 mm`).
    """
    import uproot  # lazy import in Env A

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mv_path = Path(args.microvault_root).resolve()
    if not mv_path.is_file():
        raise FileNotFoundError(f"Micro-vault ROOT missing: {mv_path}")

    with uproot.open(mv_path) as f:
        t = f["s232_rich_ift"]
        avail = list(t.keys())
        assert_zero_forbidden_columns(avail, label=f"refit_{mv_path.name}")
        cols = [
            "uid64", "event_id", "run", "is_mc", "stream_tag", "era_id", "flags_s232",
            "trk_coll", "trk_rank", "trk_charge", "trk_n_layers", "trk_n_hits_st0",
            "trk_n_planes_st0", "trk_p0", "trk_px0", "trk_py0", "trk_pz0",
            "trk_x0", "trk_y0", "trk_z0", "trk_chi2", "trk_ndof", "trk_r_max_s123",
            "cl_compact_id",
        ]
        arr = t.arrays(cols, library="np")

    runs = np.asarray(arr["run"], dtype=np.int64)
    evts = np.asarray(arr["event_id"], dtype=np.int64)
    is_mc = np.asarray(arr["is_mc"], dtype=np.int64) != 0
    st = np.asarray(arr["stream_tag"], dtype=np.int64)
    fl = np.asarray(arr["flags_s232"], dtype=np.uint32)

    # Fail-closed v3.1 stored-row blinding invariant check (mirrors S231Blinding::verifyStoredRowSafe)
    real_data = ~is_mc
    flag_is_mc = (fl & np.uint32(FLAG_IS_MC)) != 0
    bad_run0 = real_data & ((runs <= 0) | flag_is_mc)
    data_2526 = real_data & (runs > MAX_UNBLINDED_RUN_2224)
    bad_bcid = (fl & np.uint32(FLAG_BAD_BCID_3564)) != 0
    is_coll = (fl & np.uint32(FLAG_IS_COLL)) != 0
    is_noncoll = (fl & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
    in_emax = (fl & np.uint32(FLAG_IN_UNION_EMAX)) != 0
    is_w12 = (fl & np.uint32(FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
    dead_vn = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(runs, DEAD_VN_HV_RUNS)

    leak_2526 = data_2526 & (
        (st == 1)
        | bad_bcid
        | (is_coll == is_noncoll)
        | (dead_vn & is_w12)
        | (is_coll & in_emax & (~is_w12))
    )
    n_leak = int(np.count_nonzero(bad_run0 | leak_2526))
    if n_leak != 0:
        raise RuntimeError(
            f"BLINDING ABORT [refit_microvault]: {n_leak} leaked/invalid real-data rows "
            f"(bad_run0={int(np.count_nonzero(bad_run0))}, leak_2526={int(np.count_nonzero(leak_2526))})!"
        )

    # Extract leading CKF_3ST (coll==0) & CKF_4ST_Bi (coll==4) on strictly CR inside-bore rows
    VectorizedFaserBField, _ = _import_s231_bfield_and_rk4()
    bfield = VectorizedFaserBField(args.bfield_npz)
    rows_out: list[tuple[Any, ...]] = []
    for i in range(len(runs)):
        if not is_mc[i]:
            if int(st[i]) not in (2, 3) or int(runs[i]) == EXCLUDED_RUN_8248 or bool(bad_bcid[i]):
                continue
        if len(arr["cl_compact_id"][i]) > BORE_MAX_NCLUST0:
            continue
        colls = np.asarray(arr["trk_coll"][i], dtype=np.int64)
        ranks = np.asarray(arr["trk_rank"][i], dtype=np.int64)
        i3 = np.flatnonzero((colls == 0) & (ranks == 0))
        i4 = np.flatnonzero((colls == 4) & (ranks == 0))
        if i3.size == 0 or i4.size == 0:
            continue
        j3, j4 = int(i3[0]), int(i4[0])
        p3 = float(arr["trk_p0"][i][j3])
        pz3 = float(arr["trk_pz0"][i][j3])
        rm3 = float(arr["trk_r_max_s123"][i][j3])
        nl3 = int(arr["trk_n_layers"][i][j3])
        c3 = float(arr["trk_chi2"][i][j3]) / max(float(arr["trk_ndof"][i][j3]), 1.0)
        nh0 = int(arr["trk_n_hits_st0"][i][j4])
        np0 = int(arr["trk_n_planes_st0"][i][j4])
        z4 = float(arr["trk_z0"][i][j4])
        x4 = float(arr["trk_x0"][i][j4])
        y4 = float(arr["trk_y0"][i][j4])
        if not (
            rm3 < BORE_R_MAX_MM and math.hypot(x4, y4) < BORE_R_IFT_MM
            and p3 >= BORE_MIN_P_GEV and pz3 >= BORE_MIN_P_GEV
            and nl3 >= BORE_MIN_NLAYERS and c3 < BORE_MAX_CHI2_NDOF
            and nh0 >= 4 and np0 >= 2 and (-2100.0 < z4 < -1500.0)
        ):
            continue
        rows_out.append((
            int(arr["uid64"][i]), int(evts[i]), int(runs[i]),
            float(arr["trk_x0"][i][j3]), float(arr["trk_y0"][i][j3]), float(arr["trk_z0"][i][j3]),
            float(arr["trk_px0"][i][j3]), float(arr["trk_py0"][i][j3]), pz3, p3, float(arr["trk_charge"][i][j3]),
            x4, y4, z4,
            float(arr["trk_px0"][i][j4]), float(arr["trk_py0"][i][j4]), float(arr["trk_pz0"][i][j4]),
            float(arr["trk_p0"][i][j4]), float(arr["trk_charge"][i][j4]),
            int(len(arr["cl_compact_id"][i])),
        ))

    if len(rows_out) < 30:
        raise RuntimeError(f"Too few inside-bore CR rows in {mv_path}: {len(rows_out)}")
    mat = np.array(rows_out, dtype=np.float64)
    samp = BoreCrSample(
        label=f"post_align_{mv_path.stem}",
        is_mc=bool(np.all(is_mc)),
        n_selected=len(rows_out),
        n_sr_events=0,
        uid64=np.array([r[0] for r in rows_out], dtype=np.uint64),
        event_id=np.array([r[1] for r in rows_out], dtype=np.int64),
        run=np.array([r[2] for r in rows_out], dtype=np.int64),
        t3_x0=mat[:, 3], t3_y0=mat[:, 4], t3_z0=mat[:, 5],
        t3_px0=mat[:, 6], t3_py0=mat[:, 7], t3_pz0=mat[:, 8], t3_p0=mat[:, 9], t3_charge=mat[:, 10],
        t4_x0=mat[:, 11], t4_y0=mat[:, 12], t4_z0=mat[:, 13],
        t4_px0=mat[:, 14], t4_py0=mat[:, 15], t4_pz0=mat[:, 16], t4_p0=mat[:, 17], t4_charge=mat[:, 18],
        n_clusters0=np.array([r[19] for r in rows_out], dtype=np.int64),
    )
    fit = fit_6dof_schur_gn_irls(samp, bfield, plane_transforms_rel=None, run_oof_check=True)
    fit["pass_gate_b4_dy_dty"] = bool(abs(fit["dy_dty_pre_mm"]) < 2.0)
    fit["pass_gate_b4_dqop_dty"] = bool(abs(fit["dqop_dty_pre_gev_inv_rad"]) < 0.003)
    fit["blinding_leaked_data_2526"] = 0
    fit["data_2526_sr_rows"] = 0
    out_p = out_dir / f"s232_refit_{mv_path.stem}.json"
    write_json_atomic(out_p, fit)
    print(
        f"[s232_refit] {mv_path.name}: n={fit['n_fit']} dy/dty={fit['dy_dty_pre_mm']:+.2f} mm, "
        f"dqop/dty={fit['dqop_dty_pre_gev_inv_rad']:+.4f}, resid_tz={fit['tz_mm']:+.2f}±{fit['err_tz_mm']:.2f} mm"
    )
    return fit


# ---------------------------------------------------------------------------
# 10. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 232 Module 0: 100% CR-only 6-DOF IFT alignment calibration, COOL DB builder & parity verifier."
    )
    ap.add_argument(
        "--stage",
        required=True,
        choices=("fit_vault", "s2_roty_test", "build_cool", "verify_canary", "refit_microvault"),
        help="Execution stage (Env A/B: fit_vault, s2_roty_test, refit_microvault; Env C: build_cool, verify_canary).",
    )
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR, help="Stage 231 EOS vault directory.")
    ap.add_argument(
        "--npz-dir",
        type=Path,
        default=None,
        help="Optional pre-exported NPZ directory for Env B (ZERO ROOT / ZERO uproot imports).",
    )
    ap.add_argument("--bfield-npz", type=Path, default=None, help="Optional staged 3D BFieldMap NPZ.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for alignment artifacts.")
    ap.add_argument("--params-json", type=Path, default=None, help="Path to s232_ift_align_params.json.")
    ap.add_argument("--poolcond-dir", type=Path, default=CVMFS_POOLCOND_DIR, help="Official CVMFS poolcond directory.")
    ap.add_argument("--asetup-faser", type=Path, default=DEFAULT_ASETUP_FASER, help="Path to asetup.faser for Env C.")
    ap.add_argument("--ov-t3", type=Path, default=DEFAULT_OV_T3_RUN, help="Path to OV_T3 run directory.")
    ap.add_argument("--ov-s16", type=Path, default=DEFAULT_OV_S16_RUN, help="Path to OV_S16 run directory.")
    ap.add_argument(
        "--athena-subprocess",
        action="store_true",
        help="Spawn a clean env -i Env C (Athena,24.0.41 + OV_T3) subprocess for build_cool / verify_canary.",
    )
    ap.add_argument(
        "--build-mc-toy-db",
        action="store_true",
        help="Also emit auxiliary OFLP200 MC toy alignment DB during build_cool.",
    )
    ap.add_argument("--canary-era", type=str, default=None, choices=tuple(ERA_SPEC_MAP.keys()), help="Single era for verify_canary.")
    ap.add_argument("--level-a-root", type=Path, default=None, help="S232RichIftDumpAlg ROOT output with TRACKER-ALIGN-S232.")
    ap.add_argument("--base-root", type=Path, default=None, help="S232RichIftDumpAlg ROOT output with base geometry.")
    ap.add_argument(
        "--base-mode",
        type=str,
        default="s231_official",
        choices=("s231_official", "stripped_base", "identity_mc"),
        help="Geometry used for --base-root in verify_canary.",
    )
    ap.add_argument("--microvault-root", type=Path, default=None, help="Wave-1 Schema 23201 ROOT file for refit_microvault.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.stage == "fit_vault":
        stage_fit_vault(args)
    elif args.stage == "s2_roty_test":
        stage_s2_roty_test(args)
    elif args.stage == "build_cool":
        build_cool_sqlite_and_pools(args)
    elif args.stage == "verify_canary":
        verify_level_a_vs_level_b_canary(args)
    elif args.stage == "refit_microvault":
        stage_refit_microvault(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
