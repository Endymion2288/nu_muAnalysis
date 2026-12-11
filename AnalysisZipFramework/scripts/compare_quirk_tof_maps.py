#!/usr/bin/env python3
"""
Stage 223 WP-Q (Item 2): Independent vs Quirk 2D Scintillator TOF Comparison.

Read-only, single-core (OMP_NUM_THREADS=1) four-level physics comparison between:
  - FASER Quirk 2D TOF calibration (COOL SQLite ALLP200.db + standalone AFS JSONs)
  - nu_muAnalysis Stage 221 promoted Run-3 calibration (config/timing_calib/*.json)
  - Optional unblinded FLUKA V6 MC Preshower errors-in-variables (EIV) verification

Zero Data physics events are read (blinding_leaked_data == 0 by construction).
All permutation tests and Monte Carlo cross-checks use deterministic seed 20261211.
"""

from __future__ import annotations

import os

# Enforce strict single-core BLAS/OpenMP before importing NumPy/SciPy
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
import glob
import json
import math
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from scipy.special import erfc, gammainc

try:
    import uproot
except ImportError:  # pragma: no cover - optional only if --skip-fluka is used
    uproot = None

# ---------------------------------------------------------------------------
# Authoritative Constants & Geometry Specifications
# ---------------------------------------------------------------------------

PERM_SEED: int = 20261211
T_BCID_NS: float = 1000.0 / 40.07897  # 24.95074100... ns (WaveformClock_v1.cxx)
QUIRK_INVALID_SENTINEL: float = -999000.0  # -999999.0f in COOL BLOBs
QUIRK_QUANT_STEP_NS: float = 0.001  # round(val * 1000) / 1000 in TimingCalibrationDeriveAlg.cxx

# COOL channel ID <-> Plane Name (TimingCalibrationDefs.h & ALLP200.db)
COOL_CH_TO_PLANE: Dict[int, str] = {
    0: "Preshower0",
    1: "Preshower1",
    2: "Timing01",
    3: "Timing23",
    4: "Veto10",
    5: "Veto11",
    6: "Veto20",
    7: "Veto21",
    8: "VetoNu0",
    9: "VetoNu1",
}
PLANE_TO_COOL_CH: Dict[str, int] = {v: k for k, v in COOL_CH_TO_PLANE.items()}

# Canonical display ordering (upstream -> downstream)
OVERLAP_PLANES: Tuple[str, ...] = (
    "VetoNu0",
    "VetoNu1",
    "Veto10",
    "Veto11",
    "Veto20",
    "Veto21",
    "Timing01",
    "Timing23",
    "Preshower0",
    "Preshower1",
)
ALL_14_PLANES: Tuple[str, ...] = OVERLAP_PLANES + (
    "Preshower2",
    "Preshower3",
    "Muon0",
    "Muon1",
)
ALL_7_PERIODS: Tuple[str, ...] = (
    "2022",
    "2023",
    "2024_preCaloNu",
    "2024_CaloNu",
    "2024_postCaloNu",
    "2025",
    "2026",
)

# Legacy prototype JSON plane name map (TimeCalibration_cpp 2025-04..06)
LEGACY_VETO_MAP: Dict[str, str] = {
    "Veto0": "Veto10",
    "Veto1": "Veto11",
    "Veto2": "Veto20",
    "Veto3": "Veto21",
}

# Quirk grid specifications: (nx, ny, xmin, xmax, ymin, ymax) [mm]
QUIRK_GRID_SPEC: Dict[str, Tuple[int, int, float, float, float, float]] = {
    "VetoNu0": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "VetoNu1": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Veto10": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Veto11": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Veto20": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Veto21": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Timing01": (10, 5, -125.0, 125.0, -125.0, 10.0),
    "Timing23": (10, 5, -125.0, 125.0, 10.0, 125.0),
    "Preshower0": (10, 10, -125.0, 125.0, -125.0, 125.0),
    "Preshower1": (10, 10, -125.0, 125.0, -125.0, 125.0),
}

# Our uniform 12x12 grid [-150, +150]^2 mm, step = 25 mm
OURS_GRID_N: int = 12
OURS_GRID_MIN_MM: float = -150.0
OURS_GRID_MAX_MM: float = 150.0
OURS_GRID_STEP_MM: float = 25.0
OURS_EDGES_MM: np.ndarray = np.linspace(OURS_GRID_MIN_MM, OURS_GRID_MAX_MM, OURS_GRID_N + 1)
OURS_CENTERS_MM: np.ndarray = OURS_GRID_MIN_MM + (np.arange(OURS_GRID_N) + 0.5) * OURS_GRID_STEP_MM

# Quirk longitudinal z-positions [m] (TimingCalibrationDefs.h:71-77)
QUIRK_Z_METERS: Dict[str, float] = {
    "VetoNu0": -3.1225,
    "VetoNu1": -3.1015,
    "Veto10": -1.7904,
    "Veto11": -1.7704,
    "Veto20": -1.6204,
    "Veto21": -1.5989,
    "Timing01": -0.02175,
    "Timing23": -0.03665,
    "Preshower0": +2.58258,
    "Preshower1": +2.65758,
}

# Quirk minMip raw_charge thresholds [pC] (TimingCalibrationDefs.h:64-69)
QUIRK_MIN_MIP_PC: Dict[str, float] = {
    "VetoNu0": 63.3,
    "VetoNu1": 64.1,
    "Veto10": 61.2,
    "Veto11": 61.2,
    "Veto20": 59.2,
    "Veto21": 57.0,
    "Timing01": 35.0,
    "Timing23": 35.0,
    "Preshower0": 3.50,
    "Preshower1": 3.12,
}

# Channel -> station / plate group / default board (TimingCalibration.cxx:1082-1100)
CHANNEL_STATION: Dict[str, str] = {
    "VetoNu0": "VetoNu",
    "VetoNu1": "VetoNu",
    "Veto10": "Veto1",
    "Veto11": "Veto1",
    "Veto20": "Veto2",
    "Veto21": "Veto2",
    "Timing01": "Timing",
    "Timing23": "Timing",
    "Preshower0": "Preshower",
    "Preshower1": "Preshower",
    "Preshower2": "Preshower",
    "Preshower3": "Preshower",
    "Muon0": "Muon",
    "Muon1": "Muon",
}
CHANNEL_PLATE_GROUP: Dict[str, int] = {
    "VetoNu0": 0,
    "VetoNu1": 1,
    "Veto10": 2,
    "Veto11": 3,
    "Veto20": 4,
    "Veto21": 5,
    "Timing01": 6,
    "Timing23": 7,
    "Preshower0": 8,
    "Preshower1": 9,
    "Preshower2": 8,
    "Preshower3": 9,
    "Muon0": 10,
    "Muon1": 11,
}
# In 2024_preCaloNu, all 10 overlap channels are on Digitizer 1 (confirmed by
# tof_maps_run3.json["periods"]["2024_preCaloNu"]["covariance_fit_diagnostics"]["has_cross_board_pair"] == False).
CHANNEL_BOARD_2024: Dict[str, int] = {p: 0 for p in OVERLAP_PLANES}

# Default authoritative paths on CERN AFS/EOS
DEFAULT_PATHS: Dict[str, str] = {
    "primary_db": "/afs/cern.ch/work/e/ewelch/public/calypsoQuirkSim/run/ALLP200.db",
    "parity_db": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/ALLP200.db",
    "json_016023": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/scint_time_cal_maps/016023/scint_time_map_016023.json",
    "ref_016023": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/016023/channel_references_016023.json",
    "json_mc_2024": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/scint_time_map_mc_2024.json",
    "json_mc_stale": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/scint_time_map_mc.json",
    "ref_mc": "/afs/cern.ch/work/e/ewelch/public/calypsoElma9/run/reference_offsets_mc.json",
    "proto_016023": "/afs/cern.ch/work/e/ewelch/public/timingCalibration/TimeCalibration_cpp/scint_time_cal_maps/016023/scint_time_map_016023.json",
    "proto_016024": "/afs/cern.ch/work/e/ewelch/public/timingCalibration/TimeCalibration_cpp/scint_time_cal_maps/016024/scint_time_map_016024.json",
    "proto_016564": "/afs/cern.ch/work/e/ewelch/public/timingCalibration/TimeCalibration_cpp/scint_time_cal_maps/016564/scint_time_map_016564.json",
    "tof_maps": "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json",
    "ref_offsets": "AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json",
    "mc_calib": "AnalysisZipFramework/config/timing_calib/mc_timing_calib.json",
    "manifest": "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json",
    "fluka_dir": "ntuples/run3_physics_vault_v1/fluka",
    "out_dir": "workbook/stage223_study/quirk_tof",
}


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def wrap_bcid(dt_ns: Any, period: float = T_BCID_NS) -> Any:
    """Wrap time difference(s) symmetrically into [-period/2, +period/2)."""
    return (dt_ns + 0.5 * period) % period - 0.5 * period


def eval_piecewise_linear(qs: Sequence[float], dts: Sequence[float], q: float) -> float:
    """Exact replica of TimingCalibration.cxx::evalPiecewiseLinear."""
    if not qs or len(qs) != len(dts) or not math.isfinite(q):
        return 0.0
    if q <= qs[0]:
        return float(dts[0])
    if q >= qs[-1]:
        return float(dts[-1])
    for idx in range(1, len(qs)):
        if q <= qs[idx]:
            q0, q1 = float(qs[idx - 1]), float(qs[idx])
            frac = (q - q0) / (q1 - q0) if q1 > q0 else 0.0
            return float(dts[idx - 1]) + frac * (float(dts[idx]) - float(dts[idx - 1]))
    return float(dts[-1])


def quirk_grid_arrays(plane: str) -> Dict[str, Any]:
    """Return exact grid edges and cell centers for a Quirk plane."""
    nx, ny, xmin, xmax, ymin, ymax = QUIRK_GRID_SPEC[plane]
    x_edges = np.linspace(xmin, xmax, nx + 1, dtype=np.float64)
    y_edges = np.linspace(ymin, ymax, ny + 1, dtype=np.float64)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return {
        "nx": nx,
        "ny": ny,
        "dx": (xmax - xmin) / nx,
        "dy": (ymax - ymin) / ny,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "x_centers": x_centers,
        "y_centers": y_centers,
    }


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if math.isfinite(fv) else float("nan")


def _json_clean(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and non-finite floats into strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_tsv(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        fout.write("\t".join(columns) + "\n")
        for row in rows:
            vals: List[str] = []
            for col in columns:
                v = row.get(col, "")
                if v is None:
                    vals.append("nan")
                elif isinstance(v, (float, np.floating)):
                    fv = float(v)
                    vals.append("nan" if not math.isfinite(fv) else f"{fv:.6g}")
                elif isinstance(v, (bool, np.bool_)):
                    vals.append("true" if bool(v) else "false")
                else:
                    vals.append(str(v))
            fout.write("\t".join(vals) + "\n")


# ---------------------------------------------------------------------------
# COOL SQLite Binary Unpacking & Quirk JSON Loaders
# ---------------------------------------------------------------------------

def unpack_cool_blob(blob: bytes, nx: int, ny: int) -> Dict[str, np.ndarray]:
    """
    Unpack a COOL /ScintTimeMaps/Maps BLOB of 4*nx*ny little-endian float32 values.

    Layout (makeScintTimeMapDB.py:89-125, TimeCalRecoTool.cxx:20-23,71):
      flat bin = ix * ny + iy  (row-major: ix in 0..nx-1, iy in 0..ny-1)
      offsets 4*bin + {0, 1, 2, 3} = [T, SD, SD_A, SD_a]
      invalid sentinel <= -999000.0 (-999999.0f) -> np.nan
    """
    nvals = 4 * nx * ny
    expected_bytes = 4 * nvals
    if len(blob) != expected_bytes:
        raise ValueError(
            f"COOL BLOB size mismatch: got {len(blob)} B, expected {expected_bytes} B "
            f"for ({nx}x{ny}x4) float32"
        )
    raw = np.asarray(struct.unpack(f"<{nvals}f", blob), dtype=np.float64).reshape(nx, ny, 4)
    raw[raw <= QUIRK_INVALID_SENTINEL] = np.nan
    return {
        "T": raw[:, :, 0].copy(),
        "SD": raw[:, :, 1].copy(),
        "SD_A": raw[:, :, 2].copy(),
        "SD_a": raw[:, :, 3].copy(),
    }


def _resolve_cool_folder(
    cur: sqlite3.Cursor, prefix: str, folder_path: str
) -> Tuple[str, str]:
    """Resolve COOL IOV and TAG table names for a given schema prefix and folder path."""
    row = cur.execute(
        f"SELECT FOLDER_IOVTABLENAME, FOLDER_TAGTABLENAME "
        f"FROM {prefix}_NODES WHERE NODE_FULLPATH = ?",
        (folder_path,),
    ).fetchone()
    if row is None:
        raise KeyError(f"COOL folder {prefix}:{folder_path} not found")
    return str(row[0]), str(row[1])


def load_cool_maps(
    db_path: str, prefix: str, tag_name: str
) -> List[Dict[str, Any]]:
    """
    Load all IOVs of /ScintTimeMaps/Maps for (prefix, tag_name) from a COOL SQLite DB.

    Returns a list of IOV bundles sorted by since_run, each with:
      {"since_run": int, "until_run": int, "version": str, "planes": {plane: dict}}
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        iov_table, tag_table = _resolve_cool_folder(cur, prefix, "/ScintTimeMaps/Maps")
        trow = cur.execute(
            f"SELECT TAG_ID FROM {tag_table} WHERE TAG_NAME = ?", (tag_name,)
        ).fetchone()
        if trow is None:
            raise KeyError(f"Tag '{tag_name}' not found in {db_path} ({tag_table})")
        tag_id = int(trow[0])

        rows = cur.execute(
            f"""
            SELECT CHANNEL_ID, IOV_SINCE >> 32, IOV_UNTIL >> 32,
                   scint, nx, ny, nvals, data, version
            FROM {iov_table}
            WHERE USER_TAG_ID = ? AND NEW_HEAD_ID = 0
            ORDER BY IOV_SINCE ASC, CHANNEL_ID ASC, OBJECT_ID ASC
            """,
            (tag_id,),
        ).fetchall()
    finally:
        conn.close()

    by_iov: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for ch_id, since_run, until_run, scint, nx, ny, nvals, blob, ver in rows:
        ch_id_i = int(ch_id)
        expected_plane = COOL_CH_TO_PLANE.get(ch_id_i)
        if expected_plane is None or str(scint) != expected_plane:
            raise ValueError(
                f"COOL channel mismatch in {db_path}: ch={ch_id_i} has scint='{scint}', "
                f"expected '{expected_plane}'"
            )
        exp_nx, exp_ny = QUIRK_GRID_SPEC[expected_plane][:2]
        if int(nx) != exp_nx or int(ny) != exp_ny or int(nvals) != 4 * exp_nx * exp_ny:
            raise ValueError(
                f"Grid mismatch for {expected_plane}: got ({nx},{ny},{nvals}), "
                f"expected ({exp_nx},{exp_ny},{4 * exp_nx * exp_ny})"
            )
        unpacked = unpack_cool_blob(bytes(blob), int(nx), int(ny))
        grid = quirk_grid_arrays(expected_plane)
        key = (int(since_run), int(until_run), str(ver))
        if key not in by_iov:
            by_iov[key] = {
                "since_run": int(since_run),
                "until_run": int(until_run),
                "version": str(ver),
                "planes": {},
            }
        if expected_plane in by_iov[key]["planes"]:
            raise ValueError(
                f"Duplicate active HEAD map row in {db_path} ({prefix}:{tag_name}) "
                f"for IOV={key}, plane={expected_plane}"
            )
        by_iov[key]["planes"][expected_plane] = {
            **unpacked,
            **grid,
            "cool_channel": ch_id_i,
            "blob_bytes": bytes(blob),
        }

    return [by_iov[k] for k in sorted(by_iov.keys(), key=lambda x: x[0])]


def load_cool_ref_offsets(
    db_path: str, prefix: str, tag_name: str
) -> Dict[int, Dict[str, float]]:
    """Load per-run /ScintTimeRefOffsets/Offsets for (prefix, tag_name)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        iov_table, tag_table = _resolve_cool_folder(cur, prefix, "/ScintTimeRefOffsets/Offsets")
        trow = cur.execute(
            f"SELECT TAG_ID FROM {tag_table} WHERE TAG_NAME = ?", (tag_name,)
        ).fetchone()
        if trow is None:
            raise KeyError(f"Tag '{tag_name}' not found in {db_path} ({tag_table})")
        tag_id = int(trow[0])

        plane_cols = list(COOL_CH_TO_PLANE.values())
        col_sql = ", ".join(plane_cols)
        rows = cur.execute(
            f"""
            SELECT IOV_SINCE >> 32, {col_sql}
            FROM {iov_table}
            WHERE USER_TAG_ID = ? AND NEW_HEAD_ID = 0
            ORDER BY IOV_SINCE ASC, OBJECT_ID ASC
            """,
            (tag_id,),
        ).fetchall()
    finally:
        conn.close()

    out: Dict[int, Dict[str, float]] = {}
    for row in rows:
        run_id = int(row[0])
        if run_id in out:
            raise ValueError(
                f"Duplicate active HEAD offset row in {db_path} ({prefix}:{tag_name}) "
                f"for run_id={run_id}"
            )
        vals: Dict[str, float] = {}
        for idx, pl in enumerate(plane_cols):
            fv = _safe_float(row[1 + idx])
            vals[pl] = float("nan") if (not math.isfinite(fv) or fv <= QUIRK_INVALID_SENTINEL) else fv
        out[run_id] = vals
    return out


def verify_db_parity(
    primary_by_year: Dict[str, Dict[str, Dict[str, Any]]],
    parity_by_year: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Verify bit-for-bit parity between calypsoQuirkSim and calypsoElma9 ALLP200.db
    across 2022/2023/2024 x 10 planes x 4 fields (T, SD, SD_A, SD_a).
    """
    max_abs_diff = 0.0
    n_fields_checked = 0
    n_finite_values = 0
    n_blob_matches = 0
    n_blob_total = 0
    per_year: Dict[str, Any] = {}

    for yr in ("2022", "2023", "2024"):
        yr_max = 0.0
        for pl in OVERLAP_PLANES:
            p_a = primary_by_year[yr][pl]
            p_b = parity_by_year[yr][pl]
            n_blob_total += 1
            if p_a.get("blob_bytes") == p_b.get("blob_bytes"):
                n_blob_matches += 1
            for field in ("T", "SD", "SD_A", "SD_a"):
                a = p_a[field]
                b = p_b[field]
                if a.shape != b.shape:
                    raise AssertionError(f"Parity shape mismatch {yr}/{pl}/{field}: {a.shape} vs {b.shape}")
                nan_a = np.isnan(a)
                nan_b = np.isnan(b)
                if not np.array_equal(nan_a, nan_b):
                    raise AssertionError(f"Parity NaN mask mismatch {yr}/{pl}/{field}")
                fin = ~nan_a
                n_finite_values += int(np.sum(fin))
                if np.any(fin):
                    d = float(np.max(np.abs(a[fin] - b[fin])))
                    yr_max = max(yr_max, d)
                    max_abs_diff = max(max_abs_diff, d)
                n_fields_checked += 1
        per_year[yr] = {"max_abs_diff": yr_max}

    passed = (max_abs_diff == 0.0) and (n_blob_matches == n_blob_total)
    return {
        "passed": passed,
        "max_abs_diff": max_abs_diff,
        "n_fields_checked": n_fields_checked,
        "n_finite_values_checked": n_finite_values,
        "n_blob_exact_matches": n_blob_matches,
        "n_blob_total": n_blob_total,
        "per_year": per_year,
    }


def load_quirk_standalone_json(path: str, legacy_veto_map: bool = False) -> Dict[str, Dict[str, Any]]:
    """Load a standalone Quirk scint_time_map_*.json into the same 2D array structure."""
    with open(path, "r", encoding="utf-8") as fin:
        raw = json.load(fin)

    out: Dict[str, Dict[str, Any]] = {}
    for raw_key, entries in raw.items():
        plane = LEGACY_VETO_MAP.get(raw_key, raw_key) if legacy_veto_map else raw_key
        if plane not in QUIRK_GRID_SPEC:
            continue
        grid = quirk_grid_arrays(plane)
        nx, ny = grid["nx"], grid["ny"]
        xmin, xmax = QUIRK_GRID_SPEC[plane][2], QUIRK_GRID_SPEC[plane][3]
        ymin, ymax = QUIRK_GRID_SPEC[plane][4], QUIRK_GRID_SPEC[plane][5]
        dx, dy = grid["dx"], grid["dy"]

        t_arr = np.full((nx, ny), np.nan, dtype=np.float64)
        sd_arr = np.full((nx, ny), np.nan, dtype=np.float64)
        sda_arr = np.full((nx, ny), np.nan, dtype=np.float64)
        sde_arr = np.full((nx, ny), np.nan, dtype=np.float64)

        for item in entries:
            x = _safe_float(item.get("X"))
            y = _safe_float(item.get("Y"))
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            ix = int(round((x - xmin) / dx - 0.5))
            iy = int(round((y - ymin) / dy - 0.5))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            t_arr[ix, iy] = _safe_float(item.get("T"))
            sd_arr[ix, iy] = _safe_float(item.get("SD"))
            sda_val = item.get("SD_A", item.get("fit_A"))
            sde_val = item.get("SD_a", item.get("fit_a"))
            sda_arr[ix, iy] = _safe_float(sda_val)
            sde_arr[ix, iy] = _safe_float(sde_val)

        out[plane] = {
            "T": t_arr,
            "SD": sd_arr,
            "SD_A": sda_arr,
            "SD_a": sde_arr,
            **grid,
        }
    return out


# ---------------------------------------------------------------------------
# Level 1: Exact Regridding & Gauge-Invariant 2D Shape Comparison
# ---------------------------------------------------------------------------

def compute_1d_overlap_weights(
    target_edges: np.ndarray, source_edges: np.ndarray
) -> np.ndarray:
    """
    Exact 1D interval-overlap area-weighted regridding matrix W[j_target, k_source].

    For each target bin [a_j, b_j] and source bin [s_k, s_{k+1}]:
      W[j, k] = max(0, min(b_j, s_{k+1}) - max(a_j, s_k)) / (b_j - a_j)
    Each row sums strictly to 1.0 when target_edges lie within source_edges.
    """
    n_tgt = len(target_edges) - 1
    n_src = len(source_edges) - 1
    w = np.zeros((n_tgt, n_src), dtype=np.float64)
    for j in range(n_tgt):
        a_j, b_j = float(target_edges[j]), float(target_edges[j + 1])
        width = b_j - a_j
        if width <= 0.0:
            raise ValueError(f"Non-positive target bin width at j={j}: [{a_j}, {b_j}]")
        for k in range(n_src):
            ov = min(b_j, float(source_edges[k + 1])) - max(a_j, float(source_edges[k]))
            if ov > 0.0:
                w[j, k] = ov / width
        row_sum = float(np.sum(w[j]))
        if abs(row_sum - 1.0) > 1e-12:
            raise ValueError(f"1D overlap weights row {j} sum to {row_sum} != 1.0")
    return w


def regrid_ours_to_quirk(
    arr_12x12: np.ndarray, plane: str, method: str = "overlap"
) -> np.ndarray:
    """
    Map our 12x12 [-150, +150]^2 array onto Quirk's exact grid for `plane`.

    - 8 non-Timing planes: exact inner 10x10 slice arr[1:11, 1:11] (0.0 mm error).
    - Timing01 / Timing23:
        * method='overlap': exact 1D Y-overlap area-weighted average on inner X (1..10).
        * method='bilinear': bilinear interpolation at Quirk cell centers (cross-check).
    """
    if arr_12x12.shape != (OURS_GRID_N, OURS_GRID_N):
        raise ValueError(f"Expected 12x12 array, got {arr_12x12.shape}")

    if plane not in ("Timing01", "Timing23"):
        return arr_12x12[1:11, 1:11].copy()

    grid = quirk_grid_arrays(plane)
    if method == "overlap":
        w_y = compute_1d_overlap_weights(grid["y_edges"], OURS_EDGES_MM)
        # Verify zero leakage from unpopulated IDW halves:
        # Timing01 (y <= +10 mm): k >= 7 ([+25, +150]) must have strictly 0 weight
        # Timing23 (y >= +10 mm): k <= 5 ([-150, 0], incl. gap-edge k=5) must have strictly 0 weight
        if plane == "Timing01" and np.any(w_y[:, 7:] > 0.0):
            raise AssertionError("Timing01 overlap weights leaked into unpopulated y >= +25 mm bins")
        if plane == "Timing23" and np.any(w_y[:, :6] > 0.0):
            raise AssertionError("Timing23 overlap weights leaked into unpopulated y <= 0 mm bins")
        inner_x = arr_12x12[1:11, :]  # shape (10, 12)
        # Restrict contraction strictly to columns with nonzero overlap so 0.0 * NaN
        # from unpopulated cells can never propagate into active target bins.
        active_k = np.any(w_y > 0.0, axis=0)
        return inner_x[:, active_k] @ w_y[:, active_k].T  # shape (10, 5)
    elif method == "bilinear":
        interp = RegularGridInterpolator(
            (OURS_CENTERS_MM, OURS_CENTERS_MM),
            arr_12x12,
            method="linear",
            bounds_error=True,
        )
        xx, yy = np.meshgrid(grid["x_centers"], grid["y_centers"], indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        return interp(pts).reshape(grid["nx"], grid["ny"])
    else:
        raise ValueError(f"Unknown regrid method: {method}")


def compute_level1_plane_metrics(
    t_ours: np.ndarray,
    t_quirk: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    sd_ours: Optional[np.ndarray] = None,
    sd_quirk: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact Level 1 centered shape metrics on valid common cells."""
    valid = np.isfinite(t_ours) & np.isfinite(t_quirk)
    n_cells = int(np.sum(valid))
    if n_cells == 0:
        return {
            "n_cells": 0,
            "active": False,
            "dT_mean_ns": float("nan"),
            "cRMS_ps": float("nan"),
            "cMAE_ps": float("nan"),
            "cMax_ps": float("nan"),
            "cRMS_rlt95_ps": float("nan"),
            "cRMS_rge95_ps": float("nan"),
            "corr": float("nan"),
            "dSD_mean_ns": float("nan"),
            "dSD_cRMS_ps": float("nan"),
            "delta_shape": np.full_like(t_ours, np.nan),
        }

    to = t_ours[valid]
    tq = t_quirk[valid]
    dt_mean = float(np.mean(to - tq))
    delta_shape_vec = (to - float(np.mean(to))) - (tq - float(np.mean(tq)))

    delta_shape = np.full_like(t_ours, np.nan, dtype=np.float64)
    delta_shape[valid] = delta_shape_vec

    xx, yy = np.meshgrid(x_centers, y_centers, indexing="ij")
    rr = np.hypot(xx, yy)
    m_in = valid & (rr < 95.0)
    m_out = valid & (rr >= 95.0)

    c_rms = float(np.sqrt(np.mean(delta_shape_vec ** 2))) * 1000.0
    c_mae = float(np.mean(np.abs(delta_shape_vec))) * 1000.0
    c_max = float(np.max(np.abs(delta_shape_vec))) * 1000.0
    c_rms_in = (
        float(np.sqrt(np.mean(delta_shape[m_in] ** 2))) * 1000.0 if np.any(m_in) else float("nan")
    )
    c_rms_out = (
        float(np.sqrt(np.mean(delta_shape[m_out] ** 2))) * 1000.0 if np.any(m_out) else float("nan")
    )

    std_o = float(np.std(to))
    std_q = float(np.std(tq))
    corr = float(np.corrcoef(to, tq)[0, 1]) if (std_o > 0.0 and std_q > 0.0 and n_cells >= 2) else float("nan")

    dsd_mean = float("nan")
    dsd_crms = float("nan")
    if sd_ours is not None and sd_quirk is not None:
        vsd = valid & np.isfinite(sd_ours) & np.isfinite(sd_quirk)
        if np.any(vsd):
            dsd = sd_ours[vsd] - sd_quirk[vsd]
            dsd_mean = float(np.mean(dsd))
            dsd_crms = float(np.std(dsd)) * 1000.0

    return {
        "n_cells": n_cells,
        "n_rlt95": int(np.sum(m_in)),
        "n_rge95": int(np.sum(m_out)),
        "active": True,
        "dT_mean_ns": dt_mean,
        "cRMS_ps": c_rms,
        "cMAE_ps": c_mae,
        "cMax_ps": c_max,
        "cRMS_rlt95_ps": c_rms_in,
        "cRMS_rge95_ps": c_rms_out,
        "corr": corr,
        "dSD_mean_ns": dsd_mean,
        "dSD_cRMS_ps": dsd_crms,
        "delta_shape": delta_shape,
    }


def compute_outer_border_summary(t_12x12: np.ndarray) -> Dict[str, float]:
    """Summarize our 44 outer-border cells outside [-125, +125]^2 vs inner 10x10."""
    border_mask = np.ones((OURS_GRID_N, OURS_GRID_N), dtype=bool)
    border_mask[1:11, 1:11] = False
    border = t_12x12[border_mask]
    inner = t_12x12[1:11, 1:11]

    # Nearest inner-edge cell difference for every border cell
    diffs: List[float] = []
    for ix in range(OURS_GRID_N):
        for iy in range(OURS_GRID_N):
            if not border_mask[ix, iy]:
                continue
            nix = min(max(ix, 1), 10)
            niy = min(max(iy, 1), 10)
            diffs.append(float(t_12x12[ix, iy] - t_12x12[nix, niy]))
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "n_border_cells": int(np.sum(border_mask)),
        "border_min_ns": float(np.nanmin(border)),
        "border_max_ns": float(np.nanmax(border)),
        "border_span_ns": float(np.nanmax(border) - np.nanmin(border)),
        "inner_span_ns": float(np.nanmax(inner) - np.nanmin(inner)),
        "max_abs_step_from_edge_ns": float(np.max(np.abs(diffs_arr))),
        "rms_step_from_edge_ns": float(np.sqrt(np.mean(diffs_arr ** 2))),
    }


def compute_timing_seam_profile(
    tof_period: Dict[str, Any], quirk_planes: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Extract Timing01 & Timing23 Y-profiles across the physical overlap seam y in [-25, +25] mm
    (physical overlap around y = -5 mm vs Quirk's hard y = +10 mm grid boundary).
    """
    profile: Dict[str, Any] = {}
    for pl in ("Timing01", "Timing23"):
        t_ours = np.asarray(tof_period["channels"][pl]["t_bar"], dtype=np.float64).reshape(12, 12)
        t_q = quirk_planes[pl]["T"]
        q_yc = quirk_planes[pl]["y_centers"]
        ours_y_mean = np.mean(t_ours[1:11, :], axis=0)
        ours_y_std = np.std(t_ours[1:11, :], axis=0)
        q_y_mean = np.nanmean(t_q, axis=0)
        q_y_std = np.nanstd(t_q, axis=0)
        # Regrid cross-check: overlap vs bilinear
        t_ov = regrid_ours_to_quirk(t_ours, pl, method="overlap")
        t_bi = regrid_ours_to_quirk(t_ours, pl, method="bilinear")
        diff_ov_bi = (t_ov - np.mean(t_ov)) - (t_bi - np.mean(t_bi))
        profile[pl] = {
            "ours_y_centers_mm": OURS_CENTERS_MM.tolist(),
            "ours_xmean_tbar_ns": ours_y_mean.tolist(),
            "ours_xstd_tbar_ns": ours_y_std.tolist(),
            "quirk_y_centers_mm": q_yc.tolist(),
            "quirk_xmean_t_ns": q_y_mean.tolist(),
            "quirk_xstd_t_ns": q_y_std.tolist(),
            "seam_ours_iy4_to_iy7_ns": {
                f"y={OURS_CENTERS_MM[iy]:+.1f}": float(ours_y_mean[iy]) for iy in (4, 5, 6, 7)
            },
            "overlap_vs_bilinear_cRMS_ps": float(np.sqrt(np.mean(diff_ov_bi ** 2))) * 1000.0,
            "overlap_vs_bilinear_cMax_ps": float(np.max(np.abs(diff_ov_bi))) * 1000.0,
        }
    return profile


# ---------------------------------------------------------------------------
# Level 2: Orthonormal 2D Legendre Modes, Rook Moran's I, & Stat Noise Floor
# ---------------------------------------------------------------------------

def build_orthonormal_legendre_basis(x_mm: np.ndarray, y_mm: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Build strictly orthonormal 6-vector discrete 2D polynomial basis on normalized
    coordinates (u, v) = (x/125, y/125) over the N valid cells using two-pass
    Modified Gram-Schmidt (MGS).

    Columns:
      0: constant  (1)
      1: dipole u  (u)
      2: dipole v  (v)
      3: quad u^2  (u^2 - mean(u^2))
      4: quad uv   (u * v)
      5: quad v^2  (v^2 - mean(v^2))

    Returns (Q [N x 6], max_gram_err).
    """
    u = np.asarray(x_mm, dtype=np.float64) / 125.0
    v = np.asarray(y_mm, dtype=np.float64) / 125.0
    n = len(u)
    if n < 6:
        raise ValueError(f"Need >= 6 valid cells for 2D Legendre basis, got {n}")

    raw = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            u,
            v,
            u * u - float(np.mean(u * u)),
            u * v,
            v * v - float(np.mean(v * v)),
        ]
    )

    q = np.zeros_like(raw)
    for k in range(6):
        vec = raw[:, k].copy()
        # Two-pass MGS guarantees < 1e-14 Gram orthogonality even on asymmetric grids
        for _ in range(2):
            for j in range(k):
                vec -= float(np.dot(q[:, j], vec)) * q[:, j]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise ValueError(f"Rank-deficient discrete Legendre basis at column {k}")
        q[:, k] = vec / norm

    gram_err = float(np.max(np.abs(q.T @ q - np.eye(6))))
    if gram_err >= 1e-12:
        raise AssertionError(f"Legendre basis Gram orthogonality failed: max_err={gram_err:.3e}")
    return q, gram_err


def fit_planar_gradient(
    t_vals: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray
) -> Dict[str, float]:
    """Fit T(x, y) = c0 + gx * x + gy * y via OLS; return slopes in ns/10cm, v_eff, phi_PMT."""
    design = np.column_stack([np.ones_like(x_mm), x_mm, y_mm])
    beta, _, _, _ = np.linalg.lstsq(design, t_vals, rcond=None)
    gx_ns_mm = float(beta[1])
    gy_ns_mm = float(beta[2])
    gnorm = math.hypot(gx_ns_mm, gy_ns_mm)
    v_eff = (1.0 / gnorm) if gnorm > 1e-12 else float("nan")
    phi_pmt = math.degrees(math.atan2(-gy_ns_mm, -gx_ns_mm)) if gnorm > 1e-12 else float("nan")
    return {
        "c0_ns": float(beta[0]),
        "gx_ns_per_mm": gx_ns_mm,
        "gy_ns_per_mm": gy_ns_mm,
        "gx_ns_per_10cm": gx_ns_mm * 100.0,
        "gy_ns_per_10cm": gy_ns_mm * 100.0,
        "v_eff_mm_per_ns": v_eff,
        "phi_pmt_deg": phi_pmt,
    }


def legendre_variance_decomposition(
    delta_shape_2d: np.ndarray, x_centers: np.ndarray, y_centers: np.ndarray
) -> Dict[str, Any]:
    """Orthogonally partition Var(delta_shape) = V_dipole + V_quad + V_stoch."""
    valid = np.isfinite(delta_shape_2d)
    xx, yy = np.meshgrid(x_centers, y_centers, indexing="ij")
    x_v = xx[valid]
    y_v = yy[valid]
    r = delta_shape_2d[valid] - float(np.mean(delta_shape_2d[valid]))
    n = len(r)

    q, gram_err = build_orthonormal_legendre_basis(x_v, y_v)
    coeffs = q.T @ r  # coeffs[0] == 0 up to machine precision

    r_dip = q[:, 1:3] @ coeffs[1:3]
    r_quad = q[:, 3:6] @ coeffs[3:6]
    r_stoch = r - r_dip - r_quad

    v_tot = float(np.dot(r, r)) / n
    v_dip = float(np.dot(coeffs[1:3], coeffs[1:3])) / n
    v_quad = float(np.dot(coeffs[3:6], coeffs[3:6])) / n
    v_stoch = float(np.dot(r_stoch, r_stoch)) / n

    pyth_err = abs(v_tot - (v_dip + v_quad + v_stoch))
    if pyth_err > 1e-12 * max(1.0, v_tot):
        raise AssertionError(f"Legendre Pythagorean identity failed: err={pyth_err:.3e}")

    denom = v_tot if v_tot > 0.0 else 1.0
    stoch_2d = np.full_like(delta_shape_2d, np.nan, dtype=np.float64)
    stoch_2d[valid] = r_stoch

    return {
        "n_cells": n,
        "gram_max_err": gram_err,
        "pythagorean_err": pyth_err,
        "V_tot_ns2": v_tot,
        "V_dipole_ns2": v_dip,
        "V_quad_ns2": v_quad,
        "V_stoch_ns2": v_stoch,
        "frac_dipole_pct": 100.0 * v_dip / denom,
        "frac_quad_pct": 100.0 * v_quad / denom,
        "frac_stoch_pct": 100.0 * v_stoch / denom,
        "rms_tot_ps": math.sqrt(max(0.0, v_tot)) * 1000.0,
        "rms_dipole_ps": math.sqrt(max(0.0, v_dip)) * 1000.0,
        "rms_quad_ps": math.sqrt(max(0.0, v_quad)) * 1000.0,
        "rms_stoch_ps": math.sqrt(max(0.0, v_stoch)) * 1000.0,
        "stoch_2d": stoch_2d,
    }


def build_rook_adjacency(valid_mask: np.ndarray) -> np.ndarray:
    """Build symmetric binary 4-neighbor Rook adjacency matrix W on valid 2D cells."""
    coords = np.argwhere(valid_mask)
    n = len(coords)
    w = np.zeros((n, n), dtype=np.float64)
    index_map = {(int(ix), int(iy)): idx for idx, (ix, iy) in enumerate(coords)}
    for idx, (ix, iy) in enumerate(coords):
        ix_i, iy_i = int(ix), int(iy)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = index_map.get((ix_i + dx, iy_i + dy))
            if nb is not None:
                w[idx, nb] = 1.0
    return w


def compute_morans_i(
    field_2d: np.ndarray,
    n_perms: int = 2000,
    seed: int = PERM_SEED,
) -> Dict[str, float]:
    """
    Compute 2D 4-neighbor Rook Moran's I, exact Cliff-Ord randomization variance,
    z-score, and deterministic n_perms-permutation two-sided p-value.
    """
    valid = np.isfinite(field_2d)
    z = field_2d[valid]
    n = len(z)
    if n < 5:
        return {
            "morans_I": float("nan"),
            "E0_I": float("nan"),
            "var0_I": float("nan"),
            "z_I": float("nan"),
            "p_perm": float("nan"),
            "S0": 0.0,
        }

    w = build_rook_adjacency(valid)
    s0 = float(np.sum(w))
    r = z - float(np.mean(z))
    r2_sum = float(np.dot(r, r))
    if s0 <= 0.0 or r2_sum <= 1e-24:
        return {
            "morans_I": 0.0,
            "E0_I": -1.0 / (n - 1),
            "var0_I": float("nan"),
            "z_I": float("nan"),
            "p_perm": 1.0,
            "S0": s0,
        }

    scale = n / (s0 * r2_sum)
    i_obs = scale * float(r @ (w @ r))
    e0 = -1.0 / (n - 1)

    # Exact Cliff-Ord (1981) randomization variance for symmetric binary W
    s1 = 0.5 * float(np.sum((w + w.T) ** 2))
    deg = np.sum(w, axis=1) + np.sum(w, axis=0)
    s2 = float(np.sum(deg ** 2))
    m2 = r2_sum / n
    m4 = float(np.mean(r ** 4))
    kurt = m4 / (m2 * m2)

    num = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3.0 * s0 * s0) - kurt * (
        (n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0 * s0
    )
    den = (n - 1) * (n - 2) * (n - 3) * (s0 * s0)
    var0 = max(1e-18, num / den - e0 * e0)
    z_i = (i_obs - e0) / math.sqrt(var0)

    # Deterministic two-sided permutation test
    rng = np.random.default_rng(seed)
    obs_dev = abs(i_obs - e0)
    exceed = 0
    if n_perms > 0:
        # Vectorize in chunks of 500 for fast 1-core matrix multiply (< 5 ms)
        chunk = 500
        done = 0
        while done < n_perms:
            m_cur = min(chunk, n_perms - done)
            perms = np.empty((n, m_cur), dtype=np.float64)
            for j in range(m_cur):
                perms[:, j] = rng.permutation(r)
            w_perms = w @ perms
            i_perms = scale * np.einsum("ij,ij->j", perms, w_perms)
            exceed += int(np.sum(np.abs(i_perms - e0) >= obs_dev - 1e-15))
            done += m_cur
        p_perm = (1.0 + exceed) / (n_perms + 1.0)
    else:
        p_perm = float("nan")

    return {
        "morans_I": float(i_obs),
        "E0_I": float(e0),
        "var0_I": float(var0),
        "z_I": float(z_i),
        "p_perm": float(p_perm),
        "S0": float(s0),
    }


def estimate_single_run_stat_floor(
    sd_quirk: np.ndarray,
    plane: str,
    ref_run: int,
    period: str,
    tof_period: Dict[str, Any],
    manifest: Dict[str, Any],
    n_single_muon_run3: int,
    sigma_cm_ns: float,
) -> Dict[str, float]:
    """
    Estimate Quirk's single-run per-cell statistical floor:
      sigma_stat = hypot(median(SD) / sqrt(N_cell_run), 1 ps / sqrt(12))

    Reports both:
      - Unprescaled single-run cell occupancy (from Run-3 single-muon rate * lumi fraction)
      - Pass-2 stratified occupancy scaled by period lumi fraction (direct manifest scaling)
      - Including common-mode jitter in T0 (step0_avg fits T0 prior to t0_step2 subtraction)
    """
    fin_sd = sd_quirk[np.isfinite(sd_quirk)]
    med_sd = float(np.median(fin_sd)) if len(fin_sd) > 0 else float("nan")
    quant_ns = QUIRK_QUANT_STEP_NS / math.sqrt(12.0)

    run_info = manifest.get("runs", {}).get(str(ref_run), {})
    run_lumi_pb = float(run_info.get("lumi_pb_inverse", 0.0))

    period_lumi_pb = 0.0
    total_run3_lumi_pb = 0.0
    for p_entry in manifest.get("periods", []):
        l_pb = float(p_entry.get("timing_valid_lumi_fb_inverse", 0.0)) * 1000.0
        total_run3_lumi_pb += l_pb
        if p_entry.get("period") == period:
            period_lumi_pb = l_pb

    f_lumi_period = (run_lumi_pb / period_lumi_pb) if period_lumi_pb > 0.0 else float("nan")
    f_lumi_run3 = (run_lumi_pb / total_run3_lumi_pb) if total_run3_lumi_pb > 0.0 else float("nan")

    # Timing01/23 each span half the detector (50 cells) and get ~50% of muons ->
    # average occupancy per cell is ~ (0.5 * N_run) / 50 = N_run / 100, same as 10x10!
    n_equiv_cells = 100.0
    n_pass2_period = float(tof_period.get("n_cat0", 0) + tof_period.get("n_cat1", 0))
    n_cell_pass2_scaled = max(30.0, f_lumi_period * n_pass2_period / n_equiv_cells) if math.isfinite(f_lumi_period) else float("nan")
    n_cell_unprescaled = max(30.0, f_lumi_run3 * float(n_single_muon_run3) / n_equiv_cells) if (math.isfinite(f_lumi_run3) and n_single_muon_run3 > 0) else float("nan")
    n_cell_ours_pass2 = max(30.0, n_pass2_period / n_equiv_cells) if n_pass2_period > 0 else float("nan")

    def _floor_ps(sig_ns: float, n_cell: float) -> float:
        if not (math.isfinite(sig_ns) and math.isfinite(n_cell) and n_cell > 0.0):
            return float("nan")
        return math.hypot(sig_ns / math.sqrt(n_cell), quant_ns) * 1000.0

    sig_t0 = math.hypot(med_sd, sigma_cm_ns) if math.isfinite(med_sd) else float("nan")
    return {
        "ref_run": int(ref_run),
        "run_lumi_pb": run_lumi_pb,
        "f_lumi_period": f_lumi_period,
        "f_lumi_run3": f_lumi_run3,
        "med_sd_ns": med_sd,
        "n_cell_unprescaled": n_cell_unprescaled,
        "n_cell_pass2_scaled": n_cell_pass2_scaled,
        "n_cell_ours_pass2": n_cell_ours_pass2,
        "stat_floor_unprescaled_ps": _floor_ps(med_sd, n_cell_unprescaled),
        "stat_floor_unprescaled_t0_ps": _floor_ps(sig_t0, n_cell_unprescaled),
        "stat_floor_pass2_scaled_ps": _floor_ps(med_sd, n_cell_pass2_scaled),
        "stat_floor_ours_pass2_ps": _floor_ps(med_sd, n_cell_ours_pass2),
        "quant_floor_ps": quant_ns * 1000.0,
    }


# ---------------------------------------------------------------------------
# Level 3: Combined O_ref(r) + T(x,y) Across All ~450 Common Runs & VetoNu 3-Way
# ---------------------------------------------------------------------------

def _quirk_year_for_run(run_id: int) -> str:
    """Match CONDBR3_F0004_IOVS intervals: [7733,10419), [10419,14593), [14593,inf)."""
    if run_id < 10419:
        return "2022"
    if run_id < 14593:
        return "2023"
    return "2024"


def _shifted_emg_pdf(x: np.ndarray, sigma: float, shift: float, scale: float) -> np.ndarray:
    """Analytical density of N(0, sigma^2) + shift + Exp(scale)."""
    z = (x - shift)
    arg_exp = 0.5 * (sigma / scale) ** 2 - z / scale
    arg_erfc = (sigma / scale - z / sigma) / math.sqrt(2.0)
    # Numerically stable evaluation using log-domain clipping where erfc -> 0
    # Note erfc(u) ~ exp(-u^2) / (u * sqrt(pi)) for large u; product stays O(1).
    out = np.zeros_like(x, dtype=np.float64)
    safe = arg_erfc < 25.0
    if np.any(safe):
        out[safe] = (0.5 / scale) * np.exp(np.clip(arg_exp[safe], -500.0, 500.0)) * erfc(arg_erfc[safe])
    # Asymptotic branch for arg_erfc >= 25
    asym = ~safe
    if np.any(asym):
        u = arg_erfc[asym]
        log_val = arg_exp[asym] - u * u - np.log(u * math.sqrt(math.pi))
        out[asym] = (0.5 / scale) * np.exp(np.clip(log_val, -500.0, 500.0))
    return out


def compute_emg_gaussian_fit_shift(
    sigma_ns: float, tail_frac: float, tail_shift_ns: float, tail_scale_ns: float
) -> Dict[str, float]:
    """
    Analytically compute the bias between:
      - Quirk ROOT TH1D::Fit("Q0"/"Q0R") on [-2.0, +2.0] ns (200 bins,
        TimingCalibrationDeriveAlg.cxx:216 / TimeCalGaussFitTool.cxx:73), which uses
        ROOT's default Neyman Poisson-chi2 weighting sigma_i = sqrt(y_i)
      - Our Pass-2 _weighted_core_gauss_python (calibrate_scint_timing.py:1102-1115),
        which uses unweighted OLS on |x - mu| <= 2.6 * sigma
    for the exact VetoNu right-tail mixture model in mc_timing_calib.json (TimingCalibration.cxx:2254).
    Also reports unweighted [-2,+2] ns and 1.5*sigma core fits for full transparency.
    """
    edges = np.linspace(-2.0, 2.0, 201)
    x = 0.5 * (edges[:-1] + edges[1:])
    phi = np.exp(-0.5 * (x / sigma_ns) ** 2) / (sigma_ns * math.sqrt(2.0 * math.pi))
    if tail_frac > 0.0 and tail_scale_ns > 0.0:
        psi = _shifted_emg_pdf(x, sigma_ns, tail_shift_ns, tail_scale_ns)
        y = (1.0 - tail_frac) * phi + tail_frac * psi
    else:
        y = phi

    def _gauss(xv: np.ndarray, amp: float, mu: float, sig: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((xv - mu) / sig) ** 2)

    # 1. Quirk ROOT TH1D::Fit("Q0") default Neyman Poisson-chi2 weighting (sigma = sqrt(y))
    sig_pois = np.sqrt(np.maximum(y, 1e-12))
    p_qr, _ = curve_fit(
        _gauss,
        x,
        y,
        p0=[float(np.max(y)), 0.0, sigma_ns],
        sigma=sig_pois,
        absolute_sigma=False,
        maxfev=10000,
    )
    mu_quirk_root = float(p_qr[1])
    sig_quirk_root = abs(float(p_qr[2]))

    # 2. Unweighted OLS on [-2, +2] ns (diagnostic reference)
    p_qu, _ = curve_fit(_gauss, x, y, p0=[float(np.max(y)), 0.0, sigma_ns], maxfev=10000)
    mu_quirk_unw = float(p_qu[1])
    sig_quirk_unw = abs(float(p_qu[2]))

    # 3. Our Pass-2 unweighted core Gaussian on |x - mu| <= 2.6 * sigma (calibrate_scint_timing.py:1102)
    mu_p2, sig_p2 = 0.0, sigma_ns
    for _ in range(5):
        mask = np.abs(x - mu_p2) <= 2.6 * sig_p2
        p_c, _ = curve_fit(_gauss, x[mask], y[mask], p0=[float(np.max(y)), mu_p2, sig_p2], maxfev=10000)
        mu_p2 = float(p_c[1])
        sig_p2 = abs(float(p_c[2]))

    # 4. Tighter 1.5*sigma core fit (diagnostic reference)
    mu_c15, sig_c15 = 0.0, sigma_ns
    for _ in range(4):
        mask = np.abs(x - mu_c15) <= 1.5 * sig_c15
        p_c15, _ = curve_fit(_gauss, x[mask], y[mask], p0=[float(np.max(y)), mu_c15, sig_c15], maxfev=10000)
        mu_c15 = float(p_c15[1])
        sig_c15 = abs(float(p_c15[2]))

    # Also evaluate exact full-window first moment on [-2, +2] ns
    mean_win = float(np.sum(x * y) / np.sum(y))
    return {
        "mu_quirk_root_poisson_2ns_ps": mu_quirk_root * 1000.0,
        "sig_quirk_root_poisson_2ns_ns": sig_quirk_root,
        "mu_quirk_unweighted_2ns_ps": mu_quirk_unw * 1000.0,
        "sig_quirk_unweighted_2ns_ns": sig_quirk_unw,
        "mu_ours_pass2_2p6sig_ps": mu_p2 * 1000.0,
        "sig_ours_pass2_2p6sig_ns": sig_p2,
        "mu_ours_core_1p5sig_ps": mu_c15 * 1000.0,
        "sig_ours_core_1p5sig_ns": sig_c15,
        "mean_2ns_window_ps": mean_win * 1000.0,
        # Primary physical contribution to (O_ref_ours - O_ref_quirk):
        # Pass-2 unweighted +-2.6sigma core vs ROOT Poisson-chi2 [-2,+2] ns
        "delta_emg_ours_minus_quirk_ps": (mu_p2 - mu_quirk_root) * 1000.0,
        "delta_emg_unweighted_only_ps": (mu_c15 - mu_quirk_unw) * 1000.0,
    }


def compute_level3_combined_analysis(
    ref_offsets_ours: Dict[str, Any],
    quirk_ref_offsets: Dict[int, Dict[str, float]],
    tof_maps_ours: Dict[str, Any],
    mc_calib: Dict[str, Any],
    level1_dt_mean: Dict[Tuple[str, str], float],
    outlier_thresh_ps: float = 25.0,
) -> Dict[str, Any]:
    """
    Evaluate Level 3 wrapped ΔO_ref, ΔC_tot, gauge-free ΔC_tot, inter-plane relative ΔC_tot,
    rollover/step outlier flags, and the r14799 VetoNu 3-way decomposition.
    """
    ours_runs_dict = ref_offsets_ours["runs"]
    common_runs = sorted(set(int(r) for r in ours_runs_dict.keys()) & set(quirk_ref_offsets.keys()))

    per_run_rows: List[Dict[str, Any]] = []
    # Group by (period, plane)
    grouped: Dict[Tuple[str, str], List[Dict[str, float]]] = {}
    r14799_record: Dict[str, Dict[str, float]] = {}

    for run_id in common_runs:
        r_entry = ours_runs_dict[str(run_id)]
        per = str(r_entry["period"])
        if per not in tof_maps_ours["periods"]:
            continue
        mu0_gauge = float(tof_maps_ours["periods"][per].get("global_gauge_anchor_ns", 0.0))
        q_yr = _quirk_year_for_run(run_id)
        ours_ch = r_entry["channels"]
        quirk_ch = quirk_ref_offsets[run_id]

        # Compute Veto20 total offset first for strictly gauge-invariant inter-plane difference
        v20_dctot = float("nan")
        if (
            "Veto20" in ours_ch
            and math.isfinite(quirk_ch.get("Veto20", float("nan")))
            and (per, "Veto20") in level1_dt_mean
        ):
            o_o = float(ours_ch["Veto20"]["t_ref_bcid"])
            o_q = float(quirk_ch["Veto20"])
            d_o = float(wrap_bcid(o_o - o_q))
            v20_dctot = float(wrap_bcid(d_o + level1_dt_mean[(per, "Veto20")]))

        row_tsv: Dict[str, Any] = {
            "run": run_id,
            "period": per,
            "quirk_year": q_yr,
            "mu0_gauge_ps": mu0_gauge * 1000.0,
        }
        for pl in OVERLAP_PLANES:
            o_q = quirk_ch.get(pl, float("nan"))
            if (
                pl not in ours_ch
                or not math.isfinite(o_q)
                or (per, pl) not in level1_dt_mean
                or not math.isfinite(level1_dt_mean[(per, pl)])
            ):
                row_tsv[f"dCtot_gf_{pl}_ps"] = float("nan")
                continue
            o_o = float(ours_ch[pl]["t_ref_bcid"])
            d_o = float(wrap_bcid(o_o - o_q))
            dt_m = float(level1_dt_mean[(per, pl)])
            d_ctot = float(wrap_bcid(d_o + dt_m))
            d_ctot_gf = float(wrap_bcid(d_ctot - mu0_gauge))
            d_ctot_rel = float(wrap_bcid(d_ctot - v20_dctot)) if math.isfinite(v20_dctot) else float("nan")

            rec = {
                "run": float(run_id),
                "O_ours_ns": o_o,
                "O_quirk_ns": o_q,
                "dOref_ns": d_o,
                "dT_mean_ns": dt_m,
                "dCtot_ns": d_ctot,
                "dCtot_gf_ns": d_ctot_gf,
                "dCtot_relV20_ns": d_ctot_rel,
            }
            grouped.setdefault((per, pl), []).append(rec)
            row_tsv[f"dCtot_gf_{pl}_ps"] = d_ctot_gf * 1000.0
            if run_id == 14799:
                r14799_record[pl] = rec

        per_run_rows.append(row_tsv)

    # Summarize per (period, plane) and detect >25 ps rollover/step outliers
    summary_rows: List[Dict[str, Any]] = []
    outliers: List[Dict[str, Any]] = []
    rollover_step_ns = 25.0 - T_BCID_NS  # 0.049259 ns = 49.259 ps

    periods_present = [p for p in ALL_7_PERIODS if any(k[0] == p for k in grouped)]
    for per in periods_present:
        mu0_ps = float(tof_maps_ours["periods"][per].get("global_gauge_anchor_ns", 0.0)) * 1000.0
        for pl in OVERLAP_PLANES:
            recs = grouped.get((per, pl), [])
            if not recs:
                continue
            d_o_arr = np.array([r["dOref_ns"] for r in recs], dtype=np.float64) * 1000.0
            d_c_arr = np.array([r["dCtot_ns"] for r in recs], dtype=np.float64) * 1000.0
            d_cgf_arr = np.array([r["dCtot_gf_ns"] for r in recs], dtype=np.float64) * 1000.0
            d_rel_arr = np.array([r["dCtot_relV20_ns"] for r in recs], dtype=np.float64) * 1000.0

            med_o = float(np.median(d_o_arr))
            med_c = float(np.median(d_c_arr))
            med_cgf = float(np.median(d_cgf_arr))
            iqr_c = float(np.percentile(d_cgf_arr, 75) - np.percentile(d_cgf_arr, 25))
            rms_c = float(np.sqrt(np.mean((d_cgf_arr - med_cgf) ** 2)))
            med_rel = float(np.nanmedian(d_rel_arr)) if np.any(np.isfinite(d_rel_arr)) else float("nan")

            n_out = 0
            n_rollover_like = 0
            for r in recs:
                dev_ps = r["dCtot_gf_ns"] * 1000.0 - med_cgf
                if abs(dev_ps) > outlier_thresh_ps:
                    n_out += 1
                    near_bcid_edge = (r["O_quirk_ns"] < 2.0) or (r["O_quirk_ns"] > 23.0)
                    is_49ps_jump = abs(abs(dev_ps) - rollover_step_ns * 1000.0) < 15.0
                    if near_bcid_edge or is_49ps_jump:
                        n_rollover_like += 1
                    outliers.append(
                        {
                            "run": int(r["run"]),
                            "period": per,
                            "plane": pl,
                            "dCtot_gf_ps": r["dCtot_gf_ns"] * 1000.0,
                            "dev_from_med_ps": dev_ps,
                            "O_ours_ns": r["O_ours_ns"],
                            "O_quirk_ns": r["O_quirk_ns"],
                            "near_bcid_edge": near_bcid_edge,
                            "is_49ps_jump": is_49ps_jump,
                        }
                    )

            summary_rows.append(
                {
                    "period": per,
                    "plane": pl,
                    "n_common_runs": len(recs),
                    "mu0_gauge_ps": mu0_ps,
                    "med_dOref_ps": med_o,
                    "med_dCtot_ps": med_c,
                    "med_dCtot_gaugefree_ps": med_cgf,
                    "med_dCtot_relV20_ps": med_rel,
                    "iqr_dCtot_ps": iqr_c,
                    "rms_dCtot_ps": rms_c,
                    "n_rollover_outliers": n_out,
                    "n_rollover_bcid_like": n_rollover_like,
                }
            )

    # Three-way decomposition of VetoNu0/1 offset on r14799 (2024_preCaloNu)
    vetonu_decomp: Dict[str, Any] = {}
    p24 = tof_maps_ours["periods"]["2024_preCaloNu"]
    tail_24 = mc_calib.get("vetonu_tail_model", {}).get("2024_preCaloNu", {})
    for idx_vn, pl in enumerate(("VetoNu0", "VetoNu1")):
        recs = grouped.get(("2024_preCaloNu", pl), [])
        med_24pre_ps = (
            float(np.median([r["dCtot_gf_ns"] * 1000.0 for r in recs])) if recs else float("nan")
        )
        obs_14799_ps = (
            r14799_record[pl]["dCtot_gf_ns"] * 1000.0 if pl in r14799_record else float("nan")
        )
        # (i) Single-run r14799 vs 101-run 2024_preCaloNu median drift
        drift_ps = obs_14799_ps - med_24pre_ps

        # (ii) Time-walk MIP anchor evaluated directly from tof_maps_run3.json
        ch_d = p24["channels"][pl]
        tw_q = ch_d.get("time_walk_q", [])
        tw_dt = ch_d.get("time_walk_dt", [])
        q_minmip = QUIRK_MIN_MIP_PC[pl]
        # Representative MIP muon charges: minMip (~63-64 pC), MPV (~75 pC), median (~95 pC), & band [63, 150] pC
        tw_at_minmip_ps = eval_piecewise_linear(tw_q, tw_dt, q_minmip) * 1000.0
        tw_at_75pc_ps = eval_piecewise_linear(tw_q, tw_dt, 75.0) * 1000.0
        tw_at_95pc_ps = eval_piecewise_linear(tw_q, tw_dt, 95.0) * 1000.0
        tw_band_grid = np.linspace(63.0, 150.0, 88)
        tw_band_mean_ps = float(np.mean([eval_piecewise_linear(tw_q, tw_dt, float(q)) for q in tw_band_grid])) * 1000.0
        # Our t_cal = t2 - t_bar - tw(Q), Quirk absorbs tw(Q_MIP) into T_quirk =>
        # t_bar_ours - T_quirk carries -tw(Q_MIP)
        tw_contrib_ps = -tw_at_95pc_ps

        # (iii) Analytical EMG right-tail skewness shift (at intrinsic sigma_2d and T0 width)
        sig_2d_arr = np.asarray(ch_d["sigma_2d"], dtype=np.float64).reshape(12, 12)[1:11, 1:11]
        sig_med = float(np.median(sig_2d_arr))
        sig_cm_24 = float(
            mc_calib.get("period_common_mode", {}).get("2024_preCaloNu", {}).get("sigma_common_ns", 0.22325)
        )
        tf = float(tail_24.get(f"tail_frac_{idx_vn}", 0.0))
        ts = float(tail_24.get(f"tail_scale_ns_{idx_vn}", 0.12))
        tsh = float(tail_24.get(f"tail_shift_ns_{idx_vn}", 1.55))
        emg = compute_emg_gaussian_fit_shift(sig_med, tf, tsh, ts)
        emg_t0 = compute_emg_gaussian_fit_shift(math.hypot(sig_med, sig_cm_24), tf, tsh, ts)
        emg["delta_emg_t0_width_ps"] = emg_t0["delta_emg_ours_minus_quirk_ps"]
        emg["mu_quirk_root_poisson_t0_width_ps"] = emg_t0["mu_quirk_root_poisson_2ns_ps"]
        emg_contrib_ps = emg["delta_emg_ours_minus_quirk_ps"]

        explained_sum_ps = drift_ps + tw_contrib_ps + emg_contrib_ps
        residual_ps = obs_14799_ps - explained_sum_ps

        vetonu_decomp[pl] = {
            "obs_r14799_dCtot_gf_ps": obs_14799_ps,
            "med_2024_preCaloNu_dCtot_gf_ps": med_24pre_ps,
            "term1_single_run_drift_ps": drift_ps,
            "term2_tw_mip_contrib_ps": tw_contrib_ps,
            "tw_at_minmip_ps": tw_at_minmip_ps,
            "tw_at_75pc_ps": tw_at_75pc_ps,
            "tw_at_95pc_ps": tw_at_95pc_ps,
            "tw_band_63_150_mean_ps": tw_band_mean_ps,
            "term3_emg_tail_skew_ps": emg_contrib_ps,
            "emg_model_details": emg,
            "explained_sum_ps": explained_sum_ps,
            "residual_unexplained_ps": residual_ps,
        }

    # Attach r14799 and VetoNu 3-way decomposition columns to summary_rows for TSV completeness
    for srow in summary_rows:
        per = srow["period"]
        pl = srow["plane"]
        if per == "2024_preCaloNu" and pl in r14799_record:
            srow["r14799_dCtot_gf_ps"] = r14799_record[pl]["dCtot_gf_ns"] * 1000.0
        else:
            srow["r14799_dCtot_gf_ps"] = float("nan")
        if per == "2024_preCaloNu" and pl in vetonu_decomp:
            vd = vetonu_decomp[pl]
            srow["vn_drift_ps"] = vd["term1_single_run_drift_ps"]
            srow["vn_tw_mip_ps"] = vd["term2_tw_mip_contrib_ps"]
            srow["vn_emg_skew_ps"] = vd["term3_emg_tail_skew_ps"]
            srow["vn_resid_ps"] = vd["residual_unexplained_ps"]
        else:
            srow["vn_drift_ps"] = float("nan")
            srow["vn_tw_mip_ps"] = float("nan")
            srow["vn_emg_skew_ps"] = float("nan")
            srow["vn_resid_ps"] = float("nan")

    return {
        "n_common_runs": len(common_runs),
        "run_min": int(common_runs[0]) if common_runs else None,
        "run_max": int(common_runs[-1]) if common_runs else None,
        "summary_rows": summary_rows,
        "per_run_rows": per_run_rows,
        "outliers": outliers,
        "r14799_per_plane": {
            pl: {k: v for k, v in rec.items()} for pl, rec in r14799_record.items()
        },
        "r14799_vetonu_3way_decomposition": vetonu_decomp,
    }


# ---------------------------------------------------------------------------
# Level 4: Closed-Form WLS Leverage Proof, sigma(Q), 2022-2026 Stability, MC EIV
# ---------------------------------------------------------------------------

def build_spd_covariance_matrix(
    planes: Sequence[str],
    sigmas: np.ndarray,
    cov_model: Dict[str, Any],
    board_map: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """
    Build exact empirical SPD covariance matrix matching TimingCalibration.cxx:576-605.
    """
    m = len(planes)
    rho_st = min(max(float(cov_model.get("rho_same_station", 0.0)), 0.0), 0.95)
    rho_pl = min(max(float(cov_model.get("rho_same_plate", rho_st)), rho_st), 0.98)
    sig_board = max(0.0, float(cov_model.get("sigma_shared_board_ns", 0.0)))
    sig_trk = max(0.0, float(cov_model.get("sigma_track_extrap_ns", 0.0)))
    lz = max(0.05, float(cov_model.get("track_corr_length_m", 2.0)))
    sig_glob = max(0.0, float(cov_model.get("sigma_global_common_ns", 0.0)))

    if board_map is None:
        board_map = CHANNEL_BOARD_2024

    cov = np.zeros((m, m), dtype=np.float64)
    for i, pi in enumerate(planes):
        si = float(sigmas[i])
        for j, pj in enumerate(planes):
            sj = float(sigmas[j])
            c = 0.0
            if i == j:
                c += (1.0 - rho_pl) * si * si
            if CHANNEL_STATION[pi] == CHANNEL_STATION[pj]:
                c += rho_st * si * sj
            if CHANNEL_PLATE_GROUP[pi] == CHANNEL_PLATE_GROUP[pj]:
                c += (rho_pl - rho_st) * si * sj
            if sig_board > 0.0 and board_map.get(pi, 0) == board_map.get(pj, 0):
                c += sig_board * sig_board
            if sig_trk > 0.0:
                dz = abs(QUIRK_Z_METERS[pi] - QUIRK_Z_METERS[pj])
                c += (sig_trk * sig_trk) * math.exp(-dz / lz)
            if sig_glob > 0.0:
                c += sig_glob * sig_glob
            cov[i, j] = c

    eig_min = float(np.min(np.linalg.eigvalsh(cov)))
    if eig_min <= 0.0:
        raise AssertionError(f"SPD covariance matrix is not positive definite: min_eig={eig_min:.3e}")
    return cov


def compute_wls_intercept_weights(z_m: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact WLS linear regression T(z) = t0 + a*z (TimingCalibrationDeriveAlg.cxx:130-145).

    Returns:
      alpha: length-m vector such that t0_hat = alpha @ T  (sum(alpha)=1, sum(alpha*z)=0)
      beta:  length-m vector such that a_hat  = beta  @ T  (sum(beta)=0,  sum(beta*z)=1)
    """
    w = np.asarray(weights, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    s_w = float(np.sum(w))
    s_z = float(np.sum(w * z))
    s_zz = float(np.sum(w * z * z))
    denom = s_w * s_zz - s_z * s_z
    if denom <= 0.0:
        raise ValueError(f"Degenerate WLS normal matrix: denom={denom}")

    alpha = w * (s_zz - s_z * z) / denom
    beta = w * (s_w * z - s_z) / denom

    # Verify exact algebraic WLS identities
    if abs(float(np.sum(alpha)) - 1.0) > 1e-12 or abs(float(np.sum(alpha * z))) > 1e-12:
        raise AssertionError("WLS intercept weight identity failed")
    if abs(float(np.sum(beta))) > 1e-12 or abs(float(np.sum(beta * z)) - 1.0) > 1e-12:
        raise AssertionError("WLS slope weight identity failed")
    return alpha, beta


def compute_chi2_truncation_factors(
    z_m: np.ndarray,
    weights: np.ndarray,
    sigma_mat: np.ndarray,
    chi2_red_cut: float = 2.0,
    n_mc: int = 50000,
    seed: int = PERM_SEED,
    chi2_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute exact residual SD truncation factor kappa_i for the Quirk selection
    chi2 / ndof < 2.0 (TimingCalibrationDeriveAlg.cxx:625-640) on r_i = T1_i - t0_hat.

    `weights` defines the Step-2 intercept t0_step2 (r_i = T1_i - alpha(weights) @ T1);
    optional `chi2_weights` (defaulting to `weights`) defines the Step-2b chi2 speed fit
    (TimingCalibrationDeriveAlg.cxx:617-626 uses S2_final weights for chi2).

    Provides BOTH:
      1. Exact analytical incomplete-gamma formula (exact when Sigma = diag(1/w)):
           gamma_trunc = P(ndof/2 + 1, c/2) / P(ndof/2, c/2),  c = chi2_red_cut * ndof
           Var(r_i | chi2<=c) = gamma_trunc * Var(T1_i - t0_hat - a_hat*z_i) + z_i^2 * Var(a_hat)
      2. Exact deterministic multivariate-normal MC for general SPD Sigma and arbitrary (weights, chi2_weights).
    """
    m = len(z_m)
    ndof = m - 2
    if ndof <= 0:
        return {
            "ndof": ndof,
            "gamma_trunc_analytic": 1.0,
            "kappa_analytic": np.ones(m, dtype=np.float64),
            "kappa_mc": np.ones(m, dtype=np.float64),
            "pass_frac_analytic": 1.0,
            "pass_frac_mc": 1.0,
        }

    w_chi2 = weights if chi2_weights is None else np.asarray(chi2_weights, dtype=np.float64)
    c_cut = chi2_red_cut * ndof
    pass_frac_an = float(gammainc(0.5 * ndof, 0.5 * c_cut))
    gamma_trunc = float(gammainc(0.5 * ndof + 1.0, 0.5 * c_cut) / pass_frac_an)

    alpha, beta = compute_wls_intercept_weights(z_m, weights)
    alpha_c, beta_c = compute_wls_intercept_weights(z_m, w_chi2)
    # Projection matrices for r_quirk = (I - 1 alpha^T) T  and  e_wls_chi2 = (I - 1 alpha_c^T - z beta_c^T) T
    eye_m = np.eye(m, dtype=np.float64)
    p_quirk = eye_m - np.outer(np.ones(m), alpha)
    p_wls = p_quirk - np.outer(z_m, beta)
    p_wls_chi2 = eye_m - np.outer(np.ones(m), alpha_c) - np.outer(z_m, beta_c)
    p_slope = np.outer(z_m, beta)

    var_quirk = np.diag(p_quirk @ sigma_mat @ p_quirk.T)
    var_wls = np.diag(p_wls @ sigma_mat @ p_wls.T)
    var_slope = np.diag(p_slope @ sigma_mat @ p_slope.T)
    # Under Sigma = W^{-1}, Cov(e_wls, a_hat) == 0 identically, so var_quirk == var_wls + var_slope.
    # For general SPD Sigma, scale the residual subspace component by gamma_trunc:
    var_trunc_an = np.maximum(1e-18, var_quirk - (1.0 - gamma_trunc) * var_wls)
    kappa_an = np.sqrt(var_trunc_an / np.maximum(1e-18, var_quirk))

    # Deterministic MC verification with exact WLS chi2 cut on general Sigma
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(sigma_mat)
    z_std = rng.standard_normal((m, n_mc))
    t_sim = chol @ z_std  # (m, n_mc)
    r_quirk_sim = p_quirk @ t_sim
    # Note: e_wls on (r_quirk_sim) equals e_wls on t_sim because subtracting a constant t0
    # shifts the intercept only and leaves WLS residuals invariant!
    e_wls_sim = p_wls_chi2 @ t_sim
    chi2_sim = np.sum(w_chi2[:, None] * (e_wls_sim ** 2), axis=0)
    keep = chi2_sim <= c_cut
    pass_frac_mc = float(np.mean(keep))
    var_all_mc = np.var(r_quirk_sim, axis=1)
    var_keep_mc = np.var(r_quirk_sim[:, keep], axis=1)
    kappa_mc = np.sqrt(var_keep_mc / np.maximum(1e-18, var_all_mc))

    return {
        "ndof": ndof,
        "gamma_trunc_analytic": gamma_trunc,
        "sqrt_gamma_trunc": math.sqrt(gamma_trunc),
        "kappa_analytic": kappa_an,
        "kappa_mc": kappa_mc,
        "pass_frac_analytic": pass_frac_an,
        "pass_frac_mc": pass_frac_mc,
        "var_quirk": var_quirk,
        "var_wls": var_wls,
        "var_slope": var_slope,
    }


def compute_level4_wls_leverage(
    tof_period: Dict[str, Any],
    quirk_planes: Dict[str, Dict[str, Any]],
    mc_calib: Dict[str, Any],
    period: str = "2024_preCaloNu",
) -> Dict[str, Any]:
    """
    Level 4.1: Exact closed-form WLS leverage resolution proof comparing our intrinsic
    sigma_2d vs Quirk's self-inclusive SD across all active planes in `period`.
    """
    active_planes = [
        p for p in OVERLAP_PLANES
        if p in tof_period["channels"]
        and p in quirk_planes
        and np.any(np.isfinite(quirk_planes[p]["SD"]))
    ]
    m = len(active_planes)
    z_m = np.array([QUIRK_Z_METERS[p] for p in active_planes], dtype=np.float64)

    sigma_ours = np.zeros(m, dtype=np.float64)
    sd_quirk = np.zeros(m, dtype=np.float64)
    for i, pl in enumerate(active_planes):
        s_12 = np.asarray(tof_period["channels"][pl]["sigma_2d"], dtype=np.float64).reshape(12, 12)
        s_regrid = regrid_ours_to_quirk(s_12, pl, method="overlap")
        q_sd = quirk_planes[pl]["SD"]
        valid = np.isfinite(s_regrid) & np.isfinite(q_sd)
        sigma_ours[i] = float(np.median(s_regrid[valid]))
        sd_quirk[i] = float(np.median(q_sd[valid]))

    # Primary weights w_j = 1 / sigma_j^2 (intrinsic sigma_2d cell medians)
    w_int = 1.0 / (sigma_ours ** 2)
    alpha_int, beta_int = compute_wls_intercept_weights(z_m, w_int)

    # Secondary weights w_j = 1 / (sigma_j^2 + sigma_cm^2) matching Step-2 S2 weights
    # (TimingCalibrationDeriveAlg.cxx:568 where S2 is fitted on T1 before t0 subtraction)
    sigma_cm = float(
        mc_calib.get("period_common_mode", {}).get(period, {}).get("sigma_common_ns", 0.22325)
    )
    w_s2 = 1.0 / (sigma_ours ** 2 + sigma_cm ** 2)
    alpha_s2, _ = compute_wls_intercept_weights(z_m, w_s2)

    # Independent & full empirical SPD covariance matrices
    cov_indep = np.diag(sigma_ours ** 2)
    cov_model = mc_calib.get("covariance_model", {}).get(period, tof_period.get("covariance_model", {}))
    cov_spd = build_spd_covariance_matrix(active_planes, sigma_ours, cov_model)

    # Explicit closed-form algebraic evaluation + common-mode cancellation proof
    p_quirk_int = np.eye(m) - np.outer(np.ones(m), alpha_int)
    var_indep_closed = np.array(
        [
            sigma_ours[i] ** 2 * (1.0 - 2.0 * alpha_int[i])
            + float(np.sum((alpha_int ** 2) * (sigma_ours ** 2)))
            for i in range(m)
        ],
        dtype=np.float64,
    )
    var_indep_mat = np.diag(p_quirk_int @ cov_indep @ p_quirk_int.T)
    if float(np.max(np.abs(var_indep_closed - var_indep_mat))) > 1e-14:
        raise AssertionError("Closed-form independent WLS variance disagrees with matrix form")

    var_spd_mat = np.diag(p_quirk_int @ cov_spd @ p_quirk_int.T)

    # Verify exact common-mode invariance: adding sigma_cm^2 * 1 1^T vanishes identically!
    cm_rank1 = (sigma_cm ** 2) * np.ones((m, m), dtype=np.float64)
    cm_cancel_indep = float(
        np.max(np.abs(np.diag(p_quirk_int @ (cov_indep + cm_rank1) @ p_quirk_int.T) - var_indep_mat))
    )
    cm_cancel_spd = float(
        np.max(np.abs(np.diag(p_quirk_int @ (cov_spd + cm_rank1) @ p_quirk_int.T) - var_spd_mat))
    )
    if cm_cancel_indep > 1e-14 or cm_cancel_spd > 1e-14:
        raise AssertionError(
            f"Common-mode cancellation identity failed: {cm_cancel_indep:.3e}, {cm_cancel_spd:.3e}"
        )

    # Truncated chi2/ndof < 2.0 factors
    trunc_indep = compute_chi2_truncation_factors(
        z_m, w_int, cov_indep, chi2_red_cut=2.0, n_mc=50000, seed=PERM_SEED
    )
    trunc_spd = compute_chi2_truncation_factors(
        z_m, w_int, cov_spd, chi2_red_cut=2.0, n_mc=50000, seed=PERM_SEED + 1
    )

    sd_pred_indep_notrunc = np.sqrt(var_indep_closed)
    sd_pred_spd_notrunc = np.sqrt(var_spd_mat)
    sd_pred_indep = sd_pred_indep_notrunc * trunc_indep["kappa_analytic"]
    sd_pred_spd = sd_pred_spd_notrunc * trunc_spd["kappa_mc"]

    # Also evaluate realistic per-event single-Timing-bar (m-1=9) + S2-weights cross-check
    # (Each muon crosses either Timing01 OR Timing23, not both simultaneously)
    sd_pred_9ch_s2_spd = np.zeros(m, dtype=np.float64)
    if "Timing01" in active_planes and "Timing23" in active_planes:
        idx_t01 = active_planes.index("Timing01")
        idx_t23 = active_planes.index("Timing23")
        accum = np.zeros(m, dtype=np.float64)
        counts = np.zeros(m, dtype=np.float64)
        for drop_idx, seed_off in ((idx_t23, 11), (idx_t01, 12)):
            keep_idx = [k for k in range(m) if k != drop_idx]
            z_sub = z_m[keep_idx]
            w_sub = w_s2[keep_idx]
            c_sub = cov_spd[np.ix_(keep_idx, keep_idx)]
            a_sub, _ = compute_wls_intercept_weights(z_sub, w_sub)
            p_sub = np.eye(len(keep_idx)) - np.outer(np.ones(len(keep_idx)), a_sub)
            v_sub = np.diag(p_sub @ c_sub @ p_sub.T)
            # Note: in TimingCalibrationDeriveAlg.cxx:568-575, t0_step2 uses w_s2 (w_sub),
            # whereas lines 617-626 evaluate chi2/ndof using S2_final weights (~1/v_sub).
            w_s2_final = 1.0 / np.maximum(1e-6, v_sub)
            tr_sub = compute_chi2_truncation_factors(
                z_sub,
                w_sub,
                c_sub,
                chi2_red_cut=2.0,
                n_mc=50000,
                seed=PERM_SEED + seed_off,
                chi2_weights=w_s2_final,
            )
            sd_sub = np.sqrt(v_sub) * tr_sub["kappa_mc"]
            for loc_i, glob_i in enumerate(keep_idx):
                accum[glob_i] += sd_sub[loc_i]
                counts[glob_i] += 1.0
        sd_pred_9ch_s2_spd = accum / np.maximum(1.0, counts)
    else:
        sd_pred_9ch_s2_spd = sd_pred_spd.copy()

    rows: List[Dict[str, Any]] = []
    for i, pl in enumerate(active_planes):
        diff_obs_ps = (sigma_ours[i] - sd_quirk[i]) * 1000.0
        diff_pred_indep_ps = (sigma_ours[i] - sd_pred_indep[i]) * 1000.0
        diff_pred_spd_ps = (sigma_ours[i] - sd_pred_spd[i]) * 1000.0
        diff_pred_spd_notrunc_ps = (sigma_ours[i] - sd_pred_spd_notrunc[i]) * 1000.0
        resid_indep_ps = (sd_pred_indep[i] - sd_quirk[i]) * 1000.0
        resid_spd_ps = (sd_pred_spd[i] - sd_quirk[i]) * 1000.0
        resid_spd_notrunc_ps = (sd_pred_spd_notrunc[i] - sd_quirk[i]) * 1000.0
        resid_9ch_s2_ps = (sd_pred_9ch_s2_spd[i] - sd_quirk[i]) * 1000.0
        rows.append(
            {
                "plane": pl,
                "z_m": float(z_m[i]),
                "sigma_ours_ns": float(sigma_ours[i]),
                "SD_quirk_ns": float(sd_quirk[i]),
                "diff_obs_ps": float(diff_obs_ps),
                "alpha_i": float(alpha_int[i]),
                "alpha_s2_i": float(alpha_s2[i]),
                "kappa_chi2_indep": float(trunc_indep["kappa_analytic"][i]),
                "kappa_chi2_spd": float(trunc_spd["kappa_mc"][i]),
                "SD_pred_indep_notrunc_ns": float(sd_pred_indep_notrunc[i]),
                "SD_pred_spd_notrunc_ns": float(sd_pred_spd_notrunc[i]),
                "SD_pred_indep_ns": float(sd_pred_indep[i]),
                "SD_pred_spd_ns": float(sd_pred_spd[i]),
                "SD_pred_9ch_s2_spd_ns": float(sd_pred_9ch_s2_spd[i]),
                "diff_pred_indep_ps": float(diff_pred_indep_ps),
                "diff_pred_spd_ps": float(diff_pred_spd_ps),
                "diff_pred_spd_notrunc_ps": float(diff_pred_spd_notrunc_ps),
                "resid_indep_ps": float(resid_indep_ps),
                "resid_spd_ps": float(resid_spd_ps),
                "resid_spd_notrunc_ps": float(resid_spd_notrunc_ps),
                "resid_9ch_s2_ps": float(resid_9ch_s2_ps),
            }
        )

    raw_rms_ps = float(np.sqrt(np.mean(((sigma_ours - sd_quirk) * 1000.0) ** 2)))
    rms_indep_ps = float(np.sqrt(np.mean(((sd_pred_indep - sd_quirk) * 1000.0) ** 2)))
    rms_spd_ps = float(np.sqrt(np.mean(((sd_pred_spd - sd_quirk) * 1000.0) ** 2)))
    rms_spd_notrunc_ps = float(np.sqrt(np.mean(((sd_pred_spd_notrunc - sd_quirk) * 1000.0) ** 2)))
    rms_9ch_s2_ps = float(np.sqrt(np.mean(((sd_pred_9ch_s2_spd - sd_quirk) * 1000.0) ** 2)))

    return {
        "period": period,
        "n_planes": m,
        "sigma_common_ns": sigma_cm,
        "cm_cancel_max_err_indep": cm_cancel_indep,
        "cm_cancel_max_err_spd": cm_cancel_spd,
        "gamma_trunc_analytic": trunc_indep["gamma_trunc_analytic"],
        "pass_frac_analytic": trunc_indep["pass_frac_analytic"],
        "pass_frac_mc_spd": trunc_spd["pass_frac_mc"],
        "raw_sigma_minus_SD_rms_ps": raw_rms_ps,
        "pred_indep_resid_rms_ps": rms_indep_ps,
        "pred_spd_resid_rms_ps": rms_spd_ps,
        "pred_spd_notrunc_resid_rms_ps": rms_spd_notrunc_ps,
        "pred_9ch_s2_spd_resid_rms_ps": rms_9ch_s2_ps,
        "chi2_desync_note": (
            "TimingCalibrationDeriveAlg.cxx:626,634 push_back(redchi2) only for D_evt.size()>=3 "
            "indexed by red_chi2_step2b[i] desynchronizes after the first <3-hit event, making "
            "Quirk's effective chi2 truncation kappa ~ 1.0 (untruncated SPD)."
        ),
        "rows": rows,
    }


def eval_ours_sigma_q_cell(
    amp_a: np.ndarray,
    power_a: np.ndarray,
    floor_c: np.ndarray,
    sigma_2d: np.ndarray,
    has_pl: np.ndarray,
    q_pc: float,
    is_vetonu: bool,
) -> np.ndarray:
    """Exact replica of TimingCalibration.cxx:1883-1896 sigma(Q) evaluation."""
    if q_pc > 1.0 and math.isfinite(q_pc):
        pl = amp_a * (q_pc ** (-power_a))
        sig_pl = np.sqrt(pl * pl + floor_c * floor_c)
        sig = np.where(has_pl, sig_pl, sigma_2d)
    else:
        sig = sigma_2d.copy()
    if is_vetonu:
        sig = np.maximum(sig, 0.82 * sigma_2d)
    return sig


def compute_level4_sigma_vs_q(
    tof_period: Dict[str, Any],
    quirk_planes: Dict[str, Dict[str, Any]],
    q_multipliers: Sequence[float] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0),
) -> List[Dict[str, Any]]:
    """Compare evaluated sigma(Q) curves at 0.5..4.0 x minMip across all 10 planes."""
    rows: List[Dict[str, Any]] = []
    for pl in OVERLAP_PLANES:
        if pl not in tof_period["channels"] or pl not in quirk_planes:
            continue
        ch_d = tof_period["channels"][pl]
        amp_12 = np.asarray(ch_d["amp_a"], dtype=np.float64).reshape(12, 12)
        pow_12 = np.asarray(ch_d["power_a"], dtype=np.float64).reshape(12, 12)
        flr_12 = np.asarray(ch_d["floor_c"], dtype=np.float64).reshape(12, 12)
        s2d_12 = np.asarray(ch_d["sigma_2d"], dtype=np.float64).reshape(12, 12)
        hpl_12 = np.asarray(ch_d["has_power_law"], dtype=bool).reshape(12, 12)

        s2d_q = regrid_ours_to_quirk(s2d_12, pl, method="overlap")
        q_sda = quirk_planes[pl]["SD_A"]
        q_sde = quirk_planes[pl]["SD_a"]
        valid = np.isfinite(q_sda) & (q_sda > 0.0) & np.isfinite(q_sde) & np.isfinite(s2d_q)
        n_valid = int(np.sum(valid))
        min_mip = QUIRK_MIN_MIP_PC[pl]
        is_vn = pl in ("VetoNu0", "VetoNu1")

        for mult in q_multipliers:
            q_pc = min_mip * float(mult)
            if n_valid == 0:
                rows.append(
                    {
                        "plane": pl,
                        "q_mult_minMip": float(mult),
                        "q_pC": q_pc,
                        "is_sub_mip": bool(mult < 1.0),
                        "n_valid_cells": 0,
                        "sigma_ours_med_ns": float("nan"),
                        "sigma_quirk_med_ns": float("nan"),
                        "diff_ours_minus_quirk_ps": float("nan"),
                        "ratio_ours_over_quirk": float("nan"),
                        "vetonu_floor_active_frac": float("nan"),
                    }
                )
                continue

            # Evaluate nonlinear sigma(Q) on native 12x12 cells first, then regrid onto Quirk grid
            s_ours_12 = eval_ours_sigma_q_cell(amp_12, pow_12, flr_12, s2d_12, hpl_12, q_pc, is_vn)
            s_ours_12_nf = eval_ours_sigma_q_cell(amp_12, pow_12, flr_12, s2d_12, hpl_12, q_pc, False)
            s_ours_all = regrid_ours_to_quirk(s_ours_12, pl, method="overlap")
            s_ours_nofloor = regrid_ours_to_quirk(s_ours_12_nf, pl, method="overlap")
            floor_frac = (
                float(np.mean(s_ours_all[valid] > s_ours_nofloor[valid] + 1e-12)) if is_vn else 0.0
            )
            s_quirk_all = q_sda * (q_pc ** (-q_sde))

            med_o = float(np.median(s_ours_all[valid]))
            med_q = float(np.median(s_quirk_all[valid]))
            rows.append(
                {
                    "plane": pl,
                    "q_mult_minMip": float(mult),
                    "q_pC": q_pc,
                    "is_sub_mip": bool(mult < 1.0),
                    "n_valid_cells": n_valid,
                    "sigma_ours_med_ns": med_o,
                    "sigma_quirk_med_ns": med_q,
                    "diff_ours_minus_quirk_ps": (med_o - med_q) * 1000.0,
                    "ratio_ours_over_quirk": med_o / med_q if med_q > 0.0 else float("nan"),
                    "vetonu_floor_active_frac": floor_frac,
                }
            )
    return rows


def compute_longitudinal_2022_2026(tof_maps_ours: Dict[str, Any]) -> Dict[str, Any]:
    """Track planar slopes (gx, gy), v_eff, phi_PMT, and sigma_2d across all 7 periods x 14 channels."""
    rows: List[Dict[str, Any]] = []
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for per in ALL_7_PERIODS:
        if per not in tof_maps_ours["periods"]:
            continue
        p_ch = tof_maps_ours["periods"][per]["channels"]
        for ch in ALL_14_PLANES:
            if ch not in p_ch:
                continue
            t_12 = np.asarray(p_ch[ch]["t_bar"], dtype=np.float64).reshape(12, 12)
            s_12 = np.asarray(p_ch[ch]["sigma_2d"], dtype=np.float64).reshape(12, 12)

            if ch == "Timing01":
                ix_s, iy_s = slice(1, 11), slice(1, 7)  # y in [-125, +25] active bar
            elif ch == "Timing23":
                ix_s, iy_s = slice(1, 11), slice(6, 11)  # y in [0, +125] active bar
            else:
                ix_s, iy_s = slice(1, 11), slice(1, 11)

            sub_t = t_12[ix_s, iy_s]
            sub_s = s_12[ix_s, iy_s]
            xx, yy = np.meshgrid(OURS_CENTERS_MM[ix_s], OURS_CENTERS_MM[iy_s], indexing="ij")
            grad = fit_planar_gradient(sub_t.ravel(), xx.ravel(), yy.ravel())
            rec = {
                "record_type": "data_period",
                "period_or_mc": per,
                "plane": ch,
                "gx_ns_per_10cm": grad["gx_ns_per_10cm"],
                "gy_ns_per_10cm": grad["gy_ns_per_10cm"],
                "v_eff_mm_per_ns": grad["v_eff_mm_per_ns"],
                "phi_pmt_deg": grad["phi_pmt_deg"],
                "t_span_ns": float(np.max(sub_t) - np.min(sub_t)),
                "sigma_2d_med_ns": float(np.median(sub_s)),
                "notes": "upgrade_channel" if ch in ("Preshower2", "Preshower3", "Muon0", "Muon1") else "core_channel",
            }
            rows.append(rec)
            by_key[(per, ch)] = rec

    # Explicitly quantify 2024_preCaloNu -> 2025 VetoNu0/1 gradient & 2D shape shift
    vetonu_2024_2025_shift: Dict[str, Any] = {}
    for ch in ("VetoNu0", "VetoNu1"):
        r24 = by_key.get(("2024_preCaloNu", ch))
        r25 = by_key.get(("2025", ch))
        if r24 and r25:
            t24 = np.asarray(
                tof_maps_ours["periods"]["2024_preCaloNu"]["channels"][ch]["t_bar"], dtype=np.float64
            ).reshape(12, 12)[1:11, 1:11]
            t25 = np.asarray(
                tof_maps_ours["periods"]["2025"]["channels"][ch]["t_bar"], dtype=np.float64
            ).reshape(12, 12)[1:11, 1:11]
            dt_shape = (t25 - float(np.mean(t25))) - (t24 - float(np.mean(t24)))
            vetonu_2024_2025_shift[ch] = {
                "gx_2024_ns_per_10cm": r24["gx_ns_per_10cm"],
                "gx_2025_ns_per_10cm": r25["gx_ns_per_10cm"],
                "dgx_2025_minus_2024_ps_per_10cm": (r25["gx_ns_per_10cm"] - r24["gx_ns_per_10cm"]) * 1000.0,
                "gy_2024_ns_per_10cm": r24["gy_ns_per_10cm"],
                "gy_2025_ns_per_10cm": r25["gy_ns_per_10cm"],
                "dgy_2025_minus_2024_ps_per_10cm": (r25["gy_ns_per_10cm"] - r24["gy_ns_per_10cm"]) * 1000.0,
                "dphi_pmt_deg": r25["phi_pmt_deg"] - r24["phi_pmt_deg"],
                "cRMS_2025_vs_2024pre_ps": float(np.sqrt(np.mean(dt_shape ** 2))) * 1000.0,
                "cMax_2025_vs_2024pre_ps": float(np.max(np.abs(dt_shape))) * 1000.0,
            }

    return {
        "rows": rows,
        "vetonu_2024_to_2025_shift": vetonu_2024_2025_shift,
    }


def compute_mc_3way_and_fluka_eiv(
    quirk_mc_db: Dict[str, Dict[str, Any]],
    quirk_mc_ref_db: Dict[str, float],
    mc_calib: Dict[str, Any],
    json_mc_2024_path: str,
    json_mc_stale_path: str,
    ref_mc_json_path: str,
    fluka_dir: Optional[str],
    skip_fluka: bool = False,
) -> Dict[str, Any]:
    """
    Level 4.4: 3-Way MC Comparison (OFLP200 / scint_time_map_mc_2024.json vs stale
    scint_time_map_mc.json 1/2300 bug vs our mc_timing_calib.json) + direct 1-core
    FLUKA V6 Preshower multiple-scattering EIV verification.
    """
    mc_2024_json = load_quirk_standalone_json(json_mc_2024_path)
    mc_stale_json = load_quirk_standalone_json(json_mc_stale_path)
    with open(ref_mc_json_path, "r", encoding="utf-8") as fin:
        ref_mc_json = json.load(fin)

    # Check OFLP200 DB vs scint_time_map_mc_2024.json parity
    mc_db_vs_json_max_t_diff = 0.0
    for pl in OVERLAP_PLANES:
        t_db = quirk_mc_db[pl]["T"]
        t_js = mc_2024_json[pl]["T"]
        fin = np.isfinite(t_db) & np.isfinite(t_js)
        if np.any(fin):
            mc_db_vs_json_max_t_diff = max(
                mc_db_vs_json_max_t_diff, float(np.max(np.abs(t_db[fin] - t_js[fin])))
            )
    mc_ref_max_diff = max(
        abs(float(quirk_mc_ref_db[pl]) - float(ref_mc_json[pl]))
        for pl in OVERLAP_PLANES
        if pl in ref_mc_json and math.isfinite(quirk_mc_ref_db.get(pl, float("nan")))
    )

    mc_rows: List[Dict[str, Any]] = []
    # Extract slopes for all 3 sources on Preshower0/1
    for pl in ("Preshower0", "Preshower1"):
        grid = quirk_grid_arrays(pl)
        xx, yy = np.meshgrid(grid["x_centers"], grid["y_centers"], indexing="ij")
        g_db = fit_planar_gradient(quirk_mc_db[pl]["T"].ravel(), xx.ravel(), yy.ravel())
        g_stale = fit_planar_gradient(mc_stale_json[pl]["T"].ravel(), xx.ravel(), yy.ravel())
        mc_rows.append(
            {
                "record_type": "mc_comparison",
                "period_or_mc": "Quirk_OFLP200_and_mc2024_json",
                "plane": pl,
                "gx_ns_per_10cm": g_db["gx_ns_per_10cm"],
                "gy_ns_per_10cm": g_db["gy_ns_per_10cm"],
                "v_eff_mm_per_ns": g_db["v_eff_mm_per_ns"],
                "phi_pmt_deg": g_db["phi_pmt_deg"],
                "t_span_ns": float(np.nanmax(quirk_mc_db[pl]["T"]) - np.nanmin(quirk_mc_db[pl]["T"])),
                "sigma_2d_med_ns": float(np.nanmedian(quirk_mc_db[pl]["SD"])),
                "notes": "true_digitizer_-y/230",
            }
        )
        mc_rows.append(
            {
                "record_type": "mc_comparison",
                "period_or_mc": "Quirk_stale_mc_json_git_bug",
                "plane": pl,
                "gx_ns_per_10cm": g_stale["gx_ns_per_10cm"],
                "gy_ns_per_10cm": g_stale["gy_ns_per_10cm"],
                "v_eff_mm_per_ns": g_stale["v_eff_mm_per_ns"],
                "phi_pmt_deg": g_stale["phi_pmt_deg"],
                "t_span_ns": float(np.nanmax(mc_stale_json[pl]["T"]) - np.nanmin(mc_stale_json[pl]["T"])),
                "sigma_2d_med_ns": float("nan"),
                "notes": "stale_10x_bug_-y/2300",
            }
        )
        for fam in ("fluka_mc24", "genie_2024_noCaloNu", "genie_2024_CaloNu"):
            if fam in mc_calib.get("families", {}):
                ch_m = mc_calib["families"][fam]["channels"][pl]
                sx = float(ch_m.get("slope_x_ns_per_mm", 0.0))
                sy = float(ch_m.get("slope_y_ns_per_mm", 0.0))
                gn = math.hypot(sx, sy)
                mc_rows.append(
                    {
                        "record_type": "mc_comparison",
                        "period_or_mc": f"Ours_{fam}",
                        "plane": pl,
                        "gx_ns_per_10cm": sx * 100.0,
                        "gy_ns_per_10cm": sy * 100.0,
                        "v_eff_mm_per_ns": (1.0 / gn) if gn > 1e-12 else float("nan"),
                        "phi_pmt_deg": math.degrees(math.atan2(-sy, -sx)) if gn > 1e-12 else float("nan"),
                        "t_span_ns": abs(sy) * 225.0,
                        "sigma_2d_med_ns": float(ch_m.get("floor_c", float("nan"))),
                        "notes": "empirical_reconstructed_EIV_slope",
                    }
                )

    fluka_eiv: Dict[str, Any] = {"executed": False}
    if not skip_fluka and fluka_dir and uproot is not None:
        fluka_files = sorted(glob.glob(os.path.join(fluka_dir, "*_vault_fluka.root")))
        if fluka_files:
            fluka_eiv = _run_fluka_v6_preshower_eiv_test(fluka_files, mc_calib)

    return {
        "oflp200_vs_mc2024_json_max_t_diff_ns": mc_db_vs_json_max_t_diff,
        "oflp200_vs_ref_mc_json_max_diff_ns": mc_ref_max_diff,
        "mc_rows": mc_rows,
        "fluka_v6_eiv_test": fluka_eiv,
    }


def _run_fluka_v6_preshower_eiv_test(
    fluka_files: Sequence[str], mc_calib: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Direct 1-core uproot test on unblinded FLUKA V6 (fluka_mc24 runs 210010..210099)
    measuring Preshower0/1 residual RMS and residual y-slope under:
      - uncorrected (slope = 0)
      - stale Quirk bug (-1/2300 ns/mm)
      - Quirk OFLP200 true digitizer (-1/230 ns/mm)
      - Ours mc_timing_calib.json fluka_mc24 empirical EIV slope (-0.004041 / -0.004126 ns/mm)
    Plus low-pz (< 200 GeV) vs high-pz (>= 200 GeV) momentum split proving tungsten MS EIV.
    """
    fam_ch = mc_calib["families"]["fluka_mc24"]["channels"]
    ref_v20 = float(fam_ch["Veto20"]["t_mc_ref"])
    ref_v21 = float(fam_ch["Veto21"]["t_mc_ref"])
    ref_ps0 = float(fam_ch["Preshower0"]["t_mc_ref"])
    ref_ps1 = float(fam_ch["Preshower1"]["t_mc_ref"])
    slope_ours = {
        "Preshower0": float(fam_ch["Preshower0"]["slope_y_ns_per_mm"]),
        "Preshower1": float(fam_ch["Preshower1"]["slope_y_ns_per_mm"]),
    }

    branches = [
        "run",
        "lead_pz0_gev",
        "valid_pos_mask",
        "trk_x",
        "trk_y",
        "pmt_status",
        "pmt_loc",
        "pmt_q_raw",
    ]
    dt_lists: Dict[str, List[np.ndarray]] = {"Preshower0": [], "Preshower1": []}
    y_lists: Dict[str, List[np.ndarray]] = {"Preshower0": [], "Preshower1": []}
    pz_lists: Dict[str, List[np.ndarray]] = {"Preshower0": [], "Preshower1": []}
    n_files_read = 0
    n_mc24_total = 0

    for fp in fluka_files:
        with uproot.open(fp) as f:
            if "vault_v6_fluka_mc" not in f:
                continue
            tree = f["vault_v6_fluka_mc"]
            arr = tree.arrays(branches, library="np")
            n_files_read += 1

        run = arr["run"]
        mc24 = (run >= 210010) & (run < 210100)
        if not np.any(mc24):
            continue
        n_mc24_total += int(np.sum(mc24))

        st = arr["pmt_status"][mc24]
        loc = arr["pmt_loc"][mc24]
        qraw = arr["pmt_q_raw"][mc24]
        tx = arr["trk_x"][mc24]
        ty = arr["trk_y"][mc24]
        vmask = arr["valid_pos_mask"][mc24]
        pz = arr["lead_pz0_gev"][mc24]

        # Good Veto20 (slot 4) & Veto21 (slot 5) reference (zero true spatial slope in MC)
        ok_v20 = ((st[:, 4] & ~512) == 0) & (st[:, 4] >= 0) & (qraw[:, 4] > 59.2) & np.isfinite(loc[:, 4])
        ok_v21 = ((st[:, 5] & ~512) == 0) & (st[:, 5] >= 0) & (qraw[:, 5] > 57.0) & np.isfinite(loc[:, 5])
        ok_ref = ok_v20 & ok_v21
        t_ref = 0.5 * ((loc[:, 4] - ref_v20) + (loc[:, 5] - ref_v21))

        for pl, pmt_idx, trk_idx, ref_ps, q_cut in (
            ("Preshower0", 10, 4, ref_ps0, 3.50),
            ("Preshower1", 11, 5, ref_ps1, 3.12),
        ):
            ok_pos = (
                ((vmask & (1 << trk_idx)) != 0)
                & np.isfinite(tx[:, trk_idx])
                & np.isfinite(ty[:, trk_idx])
                & (np.abs(tx[:, trk_idx]) <= 125.0)
                & (np.abs(ty[:, trk_idx]) <= 125.0)
            )
            ok_ps = (
                ok_ref
                & ok_pos
                & ((st[:, pmt_idx] & ~512) == 0)
                & (st[:, pmt_idx] >= 0)
                & (qraw[:, pmt_idx] > q_cut)
                & np.isfinite(loc[:, pmt_idx])
            )
            if not np.any(ok_ps):
                continue
            dt_raw = (loc[ok_ps, pmt_idx] - ref_ps) - t_ref[ok_ps]
            y_val = ty[ok_ps, trk_idx]
            # Coarse physical window |dt_raw - (-y/230)| < 2.5 ns removes catastrophic fit outliers
            in_win = np.abs(dt_raw - (-y_val / 230.0)) < 2.5
            if np.any(in_win):
                dt_lists[pl].append(dt_raw[in_win].astype(np.float64))
                y_lists[pl].append(y_val[in_win].astype(np.float64))
                pz_lists[pl].append(pz[ok_ps][in_win].astype(np.float64))

    def _fit_trimmed_slope(y_arr: np.ndarray, dt_arr: np.ndarray) -> Tuple[float, float]:
        # 3-iteration 3-sigma trimmed OLS slope
        mask = np.ones(len(y_arr), dtype=bool)
        slope, intercept = 0.0, 0.0
        for _ in range(3):
            ys, ds = y_arr[mask], dt_arr[mask]
            if len(ys) < 20:
                break
            ym, dm = float(np.mean(ys)), float(np.mean(ds))
            var_y = float(np.mean((ys - ym) ** 2))
            if var_y <= 0.0:
                break
            slope = float(np.mean((ys - ym) * (ds - dm))) / var_y
            intercept = dm - slope * ym
            res = ds - (intercept + slope * ys)
            iqr = float(np.percentile(res, 75) - np.percentile(res, 25))
            sig = max(0.05, iqr / 1.34898)
            mask = np.abs(dt_arr - (intercept + slope * y_arr)) < 3.0 * sig
        # Standard error on slope
        ys, ds = y_arr[mask], dt_arr[mask]
        res = ds - (intercept + slope * ys)
        s2 = float(np.var(res))
        se = math.sqrt(s2 / max(1e-12, float(np.sum((ys - np.mean(ys)) ** 2))))
        return float(slope), float(se)

    results: Dict[str, Any] = {
        "executed": True,
        "n_files_read": n_files_read,
        "n_fluka_mc24_rows": n_mc24_total,
        "planes": {},
    }

    y_bin_edges = np.linspace(-125.0, 125.0, 11)
    y_bin_centers = 0.5 * (y_bin_edges[:-1] + y_bin_edges[1:])

    for pl in ("Preshower0", "Preshower1"):
        if not dt_lists[pl]:
            continue
        dt_all = np.concatenate(dt_lists[pl])
        y_all = np.concatenate(y_lists[pl])
        pz_all = np.concatenate(pz_lists[pl])

        emp_slope, emp_slope_err = _fit_trimmed_slope(y_all, dt_all)
        attenuation_pct = 100.0 * (1.0 - emp_slope / (-1.0 / 230.0))

        # Low-pz vs High-pz multiple-scattering EIV test
        m_lo = pz_all < 200.0
        m_hi = pz_all >= 200.0
        s_lo, se_lo = _fit_trimmed_slope(y_all[m_lo], dt_all[m_lo]) if np.sum(m_lo) > 50 else (float("nan"), float("nan"))
        s_hi, se_hi = _fit_trimmed_slope(y_all[m_hi], dt_all[m_hi]) if np.sum(m_hi) > 50 else (float("nan"), float("nan"))

        candidates = {
            "uncorrected_0": 0.0,
            "quirk_stale_bug_1_over_2300": -1.0 / 2300.0,
            "quirk_oflp200_1_over_230": -1.0 / 230.0,
            "ours_mc_timing_calib": slope_ours[pl],
            "fluka_v6_empirical_fit": emp_slope,
        }
        eval_models: Dict[str, Any] = {}
        for name, sl in candidates.items():
            res = dt_all - sl * y_all
            res = res - float(np.median(res))
            core = np.abs(res) < 1.5
            r_core = res[core]
            rms_ps = float(np.sqrt(np.mean(r_core ** 2))) * 1000.0
            iqr_sig_ps = float(np.percentile(r_core, 75) - np.percentile(r_core, 25)) / 1.34898 * 1000.0
            # Edge bias: mean(res | y > 75) - mean(res | y < -75)
            pos_e = r_core[y_all[core] > 75.0]
            neg_e = r_core[y_all[core] < -75.0]
            edge_asym_ps = (
                (float(np.mean(pos_e)) - float(np.mean(neg_e))) * 1000.0
                if (len(pos_e) > 10 and len(neg_e) > 10)
                else float("nan")
            )
            # Binned profile for plotting
            bin_med_ps: List[float] = []
            bin_err_ps: List[float] = []
            for bi in range(len(y_bin_centers)):
                bm = core & (y_all >= y_bin_edges[bi]) & (y_all < y_bin_edges[bi + 1])
                if np.sum(bm) >= 10:
                    vals = res[bm] * 1000.0
                    bin_med_ps.append(float(np.median(vals)))
                    bin_err_ps.append(float(np.std(vals) / math.sqrt(len(vals))))
                else:
                    bin_med_ps.append(float("nan"))
                    bin_err_ps.append(float("nan"))

            eval_models[name] = {
                "slope_ns_per_mm": sl,
                "core_rms_ps": rms_ps,
                "iqr_sigma_ps": iqr_sig_ps,
                "edge_asym_y75_ps": edge_asym_ps,
                "binned_median_ps": bin_med_ps,
                "binned_se_ps": bin_err_ps,
            }

        results["planes"][pl] = {
            "n_events": int(len(dt_all)),
            "empirical_slope_ns_per_mm": emp_slope,
            "empirical_slope_err_ns_per_mm": emp_slope_err,
            "eiv_attenuation_pct": attenuation_pct,
            "n_low_pz_lt200": int(np.sum(m_lo)),
            "slope_low_pz_lt200": s_lo,
            "slope_err_low_pz_lt200": se_lo,
            "n_high_pz_ge200": int(np.sum(m_hi)),
            "slope_high_pz_ge200": s_hi,
            "slope_err_high_pz_ge200": se_hi,
            "y_bin_centers_mm": y_bin_centers.tolist(),
            "models": eval_models,
        }

    return results


# ---------------------------------------------------------------------------
# Publication-Quality Plotting (6 PNGs)
# ---------------------------------------------------------------------------

def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 180,
            "savefig.dpi": 180,
            "axes.grid": False,
        }
    )


def plot_fig1_2d_maps_2024(
    out_path: Path,
    maps_2024: Dict[str, Dict[str, np.ndarray]],
    l1_2024: Dict[str, Dict[str, Any]],
    seam_2024: Dict[str, Any],
) -> None:
    """Fig 1: 3x10 2D maps (T_ours, T_quirk, ΔT_shape [ps]) + Timing overlap seam profile."""
    fig = plt.figure(figsize=(22, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(4, 10, height_ratios=[1.0, 1.0, 1.0, 0.95])

    cmap_t = plt.get_cmap("viridis")
    cmap_d = plt.get_cmap("RdBu_r")

    # Shared global color scale across all 10 planes so the single shared colorbar is exact
    all_t_vals = np.concatenate(
        [
            np.concatenate([maps_2024[p]["T_ours"].ravel(), maps_2024[p]["T_quirk"].ravel()])
            for p in OVERLAP_PLANES
        ]
    )
    vmin_shared = float(np.nanmin(all_t_vals))
    vmax_shared = float(np.nanmax(all_t_vals))

    for col, pl in enumerate(OVERLAP_PLANES):
        grid = quirk_grid_arrays(pl)
        ext = [grid["x_edges"][0], grid["x_edges"][-1], grid["y_edges"][0], grid["y_edges"][-1]]
        to = maps_2024[pl]["T_ours"]
        tq = maps_2024[pl]["T_quirk"]
        ds_ps = l1_2024[pl]["delta_shape"] * 1000.0

        ax0 = fig.add_subplot(gs[0, col])
        im0 = ax0.imshow(
            to.T, origin="lower", extent=ext, aspect="auto", cmap=cmap_t, vmin=vmin_shared, vmax=vmax_shared
        )
        ax0.set_title(pl, fontweight="bold")
        if col == 0:
            ax0.set_ylabel("Ours $T$ [ns]\nY [mm]")
        else:
            ax0.set_yticklabels([])
        ax0.set_xticklabels([])

        ax1 = fig.add_subplot(gs[1, col])
        ax1.imshow(
            tq.T, origin="lower", extent=ext, aspect="auto", cmap=cmap_t, vmin=vmin_shared, vmax=vmax_shared
        )
        if col == 0:
            ax1.set_ylabel("Quirk $T$ [ns]\nY [mm]")
        else:
            ax1.set_yticklabels([])
        ax1.set_xticklabels([])

        ax2 = fig.add_subplot(gs[2, col])
        im2 = ax2.imshow(ds_ps.T, origin="lower", extent=ext, aspect="auto", cmap=cmap_d, vmin=-30.0, vmax=30.0)
        ax2.set_xlabel("X [mm]")
        crms = l1_2024[pl]["cRMS_ps"]
        ax2.text(
            0.03,
            0.05,
            f"cRMS={crms:.1f} ps",
            transform=ax2.transAxes,
            fontsize=7.2,
            color="black",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"),
        )
        if col == 0:
            ax2.set_ylabel(r"$\Delta T_{\rm shape}$ [ps]" + "\nY [mm]")
        else:
            ax2.set_yticklabels([])

        if col == 9:
            fig.colorbar(im0, ax=[ax0, ax1], fraction=0.045, pad=0.02, label="T(x,y) [ns]")
            fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.02, label=r"$\Delta T_{\rm shape}$ [ps]")

    # Bottom row: Timing01 & Timing23 overlap seam profiles across y in [-125, +125] mm
    for idx_t, (pl, cols) in enumerate((("Timing01", slice(0, 5)), ("Timing23", slice(5, 10)))):
        ax = fig.add_subplot(gs[3, cols])
        sp = seam_2024[pl]
        oy = np.asarray(sp["ours_y_centers_mm"])
        ot = np.asarray(sp["ours_xmean_tbar_ns"])
        qy = np.asarray(sp["quirk_y_centers_mm"])
        qt = np.asarray(sp["quirk_xmean_t_ns"])
        # Align means on active Quirk window for visual overlay
        shift = float(l1_2024[pl]["dT_mean_ns"])
        ax.plot(oy, ot - shift, "o-", color="#1f77b4", lw=1.6, ms=4, label=f"Ours $t_{{\\rm bar}} - \\langle\\Delta T\\rangle$ (12×12)")
        ax.plot(qy, qt, "s--", color="#d62728", lw=1.6, ms=5, label=f"Quirk $T$ (10×5, r14799)")
        ax.axvspan(-25.0, 25.0, color="#ffcc00", alpha=0.18, label="Seam region [-25,+25] mm")
        ax.axvline(-5.0, color="k", ls=":", lw=1.0, label="Physical overlap y=-5 mm")
        ax.axvline(10.0, color="#d62728", ls="-.", lw=1.0, label="Quirk split y=+10 mm")
        ax.set_title(
            f"{pl} Y-Profile & Overlap Seam (overlap vs bilinear cRMS = {sp['overlap_vs_bilinear_cRMS_ps']:.2f} ps)"
        )
        ax.set_xlabel("Track Y [mm]")
        ax.set_ylabel("X-averaged T [ns]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=7.3, ncol=2)

    fig.suptitle(
        "Stage 223 WP-Q (Level 1): 2024_preCaloNu vs Quirk r14799 2D TOF Surfaces, Centered Residuals & Timing Seam",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_legendre_moran(out_path: Path, l2_rows: Sequence[Dict[str, Any]]) -> None:
    """Fig 2: Orthogonal Legendre variance budget, Moran's I, and stat noise floor across 2022–2024."""
    year_pairs = [
        ("2022_vs_r8834", "2022 (r8834)"),
        ("2023_vs_r10955", "2023 (r10955)"),
        ("2024_preCaloNu_vs_r14799", "2024_pre (r14799)"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 10.5), constrained_layout=True)

    for col, (yp, title) in enumerate(year_pairs):
        sub = [r for r in l2_rows if r["year_pair"] == yp]
        planes = [r["plane"] for r in sub]
        x = np.arange(len(planes))

        # Row 0: Variance share (%) stacked bar
        ax = axes[0, col]
        f_dip = np.array([r["frac_dipole_pct"] for r in sub])
        f_quad = np.array([r["frac_quad_pct"] for r in sub])
        f_sto = np.array([r["frac_stoch_pct"] for r in sub])
        ax.bar(x, f_dip, label="Dipole (deg 1)", color="#d62728", alpha=0.85)
        ax.bar(x, f_quad, bottom=f_dip, label="Quadrupole (deg 2)", color="#ff7f0e", alpha=0.85)
        ax.bar(x, f_sto, bottom=f_dip + f_quad, label="Stochastic (deg >=3)", color="#1f77b4", alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(planes, rotation=40, ha="right")
        if col == 0:
            ax.set_ylabel("Centered Var Share [%]")
            ax.legend(loc="upper right", fontsize=7.5)
        ax.grid(True, axis="y", alpha=0.25)

        # Row 1: Rook Moran's I on raw ΔT_shape vs post-Legendre ΔT_stoch
        ax = axes[1, col]
        m_raw = np.array([r["morans_I"] for r in sub])
        m_sto = np.array([r["morans_I_stoch"] for r in sub])
        p_raw = np.array([r["p_I"] for r in sub])
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.plot(x - 0.12, m_raw, "o", color="#d62728", ms=6, label=r"Moran's $I$ ($\Delta T_{\rm shape}$)")
        ax.plot(x + 0.12, m_sto, "s", color="#1f77b4", ms=5.5, label=r"Moran's $I$ ($\Delta T_{\rm stoch}$)")
        for xi, mi, pi in zip(x, m_raw, p_raw):
            if math.isfinite(pi) and pi < 0.01:
                ax.text(xi - 0.12, mi + 0.03, "*", color="#d62728", ha="center", fontweight="bold")
        ax.set_ylim(-0.35, 0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(planes, rotation=40, ha="right")
        if col == 0:
            ax.set_ylabel("Rook Moran's $I$ (* $p<0.01$)")
            ax.legend(loc="upper right", fontsize=7.5)
        ax.grid(True, axis="y", alpha=0.25)

        # Row 2: RMS_tot, RMS_stoch vs single-run statistical floor
        ax = axes[2, col]
        r_tot = np.array([r["rms_tot_ps"] for r in sub])
        r_sto = np.array([r["rms_stoch_ps"] for r in sub])
        s_flr = np.array([r["stat_floor_ps"] for r in sub])
        s_t0 = np.array([r["stat_floor_t0_ps"] for r in sub])
        ax.plot(x, r_tot, "o-", color="#2ca02c", lw=1.4, ms=5, label=r"Total cRMS [ps]")
        ax.plot(x, r_sto, "s-", color="#1f77b4", lw=1.4, ms=5, label=r"$\mathrm{RMS}(\Delta T_{\rm stoch})$ [ps]")
        ax.plot(x, s_flr, "^--", color="#7f7f7f", lw=1.2, ms=5, label=r"Quirk 1-run floor (SD)")
        ax.plot(x, s_t0, "v:", color="#9467bd", lw=1.2, ms=4.5, label=r"Quirk 1-run floor ($T_0$)")
        ax.set_ylim(0, max(16.0, float(np.nanmax(r_tot)) * 1.25))
        ax.set_xticks(x)
        ax.set_xticklabels(planes, rotation=40, ha="right")
        if col == 0:
            ax.set_ylabel("Residual RMS [ps]")
            ax.legend(loc="upper right", fontsize=7.2)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Stage 223 WP-Q (Level 2): Orthonormal 2D Legendre Mode Decomposition, Rook Moran's I & Single-Run Noise Floor",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_combined_450runs(out_path: Path, level3: Dict[str, Any]) -> None:
    """Fig 3: Run-by-run gauge-free ΔC_tot across ~450 common runs + VetoNu r14799 3-way decomposition."""
    fig = plt.figure(figsize=(15.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.35, 1.0])

    # Top panel spanning both columns: run-by-run trace
    ax_top = fig.add_subplot(gs[0, :])
    per_run = level3["per_run_rows"]
    run_idx = np.arange(len(per_run))
    runs = np.array([r["run"] for r in per_run])
    periods = [r["period"] for r in per_run]

    show_planes = [
        ("VetoNu0", "#d62728", "o"),
        ("VetoNu1", "#ff7f0e", "s"),
        ("Veto10", "#2ca02c", "^"),
        ("Veto20", "#1f77b4", "v"),
        ("Timing01", "#9467bd", "D"),
        ("Preshower0", "#17becf", "P"),
    ]
    n_clipped = 0
    for pl, col, mk in show_planes:
        vals = np.array([r.get(f"dCtot_gf_{pl}_ps", float("nan")) for r in per_run], dtype=np.float64)
        fin = np.isfinite(vals)
        n_clipped += int(np.sum(np.abs(vals[fin]) > 38.0))
        clipped = np.clip(vals[fin], -37.2, 37.2)
        ax_top.plot(run_idx[fin], clipped, mk, color=col, ms=2.6, alpha=0.78, label=pl)

    # Period boundary vertical lines
    prev_p = None
    for idx, p in enumerate(periods):
        if p != prev_p:
            if idx > 0:
                ax_top.axvline(idx - 0.5, color="k", ls="--", lw=0.9, alpha=0.6)
            ax_top.text(
                idx + 2,
                35.5,
                p,
                fontsize=8,
                fontweight="bold",
                color="#333333",
                va="top",
            )
            prev_p = p

    ax_top.axhline(0.0, color="k", lw=0.9)
    ax_top.axhspan(-25.0, 25.0, color="#2ca02c", alpha=0.06, label="±25 ps stability band")
    ax_top.set_ylim(-38.0, 38.0)
    run_span_txt = f"Run {runs[0]}..{runs[-1]}" if len(runs) > 0 else "no runs"
    clip_txt = f" ({n_clipped} pts clipped to ±37.2 ps)" if n_clipped > 0 else ""
    ax_top.set_xlabel(f"Common Run Index (0..{max(0, len(per_run)-1)}, {run_span_txt}){clip_txt}")
    ax_top.set_ylabel(r"$\Delta C_{\rm tot}^{\mathrm{gauge-free}}(r)$ [ps]")
    ax_top.set_title(
        f"Combined Total Calibration Agreement Across All {level3['n_common_runs']} Common Runs (2022–2024)"
    )
    ax_top.grid(True, alpha=0.25)
    ax_top.legend(loc="lower left", ncol=4, fontsize=8)

    # Bottom-left: Per-period median & IQR by plane
    ax_bl = fig.add_subplot(gs[1, 0])
    srows = level3["summary_rows"]
    per_list = ["2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    x = np.arange(len(OVERLAP_PLANES))
    w = 0.15
    for idx_p, (per, col) in enumerate(zip(per_list, colors)):
        meds = []
        errs = []
        for pl in OVERLAP_PLANES:
            hit = [r for r in srows if r["period"] == per and r["plane"] == pl]
            if hit:
                meds.append(hit[0]["med_dCtot_gaugefree_ps"])
                errs.append(0.5 * hit[0]["iqr_dCtot_ps"])
            else:
                meds.append(float("nan"))
                errs.append(0.0)
        offset = (idx_p - 2) * w
        ax_bl.errorbar(
            x + offset,
            meds,
            yerr=errs,
            fmt="o",
            color=col,
            ms=4,
            capsize=2,
            lw=1.1,
            label=per,
        )
    ax_bl.axhline(0.0, color="k", lw=0.8, ls="--")
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(OVERLAP_PLANES, rotation=35, ha="right")
    ax_bl.set_ylabel(r"Median $\Delta C_{\rm tot}^{\mathrm{gauge-free}} \pm \mathrm{IQR}/2$ [ps]")
    ax_bl.set_title("Per-Period Median & Spread Across All 10 Overlapping Planes")
    ax_bl.grid(True, axis="y", alpha=0.25)
    ax_bl.legend(loc="lower right", fontsize=7.5, ncol=2)

    # Bottom-right: VetoNu r14799 3-way decomposition
    ax_br = fig.add_subplot(gs[1, 1])
    decomp = level3["r14799_vetonu_3way_decomposition"]
    cats = ["Observed\n(r14799)", "(i) 1-Run\nDrift", "(ii) tw(Q_MIP)\nAnchor", "(iii) EMG\nTail Skew", "Sum\n(i+ii+iii)", "Residual"]
    cx = np.arange(len(cats))
    for i_vn, (pl, col, off) in enumerate((("VetoNu0", "#d62728", -0.18), ("VetoNu1", "#1f77b4", +0.18))):
        d = decomp[pl]
        vals = [
            d["obs_r14799_dCtot_gf_ps"],
            d["term1_single_run_drift_ps"],
            d["term2_tw_mip_contrib_ps"],
            d["term3_emg_tail_skew_ps"],
            d["explained_sum_ps"],
            d["residual_unexplained_ps"],
        ]
        bars = ax_br.bar(cx + off, vals, width=0.34, color=col, alpha=0.85, label=pl)
        for b, v in zip(bars, vals):
            if math.isfinite(v):
                ax_br.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (0.6 if v >= 0 else -1.5),
                    f"{v:+.1f}",
                    ha="center",
                    fontsize=7.2,
                )
    ax_br.axhline(0.0, color="k", lw=0.8)
    ax_br.set_xticks(cx)
    ax_br.set_xticklabels(cats, fontsize=8)
    ax_br.set_ylabel("Offset Contribution [ps]")
    ax_br.set_title("VetoNu r14799 Gauge-Free Offset: 3-Way Physics Decomposition")
    ax_br.grid(True, axis="y", alpha=0.25)
    ax_br.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Stage 223 WP-Q (Level 3): Gauge-Invariant Combined Calibration (O_ref + T) & VetoNu Offset Decomposition",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_wls_leverage_and_sigmaq(
    out_path: Path, wls: Dict[str, Any], sigma_q_rows: Sequence[Dict[str, Any]]
) -> None:
    """Fig 4: Predicted vs observed sigma_2d - SD (WLS leverage proof) + continuous sigma(Q) curves."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), constrained_layout=True)

    # Left: WLS leverage proof across all 10 planes
    ax = axes[0]
    rows = wls["rows"]
    planes = [r["plane"] for r in rows]
    x = np.arange(len(planes))
    obs = np.array([r["diff_obs_ps"] for r in rows])
    p_ind = np.array([r["diff_pred_indep_ps"] for r in rows])
    p_spd = np.array([r["diff_pred_spd_ps"] for r in rows])
    p_9ch = np.array([(r["sigma_ours_ns"] - r["SD_pred_9ch_s2_spd_ns"]) * 1000.0 for r in rows])

    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    ax.bar(x - 0.25, obs, width=0.24, color="#222222", alpha=0.88, label="Observed: $\\sigma_{2\\rm D} - \\mathrm{SD}_{\\rm Quirk}$")
    ax.bar(x, p_ind, width=0.24, color="#1f77b4", alpha=0.85, label=f"Pred WLS Indep ($\\chi^2/\\nu<2$, RMS={wls['pred_indep_resid_rms_ps']:.1f} ps)")
    ax.bar(x + 0.25, p_spd, width=0.24, color="#d62728", alpha=0.85, label=f"Pred WLS SPD ($\\chi^2/\\nu<2$, RMS={wls['pred_spd_resid_rms_ps']:.1f} ps)")
    ax.plot(x, p_9ch, "D-", color="#2ca02c", ms=5, lw=1.2, label=f"9-ch S2-wt SPD (RMS={wls['pred_9ch_s2_spd_resid_rms_ps']:.1f} ps)")
    ax.set_xticks(x)
    ax.set_xticklabels(planes, rotation=35, ha="right")
    ax.set_ylabel(r"$\sigma_{\rm ours} - \mathrm{SD}_{\rm Quirk}$ [ps]")
    ax.set_title("Closed-Form WLS Leverage Proof (2024_preCaloNu vs r14799)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6)

    # Right: Evaluated sigma(Q) curves 0.5..4.0 x minMip
    ax = axes[1]
    show = [
        ("VetoNu0", "#d62728"),
        ("Timing01", "#9467bd"),
        ("Preshower0", "#ff7f0e"),
        ("Veto20", "#1f77b4"),
        ("Veto10", "#2ca02c"),
    ]
    ax.axvspan(0.5, 1.0, color="#ffcc00", alpha=0.16, label="Sub-MIP Zone-B (< 1× minMip)")
    for pl, col in show:
        sub = [r for r in sigma_q_rows if r["plane"] == pl]
        qm = np.array([r["q_mult_minMip"] for r in sub])
        so = np.array([r["sigma_ours_med_ns"] for r in sub])
        sq = np.array([r["sigma_quirk_med_ns"] for r in sub])
        ax.plot(qm, so, "o-", color=col, lw=1.8, ms=4.5, label=f"{pl} Ours (floored)")
        ax.plot(qm, sq, "s--", color=col, lw=1.2, ms=4.0, alpha=0.65, label=f"{pl} Quirk (2-param)")
    ax.axvline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xlabel(r"Charge $Q / Q_{\rm minMip}$")
    ax.set_ylabel(r"Cell-Median Resolution $\sigma(Q)$ [ns]")
    ax.set_title(r"Evaluated $\sigma(Q)$ Curves (3-Param Floored vs 2-Param Power Law)")
    ax.set_xlim(0.45, 4.15)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2)

    fig.suptitle(
        "Stage 223 WP-Q (Level 4): Self-Inclusive WLS Leverage Proof & Continuous Charge-Dependent Resolution",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_longitudinal_and_upgrades(
    out_path: Path,
    long_data: Dict[str, Any],
    tof_maps_ours: Dict[str, Any],
) -> None:
    """Fig 5: 7-period 2022–2026 gradient/sigma stability + 2025–2026 upgrade 2D maps."""
    fig = plt.figure(figsize=(16.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    rows = long_data["rows"]
    per_idx = {p: i for i, p in enumerate(ALL_7_PERIODS)}

    # Top-left: gx across 7 periods
    ax_gx = fig.add_subplot(gs[0, 0:2])
    track_planes = [
        ("VetoNu0", "#d62728", "o"),
        ("VetoNu1", "#ff7f0e", "s"),
        ("Veto10", "#2ca02c", "^"),
        ("Veto20", "#1f77b4", "v"),
        ("Preshower0", "#9467bd", "D"),
        ("Timing01", "#17becf", "P"),
    ]
    for pl, col, mk in track_planes:
        sub = [r for r in rows if r["plane"] == pl]
        xs = [per_idx[r["period_or_mc"]] for r in sub]
        ys = [r["gx_ns_per_10cm"] for r in sub]
        ax_gx.plot(xs, ys, f"{mk}-", color=col, lw=1.5, ms=5, label=pl)
    ax_gx.axvline(4.5, color="k", ls="--", lw=1.0, alpha=0.7)
    ax_gx.text(
        4.58,
        0.05,
        "2024→2025\nVetoNu shift",
        transform=ax_gx.get_xaxis_transform(),
        fontsize=7.8,
        va="bottom",
    )
    ax_gx.set_xticks(range(len(ALL_7_PERIODS)))
    ax_gx.set_xticklabels(ALL_7_PERIODS, rotation=25, ha="right")
    ax_gx.set_ylabel(r"X-Gradient $g_x$ [ns / 10 cm]")
    ax_gx.set_title("Run-3 Longitudinal Horizontal Gradient Stability (2022–2026)")
    ax_gx.grid(True, alpha=0.25)
    ax_gx.legend(loc="best", fontsize=7.6, ncol=3)

    # Top-right: gy across 7 periods
    ax_gy = fig.add_subplot(gs[0, 2:4])
    for pl, col, mk in track_planes:
        sub = [r for r in rows if r["plane"] == pl]
        xs = [per_idx[r["period_or_mc"]] for r in sub]
        ys = [r["gy_ns_per_10cm"] for r in sub]
        ax_gy.plot(xs, ys, f"{mk}-", color=col, lw=1.5, ms=5, label=pl)
    ax_gy.axvline(4.5, color="k", ls="--", lw=1.0, alpha=0.7)
    ax_gy.set_xticks(range(len(ALL_7_PERIODS)))
    ax_gy.set_xticklabels(ALL_7_PERIODS, rotation=25, ha="right")
    ax_gy.set_ylabel(r"Y-Gradient $g_y$ [ns / 10 cm]")
    ax_gy.set_title("Run-3 Longitudinal Vertical Gradient Stability (2022–2026)")
    ax_gy.grid(True, alpha=0.25)
    ax_gy.legend(loc="best", fontsize=7.6, ncol=3)

    # Bottom row: 4 unique 2025 upgrade channels 12x12 t_bar maps
    cmap = plt.get_cmap("viridis")
    ext = [OURS_GRID_MIN_MM, OURS_GRID_MAX_MM, OURS_GRID_MIN_MM, OURS_GRID_MAX_MM]
    p25 = tof_maps_ours["periods"]["2025"]["channels"]
    for idx_u, ch in enumerate(("Preshower2", "Preshower3", "Muon0", "Muon1")):
        ax = fig.add_subplot(gs[1, idx_u])
        arr = np.asarray(p25[ch]["t_bar"], dtype=np.float64).reshape(12, 12)
        im = ax.imshow(arr.T, origin="lower", extent=ext, aspect="equal", cmap=cmap)
        # Draw Quirk's [-125,+125] box for visual reference
        rect = plt.Rectangle((-125, -125), 250, 250, fill=False, edgecolor="white", ls="--", lw=1.0)
        ax.add_patch(rect)
        ax.set_title(f"2025 Upgrade: {ch} (12×12)")
        ax.set_xlabel("X [mm]")
        if idx_u == 0:
            ax.set_ylabel("Y [mm]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="$t_{\\rm bar}$ [ns]")

    fig.suptitle(
        "Stage 223 WP-Q (Level 4.3): Full Run-3 (2022–2026) Gradient Stability & Unique 2025–2026 Upgrade 2D Maps",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig6_mc_preshower_eiv(out_path: Path, mc_res: Dict[str, Any]) -> None:
    """Fig 6: 3-Way MC Preshower T(y) comparison & FLUKA V6 empirical residual RMS proof."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), constrained_layout=True)

    y_mm = np.linspace(-112.5, 112.5, 100)
    # Left: 3-way MC Preshower0 T(y)
    ax0 = axes[0]
    rows_ps0 = [r for r in mc_res["mc_rows"] if r["plane"] == "Preshower0"]
    by_name = {r["period_or_mc"]: r for r in rows_ps0}
    s_oflp = by_name["Quirk_OFLP200_and_mc2024_json"]["gy_ns_per_10cm"] / 100.0
    s_bug = by_name["Quirk_stale_mc_json_git_bug"]["gy_ns_per_10cm"] / 100.0
    s_flk = by_name["Ours_fluka_mc24"]["gy_ns_per_10cm"] / 100.0
    s_gen = by_name["Ours_genie_2024_noCaloNu"]["gy_ns_per_10cm"] / 100.0

    ax0.plot(y_mm, s_oflp * y_mm, "-", color="#1f77b4", lw=2.0, label=f"Quirk OFLP200 / mc2024 (-1/230 = {s_oflp:.6f})")
    ax0.plot(y_mm, s_flk * y_mm, "--", color="#d62728", lw=2.0, label=f"Ours fluka_mc24 EIV ({s_flk:.6f})")
    ax0.plot(y_mm, s_gen * y_mm, ":", color="#2ca02c", lw=2.0, label=f"Ours genie_24 EIV ({s_gen:.6f})")
    ax0.plot(y_mm, s_bug * y_mm, "-.", color="#7f7f7f", lw=1.6, label=f"Stale mc.json / git bug (-1/2300 = {s_bug:.6f})")
    ax0.set_xlabel("Track Y at Preshower1 [mm]")
    ax0.set_ylabel("MC 2D TOF $T(y)$ [ns]")
    ax0.set_title("3-Way MC Preshower0 $T(y)$ Comparison")
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="best", fontsize=7.5)

    flk = mc_res.get("fluka_v6_eiv_test", {})
    if flk.get("executed") and "Preshower0" in flk.get("planes", {}):
        # Middle: FLUKA V6 binned residual vs Y for PS0 & PS1
        ax1 = axes[1]
        p0 = flk["planes"]["Preshower0"]
        yc = np.asarray(p0["y_bin_centers_mm"])
        for mkey, label, col, mk in (
            ("quirk_oflp200_1_over_230", "Quirk OFLP200 (-1/230)", "#1f77b4", "o"),
            ("ours_mc_timing_calib", "Ours mc_timing_calib (EIV)", "#d62728", "s"),
            ("quirk_stale_bug_1_over_2300", "Stale -1/2300 bug", "#7f7f7f", "^"),
        ):
            md = p0["models"][mkey]
            ax1.errorbar(
                yc,
                md["binned_median_ps"],
                yerr=md["binned_se_ps"],
                fmt=f"{mk}-",
                color=col,
                lw=1.4,
                ms=4.5,
                capsize=2,
                label=f"{label} (RMS={md['core_rms_ps']:.1f} ps)",
            )
        ax1.axhline(0.0, color="k", lw=0.8, ls="--")
        ax1.set_xlabel("Reconstructed Track Y at Preshower1 [mm]")
        ax1.set_ylabel("Median Residual $\\Delta t_{\\rm PS0} - s\\cdot y$ [ps]")
        ax1.set_title(f"FLUKA V6 (N={p0['n_events']:,}) Preshower0 Residual Profile")
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="best", fontsize=7.4)

        # Right: Summary RMS + low-pz vs high-pz EIV proof
        ax2 = axes[2]
        pls = ["Preshower0", "Preshower1"]
        x = np.arange(len(pls))
        w = 0.22
        for idx_m, (mkey, label, col) in enumerate(
            (
                ("quirk_stale_bug_1_over_2300", "Stale -1/2300", "#7f7f7f"),
                ("quirk_oflp200_1_over_230", "OFLP200 -1/230", "#1f77b4"),
                ("ours_mc_timing_calib", "Ours EIV slope", "#d62728"),
            )
        ):
            vals = [flk["planes"][pl]["models"][mkey]["core_rms_ps"] for pl in pls]
            bars = ax2.bar(x + (idx_m - 1) * w, vals, width=w, color=col, alpha=0.88, label=label)
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 3.0, f"{v:.1f}", ha="center", fontsize=7.5)

        txt_lines = ["FLUKA V6 EIV Momentum Split:"]
        for pl in pls:
            pd = flk["planes"][pl]
            txt_lines.append(
                f"{pl}: $p_z<200$={pd['slope_low_pz_lt200']*1e3:.3f}, "
                f"$p_z\\geq200$={pd['slope_high_pz_ge200']*1e3:.3f} ps/mm"
            )
        ax2.text(
            0.03,
            0.97,
            "\n".join(txt_lines),
            transform=ax2.transAxes,
            va="top",
            fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(pls)
        ax2.set_ylabel("FLUKA V6 Core Residual RMS [ps]")
        ax2.set_title("Reconstructed Preshower Residual RMS & MS EIV Proof")
        ax2.set_ylim(0, max(350.0, ax2.get_ylim()[1] * 1.25))
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(loc="lower right", fontsize=7.6)
    else:
        axes[1].text(0.5, 0.5, "FLUKA V6 check skipped", ha="center", va="center")
        axes[2].text(0.5, 0.5, "FLUKA V6 check skipped", ha="center", va="center")

    fig.suptitle(
        "Stage 223 WP-Q (Level 4.4): 3-Way MC Preshower Comparison & FLUKA V6 Tungsten Multiple-Scattering EIV Test",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# End-to-End Orchestration
# ---------------------------------------------------------------------------

def run_full_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    t0_wall = time.perf_counter()
    _configure_plot_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 221 promoted JSONs
    with open(args.tof_maps, "r", encoding="utf-8") as fin:
        tof_maps_ours = json.load(fin)
    with open(args.ref_offsets, "r", encoding="utf-8") as fin:
        ref_offsets_ours = json.load(fin)
    with open(args.mc_calib, "r", encoding="utf-8") as fin:
        mc_calib = json.load(fin)
    with open(args.manifest, "r", encoding="utf-8") as fin:
        manifest = json.load(fin)

    # 2. Load Quirk COOL DBs (primary + parity) & verify bit-for-bit parity
    prim_iovs = load_cool_maps(args.primary_db, "CONDBR3", "ScintTimeMap-01")
    if len(prim_iovs) != 3:
        raise RuntimeError(f"Expected 3 yearly IOVs in primary CONDBR3 ScintTimeMap-01, got {len(prim_iovs)}")
    quirk_data_maps = {
        "2022": prim_iovs[0]["planes"],
        "2023": prim_iovs[1]["planes"],
        "2024": prim_iovs[2]["planes"],
    }
    quirk_ref_offsets = load_cool_ref_offsets(args.primary_db, "CONDBR3", "ScintTimeRefOffsets-01")
    quirk_mc_iovs = load_cool_maps(args.primary_db, "OFLP200", "ScintTimeMap-01")
    quirk_mc_maps = quirk_mc_iovs[0]["planes"]
    quirk_mc_ref_all = load_cool_ref_offsets(args.primary_db, "OFLP200", "ScintTimeRefOffsets-01")
    quirk_mc_ref = next(iter(quirk_mc_ref_all.values()))

    parity_maps = {
        "2022": load_cool_maps(args.parity_db, "OFLP200", "ScintTimeMap-22-00")[0]["planes"],
        "2023": load_cool_maps(args.parity_db, "OFLP200", "ScintTimeMap-23-00")[0]["planes"],
        "2024": load_cool_maps(args.parity_db, "OFLP200", "ScintTimeMap-24-00")[0]["planes"],
    }
    parity_report = verify_db_parity(quirk_data_maps, parity_maps)
    if not parity_report["passed"]:
        raise AssertionError(f"Quirk DB parity check FAILED: {parity_report}")

    # Load standalone Quirk JSONs (2024_CaloNu cross-checks)
    standalone_sets: List[Tuple[str, str, int, Dict[str, Dict[str, Any]]]] = [
        ("2024_CaloNu_vs_json016023", "2024_CaloNu", 16023, load_quirk_standalone_json(args.json_016023, False)),
        ("2024_CaloNu_vs_proto016023", "2024_CaloNu", 16023, load_quirk_standalone_json(args.proto_016023, True)),
        ("2024_CaloNu_vs_proto016024", "2024_CaloNu", 16024, load_quirk_standalone_json(args.proto_016024, True)),
        ("2024_CaloNu_vs_proto016564", "2024_CaloNu", 16564, load_quirk_standalone_json(args.proto_016564, True)),
    ]

    # 3. Level 1 & Level 2 across all required year pairs & standalone JSONs
    primary_pairs: List[Tuple[str, str, int, Dict[str, Dict[str, Any]], bool]] = [
        ("2022_vs_r8834", "2022", 8834, quirk_data_maps["2022"], True),
        ("2023_vs_r10955", "2023", 10955, quirk_data_maps["2023"], True),
        ("2024_preCaloNu_vs_r14799", "2024_preCaloNu", 14799, quirk_data_maps["2024"], True),
        ("2024_CaloNu_vs_r14799", "2024_CaloNu", 14799, quirk_data_maps["2024"], True),
        ("2024_postCaloNu_vs_r14799", "2024_postCaloNu", 14799, quirk_data_maps["2024"], True),
    ]
    all_pairs = primary_pairs + [(lbl, per, run, mp, False) for (lbl, per, run, mp) in standalone_sets]

    l1_rows: List[Dict[str, Any]] = []
    l2_rows: List[Dict[str, Any]] = []
    level1_dt_mean: Dict[Tuple[str, str], float] = {}
    maps_2024_plot: Dict[str, Dict[str, np.ndarray]] = {}
    l1_2024_plot: Dict[str, Dict[str, Any]] = {}
    veto11_absence_check: Dict[str, Any] = {}
    n_single_muon_run3 = int(ref_offsets_ours.get("n_single_muon_entries", 0))

    for pair_idx, (pair_label, period, ref_run, q_planes, is_primary) in enumerate(all_pairs):
        tof_per = tof_maps_ours["periods"][period]
        sigma_cm = float(
            mc_calib.get("period_common_mode", {}).get(period, {}).get("sigma_common_ns", 0.22)
        )
        for pl_idx, pl in enumerate(OVERLAP_PLANES):
            q_present = (pl in q_planes) and bool(np.any(np.isfinite(q_planes[pl]["T"])))
            o_present = pl in tof_per["channels"]
            if pair_label in ("2022_vs_r8834", "2023_vs_r10955") and pl == "Veto11":
                veto11_absence_check[pair_label] = {
                    "ours_present": o_present,
                    "quirk_valid_cells": int(np.sum(np.isfinite(q_planes[pl]["T"]))) if pl in q_planes else 0,
                }
            if not (q_present and o_present):
                continue

            ch_o = tof_per["channels"][pl]
            t_12 = np.asarray(ch_o["t_bar"], dtype=np.float64).reshape(12, 12)
            s_12 = np.asarray(ch_o["sigma_2d"], dtype=np.float64).reshape(12, 12)
            t_o = regrid_ours_to_quirk(t_12, pl, method="overlap")
            s_o = regrid_ours_to_quirk(s_12, pl, method="overlap")
            t_q = q_planes[pl]["T"]
            s_q = q_planes[pl]["SD"]
            xc = q_planes[pl]["x_centers"]
            yc = q_planes[pl]["y_centers"]

            m1 = compute_level1_plane_metrics(t_o, t_q, xc, yc, s_o, s_q)
            if not m1["active"]:
                continue

            # Bilinear cross-check on Timing01/23
            bi_crms = float("nan")
            if pl in ("Timing01", "Timing23"):
                t_o_bi = regrid_ours_to_quirk(t_12, pl, method="bilinear")
                m1_bi = compute_level1_plane_metrics(t_o_bi, t_q, xc, yc)
                bi_crms = m1_bi["cRMS_ps"]

            l1_rows.append(
                {
                    "year_pair": pair_label,
                    "period": period,
                    "quirk_ref_run": ref_run,
                    "plane": pl,
                    "n_cells": m1["n_cells"],
                    "dT_mean_ns": m1["dT_mean_ns"],
                    "cRMS_ps": m1["cRMS_ps"],
                    "cMAE_ps": m1["cMAE_ps"],
                    "cMax_ps": m1["cMax_ps"],
                    "cRMS_rlt95_ps": m1["cRMS_rlt95_ps"],
                    "cRMS_rge95_ps": m1["cRMS_rge95_ps"],
                    "corr": m1["corr"],
                    "dSD_mean_ns": m1["dSD_mean_ns"],
                    "dSD_cRMS_ps": m1["dSD_cRMS_ps"],
                    "bilinear_cRMS_ps": bi_crms,
                }
            )
            if is_primary:
                level1_dt_mean[(period, pl)] = m1["dT_mean_ns"]
            if pair_label == "2024_preCaloNu_vs_r14799":
                maps_2024_plot[pl] = {"T_ours": t_o, "T_quirk": t_q}
                l1_2024_plot[pl] = m1

            # Level 2: Legendre decomposition + planar gradients + Moran's I + stat floor
            valid = np.isfinite(t_o) & np.isfinite(t_q)
            xx, yy = np.meshgrid(xc, yc, indexing="ij")
            g_o = fit_planar_gradient(t_o[valid], xx[valid], yy[valid])
            g_q = fit_planar_gradient(t_q[valid], xx[valid], yy[valid])
            leg = legendre_variance_decomposition(m1["delta_shape"], xc, yc)

            # Deterministic unique seed per (pair, plane) anchored at PERM_SEED
            seed_plane = PERM_SEED + pair_idx * 100 + pl_idx * 2
            mor_raw = compute_morans_i(m1["delta_shape"], n_perms=args.n_perms, seed=seed_plane)
            mor_sto = compute_morans_i(leg["stoch_2d"], n_perms=args.n_perms, seed=seed_plane + 1)
            st_flr = estimate_single_run_stat_floor(
                s_q, pl, ref_run, period, tof_per, manifest, n_single_muon_run3, sigma_cm
            )

            l2_rows.append(
                {
                    "year_pair": pair_label,
                    "period": period,
                    "plane": pl,
                    "n_cells": m1["n_cells"],
                    "gx_ours_ns_10cm": g_o["gx_ns_per_10cm"],
                    "gy_ours_ns_10cm": g_o["gy_ns_per_10cm"],
                    "v_eff_ours_mm_ns": g_o["v_eff_mm_per_ns"],
                    "phi_pmt_ours_deg": g_o["phi_pmt_deg"],
                    "gx_quirk_ns_10cm": g_q["gx_ns_per_10cm"],
                    "gy_quirk_ns_10cm": g_q["gy_ns_per_10cm"],
                    "v_eff_quirk_mm_ns": g_q["v_eff_mm_per_ns"],
                    "phi_pmt_quirk_deg": g_q["phi_pmt_deg"],
                    "dgx_ps_10cm": (g_o["gx_ns_per_10cm"] - g_q["gx_ns_per_10cm"]) * 1000.0,
                    "dgy_ps_10cm": (g_o["gy_ns_per_10cm"] - g_q["gy_ns_per_10cm"]) * 1000.0,
                    "rms_tot_ps": leg["rms_tot_ps"],
                    "rms_dipole_ps": leg["rms_dipole_ps"],
                    "rms_quad_ps": leg["rms_quad_ps"],
                    "rms_stoch_ps": leg["rms_stoch_ps"],
                    "frac_dipole_pct": leg["frac_dipole_pct"],
                    "frac_quad_pct": leg["frac_quad_pct"],
                    "frac_stoch_pct": leg["frac_stoch_pct"],
                    "morans_I": mor_raw["morans_I"],
                    "z_I": mor_raw["z_I"],
                    "p_I": mor_raw["p_perm"],
                    "morans_I_stoch": mor_sto["morans_I"],
                    "z_I_stoch": mor_sto["z_I"],
                    "p_I_stoch": mor_sto["p_perm"],
                    "stat_floor_ps": st_flr["stat_floor_unprescaled_ps"],
                    "stat_floor_t0_ps": st_flr["stat_floor_unprescaled_t0_ps"],
                    "stat_floor_pass2_scaled_ps": st_flr["stat_floor_pass2_scaled_ps"],
                }
            )

    # Outer 44-cell border summary & Timing overlap seam profile (2024_preCaloNu)
    border_2024 = {
        pl: compute_outer_border_summary(
            np.asarray(tof_maps_ours["periods"]["2024_preCaloNu"]["channels"][pl]["t_bar"], dtype=np.float64).reshape(12, 12)
        )
        for pl in OVERLAP_PLANES
        if pl not in ("Timing01", "Timing23")
    }
    seam_2024 = compute_timing_seam_profile(
        tof_maps_ours["periods"]["2024_preCaloNu"], quirk_data_maps["2024"]
    )

    # 4. Level 3: Combined O_ref + T across all ~450 common runs + VetoNu 3-way decomposition
    level3 = compute_level3_combined_analysis(
        ref_offsets_ours, quirk_ref_offsets, tof_maps_ours, mc_calib, level1_dt_mean
    )

    # Cross-check standalone channel_references_016023.json vs COOL DB run 16023
    with open(args.ref_016023, "r", encoding="utf-8") as fin:
        ref_016023_json = json.load(fin)
    ref_016023_vs_db: Dict[str, float] = {}
    if 16023 in quirk_ref_offsets:
        for pl in OVERLAP_PLANES:
            if pl in ref_016023_json and math.isfinite(quirk_ref_offsets[16023].get(pl, float("nan"))):
                ref_016023_vs_db[pl] = (
                    float(ref_016023_json[pl]) - float(quirk_ref_offsets[16023][pl])
                ) * 1000.0

    # 5. Level 4: WLS Leverage proof, sigma(Q) curves, 2022-2026 longitudinal, MC 3-way & FLUKA EIV
    wls_2024 = compute_level4_wls_leverage(
        tof_maps_ours["periods"]["2024_preCaloNu"],
        quirk_data_maps["2024"],
        mc_calib,
        period="2024_preCaloNu",
    )
    sigma_q_rows = compute_level4_sigma_vs_q(
        tof_maps_ours["periods"]["2024_preCaloNu"], quirk_data_maps["2024"]
    )
    longitudinal = compute_longitudinal_2022_2026(tof_maps_ours)
    mc_eiv = compute_mc_3way_and_fluka_eiv(
        quirk_mc_maps,
        quirk_mc_ref,
        mc_calib,
        args.json_mc_2024,
        args.json_mc_stale,
        args.ref_mc,
        args.fluka_dir,
        skip_fluka=args.skip_fluka,
    )

    # 6. Write all 7 TSV deliverables
    _write_tsv(
        out_dir / "level1_2d_shape_comparison.tsv",
        [
            "year_pair", "period", "quirk_ref_run", "plane", "n_cells",
            "dT_mean_ns", "cRMS_ps", "cMAE_ps", "cMax_ps",
            "cRMS_rlt95_ps", "cRMS_rge95_ps", "corr",
            "dSD_mean_ns", "dSD_cRMS_ps", "bilinear_cRMS_ps",
        ],
        l1_rows,
    )
    _write_tsv(
        out_dir / "level2_legendre_moran_decomposition.tsv",
        [
            "year_pair", "period", "plane", "n_cells",
            "gx_ours_ns_10cm", "gy_ours_ns_10cm", "v_eff_ours_mm_ns", "phi_pmt_ours_deg",
            "gx_quirk_ns_10cm", "gy_quirk_ns_10cm", "v_eff_quirk_mm_ns", "phi_pmt_quirk_deg",
            "dgx_ps_10cm", "dgy_ps_10cm",
            "rms_tot_ps", "rms_dipole_ps", "rms_quad_ps", "rms_stoch_ps",
            "frac_dipole_pct", "frac_quad_pct", "frac_stoch_pct",
            "morans_I", "z_I", "p_I", "morans_I_stoch", "z_I_stoch", "p_I_stoch",
            "stat_floor_ps", "stat_floor_t0_ps", "stat_floor_pass2_scaled_ps",
        ],
        l2_rows,
    )
    _write_tsv(
        out_dir / "level3_combined_450runs_summary.tsv",
        [
            "period", "plane", "n_common_runs", "mu0_gauge_ps",
            "med_dOref_ps", "med_dCtot_ps", "med_dCtot_gaugefree_ps", "med_dCtot_relV20_ps",
            "iqr_dCtot_ps", "rms_dCtot_ps", "n_rollover_outliers", "n_rollover_bcid_like",
            "r14799_dCtot_gf_ps", "vn_drift_ps", "vn_tw_mip_ps", "vn_emg_skew_ps", "vn_resid_ps",
        ],
        level3["summary_rows"],
    )
    _write_tsv(
        out_dir / "level3_per_run_offsets_diff.tsv",
        ["run", "period", "quirk_year", "mu0_gauge_ps"] + [f"dCtot_gf_{p}_ps" for p in OVERLAP_PLANES],
        level3["per_run_rows"],
    )
    _write_tsv(
        out_dir / "level4_wls_leverage_resolution.tsv",
        [
            "plane", "z_m", "sigma_ours_ns", "SD_quirk_ns", "diff_obs_ps",
            "alpha_i", "alpha_s2_i", "kappa_chi2_indep", "kappa_chi2_spd",
            "SD_pred_indep_notrunc_ns", "SD_pred_spd_notrunc_ns", "SD_pred_indep_ns",
            "SD_pred_spd_ns", "SD_pred_9ch_s2_spd_ns",
            "diff_pred_indep_ps", "diff_pred_spd_ps", "diff_pred_spd_notrunc_ps",
            "resid_indep_ps", "resid_spd_ps", "resid_spd_notrunc_ps", "resid_9ch_s2_ps",
        ],
        wls_2024["rows"],
    )
    _write_tsv(
        out_dir / "level4_sigma_vs_q_curves.tsv",
        [
            "plane", "q_mult_minMip", "q_pC", "is_sub_mip", "n_valid_cells",
            "sigma_ours_med_ns", "sigma_quirk_med_ns",
            "diff_ours_minus_quirk_ps", "ratio_ours_over_quirk",
            "vetonu_floor_active_frac",
        ],
        sigma_q_rows,
    )
    _write_tsv(
        out_dir / "run3_2022_2026_longitudinal_and_mc.tsv",
        [
            "record_type", "period_or_mc", "plane",
            "gx_ns_per_10cm", "gy_ns_per_10cm", "v_eff_mm_per_ns",
            "phi_pmt_deg", "t_span_ns", "sigma_2d_med_ns", "notes",
        ],
        longitudinal["rows"] + mc_eiv["mc_rows"],
    )

    # 7. Generate all 6 publication-quality PNGs
    plot_fig1_2d_maps_2024(
        out_dir / "fig1_2d_maps_and_residuals_2024.png", maps_2024_plot, l1_2024_plot, seam_2024
    )
    plot_fig2_legendre_moran(out_dir / "fig2_legendre_moran_noise_floor.png", l2_rows)
    plot_fig3_combined_450runs(out_dir / "fig3_combined_oref_plus_t_450runs.png", level3)
    plot_fig4_wls_leverage_and_sigmaq(
        out_dir / "fig4_wls_leverage_sigma_and_sigmaQ.png", wls_2024, sigma_q_rows
    )
    plot_fig5_longitudinal_and_upgrades(
        out_dir / "fig5_run3_2022_2026_gradient_stability.png", longitudinal, tof_maps_ours
    )
    plot_fig6_mc_preshower_eiv(out_dir / "fig6_mc_preshower_eiv_comparison.png", mc_eiv)

    # 8. Build & write master summary JSON
    l1_2024_crms = [
        r["cRMS_ps"] for r in l1_rows if r["year_pair"] == "2024_preCaloNu_vs_r14799"
    ]
    l1_all_primary_crms = [
        r["cRMS_ps"]
        for r in l1_rows
        if r["year_pair"] in ("2022_vs_r8834", "2023_vs_r10955", "2024_preCaloNu_vs_r14799")
    ]
    summary = {
        "stage": "stage223_wp_q",
        "blinding_leaked_data": 0,
        "n_data_physics_events_read": 0,
        "perm_seed": PERM_SEED,
        "n_perms": args.n_perms,
        "t_bcid_ns": T_BCID_NS,
        "runtime_wall_sec": round(time.perf_counter() - t0_wall, 3),
        "inputs": {
            "primary_db": args.primary_db,
            "parity_db": args.parity_db,
            "tof_maps": args.tof_maps,
            "ref_offsets": args.ref_offsets,
            "mc_calib": args.mc_calib,
            "manifest": args.manifest,
        },
        "db_parity": parity_report,
        "veto11_absence_2022_2023": veto11_absence_check,
        "level1_headline": {
            "2022_2024_min_cRMS_ps": float(min(l1_all_primary_crms)),
            "2022_2024_max_cRMS_ps": float(max(l1_all_primary_crms)),
            "2024_preCaloNu_min_cRMS_ps": float(min(l1_2024_crms)),
            "2024_preCaloNu_max_cRMS_ps": float(max(l1_2024_crms)),
            "outer_44_border_2024_preCaloNu": border_2024,
            "timing_seam_2024_preCaloNu": seam_2024,
        },
        "level2_headline": {
            "n_records": len(l2_rows),
            "2024_preCaloNu_mean_stoch_share_pct": float(
                np.mean(
                    [r["frac_stoch_pct"] for r in l2_rows if r["year_pair"] == "2024_preCaloNu_vs_r14799"]
                )
            ),
            "2024_preCaloNu_n_moran_p_lt_0p01_raw": int(
                sum(
                    1
                    for r in l2_rows
                    if r["year_pair"] == "2024_preCaloNu_vs_r14799" and r["p_I"] < 0.01
                )
            ),
            "2024_preCaloNu_n_moran_p_lt_0p01_stoch": int(
                sum(
                    1
                    for r in l2_rows
                    if r["year_pair"] == "2024_preCaloNu_vs_r14799" and r["p_I_stoch"] < 0.01
                )
            ),
        },
        "level3_headline": {
            "n_common_runs": level3["n_common_runs"],
            "run_range": [level3["run_min"], level3["run_max"]],
            "n_total_outliers_gt25ps": len(level3["outliers"]),
            "outliers_gt25ps": level3["outliers"],
            "r14799_vetonu_3way_decomposition": level3["r14799_vetonu_3way_decomposition"],
            "ref_016023_json_minus_cool_db_ps": ref_016023_vs_db,
        },
        "level4_headline": {
            "wls_leverage": {k: v for k, v in wls_2024.items() if k != "rows"},
            "vetonu_2024_to_2025_shift": longitudinal["vetonu_2024_to_2025_shift"],
            "mc_3way_and_fluka_eiv": {
                "oflp200_vs_mc2024_json_max_t_diff_ns": mc_eiv["oflp200_vs_mc2024_json_max_t_diff_ns"],
                "oflp200_vs_ref_mc_json_max_diff_ns": mc_eiv["oflp200_vs_ref_mc_json_max_diff_ns"],
                "fluka_v6_eiv_test": mc_eiv["fluka_v6_eiv_test"],
            },
        },
        "run3_unique_extensions": [
            "12x12 grid [-150,+150]^2 mm with 44 extrapolated outer-border cells (vs Quirk 10x10 [-125,+125]^2)",
            "Explicit piecewise-linear charge time-walk tw(Q) anchored at MIP band (vs absorbed into T in Quirk)",
            "7 Run-3 periods including 2024_CaloNu/postCaloNu, 2025, and 2026 (vs 3 single-run maps 2022-2024)",
            "14 active channels including 2025-2026 Preshower2/3 and Muon0/1 (vs 10 channels in Quirk)",
            "Timing L-R circular averaging with |r_LR|<=3.5 ns quality cut & single-PMT WaveOverflow rescue",
            "Exact LHC clock period T_BCID = 1000/40.07897 = 24.950741 ns circular Pass-1 & Pass-2 unwrapping",
            "Intrinsic LOO split-station sigma_2d + 3-parameter floored sigma(Q) + empirical SPD covariance model",
        ],
    }

    with (out_dir / "quirk_tof_summary.json").open("w", encoding="utf-8") as fout:
        json.dump(_json_clean(summary), fout, indent=2)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 223 WP-Q: Independent vs Quirk 2D Scintillator TOF Comparison (1-core)."
    )
    parser.add_argument("--primary-db", default=DEFAULT_PATHS["primary_db"])
    parser.add_argument("--parity-db", default=DEFAULT_PATHS["parity_db"])
    parser.add_argument("--json-016023", default=DEFAULT_PATHS["json_016023"])
    parser.add_argument("--ref-016023", default=DEFAULT_PATHS["ref_016023"])
    parser.add_argument("--json-mc-2024", default=DEFAULT_PATHS["json_mc_2024"])
    parser.add_argument("--json-mc-stale", default=DEFAULT_PATHS["json_mc_stale"])
    parser.add_argument("--ref-mc", default=DEFAULT_PATHS["ref_mc"])
    parser.add_argument("--proto-016023", default=DEFAULT_PATHS["proto_016023"])
    parser.add_argument("--proto-016024", default=DEFAULT_PATHS["proto_016024"])
    parser.add_argument("--proto-016564", default=DEFAULT_PATHS["proto_016564"])
    parser.add_argument("--tof-maps", default=DEFAULT_PATHS["tof_maps"])
    parser.add_argument("--ref-offsets", default=DEFAULT_PATHS["ref_offsets"])
    parser.add_argument("--mc-calib", default=DEFAULT_PATHS["mc_calib"])
    parser.add_argument("--manifest", default=DEFAULT_PATHS["manifest"])
    parser.add_argument("--fluka-dir", default=DEFAULT_PATHS["fluka_dir"])
    parser.add_argument("--out-dir", default=DEFAULT_PATHS["out_dir"])
    parser.add_argument("--n-perms", type=int, default=2000)
    parser.add_argument("--skip-fluka", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = run_full_comparison(args)
    print(
        f"[WP-Q OK] parity={summary['db_parity']['passed']} "
        f"(max_diff={summary['db_parity']['max_abs_diff']}), "
        f"2022-24 cRMS=[{summary['level1_headline']['2022_2024_min_cRMS_ps']:.2f}, "
        f"{summary['level1_headline']['2022_2024_max_cRMS_ps']:.2f}] ps, "
        f"common_runs={summary['level3_headline']['n_common_runs']}, "
        f"WLS_SPD_RMS={summary['level4_headline']['wls_leverage']['pred_spd_resid_rms_ps']:.2f} ps, "
        f"wall={summary['runtime_wall_sec']:.2f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
