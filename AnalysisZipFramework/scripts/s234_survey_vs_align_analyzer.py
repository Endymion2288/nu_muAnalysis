#!/usr/bin/env python3
"""
s234_survey_vs_align_analyzer.py — Stage 234 Track 1 (Forensic Survey & Clearance Engine):
Reproducible analysis of `docs/cad_survey_nov22.txt` + `geomodel_probe.json` +
`s233_ift_align_params.json` + `s233_4way_align_benchmark.json` +
`s233_post_align_7era_closure.json` + `oscar_ref` + CVMFS Official POOL files +
CVMFS `geomDB_sqlite` 3D `EmulsionStationA` / `Veto.StationA` / `ACTS` clearances.

Emits two strict Plot-Contract JSON artifacts under `workbook/stage234_study/geom_align/`
consumed 1:1 by Track 4 (`s234_make_plots_and_tables.py` -> `fig01`, `fig08`, `fig10`, `tab01`):
  1. `s234_survey_vs_align.json`
  2. `s234_geomodel_clearance.json`

Strict Stage 234 Engineering & Blinding Invariants:
  - Pin all 6+1 single-thread CPU env vars (`="1"`) BEFORE importing numpy/scipy.
  - ZERO top-level `ROOT`, `uproot`, or external GBDT/explainer ML imports.
  - Lazy zero-thread `uproot` (`MultithreadedFileSource`, `use_threads=False`,
    `num_workers=1`, `array_cache=None`, `TrivialExecutor`) for reading `.pool.root`.
  - ZERO `2025-2026` SR data access (`NoRedQBlindingGuard-v3.2`).
  - Atomic `.s234.tmp` -> `os.replace` writes with strict `allow_nan=False` JSON.
"""

from __future__ import annotations

import os

# Pin ALL 6+1 (+BLIS) single-thread CPU env vars BEFORE importing numpy/scipy!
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
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s234_geomodel_and_align_builder import (
    DEFAULT_CVMFS_GEOMDB,
    DEFAULT_CVMFS_POOLCOND,
    DEFAULT_OUT_DIR,
    DEFAULT_S233_ALIGN_DIR,
    DZ_GRID,
    FASERNU05_GRAPHITE_MATERIAL,
    FASERNU05_WOLFRAM_MATERIAL,
    FOLDER_BY_ST_LY,
    apply_se3_points,
    compute_pivot_arm_leak,
    params_from_se3,
    reconjugate_plane_pure_dz_shift,
    se3_from_pool_row12,
    se3_inverse,
    unconjugate_z,
    write_json_atomic,
)

DEFAULT_SURVEY_TXT = REPO_DIR / "docs" / "cad_survey_nov22.txt"

STATION_Z_PIVOTS_MM: dict[int, float] = {
    0: -1860.15,
    1: 47.40,
    2: 1237.40,
    3: 2427.40,
}
JOINT_ST123_Z_PIVOT_MM = 1237.40
LAYER_PITCH_MM = 31.50
LAYER_SPAN_L2_L0_MM = 63.00  # 2 * 31.50 mm

# Calibrated Pb-radiator radiation length for FASERNU-04
FASERNU04_PB_X0_MM = 5.61180141356803


# ---------------------------------------------------------------------------
# 1. Zero-Thread Lazy `uproot` POOL Reader
# ---------------------------------------------------------------------------

def _open_uproot_zero_thread(root_path: Path) -> tuple[Any, Any]:
    """Open ROOT file with ZERO background threads (`MultithreadedFileSource` + `TrivialExecutor`)."""
    import uproot  # Lazy import: NEVER at module top level!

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


def read_pool_transforms_uproot(pool_path: Path) -> dict[str, dict[int, np.ndarray]]:
    """Read all folders (`/Tracker/Align/Stations`, `Planes`, `Interface1..3`, etc.) via zero-thread uproot."""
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
            fmap: dict[int, np.ndarray] = {}
            if n > 0:
                mats = tr.reshape(n, 12)
                for j in range(n):
                    fmap[int(ids[j])] = se3_from_pool_row12(mats[j])
            out[tname] = fmap
    finally:
        tf.close()
    return out


# ---------------------------------------------------------------------------
# 2. Nov-2022 CAD Survey Parser & Exact Wafer Reconstruction
# ---------------------------------------------------------------------------

_SURVEY_LINE_RE = re.compile(
    r"^\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*\]\s*:\s*"
    r"\[\s*([^\]]+)\]\s*:\s*\[\s*([^\]]+)\]"
)
_DELTA_FASER_RE = re.compile(r"Vector\s*\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\)")


def parse_cad_survey_nov22(survey_path: Path) -> dict[str, Any]:
    """Parse all 192 wafers and `Delta FASER` header vector from `docs/cad_survey_nov22.txt`."""
    if not survey_path.is_file():
        raise FileNotFoundError(f"Nov-2022 CAD survey file missing: {survey_path}")

    delta_faser: list[float] | None = None
    wafers: dict[tuple[int, int, int, int, int], dict[str, np.ndarray]] = {}

    for line in survey_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if delta_faser is None and "Delta FASER" in s:
            m_df = _DELTA_FASER_RE.search(s)
            if m_df:
                delta_faser = [float(m_df.group(i)) for i in (1, 2, 3)]
            continue
        m = _SURVEY_LINE_RE.match(s)
        if not m:
            continue
        key = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        pos = np.array([float(x.strip()) for x in m.group(6).split(",")], dtype=np.float64)
        off = np.array([float(x.strip()) for x in m.group(7).split(",")], dtype=np.float64)
        wafers[key] = {
            "survey": pos,
            "offset_nov22": off,
            "nom_nov22": pos - off,
        }

    if len(wafers) != 192:
        raise RuntimeError(f"Expected 192 wafers in {survey_path}, parsed {len(wafers)}")
    return {"delta_faser_mm": delta_faser, "wafers": wafers}


def _geom_nom_by_tuple(geom_probe: Mapping[str, Any]) -> dict[tuple[int, int, int, int, int], dict[str, Any]]:
    out: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
    for w in geom_probe["wafer_frames"]:
        key = (int(w["station"]), int(w["layer"]), int(w["phi"]), int(w["eta"]), int(w["side"]))
        T_nom = np.eye(4, dtype=np.float64)
        T_nom[:3, :] = np.asarray(w["def_transform_3x4"], dtype=np.float64)
        T_mod = np.eye(4, dtype=np.float64)
        T_mod[:3, :] = np.asarray(w["def_module_transform_3x4"], dtype=np.float64)
        out[key] = {
            "wafer_hash": int(w["wafer_hash"]),
            "center_nom": T_nom[:3, 3].copy(),
            "T_nom": T_nom,
            "T_mod_nom": T_mod,
        }
    if len(out) != 192:
        raise RuntimeError(f"Expected 192 wafers in geomodel_probe, got {len(out)}")
    return out


def reconstruct_aligned_wafers(
    geom_probe: Mapping[str, Any],
    pool_dict: Mapping[str, Mapping[int, np.ndarray]] | None,
) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    """
    Exact GeoModel/Athena wafer center reconstruction:
      `T_w = G_station @ G_plane @ T_mod_nom(side=0) @ L_mod @ inv(T_mod_nom(side=0)) @ T_nom(w)`.
    Handles BOTH Official/S233 (`G_station = I`) and Oscar (`G_station != I`).
    """
    nom_map = _geom_nom_by_tuple(geom_probe)
    plane_id_by_st_ly = {
        (int(p["station"]), int(p["layer"])): int(pid_s)
        for pid_s, p in geom_probe["plane_id_map"].items()
    }
    mod_id_by_tuple = {
        (int(m["station"]), int(m["layer"]), int(m["phi"]), int(m["eta"])): int(mid_s)
        for mid_s, m in geom_probe["module_id_map"].items()
    }

    stations_map = pool_dict.get("/Tracker/Align/Stations", {}) if pool_dict else {}
    planes_map = pool_dict.get("/Tracker/Align/Planes", {}) if pool_dict else {}

    out: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    for key, rec in nom_map.items():
        st, ly, phi, eta, _side = key
        T_nom = rec["T_nom"]
        if not pool_dict:
            out[key] = T_nom[:3, 3].copy()
            continue
        # Station Level-3 ID == wafer_id(st, 0, 0, 0, 0) == plane_id(st, 0)
        G_st = stations_map.get(plane_id_by_st_ly[(st, 0)], np.eye(4, dtype=np.float64))
        G_pl = planes_map.get(plane_id_by_st_ly[(st, ly)], np.eye(4, dtype=np.float64))
        fname = FOLDER_BY_ST_LY[(st, ly)]
        L_mod = pool_dict.get(fname, {}).get(mod_id_by_tuple[(st, ly, phi, eta)], np.eye(4, dtype=np.float64))
        T_mod_s0 = nom_map[(st, ly, phi, eta, 0)]["T_mod_nom"]
        T_w = G_st @ G_pl @ T_mod_s0 @ L_mod @ se3_inverse(T_mod_s0) @ T_nom
        out[key] = T_w[:3, 3].copy()
    return out


def _module_centers(
    wafers_pos: Mapping[tuple[int, int, int, int, int], np.ndarray],
    *,
    mode: str = "modCtr",
) -> dict[tuple[int, int, int, int], np.ndarray]:
    """Return 96 module positions either as `side=0` or module center `(side0 + side1) / 2`."""
    out: dict[tuple[int, int, int, int], np.ndarray] = {}
    for st in range(4):
        for ly in range(3):
            for phi in range(4):
                for eta in (-1, 1):
                    p0 = wafers_pos[(st, ly, phi, eta, 0)]
                    p1 = wafers_pos[(st, ly, phi, eta, 1)]
                    out[(st, ly, phi, eta)] = p0.copy() if mode == "side0" else 0.5 * (p0 + p1)
    return out


# ---------------------------------------------------------------------------
# 3. Exact Kabsch/Procrustes SE(3) Fitter & Statistics Helpers
# ---------------------------------------------------------------------------

def fit_rigid_se3_kabsch(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    z_pivot: float,
) -> dict[str, Any]:
    """
    Exact closed-form Kabsch/Procrustes proper rigid-body `SE(3)` fit minimizing
    `sum ||M @ pts_src[i] - pts_dst[i]||^2` with `det(R) == +1`, decomposed in exact
    `TrackerAlignDBTool` Euler convention around `(0, 0, z_pivot)`.
    """
    P = np.asarray(pts_src, dtype=np.float64)
    Q = np.asarray(pts_dst, dtype=np.float64)
    mu_p = np.mean(P, axis=0)
    mu_q = np.mean(Q, axis=0)
    X = P - mu_p[None, :]
    Y = Q - mu_q[None, :]
    H = X.T @ Y
    U, _s, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(Vt.T @ U.T)) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = mu_q - R @ mu_p

    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t

    A_loc = unconjugate_z(M, z_pivot)
    tx, ty, tz, rx, ry, rz = params_from_se3(A_loc)

    pred = apply_se3_points(M, P)
    res = Q - pred
    rms_um = 1.0e3 * np.sqrt(np.mean(res * res, axis=0))
    return {
        "matrix": M,
        "z_pivot_mm": float(z_pivot),
        "tx_mm": float(tx),
        "ty_mm": float(ty),
        "tz_mm": float(tz),
        "rx_mrad": float(1.0e3 * rx),
        "ry_mrad": float(1.0e3 * ry),
        "rz_mrad": float(1.0e3 * rz),
        "res_rms_um": [float(rms_um[0]), float(rms_um[1]), float(rms_um[2])],
        "res_3d_rms_um": float(1.0e3 * math.sqrt(float(np.mean(np.sum(res * res, axis=1))))),
        "n_points": int(P.shape[0]),
    }


def _pearson_r_and_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact Pearson `r` and two-sided Student-t `p`-value."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = int(xv.size)
    if n < 3:
        return float("nan"), float("nan")
    dx = xv - np.mean(xv)
    dy = yv - np.mean(yv)
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom <= 1.0e-18:
        return 0.0, 1.0
    r = max(-1.0, min(1.0, float(np.sum(dx * dy)) / denom))
    try:
        from scipy import stats as _scipy_stats

        _, pval = _scipy_stats.pearsonr(xv, yv)
        return float(r), float(pval)
    except Exception:
        # Exact normal fallback only if scipy absent
        if abs(r) >= 1.0 - 1.0e-15:
            return float(r), 0.0
        t_stat = abs(r) * math.sqrt((n - 2) / max(1.0e-15, 1.0 - r * r))
        return float(r), float(math.erfc(t_stat / math.sqrt(2.0)))


def _strip_matrix(fit_dict: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in fit_dict.items() if k != "matrix"}


# ---------------------------------------------------------------------------
# 4. Core Survey-vs-Alignment Analysis Engine
# ---------------------------------------------------------------------------

def _extract_st0_shear_and_mod24(
    st0_mod_pos: Mapping[tuple[int, int, int, int], np.ndarray],
    nom_mod_pos: Mapping[tuple[int, int, int, int], np.ndarray],
    z_elem0_ift: Sequence[float],
    *,
    plane_transforms_by_ly: Mapping[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Extract Station-0 inter-layer shear (`rx_shear, ry_shear`), per-layer 3D tilt
    (`rx_plane, ry_plane`), stagger-effective tilt (`rx_stag_eff`), and 24-module
    internal `(dx, dy)` both raw and `[no-stagger]` projected!

    Exact 3D decomposition (matching `audit_survey_vs_align_234.md` §§3.1-3.2):
      - `layer_tx, layer_ty` use `lfit["tx_mm"], lfit["ty_mm"]` at `(0, 0, z_layer_ctr)`,
        strictly eliminating GeoModel `±5.0 mm` `PHISTAGGER` × `rz` bias on `ry_shear`.
      - Internal 24-module `(dx, dy)` removes FULL 3D plane transform `G_layer` (when
        supplied from POOL) or full 3D Kabsch `lfit["matrix"]` (for Survey), rotated into
        the nominal plane frame (`@ R_ref`), plus residual per-layer `(tx, ty, rz)`.
        This eliminates `±443 um` `sin(ry)*dz_stag` and `(cos(rx)-1)*y` foreshortening
        leakage on `FASER-06` (`ry_plane = +68..+75 mrad`) and `S233_2023` (`rx = +12.6 mrad`).
      - `rx_stag_eff = rx_plane - d(dy_Lmod)/d(dz_stag)` computed in the unrotated plane frame.
    """
    mod_keys = [
        (0, ly, phi, eta)
        for ly in range(3)
        for phi in range(4)
        for eta in (-1, 1)
    ]
    ordered_keys = sorted(
        mod_keys,
        key=lambda t: (t[1], t[2] + (4 if t[3] < 0 else 0)),
    )

    layer_tx: list[float] = []
    layer_ty: list[float] = []
    layer_rx: list[float] = []
    layer_ry: list[float] = []
    layer_rz: list[float] = []
    dy_raw_list: list[float] = []
    dx_raw_list: list[float] = []
    dz_stag_list: list[float] = []
    dy_nostag_list: list[float] = []
    dy_lmod_for_stag: list[float] = []
    mod_labels: list[str] = []

    for ly in range(3):
        lkeys = [k for k in ordered_keys if k[1] == ly]
        P_src = np.vstack([nom_mod_pos[k] for k in lkeys])
        P_dst = np.vstack([st0_mod_pos[k] for k in lkeys])
        z_layer_ctr = float(np.mean(P_src[:, 2]))
        lfit = fit_rigid_se3_kabsch(P_src, P_dst, z_layer_ctr)
        # Use lfit tx, ty at (0, 0, z_layer_ctr) to avoid PHISTAGGER (±5 mm) * rz bias!
        layer_tx.append(float(lfit["tx_mm"]))
        layer_ty.append(float(lfit["ty_mm"]))

        if plane_transforms_by_ly is not None and ly in plane_transforms_by_ly:
            M_plane = np.asarray(plane_transforms_by_ly[ly], dtype=np.float64)
            _txp, _typ, _tzp, rx_p, ry_p, rz_p = params_from_se3(
                unconjugate_z(M_plane, float(z_elem0_ift[ly]))
            )
            layer_rx.append(float(1.0e3 * rx_p))
            layer_ry.append(float(1.0e3 * ry_p))
            layer_rz.append(float(1.0e3 * rz_p))
        else:
            M_plane = lfit["matrix"]
            layer_rx.append(float(lfit["rx_mrad"]))
            layer_ry.append(float(lfit["ry_mrad"]))
            layer_rz.append(float(lfit["rz_mrad"]))

        # Remove FULL 3D plane rigid transform M_plane and rotate residuals back to unrotated XY frame
        P_plane_pred = apply_se3_points(M_plane, P_src)
        R_plane = M_plane[:3, :3]
        d3_unrot = (P_dst - P_plane_pred) @ R_plane  # R_plane.T @ (P_dst - P_plane_pred)

        # Remove any small residual per-layer mean (dx, dy) and in-plane roll drz jointly
        # orthogonalized against mechanical z-stagger dz_st (Frisch-Waugh-Lovell exact OLS),
        # preventing x-dz_st covariance (corr = +0.4472) from leaking stagger slope into drz!
        xy_s = P_src[:, :2]
        xy_d = xy_s + d3_unrot[:, :2]
        mu_s = np.mean(xy_s, axis=0)
        mu_d = np.mean(xy_d, axis=0)
        xs_c = xy_s - mu_s[None, :]
        xd_c = xy_d - mu_d[None, :]
        d3_c = d3_unrot[:, :2] - np.mean(d3_unrot[:, :2], axis=0)[None, :]

        dz_st = P_src[:, 2] - z_layer_ctr  # exact +-1.99 / +-5.96 mm mechanical stagger
        denom = float(np.sum(dz_st * dz_st))
        if denom > 1.0e-12:
            x_orth = xs_c[:, 0] - (float(np.sum(xs_c[:, 0] * dz_st)) / denom) * dz_st
            y_orth = xs_c[:, 1] - (float(np.sum(xs_c[:, 1] * dz_st)) / denom) * dz_st
            dx_orth = d3_c[:, 0] - (float(np.sum(d3_c[:, 0] * dz_st)) / denom) * dz_st
            dy_orth = d3_c[:, 1] - (float(np.sum(d3_c[:, 1] * dz_st)) / denom) * dz_st
        else:
            x_orth, y_orth = xs_c[:, 0], xs_c[:, 1]
            dx_orth, dy_orth = d3_c[:, 0], d3_c[:, 1]
        orth_norm = float(np.sum(x_orth * x_orth) + np.sum(y_orth * y_orth))
        drz = (
            float(np.sum(x_orth * dy_orth) - np.sum(y_orth * dx_orth)) / orth_norm
            if orth_norm > 1.0e-12
            else 0.0
        )
        c2, s2 = math.cos(drz), math.sin(drz)
        R2 = np.array([[c2, -s2], [s2, c2]], dtype=np.float64)
        dxy = xd_c - (xs_c @ R2.T)  # [mm], shape (8, 2), zero rx/ry/rz & zero stagger-roll leakage!

        slope_y = float(np.sum(dz_st * dxy[:, 1]) / denom) if denom > 1.0e-12 else 0.0
        dy_ns = dxy[:, 1] - slope_y * dz_st

        for idx_k, k in enumerate(lkeys):
            dx_raw_list.append(float(1.0e3 * dxy[idx_k, 0]))
            dy_raw_list.append(float(1.0e3 * dxy[idx_k, 1]))
            dy_nostag_list.append(float(1.0e3 * dy_ns[idx_k]))
            dy_lmod_for_stag.append(float(dxy[idx_k, 1]))
            dz_stag_list.append(float(dz_st[idx_k]))
            mod_labels.append(f"L{k[1]}_p{k[2]}_e{'p' if k[3] > 0 else 'm'}")

    dtx_l2_l0 = float(layer_tx[2] - layer_tx[0])
    dty_l2_l0 = float(layer_ty[2] - layer_ty[0])
    rx_shear_mrad = float(-1.0e3 * dty_l2_l0 / LAYER_SPAN_L2_L0_MM)
    ry_shear_mrad = float(+1.0e3 * dtx_l2_l0 / LAYER_SPAN_L2_L0_MM)

    # Effective stagger tilt in unrotated frame: rx_stag_eff = rx_plane - d(dy_Lmod)/d(dz_stag)
    dz_arr = np.asarray(dz_stag_list, dtype=np.float64)
    dy_lmod_arr = np.asarray(dy_lmod_for_stag, dtype=np.float64)
    d_dy_lmod_dz = float(np.sum(dz_arr * dy_lmod_arr)) / max(1.0e-12, float(np.sum(dz_arr * dz_arr)))
    rx_plane_mean = float(np.mean(layer_rx))
    rx_stag_eff_mrad = float(rx_plane_mean - 1.0e3 * d_dy_lmod_dz)

    return {
        "z_elem0_ift_mm": [float(v) for v in z_elem0_ift],
        "rx_plane_mrad": rx_plane_mean,
        "ry_plane_mrad": float(np.mean(layer_ry)),
        "rz_mean_mrad": float(np.mean(layer_rz)),
        "rx_shear_mrad": rx_shear_mrad,
        "ry_shear_mrad": ry_shear_mrad,
        "rx_stag_eff_mrad": rx_stag_eff_mrad,
        "dtx_l2_l0_mm": dtx_l2_l0,
        "dty_l2_l0_mm": dty_l2_l0,
        "per_layer_tx_mm": [float(v) for v in layer_tx],
        "per_layer_ty_mm": [float(v) for v in layer_ty],
        "per_layer_rx_mrad": [float(v) for v in layer_rx],
        "per_layer_ry_mrad": [float(v) for v in layer_ry],
        "per_layer_rz_mrad": [float(v) for v in layer_rz],
        "mod_labels": mod_labels,
        "mod24_dx_raw_um": dx_raw_list,
        "mod24_dy_raw_um": dy_raw_list,
        "mod24_dy_nostag_um": dy_nostag_list,
        "mod24_dx_rms_um": float(np.sqrt(np.mean(np.square(dx_raw_list)))),
        "mod24_dy_raw_rms_um": float(np.sqrt(np.mean(np.square(dy_raw_list)))),
        "mod24_dy_nostag_rms_um": float(np.sqrt(np.mean(np.square(dy_nostag_list)))),
    }


def analyze_survey_vs_align(
    *,
    survey_txt: Path = DEFAULT_SURVEY_TXT,
    s233_align_dir: Path = DEFAULT_S233_ALIGN_DIR,
    poolcond_dir: Path = DEFAULT_CVMFS_POOLCOND,
) -> dict[str, Any]:
    """Run the complete reproducible Nov-2022 CAD Survey vs GeoModel & Tracker Alignment analysis."""
    t0 = time.time()
    survey_data = parse_cad_survey_nov22(survey_txt)
    survey_wafers = survey_data["wafers"]

    geom_probe = json.loads((s233_align_dir / "geomodel_probe.json").read_text(encoding="utf-8"))
    s233_params = json.loads((s233_align_dir / "s233_ift_align_params.json").read_text(encoding="utf-8"))
    if (
        int(s233_params.get("blinding_leaked_data_2526", -1)) != 0
        or int(s233_params.get("data_2526_sr_rows", -1)) != 0
        or int(s233_params.get("n_sr_events_in_align_fit", -1)) != 0
    ):
        raise RuntimeError("BLINDING ABORT: invalid counters in s233_ift_align_params.json")

    z_elem0_ift = [float(geom_probe["z_elem0"][f"0{l}"]) for l in range(3)]
    nom_wafers = reconstruct_aligned_wafers(geom_probe, None)
    surv_pos = {k: v["survey"] for k, v in survey_wafers.items()}

    # 1. Exact Nominal Geometry Comparison (Nov-2022 GeoModelTest vs 92edaf0d TI12Data04)
    s0_diffs = np.vstack([
        survey_wafers[k]["nom_nov22"] - nom_wafers[k]
        for k in sorted(nom_wafers)
        if k[4] == 0
    ])
    s1_st1_diffs = np.vstack([
        survey_wafers[k]["nom_nov22"] - nom_wafers[k]
        for k in sorted(nom_wafers)
        if k[4] == 1 and k[0] == 1
    ])
    s1_other_diffs = np.vstack([
        survey_wafers[k]["nom_nov22"] - nom_wafers[k]
        for k in sorted(nom_wafers)
        if k[4] == 1 and k[0] != 1
    ])
    n_s1_6sig_match = 0
    for k in sorted(nom_wafers):
        if k[4] != 1:
            continue
        z_92 = float(nom_wafers[k][2])
        z_22 = float(survey_wafers[k]["nom_nov22"][2])
        z_6g = float(f"{z_92:.6g}")
        if abs(z_22 - z_6g) < 1.0e-3:
            n_s1_6sig_match += 1

    nominal_comparison = {
        "side0_count": int(s0_diffs.shape[0]),
        "side0_max_abs_dxyz_mm": [float(np.max(np.abs(s0_diffs[:, i]))) for i in range(3)],
        "side1_st1_max_abs_dxyz_mm": [float(np.max(np.abs(s1_st1_diffs[:, i]))) for i in range(3)],
        "side1_st023_max_abs_dxyz_mm": [float(np.max(np.abs(s1_other_diffs[:, i]))) for i in range(3)],
        "side1_6sigfig_match_count": int(n_s1_6sig_match),
        "z_elem0_ift_mm": z_elem0_ift,
        "z_ift_centroid_mm": float(np.mean([nom_wafers[k][2] for k in nom_wafers if k[0] == 0])),
        "geomodel_unchanged_since_nov2022": bool(float(np.max(np.abs(s0_diffs))) < 1.0e-9),
    }

    # 2. Bimodal Wafer Separation (1.265 mm CAD vs 0.885 mm GeoModel) + CAD x-offset artifact
    nom_dz_sep = []
    cad_dz_sep = []
    sign_matches = 0
    cad_x_anomalies: list[dict[str, Any]] = []
    for st in range(4):
        for ly in range(3):
            for phi in range(4):
                for eta in (-1, 1):
                    dn = nom_wafers[(st, ly, phi, eta, 1)] - nom_wafers[(st, ly, phi, eta, 0)]
                    dc = surv_pos[(st, ly, phi, eta, 1)] - surv_pos[(st, ly, phi, eta, 0)]
                    nom_dz_sep.append(abs(float(dn[2])))
                    cad_dz_sep.append(abs(float(dc[2])))
                    if (dn[2] * dc[2]) > 0.0:
                        sign_matches += 1
                    if abs(float(dc[0])) > 0.05:
                        cad_x_anomalies.append({
                            "station": st, "layer": ly, "phi": phi, "eta": eta,
                            "dx_side1_minus_side0_mm": float(dc[0]),
                        })

    # 3. Raw Survey 6-DOF rigid-body fits (`side0` vs `modCtr`) & per-station bimodal diagnostics
    nom_s0 = _module_centers(nom_wafers, mode="side0")
    nom_mc = _module_centers(nom_wafers, mode="modCtr")
    surv_s0 = _module_centers(surv_pos, mode="side0")
    surv_mc = _module_centers(surv_pos, mode="modCtr")

    raw_fits_s0: dict[str, Any] = {}
    raw_fits_mc: dict[str, Any] = {}
    bimodal_by_station: dict[str, Any] = {}
    for st in range(4):
        keys_st = [k for k in sorted(nom_mc) if k[0] == st]
        P_s0 = np.vstack([nom_s0[k] for k in keys_st])
        Q_s0 = np.vstack([surv_s0[k] for k in keys_st])
        P_mc = np.vstack([nom_mc[k] for k in keys_st])
        Q_mc = np.vstack([surv_mc[k] for k in keys_st])
        f_s0 = fit_rigid_se3_kabsch(P_s0, Q_s0, STATION_Z_PIVOTS_MM[st])
        f_mc = fit_rigid_se3_kabsch(P_mc, Q_mc, STATION_Z_PIVOTS_MM[st])
        raw_fits_s0[f"St{st}"] = _strip_matrix(f_s0)
        raw_fits_mc[f"St{st}"] = _strip_matrix(f_mc)

        z1_lt_z0 = [
            k for k in keys_st
            if float(nom_wafers[(*k, 1)][2] - nom_wafers[(*k, 0)][2]) < 0.0
        ]
        z1_gt_z0 = [
            k for k in keys_st
            if float(nom_wafers[(*k, 1)][2] - nom_wafers[(*k, 0)][2]) > 0.0
        ]
        dz_s0_lt = float(np.mean([surv_s0[k][2] - nom_s0[k][2] for k in z1_lt_z0]))
        dz_s0_gt = float(np.mean([surv_s0[k][2] - nom_s0[k][2] for k in z1_gt_z0]))
        dz_mc_lt = float(np.mean([surv_mc[k][2] - nom_mc[k][2] for k in z1_lt_z0]))
        dz_mc_gt = float(np.mean([surv_mc[k][2] - nom_mc[k][2] for k in z1_gt_z0]))
        bimodal_by_station[f"St{st}"] = {
            "n_z1_lt_z0": len(z1_lt_z0),
            "n_z1_gt_z0": len(z1_gt_z0),
            "side0_dz_lobe_split_mm": dz_s0_lt - dz_s0_gt,
            "modctr_dz_lobe_split_mm": dz_mc_lt - dz_mc_gt,
            "side0_raw_sigma_z_um": float(1.0e3 * np.std(Q_s0[:, 2] - P_s0[:, 2])),
            "modctr_raw_sigma_z_um": float(1.0e3 * np.std(Q_mc[:, 2] - P_mc[:, 2])),
            "side0_rigid_fit_z_rms_um": f_s0["res_rms_um"][2],
            "modctr_rigid_fit_z_rms_um": f_mc["res_rms_um"][2],
            "side0_tz_mm": f_s0["tz_mm"],
            "modctr_tz_mm": f_mc["tz_mm"],
        }

    # Joint St1-3 rigid-body fit
    keys_123 = [k for k in sorted(nom_mc) if k[0] in (1, 2, 3)]
    fit_123_s0 = fit_rigid_se3_kabsch(
        np.vstack([nom_s0[k] for k in keys_123]),
        np.vstack([surv_s0[k] for k in keys_123]),
        JOINT_ST123_Z_PIVOT_MM,
    )
    fit_123_mc = fit_rigid_se3_kabsch(
        np.vstack([nom_mc[k] for k in keys_123]),
        np.vstack([surv_mc[k] for k in keys_123]),
        JOINT_ST123_Z_PIVOT_MM,
    )
    raw_fits_s0["Joint_St123"] = _strip_matrix(fit_123_s0)
    raw_fits_mc["Joint_St123"] = _strip_matrix(fit_123_mc)

    # Frame-invariant inter-station distances (`modCtr`)
    st_centroids_nom = {
        st: np.mean(np.vstack([nom_mc[k] for k in nom_mc if k[0] == st]), axis=0) for st in range(4)
    }
    st_centroids_surv = {
        st: np.mean(np.vstack([surv_mc[k] for k in surv_mc if k[0] == st]), axis=0) for st in range(4)
    }
    inter_station_distances: dict[str, Any] = {}
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (1, 3)):
        dn = float(np.linalg.norm(st_centroids_nom[b] - st_centroids_nom[a]))
        ds = float(np.linalg.norm(st_centroids_surv[b] - st_centroids_surv[a]))
        inter_station_distances[f"St{b}_minus_St{a}"] = {
            "nominal_mm": dn,
            "survey_mm": ds,
            "delta_mm": ds - dn,
        }

    # 4. Load all alignment POOL files & compare Survey vs every alignment in each St1-3 frame
    pool_sources: dict[str, Path | None] = {
        "Nominal": None,
        "FASER-04_2022": poolcond_dir / "FASER-04_2022_Align.pool.root",
        "FASER-06_2023": poolcond_dir / "FASER-06_2023_Align.pool.root",
        "FASER-06_2024": poolcond_dir / "FASER-06_2024_Align.pool.root",
        "FASER-06_2025": poolcond_dir / "FASER-06_2025_Align.pool.root",
        "Oscar_inputforalign4": s233_align_dir / "oscar_ref" / "FASER-06_Align.pool.root",
        "S233_2022": s233_align_dir / "FASER-S233_2022_Align.pool.root",
        "S233_2023": s233_align_dir / "FASER-S233_2023_Align.pool.root",
        "S233_24pre": s233_align_dir / "FASER-S233_24pre_Align.pool.root",
        "S233_24CN": s233_align_dir / "FASER-S233_24CN_Align.pool.root",
        "S233_24post": s233_align_dir / "FASER-S233_24post_Align.pool.root",
        "S233_2025": s233_align_dir / "FASER-S233_2025_Align.pool.root",
        "S233_2026": s233_align_dir / "FASER-S233_2026_Align.pool.root",
    }
    loaded_pools: dict[str, dict[str, dict[int, np.ndarray]] | None] = {}
    for name, ppath in pool_sources.items():
        if ppath is None:
            loaded_pools[name] = None
        else:
            if not ppath.is_file():
                raise FileNotFoundError(f"FAIL-CLOSED INPUT GUARD: required POOL file missing for {name}: {ppath}")
            loaded_pools[name] = read_pool_transforms_uproot(ppath)

    plane_id_by_st_ly = {
        (int(p["station"]), int(p["layer"])): int(pid_s)
        for pid_s, p in geom_probe["plane_id_map"].items()
    }

    # Transform Survey into Nominal St1-3 frame first (reference for shear & 24-module pattern)
    keys_st0 = [k for k in sorted(nom_mc) if k[0] == 0]
    P_nom_st0 = np.vstack([nom_mc[k] for k in keys_st0])
    P_nom_123 = np.vstack([nom_mc[k] for k in keys_123])
    Q_surv_st0 = np.vstack([surv_mc[k] for k in keys_st0])
    Q_surv_123 = np.vstack([surv_mc[k] for k in keys_123])

    M_surv_to_nom123 = fit_rigid_se3_kabsch(Q_surv_123, P_nom_123, JOINT_ST123_Z_PIVOT_MM)["matrix"]
    surv_in_nom123_st0 = {
        k: apply_se3_points(M_surv_to_nom123, surv_mc[k][None, :])[0] for k in keys_st0
    }
    survey_shear_mod24 = _extract_st0_shear_and_mod24(surv_in_nom123_st0, nom_mc, z_elem0_ift)

    survey_in_frames: dict[str, Any] = {}
    shear_table: dict[str, Any] = {"Survey_in_Nom123": survey_shear_mod24}
    mod24_correlations: dict[str, Any] = {}

    surv_dy_raw = np.asarray(survey_shear_mod24["mod24_dy_raw_um"], dtype=np.float64)
    surv_dy_ns = np.asarray(survey_shear_mod24["mod24_dy_nostag_um"], dtype=np.float64)
    surv_dx_raw = np.asarray(survey_shear_mod24["mod24_dx_raw_um"], dtype=np.float64)

    for tag_name, pdict in loaded_pools.items():
        al_wafers = reconstruct_aligned_wafers(geom_probe, pdict)
        al_mc = _module_centers(al_wafers, mode="modCtr")
        A_123 = np.vstack([al_mc[k] for k in keys_123])
        A_st0 = np.vstack([al_mc[k] for k in keys_st0])

        # Fit exact SE(3) mapping Survey St1-3 -> Alignment St1-3, then map Survey St0 into A's frame
        M_s_to_a = fit_rigid_se3_kabsch(Q_surv_123, A_123, JOINT_ST123_Z_PIVOT_MM)["matrix"]
        S_st0_in_A = apply_se3_points(M_s_to_a, Q_surv_st0)

        fit_surv_in_A = fit_rigid_se3_kabsch(P_nom_st0, S_st0_in_A, STATION_Z_PIVOTS_MM[0])
        fit_actual_A = fit_rigid_se3_kabsch(P_nom_st0, A_st0, STATION_Z_PIVOTS_MM[0])

        # d(z01) along St1-3 z-axis
        c0_s = np.mean(S_st0_in_A, axis=0)
        c1_a = np.mean(np.vstack([al_mc[k] for k in al_mc if k[0] == 1]), axis=0)
        c0_a = np.mean(A_st0, axis=0)
        nom_z01 = float(st_centroids_nom[0][2] - st_centroids_nom[1][2])
        dz01_surv = float((c0_s[2] - c1_a[2]) - nom_z01)
        dz01_act = float((c0_a[2] - c1_a[2]) - nom_z01)

        survey_in_frames[tag_name] = {
            "survey_in_frame": {**_strip_matrix(fit_surv_in_A), "d_z01_mm": dz01_surv},
            "actual_alignment": {**_strip_matrix(fit_actual_A), "d_z01_mm": dz01_act},
            "actual_minus_survey": {
                "tx_mm": fit_actual_A["tx_mm"] - fit_surv_in_A["tx_mm"],
                "ty_mm": fit_actual_A["ty_mm"] - fit_surv_in_A["ty_mm"],
                "tz_mm": fit_actual_A["tz_mm"] - fit_surv_in_A["tz_mm"],
                "rx_mrad": fit_actual_A["rx_mrad"] - fit_surv_in_A["rx_mrad"],
                "ry_mrad": fit_actual_A["ry_mrad"] - fit_surv_in_A["ry_mrad"],
                "rz_mrad": fit_actual_A["rz_mrad"] - fit_surv_in_A["rz_mrad"],
                "d_z01_mm": dz01_act - dz01_surv,
            },
        }

        if tag_name != "Nominal":
            al_st0_dict = {k: al_mc[k] for k in keys_st0}
            st0_plane_tfs: dict[int, np.ndarray] | None = None
            if pdict is not None:
                G_st0 = pdict.get("/Tracker/Align/Stations", {}).get(
                    plane_id_by_st_ly[(0, 0)], np.eye(4, dtype=np.float64)
                )
                st0_plane_tfs = {
                    ly: G_st0 @ pdict.get("/Tracker/Align/Planes", {}).get(
                        plane_id_by_st_ly[(0, ly)], np.eye(4, dtype=np.float64)
                    )
                    for ly in range(3)
                }
            sh = _extract_st0_shear_and_mod24(
                al_st0_dict, nom_mc, z_elem0_ift, plane_transforms_by_ly=st0_plane_tfs
            )
            shear_table[tag_name] = sh

            al_dy_raw = np.asarray(sh["mod24_dy_raw_um"], dtype=np.float64)
            al_dy_ns = np.asarray(sh["mod24_dy_nostag_um"], dtype=np.float64)
            al_dx_raw = np.asarray(sh["mod24_dx_raw_um"], dtype=np.float64)
            r_dy_raw, p_dy_raw = _pearson_r_and_p(surv_dy_raw, al_dy_raw)
            r_dy_ns, p_dy_ns = _pearson_r_and_p(surv_dy_ns, al_dy_ns)
            r_dx_raw, p_dx_raw = _pearson_r_and_p(surv_dx_raw, al_dx_raw)
            mod24_correlations[tag_name] = {
                "raw_dy_pearson_r": r_dy_raw,
                "raw_dy_p_value": p_dy_raw,
                "nostag_dy_pearson_r": r_dy_ns,
                "nostag_dy_p_value": p_dy_ns,
                "raw_dx_pearson_r": r_dx_raw,
                "raw_dx_p_value": p_dx_raw,
                "survey_dy_nostag_rms_um": survey_shear_mod24["mod24_dy_nostag_rms_um"],
                "align_dy_nostag_rms_um": sh["mod24_dy_nostag_rms_um"],
                "residual_rms_um": float(np.sqrt(np.mean(np.square(al_dy_ns - surv_dy_ns)))),
                "survey_dy_nostag_um": survey_shear_mod24["mod24_dy_nostag_um"],
                "align_dy_nostag_um": sh["mod24_dy_nostag_um"],
                "mod_labels": sh["mod_labels"],
            }

    # 5. FASER-06 Pivot-Arm Trap Quantification (naive C2 vs re-conjugated C3 across all 7 dz_geo)
    pivot_trap: dict[str, Any] = {}
    for pname in ("FASER-04_2022", "Oscar_inputforalign4", "FASER-06_2023", "FASER-06_2024", "FASER-06_2025"):
        pdict = loaded_pools.get(pname)
        if pdict is None:
            raise FileNotFoundError(f"FAIL-CLOSED PIVOT AUDIT: missing POOL dict for {pname}")
        G_st0 = pdict.get("/Tracker/Align/Stations", {}).get(
            plane_id_by_st_ly[(0, 0)], np.eye(4, dtype=np.float64)
        )
        by_dz: dict[str, Any] = {}
        for tag, dz in DZ_GRID:
            dx_l, dy_l, dz_l = [], [], []
            max_reconj_err = 0.0
            for ly in range(3):
                pid = plane_id_by_st_ly[(0, ly)]
                G_pl = G_st0 @ pdict.get("/Tracker/Align/Planes", {}).get(pid, np.eye(4, dtype=np.float64))
                leak = compute_pivot_arm_leak(G_pl, dz)
                dx_l.append(float(leak[0]))
                dy_l.append(float(1.0e3 * leak[1]))  # um
                dz_l.append(float(1.0e3 * leak[2]))  # um
                # Verify Formula B eliminates leak to < 1e-12 mm
                G_fix = reconjugate_plane_pure_dz_shift(G_pl, dz)
                T_p = np.eye(4, dtype=np.float64)
                T_p[2, 3] = float(dz)
                max_reconj_err = max(max_reconj_err, float(np.max(np.abs((G_fix @ T_p) - (T_p @ G_pl)))))
            by_dz[tag] = {
                "dz_geo_mm": float(dz),
                "spurious_dx_l012_mm": dx_l,
                "spurious_dy_l012_um": dy_l,
                "spurious_dz_l012_um": dz_l,
                "mean_spurious_dx_mm": float(np.mean(dx_l)),
                "mean_spurious_dy_um": float(np.mean(dy_l)),
                "intra_ift_dy_shear_um": float(max(dy_l) - min(dy_l)),
                "reconjugated_c3_max_err_mm": max_reconj_err,
            }
        pivot_trap[pname] = by_dz

    # 6. Quantitative dz_IFT Gap Decomposition (Survey -27.772 mm vs S233 -24.33..-25.96 mm)
    bench4_path = s233_align_dir / "s233_4way_align_benchmark.json"
    closure_path = s233_align_dir / "s233_post_align_7era_closure.json"
    if not bench4_path.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED INPUT GUARD: missing {bench4_path}")
    if not closure_path.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED INPUT GUARD: missing {closure_path}")

    b4 = json.loads(bench4_path.read_text(encoding="utf-8"))
    cl7 = json.loads(closure_path.read_text(encoding="utf-8"))
    for label, payload in (("s233_4way_align_benchmark.json", b4), ("s233_post_align_7era_closure.json", cl7)):
        if (
            int(payload.get("blinding_leaked_data_2526", -1)) != 0
            or int(payload.get("data_2526_sr_rows", -1)) != 0
            or int(payload.get("n_sr_events_in_align_fit", -1)) != 0
        ):
            raise RuntimeError(f"BLINDING ABORT: invalid blinding counters in {label}")

    kappa_dqop_per_mm = 1.0423e-3
    mc_null_dqop = float(
        s233_params.get("mc_null_test", {}).get("dqop_dty4_p100_gev_inv_rad", -1.04e-3)
    )
    era_dz_table: dict[str, Any] = {}
    weighted_mean_dqop0: dict[str, Any] = {}

    # Re-derive exact calibrated slope kappa = d(dqop/dty4) / d(dz_applied) dynamically from bench4 & s233_params
    slopes = []
    for yr, ekey_ref in (("2023", "2023"), ("2024", "24CN")):
        ym = b4.get("matrix", {}).get(yr, {})
        efit_yr = s233_params.get("era_fits", {}).get(ekey_ref)
        if "official" in ym and "s233" in ym and efit_yr:
            dz_app_yr = float(efit_yr["alpha_base_applied"][2])
            dq_off = ym["official"].get("dqop_dty4_p100_gev_inv_rad")
            dq_s233 = ym["s233"].get("dqop_dty4_p100_gev_inv_rad")
            if dq_off is not None and dq_s233 is not None and abs(dz_app_yr) > 1.0:
                slopes.append(float(dq_off - dq_s233) / abs(dz_app_yr))
    if slopes:
        kappa_dqop_per_mm = float(np.mean(slopes))

    w_sum = 0.0
    wz_sum = 0.0
    wz_mc_sum = 0.0
    eras_included_w: list[str] = []
    for ekey in ("2022", "2023", "24pre", "24CN", "24post", "2025", "2026"):
        efit = s233_params.get("era_fits", {}).get(ekey)
        ecl = cl7.get("eras", {}).get(ekey)
        if not efit or not ecl or ecl.get("skipped", False):
            continue
        dz_app = float(efit["alpha_base_applied"][2])
        sig6 = efit.get("sigma_6dof")
        err_dz_s233 = float(sig6[2]) if isinstance(sig6, (list, tuple)) and len(sig6) >= 3 else float("nan")
        tz4_res = float(ecl.get("tz_s_ty4_mm", 0.0))
        err_tz4 = float(ecl.get("err_tz_s_ty4_mm", float("nan")))
        dqop = float(ecl.get("dqop_dty4_p100_gev_inv_rad", float("nan")))
        err_dqop = float(ecl.get("err_dqop_dty4_p100", float("nan")))
        dz_from_dqop0 = dz_app - dqop / kappa_dqop_per_mm if math.isfinite(dqop) else float("nan")
        dz_from_dqop_mc = dz_app - (dqop - mc_null_dqop) / kappa_dqop_per_mm if math.isfinite(dqop) else float("nan")
        err_dz_dqop = abs(err_dqop / kappa_dqop_per_mm) if math.isfinite(err_dqop) else float("nan")
        era_dz_table[ekey] = {
            "dz_s233_applied_mm": dz_app,
            "err_dz_s233_mm": err_dz_s233,
            "closure_tz_s_ty4_mm": tz4_res,
            "err_tz_s_ty4_mm": err_tz4,
            "implied_dz_from_tz4_mm": dz_app + tz4_res,
            "closure_dqop_dty4_gev_inv_rad": dqop,
            "err_dqop_dty4": err_dqop,
            "implied_dz_at_dqop_zero_mm": dz_from_dqop0,
            "implied_dz_at_dqop_mc_null_mm": dz_from_dqop_mc,
            "err_implied_dz_dqop_mm": err_dz_dqop,
            "n_dqop_p100": int(ecl.get("n_dqop_p100", 0)),
        }
        if ekey != "2026" and math.isfinite(dz_from_dqop0) and math.isfinite(err_dz_dqop) and err_dz_dqop > 0.0:
            w = 1.0 / (err_dz_dqop * err_dz_dqop)
            w_sum += w
            wz_sum += w * dz_from_dqop0
            wz_mc_sum += w * dz_from_dqop_mc
            eras_included_w.append(ekey)
    if w_sum > 0.0:
        err_w = 1.0 / math.sqrt(w_sum)
        weighted_mean_dqop0 = {
            "eras_included": eras_included_w,
            "dz_at_dqop_zero_mm": wz_sum / w_sum,
            "dz_at_dqop_mc_null_mm": wz_mc_sum / w_sum,
            "err_mm": err_w,
        }

    survey_dz_mm = float(raw_fits_mc["St0"]["tz_mm"])
    dz_s233_24_ref = float(era_dz_table.get("24CN", {}).get("dz_s233_applied_mm", -25.220))
    sweep_predictions = []
    for tag, dz in DZ_GRID:
        sweep_predictions.append({
            "tag": tag,
            "dz_geo_mm": float(dz),
            "residual_vs_s233_24_mm": float(dz - dz_s233_24_ref),
            "residual_vs_dqop0_mean_mm": float(dz - weighted_mean_dqop0.get("dz_at_dqop_zero_mm", -26.92)),
            "residual_vs_survey_mm": float(dz - survey_dz_mm),
            "pred_dqop_if_true_s233_24": float(kappa_dqop_per_mm * (dz - dz_s233_24_ref)),
            "pred_dqop_if_true_dqop0": float(kappa_dqop_per_mm * (dz - weighted_mean_dqop0.get("dz_at_dqop_zero_mm", -26.92))),
            "pred_dqop_if_true_survey": float(kappa_dqop_per_mm * (dz - survey_dz_mm)),
        })

    # Build Track-4 Plot-Contract views (fig01 & tab01 exact 1:1 keys)
    bimodal_stations_t4 = {
        st_k: {
            "side0_rms_z_um": rec["side0_rigid_fit_z_rms_um"],
            "modctr_rms_z_um": rec["modctr_rigid_fit_z_rms_um"],
            "dz_mm": rec["modctr_tz_mm"],
        }
        for st_k, rec in bimodal_by_station.items()
    }
    _shear_label_map = (
        ("Survey_in_Nom123", "Survey_Nom123"),
        ("FASER-06_2023", "FASER06_2023"),
        ("FASER-06_2024", "FASER06_2024"),
        ("Oscar_inputforalign4", "Oscar_4"),
        ("S233_2022", "S233_2022"),
        ("S233_2023", "S233_2023"),
        ("S233_24pre", "S233_24pre"),
        ("S233_2025", "S233_2025"),
    )
    interlayer_shear_t4: dict[str, Any] = {}
    for src_k, dst_k in _shear_label_map:
        if src_k in shear_table:
            srec = shear_table[src_k]
            interlayer_shear_t4[dst_k] = {
                "rx_shear_mrad": srec["rx_shear_mrad"],
                "ry_shear_mrad": srec["ry_shear_mrad"],
                "rx_plane_mrad": srec["rx_plane_mrad"],
                "ry_plane_mrad": srec["ry_plane_mrad"],
                "rx_stag_eff_mrad": srec["rx_stag_eff_mrad"],
                "rz_mrad": srec["rz_mean_mrad"],
            }
    module24_corr_t4: dict[str, Any] = {}
    for src_k, dst_k in _shear_label_map:
        if src_k in mod24_correlations:
            mrec = mod24_correlations[src_k]
            module24_corr_t4[dst_k] = {
                "r_no_stagger": mrec["nostag_dy_pearson_r"],
                "p_value": mrec["nostag_dy_p_value"],
                "rms_align_um": mrec["align_dy_nostag_rms_um"],
                "r_raw": mrec["raw_dy_pearson_r"],
                "p_value_raw": mrec["raw_dy_p_value"],
            }
    dz_comparison_t4: dict[str, Any] = {}
    w_s233 = 0.0
    wz_s233 = 0.0
    for ekey in ("2022", "2023", "24pre", "24CN", "24post", "2025"):
        if ekey in era_dz_table:
            erec = era_dz_table[ekey]
            dz_comparison_t4[ekey] = {
                "dz_s233_mm": erec["dz_s233_applied_mm"],
                "err_s233_mm": erec["err_dz_s233_mm"],
                "dz_dqop0_mm": erec["implied_dz_at_dqop_zero_mm"],
                "err_dqop0_mm": erec["err_implied_dz_dqop_mm"],
            }
            es = erec["err_dz_s233_mm"]
            if ekey in ("2022", "2023", "24CN", "2025") and math.isfinite(es) and es > 0.0:
                ws = 1.0 / (es * es)
                w_s233 += ws
                wz_s233 += ws * erec["dz_s233_applied_mm"]
    if weighted_mean_dqop0:
        dz_comparison_t4["Mean_22_25"] = {
            "dz_s233_mm": (wz_s233 / w_s233) if w_s233 > 0.0 else float("nan"),
            "err_s233_mm": (1.0 / math.sqrt(w_s233)) if w_s233 > 0.0 else float("nan"),
            "dz_dqop0_mm": weighted_mean_dqop0["dz_at_dqop_zero_mm"],
            "err_dqop0_mm": weighted_mean_dqop0["err_mm"],
        }

    return {
        "schema_version": "s234_survey_vs_align_v1",
        "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "inputs": {
            "survey_txt": str(survey_txt),
            "s233_align_dir": str(s233_align_dir),
            "poolcond_dir": str(poolcond_dir),
            "delta_faser_mm": survey_data["delta_faser_mm"],
        },
        "nominal_comparison": nominal_comparison,
        "bimodal_wafer_spacing": {
            "geomodel_gap_mm": float(np.mean(nom_dz_sep)),
            "cad_survey_gap_mm": float(np.mean(cad_dz_sep)),
            "geomodel_wafer_sep_mm": float(np.mean(nom_dz_sep)),
            "cad_survey_wafer_sep_mm": float(np.mean(cad_dz_sep)),
            "half_diff_lobe_mm": 0.5 * (float(np.mean(cad_dz_sep)) - float(np.mean(nom_dz_sep))),
            "sign_agreement_count": int(sign_matches),
            "total_modules": 96,
            "cad_x_offset_anomalies": cad_x_anomalies,
            "stations": bimodal_stations_t4,
            "by_station": bimodal_by_station,
        },
        "interlayer_shear": interlayer_shear_t4,
        "module24_correlation": module24_corr_t4,
        "dz_comparison": dz_comparison_t4,
        "rigid_body_6dof_raw": {
            "side0": raw_fits_s0,
            "modCtr": raw_fits_mc,
            "inter_station_distances_modCtr": inter_station_distances,
        },
        "survey_in_alignment_frames": survey_in_frames,
        "inter_layer_shear_and_stagger": shear_table,
        "mod24_correlation": mod24_correlations,
        "faser06_pivot_trap": pivot_trap,
        "dz_gap_decomposition": {
            "survey_dz_mm": survey_dz_mm,
            "kappa_dqop_dty4_per_mm": kappa_dqop_per_mm,
            "mc_null_dqop_dty4": mc_null_dqop,
            "per_era_closure_vs_dqop": era_dz_table,
            "weighted_mean_2022_2025": weighted_mean_dqop0,
            "sweep_predictions": sweep_predictions,
        },
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
    }


# ---------------------------------------------------------------------------
# 5. 3D GeoModel / Geant4 / ACTS Clearance Analyzer (`s234_geomodel_clearance.json`)
# ---------------------------------------------------------------------------

def _query_geomdb_clearances(geomdb_path: Path) -> dict[str, Any]:
    """Read exact `SCT`, `Emulsion`, `Veto`, `VetoNu` top-level & radiator tables from `geomDB_sqlite` (fail-closed)."""
    if not geomdb_path.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED GEOMDB GUARD: geomDB_sqlite missing: {geomdb_path}")
    out: dict[str, Any] = {"source": str(geomdb_path), "queried_live": False}
    con = sqlite3.connect(f"file:{geomdb_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        out["sct_toplevel"] = {
            int(r[0]): {"label": str(r[8]), "x": float(r[1]), "y": float(r[2]), "z": float(r[3])}
            for r in cur.execute("SELECT * FROM SCTTOPLEVEL_DATA").fetchall()
        }
        out["emulsion_toplevel"] = {
            int(r[0]): {"label": str(r[8]), "x": float(r[1]), "y": float(r[2]), "z": float(r[3])}
            for r in cur.execute("SELECT * FROM EMULSIONTOPLEVEL_DATA").fetchall()
        }
        out["veto_toplevel"] = {
            int(r[0]): {"label": str(r[8]), "x": float(r[1]), "y": float(r[2]), "z": float(r[3])}
            for r in cur.execute("SELECT * FROM VETOTOPLEVEL_DATA").fetchall()
        }
        out["vetonu_toplevel"] = {
            int(r[0]): {"label": str(r[8]), "x": float(r[1]), "y": float(r[2]), "z": float(r[3])}
            for r in cur.execute("SELECT * FROM VETONUTOPLEVEL_DATA").fetchall()
        }
        out["veto_radiator_general"] = {
            int(r[0]): {"width": float(r[1]), "length": float(r[2]), "thickness": float(r[3]), "material": str(r[4])}
            for r in cur.execute("SELECT * FROM VETORADIATORGENERAL_DATA").fetchall()
        }
        out["veto_absorber_general"] = {
            int(r[0]): {"width": float(r[1]), "length": float(r[2]), "thickness": float(r[3]), "material": str(r[4])}
            for r in cur.execute("SELECT * FROM VETOABSORBERGENERAL_DATA").fetchall()
        }
        out["emulsion_plates"] = {
            int(r[0]): {"dx": float(r[1]), "dy": float(r[2]), "dz": float(r[3]), "material": str(r[7])}
            for r in cur.execute("SELECT * FROM EMULSIONPLATES_DATA").fetchall()
        }
        out["queried_live"] = True
    finally:
        con.close()
    return out


def analyze_geomodel_clearance(geomdb_path: Path = DEFAULT_CVMFS_GEOMDB) -> dict[str, Any]:
    """
    Compute exact 3D GeoModel/Geant4 & ACTS `TrackingGeometry` bounding boxes, clearances,
    and upstream/downstream overlap depths derived LIVE from `geomDB_sqlite` across all 7
    `DZ_GRID` points plus the `+27.0 mm` MC downstream collision trap (`audit_geomodel_234.md` §§2-3).
    """
    t0 = time.time()
    db_info = _query_geomdb_clearances(geomdb_path)

    # Derive exact top-level Z coordinates LIVE from queried geomDB_sqlite rows!
    sct_tl = db_info["sct_toplevel"]
    em_tl = db_info["emulsion_toplevel"]
    veto_tl = db_info["veto_toplevel"]
    vnu_tl = db_info["vetonu_toplevel"]
    rad_gen = db_info["veto_radiator_general"]
    abs_gen = db_info["veto_absorber_general"]

    ift_nom_z = float(sct_tl[8]["z"]) + float(sct_tl[9]["z"])  # SCT(+1237.40) + Interface(-3097.55)
    st1_z_center = float(sct_tl[8]["z"]) + float(sct_tl[4]["z"])  # +1237.40 - 1190.0 = +47.40
    em03_z_center = float(em_tl[2]["z"])  # -2510.27
    em04_z_center = float(em_tl[3]["z"])  # -2505.68
    em_half_z = 580.000  # EmulsionPlates.cxx: full EmulsionStationA box half-length (1160.0 / 2)
    em_boxback_thick = 20.000  # 20 mm stainless-steel BoxBack at downstream face of EmulsionStationA
    em03_zmax = em03_z_center + em_half_z  # -1930.270
    em04_zmax = em04_z_center + em_half_z  # -1925.680

    veto_z_root = float(veto_tl[6]["z"])  # -1694.65
    veto_stA_z_center = veto_z_root + float(veto_tl[7]["z"])  # -1779.65
    veto_stA_half_z_fn03 = 20.255
    veto_stA_half_z_fn04 = 21.255
    veto_rad_fn04_z = veto_z_root + float(veto_tl[9]["z"])  # -1694.65
    veto_rad_fn05_z = veto_z_root + float(veto_tl[12]["z"])  # -1744.65
    veto_abs_fn05_z = veto_z_root + float(veto_tl[13]["z"])  # -1693.15
    pb_thick_live = float(rad_gen[0]["thickness"])
    w_thick_live = float(rad_gen[1]["thickness"])
    gr_thick_live = float(abs_gen[0]["thickness"])
    vnu_z_center = float(vnu_tl[0]["z"]) + float(vnu_tl[1]["z"])  # -3112.0
    vnu_half_z = 20.505

    # Exact GeoModel dimensions verified in audit_geomodel_234.md §2.2
    ift_half_xy = 160.005  # 320.01 / 2 mm
    ift_half_z = 47.405    # 94.81 / 2 mm
    ift_p0_si_half_span = 31.5 + 6.5425  # 38.0425 mm from station center -> z_min_si = -1898.1925
    acts_st0_half_z = 50.0  # CuboidVolumeBuilder length.z = 100.0 mm

    emulsion_zmax_by_tag = {
        "FASERNU-03": em03_zmax,
        "FASERNU-04": em04_zmax,
        "FASERNU-05": em04_zmax,
        "FASERNU-CALONU": None,  # Emulsion absent!
    }
    emulsion_boxback_by_tag = {
        "FASERNU-03": {
            "x_mm": [float(em_tl[2]["x"]) - 125.0, float(em_tl[2]["x"]) + 125.0],
            "y_mm": [float(em_tl[2]["y"]) - 150.0, float(em_tl[2]["y"]) + 150.0],
            "z_mm": [em03_zmax - em_boxback_thick, em03_zmax],
        },
        "FASERNU-04": {
            "x_mm": [float(em_tl[3]["x"]) - 125.0, float(em_tl[3]["x"]) + 125.0],
            "y_mm": [float(em_tl[3]["y"]) - 150.0, float(em_tl[3]["y"]) + 150.0],
            "z_mm": [em04_zmax - em_boxback_thick, em04_zmax],
        },
        "FASERNU-05": {
            "x_mm": [float(em_tl[3]["x"]) - 125.0, float(em_tl[3]["x"]) + 125.0],
            "y_mm": [float(em_tl[3]["y"]) - 150.0, float(em_tl[3]["y"]) + 150.0],
            "z_mm": [em04_zmax - em_boxback_thick, em04_zmax],
        },
    }
    veto_stA_zmin_by_tag = {
        "FASERNU-03": veto_stA_z_center - veto_stA_half_z_fn03,
        "FASERNU-04": veto_stA_z_center - veto_stA_half_z_fn04,
        "FASERNU-05": veto_stA_z_center - veto_stA_half_z_fn04,
        "FASERNU-CALONU": veto_stA_z_center - veto_stA_half_z_fn04,
    }

    em_w_dz_fn04 = float(db_info["emulsion_plates"][1]["dz"])  # 1041.71 mm
    volumes_nominal = {
        "VetoNuStationA": {
            "x_mm": [float(vnu_tl[0]["x"]) - 150.0, float(vnu_tl[0]["x"]) + 150.0],
            "y_mm": [float(vnu_tl[0]["y"]) - 175.0, float(vnu_tl[0]["y"]) + 175.0],
            "z_mm": [vnu_z_center - vnu_half_z, vnu_z_center + vnu_half_z],
        },
        "EmulsionStationA_FASERNU03": {
            "x_mm": emulsion_boxback_by_tag["FASERNU-03"]["x_mm"],
            "y_mm": emulsion_boxback_by_tag["FASERNU-03"]["y_mm"],
            "z_mm": [em03_z_center - em_half_z, em03_zmax],
        },
        "EmulsionStationA_FASERNU04_05": {
            "x_mm": emulsion_boxback_by_tag["FASERNU-04"]["x_mm"],
            "y_mm": emulsion_boxback_by_tag["FASERNU-04"]["y_mm"],
            "z_mm": [em04_z_center - em_half_z, em04_zmax],
        },
        "Emulsion_Tungsten_FASERNU04_05": {
            "x_mm": emulsion_boxback_by_tag["FASERNU-04"]["x_mm"],
            "y_mm": emulsion_boxback_by_tag["FASERNU-04"]["y_mm"],
            "z_mm": [em04_zmax - em_boxback_thick - em_w_dz_fn04, em04_zmax - em_boxback_thick],
        },
        "Emulsion_BoxBack_FASERNU04_05": emulsion_boxback_by_tag["FASERNU-04"],
        "Interface_SCT_Station_Nominal": {
            "x_mm": [-ift_half_xy, ift_half_xy],
            "y_mm": [-ift_half_xy, ift_half_xy],
            "z_mm": [ift_nom_z - ift_half_z, ift_nom_z + ift_half_z],
        },
        "Interface_Plane0_ActiveSi_Nominal": {
            "x_mm": [-128.0, 128.0],
            "y_mm": [-128.0, 128.0],
            "z_mm": [ift_nom_z - ift_p0_si_half_span, ift_nom_z - 31.5 + 6.5425],
        },
        "ACTS_Station0_Cuboid_Nominal": {
            "x_mm": [-300.0, 300.0],
            "y_mm": [-300.0, 300.0],
            "z_mm": [ift_nom_z - acts_st0_half_z, ift_nom_z + acts_st0_half_z],
        },
        "Veto_StationA_FASERNU04_05": {
            "x_mm": [-150.005, 150.005],
            "y_mm": [-150.005, 150.005],
            "z_mm": [veto_stA_z_center - veto_stA_half_z_fn04, veto_stA_z_center + veto_stA_half_z_fn04],
        },
        "Veto_Radiator_FASERNU04_Pb": {
            "x_mm": [-0.5 * float(rad_gen[0]["width"]), 0.5 * float(rad_gen[0]["width"])],
            "y_mm": [-0.5 * float(rad_gen[0]["length"]), 0.5 * float(rad_gen[0]["length"])],
            "z_mm": [veto_rad_fn04_z - 0.5 * pb_thick_live, veto_rad_fn04_z + 0.5 * pb_thick_live],
        },
        "Veto_Radiator_FASERNU05_W": {
            "x_mm": [-0.5 * float(rad_gen[1]["width"]), 0.5 * float(rad_gen[1]["width"])],
            "y_mm": [-0.5 * float(rad_gen[1]["length"]), 0.5 * float(rad_gen[1]["length"])],
            "z_mm": [veto_rad_fn05_z - 0.5 * w_thick_live, veto_rad_fn05_z + 0.5 * w_thick_live],
        },
        "Veto_Absorber_FASERNU05_Graphite": {
            "x_mm": [-0.5 * float(abs_gen[0]["width"]), 0.5 * float(abs_gen[0]["width"])],
            "y_mm": [-0.5 * float(abs_gen[0]["length"]), 0.5 * float(abs_gen[0]["length"])],
            "z_mm": [veto_abs_fn05_z - 0.5 * gr_thick_live, veto_abs_fn05_z + 0.5 * gr_thick_live],
        },
        "UpstreamDipole": {"r_max_mm": 215.0, "z_mm": [-1568.300, -62.300]},
        "StationA_St1": {
            "x_mm": [-ift_half_xy, ift_half_xy],
            "y_mm": [-ift_half_xy, ift_half_xy],
            "z_mm": [st1_z_center - ift_half_z, st1_z_center + ift_half_z],
        },
        "Trench_Cutout_At_IFT": {"x_mm": [-659.7, 641.2], "y_mm": [-300.0, 450.0], "z_mm": [-3162.8, 3447.8]},
    }

    # Evaluate all 7 DZ_GRID points PLUS the +27.0 mm MC collision trap
    eval_points = list(DZ_GRID) + [("p2700_mc_trap", +27.000)]
    clearance_sweep: list[dict[str, Any]] = []
    for tag, dz in eval_points:
        z_c = ift_nom_z + float(dz)
        z_min = z_c - ift_half_z
        z_max = z_c + ift_half_z
        z_si_min = z_c - ift_p0_si_half_span
        acts_z_min = z_c - acts_st0_half_z
        acts_z_max = z_c + acts_st0_half_z

        by_geom: dict[str, Any] = {}
        for gver in ("FASERNU-03", "FASERNU-04", "FASERNU-05", "FASERNU-CALONU"):
            em_zmax = emulsion_zmax_by_tag[gver]
            veto_zmin = veto_stA_zmin_by_tag[gver]
            up_gap = (z_min - em_zmax) if em_zmax is not None else None
            si_up_gap = (z_si_min - em_zmax) if em_zmax is not None else None
            dn_gap = veto_zmin - z_max
            acts_dn_gap = veto_zmin - acts_z_max
            by_geom[gver] = {
                "upstream_gap_to_emulsion_boxback_mm": up_gap,
                "g4_emulsion_overlap_depth_mm": (max(0.0, -up_gap) if up_gap is not None else 0.0),
                "plane0_si_gap_to_emulsion_boxback_mm": si_up_gap,
                "downstream_gap_to_veto_stA_mm": dn_gap,
                "g4_veto_overlap_depth_mm": max(0.0, -dn_gap),
                "acts_st0_cuboid_gap_to_veto_stA_mm": acts_dn_gap,
                "acts_reco_overlap_mm": max(0.0, -acts_dn_gap),
                "reco_acts_safe": bool(acts_dn_gap > 0.0),
                "g4_sim_safe": bool((up_gap is None or up_gap >= 0.0) and dn_gap >= 0.0),
            }

        clearance_sweep.append({
            "tag": tag,
            "dz_geo_mm": float(dz),
            "ift_center_z_mm": z_c,
            "ift_box_z_mm": [z_min, z_max],
            "plane0_si_z_min_mm": z_si_min,
            "acts_st0_cuboid_z_mm": [acts_z_min, acts_z_max],
            "by_geometry": by_geom,
        })

    pb_x0 = pb_thick_live / FASERNU04_PB_X0_MM
    w_x0 = w_thick_live / FASERNU05_WOLFRAM_MATERIAL[0]
    gr_x0 = gr_thick_live / FASERNU05_GRAPHITE_MATERIAL[0]
    fn05_total_x0 = w_x0 + gr_x0

    volumes_z_mm_t4 = {
        "Emulsion_W_end": [em04_zmax - em_boxback_thick - 39.32, em04_zmax - em_boxback_thick],  # fig10 crop window
        "Emulsion_BoxBack": emulsion_boxback_by_tag["FASERNU-04"]["z_mm"],
        "IFT_Box_Nominal": volumes_nominal["Interface_SCT_Station_Nominal"]["z_mm"],
        "IFT_Si_Nominal": [ift_nom_z - ift_p0_si_half_span, ift_nom_z + 31.5 + 6.5425],
        "Veto_StationA": volumes_nominal["Veto_StationA_FASERNU04_05"]["z_mm"],
        "Veto_Radiator_Pb": volumes_nominal["Veto_Radiator_FASERNU04_Pb"]["z_mm"],
    }
    dz_scenarios_t4 = {
        f"dz_{row['tag']}": {
            "dz_mm": row["dz_geo_mm"],
            "emulsion_gap_mm": row["by_geometry"]["FASERNU-04"]["upstream_gap_to_emulsion_boxback_mm"],
            "veto_gap_mm": row["by_geometry"]["FASERNU-04"]["downstream_gap_to_veto_stA_mm"],
            "acts_overlap_mm": row["by_geometry"]["FASERNU-04"]["acts_reco_overlap_mm"],
        }
        for row in clearance_sweep
    }

    return {
        "schema_version": "s234_geomodel_clearance_v1",
        "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
        "geometry_tag": "FASERNU-04 / FASERNU-05",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "geomdb_query": db_info,
        "parent_envelope_clipping": False,
        "trench_concrete_overlap": False,
        "volumes_z_mm": volumes_z_mm_t4,
        "dz_scenarios": dz_scenarios_t4,
        "volumes_nominal": volumes_nominal,
        "clearance_sweep": clearance_sweep,
        "radiator_comparison_2024_vs_2025": {
            "fasernu04_pb_thickness_mm": pb_thick_live,
            "fasernu04_pb_x0_budget": pb_x0,
            "fasernu05_wolfram_thickness_mm": w_thick_live,
            "fasernu05_wolfram_x0_budget": w_x0,
            "fasernu05_graphite_thickness_mm": gr_thick_live,
            "fasernu05_graphite_x0_budget": gr_x0,
            "fasernu05_total_x0_budget": fn05_total_x0,
            "x0_reduction_factor_2024_over_2025": pb_x0 / fn05_total_x0,
            "mcs_angle_reduction_sqrt_factor": math.sqrt(pb_x0 / fn05_total_x0),
        },
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 234 Track 1: Reproducible Nov-2022 Survey vs Align & GeoModel Clearance Analyzer"
    )
    p.add_argument("--survey-txt", default=str(DEFAULT_SURVEY_TXT), help="Path to docs/cad_survey_nov22.txt")
    p.add_argument("--s233-align-dir", default=str(DEFAULT_S233_ALIGN_DIR), help="Read-only Stage 233 align dir")
    p.add_argument("--poolcond-dir", default=str(DEFAULT_CVMFS_POOLCOND), help="CVMFS poolcond dir")
    p.add_argument("--cvmfs-geomdb", default=str(DEFAULT_CVMFS_GEOMDB), help="CVMFS geomDB_sqlite")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()

    # Run all blinding/input audits strictly BEFORE out_dir.mkdir() or writing any file!
    surv_rep = analyze_survey_vs_align(
        survey_txt=Path(args.survey_txt).resolve(),
        s233_align_dir=Path(args.s233_align_dir).resolve(),
        poolcond_dir=Path(args.poolcond_dir).resolve(),
    )
    clr_rep = analyze_geomodel_clearance(geomdb_path=Path(args.cvmfs_geomdb).resolve())

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_dir / "s234_survey_vs_align.json", surv_rep)
    write_json_atomic(out_dir / "s234_geomodel_clearance.json", clr_rep)

    print(
        f"[s234_survey] Wrote s234_survey_vs_align.json (St0 dz={surv_rep['rigid_body_6dof_raw']['modCtr']['St0']['tz_mm']:+.4f} mm) "
        f"& s234_geomodel_clearance.json -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
