#!/usr/bin/env python3
"""
s235_multi_iter_align.py — Stage 235 Track 2 Genuine 5-Iteration Closed-Loop
Alignment Orchestrator (`Iter 0 -> 5`) for Pillar 2 Experiment 2B.

Executes genuine closed-loop iterations (`Athena 92edaf0d 4ST Reco` ->
`Woodbury / Curvature-Anchored SE(3) Alignment Update` ->
`build_cool_bundle_from_params` COOL SQLite DB -> next Athena iteration) across:
  - 3 Samples (`2 shards` each, `~25k` tracks):
      1. `016661` (`CleanAlignment3ST`, `17.82 X0` Pb, `dz_geo = -27.000 mm`, 0 SR)
      2. `raw25_cr` (`2025 raw25 CR`, `1.28 X0` W+C, `dz_geo = -27.000 mm`, 0 SR)
      3. `mc_lowp_logE` (`mc22/100015`, `alpha_true == 0`, `dz_geo = 0.000 mm`)
  - 3 Initial Perturbation Seeds (`[tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]`):
      - `seed0`      : `( 0.00,  0.00,  0.000,  0.0,    0.0,    0.0   )`
      - `seed_minus` : `(-0.15, +0.15, -3.000, -1.5e-3,+1.5e-3,-0.5e-3)`
      - `seed_plus`  : `(+0.15, -0.15, +3.000, +1.5e-3,-1.5e-3,+0.5e-3)`
  - 4 Alignment Update Modes:
      1. `fixed5_rigid`     : Station-rigid `±31.5 mm` 5-DOF (`Delta dz == 0`)
      2. `free6_rigid_raw`  : Station-rigid `±31.5 mm` 6-DOF track-residual Woodbury fit
      3. `free6_rigid_dqop` : Station-rigid `±31.5 mm` 5-DOF + `Delta tz = -(dqop/dty4)/kappa_FD`
      4. `legacy_local_rx`  : Per-layer `±0.4425 mm` `rx` pivot (reproducing `+22.125 um/mrad` sloshing!)

Total: `3 x 3 x 4 x 2 = 72` fast jobs/iteration x `5` iterations = `360` jobs under
`~/condor/nu_muAnalysis/stage235_w3_p2_iter2b/iter<k>/`, logging complete per-iteration
trajectories into `workbook/stage235_study/analysis/s235_exp2b_iter_trajectories.json`.

Imports `build_cool_bundle_from_params`, `solve_station_rigid_woodbury`, and
`compose_rigid_se3_update` directly from Track 1's `s235_geom_align_builder.py`.
"""

from __future__ import annotations

import os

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
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
)
from s234_tracking_tomography_analyzer import (  # noqa: E402
    COLL_CKF_3ST,
    COLL_CKF_4ST_BI,
    ZONE_CORE_FIDUCIAL,
    load_s234_root_vault,
    robust_linear_slope,
    safe_mean_sem,
)
from s234_worker_compact_vault import (  # noqa: E402
    GUARD_VERSION,
    SAMPLE_KIND_CLEAN_ALIGN,
    SCHEMA_VERSION,
    STREAM_TAG_CLEAN_ALIGN,
)
from submit_s234_condor import (  # noqa: E402
    ASETUP_FASER,
    CALYPSO_92EDAF0D_INSTALL,
    DEFAULT_OV_S234_RUN,
    DEFAULT_S231_VAULT_ROOT,
    DEFAULT_S233_ALIGN_DIR,
    ENV_UNSET_BLOCK,
    HEALTHY_TIER1_SCHEDDS,
    SAMPLE_KIND_DATA,
    SAMPLE_KIND_MUONGUN,
    TIMING_CALIB_DIR,
    _copy_atomic,
    _parse_catalog_pool_basenames,
    _write_atomic,
    query_healthy_tier1_schedds,
    to_xrootd_url,
)
from s235_compact_merge import (  # noqa: E402
    merge_s235_shards,
    write_json_atomic_strict,
)
from s235_p12_condor_submit import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_EOS_TMP_ROOT,
    DEFAULT_S235_GEOM_ALIGN_DIR,
    OVERLAY_FORMAT_VERSION_S235,
    _build_clean3st_p1_slices,
    _build_mc_lowp_12_slices,
    _build_raw25_cr_slices,
    _collect_s235_overlay_fingerprints,
    _geomdb_rel,
    _matmap_rel,
    _verify_s235_overlay_members,
    build_s235_wave_overlay_tarball,
    status_s235_wave,
    submit_s235_wave,
)


# ---------------------------------------------------------------------------
# 1. Locked Experiment 2B Configuration Matrix
# ---------------------------------------------------------------------------

DEFAULT_TRAJ_JSON = (
    REPO_DIR / "workbook" / "stage235_study" / "analysis" / "s235_exp2b_iter_trajectories.json"
)
DEFAULT_W3_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage235_w3_p2_iter2b"
DEFAULT_W3_EOS_TMP_DIR = DEFAULT_EOS_TMP_ROOT / "w3_p2_iter2b"
DEFAULT_W3_VAULT_DIR = REPO_DIR / "ntuples" / "s235_p12_vault_v1" / "exp2b_iters"

EXP2B_MODES: tuple[str, ...] = (
    "fixed5_rigid",
    "free6_rigid_raw",
    "free6_rigid_dqop",
    "legacy_local_rx",
)

# Initial perturbations: [tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]
EXP2B_SEEDS: dict[str, list[float]] = {
    "seed0":      [0.00,  0.00,  0.000,  0.0000,  0.0000,  0.0000],
    "seed_minus": [-0.15, +0.15, -3.000, -1.5e-3, +1.5e-3, -0.5e-3],
    "seed_plus":  [+0.15, -0.15, +3.000, +1.5e-3, -1.5e-3, +0.5e-3],
}

EXP2B_SAMPLES: dict[str, dict[str, Any]] = {
    "016661": {
        "era_key": "2024",
        "run_start": 13000,
        "run_end": 17231,
        "is_mc": False,
        "dz_geo_mm": -27.000,
        "dz_tag": "m2700",
        "z_pivot_mm": -1887.150,
        "x_over_x0": 17.8196,
        "kappa_fd": 1.1492e-3,  # GeV^-1 / (rad * mm), audit_s235_yearopt_corr.md §1.1
        "base_pose_mode": "s235_rigid5",
        "geom": "TI12Data04",
        "cond": "OFLCOND-FASER-06",
        "dataset_id": 9710,
    },
    "raw25_cr": {
        "era_key": "2025",
        "run_start": 17231,
        "run_end": 21500,
        "is_mc": False,
        "dz_geo_mm": -27.000,
        "dz_tag": "m2700",
        "z_pivot_mm": -1887.150,
        "x_over_x0": 1.280,
        "kappa_fd": 1.2895e-3,  # GeV^-1 / (rad * mm), audit_s235_yearopt_corr.md §1.1
        "base_pose_mode": "s235_rigid5",
        "geom": "TI12Data05",
        "cond": "OFLCOND-FASER-06",
        "dataset_id": 9720,
    },
    "mc_lowp_logE": {
        "era_key": "mc",
        "run_start": 0,
        "run_end": 2147483647,
        "is_mc": True,
        "dz_geo_mm": 0.000,
        "dz_tag": "0000",
        "z_pivot_mm": -1860.150,
        "x_over_x0": 17.8196,
        "kappa_fd": 1.3200e-3,  # GeV^-1 / (rad * mm), MC_MISMATCH_M27 reference
        "base_pose_mode": "identity",
        "geom": "TI12MC03",
        "cond": "",
        "dataset_id": 9730,
    },
}


def _import_track1_builder() -> tuple[Any, Any, Any]:
    """Import Track 1 alignment builder functions cleanly from `s235_geom_align_builder.py`."""
    from s235_geom_align_builder import (  # type: ignore
        build_cool_bundle_from_params,
        compose_rigid_se3_update,
        solve_station_rigid_woodbury,
    )
    return build_cool_bundle_from_params, solve_station_rigid_woodbury, compose_rigid_se3_update


def _se3_from_alpha6(alpha6: Sequence[float], z_pivot_mm: float) -> np.ndarray:
    """Construct exact 4x4 SE(3) rigid transform around `(0, 0, z_pivot_mm)` from `[tx,ty,tz,rx,ry,rz]`."""
    tx, ty, tz, rx, ry, rz = [float(x) for x in alpha6]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = Rz @ Ry @ Rx
    p0 = np.array([0.0, 0.0, float(z_pivot_mm)], dtype=np.float64)
    t_loc = np.array([tx, ty, tz], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p0 + t_loc - R @ p0
    return T


def _alpha6_from_se3(T: np.ndarray, z_pivot_mm: float) -> list[float]:
    """Extract `[tx, ty, tz, rx, ry, rz]` (mm, rad) around `(0, 0, z_pivot_mm)` from a 4x4 SE(3) matrix."""
    R = np.asarray(T[:3, :3], dtype=np.float64)
    p0 = np.array([0.0, 0.0, float(z_pivot_mm)], dtype=np.float64)
    t_loc = np.asarray(T[:3, 3], dtype=np.float64) - p0 + R @ p0
    sy = max(-1.0, min(1.0, -float(R[2, 0])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1.0e-9:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return [float(t_loc[0]), float(t_loc[1]), float(t_loc[2]), float(rx), float(ry), float(rz)]


# ---------------------------------------------------------------------------
# 2. Extract 6-Plane Residuals & Tracking Diagnostics from Merged Schema 23401 Vault
# ---------------------------------------------------------------------------

def extract_woodbury_inputs_and_metrics(
    vault_root: Path,
    *,
    z_pivot_mm: float,
    min_p_woodbury_gev: float = 15.0,
    min_p_dqop_gev: float = 100.0,
    max_du_mm: float = 3.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract 6-plane arrays for `solve_station_rigid_woodbury` and iteration diagnostics from a vault."""
    tbl = load_s234_root_vault(vault_root)
    trk = tbl["tracks"]
    wf = tbl["wafer_frames"]

    # Build per-plane wafer lookup from s234_wafer_frames (48 St0 wafers on first run_iov_id -> 6 planes x 8 wafers)
    # Compute exact per-module z-center (mod24 = ly*8 + phi + (4 if eta < 0 else 0)) so dz_side = ctr_z - mod_z_mean
    # preserves exact SCT_Frame lockstep stereo sign (-u_y * dz_side / u_x = -22.125 mm/rad on all 48 wafers)!
    plane_wafers: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = {p: [] for p in range(6)}
    z_mid_actual = float(z_pivot_mm)
    if wf and "station" in wf and "center_f" in wf and "u_hat_f" in wf:
        st_w = np.asarray(wf["station"], dtype=np.int64)
        ly_w = np.asarray(wf["layer"], dtype=np.int64)
        sd_w = np.asarray(wf["side"], dtype=np.int64)
        phi_w = np.asarray(wf["phi_mod"], dtype=np.int64) if "phi_mod" in wf else np.zeros_like(st_w)
        eta_w = np.asarray(wf["eta_mod"], dtype=np.int64) if "eta_mod" in wf else np.ones_like(st_w)
        iov_w = np.asarray(wf["run_iov_id"], dtype=np.int64) if "run_iov_id" in wf else np.zeros_like(st_w)
        ctr_w = np.asarray(wf["center_f"], dtype=np.float64).reshape((-1, 3))
        u_w = np.asarray(wf["u_hat_f"], dtype=np.float64).reshape((-1, 3))
        wh_arr = np.asarray(wf["wafer_hash"], dtype=np.int64)

        st0_idxs_all = np.flatnonzero(st_w == 0)
        if st0_idxs_all.size > 0:
            first_iov = int(iov_w[st0_idxs_all[0]])
            st0_idxs: list[int] = []
            seen_wh: set[int] = set()
            for idx in st0_idxs_all:
                if int(iov_w[idx]) != first_iov:
                    continue
                wh_i = int(wh_arr[idx])
                if wh_i in seen_wh:
                    continue
                seen_wh.add(wh_i)
                st0_idxs.append(int(idx))
            if st0_idxs:
                z_mid_actual = float(np.mean(ctr_w[st0_idxs, 2]))
                mod_zs: dict[int, list[float]] = {}
                for idx in st0_idxs:
                    mod24 = int(ly_w[idx]) * 8 + int(phi_w[idx]) + (4 if int(eta_w[idx]) < 0 else 0)
                    mod_zs.setdefault(mod24, []).append(float(ctr_w[idx, 2]))
                mod_z_mean = {m24: float(np.mean(zs)) for m24, zs in mod_zs.items()}
                for idx in st0_idxs:
                    p_code = 2 * int(ly_w[idx]) + int(sd_w[idx])
                    if 0 <= p_code < 6:
                        mod24 = int(ly_w[idx]) * 8 + int(phi_w[idx]) + (4 if int(eta_w[idx]) < 0 else 0)
                        dz_side_i = float(ctr_w[idx, 2]) - mod_z_mean[mod24]
                        plane_wafers[p_code].append((ctr_w[idx], u_w[idx], dz_side_i))

    # Fallback nominal plane centers & lockstep stereo/dz_side orientations if wafer_frames absent
    nom_layer_z = [z_mid_actual - 31.5, z_mid_actual, z_mid_actual + 31.5]
    nom_u = [
        (math.sin(-0.020), math.cos(-0.020), -0.4425),  # lockstep (-u_y * dz_side / u_x = -22.125 mm/rad)
        (math.sin(+0.020), math.cos(+0.020), +0.4425),
    ]

    # Select CKF_4ST_BI lead tracks in Zone 1 using ty4_ift (unbiased 3ST road residuals pl6_du_mm
    # paired with 4ST smoothed slope ty4_ift avoids the +9.59 mm 3ST lever-arm EIV blowup!)
    m4_base = (
        (trk["coll"] == COLL_CKF_4ST_BI)
        & (trk["rank"] == 0)
        & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
    )
    m_fit = (
        m4_base
        & np.isfinite(trk["p_eff"])
        & (trk["p_eff"] >= float(min_p_woodbury_gev))
        & np.isfinite(trk["ift_mid_x"])
        & np.isfinite(trk["ift_mid_y"])
        & np.isfinite(trk["ift_mid_tx"])
        & np.isfinite(trk["ty4_ift"])
    )
    idx_fit = np.flatnonzero(m_fit)
    n_fit = int(idx_fit.size)

    ux = np.zeros((n_fit, 6), dtype=np.float64)
    uy = np.zeros((n_fit, 6), dtype=np.float64)
    x_hit = np.zeros((n_fit, 6), dtype=np.float64)
    y_hit = np.zeros((n_fit, 6), dtype=np.float64)
    z_hit = np.zeros((n_fit, 6), dtype=np.float64)
    dz_side = np.zeros((n_fit, 6), dtype=np.float64)
    du_mm = np.zeros((n_fit, 6), dtype=np.float64)
    valid = np.zeros((n_fit, 6), dtype=bool)
    tx_arr = trk["ift_mid_tx"][idx_fit].astype(np.float64, copy=False)
    ty_arr = trk["ty4_ift"][idx_fit].astype(np.float64, copy=False)
    p_arr = trk["p_eff"][idx_fit].astype(np.float64, copy=False)

    if n_fit > 0:
        mx4 = trk["ift_mid_x"][idx_fit]
        my4 = trk["ift_mid_y"][idx_fit]
        pl_du = trk["pl6_du_mm"][idx_fit]
        pl_st = trk["pl6_state"][idx_fit]
        for p_code in range(6):
            ly = p_code // 2
            sd = p_code % 2
            z_nom_p = nom_layer_z[ly]
            x_p = mx4 + tx_arr * (z_nom_p - z_mid_actual)
            y_p = my4 + ty_arr * (z_nom_p - z_mid_actual)
            wlist = plane_wafers.get(p_code, [])
            if wlist:
                w_ctrs = np.array([w[0] for w in wlist], dtype=np.float64)  # (Nw, 3)
                w_us = np.array([w[1] for w in wlist], dtype=np.float64)    # (Nw, 3)
                w_dzs = np.array([w[2] for w in wlist], dtype=np.float64)   # (Nw,)
                d2 = (x_p[:, None] - w_ctrs[None, :, 0]) ** 2 + (y_p[:, None] - w_ctrs[None, :, 1]) ** 2
                best_w = np.argmin(d2, axis=1)
                z_w = w_ctrs[best_w, 2]
                ux[:, p_code] = w_us[best_w, 0]
                uy[:, p_code] = w_us[best_w, 1]
                z_hit[:, p_code] = z_w
                dz_side[:, p_code] = w_dzs[best_w]
                x_hit[:, p_code] = mx4 + tx_arr * (z_w - z_mid_actual)
                y_hit[:, p_code] = my4 + ty_arr * (z_w - z_mid_actual)
            else:
                ux[:, p_code] = nom_u[sd][0]
                uy[:, p_code] = nom_u[sd][1]
                z_hit[:, p_code] = z_nom_p
                dz_side[:, p_code] = nom_u[sd][2]
                x_hit[:, p_code] = x_p
                y_hit[:, p_code] = y_p
            du_p = pl_du[:, p_code]
            st_p = pl_st[:, p_code]
            # Accept live hit & road clusters {2, 3, 4, 5} within max_du_mm; Huber-IRLS rejects clutter outliers
            v_p = np.isin(st_p, [2, 3, 4, 5]) & np.isfinite(du_p) & (np.abs(du_p) < float(max_du_mm))
            du_mm[:, p_code] = np.where(v_p, du_p, 0.0)
            valid[:, p_code] = v_p

    # Require >= 4 valid planes per track to reject clutter tracks before Woodbury fit
    ok_4pl = np.sum(valid, axis=1) >= 4
    ux = ux[ok_4pl]
    uy = uy[ok_4pl]
    tx_arr = tx_arr[ok_4pl]
    ty_arr = ty_arr[ok_4pl]
    x_hit = x_hit[ok_4pl]
    y_hit = y_hit[ok_4pl]
    z_hit = z_hit[ok_4pl]
    dz_side = dz_side[ok_4pl]
    du_mm = du_mm[ok_4pl]
    valid = valid[ok_4pl]
    p_arr = p_arr[ok_4pl]

    # Compute CKF_4ST_Bi trajectory observables (dqop/dty4, Delta chi2_43, geoH, preRefit_out, f_4st_given_3st)
    m4 = m4_base
    m4_p100 = (
        m4
        & np.isfinite(trk["p_eff"]) & (trk["p_eff"] >= float(min_p_dqop_gev))
        & (trk["n_hits_st0"] >= 4)
        & np.isfinite(trk["delta_qop_43"]) & np.isfinite(trk["ty4_ift"])
    )
    dqop_slp, dqop_err, dqop_ic, n_p100 = robust_linear_slope(
        trk["ty4_ift"][m4_p100], trk["delta_qop_43"][m4_p100]
    )
    dchi2_mean, dchi2_sem = safe_mean_sem(trk["delta_chi2_43"][m4])
    geoh_mean, geoh_sem = safe_mean_sem(trk["ift_geo_holes"][m4])
    preref_m = m4 & (trk["preref_matched"] > 0)
    preref_out_mean, preref_out_sem = safe_mean_sem(trk["preref_st0_n_outliers"][preref_m])

    m3_z1 = (
        (trk["coll"] == COLL_CKF_3ST)
        & (trk["rank"] == 0)
        & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
    )
    u3_z1 = np.unique(trk["uid64"][m3_z1])
    u4_z1 = np.unique(trk["uid64"][m4 & (trk["n_hits_st0"] >= 1)])
    n_ev_3 = int(u3_z1.size)
    n_ev_4_in_3 = int(np.intersect1d(u3_z1, u4_z1).size)
    woodbury_in = {
        "ux": ux, "uy": uy, "tx": tx_arr, "ty": ty_arr,
        "x_hit": x_hit, "y_hit": y_hit, "z_hit": z_hit,
        "dz_side_mm": dz_side, "du_mm": du_mm, "valid": valid, "p_gev": p_arr,
    }
    metrics = {
        "n_tracks_3st": n_ev_3,
        "n_tracks_fit_4pl": int(ux.shape[0]),
        "n_tracks_4st": int(np.count_nonzero(m4)),
        "n_tracks_p100": int(n_p100),
        "z_mid_actual_mm": float(z_mid_actual),
        "f_4st_given_3st": (float(n_ev_4_in_3) / float(n_ev_3)) if n_ev_3 > 0 else float("nan"),
        "dqop_dty4": float(dqop_slp),
        "dqop_dty4_err": float(dqop_err),
        "dqop_dty4_intercept": float(dqop_ic),
        "delta_chi2_43": float(dchi2_mean),
        "delta_chi2_43_err": float(dchi2_sem),
        "geoH": float(geoh_mean),
        "geoH_err": float(geoh_sem),
        "preRefit_out": float(preref_out_mean),
        "preRefit_out_err": float(preref_out_sem),
    }
    return woodbury_in, metrics


# ---------------------------------------------------------------------------
# 3A. Parallel HTCondor COOL DB Minting (`--condor-mint-cool`)
# ---------------------------------------------------------------------------

COOLMINT_MAX_POOL_MATRIX_ERR = 1.0e-10
_CONDOR_EVENT_RE = re.compile(r"^(\d{3}) \((\d+)\.(\d+)\.\d+\)")
_CONDOR_RETVAL_RE = re.compile(r"Normal termination \(return value (\d+)\)")
_CONDOR_CLUSTER_RE = re.compile(r"submitted to cluster (\d+)\.")


def _rewrite_cool_catalog_pfns_local(
    catalog_xml: str,
    final_bundle_dir: Path,
    *,
    check_dir: Path | None = None,
) -> str:
    """Rewrite `<pfn name="..."/>` entries in a COOL PoolFileCatalog.xml to `final_bundle_dir/<basename>`."""
    clean_dir = str(final_bundle_dir.resolve()).rstrip("/")
    rewritten_basenames: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        prefix, old_pfn, suffix = match.group(1), match.group(2), match.group(3)
        bname = os.path.basename(old_pfn.split(":", 1)[-1] if "://" not in old_pfn else old_pfn)
        rewritten_basenames.append(bname)
        return f"{prefix}{clean_dir}/{bname}{suffix}"

    out_xml, n_replaced = re.subn(r'(<pfn\b[^>]*\bname=")([^"]+)(")', _repl, catalog_xml)
    if n_replaced <= 0:
        raise RuntimeError("FAIL-CLOSED COOL CATALOG REWRITE: zero <pfn name=...> entries matched!")
    if check_dir is not None:
        missing = [
            bn for bn in rewritten_basenames
            if not ((check_dir / bn).is_file() and (check_dir / bn).stat().st_size > 0)
        ]
        if missing:
            raise FileNotFoundError(
                f"FAIL-CLOSED COOL CATALOG REWRITE: missing/empty POOL file(s) in {check_dir}: {missing}"
            )
    return out_xml


def _is_valid_cool_bundle_on_disk(
    bundle_dir: Path,
    *,
    expected_bundle_name: str,
    expected_cond_tag: str,
    expected_dz_geo_mm: float,
    max_err_tol: float = COOLMINT_MAX_POOL_MATRIX_ERR,
) -> tuple[bool, str]:
    """Fail-closed completeness & accuracy check for a minted COOL bundle directory on disk."""
    report_p = bundle_dir / "build_report.json"
    if not report_p.is_file():
        return False, "missing build_report.json"
    try:
        report = json.loads(report_p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return False, f"corrupt build_report.json: {exc}"
    if not isinstance(report, dict):
        return False, "build_report.json is not a JSON object"
    if str(report.get("bundle_name", "")) != expected_bundle_name:
        return False, f"bundle_name mismatch: {report.get('bundle_name')!r} != {expected_bundle_name!r}"
    if str(report.get("cond_tag", "")) != expected_cond_tag:
        return False, f"cond_tag mismatch: {report.get('cond_tag')!r} != {expected_cond_tag!r}"
    try:
        dz_got = float(report.get("dz_geo_mm", float("nan")))
        max_err = float(report.get("max_pool_matrix_err", float("nan")))
    except (TypeError, ValueError):
        return False, "non-numeric dz_geo_mm or max_pool_matrix_err"
    if not (math.isfinite(dz_got) and abs(dz_got - float(expected_dz_geo_mm)) < 1.0e-6):
        return False, f"dz_geo_mm mismatch: {dz_got!r} != {expected_dz_geo_mm!r}"
    if not (math.isfinite(max_err) and max_err < float(max_err_tol)):
        return False, f"max_pool_matrix_err={max_err!r} >= {max_err_tol:.1e}"
    db_p = bundle_dir / f"{expected_bundle_name}.db"
    cat_p = bundle_dir / f"{expected_bundle_name}_PoolFileCatalog.xml"
    if not (db_p.is_file() and db_p.stat().st_size > 0):
        return False, f"missing/empty {db_p.name}"
    if not (cat_p.is_file() and cat_p.stat().st_size > 0):
        return False, f"missing/empty {cat_p.name}"
    try:
        pool_bns = _parse_catalog_pool_basenames(cat_p)
    except Exception as exc:
        return False, f"failed to parse {cat_p.name}: {exc}"
    if not pool_bns:
        return False, f"zero POOL entries in {cat_p.name}"
    for bn in pool_bns:
        pp = bundle_dir / bn
        if not (pp.is_file() and pp.stat().st_size > 0):
            return False, f"missing/empty POOL file {bn}"
    return True, "ok"


def _unpack_and_verify_cool_bundle(
    tar_gz: Path,
    cool_root: Path,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically unpack a Condor-minted `<bundle_name>.tar.gz` into `cool_root / <bundle_name>` and verify."""
    bundle_name = str(spec["bundle_name"])
    expected_tag = str(spec["cond_tag"])
    expected_dz = float(spec["dz_geo_mm"])
    if not (tar_gz.is_file() and tar_gz.stat().st_size > 0):
        raise FileNotFoundError(f"FAIL-CLOSED COOL UNPACK: missing/empty tarball {tar_gz}")

    cool_root_res = cool_root.expanduser().resolve()
    cool_root_res.mkdir(parents=True, exist_ok=True)
    stage_tmp = Path(tempfile.mkdtemp(prefix=f".tmp_unpack_{bundle_name}_{os.getpid()}_", dir=str(cool_root_res)))
    stage_tmp_res = stage_tmp.resolve()
    try:
        with tarfile.open(tar_gz, "r:gz") as tf:
            members = tf.getmembers()
            if not members:
                raise RuntimeError(f"FAIL-CLOSED COOL UNPACK: empty archive {tar_gz}")
            for m in members:
                if not (m.isfile() or m.isdir()):
                    raise RuntimeError(f"FAIL-CLOSED COOL UNPACK: disallowed tar entry type {m.name!r} in {tar_gz}")
                raw_name = m.name
                if not raw_name or raw_name.startswith("/") or "\\" in raw_name:
                    raise RuntimeError(f"FAIL-CLOSED COOL UNPACK: unsafe tar path {raw_name!r} in {tar_gz}")
                norm = raw_name
                while norm.startswith("./"):
                    norm = norm[2:]
                norm = norm.rstrip("/")
                if not norm or norm.startswith("/") or ".." in Path(norm).parts:
                    raise RuntimeError(f"FAIL-CLOSED COOL UNPACK: unsafe tar path {raw_name!r} in {tar_gz}")
                if not (norm == bundle_name or norm.startswith(bundle_name + "/")):
                    raise RuntimeError(
                        f"FAIL-CLOSED COOL UNPACK: unexpected member {raw_name!r} (expected under {bundle_name}/)"
                    )
                target_res = (stage_tmp_res / norm).resolve()
                try:
                    target_res.relative_to(stage_tmp_res)
                except ValueError as exc:
                    raise RuntimeError(
                        f"FAIL-CLOSED COOL UNPACK: tar member escapes staging dir: {raw_name!r}"
                    ) from exc
            if hasattr(tarfile, "data_filter"):
                tf.extractall(path=stage_tmp, filter="data")
            else:
                tf.extractall(path=stage_tmp)

        extracted_dir = stage_tmp / bundle_name
        if not extracted_dir.is_dir():
            raise RuntimeError(f"FAIL-CLOSED COOL UNPACK: archive {tar_gz} missing directory {bundle_name}/")

        report_p = extracted_dir / "build_report.json"
        if not report_p.is_file():
            raise FileNotFoundError(f"FAIL-CLOSED COOL UNPACK: missing build_report.json in {tar_gz}")
        report = json.loads(report_p.read_text(encoding="utf-8"))
        max_err = float(report.get("max_pool_matrix_err", float("nan")))
        if not (math.isfinite(max_err) and max_err < COOLMINT_MAX_POOL_MATRIX_ERR):
            raise RuntimeError(
                f"FAIL-CLOSED COOL VERIFY [{bundle_name}]: max_pool_matrix_err={max_err!r} >= "
                f"{COOLMINT_MAX_POOL_MATRIX_ERR:.1e}"
            )

        final_dir = (cool_root_res / bundle_name).resolve()
        cat_p = extracted_dir / f"{bundle_name}_PoolFileCatalog.xml"
        if not (cat_p.is_file() and cat_p.stat().st_size > 0):
            raise FileNotFoundError(f"FAIL-CLOSED COOL UNPACK: missing {cat_p.name} in {tar_gz}")
        rewritten_cat = _rewrite_cool_catalog_pfns_local(
            cat_p.read_text(encoding="utf-8"),
            final_dir,
            check_dir=extracted_dir,
        )
        _write_atomic(cat_p, rewritten_cat)

        # Rewrite worker-scratch path strings inside build_report.json to final local EOS paths
        report["bundle_dir"] = str(final_dir)
        report["db"] = str(final_dir / f"{bundle_name}.db")
        report["cool_db"] = str(final_dir / f"{bundle_name}.db")
        report["catalog"] = str(final_dir / f"{bundle_name}_PoolFileCatalog.xml")
        report["pool_catalog"] = str(final_dir / f"{bundle_name}_PoolFileCatalog.xml")
        report["report_json"] = str(final_dir / "build_report.json")
        report["geomdb_used"] = spec.get("geomdb_abs")
        if isinstance(report.get("pools"), list):
            report["pools"] = [str(final_dir / Path(str(p)).name) for p in report["pools"]]
        if isinstance(report.get("iovs"), dict):
            for iov_entry in report["iovs"].values():
                if isinstance(iov_entry, dict) and iov_entry.get("out_pool"):
                    iov_entry["out_pool"] = str(final_dir / Path(str(iov_entry["out_pool"])).name)
        write_json_atomic_strict(report_p, report)

        ok_pre, reason_pre = _is_valid_cool_bundle_on_disk(
            extracted_dir,
            expected_bundle_name=bundle_name,
            expected_cond_tag=expected_tag,
            expected_dz_geo_mm=expected_dz,
        )
        if not ok_pre:
            raise RuntimeError(f"FAIL-CLOSED COOL VERIFY [{bundle_name}]: {reason_pre}")

        # Atomic directory swap inside cool_root_res (same filesystem)
        backup_dir = cool_root_res / f".old_{bundle_name}_{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        had_old = final_dir.exists()
        if had_old:
            os.rename(final_dir, backup_dir)
        try:
            os.rename(extracted_dir, final_dir)
        except Exception:
            if had_old and backup_dir.exists() and not final_dir.exists():
                os.rename(backup_dir, final_dir)
            raise
        if had_old and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        ok_post, reason_post = _is_valid_cool_bundle_on_disk(
            final_dir,
            expected_bundle_name=bundle_name,
            expected_cond_tag=expected_tag,
            expected_dz_geo_mm=expected_dz,
        )
        if not ok_post:
            raise RuntimeError(f"FAIL-CLOSED COOL POST-SWAP VERIFY [{bundle_name}]: {reason_post}")
        return report
    finally:
        shutil.rmtree(stage_tmp, ignore_errors=True)


def _ensure_coolmint_overlay_on_eos(
    needed_geomdb_rels: Sequence[str],
    *,
    eos_tmp_root: Path,
    geom_align_dir: Path,
    ov_s234_run: Path,
    dry_run: bool,
) -> str:
    """Build (or reuse cached) `c92 + asetup.faser + geomDB` overlay tar.zst and stage on EOS for XRootD."""
    ov_local = (DEFAULT_CACHE_DIR / "env_c_s235_w3_coolmint_overlay.tar.zst").expanduser().resolve()
    ov_eos = eos_tmp_root / "coolmint_overlay" / "env_c_s235_w3_coolmint_overlay.tar.zst"
    overlay_url = to_xrootd_url(str(ov_eos))
    if dry_run:
        return overlay_url

    needed_gdbs = sorted({str(r) for r in needed_geomdb_rels if r})
    meta_p = ov_local.with_name(f"{ov_local.name}.meta.json")
    need_rebuild = True
    if ov_local.is_file() and ov_local.stat().st_size > 0 and meta_p.is_file():
        _, _, _, cur_fps = _collect_s235_overlay_fingerprints(
            needed_geomdb_rels=needed_gdbs,
            needed_matmap_rels=[],
            needed_cool_bundles=[],
            ov_s234_run=ov_s234_run,
            geom_align_dir=geom_align_dir,
        )
        try:
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta_obj = {}
        if (
            meta_obj.get("overlay_format_version") == OVERLAY_FORMAT_VERSION_S235
            and int(meta_obj.get("n_symlinks", -1)) == 0
            and meta_obj.get("geomdb_rels") == needed_gdbs
            and meta_obj.get("matmap_rels") == []
            and meta_obj.get("cool_bundles") == []
            and meta_obj.get("fingerprints") == cur_fps
        ):
            need_rebuild = False

    if need_rebuild:
        build_s235_wave_overlay_tarball(
            ov_local,
            needed_geomdb_rels=needed_gdbs,
            needed_matmap_rels=[],
            needed_cool_bundles=[],
            ov_s234_run=ov_s234_run,
            geom_align_dir=geom_align_dir,
        )
    _verify_s235_overlay_members(
        ov_local, geomdb_rels=needed_gdbs, matmap_rels=[], cool_bundle_keys=[]
    )
    if (
        need_rebuild
        or not ov_eos.is_file()
        or ov_eos.stat().st_size != ov_local.stat().st_size
    ):
        _copy_atomic(ov_local, ov_eos)
    return overlay_url


def _render_coolmint_worker_script(
    overlay_url: str,
    *,
    bundle_tar_name: str = "coolmint_bundle.tar.gz",
) -> str:
    """Render EL9 HTCondor worker script calling audited `build_cool_bundle_from_params(...)` verbatim."""
    return f"""#!/usr/bin/env bash
set -euo pipefail
BUNDLE_NAME="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

ORIG_PWD="$(pwd)"
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s235_coolmint_${{BUNDLE_NAME}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
mkdir -p "$SCRATCH/home" "$SCRATCH/tmp" "$SCRATCH/cool_out" "$SCRATCH/overlay"

tar -xzf "$ORIG_PWD/{bundle_tar_name}" -C "$SCRATCH"
cd "$SCRATCH"

# Stage Env C c92 + asetup.faser + geomDB overlay via XRootD (zero EOS FUSE access!)
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/overlay.tar.zst"
[[ -s "$SCRATCH/overlay.tar.zst" ]] || {{ echo "ERROR: coolmint overlay stage-in failed" >&2; exit 14; }}
tar --zstd -xf "$SCRATCH/overlay.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/overlay.tar.zst"

# Call audited build_cool_bundle_from_params(...) verbatim in LCG_109 Python
# (internally spawns pristine env -i Athena 24.0.41 + c92 subprocess in node-local scratch)
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    export HOME="$SCRATCH/home"
    export TMPDIR="$SCRATCH/tmp"
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    python3 - "$SCRATCH" "$BUNDLE_NAME" <<'PY'
import json, math, sys
from pathlib import Path
import numpy as np

scratch = Path(sys.argv[1]).resolve()
bundle_name = str(sys.argv[2])
sys.path.insert(0, str(scratch))
from s235_geom_align_builder import build_cool_bundle_from_params

specs_raw = json.loads((scratch / "cool_mint_specs.json").read_text(encoding="utf-8"))
specs_list = specs_raw["specs"] if isinstance(specs_raw, dict) else specs_raw
by_name = {{str(s["bundle_name"]): s for s in specs_list}}
if bundle_name not in by_name:
    raise KeyError(f"Bundle {{bundle_name!r}} not found in cool_mint_specs.json")
sp = by_name[bundle_name]

overlay_dir = scratch / "overlay"
ov_c92 = overlay_dir / "c92"
ov_asetup = overlay_dir / "asetup.faser"
s233_align_dir = scratch / "s233_align"
s235_params_p = scratch / "s235_rigid5_align_params.json"
poolcond_dir = Path("/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current/poolcond")

geomdb_rel = str(sp.get("geomdb_rel") or "").strip()
geomdb_local = None
if abs(float(sp["dz_geo_mm"])) > 1.0e-6:
    if not geomdb_rel:
        raise RuntimeError(f"Missing geomdb_rel for non-zero dz_geo_mm={{sp['dz_geo_mm']}} ({{bundle_name}})")
    geomdb_local = (overlay_dir / geomdb_rel).resolve()
    if not geomdb_local.is_file():
        raise FileNotFoundError(f"Missing staged geomDB in overlay: {{geomdb_local}}")

G_ly = {{
    int(ly): np.asarray(mat, dtype=np.float64)
    for ly, mat in sp["plane_transforms_by_ly"].items()
}}
report = build_cool_bundle_from_params(
    scratch / "cool_out",
    bundle_name,
    dz_geo_mm=float(sp["dz_geo_mm"]),
    params_by_era={{
        str(sp["era_key"]): {{
            "alpha_6": [float(x) for x in sp["alpha_6"]],
            "plane_transforms_by_ly": G_ly,
            "base_pose_mode": str(sp["base_pose_mode"]),
            "run_start": int(sp["run_start"]),
            "run_end": int(sp["run_end"]),
        }}
    }},
    geomdb_path=geomdb_local,
    cond_tag=str(sp["cond_tag"]),
    is_mc=bool(sp["is_mc"]),
    z_pivot_ref_mm=float(sp["z_pivot_ref_mm"]),
    s233_align_dir=s233_align_dir,
    s235_params_path=s235_params_p if s235_params_p.is_file() else None,
    poolcond_dir=poolcond_dir,
    calypso_install=ov_c92,
    asetup_faser=ov_asetup,
    athena_subprocess=True,
)
max_err = float(report.get("max_pool_matrix_err", float("nan")))
if not (math.isfinite(max_err) and max_err < {COOLMINT_MAX_POOL_MATRIX_ERR!r}):
    raise RuntimeError(f"FAIL-CLOSED COOL MINT VERIFY: max_pool_matrix_err={{max_err!r}} for {{bundle_name}}")
bdir = scratch / "cool_out" / bundle_name
for req_p in (
    bdir / "build_report.json",
    bdir / f"{{bundle_name}}.db",
    bdir / f"{{bundle_name}}_PoolFileCatalog.xml",
):
    if not (req_p.is_file() and req_p.stat().st_size > 0):
        raise FileNotFoundError(f"Missing minted COOL output file: {{req_p}}")
PY
)

# Atomically pack tiny ~50-80 KB bundle tarball into sandbox root for transfer_output_files
TAR_TMP="$SCRATCH/${{BUNDLE_NAME}}.tar.gz.tmp"
tar -czf "$TAR_TMP" -C "$SCRATCH/cool_out" "$BUNDLE_NAME"
[[ -s "$TAR_TMP" ]] || {{ echo "ERROR: empty output COOL tarball for $BUNDLE_NAME" >&2; exit 19; }}
mv -f "$TAR_TMP" "$ORIG_PWD/${{BUNDLE_NAME}}.tar.gz"
"""


def _write_coolmint_input_bundle(
    coolmint_dir: Path,
    specs: Sequence[Mapping[str, Any]],
    *,
    geom_align_dir: Path,
    s233_align_dir: Path = DEFAULT_S233_ALIGN_DIR,
) -> tuple[Path, Path]:
    """Write `cool_mint_specs.json` (strict `allow_nan=False`) and input `coolmint_bundle.tar.gz`."""
    specs_path = coolmint_dir / "cool_mint_specs.json"
    write_json_atomic_strict(specs_path, list(specs))

    builder_src = SCRIPTS_DIR / "s235_geom_align_builder.py"
    probe_src = Path(s233_align_dir) / "geomodel_probe.json"
    params_src = Path(geom_align_dir) / "s235_rigid5_align_params.json"
    if not builder_src.is_file():
        raise FileNotFoundError(f"Missing required COOL builder script: {builder_src}")
    if not probe_src.is_file():
        raise FileNotFoundError(f"Missing required geomodel_probe.json: {probe_src}")
    needs_rigid5 = any(str(s.get("base_pose_mode", "")) == "s235_rigid5" for s in specs)
    if needs_rigid5 and not params_src.is_file():
        raise FileNotFoundError(f"Missing required s235_rigid5_align_params.json: {params_src}")

    bundle_tar = coolmint_dir / "coolmint_bundle.tar.gz"
    tmp_tar = coolmint_dir / f".tmp_coolmint_bundle_{os.getpid()}.tar.gz"
    try:
        with tarfile.open(tmp_tar, "w:gz") as tar:
            tar.add(specs_path, arcname="cool_mint_specs.json")
            tar.add(builder_src, arcname="s235_geom_align_builder.py")
            tar.add(probe_src, arcname="s233_align/geomodel_probe.json")
            if params_src.is_file():
                tar.add(params_src, arcname="s235_rigid5_align_params.json")
        os.replace(tmp_tar, bundle_tar)
    finally:
        tmp_tar.unlink(missing_ok=True)
    return specs_path, bundle_tar


def _parse_condor_log_status(
    log_path: Path,
    *,
    expected_cluster: int | None = None,
    proc_to_bundle: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Parse an HTCondor user log for `012 (` holds, `009 (` aborts, and `005 (` normal/error exits."""
    held: dict[str, str] = {}
    aborted: dict[str, str] = {}
    failed: dict[str, str] = {}
    terminated_ok: set[str] = set()

    if not log_path.is_file():
        return {
            "held": held,
            "aborted": aborted,
            "failed": failed,
            "terminated_ok": terminated_ok,
        }

    text = log_path.read_text(encoding="utf-8", errors="replace")
    blocks: list[list[str]] = []
    cur: list[str] = []
    for raw_ln in text.splitlines():
        if raw_ln.strip() == "...":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(raw_ln)
    if cur:
        blocks.append(cur)

    for blk in blocks:
        first = blk[0].strip() if blk else ""
        m = _CONDOR_EVENT_RE.match(first)
        if not m:
            continue
        code, cid_s, pid_s = m.group(1), m.group(2), m.group(3)
        cid, pid = int(cid_s), int(pid_s)
        if expected_cluster is not None and cid != int(expected_cluster):
            continue
        bname = (proc_to_bundle or {}).get(pid, f"proc{pid:03d}")
        jkey = f"{cid}.{pid:03d} ({bname})"
        body = "\n".join(blk)
        snippet = " | ".join(ln.strip() for ln in blk[:4] if ln.strip())

        if code == "012":
            held[jkey] = snippet
            terminated_ok.discard(jkey)
        elif code == "013":
            held.pop(jkey, None)
        elif code == "009":
            aborted[jkey] = snippet
            terminated_ok.discard(jkey)
        elif code == "005":
            m_rc = _CONDOR_RETVAL_RE.search(body)
            if m_rc and int(m_rc.group(1)) == 0:
                terminated_ok.add(jkey)
                failed.pop(jkey, None)
                held.pop(jkey, None)
            else:
                rc_desc = f"rc={m_rc.group(1)}" if m_rc else "abnormal_termination"
                failed[jkey] = f"{rc_desc}: {snippet}"
                terminated_ok.discard(jkey)

    return {
        "held": held,
        "aborted": aborted,
        "failed": failed,
        "terminated_ok": terminated_ok,
    }


def _wait_for_coolmint_condor(
    coolmint_dir: Path,
    submitted_entries: Sequence[dict[str, Any]],
    expected_bundles: Sequence[str],
    *,
    poll_interval_s: int = 15,
    max_wait_s: int = 1800,
) -> float:
    """Poll Condor COOL-mint jobs with fail-closed `012 (`/`009 (`/`005` non-zero detection; return wall-clock sec."""
    t0 = time.monotonic()
    out_dir = coolmint_dir / "out"
    n_expected = len(expected_bundles)
    while True:
        all_held: dict[str, str] = {}
        all_aborted: dict[str, str] = {}
        all_failed: dict[str, str] = {}
        n_term_ok = 0
        have_clusters = True

        for ent in submitted_entries:
            cid = ent.get("cluster_id")
            if cid is None:
                have_clusters = False
            st = _parse_condor_log_status(
                Path(ent["log_file"]),
                expected_cluster=cid,
                proc_to_bundle={i: bn for i, bn in enumerate(ent["bundles"])},
            )
            all_held.update(st["held"])
            all_aborted.update(st["aborted"])
            all_failed.update(st["failed"])
            n_term_ok += len(st["terminated_ok"])

        if all_held or all_aborted or all_failed:
            parts: list[str] = []
            if all_held:
                parts.append(f"HELD(012)={list(all_held.items())[:5]}")
            if all_aborted:
                parts.append(f"ABORTED(009)={list(all_aborted.items())[:5]}")
            if all_failed:
                parts.append(f"FAILED(005)={list(all_failed.items())[:5]}")
            raise RuntimeError(
                f"FAIL-CLOSED COOL-MINT CONDOR ERROR in {coolmint_dir.name}: " + "; ".join(parts)
            )

        ready_tars = [
            bn for bn in expected_bundles
            if (out_dir / f"{bn}.tar.gz").is_file() and (out_dir / f"{bn}.tar.gz").stat().st_size > 0
        ]
        n_ready = len(ready_tars)
        elapsed = time.monotonic() - t0
        if n_term_ok >= n_expected and have_clusters:
            if n_ready < n_expected:
                missing_tars = [bn for bn in expected_bundles if bn not in set(ready_tars)]
                raise RuntimeError(
                    f"FAIL-CLOSED COOL-MINT TRANSFER ERROR in {coolmint_dir.name}: "
                    f"all {n_expected} jobs exited 0 but {len(missing_tars)} output tarballs missing: "
                    f"{missing_tars[:10]}"
                )
            return elapsed
        if (not have_clusters) and n_ready >= n_expected:
            return elapsed
        if elapsed > float(max_wait_s):
            missing_tars = [bn for bn in expected_bundles if bn not in set(ready_tars)]
            raise TimeoutError(
                f"Timed out waiting for COOL-mint Condor wave {coolmint_dir.name} after {elapsed:.1f}s: "
                f"term_ok={n_term_ok}/{n_expected}, ready_tars={n_ready}/{n_expected}, "
                f"missing={missing_tars[:10]}"
            )
        time.sleep(max(5, int(poll_interval_s)))


def mint_cool_bundles_condor(
    specs: Sequence[Mapping[str, Any]],
    *,
    iter_tag: str,
    cool_root: Path,
    condor_root: Path,
    eos_tmp_root: Path,
    geom_align_dir: Path,
    ov_s234_run: Path,
    schedds: Sequence[str],
    dry_run: bool = False,
    skip_existing: bool = False,
    poll_interval_s: int = 15,
    max_wait_s: int = 1800,
    s233_align_dir: Path = DEFAULT_S233_ALIGN_DIR,
) -> dict[str, Any]:
    """
    Parallelize iteration `iter_tag` COOL DB minting onto 1-CPU `espresso` HTCondor jobs,
    then atomically unpack and verify ALL bundles into `cool_root / <bundle_name>`.
    """
    t0 = time.monotonic()
    if not specs:
        raise RuntimeError(f"Zero COOL specs provided for {iter_tag}")
    if not schedds:
        raise RuntimeError(f"Zero healthy schedds available for {iter_tag} COOL minting")

    coolmint_dir = condor_root / f"{iter_tag}_coolmint"
    logs_dir = coolmint_dir / "logs"
    out_dir = coolmint_dir / "out"
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs_list = [dict(s) for s in specs]
    specs_by_name = {str(s["bundle_name"]): s for s in specs_list}
    if len(specs_by_name) != len(specs_list):
        raise RuntimeError(f"Duplicate bundle_name entries in {iter_tag} COOL specs!")

    skipped_existing: list[str] = []
    todo_specs: list[dict[str, Any]] = []
    for sp in specs_list:
        bn = str(sp["bundle_name"])
        if skip_existing:
            ok_ex, _ = _is_valid_cool_bundle_on_disk(
                cool_root / bn,
                expected_bundle_name=bn,
                expected_cond_tag=str(sp["cond_tag"]),
                expected_dz_geo_mm=float(sp["dz_geo_mm"]),
            )
            if ok_ex:
                skipped_existing.append(bn)
                continue
        todo_specs.append(sp)

    specs_path, bundle_tar = _write_coolmint_input_bundle(
        coolmint_dir,
        specs_list,
        geom_align_dir=geom_align_dir,
        s233_align_dir=s233_align_dir,
    )

    needed_gdbs = sorted({str(s.get("geomdb_rel") or "") for s in todo_specs if s.get("geomdb_rel")})
    overlay_url = _ensure_coolmint_overlay_on_eos(
        needed_gdbs,
        eos_tmp_root=eos_tmp_root,
        geom_align_dir=geom_align_dir,
        ov_s234_run=ov_s234_run,
        dry_run=(dry_run or not todo_specs),
    )

    runner = coolmint_dir / "run_s235_coolmint_worker.sh"
    _write_atomic(runner, _render_coolmint_worker_script(overlay_url), mode=0o755)

    receipt: dict[str, Any] = {
        "iter_tag": iter_tag,
        "coolmint_dir": str(coolmint_dir),
        "cool_root": str(cool_root),
        "specs_json": str(specs_path),
        "bundle_tar": str(bundle_tar),
        "overlay_url": overlay_url,
        "job_flavour": "espresso",
        "request_cpus": 1,
        "request_memory": 3000,
        "request_disk": 2000000,
        "dry_run": bool(dry_run),
        "skip_existing": bool(skip_existing),
        "n_specs": len(specs_list),
        "n_to_submit": len(todo_specs),
        "n_skipped_existing": len(skipped_existing),
        "skipped_existing": skipped_existing,
        "schedds": {},
    }

    submitted_entries: list[dict[str, Any]] = []
    if todo_specs:
        # Remove stale output tarballs for bundles being rebuilt so we never unpack old data
        if not dry_run:
            for sp in todo_specs:
                (out_dir / f"{sp['bundle_name']}.tar.gz").unlink(missing_ok=True)

        buckets: dict[str, list[dict[str, Any]]] = {str(s): [] for s in schedds}
        for idx, sp in enumerate(todo_specs):
            buckets[str(schedds[idx % len(schedds)])].append(sp)

        for s_name, s_specs in buckets.items():
            if not s_specs:
                continue
            short = s_name.split(".", 1)[0]
            bnames = [str(sp["bundle_name"]) for sp in s_specs]
            blist_p = coolmint_dir / f"bundle_names_{short}.txt"
            _write_atomic(blist_p, "\n".join(bnames) + "\n")
            log_p = logs_dir / f"condor_coolmint_{short}.log"
            if not dry_run:
                log_p.unlink(missing_ok=True)
            sub_txt = f"""universe = vanilla
initialdir = {coolmint_dir}
executable = {runner}
arguments = $(BUNDLE_NAME)
output = {logs_dir}/$(BUNDLE_NAME).out
error = {logs_dir}/$(BUNDLE_NAME).err
log = {log_p}
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {bundle_tar}
transfer_output_files = $(BUNDLE_NAME).tar.gz
transfer_output_remaps = "$(BUNDLE_NAME).tar.gz = out/$(BUNDLE_NAME).tar.gz"
request_cpus = 1
request_memory = 3000
request_disk = 2000000
+JobFlavour = "espresso"
requirements = (OpSysAndVer =?= "AlmaLinux9")
MY.SendCredential = True
max_retries = 1
queue BUNDLE_NAME from {blist_p}
"""
            sub_p = coolmint_dir / f"submit_coolmint_{short}.sub"
            _write_atomic(sub_p, sub_txt)
            if dry_run:
                receipt["schedds"][s_name] = {
                    "n_jobs": len(bnames),
                    "sub_file": str(sub_p),
                    "log_file": str(log_p),
                    "bundles": bnames,
                    "status": "dry_run",
                }
            else:
                res = subprocess.run(
                    build_condor_submit_cmd(sub_p, s_name),
                    env=build_condor_submit_env(s_name),
                    cwd=str(coolmint_dir),
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"condor_submit failed for COOL minting on {s_name}: {res.stderr.strip()}"
                    )
                m_cl = _CONDOR_CLUSTER_RE.search(res.stdout)
                cid = int(m_cl.group(1)) if m_cl else None
                ent = {
                    "schedd": s_name,
                    "n_jobs": len(bnames),
                    "cluster_id": cid,
                    "sub_file": str(sub_p),
                    "log_file": str(log_p),
                    "bundles": bnames,
                    "stdout": res.stdout.strip(),
                    "condor_q": format_condor_q_hint(s_name),
                    "status": "submitted",
                }
                receipt["schedds"][s_name] = ent
                submitted_entries.append(ent)

    receipt_path = coolmint_dir / "coolmint_submission_receipt.json"
    receipt["receipt_path"] = str(receipt_path)
    write_json_atomic_strict(receipt_path, receipt)

    if dry_run:
        receipt["wall_s"] = round(time.monotonic() - t0, 3)
        return receipt

    condor_wait_s = 0.0
    if todo_specs:
        print(
            f"[s235_coolmint] {iter_tag}: submitted {len(todo_specs)}/{len(specs_list)} espresso COOL-mint jobs "
            f"(skipped_existing={len(skipped_existing)}) across {len(submitted_entries)} schedds",
            flush=True,
        )
        condor_wait_s = _wait_for_coolmint_condor(
            coolmint_dir,
            submitted_entries,
            [str(s["bundle_name"]) for s in todo_specs],
            poll_interval_s=poll_interval_s,
            max_wait_s=max_wait_s,
        )
        for sp in todo_specs:
            bn = str(sp["bundle_name"])
            _unpack_and_verify_cool_bundle(out_dir / f"{bn}.tar.gz", cool_root, sp)

    # Final fail-closed audit across ALL 36 (or N) bundles before submitting reco jobs
    max_err_all = 0.0
    for sp in specs_list:
        bn = str(sp["bundle_name"])
        bdir = cool_root / bn
        ok_b, reason_b = _is_valid_cool_bundle_on_disk(
            bdir,
            expected_bundle_name=bn,
            expected_cond_tag=str(sp["cond_tag"]),
            expected_dz_geo_mm=float(sp["dz_geo_mm"]),
        )
        if not ok_b:
            raise RuntimeError(f"FAIL-CLOSED COOL AUDIT [{iter_tag}/{bn}]: {reason_b}")
        rep = json.loads((bdir / "build_report.json").read_text(encoding="utf-8"))
        max_err_all = max(max_err_all, float(rep["max_pool_matrix_err"]))

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        **receipt,
        "status": "completed",
        "condor_wait_s": round(condor_wait_s, 2),
        "wall_s": wall_s,
        "max_pool_matrix_err_all": max_err_all,
    }
    write_json_atomic_strict(coolmint_dir / "coolmint_summary.json", summary)
    print(
        f"[s235_coolmint] {iter_tag}: ALL {len(specs_list)} COOL bundles verified on disk "
        f"(minted={len(todo_specs)}, skipped={len(skipped_existing)}, "
        f"max_pool_matrix_err={max_err_all:.2e}, condor_wait={condor_wait_s:.1f}s, total_wall={wall_s:.1f}s)",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# 3B. Iteration Job Builder, Polling Loop & Closed-Loop Orchestrator
# ---------------------------------------------------------------------------

def _build_smoke_env_c_cmd(
    python_args: Sequence[str],
    *,
    ov_run_dir: Path,
    env_c_base: Mapping[str, str],
) -> list[str]:
    """Build a pristine `/usr/bin/env -i` Env C command preserving `env_c_base` and wrapping `source` in `set +eu`."""
    asetup_p = Path(str(ASETUP_FASER)).resolve()
    c92_setup_p = Path(str(CALYPSO_92EDAF0D_INSTALL)).resolve() / "setup.sh"
    ov_setup_p = Path(ov_run_dir).expanduser().resolve() / "setup.sh"
    py_cli_quoted = " ".join(shlex.quote(str(x)) for x in python_args)
    bash_env_c = (
        "set -euo pipefail; "
        "unset LD_PRELOAD S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true; "
        "export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase; "
        "ENV_RC=0; set +eu; "
        "source \"$ATLAS_LOCAL_ROOT_BASE/user/atlasLocalSetup.sh\" --quiet || ENV_RC=$?; "
        f"[[ $ENV_RC -eq 0 ]] && {{ source \"$AtlasSetup/scripts/asetup.sh\" --input={shlex.quote(str(asetup_p))} Athena,24.0.41 || ENV_RC=$?; }}; "
        f"[[ $ENV_RC -eq 0 ]] && {{ source {shlex.quote(str(c92_setup_p))} || ENV_RC=$?; }}; "
        "[[ $ENV_RC -eq 0 ]] && { unset S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP || true; "
        f"source {shlex.quote(str(ov_setup_p))} || ENV_RC=$?; }}; "
        "set -eu; "
        "if [[ $ENV_RC -ne 0 ]]; then exit \"$ENV_RC\"; fi; "
        f"exec python3 {py_cli_quoted}"
    )
    return [
        "/usr/bin/env",
        "-i",
        *(f"{k}={v}" for k, v in env_c_base.items()),
        "/bin/bash",
        "-c",
        bash_env_c,
    ]


def _load_sample_2shards(s231_vault_dir: Path) -> dict[str, list[dict[str, Any]]]:
    c16661 = [s for s in _build_clean3st_p1_slices() if s["era_tag"] == "016661"][:2]
    r25 = _build_raw25_cr_slices(s231_vault_dir, n_shards=2)
    mc12 = _build_mc_lowp_12_slices()
    mc_log2 = [s for s in mc12 if int(s["dsid"]) == 100015][:2]
    return {"016661": c16661, "raw25_cr": r25, "mc_lowp_logE": mc_log2}


def _wait_for_condor_iter(
    stage_dir: Path,
    eos_tmp_dir: Path,
    *,
    poll_interval_s: int = 30,
    max_wait_s: int = 7200,
) -> dict[str, Any]:
    t0 = time.monotonic()
    while True:
        st = status_s235_wave(stage_dir, eos_tmp_dir)
        if st["n_done"] >= st["n_total"]:
            return st
        if st["n_bad"] > 0 and (st["n_done"] + st["n_bad"] >= st["n_total"]):
            raise RuntimeError(
                f"Exp 2B iteration wave failed with {st['n_bad']} bad shards: {st['bad_ids'][:10]}"
            )
        if time.monotonic() - t0 > float(max_wait_s):
            raise TimeoutError(
                f"Timed out waiting for {stage_dir.name}: done={st['n_done']}/{st['n_total']}, "
                f"missing={st['n_missing']}, bad={st['n_bad']}"
            )
        time.sleep(max(5, int(poll_interval_s)))


def run_exp2b_multi_iter(args: argparse.Namespace) -> dict[str, Any]:
    build_cool_bundle_from_params, solve_station_rigid_woodbury, compose_rigid_se3_update = _import_track1_builder()

    samples_sel = list(args.samples) if args.samples else list(EXP2B_SAMPLES.keys())
    seeds_sel = list(args.seeds) if args.seeds else list(EXP2B_SEEDS.keys())
    modes_sel = list(args.modes) if args.modes else list(EXP2B_MODES)
    n_iters = int(args.max_iters)
    resume_iter = int(args.resume_iter)

    if n_iters < 1:
        raise ValueError(f"--max-iters must be >= 1, got {n_iters}")
    if args.smoke_test and args.condor_mint_cool:
        raise ValueError("--condor-mint-cool cannot be combined with --smoke-test (local 1-core, zero Condor)")

    condor_root = Path(args.condor_dir).expanduser()
    eos_tmp_root = Path(args.eos_tmp_dir).expanduser()
    vault_root = Path(args.vault_dir).expanduser()
    geom_align_dir = Path(args.geom_align_dir).expanduser()
    cool_root = geom_align_dir / "cool"
    traj_json = Path(args.out_json).expanduser()

    # Isolate default paths on --smoke-test / --dry-run so production trajectories/dirs/COOL are NEVER overwritten!
    if args.smoke_test:
        if condor_root == DEFAULT_W3_CONDOR_DIR:
            condor_root = DEFAULT_W3_CONDOR_DIR.with_name(DEFAULT_W3_CONDOR_DIR.name + "_smoke")
        if eos_tmp_root == DEFAULT_W3_EOS_TMP_DIR:
            eos_tmp_root = DEFAULT_W3_EOS_TMP_DIR.with_name(DEFAULT_W3_EOS_TMP_DIR.name + "_smoke")
        if vault_root == DEFAULT_W3_VAULT_DIR:
            vault_root = DEFAULT_W3_VAULT_DIR.with_name(DEFAULT_W3_VAULT_DIR.name + "_smoke")
        if traj_json == DEFAULT_TRAJ_JSON:
            traj_json = DEFAULT_TRAJ_JSON.with_name("s235_exp2b_iter_trajectories.smoke.json")
        cool_root = vault_root / "cool"
        samples_sel = [samples_sel[0]]
        seeds_sel = ["seed0"]
        modes_sel = ["free6_rigid_dqop"]
        n_iters = min(n_iters, 2)
    elif args.dry_run:
        if condor_root == DEFAULT_W3_CONDOR_DIR:
            condor_root = DEFAULT_W3_CONDOR_DIR.with_name(DEFAULT_W3_CONDOR_DIR.name + "_dryrun")
        if eos_tmp_root == DEFAULT_W3_EOS_TMP_DIR:
            eos_tmp_root = DEFAULT_W3_EOS_TMP_DIR.with_name(DEFAULT_W3_EOS_TMP_DIR.name + "_dryrun")
        if vault_root == DEFAULT_W3_VAULT_DIR:
            vault_root = DEFAULT_W3_VAULT_DIR.with_name(DEFAULT_W3_VAULT_DIR.name + "_dryrun")
        if traj_json == DEFAULT_TRAJ_JSON:
            traj_json = DEFAULT_TRAJ_JSON.with_name("s235_exp2b_iter_trajectories.dry_run.json")

    if resume_iter < 0 or resume_iter >= n_iters:
        raise ValueError(f"--resume-iter must be in [0, {n_iters - 1}], got {resume_iter}")

    sample_shards = _load_sample_2shards(Path(args.s231_vault_dir))
    if args.smoke_test:
        sample_shards = {k: v[:1] for k, v in sample_shards.items()}

    # Load or initialize per-(sample, seed, mode) trajectory state (fail-closed on --resume-iter > 0!)
    if resume_iter > 0:
        if not traj_json.is_file():
            raise FileNotFoundError(
                f"FAIL-CLOSED RESUME: --resume-iter {resume_iter} requires existing {traj_json}!"
            )
        traj_doc = json.loads(traj_json.read_text(encoding="utf-8"))
        states: dict[str, dict[str, Any]] = traj_doc.get("trajectories", {})
        for s_name in samples_sel:
            for sd_name in seeds_sel:
                for md_name in modes_sel:
                    tkey = f"{s_name}__{sd_name}__{md_name}"
                    if tkey not in states:
                        raise ValueError(f"FAIL-CLOSED RESUME: trajectory {tkey!r} missing from {traj_json}!")
                    hist = states[tkey].get("history", [])
                    if len(hist) != resume_iter or any(h.get("status") != "ok" for h in hist):
                        raise ValueError(
                            f"FAIL-CLOSED RESUME: trajectory {tkey!r} has {len(hist)} history entries "
                            f"(expected exact {resume_iter} 'ok' entries, no dry-run rows)!"
                        )
    else:
        traj_doc = {
            "schema_version": SCHEMA_VERSION,
            "guard_version": GUARD_VERSION,
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "max_iters": n_iters,
            "samples": samples_sel,
            "seeds": seeds_sel,
            "modes": modes_sel,
            "trajectories": {},
        }
        states = traj_doc["trajectories"]
        for s_name in samples_sel:
            sp = EXP2B_SAMPLES[s_name]
            z_piv = float(sp["z_pivot_mm"])
            for sd_name in seeds_sel:
                a0 = list(EXP2B_SEEDS[sd_name])
                T0 = _se3_from_alpha6(a0, z_piv)
                for md_name in modes_sel:
                    tkey = f"{s_name}__{sd_name}__{md_name}"
                    states[tkey] = {
                        "sample": s_name,
                        "seed": sd_name,
                        "mode": md_name,
                        "z_pivot_mm": z_piv,
                        "dz_geo_mm": float(sp["dz_geo_mm"]),
                        "x_over_x0": float(sp["x_over_x0"]),
                        "kappa_fd": float(sp["kappa_fd"]),
                        "alpha_6_cur": list(a0),
                        "G_cur_by_ly": {str(ly): T0.tolist() for ly in range(3)},
                        "history": [],
                    }

    if args.smoke_test:
        schedds = ["local-1core"]
    elif args.dry_run and not args.schedds:
        schedds = list(HEALTHY_TIER1_SCHEDDS)
    else:
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=(not args.dry_run))

    for k in range(resume_iter, n_iters):
        iter_tag = f"iter{k}"
        iter_stage_dir = condor_root / iter_tag
        iter_eos_tmp = eos_tmp_root / iter_tag
        iter_vault_dir = vault_root / iter_tag
        iter_vault_dir.mkdir(parents=True, exist_ok=True)

        iter_jobs: list[dict[str, Any]] = []
        iter_cool_specs: list[dict[str, Any]] = []
        cfg_counter = 500 + k * 100

        # 1. Mint Iter k COOL SQLite bundle for every (sample, seed, mode)
        for s_name in samples_sel:
            sp = EXP2B_SAMPLES[s_name]
            shards = sample_shards[s_name]
            z_piv = float(sp["z_pivot_mm"])
            dz_geo = float(sp["dz_geo_mm"])
            geomdb_rel_s = _geomdb_rel(dz_geo, sp["dz_tag"])
            geomdb_abs = (
                (geom_align_dir / geomdb_rel_s)
                if abs(dz_geo) > 1.0e-6
                else None
            )
            for sd_name in seeds_sel:
                for md_name in modes_sel:
                    tkey = f"{s_name}__{sd_name}__{md_name}"
                    st = states[tkey]
                    bundle_name = f"s235_exp2b_{iter_tag}_{s_name}_{sd_name}_{md_name}"
                    cond_tag = f"TRACKER-ALIGN-S235-E2B-I{k}"
                    G_ly = {int(ly): np.asarray(mat, dtype=np.float64) for ly, mat in st["G_cur_by_ly"].items()}

                    iter_cool_specs.append({
                        "bundle_name": bundle_name,
                        "dz_geo_mm": dz_geo,
                        "era_key": str(sp["era_key"]),
                        "alpha_6": [float(x) for x in st["alpha_6_cur"]],
                        "plane_transforms_by_ly": {
                            str(int(ly)): np.asarray(mat, dtype=np.float64).tolist()
                            for ly, mat in st["G_cur_by_ly"].items()
                        },
                        "base_pose_mode": str(sp["base_pose_mode"]),
                        "run_start": int(sp["run_start"]),
                        "run_end": int(sp["run_end"]),
                        "geomdb_abs": str(geomdb_abs.resolve()) if geomdb_abs is not None else None,
                        "geomdb_rel": geomdb_rel_s,
                        "cond_tag": cond_tag,
                        "is_mc": bool(sp["is_mc"]),
                        "z_pivot_ref_mm": z_piv,
                    })

                    if (not args.condor_mint_cool) and (not args.dry_run):
                        need_mint = True
                        if args.skip_existing_cool:
                            ok_ex, _ = _is_valid_cool_bundle_on_disk(
                                cool_root / bundle_name,
                                expected_bundle_name=bundle_name,
                                expected_cond_tag=cond_tag,
                                expected_dz_geo_mm=dz_geo,
                            )
                            if ok_ex:
                                need_mint = False
                        if need_mint:
                            build_cool_bundle_from_params(
                                cool_root,
                                bundle_name,
                                dz_geo_mm=dz_geo,
                                params_by_era={
                                    sp["era_key"]: {
                                        "alpha_6": list(st["alpha_6_cur"]),
                                        "plane_transforms_by_ly": G_ly,
                                        "base_pose_mode": str(sp["base_pose_mode"]),
                                        "run_start": int(sp["run_start"]),
                                        "run_end": int(sp["run_end"]),
                                    }
                                },
                                geomdb_path=geomdb_abs,
                                cond_tag=cond_tag,
                                is_mc=bool(sp["is_mc"]),
                                z_pivot_ref_mm=z_piv,
                                s235_params_path=(geom_align_dir / "s235_rigid5_align_params.json"),
                            )

                    cfg_id = cfg_counter
                    cfg_counter += 1
                    for sl_i, sl in enumerate(shards):
                        jid = f"s235_e2b_i{k}_{s_name}_{sd_name}_{md_name}_s{sl_i:02d}"
                        vg = f"exp2b_i{k}_{tkey}"
                        if s_name == "016661":
                            jrec = {
                                "job_id": jid, "vault_group": vg, "dataset_split": "exp2b_iter",
                                "input_mode": "clean_align_raw", "is_mc": False, "run": 16661,
                                "geom": "TI12Data04", "cond": "OFLCOND-FASER-06",
                                "dataset_id": int(sp["dataset_id"]), "file_seq": sl_i,
                                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN, "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                                "inputs": list(sl["inputs"]), "skip": int(sl["skip"]), "nevents": int(sl["nevents"]),
                                "config_id": cfg_id, "config_name": vg.upper(),
                                "dz_geo_mm": dz_geo, "dz_tag": sp["dz_tag"], "ift_env_margin_mm": 7.0,
                                "align_bundle": bundle_name,
                                "geomdb_rel": _geomdb_rel(dz_geo, sp["dz_tag"]),
                                "matmap_rel": _matmap_rel("TI12Data04", sp["dz_tag"]),
                            }
                        elif s_name == "raw25_cr":
                            jrec = {
                                "job_id": jid, "vault_group": vg, "dataset_split": "exp2b_iter",
                                "input_mode": "data_raw25", "is_mc": False, "run": int(sl["run"]),
                                "geom": "TI12Data05", "cond": "OFLCOND-FASER-06",
                                "dataset_id": int(sp["dataset_id"]), "file_seq": sl_i,
                                "sample_kind": SAMPLE_KIND_DATA, "stream_tag": 3,
                                "inputs": list(sl["inputs"]),
                                "target_event_ids": list(sl["target_event_ids"]),
                                "target_meta": dict(sl["target_meta"]),
                                "allowed_stream_tags": [3], "skip": 0, "nevents": -1,
                                "config_id": cfg_id, "config_name": vg.upper(),
                                "dz_geo_mm": dz_geo, "dz_tag": sp["dz_tag"], "ift_env_margin_mm": 7.0,
                                "align_bundle": bundle_name,
                                "geomdb_rel": _geomdb_rel(dz_geo, sp["dz_tag"]),
                                "matmap_rel": _matmap_rel("TI12Data05", sp["dz_tag"]),
                            }
                        else:
                            jrec = {
                                "job_id": jid, "vault_group": vg, "dataset_split": "exp2b_iter",
                                "input_mode": "mc_rdo", "is_mc": True, "run": int(sl["dsid"]),
                                "geom": str(sl["geom"]), "cond": "",
                                "dataset_id": int(sp["dataset_id"]), "file_seq": sl_i,
                                "sample_kind": SAMPLE_KIND_MUONGUN, "stream_tag": 0,
                                "inputs": [to_xrootd_url(str(sl["input"]))],
                                "skip": int(sl["skip"]), "nevents": int(sl["nevents"]),
                                "config_id": cfg_id, "config_name": vg.upper(),
                                "dz_geo_mm": dz_geo, "dz_tag": sp["dz_tag"], "ift_env_margin_mm": 7.0,
                                "align_bundle": bundle_name,
                                "geomdb_rel": "",
                                "matmap_rel": _matmap_rel(str(sl["geom"]), sp["dz_tag"]),
                            }
                        iter_jobs.append(jrec)

        if args.condor_mint_cool:
            coolmint_res = mint_cool_bundles_condor(
                iter_cool_specs,
                iter_tag=iter_tag,
                cool_root=cool_root,
                condor_root=condor_root,
                eos_tmp_root=eos_tmp_root,
                geom_align_dir=geom_align_dir,
                ov_s234_run=Path(args.ov_s234_run),
                schedds=schedds,
                dry_run=bool(args.dry_run),
                skip_existing=bool(args.skip_existing_cool),
                poll_interval_s=int(args.coolmint_poll_interval_s),
                max_wait_s=int(args.coolmint_max_wait_s),
            )
            traj_doc.setdefault("coolmint_receipts", {})[iter_tag] = str(coolmint_res["receipt_path"])

        if args.smoke_test and (not args.dry_run):
            # Single-shard local 1-core smoke execution inside pristine Env C (ZERO HTCondor submission!)
            shards_dir = iter_eos_tmp / "shards"
            shards_dir.mkdir(parents=True, exist_ok=True)
            ov_run_dir = Path(args.ov_s234_run).expanduser()
            env_c_base: dict[str, str] = {
                "HOME": os.environ.get("HOME", "/tmp"),
                "USER": os.environ.get("USER", "xcheng"),
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "TERM": "dumb",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            for keep_k in ("KRB5CCNAME", "X509_USER_PROXY", "X509_CERT_DIR", "TMPDIR"):
                if os.environ.get(keep_k):
                    env_c_base[keep_k] = os.environ[keep_k]
            for tk in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "ROOT_MAX_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS",
            ):
                env_c_base[tk] = "1"

            for j in iter_jobs:
                raw_local = shards_dir / f"raw_{j['job_id']}.root"
                shd_local = shards_dir / f"shard_{j['job_id']}.root"
                aud_local = shards_dir / f"{j['job_id']}_audit.json"
                bdir = cool_root / str(j["align_bundle"])
                dbs = sorted(bdir.glob("*.db"))
                cats = sorted(bdir.glob("*PoolFileCatalog.xml"))
                if not (dbs and cats):
                    raise FileNotFoundError(
                        f"FAIL-CLOSED SMOKE COOL CHECK: missing *.db or *PoolFileCatalog.xml in {bdir}"
                    )

                reco_args = [
                    str((SCRIPTS_DIR / "s235_direct_geomodel_reco.py").resolve()),
                    "--input-mode", str(j["input_mode"]),
                    "--config-id", str(j["config_id"]),
                    "--config-name", str(j["config_name"]),
                    "--geom", str(j["geom"]),
                    "--expected-dz-geo-mm", str(j["dz_geo_mm"]),
                    "--material-map", str((geom_align_dir / str(j["matmap_rel"])).resolve()),
                    "--ift-env-margin-mm", "7.0",
                    "--skip", str(int(j.get("skip", 0))),
                    "--nevents", str(int(args.smoke_nevents)),
                    "--out-root", str(raw_local.resolve()),
                    "--run-iov-id", str(j["run"]),
                    "--dataset-id", str(j["dataset_id"]),
                    "--sample-kind", str(j["sample_kind"]),
                    "--stream-tag", str(j["stream_tag"]),
                    "--align-sqlite", str(dbs[0].resolve()),
                    "--align-catalog", str(cats[0].resolve()),
                    "--inputs", *list(j["inputs"]),
                ]
                if j.get("cond"):
                    reco_args += ["--cond", str(j["cond"])]
                if j.get("geomdb_rel"):
                    reco_args += ["--geom-sqlite", str((geom_align_dir / str(j["geomdb_rel"])).resolve())]

                tgt_ev_json: Path | None = None
                tgt_meta_json: Path | None = None
                if j.get("target_event_ids"):
                    tgt_ev_json = (shards_dir / f"target_events_{j['job_id']}.json").resolve()
                    write_json_atomic_strict(
                        tgt_ev_json,
                        {
                            "blinding_guard_version": GUARD_VERSION,
                            "data_2526_sr_rows": 0,
                            "blinding_leaked_data_2526": 0,
                            "allowed_stream_tags": list(j.get("allowed_stream_tags", [int(j["stream_tag"])])),
                            "event_ids": [int(x) for x in j["target_event_ids"]],
                        },
                    )
                    reco_args += ["--target-events-json", str(tgt_ev_json)]
                if j.get("target_meta"):
                    tgt_meta_json = (shards_dir / f"target_meta_{j['job_id']}.json").resolve()
                    write_json_atomic_strict(
                        tgt_meta_json,
                        {
                            "run": int(j["run"]),
                            "events": dict(j["target_meta"]),
                        },
                    )

                env_c_cmd = _build_smoke_env_c_cmd(
                    reco_args,
                    ov_run_dir=ov_run_dir,
                    env_c_base=env_c_base,
                )
                with tempfile.TemporaryDirectory(prefix="s235_e2b_smoke_env_") as tmp_env_dir:
                    r_reco = subprocess.run(
                        env_c_cmd,
                        cwd=tmp_env_dir,
                        capture_output=True,
                        text=True,
                    )
                if r_reco.returncode != 0:
                    raise RuntimeError(
                        f"Local Env C smoke reco failed for {j['job_id']} (rc={r_reco.returncode}):\n"
                        f"STDOUT tail:\n{r_reco.stdout[-600:]}\nSTDERR tail:\n{r_reco.stderr[-600:]}"
                    )
                cmd_comp = [
                    sys.executable, str(SCRIPTS_DIR / "s235_compact_merge.py"),
                    "--mode", "compact_shard",
                    "--job-id", str(j["job_id"]),
                    "--dataset-split", "exp2b_iter",
                    "--in-raw-root", str(raw_local),
                    "--out-root", str(shd_local),
                    "--out-json", str(aud_local),
                    "--config-id", str(j["config_id"]),
                    "--config-name", str(j["config_name"]),
                    "--dz-geo-mm", str(j["dz_geo_mm"]),
                    "--run", str(j["run"]),
                    "--geom", str(j["geom"]),
                    "--dataset-id", str(j["dataset_id"]),
                    "--file-seq", str(j["file_seq"]),
                    "--sample-kind", str(j["sample_kind"]),
                    "--stream-tag", str(j["stream_tag"]),
                ]
                if tgt_meta_json is not None:
                    cmd_comp += ["--target-meta-json", str(tgt_meta_json), "--calib-dir", str(TIMING_CALIB_DIR)]
                if j.get("is_mc"):
                    cmd_comp.append("--is-mc")
                r_comp = subprocess.run(cmd_comp, capture_output=True, text=True)
                raw_local.unlink(missing_ok=True)
                if r_comp.returncode != 0:
                    raise RuntimeError(f"Local smoke compact failed for {j['job_id']}: {r_comp.stderr[-400:]}")
        else:
            ov_tar = DEFAULT_CACHE_DIR / f"env_c_s235_w3_{iter_tag}_overlay.tar.zst"
            if not args.dry_run:
                build_s235_wave_overlay_tarball(
                    ov_tar,
                    needed_geomdb_rels=[str(j["geomdb_rel"]) for j in iter_jobs],
                    needed_matmap_rels=[str(j["matmap_rel"]) for j in iter_jobs],
                    needed_cool_bundles=[str(j["align_bundle"]) for j in iter_jobs],
                    ov_s234_run=Path(args.ov_s234_run),
                    geom_align_dir=geom_align_dir,
                )

            submit_s235_wave(
                f"w3_p2_iter2b_{iter_tag}",
                iter_jobs,
                stage_dir=iter_stage_dir,
                eos_tmp_dir=iter_eos_tmp,
                schedds=schedds,
                dry_run=bool(args.dry_run),
                overlay_tarzst=ov_tar,
                geom_align_dir=geom_align_dir,
                ov_s234_run=Path(args.ov_s234_run),
                job_flavour=args.job_flavour,
            )

        if args.dry_run:
            # Record dry-run plan metadata and stop after planning all iterations
            for s_name in samples_sel:
                for sd_name in seeds_sel:
                    for md_name in modes_sel:
                        tkey = f"{s_name}__{sd_name}__{md_name}"
                        states[tkey]["history"].append({
                            "iter": k,
                            "status": "dry_run_planned",
                            "alpha_6_before": list(states[tkey]["alpha_6_cur"]),
                        })
            continue

        # 2. Wait for Iter k Condor wave (skipped on local smoke-test), merge shards, compute SE(3) update
        if not args.smoke_test:
            _wait_for_condor_iter(
                iter_stage_dir,
                iter_eos_tmp,
                poll_interval_s=int(args.poll_interval_s),
                max_wait_s=int(args.max_wait_s),
            )

        by_vg: dict[str, list[Path]] = {}
        for j in iter_jobs:
            by_vg.setdefault(j["vault_group"], []).append(
                iter_eos_tmp / "shards" / f"shard_{j['job_id']}.root"
            )

        for s_name in samples_sel:
            sp = EXP2B_SAMPLES[s_name]
            z_piv = float(sp["z_pivot_mm"])
            for sd_name in seeds_sel:
                for md_name in modes_sel:
                    tkey = f"{s_name}__{sd_name}__{md_name}"
                    st = states[tkey]
                    vg = f"exp2b_i{k}_{tkey}"
                    merged_root = iter_vault_dir / f"{vg}.root"
                    merge_s235_shards(
                        by_vg[vg],
                        merged_root,
                        expected_dz_geo_mm=float(sp["dz_geo_mm"]),
                        require_2526_cr_only=(s_name == "raw25_cr"),
                    )

                    wb_in, metrics = extract_woodbury_inputs_and_metrics(merged_root, z_pivot_mm=z_piv)
                    if md_name == "free6_rigid_dqop" and not math.isfinite(metrics["dqop_dty4"]):
                        raise RuntimeError(
                            f"FAIL-CLOSED ITERATION {k} ({tkey}): non-finite dqop_dty4={metrics['dqop_dty4']!r} "
                            f"(n_tracks_p100={metrics['n_tracks_p100']})!"
                        )
                    fit_res = solve_station_rigid_woodbury(
                        wb_in["ux"], wb_in["uy"], wb_in["tx"], wb_in["ty"],
                        wb_in["x_hit"], wb_in["y_hit"], wb_in["z_hit"],
                        wb_in["du_mm"], wb_in["valid"], wb_in["p_gev"],
                        z_pivot_mm=z_piv,
                        x_over_x0=float(sp["x_over_x0"]),
                        mode=md_name,
                        dz_side_mm=wb_in["dz_side_mm"],
                        fixed_dz_mm=0.0,
                        dqop_dty4=metrics["dqop_dty4"] if md_name == "free6_rigid_dqop" else None,
                        kappa_fd=float(sp["kappa_fd"]) if md_name == "free6_rigid_dqop" else None,
                        prior_rxry_sigma_mrad=(6.0 if md_name == "legacy_local_rx" else None),
                    )
                    delta_alpha = [float(x) for x in fit_res["delta_alpha_6"]]
                    if not all(math.isfinite(x) for x in delta_alpha):
                        raise RuntimeError(
                            f"FAIL-CLOSED ITERATION {k} ({tkey}): non-finite delta_alpha_6={delta_alpha!r}!"
                        )

                    # Exact SE(3) composition: T_new = DeltaT @ T_old
                    # Rigid modes pivot around z_piv (±31.5 mm); legacy_local_rx pivots per layer around z_plane_ly!
                    G_old = {int(ly): np.asarray(mat, dtype=np.float64) for ly, mat in st["G_cur_by_ly"].items()}
                    if md_name == "legacy_local_rx":
                        G_new = {
                            ly: _se3_from_alpha6(delta_alpha, z_piv + (ly - 1) * 31.5) @ G_old[ly]
                            for ly in (0, 1, 2)
                        }
                    else:
                        G_new = compose_rigid_se3_update(G_old, delta_alpha, z_piv)
                    alpha_after = _alpha6_from_se3(G_new[1], z_piv)

                    st["history"].append({
                        "iter": k,
                        "status": "ok",
                        "vault_root": str(merged_root),
                        "alpha_6_before": list(st["alpha_6_cur"]),
                        "delta_alpha_6": delta_alpha,
                        "alpha_6_after": alpha_after,
                        "sigma_6": [float(x) for x in fit_res["sigma_6"]],
                        "cond_H_phys": float(fit_res.get("cond_H_phys", float("nan"))),
                        "cond_R": float(fit_res.get("cond_R", float("nan"))),
                        "iqr68_pre_um": float(fit_res.get("iqr68_pre_um", float("nan"))),
                        "iqr68_post_um": float(fit_res.get("iqr68_post_um", float("nan"))),
                        **metrics,
                    })
                    st["alpha_6_cur"] = alpha_after
                    st["G_cur_by_ly"] = {str(ly): np.asarray(mat, dtype=np.float64).tolist() for ly, mat in G_new.items()}

        traj_doc["out_json"] = str(traj_json)
        write_json_atomic_strict(traj_json, traj_doc)

    traj_doc["out_json"] = str(traj_json)
    if args.dry_run:
        write_json_atomic_strict(traj_json, traj_doc)
    return traj_doc


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Track 2 Pillar 2 Experiment 2B 5-Iteration Closed-Loop Alignment Orchestrator"
    )
    ap.add_argument("--samples", nargs="*", default=None, choices=list(EXP2B_SAMPLES.keys()))
    ap.add_argument("--seeds", nargs="*", default=None, choices=list(EXP2B_SEEDS.keys()))
    ap.add_argument("--modes", nargs="*", default=None, choices=list(EXP2B_MODES))
    ap.add_argument("--max-iters", type=int, default=5)
    ap.add_argument("--resume-iter", type=int, default=0)
    ap.add_argument("--poll-interval-s", type=int, default=30)
    ap.add_argument("--max-wait-s", type=int, default=7200)
    ap.add_argument("--schedds", nargs="*", default=None)
    ap.add_argument("--job-flavour", default="microcentury", choices=["microcentury", "longlunch"])
    ap.add_argument("--condor-dir", default=str(DEFAULT_W3_CONDOR_DIR))
    ap.add_argument("--eos-tmp-dir", default=str(DEFAULT_W3_EOS_TMP_DIR))
    ap.add_argument("--vault-dir", default=str(DEFAULT_W3_VAULT_DIR))
    ap.add_argument("--geom-align-dir", default=str(DEFAULT_S235_GEOM_ALIGN_DIR))
    ap.add_argument("--ov-s234-run", default=str(DEFAULT_OV_S234_RUN))
    ap.add_argument("--s231-vault-dir", default=str(DEFAULT_S231_VAULT_ROOT))
    ap.add_argument("--out-json", default=str(DEFAULT_TRAJ_JSON))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--condor-mint-cool",
        action="store_true",
        help="Parallelize per-iteration COOL DB minting onto 1-CPU espresso HTCondor jobs",
    )
    ap.add_argument(
        "--skip-existing-cool",
        action="store_true",
        help="Skip COOL bundles already built and verified on disk (default: rebuild cleanly)",
    )
    ap.add_argument(
        "--coolmint-poll-interval-s",
        type=int,
        default=15,
        help="Polling interval in seconds for --condor-mint-cool espresso jobs",
    )
    ap.add_argument(
        "--coolmint-max-wait-s",
        type=int,
        default=1800,
        help="Maximum wait time in seconds for --condor-mint-cool espresso jobs per iteration",
    )
    ap.add_argument("--smoke-test", action="store_true", help="Single-shard local 1-core smoke run (zero Condor)")
    ap.add_argument("--smoke-nevents", type=int, default=200, help="Event cap per shard in --smoke-test mode")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    res = run_exp2b_multi_iter(args)
    print(
        json.dumps(
            {
                "status": "dry_run" if args.dry_run else "completed",
                "n_trajectories": len(res["trajectories"]),
                "out_json": str(res.get("out_json", args.out_json)),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
