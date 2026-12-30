#!/usr/bin/env python3
"""
s235_p123_analysis.py — Stage 235 Track 2 Comprehensive Pillars 1, 2 & 3 Analyzer
and Deterministic Gate P1 Decision Engine.

Outputs (under `workbook/stage235_study/analysis/`, atomic JSON with `allow_nan=False`):
  1. `s235_p1_schemes_abcd.json`       : 5-year (`2022–2026`, 0 SR) exact paired-event
                                         single-sample covariance comparison of Schemes
                                         A, B, C, D + C', `8(p) x 5(|ty|)` tomography,
                                         and MC truth `±0.5..±2.0 & -27.0 mm` injection.
  2. `s235_gate_p1_decision.json`      : Deterministic Gate P1 (`P1-0`, `P1-1`,
                                         `P1-2 (i)-(iv)`) decision consumed directly by
                                         Track 3 & Track 4 (`winning_scheme`,
                                         `winning_geomdb_map`, `winning_cool_bundle`,
                                         `apply_yets_sigma_mm`).
  3. `s235_p2_exp2a_cliffs.json`       : 19-point `dz_cool` x `{2.0, 7.0} mm` scan with
                                         exact 48-wafer corner clearances, `side=0 (Pl0,2,4)`
                                         vs `side=1 (Pl1,3,5)` & `x_F < 0 / > 0` hit rates,
                                         silent navigator skip `Delta_nav_skip = geoH_live - tsosH`,
                                         and `d(dqop/dty4)/d(dz_cool)` linearity.
  4. `s235_p2_exp2c_phase_diagram.json`: 2D analytic 4-barrier ACTS v32.0.2 safe phase
                                         diagram + Exp 2A empirical cliffs + Exp 2B
                                         5-iter convergence + Exp 2C `6x6` Fisher/VIF atlas.
  5. `s235_p3_g4_validation.json`      : Exp 3A `FaserVolumeDebuggerTool` overlap matrix
                                         (`G4-1..6`) + Exp 3B `3B-FullDet`, `3B-TargetExit`
                                         (`-20.8%` raw `f_info` vs `< 0.5%` `rho_info`), and
                                         `3B-GenieCC` (`< 0.3%` `Cat-A` acceptance bound).

Hard Invariants (`arch_plan_stage235.md` §§2, 5.2 E-T2):
  - All 8 single-thread CPU env vars pinned to `"1"` BEFORE importing `numpy`/`scipy`.
  - Fail-closed `NoRedQBlindingGuard-v3.2` (`blinding_leaked_data_2526 == 0`,
    `data_2526_sr_rows == 0`); never fabricates missing inputs (`"measured": false`).
  - Exact single-sample error `sigma(dz_opt) = sigma(dqop/dty4) / kappa_FD` (NEVER naive WLS!).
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
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import chi2 as scipy_chi2

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from s234_tracking_tomography_analyzer import (  # noqa: E402
    ALL_PROD_COLLS,
    COLL_CKF_3ST,
    COLL_CKF_4ST_BI,
    COLL_CKF_4ST_BWD,
    COLL_CKF_4ST_FWD,
    COLL_NAMES,
    PL6_GOOD_HIT,
    PL6_STRAINED_HIT,
    ZONE_CORE_FIDUCIAL,
    assert_gate_a2_noredq_s234,
    assert_zero_int_strict,
    clopper_pearson_rate,
    load_s234_root_vault,
    robust_iqr68,
    robust_linear_slope,
    safe_mean_sem,
    sanitize_json,
)
from s234_worker_compact_vault import GUARD_VERSION, SCHEMA_VERSION  # noqa: E402
from s235_compact_merge import write_json_atomic_strict  # noqa: E402
from s235_p12_condor_submit import (  # noqa: E402
    DEFAULT_EOS_VAULT_ROOT,
    DEFAULT_S235_GEOM_ALIGN_DIR,
    EXP2A_DZ_COOL_GRID,
    P1_MC_INJ_GRID,
    YEAR_TO_2DIGIT,
)


# ---------------------------------------------------------------------------
# 1. Exact ACTS v32.0.2 Station-0 Geometry & 4-Barrier Safe Phase Diagram
#    (1:1 with audit_s235_acts_stability.md §§2.1, 2.2, 3.2 Table 3.2!)
# ---------------------------------------------------------------------------

Z_ST0_NOM_MM = -1860.1500
Z_ST0_M27_MM = -1887.1500
LAYER_PITCH_MM = 31.5000
SIDE_HALF_PITCH_MM = 3.9725
DEPTH_HALF_PITCH_MM = 1.9850
SENSOR_HALF_SPACING_MM = 0.4425      # 0.5 * (0.600 + 0.285); side=0: +0.4425, side=1: -0.4425
SENSOR_HALF_THICK_MM = 0.1425        # 0.5 * 0.285
OUTER_WAFER_Z_SIDE0_MM = 6.4000      # 3.9725 + 1.9850 + 0.4425
OUTER_WAFER_Z_SIDE1_MM = 5.5150      # 3.9725 + 1.9850 - 0.4425
H_RAW_MM = 6.5425                    # 6.4000 + 0.1425
OVERSTEP_LIMIT_MM = 0.1000           # EigenStepper::overstepLimit = -0.1000 mm
VOL2_HALF_LEN_MM = 50.0000           # Station_0 TrackingVolume vol=2 z_St0 ± 50.0000 mm

ETA_HALF_PITCH_MM = 62.0000
PHI_HALF_PITCH_MM = 31.8700
PHI_STAGGER_BY_LAYER_MM: tuple[float, float, float] = (0.0, -5.0, +5.0)
SENSOR_HALF_LEN_X_MM = 128.0500 / 2.0  # 64.0250 mm along x_F
SENSOR_HALF_WID_Y_MM = 63.5600 / 2.0   # 31.7800 mm along y_F
STEREO_ANGLE_RAD = 0.0200              # side=0: -20 mrad, side=1: +20 mrad

# Physical Stage 234 Survey IFT Tilt (audit_s235_acts_stability.md §3.2)
SURVEY_TILT_RX_RAD = +4.061e-3
SURVEY_TILT_RY_RAD = -7.756e-3
SURVEY_TILT_RZ_RAD = +2.998e-3

# Pillar 1 Tomography Grids (ideation_stage235.md §1.2)
P1_P_BINS_8: tuple[tuple[float, float, str], ...] = (
    (10.0, 30.0, "10-30"),
    (30.0, 60.0, "30-60"),
    (60.0, 100.0, "60-100"),
    (100.0, 150.0, "100-150"),
    (150.0, 250.0, "150-250"),
    (250.0, 500.0, "250-500"),
    (500.0, 1000.0, "500-1000"),
    (1000.0, 5000.0, "1000-5000"),
)
P1_TY_BINS_5_MRAD: tuple[tuple[float, float, str], ...] = (
    (0.0, 3.0, "0-3"),
    (3.0, 6.0, "3-6"),
    (6.0, 10.0, "6-10"),
    (10.0, 15.0, "10-15"),
    (15.0, 30.0, "15-30"),
)

# GENIE CC nu_mu approximate momentum weights across P1_P_BINS_8 (used when external GENIE weights not passed)
DEFAULT_GENIE_P_BIN_WEIGHTS: tuple[float, ...] = (0.015, 0.045, 0.095, 0.135, 0.205, 0.265, 0.175, 0.065)

# Default calibrated radiator sensitivity kappa_FD [GeV^-1 / (rad * mm)] (audit_s235_yearopt_corr.md §1.1)
DEFAULT_KAPPA_FD_BY_YEAR: dict[int, float] = {
    2022: 1.0508e-3,
    2023: 1.0387e-3,
    2024: 1.1492e-3,
    2025: 1.2895e-3,
    2026: 1.2895e-3,
}

DEFAULT_ANALYSIS_DIR = REPO_DIR / "workbook" / "stage235_study" / "analysis"
DEFAULT_G4_DIR = REPO_DIR / "workbook" / "stage235_study" / "g4"
DEFAULT_G4_SIM_VAULT_DIR = REPO_DIR / "ntuples" / "s235_g4_sim_vault_v1"
DEFAULT_M8_DIR = REPO_DIR / "workbook" / "stage235_study" / "m8"


def _strict_max(vals: Sequence[float]) -> float:
    """NaN-propagating maximum: returns NaN if empty or if ANY element is non-finite."""
    if not vals:
        return float("nan")
    best = -float("inf")
    for v in vals:
        fv = float(v)
        if not math.isfinite(fv):
            return float("nan")
        if fv > best:
            best = fv
    return float(best)


def _safe_median(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size > 0 else float("nan")


def _trimmed_mean(arr: np.ndarray, abs_cap: float = 5.0) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a) & (np.abs(a) < float(abs_cap))]
    return float(np.mean(a)) if a.size > 0 else float("nan")


def _weighted_ols_slope(
    xs: Sequence[float],
    ys: Sequence[float],
    es: Sequence[float],
) -> tuple[float, float]:
    """Direct weighted OLS / exact 2-point finite-difference slope (works for >= 2 points)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    e = np.asarray(es, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, e = x[ok], y[ok], e[ok]
    if x.size < 2 or float(np.ptp(x)) <= 1.0e-12:
        return float("nan"), float("nan")
    if x.size == 2:
        dx = float(x[1] - x[0])
        slp = float((y[1] - y[0]) / dx)
        if np.all(np.isfinite(e) & (e >= 0.0)):
            err = float(math.hypot(float(e[0]), float(e[1])) / abs(dx))
        else:
            err = float("nan")
        return slp, err

    use_w = bool(np.all(np.isfinite(e) & (e > 0.0)))
    w = (1.0 / np.maximum(e, 1.0e-12) ** 2) if use_w else np.ones_like(x)
    sw = float(np.sum(w))
    xm = float(np.sum(w * x) / sw)
    ym = float(np.sum(w * y) / sw)
    dx = x - xm
    sxx = float(np.sum(w * dx * dx))
    if sxx <= 1.0e-18:
        return float("nan"), float("nan")
    slp = float(np.sum(w * dx * (y - ym)) / sxx)
    if use_w:
        err = float(math.sqrt(1.0 / sxx))
    else:
        resid = (y - ym) - slp * dx
        s2 = float(np.sum(resid * resid) / max(1, x.size - 2))
        err = float(math.sqrt(s2 / sxx))
    return slp, err


def _audit_external_json_recursive(obj: Any, label: str) -> None:
    if isinstance(obj, Mapping):
        assert_gate_a2_noredq_s234([str(k) for k in obj.keys()], label=label)
        if "blinding_leaked_data_2526" in obj:
            assert_zero_int_strict(obj["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
        if "data_2526_sr_rows" in obj:
            assert_zero_int_strict(obj["data_2526_sr_rows"], "data_2526_sr_rows", label)
        for v in obj.values():
            _audit_external_json_recursive(v, label)
    elif isinstance(obj, list):
        for elem in obj:
            _audit_external_json_recursive(elem, label)


def _load_audited_external_json(path: Path, *, require_top_blinding: bool = True) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}")
    if require_top_blinding:
        assert_zero_int_strict(doc.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", str(path))
        assert_zero_int_strict(doc.get("data_2526_sr_rows"), "data_2526_sr_rows", str(path))
    _audit_external_json_recursive(doc, str(path))
    return doc


def _rot_zyx(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def build_48wafer_corners_st0(
    *,
    rx_rad: float = 0.0,
    ry_rad: float = 0.0,
    rz_rad: float = 0.0,
    dz_cool_mm: float = 0.0,
    z_st0_mm: float = Z_ST0_M27_MM,
) -> list[dict[str, Any]]:
    """Generate exact 48 active-silicon mid-plane wafer corner coordinates for Station 0.

    Matches `SCT_Frame.cxx:114-141` & `audit_s235_acts_stability.md` §§2.2, 3.2:
      - `frameSide = 0` (`z_rel < 0`): `phi in {1,3} -> eta=-1, z_mod=-5.9575`; `phi in {0,2} -> eta=+1, z_mod=-1.9875`
      - `frameSide = 1` (`z_rel > 0`): `phi in {0,2} -> eta=-1, z_mod=+1.9875`; `phi in {1,3} -> eta=+1, z_mod=+5.9575`
      - `side = 0`: `OS_POS_X = +0.4425 mm` outward (`-6.4000/-2.4300/+2.4300/+6.4000 mm`), stereo `-20 mrad`
      - `side = 1`: `IS_POS_X = -0.4425 mm` inward (`-5.5150/-1.5450/+1.5450/+5.5150 mm`), stereo `+20 mrad`
      - Rotation `R = Rz @ Ry @ Rx` applied per layer around `(0, 0, z_plane)` + longitudinal `dz_cool_mm`.
    """
    R = _rot_zyx(rx_rad, ry_rad, rz_rad)
    local_corners = np.array([
        [-SENSOR_HALF_LEN_X_MM, -SENSOR_HALF_WID_Y_MM],
        [-SENSOR_HALF_LEN_X_MM, +SENSOR_HALF_WID_Y_MM],
        [+SENSOR_HALF_LEN_X_MM, -SENSOR_HALF_WID_Y_MM],
        [+SENSOR_HALF_LEN_X_MM, +SENSOR_HALF_WID_Y_MM],
    ], dtype=np.float64)

    wafers: list[dict[str, Any]] = []
    for layer in range(3):
        z_plane = float(z_st0_mm) + (layer - 1) * LAYER_PITCH_MM
        stagger_y = PHI_STAGGER_BY_LAYER_MM[layer]
        for phi in range(4):
            y_c = (2 * phi - 3) * PHI_HALF_PITCH_MM + stagger_y
            for eta in (-1, +1):
                x_c = float(eta) * ETA_HALF_PITCH_MM
                if phi in (1, 3):
                    frame_side = 0 if eta == -1 else 1
                    z_mod = -5.9575 if frame_side == 0 else +5.9575
                else:
                    frame_side = 0 if eta == +1 else 1
                    z_mod = -1.9875 if frame_side == 0 else +1.9875
                outward_sign = -1.0 if frame_side == 0 else +1.0
                for side in (0, 1):
                    dz_s = outward_sign * (SENSOR_HALF_SPACING_MM if side == 0 else -SENSOR_HALF_SPACING_MM)
                    z_rel_c = z_mod + dz_s
                    st_ang = -STEREO_ANGLE_RAD if side == 0 else +STEREO_ANGLE_RAD
                    cs, sn = math.cos(st_ang), math.sin(st_ang)
                    # Rotate 4 corners in wafer (x, y) by stereo angle, place at (x_c, y_c, z_rel_c)
                    pts_rel = np.empty((4, 3), dtype=np.float64)
                    pts_rel[:, 0] = x_c + local_corners[:, 0] * cs - local_corners[:, 1] * sn
                    pts_rel[:, 1] = y_c + local_corners[:, 0] * sn + local_corners[:, 1] * cs
                    pts_rel[:, 2] = z_rel_c
                    # Apply layer rotation around (0, 0, z_plane) and shift by dz_cool_mm
                    pts_rot = (pts_rel @ R.T)
                    pts_rot[:, 2] += float(dz_cool_mm)
                    pts_abs = pts_rot.copy()
                    pts_abs[:, 2] += z_plane
                    wafers.append({
                        "layer": layer,
                        "phi": phi,
                        "eta": eta,
                        "side": side,
                        "plane6": 2 * layer + side,
                        "z_plane_mm": z_plane,
                        "z_rel_min_mm": float(np.min(pts_rot[:, 2])),
                        "z_rel_max_mm": float(np.max(pts_rot[:, 2])),
                        "z_abs_min_mm": float(np.min(pts_abs[:, 2])),
                        "z_abs_max_mm": float(np.max(pts_abs[:, 2])),
                    })
    return wafers


def compute_48wafer_corner_clearances(
    env_margin_mm: float,
    dz_cool_mm: float,
    *,
    rx_rad: float = SURVEY_TILT_RX_RAD,
    ry_rad: float = SURVEY_TILT_RY_RAD,
    rz_rad: float = SURVEY_TILT_RZ_RAD,
    z_st0_mm: float = Z_ST0_M27_MM,
) -> dict[str, Any]:
    """Compute exact signed 48-wafer corner clearances to all 4 ACTS v32.0.2 barriers.

    Positive clearance = safely inside barrier; negative = barrier crossed!
    """
    H = H_RAW_MM + float(env_margin_mm)
    wafers = build_48wafer_corners_st0(
        rx_rad=rx_rad, ry_rad=ry_rad, rz_rad=rz_rad, dz_cool_mm=dz_cool_mm, z_st0_mm=z_st0_mm
    )
    z_vol_min = float(z_st0_mm) - VOL2_HALF_LEN_MM
    z_vol_max = float(z_st0_mm) + VOL2_HALF_LEN_MM

    # (a) Entry ApproachSurface Overstep Skip (nearLimit = -0.1000 mm):
    #     Fwd hits app=3 at z_plane - H (safe if z_rel_min > -H - 0.1000)
    #     Bwd hits app=1 at z_plane + H (safe if z_rel_max < +H + 0.1000)
    clr_entry_fwd = min(w["z_rel_min_mm"] - (-H - OVERSTEP_LIMIT_MM) for w in wafers)
    clr_entry_bwd = min((H + OVERSTEP_LIMIT_MM) - w["z_rel_max_mm"] for w in wafers)

    # (b1) Exit farLimit = 3.0 * H + 0.0001 mm (safe if z_rel_max < 2H + 0.0001 for Fwd, z_rel_min > -2H - 0.0001 for Bwd)
    clr_far_fwd = min((2.0 * H + 1.0e-4) - w["z_rel_max_mm"] for w in wafers)
    clr_far_bwd = min(w["z_rel_min_mm"] - (-2.0 * H - 1.0e-4) for w in wafers)

    # (b2) Exit Next-Layer Entry Overshoot (skips adjacent layer if wafer overshoots next layer entry by > 0.1000 mm):
    #     Fwd (L0->L1, L1->L2): next app=3 at z_plane + 31.5 - H -> safe if z_rel_max < 31.5 - H + 0.1000
    #     Bwd (L2->L1, L1->L0): next app=1 at z_plane - 31.5 + H -> safe if z_rel_min > -(31.5 - H + 0.1000)
    adj_lim = LAYER_PITCH_MM - H + OVERSTEP_LIMIT_MM
    clr_adj_fwd = min(adj_lim - w["z_rel_max_mm"] for w in wafers if w["layer"] in (0, 1))
    clr_adj_bwd = min(w["z_rel_min_mm"] - (-adj_lim) for w in wafers if w["layer"] in (1, 2))

    # (c) Station_0 vol=2 Boundary (z_st0 ± 50.0000 mm, nearLimit = 0!)
    clr_vol_up = min(w["z_abs_min_mm"] - z_vol_min for w in wafers)
    clr_vol_dn = min(z_vol_max - w["z_abs_max_mm"] for w in wafers)

    min_all = min(
        clr_entry_fwd, clr_entry_bwd, clr_far_fwd, clr_far_bwd,
        clr_adj_fwd, clr_adj_bwd, clr_vol_up, clr_vol_dn,
    )
    return {
        "env_margin_mm": float(env_margin_mm),
        "dz_cool_mm": float(dz_cool_mm),
        "half_thickness_H_mm": float(H),
        "clr_entry_fwd_mm": float(clr_entry_fwd),
        "clr_entry_bwd_mm": float(clr_entry_bwd),
        "clr_far_fwd_mm": float(clr_far_fwd),
        "clr_far_bwd_mm": float(clr_far_bwd),
        "clr_adj_fwd_mm": float(clr_adj_fwd),
        "clr_adj_bwd_mm": float(clr_adj_bwd),
        "clr_vol_up_mm": float(clr_vol_up),
        "clr_vol_dn_mm": float(clr_vol_dn),
        "min_clearance_mm": float(min_all),
        "all_barriers_safe": bool(min_all > 0.0),
    }


def compute_acts_4barrier_safe_bounds(
    env_margin_mm: float,
    *,
    rx_rad: float = SURVEY_TILT_RX_RAD,
    ry_rad: float = SURVEY_TILT_RY_RAD,
    rz_rad: float = SURVEY_TILT_RZ_RAD,
    side: int | None = None,
) -> dict[str, float]:
    """Exact closed-form 4-barrier critical `dz_cool` bounds (matching `audit_s235_acts_stability.md` Table 3.2!).

    Returns signed critical thresholds (`*_neg_mm` for `dz_cool < 0`, `*_pos_mm` for `dz_cool > 0`)
    and overall safe interval `[dz_safe_min_mm, dz_safe_max_mm]` for the given `(env_margin_mm, rx, ry, rz)`.
    """
    H = H_RAW_MM + float(env_margin_mm)
    wafers0 = build_48wafer_corners_st0(rx_rad=rx_rad, ry_rad=ry_rad, rz_rad=rz_rad, dz_cool_mm=0.0, z_st0_mm=0.0)
    if side is not None:
        wafers0 = [w for w in wafers0 if w["side"] == int(side)]

    # Extrema at dz_cool = 0 across all layers & per-layer groups
    z_min_all = min(w["z_rel_min_mm"] for w in wafers0)          # negative (~ -7.656 mm survey, -6.400 zero-tilt)
    z_max_all = max(w["z_rel_max_mm"] for w in wafers0)          # positive (~ +7.914 mm survey, +6.400 zero-tilt)
    z_min_l0 = min(w["z_rel_min_mm"] for w in wafers0 if w["layer"] == 0)
    z_max_l2 = max(w["z_rel_max_mm"] for w in wafers0 if w["layer"] == 2)
    z_max_l01 = max(w["z_rel_max_mm"] for w in wafers0 if w["layer"] in (0, 1))
    z_min_l12 = min(w["z_rel_min_mm"] for w in wafers0 if w["layer"] in (1, 2))

    # (a) Entry ApproachSurface Overstep Skip (nearLimit = -0.1000 mm):
    #     Fwd (dz_cool < 0): z_min_l0_or_all + dz_cool = -H - 0.1000 -> dz_cool_neg = -(H + 0.1000 + z_min)
    #     Bwd (dz_cool > 0): z_max + dz_cool = +H + 0.1000           -> dz_cool_pos = +(H + 0.1000 - z_max)
    #     Note: L0 entry_fwd_neg uses z_min_l0 (-7.6358 -> -1.0067 at env=2, -6.0067 at env=7);
    #     worst-across-all-layers uses z_min_all (-7.6561 on L1) & z_max_all (+7.9144 on L2).
    entry_fwd_l0_neg = -(H + OVERSTEP_LIMIT_MM + z_min_l0)
    entry_fwd_neg = -(H + OVERSTEP_LIMIT_MM + z_min_all)
    entry_bwd_pos = +(H + OVERSTEP_LIMIT_MM - z_max_all)

    # (b1) Exit farLimit = 3H + 0.0001 mm
    far_bwd_neg = -(2.0 * H + 1.0e-4 + z_min_all)
    far_fwd_pos = +(2.0 * H + 1.0e-4 - z_max_all)

    # (b2) Exit Next-Layer Entry Overshoot (L2/L1 -> L1/L0 Bwd; L0/L1 -> L1/L2 Fwd)
    # Note: min over (L1, L2) gives -10.402 mm at env=7.0 survey (L2 alone is -10.442 mm in Table 3.2; delta 0.04 mm).
    adj_lim = LAYER_PITCH_MM - H + OVERSTEP_LIMIT_MM
    adj_bwd_neg = -(adj_lim + z_min_l12)
    adj_fwd_pos = +(adj_lim - z_max_l01)   # e.g., +10.163 mm at env=7.0 survey

    # (c) Station_0 vol=2 Boundary (±50.0000 mm, nearLimit = 0)
    vol_up_neg = -((VOL2_HALF_LEN_MM - LAYER_PITCH_MM) + z_min_l0)  # -(18.5 + (-7.6358)) = -10.8642 mm
    vol_dn_pos = +((VOL2_HALF_LEN_MM - LAYER_PITCH_MM) - z_max_l2)  # +(18.5 - (+7.9144)) = +10.5856 mm

    dz_safe_min = max(entry_fwd_neg, far_bwd_neg, adj_bwd_neg, vol_up_neg)
    dz_safe_max = min(entry_bwd_pos, far_fwd_pos, adj_fwd_pos, vol_dn_pos)

    return {
        "env_margin_mm": float(env_margin_mm),
        "half_thickness_H_mm": float(H),
        "entry_fwd_l0_neg_mm": float(entry_fwd_l0_neg),
        "entry_fwd_neg_mm": float(entry_fwd_neg),
        "entry_bwd_pos_mm": float(entry_bwd_pos),
        "far_bwd_neg_mm": float(far_bwd_neg),
        "far_fwd_pos_mm": float(far_fwd_pos),
        "adj_bwd_neg_mm": float(adj_bwd_neg),
        "adj_fwd_pos_mm": float(adj_fwd_pos),
        "vol_up_neg_mm": float(vol_up_neg),
        "vol_dn_pos_mm": float(vol_dn_pos),
        "dz_safe_min_mm": float(dz_safe_min),
        "dz_safe_max_mm": float(dz_safe_max),
        "safe_span_mm": float(max(0.0, dz_safe_max - dz_safe_min)),
    }


# ---------------------------------------------------------------------------
# 2. Pillar 1 Analysis: Tomography, Single-Sample Covariance, MC Truth & Gate P1
# ---------------------------------------------------------------------------

def _summarize_vault_tracking(tbl: Mapping[str, Any]) -> dict[str, Any]:
    """Compute core tracking & 8(p) x 5(|ty|) tomography metrics on a loaded Schema 23401 vault."""
    trk = tbl["tracks"]
    out: dict[str, Any] = {
        "n_events": int(tbl["blinding_audit"]["n_events_total"]),
        "conservation_pass": bool(tbl["conservation_audit"]["gate_d3_pass"]),
        "collections": {},
    }

    # Reference 3ST lead tracks in Zone 1 for f(4ST|3ST)
    m3_z1 = (trk["coll"] == COLL_CKF_3ST) & (trk["rank"] == 0) & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
    u3_z1 = np.unique(trk["uid64"][m3_z1])
    n3_z1 = int(u3_z1.size)

    for cid in ALL_PROD_COLLS:
        cname = COLL_NAMES[cid]
        mc = (trk["coll"] == cid) & (trk["rank"] == 0) & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
        n_c = int(np.count_nonzero(mc))
        if cid != COLL_CKF_3ST:
            u_c = np.unique(trk["uid64"][mc & (trk["n_hits_st0"] >= 1)])
            n_4st_in_3st = int(np.intersect1d(u_c, u3_z1).size)
        else:
            n_4st_in_3st = n3_z1
        f43, f43_lo, f43_hi = clopper_pearson_rate(n_4st_in_3st, n3_z1)

        n_ift_m, n_ift_e = safe_mean_sem(trk["n_hits_st0"][mc])
        n6 = int(np.count_nonzero(trk["n_hits_st0"][mc] == 6))
        f6, _, _ = clopper_pearson_rate(n6, n_c)

        geo_raw = trk["ift_geo_holes"][mc].astype(np.float64)
        geoH_m, geoH_e = safe_mean_sem(geo_raw)
        # Sentinel-cleaned TSOS holes (values >= 250 are unsigned-char sentinels)
        tsos_raw = trk["tsos_holes_st0"][mc]
        tsos_clean = np.where((tsos_raw >= 0) & (tsos_raw < 250), tsos_raw.astype(np.float64), np.nan)
        tsosH_m, tsosH_e = safe_mean_sem(tsos_clean)
        nav_valid = np.isfinite(geo_raw) & np.isfinite(tsos_clean)
        nav_skip_m, nav_skip_e = safe_mean_sem(geo_raw[nav_valid] - tsos_clean[nav_valid])

        preref_m = mc & (trk["preref_matched"] > 0)
        pre_out_m, pre_out_e = safe_mean_sem(trk["preref_st0_n_outliers"][preref_m])
        road_out_m, road_out_e = safe_mean_sem(trk["ift_unatt_road5mm"][mc])
        dchi2_m, dchi2_e = safe_mean_sem(trk["delta_chi2_43"][mc])
        cndf_m, cndf_e = safe_mean_sem(trk["chi2_ndf"][mc])
        chi2_st = [safe_mean_sem(trk[f"chi2_st{s}"][mc])[0] for s in range(4)]

        # Per-plane Pl0..Pl5 hit efficiency (live-wafer denominator: state in 2..6, hit: state in 2..3)
        pl6 = trk["pl6_state"][mc]
        pl_eff: list[float] = []
        for p in range(6):
            st_p = pl6[:, p] if n_c > 0 else np.empty(0, dtype=np.uint8)
            n_live_p = int(np.count_nonzero((st_p >= 2) & (st_p <= 6)))
            n_hit_p = int(np.count_nonzero((st_p == PL6_GOOD_HIT) | (st_p == PL6_STRAINED_HIT)))
            pl_eff.append(float(n_hit_p) / float(n_live_p) if n_live_p > 0 else float("nan"))

        # Split by side=0 (Pl0,2,4) vs side=1 (Pl1,3,5) and x_F < 0 vs x_F >= 0
        side_quad: dict[str, float] = {}
        mx = trk["ift_mid_x"][mc]
        for q_tag, q_mask in (("all", np.ones(n_c, dtype=bool)), ("x_neg", mx < 0.0), ("x_pos", mx >= 0.0)):
            for s_tag, p_idxs in (("side0", (0, 2, 4)), ("side1", (1, 3, 5))):
                if n_c == 0 or not np.any(q_mask):
                    side_quad[f"{s_tag}_{q_tag}"] = float("nan")
                    continue
                sub = pl6[q_mask][:, p_idxs]
                nl = int(np.count_nonzero((sub >= 2) & (sub <= 6)))
                nh = int(np.count_nonzero((sub == PL6_GOOD_HIT) | (sub == PL6_STRAINED_HIT)))
                side_quad[f"{s_tag}_{q_tag}"] = float(nh) / float(nl) if nl > 0 else float("nan")

        # dqop/dty4 (p >= 100 GeV, n_hits_st0 >= 4)
        mp100 = (
            mc & np.isfinite(trk["p_eff"]) & (trk["p_eff"] >= 100.0)
            & (trk["n_hits_st0"] >= 4)
            & np.isfinite(trk["delta_qop_43"]) & np.isfinite(trk["ty4_ift"])
        )
        dq_slp, dq_err, dq_ic, n_p100 = robust_linear_slope(trk["ty4_ift"][mp100], trk["delta_qop_43"][mp100])

        # Hit residual IQR68 across good hits
        du_all = trk["pl6_du_mm"][mc]
        du_good = du_all[(pl6 == PL6_GOOD_HIT) | (pl6 == PL6_STRAINED_HIT)] if n_c > 0 else np.empty(0)
        du_iqr68_mm = robust_iqr68(du_good)

        out["collections"][cname] = {
            "n_tracks": n_c,
            "n_tracks_p100": int(n_p100),
            "f_4st_given_3st": float(f43),
            "f_4st_given_3st_lo": float(f43_lo),
            "f_4st_given_3st_hi": float(f43_hi),
            "mean_n_ift": float(n_ift_m),
            "mean_n_ift_err": float(n_ift_e),
            "f_n_ift_eq6": float(f6),
            "pl6_hit_eff": pl_eff,
            "side_quad_hit_eff": side_quad,
            "geoH": float(geoH_m),
            "geoH_err": float(geoH_e),
            "tsosH": float(tsosH_m),
            "tsosH_err": float(tsosH_e),
            "delta_nav_skip": float(nav_skip_m),
            "delta_nav_skip_err": float(nav_skip_e),
            "preRefit_out": float(pre_out_m),
            "preRefit_out_err": float(pre_out_e),
            "road_out": float(road_out_m),
            "road_out_err": float(road_out_e),
            "delta_chi2_43": float(dchi2_m),
            "delta_chi2_43_err": float(dchi2_e),
            "chi2_ndf": float(cndf_m),
            "chi2_ndf_err": float(cndf_e),
            "chi2_by_station": chi2_st,
            "du_iqr68_um": float(du_iqr68_mm * 1000.0) if math.isfinite(du_iqr68_mm) else float("nan"),
            "dqop_dty4": float(dq_slp),
            "dqop_dty4_err": float(dq_err),
            "dqop_dty4_intercept": float(dq_ic),
        }

    # 8 (p) x 5 (|ty|) tomography on CKF_4ST_Bi
    mbi = (trk["coll"] == COLL_CKF_4ST_BI) & (trk["rank"] == 0) & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
    p_bi = trk["p_eff"][mbi]
    ty_bi = trk["abs_ty_mrad"][mbi]
    n_ift_bi = trk["n_hits_st0"][mbi]
    dchi2_bi = trk["delta_chi2_43"][mbi]
    geoH_bi = trk["ift_geo_holes"][mbi]
    tomo_8x5: list[list[dict[str, Any]]] = []
    for p_lo, p_hi, p_lbl in P1_P_BINS_8:
        row_cells: list[dict[str, Any]] = []
        mp = np.isfinite(p_bi) & (p_bi >= p_lo) & (p_bi < p_hi)
        for t_lo, t_hi, t_lbl in P1_TY_BINS_5_MRAD:
            mc_cell = mp & np.isfinite(ty_bi) & (ty_bi >= t_lo) & (ty_bi < t_hi)
            nc = int(np.count_nonzero(mc_cell))
            row_cells.append({
                "p_bin": p_lbl, "ty_bin_mrad": t_lbl, "n": nc,
                "mean_n_ift": safe_mean_sem(n_ift_bi[mc_cell])[0] if nc > 0 else float("nan"),
                "delta_chi2_43": safe_mean_sem(dchi2_bi[mc_cell])[0] if nc > 0 else float("nan"),
                "geoH": safe_mean_sem(geoH_bi[mc_cell])[0] if nc > 0 else float("nan"),
            })
        tomo_8x5.append(row_cells)
    out["tomo_8x5_4st_bi"] = tomo_8x5
    return out


def compute_paired_event_diff_stats(
    tbl_a: Mapping[str, Any],
    tbl_b: Mapping[str, Any],
    *,
    coll_id: int = COLL_CKF_4ST_BI,
) -> dict[str, Any]:
    """Exact paired `(run, event_id)` (with `uid64` fallback if `event_id == 0`) difference stats."""
    def _ev_key(trk: Mapping[str, Any], idx: int) -> tuple[int, int]:
        ev_id = int(trk["event_id"][idx])
        if ev_id != 0:
            return (int(trk["run"][idx]), ev_id)
        return (-1, int(trk["uid64"][idx]))

    def _extract_lead(
        tbl: Mapping[str, Any],
    ) -> tuple[
        dict[tuple[int, int], tuple[float, float, float, float, float, float, float]],
        set[tuple[int, int]],
        set[tuple[int, int]],
    ]:
        trk = tbl["tracks"]
        m = (trk["coll"] == coll_id) & (trk["rank"] == 0) & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
        out_m: dict[tuple[int, int], tuple[float, float, float, float, float, float, float]] = {}
        has_4st_hit: set[tuple[int, int]] = set()
        for idx in np.flatnonzero(m):
            key = _ev_key(trk, int(idx))
            n_ift = float(trk["n_hits_st0"][idx])
            if n_ift >= 1.0:
                has_4st_hit.add(key)
            pre_out = (
                float(trk["preref_st0_n_outliers"][idx])
                if int(trk["preref_matched"][idx]) > 0
                else float("nan")
            )
            out_m[key] = (
                float(trk["p_eff"][idx]),
                float(trk["ty4_ift"][idx]),
                float(trk["delta_qop_43"][idx]),
                n_ift,
                float(trk["delta_chi2_43"][idx]),
                float(trk["ift_geo_holes"][idx]),
                pre_out,
            )
        m3 = (trk["coll"] == COLL_CKF_3ST) & (trk["rank"] == 0) & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
        set_3st = {_ev_key(trk, int(idx)) for idx in np.flatnonzero(m3)}
        return out_m, set_3st, has_4st_hit

    ma, set3_a, hit4_a = _extract_lead(tbl_a)
    mb, set3_b, hit4_b = _extract_lead(tbl_b)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    common_3st = sorted(set3_a & set3_b)
    if len(common) < 10:
        return {"n_paired": len(common), "n_paired_3st": len(common_3st), "measured": False}

    arr_a = np.array([ma[k] for k in common], dtype=np.float64)
    arr_b = np.array([mb[k] for k in common], dtype=np.float64)
    p_ok = (arr_a[:, 0] >= 100.0) & (arr_b[:, 0] >= 100.0) & (arr_a[:, 3] >= 4.0) & (arr_b[:, 3] >= 4.0)
    ok_q = p_ok & np.isfinite(arr_a[:, 2]) & np.isfinite(arr_b[:, 2]) & np.isfinite(arr_a[:, 1])

    rho_dqop = float("nan")
    diff_dqop_slp = float("nan")
    diff_dqop_err = float("nan")
    if int(np.count_nonzero(ok_q)) >= 16:
        qa = arr_a[ok_q, 2]
        qb = arr_b[ok_q, 2]
        if float(np.std(qa)) > 1.0e-12 and float(np.std(qb)) > 1.0e-12:
            rho_dqop = float(np.corrcoef(qa, qb)[0, 1])
        diff_dqop_slp, diff_dqop_err, _, _ = robust_linear_slope(arr_a[ok_q, 1], qa - qb)

    dn_m, dn_e = safe_mean_sem(arr_a[:, 3] - arr_b[:, 3])
    dc_m, dc_e = safe_mean_sem(arr_a[:, 4] - arr_b[:, 4])
    dg_m, dg_e = safe_mean_sem(arr_a[:, 5] - arr_b[:, 5])
    pre_ok = np.isfinite(arr_a[:, 6]) & np.isfinite(arr_b[:, 6])
    dpre_m, dpre_e = safe_mean_sem(arr_a[pre_ok, 6] - arr_b[pre_ok, 6])

    if common_3st:
        ind_a = np.fromiter((1.0 if k in hit4_a else 0.0 for k in common_3st), dtype=np.float64, count=len(common_3st))
        ind_b = np.fromiter((1.0 if k in hit4_b else 0.0 for k in common_3st), dtype=np.float64, count=len(common_3st))
        df43_m, df43_e = safe_mean_sem(ind_a - ind_b)
    else:
        df43_m, df43_e = float("nan"), float("nan")

    return {
        "measured": True,
        "n_paired": len(common),
        "n_paired_3st": len(common_3st),
        "n_paired_p100": int(np.count_nonzero(ok_q)),
        "rho_delta_qop_43": rho_dqop,
        "diff_f_4st_given_3st": float(df43_m),
        "diff_f_4st_given_3st_err": float(df43_e),
        "diff_dqop_dty4": float(diff_dqop_slp),
        "diff_dqop_dty4_err": float(diff_dqop_err),
        "diff_mean_n_ift": float(dn_m),
        "diff_mean_n_ift_err": float(dn_e),
        "diff_delta_chi2_43": float(dc_m),
        "diff_delta_chi2_43_err": float(dc_e),
        "diff_geoH": float(dg_m),
        "diff_geoH_err": float(dg_e),
        "diff_preRefit_out": float(dpre_m),
        "diff_preRefit_out_err": float(dpre_e),
    }


def _summarize_mc_truth_point(tbl: Mapping[str, Any]) -> dict[str, Any]:
    """Compute MC truth `IQR68(q/p_reco - q/p_true)`, median/trimmed `<p_reco/p_true - 1>`, and `q_misID` in 8x5 bins."""
    trk = tbl["tracks"]
    m = (
        (trk["coll"] == COLL_CKF_4ST_BI)
        & (trk["rank"] == 0)
        & (trk["ift_zone"] == ZONE_CORE_FIDUCIAL)
        & np.isfinite(trk["truth_p_gev"]) & (trk["truth_p_gev"] > 0.0)
        & (trk["truth_q"] != 0)
        & (trk["charge"] != 0)
        & np.isfinite(trk["s1_qop"]) & np.isfinite(trk["p_eff"]) & (trk["p_eff"] > 0.0)
    )
    p_tr = trk["truth_p_gev"][m]
    q_tr = trk["truth_q"][m].astype(np.float64)
    qop_tr = q_tr / p_tr
    qop_rec = trk["s1_qop"][m]
    p_rec = trk["p_eff"][m]
    q_rec = trk["charge"][m].astype(np.float64)
    ty_mrad = trk["abs_ty_mrad"][m]

    dqop = qop_rec - qop_tr
    rel_p = (p_rec / p_tr) - 1.0
    misid = (q_rec * q_tr) < 0.0

    by_p: dict[str, dict[str, Any]] = {}
    grid_8x5: list[list[dict[str, Any]]] = []
    for p_lo, p_hi, p_lbl in P1_P_BINS_8:
        mp = (p_tr >= p_lo) & (p_tr < p_hi)
        np_cnt = int(np.count_nonzero(mp))
        q_rate, q_lo, q_hi = clopper_pearson_rate(int(np.count_nonzero(misid[mp])), np_cnt)
        by_p[p_lbl] = {
            "n": np_cnt,
            "iqr68_dqop": robust_iqr68(dqop[mp]),
            "median_rel_p_bias": _safe_median(rel_p[mp]),
            "mean_rel_p_bias": _trimmed_mean(rel_p[mp], abs_cap=5.0),
            "q_misid": float(q_rate),
            "q_misid_lo": float(q_lo),
            "q_misid_hi": float(q_hi),
        }
        row_c: list[dict[str, Any]] = []
        for t_lo, t_hi, t_lbl in P1_TY_BINS_5_MRAD:
            mc_cell = mp & np.isfinite(ty_mrad) & (ty_mrad >= t_lo) & (ty_mrad < t_hi)
            nc = int(np.count_nonzero(mc_cell))
            qm_c, _, _ = clopper_pearson_rate(int(np.count_nonzero(misid[mc_cell])), nc)
            row_c.append({
                "p_bin": p_lbl, "ty_bin_mrad": t_lbl, "n": nc,
                "iqr68_dqop": robust_iqr68(dqop[mc_cell]),
                "median_rel_p_bias": _safe_median(rel_p[mc_cell]),
                "mean_rel_p_bias": _trimmed_mean(rel_p[mc_cell], abs_cap=5.0),
                "q_misid": float(qm_c),
            })
        grid_8x5.append(row_c)

    # GENIE-weighted integrated metrics across P1_P_BINS_8 (fail-closed if any p-bin missing)
    w_tot = 0.0
    qmis_genie = 0.0
    all_p_finite = True
    for (_, _, p_lbl), w_g in zip(P1_P_BINS_8, DEFAULT_GENIE_P_BIN_WEIGHTS):
        qm = by_p[p_lbl]["q_misid"]
        if math.isfinite(qm):
            qmis_genie += w_g * qm
            w_tot += w_g
        else:
            all_p_finite = False
    qmis_genie = (qmis_genie / w_tot) if (all_p_finite and w_tot > 0.0) else float("nan")

    # Extreme corner: p > 1000 GeV, |ty| > 15 mrad (row 7, col 4)
    corner_cell = grid_8x5[-1][-1]
    return {
        "n_tracks": int(np.count_nonzero(m)),
        "by_p_bin": by_p,
        "grid_8x5": grid_8x5,
        "genie_weighted_q_misid": float(qmis_genie),
        "extreme_corner_q_misid": float(corner_cell["q_misid"]),
    }


def evaluate_gate_p1(
    *,
    chi2_A_5yr: float,
    chi2_B_5yr: float,
    per_year_b_stats: Mapping[str, Mapping[str, float]],
    c_vs_d_max_diffs: Mapping[str, float],
    b_vs_d_max_diffs: Mapping[str, float],
    mc_worst_yr_metrics: Mapping[str, float],
    yets_xsec_quad_impact_rel: float = float("nan"),
    yets_xsec_quad_impact_measured: bool | None = None,
    chi2_C_5yr: float | None = None,
    chi2_D_5yr: float | None = None,
    mc_m27_cured: bool | None = None,
    require_mc_m27_measured: bool = False,
    geom_align_dir: Path = DEFAULT_S235_GEOM_ALIGN_DIR,
) -> dict[str, Any]:
    """Deterministic Gate P1 Evaluator (`ideation_stage235.md` §1.3: `P1-0`, `P1-1`, `P1-2 (i)-(iv)`).

    Fail-closed on `P1-0` and on any unmeasured sub-gate blocking Scheme B or C-vs-D selection:
    returns `"winning_scheme": "PENDING"` (if unmeasured) or `"FAILED_P1_0"`, empty
    `winning_geomdb_map`/`winning_cool_bundle`, `apply_yets_sigma_mm=0.0`, `gate_p1_passed=False`.
    """
    ndof = 5
    p_chi2_B = float(scipy_chi2.sf(chi2_B_5yr, ndof)) if math.isfinite(chi2_B_5yr) else float("nan")

    # Gate P1-0: Baseline Cure Proof (min(chi2_B, C, D) < 12.0 vs chi2_A > 1500.0 + MC -27 mm cure)
    bcd_cands = [
        float(v) for v in (chi2_B_5yr, chi2_C_5yr, chi2_D_5yr)
        if v is not None and math.isfinite(float(v))
    ]
    chi2_best_bcd = min(bcd_cands) if bcd_cands else float("nan")
    mc_m27_missing = bool(require_mc_m27_measured and (mc_m27_cured is None))
    mc_m27_ok = (not mc_m27_missing) and (True if mc_m27_cured is None else bool(mc_m27_cured))
    is_unmeasured = (not math.isfinite(chi2_A_5yr)) or (not math.isfinite(chi2_best_bcd)) or mc_m27_missing
    p1_0_pass = bool(
        math.isfinite(chi2_A_5yr) and (chi2_A_5yr > 1500.0)
        and math.isfinite(chi2_best_bcd) and (chi2_best_bcd < 12.0)
        and mc_m27_ok
    )

    # Gate P1-1: ACTS Frozen-Layer Equivalence (Scheme C vs Scheme D)
    cd_f43 = abs(float(c_vs_d_max_diffs.get("max_abs_df_4st_3st", float("nan"))))
    cd_nift = abs(float(c_vs_d_max_diffs.get("max_abs_d_mean_n_ift", float("nan"))))
    cd_dqop = abs(float(c_vs_d_max_diffs.get("max_abs_d_dqop_dty4", float("nan"))))
    cd_dchi2 = abs(float(c_vs_d_max_diffs.get("max_abs_d_delta_chi2_43", float("nan"))))
    p1_1_pass = bool(
        math.isfinite(cd_f43) and (cd_f43 < 5.0e-4)
        and math.isfinite(cd_nift) and (cd_nift < 2.0e-3)
        and math.isfinite(cd_dqop) and (cd_dqop < 0.05e-3)
        and math.isfinite(cd_dchi2) and (cd_dchi2 < 0.01)
    )

    # Gate P1-2 (i): 5-Year Statistical Consistency with constant -27.000 mm (MUST have all 5 years!)
    pulls: list[float] = []
    dz_cools: dict[str, tuple[float, float]] = {}
    for yr_k, yst in per_year_b_stats.items():
        dz_c = float(yst.get("dz_cool_mm", float("nan")))
        sig_z = float(yst.get("sigma_dz_mm", float("nan")))
        if math.isfinite(dz_c) and math.isfinite(sig_z) and sig_z > 0.0:
            pulls.append(abs(dz_c / sig_z))
            dz_cools[str(yr_k)] = (dz_c, sig_z)
    max_abs_pull = _strict_max(pulls) if len(pulls) == ndof else float("nan")
    max_abs_dz_cool = _strict_max([abs(v[0]) for v in dz_cools.values()]) if len(dz_cools) == ndof else float("nan")
    p1_2_i_pass = bool(
        (len(pulls) == ndof)
        and math.isfinite(p_chi2_B) and (p_chi2_B >= 0.05)
        and math.isfinite(max_abs_pull) and (max_abs_pull < 2.5)
    )

    # Gate P1-2 (ii): MC Truth Resolution & Charge-Sign Tolerance at worst year residual
    mc_max_diqr = abs(float(mc_worst_yr_metrics.get("max_p_bin_rel_diqr68", float("nan"))))
    mc_genie_diqr = abs(float(mc_worst_yr_metrics.get("genie_weighted_rel_diqr68", float("nan"))))
    mc_genie_dqm = abs(float(mc_worst_yr_metrics.get("genie_weighted_abs_dq_misid", float("nan"))))
    mc_corner_dqm = abs(float(mc_worst_yr_metrics.get("extreme_corner_abs_dq_misid", float("nan"))))
    p1_2_ii_pass = bool(
        math.isfinite(mc_max_diqr) and (mc_max_diqr < 0.015)
        and math.isfinite(mc_genie_diqr) and (mc_genie_diqr < 0.005)
        and math.isfinite(mc_genie_dqm) and (mc_genie_dqm < 0.001)
        and math.isfinite(mc_corner_dqm) and (mc_corner_dqm < 0.005)
    )

    # Gate P1-2 (iii): Data Tracking Parity (Scheme B vs Scheme D)
    bd_f43 = abs(float(b_vs_d_max_diffs.get("max_abs_df_4st_3st", float("nan"))))
    bd_dchi2 = abs(float(b_vs_d_max_diffs.get("max_abs_d_delta_chi2_43", float("nan"))))
    bd_geoh = abs(float(b_vs_d_max_diffs.get("max_abs_d_geoH", float("nan"))))
    bd_preout = abs(float(b_vs_d_max_diffs.get("max_abs_d_preRefit_out", float("nan"))))
    p1_2_iii_pass = bool(
        math.isfinite(bd_f43) and (bd_f43 < 0.001)
        and math.isfinite(bd_dchi2) and (bd_dchi2 < 0.02)
        and math.isfinite(bd_geoh) and (bd_geoh < 0.002)
        and math.isfinite(bd_preout) and (bd_preout < 0.001)
    )

    # Gate P1-2 (iv): Cross-Section Quadrature Impact of sigma_YETS = 0.75 mm < 0.15%
    yets_meas = (
        bool(yets_xsec_quad_impact_measured)
        if yets_xsec_quad_impact_measured is not None
        else math.isfinite(yets_xsec_quad_impact_rel)
    )
    p1_2_iv_pass = bool(
        yets_meas and math.isfinite(yets_xsec_quad_impact_rel) and (abs(yets_xsec_quad_impact_rel) < 0.0015)
    )

    p1_2_all_pass = p1_2_i_pass and p1_2_ii_pass and p1_2_iii_pass and p1_2_iv_pass

    # Empirical-Bayes James-Stein shrunk dz_cool(y) for Scheme C fallback
    dz_vals = np.array([v[0] for v in dz_cools.values()], dtype=np.float64)
    v_hat = float(np.mean(dz_vals ** 2)) if dz_vals.size > 0 else 0.0
    dz_cool_eb: dict[str, float] = {}
    for yr_k, (dz_c, sig_z) in sorted(dz_cools.items()):
        w_eb = max(0.0, 1.0 - (sig_z * sig_z) / max(v_hat, 1.0e-12)) if v_hat > 0.0 else 0.0
        dz_cool_eb[yr_k] = float(w_eb * dz_c)

    p1_1_meas = all(math.isfinite(x) for x in (cd_f43, cd_nift, cd_dqop, cd_dchi2))
    p1_2_i_meas = (len(pulls) == ndof) and math.isfinite(p_chi2_B)
    p1_2_ii_meas = all(math.isfinite(x) for x in (mc_max_diqr, mc_genie_diqr, mc_genie_dqm, mc_corner_dqm))
    p1_2_iii_meas = all(math.isfinite(x) for x in (bd_f43, bd_dchi2, bd_geoh, bd_preout))
    p1_2_iv_meas = bool(yets_meas and math.isfinite(yets_xsec_quad_impact_rel))
    p1_2_known_fail = (
        (p1_2_i_meas and (not p1_2_i_pass))
        or (p1_2_ii_meas and (not p1_2_ii_pass))
        or (p1_2_iii_meas and (not p1_2_iii_pass))
        or (p1_2_iv_meas and (not p1_2_iv_pass))
    )
    unmeasured_p1_2 = [
        lbl
        for lbl, is_m in (
            ("P1-2(i)", p1_2_i_meas),
            ("P1-2(ii)", p1_2_ii_meas),
            ("P1-2(iii)", p1_2_iii_meas),
            ("P1-2(iv)", p1_2_iv_meas),
        )
        if not is_m
    ]

    winning_geomdb_map: dict[str, str]
    winning_cool_bundle: str | dict[str, str]
    if not p1_0_pass:
        winning_scheme = "PENDING" if is_unmeasured else "FAILED_P1_0"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {}
        winning_cool_bundle = ""
        gate_p1_passed = False
        reason = (
            "Gate P1-0 inputs not yet measured; decision is PENDING (fail-closed, no production DB paths emitted)."
            if is_unmeasured
            else "Gate P1-0 baseline cure proof FAILED; refusing to emit live production DB paths."
        )
    elif p1_2_all_pass:
        winning_scheme = "B"
        apply_yets_sigma_mm = 0.75
        winning_geomdb_map = {
            str(y): str(geom_align_dir / "geomdb" / "geomDB_dz_m2700.sqlite")
            for y in (2022, 2023, 2024, 2025, 2026)
        }
        winning_cool_bundle = str(geom_align_dir / "cool" / "s235_rigid5_schemeB_geom27_cool0")
        gate_p1_passed = True
        reason = "All four Gate P1-2 criteria (i)-(iv) passed; unified Scheme B selected with sigma_YETS=0.75 mm."
    elif not p1_2_known_fail:
        winning_scheme = "PENDING"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {}
        winning_cool_bundle = ""
        gate_p1_passed = False
        reason = (
            f"Unmeasured Gate P1-2 sub-gate(s) {unmeasured_p1_2} block Scheme B while no measured "
            f"sub-gate failed; decision is PENDING (fail-closed, no production DB paths emitted)."
        )
    elif not p1_2_i_meas:
        winning_scheme = "PENDING"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {}
        winning_cool_bundle = ""
        gate_p1_passed = False
        reason = (
            "Gate P1-2 failed but P1-2(i) is unmeasured (cannot evaluate max|dz_cool| for C vs D); "
            "decision is PENDING (fail-closed)."
        )
    elif (max_abs_dz_cool <= 2.0) and (not p1_1_meas):
        winning_scheme = "PENDING"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {}
        winning_cool_bundle = ""
        gate_p1_passed = False
        reason = (
            "Gate P1-2 failed with max|dz_cool| <= 2.0 mm, but Gate P1-1 (C vs D) is unmeasured; "
            "decision is PENDING (fail-closed)."
        )
    elif (max_abs_dz_cool > 2.0) or (not p1_1_pass):
        winning_scheme = "D"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {
            str(y): str(geom_align_dir / "geomdb" / f"geomDB_dz_opt{YEAR_TO_2DIGIT[y]}.sqlite")
            for y in (2022, 2023, 2024, 2025, 2026)
        }
        winning_cool_bundle = {
            str(y): str(geom_align_dir / "cool" / f"s235_rigid5_schemeD_geoyr_cool0_{YEAR_TO_2DIGIT[y]}")
            for y in (2022, 2023, 2024, 2025, 2026)
        }
        gate_p1_passed = True
        reason = (
            "Gate P1-2 failed and (max|dz_cool| > 2.0 mm or Gate P1-1 failed); "
            "pure per-year GeoModel Scheme D selected."
        )
    else:
        winning_scheme = "C"
        apply_yets_sigma_mm = 0.0
        winning_geomdb_map = {
            str(y): str(geom_align_dir / "geomdb" / "geomDB_dz_m2700.sqlite")
            for y in (2022, 2023, 2024, 2025, 2026)
        }
        winning_cool_bundle = str(geom_align_dir / "cool" / "s235_rigid5_schemeC_geom27_coolyr")
        gate_p1_passed = True
        reason = (
            "Gate P1-2 failed while Gate P1-1 passed and max|dz_cool| <= 2.0 mm; "
            "hybrid Scheme C with Empirical-Bayes shrunk dz_cool(y) selected."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "gate_p1_passed": gate_p1_passed,
        "winning_scheme": winning_scheme,
        "winning_geomdb_map": winning_geomdb_map,
        "winning_cool_bundle": winning_cool_bundle,
        "apply_yets_sigma_mm": float(apply_yets_sigma_mm),
        "dz_cool_eb_mm": dz_cool_eb,
        "reason": reason,
        "gates": {
            "P1_0_baseline_cure": {
                "pass": p1_0_pass,
                "chi2_A_5yr": float(chi2_A_5yr),
                "chi2_B_5yr": float(chi2_B_5yr),
                "chi2_C_5yr": float(chi2_C_5yr) if chi2_C_5yr is not None else float("nan"),
                "chi2_D_5yr": float(chi2_D_5yr) if chi2_D_5yr is not None else float("nan"),
                "chi2_best_bcd_5yr": float(chi2_best_bcd),
                "mc_m27_cured": mc_m27_cured,
            },
            "P1_1_acts_c_vs_d": {
                "pass": p1_1_pass,
                "max_abs_df_4st_3st": float(cd_f43),
                "max_abs_d_mean_n_ift": float(cd_nift),
                "max_abs_d_dqop_dty4": float(cd_dqop),
                "max_abs_d_delta_chi2_43": float(cd_dchi2),
            },
            "P1_2_i_5yr_const_m27": {
                "pass": p1_2_i_pass,
                "n_years_valid": len(pulls),
                "chi2_B_5yr": float(chi2_B_5yr),
                "ndof": ndof,
                "p_value": float(p_chi2_B),
                "max_abs_pull_sigma": float(max_abs_pull),
                "max_abs_dz_cool_mm": float(max_abs_dz_cool),
            },
            "P1_2_ii_mc_truth_tol": {
                "pass": p1_2_ii_pass,
                "max_p_bin_rel_diqr68": float(mc_max_diqr),
                "genie_weighted_rel_diqr68": float(mc_genie_diqr),
                "genie_weighted_abs_dq_misid": float(mc_genie_dqm),
                "extreme_corner_abs_dq_misid": float(mc_corner_dqm),
            },
            "P1_2_iii_data_parity_b_vs_d": {
                "pass": p1_2_iii_pass,
                "max_abs_df_4st_3st": float(bd_f43),
                "max_abs_d_delta_chi2_43": float(bd_dchi2),
                "max_abs_d_geoH": float(bd_geoh),
                "max_abs_d_preRefit_out": float(bd_preout),
            },
            "P1_2_iv_yets_xsec_quad": {
                "pass": p1_2_iv_pass,
                "measured": yets_meas,
                "yets_xsec_quad_impact_rel": float(yets_xsec_quad_impact_rel),
            },
        },
    }


def analyze_pillar1(
    vault_dir: Path,
    geom_align_dir: Path,
    out_dir: Path,
    *,
    yets_xsec_quad_impact_rel: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Pillar 1 5-Year Scheme A/B/C/D + C' & MC Truth analysis + Gate P1 evaluation."""
    year_tags = [
        (2022, "008294"),
        (2023, "011705"),
        (2024, "016661"),
        (2025, "raw25_cr"),
        (2026, "data26_cr"),
    ]
    schemes_meta = [
        ("A", "S235_SCHEME_A"),
        ("B", "S235_SCHEME_B"),
        ("C", "S235_SCHEME_C"),
        ("D", "S235_SCHEME_D"),
    ]

    per_year: dict[str, Any] = {}
    per_year_b_stats: dict[str, dict[str, float]] = {}
    cd_diffs_all: dict[str, list[float]] = {
        "max_abs_df_4st_3st": [], "max_abs_d_mean_n_ift": [],
        "max_abs_d_dqop_dty4": [], "max_abs_d_delta_chi2_43": [],
    }
    bd_diffs_all: dict[str, list[float]] = {
        "max_abs_df_4st_3st": [], "max_abs_d_delta_chi2_43": [],
        "max_abs_d_geoH": [], "max_abs_d_preRefit_out": [],
    }
    chi2_A = 0.0
    chi2_B = 0.0
    chi2_C = 0.0
    chi2_D = 0.0
    n_years_A = 0
    n_years_B = 0
    n_years_C = 0
    n_years_D = 0
    n_years_CD = 0
    n_years_BD = 0

    for yr, tag in year_tags:
        yr_entry: dict[str, Any] = {"year": yr, "sample_tag": tag, "schemes": {}, "paired": {}}
        loaded_tbls: dict[str, Any] = {}
        for skey, sname in schemes_meta:
            vp = vault_dir / f"p1_{sname}_{tag}.root"
            if vp.is_file():
                tbl = load_s234_root_vault(vp)
                loaded_tbls[skey] = tbl
                yr_entry["schemes"][skey] = {"measured": True, "path": str(vp), **_summarize_vault_tracking(tbl)}
            else:
                yr_entry["schemes"][skey] = {"measured": False, "path": str(vp)}

        # Optional Scheme C' on 2024 (016661)
        if yr == 2024:
            vp_cp = vault_dir / "p1_S235_SCHEME_CP_016661.root"
            if vp_cp.is_file():
                tbl_cp = load_s234_root_vault(vp_cp)
                loaded_tbls["CP"] = tbl_cp
                yr_entry["schemes"]["CP"] = {"measured": True, "path": str(vp_cp), **_summarize_vault_tracking(tbl_cp)}
            else:
                yr_entry["schemes"]["CP"] = {"measured": False, "path": str(vp_cp)}

        # Exact paired comparisons (A vs B, C vs D, B vs D, B vs CP)
        for pair_lbl, sa, sb in (("A_vs_B", "A", "B"), ("C_vs_D", "C", "D"), ("B_vs_D", "B", "D"), ("B_vs_CP", "B", "CP")):
            if sa in loaded_tbls and sb in loaded_tbls:
                yr_entry["paired"][pair_lbl] = compute_paired_event_diff_stats(loaded_tbls[sa], loaded_tbls[sb])

        # Exact single-sample sigma(dz_opt) = sigma(dqop/dty4 at B) / kappa_FD
        # Sign convention (audit_s235_yearopt_corr.md §1.2): d(dqop/dty4)/d(z_applied) = +kappa_FD > 0,
        # so at B (z = -27.000 mm): dz_cool_opt = -dqop_dty4_B / kappa_FD and dz_opt = -27.000 + dz_cool_opt.
        kappa_fd = float(DEFAULT_KAPPA_FD_BY_YEAR[yr])
        if "A" in loaded_tbls and "B" in loaded_tbls and yr_entry["paired"].get("A_vs_B", {}).get("measured"):
            dq_diff = yr_entry["paired"]["A_vs_B"]["diff_dqop_dty4"]
            if math.isfinite(dq_diff) and dq_diff > 1.0e-5:
                kappa_fd = float(dq_diff / 27.000)

        if "B" in loaded_tbls:
            b_bi = yr_entry["schemes"]["B"]["collections"]["CKF_4ST_Bi"]
            dq_b = float(b_bi["dqop_dty4"])
            dq_b_err = float(b_bi["dqop_dty4_err"])
            dz_cool_est = float(-dq_b / kappa_fd) if (math.isfinite(dq_b) and kappa_fd > 0.0) else float("nan")
            sig_dz_est = float(dq_b_err / kappa_fd) if (math.isfinite(dq_b_err) and kappa_fd > 0.0) else float("nan")
            dz_opt_est = (-27.000 + dz_cool_est) if math.isfinite(dz_cool_est) else float("nan")
            yr_entry["single_sample_dz_opt"] = {
                "kappa_fd": kappa_fd,
                "dqop_dty4_B": dq_b,
                "dqop_dty4_B_err": dq_b_err,
                "dz_cool_mm": dz_cool_est,
                "dz_opt_mm": dz_opt_est,
                "sigma_dz_mm": sig_dz_est,
                "pull_vs_m27": (dz_cool_est / sig_dz_est) if (math.isfinite(dz_cool_est) and sig_dz_est > 0.0) else float("nan"),
            }
            per_year_b_stats[str(yr)] = {"dz_cool_mm": dz_cool_est, "sigma_dz_mm": sig_dz_est}
            if math.isfinite(dz_cool_est) and math.isfinite(sig_dz_est) and sig_dz_est > 0.0:
                chi2_B += (dz_cool_est / sig_dz_est) ** 2
                n_years_B += 1
        if "A" in loaded_tbls:
            a_bi = yr_entry["schemes"]["A"]["collections"]["CKF_4ST_Bi"]
            dq_a, dq_ae = float(a_bi["dqop_dty4"]), float(a_bi["dqop_dty4_err"])
            if math.isfinite(dq_a) and math.isfinite(dq_ae) and dq_ae > 0.0:
                chi2_A += (dq_a / dq_ae) ** 2
                n_years_A += 1
        if "C" in loaded_tbls:
            c_bi = yr_entry["schemes"]["C"]["collections"]["CKF_4ST_Bi"]
            dq_c, dq_ce = float(c_bi["dqop_dty4"]), float(c_bi["dqop_dty4_err"])
            if math.isfinite(dq_c) and math.isfinite(dq_ce) and dq_ce > 0.0:
                chi2_C += (dq_c / dq_ce) ** 2
                n_years_C += 1
        if "D" in loaded_tbls:
            d_bi = yr_entry["schemes"]["D"]["collections"]["CKF_4ST_Bi"]
            dq_d, dq_de = float(d_bi["dqop_dty4"]), float(d_bi["dqop_dty4_err"])
            if math.isfinite(dq_d) and math.isfinite(dq_de) and dq_de > 0.0:
                chi2_D += (dq_d / dq_de) ** 2
                n_years_D += 1

        p_cd = yr_entry["paired"].get("C_vs_D", {})
        if p_cd.get("measured"):
            n_years_CD += 1
            cd_diffs_all["max_abs_df_4st_3st"].append(abs(float(p_cd["diff_f_4st_given_3st"])))
            cd_diffs_all["max_abs_d_mean_n_ift"].append(abs(float(p_cd["diff_mean_n_ift"])))
            cd_diffs_all["max_abs_d_dqop_dty4"].append(abs(float(p_cd["diff_dqop_dty4"])))
            cd_diffs_all["max_abs_d_delta_chi2_43"].append(abs(float(p_cd["diff_delta_chi2_43"])))

        p_bd = yr_entry["paired"].get("B_vs_D", {})
        if p_bd.get("measured"):
            n_years_BD += 1
            bd_diffs_all["max_abs_df_4st_3st"].append(abs(float(p_bd["diff_f_4st_given_3st"])))
            bd_diffs_all["max_abs_d_delta_chi2_43"].append(abs(float(p_bd["diff_delta_chi2_43"])))
            bd_diffs_all["max_abs_d_geoH"].append(abs(float(p_bd["diff_geoH"])))
            bd_diffs_all["max_abs_d_preRefit_out"].append(abs(float(p_bd["diff_preRefit_out"])))

        per_year[str(yr)] = yr_entry

    # MC Truth Year-Residual Injection (10 points)
    mc_points: dict[str, Any] = {}
    for _, cfg_name, dz_tag, dz_val in P1_MC_INJ_GRID:
        vp = vault_dir / f"p1_mc_lowp_{cfg_name}.root"
        if vp.is_file():
            tbl = load_s234_root_vault(vp)
            mc_points[dz_tag] = {
                "measured": True, "dz_inj_mm": float(dz_val), "path": str(vp),
                "tracking": _summarize_vault_tracking(tbl),
                "mc_truth": _summarize_mc_truth_point(tbl),
            }
        else:
            mc_points[dz_tag] = {"measured": False, "dz_inj_mm": float(dz_val), "path": str(vp)}

    # MC -27 mm blowup cure check for Gate P1-0
    mc_m27_cured: bool | None = None
    if mc_points.get("0000", {}).get("measured") and mc_points.get("m2700", {}).get("measured"):
        dq_0 = abs(float(mc_points["0000"]["tracking"]["collections"]["CKF_4ST_Bi"]["dqop_dty4"]))
        dq_m27 = abs(float(mc_points["m2700"]["tracking"]["collections"]["CKF_4ST_Bi"]["dqop_dty4"]))
        mc_m27_cured = bool(
            math.isfinite(dq_0) and math.isfinite(dq_m27)
            and (dq_m27 > 5.0e-3) and (dq_0 < 0.25 * dq_m27)
        )

    # Dynamic MC truth bracket tags covering max(1.0, max_y |dz_cool(y)|) (require all 8 p-bins finite!)
    meas_dz_cools = [
        abs(float(v["dz_cool_mm"])) for v in per_year_b_stats.values()
        if math.isfinite(float(v.get("dz_cool_mm", float("nan"))))
    ]
    max_dz_cool_obs = max(meas_dz_cools) if len(meas_dz_cools) == 5 else 1.0
    dz_bracket_target = max(1.0, max_dz_cool_obs)
    if dz_bracket_target <= 1.0 + 1.0e-9:
        bracket_tags = ("m0100", "p0100")
        bracket_mm = 1.0
    elif dz_bracket_target <= 1.5 + 1.0e-9:
        bracket_tags = ("m0150", "p0150")
        bracket_mm = 1.5
    else:
        bracket_tags = ("m0200", "p0200")
        bracket_mm = 2.0

    mc_worst_yr_metrics: dict[str, Any] = {
        "bracket_mm": float(bracket_mm),
        "bracket_tags": list(bracket_tags),
        "dz_bracket_exceeds_2mm": bool(dz_bracket_target > 2.0 + 1.0e-9),
    }
    if mc_points.get("0000", {}).get("measured") and all(mc_points.get(t, {}).get("measured") for t in bracket_tags):
        ref_mc = mc_points["0000"]["mc_truth"]
        max_diqr_list, genie_diqr_list, genie_dqm_list, corner_dqm_list = [], [], [], []
        for t in bracket_tags:
            cur = mc_points[t]["mc_truth"]
            p_rels, w_rel_sum, w_tot = [], 0.0, 0.0
            all_8_ok = True
            for (_, _, plbl), wg in zip(P1_P_BINS_8, DEFAULT_GENIE_P_BIN_WEIGHTS):
                r0 = float(ref_mc["by_p_bin"][plbl]["iqr68_dqop"])
                r1 = float(cur["by_p_bin"][plbl]["iqr68_dqop"])
                if math.isfinite(r0) and r0 > 0.0 and math.isfinite(r1):
                    rel = abs((r1 - r0) / r0)
                    p_rels.append(rel)
                    w_rel_sum += wg * rel
                    w_tot += wg
                else:
                    all_8_ok = False
                    p_rels.append(float("nan"))
            max_diqr_list.append(_strict_max(p_rels) if all_8_ok else float("nan"))
            genie_diqr_list.append((w_rel_sum / w_tot) if (all_8_ok and w_tot > 0.0) else float("nan"))
            genie_dqm_list.append(abs(float(cur["genie_weighted_q_misid"]) - float(ref_mc["genie_weighted_q_misid"])))
            corner_dqm_list.append(abs(float(cur["extreme_corner_q_misid"]) - float(ref_mc["extreme_corner_q_misid"])))
        mc_worst_yr_metrics.update({
            "max_p_bin_rel_diqr68": _strict_max(max_diqr_list),
            "genie_weighted_rel_diqr68": _strict_max(genie_diqr_list),
            "genie_weighted_abs_dq_misid": _strict_max(genie_dqm_list),
            "extreme_corner_abs_dq_misid": _strict_max(corner_dqm_list),
        })

    # Resolve YETS xsec quadrature impact (CLI override -> audited s235_rigid5_align_params.json -> unmeasured NaN)
    yets_val = float("nan")
    yets_measured = False
    if yets_xsec_quad_impact_rel is not None and math.isfinite(float(yets_xsec_quad_impact_rel)):
        yets_val = float(yets_xsec_quad_impact_rel)
        yets_measured = True
    else:
        ap_p = geom_align_dir / "s235_rigid5_align_params.json"
        if ap_p.is_file():
            ap_doc = _load_audited_external_json(ap_p, require_top_blinding=True)
            cand_yets = ap_doc.get("yets_xsec_quad_impact_rel")
            if cand_yets is not None and not isinstance(cand_yets, bool) and math.isfinite(float(cand_yets)):
                yets_val = float(cand_yets)
                yets_measured = True

    cd_max = {k: (_strict_max(v) if n_years_CD == 5 else float("nan")) for k, v in cd_diffs_all.items()}
    bd_max = {k: (_strict_max(v) if n_years_BD == 5 else float("nan")) for k, v in bd_diffs_all.items()}

    gate_p1 = evaluate_gate_p1(
        chi2_A_5yr=(chi2_A if n_years_A == 5 else float("nan")),
        chi2_B_5yr=(chi2_B if n_years_B == 5 else float("nan")),
        chi2_C_5yr=(chi2_C if n_years_C == 5 else None),
        chi2_D_5yr=(chi2_D if n_years_D == 5 else None),
        mc_m27_cured=mc_m27_cured,
        require_mc_m27_measured=True,
        per_year_b_stats=per_year_b_stats,
        c_vs_d_max_diffs=cd_max,
        b_vs_d_max_diffs=bd_max,
        mc_worst_yr_metrics=mc_worst_yr_metrics,
        yets_xsec_quad_impact_rel=yets_val,
        yets_xsec_quad_impact_measured=yets_measured,
        geom_align_dir=geom_align_dir,
    )
    all_5yr_complete = bool(
        (n_years_A == 5) and (n_years_B == 5) and (n_years_C == 5) and (n_years_D == 5)
        and (n_years_CD == 5) and (n_years_BD == 5)
    )
    gate_p1["all_5yr_measured"] = all_5yr_complete
    gate_p1["n_years_by_scheme"] = {
        "A": n_years_A, "B": n_years_B, "C": n_years_C, "D": n_years_D,
        "CD_paired": n_years_CD, "BD_paired": n_years_BD,
    }

    p1_doc = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_years_measured": n_years_B,
        "n_years_by_scheme": gate_p1["n_years_by_scheme"],
        "chi2_A_5yr": chi2_A if n_years_A == 5 else float("nan"),
        "chi2_B_5yr": chi2_B if n_years_B == 5 else float("nan"),
        "chi2_C_5yr": chi2_C if n_years_C == 5 else float("nan"),
        "chi2_D_5yr": chi2_D if n_years_D == 5 else float("nan"),
        "per_year": per_year,
        "mc_truth_injection": mc_points,
        "mc_worst_yr_metrics": mc_worst_yr_metrics,
        "c_vs_d_max_diffs": cd_max,
        "b_vs_d_max_diffs": bd_max,
    }
    write_json_atomic_strict(out_dir / "s235_p1_schemes_abcd.json", p1_doc)
    write_json_atomic_strict(out_dir / "s235_gate_p1_decision.json", gate_p1)
    return p1_doc, gate_p1


# ---------------------------------------------------------------------------
# 3. Pillar 2 Analysis: Exp 2A Cliffs, Exp 2B/2C Merge & 2D Safe Phase Diagram
# ---------------------------------------------------------------------------

def analyze_pillar2(
    vault_dir: Path,
    geom_align_dir: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analyze Exp 2A dual-envelope `dz_cool` scan and build the 2D analytic + empirical phase diagram."""
    exp2a_data: dict[str, Any] = {}
    for sample in ("016661", "raw25_cr", "mc_lowp"):
        z_st0 = Z_ST0_NOM_MM if sample == "mc_lowp" else Z_ST0_M27_MM
        exp2a_data[sample] = {}
        for env_mm, env_tag in ((2.0, "e20"), (7.0, "e70")):
            bnds = compute_acts_4barrier_safe_bounds(env_mm)
            safe_lo = max(-2.0, float(bnds["dz_safe_min_mm"]))
            safe_hi = min(+2.0, float(bnds["dz_safe_max_mm"]))
            pts: list[dict[str, Any]] = []
            xs_lin, ys_lin, es_lin = [], [], []
            xs_safe, ys_safe, es_safe = [], [], []
            for c_tag, c_val in EXP2A_DZ_COOL_GRID:
                clr = compute_48wafer_corner_clearances(env_mm, c_val, z_st0_mm=z_st0)
                vp = vault_dir / f"exp2a_{env_tag}_{c_tag}_{sample}.root"
                row: dict[str, Any] = {
                    "dz_cool_tag": c_tag,
                    "dz_cool_mm": float(c_val),
                    "env_margin_mm": float(env_mm),
                    "clearances": clr,
                    "path": str(vp),
                }
                if vp.is_file():
                    tbl = load_s234_root_vault(vp)
                    summ = _summarize_vault_tracking(tbl)
                    row["measured"] = True
                    row["tracking"] = summ
                    bi = summ["collections"]["CKF_4ST_Bi"]
                    if abs(c_val) <= 2.001 and math.isfinite(bi["dqop_dty4"]) and math.isfinite(bi["dqop_dty4_err"]):
                        xs_lin.append(float(c_val))
                        ys_lin.append(float(bi["dqop_dty4"]))
                        es_lin.append(float(bi["dqop_dty4_err"]))
                        if (safe_lo - 1.0e-6) <= c_val <= (safe_hi + 1.0e-6):
                            xs_safe.append(float(c_val))
                            ys_safe.append(float(bi["dqop_dty4"]))
                            es_safe.append(float(bi["dqop_dty4_err"]))
                else:
                    row["measured"] = False
                pts.append(row)

            lin_slp, lin_err = _weighted_ols_slope(xs_lin, ys_lin, es_lin)
            safe_slp, safe_err = _weighted_ols_slope(xs_safe, ys_safe, es_safe)
            exp2a_data[sample][env_tag] = {
                "env_margin_mm": float(env_mm),
                "n_measured_points": sum(1 for p in pts if p["measured"]),
                "safe_window_mm": [float(safe_lo), float(safe_hi)],
                "n_points_window2mm": len(xs_lin),
                "n_points_safe_window": len(xs_safe),
                "linearity_dqop_per_mm_window2mm": float(lin_slp),
                "linearity_err": float(lin_err),
                "linearity_dqop_per_mm_safe_window": float(safe_slp),
                "linearity_safe_window_err": float(safe_err),
                "points": pts,
            }

    exp2a_doc = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "samples": exp2a_data,
    }
    write_json_atomic_strict(out_dir / "s235_p2_exp2a_cliffs.json", exp2a_doc)

    # 2D Analytic 4-Barrier Phase Diagram over env_margin in [0.0, 9.0] mm
    env_grid = [round(0.25 * i, 2) for i in range(37)]
    phase_survey = [compute_acts_4barrier_safe_bounds(e) for e in env_grid]
    phase_zerotilt = [
        compute_acts_4barrier_safe_bounds(e, rx_rad=0.0, ry_rad=0.0, rz_rad=0.0) for e in env_grid
    ]
    phase_side1_survey = [compute_acts_4barrier_safe_bounds(e, side=1) for e in env_grid]

    fisher_p = geom_align_dir / "s235_fisher_6x6_atlas.json"
    traj_p = out_dir / "s235_exp2b_iter_trajectories.json"
    fisher_doc: dict[str, Any] | None = None
    if fisher_p.is_file():
        fisher_doc = _load_audited_external_json(fisher_p, require_top_blinding=True)
        # Expose Track 1's 2024 station-rigid correlation/VIF summary cleanly alongside `by_year`
        by_yr = fisher_doc.get("by_year")
        if isinstance(by_yr, Mapping) and by_yr:
            yr_sel = "2024" if "2024" in by_yr else sorted(str(k) for k in by_yr.keys())[0]
            rigid_blk = by_yr.get(yr_sel, {}).get("station_rigid_woodbury_unreg", {})
            if isinstance(rigid_blk, Mapping) and "corr_6x6" in rigid_blk:
                fisher_doc = {
                    **fisher_doc,
                    "rigid_2024_year": yr_sel,
                    "rigid_2024_corr_6x6": rigid_blk["corr_6x6"],
                    "rigid_2024_vif_6dof": rigid_blk.get("vif_6dof"),
                    "rigid_2024_cond_H_phys": rigid_blk.get("cond_H_phys"),
                    "rigid_2024_cond_R": rigid_blk.get("cond_R"),
                }

    phase_doc = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "env_grid_mm": env_grid,
        "analytic_4barrier_survey_tilt": phase_survey,
        "analytic_4barrier_zero_tilt": phase_zerotilt,
        "analytic_4barrier_side1_survey_tilt": phase_side1_survey,
        "exp2b_trajectories_present": traj_p.is_file(),
        "exp2b_trajectories_path": str(traj_p),
        "exp2c_fisher_atlas_present": fisher_doc is not None,
        "exp2c_fisher_atlas_path": str(fisher_p),
        "exp2c_fisher_atlas": fisher_doc,
    }
    write_json_atomic_strict(out_dir / "s235_p2_exp2c_phase_diagram.json", phase_doc)
    return exp2a_doc, phase_doc


# ---------------------------------------------------------------------------
# 4. Pillar 3 Analysis: G4 Overlap Matrix & 3B Full-Sim Validation
# ---------------------------------------------------------------------------

def _resolve_existing_path(base_dir: Path, candidates: Sequence[str]) -> Path:
    for name in candidates:
        p = base_dir / name
        if p.is_file():
            return p
    return base_dir / candidates[0]


def _summarize_pillar3_m8_npz(m8_p: Path, *, camp: str) -> dict[str, Any]:
    """Fail-closed summary of Track 3 `s235_m8_gsf_spa_engine` NPZ output."""
    with np.load(m8_p, allow_pickle=False) as d:
        keys = set(d.files)
        # Verify blinding scalar counters if embedded in NPZ (fail-closed on non-scalar or bool!)
        for bk in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if bk in keys:
                arr_b = np.asarray(d[bk])
                if arr_b.size != 1:
                    raise RuntimeError(
                        f"BLINDING AUDIT VIOLATION in {m8_p}: {bk} must be scalar (size=1), got shape={arr_b.shape}"
                    )
                assert_zero_int_strict(arr_b.item(), bk, str(m8_p))

        if "f_info" not in keys or "rho_info" not in keys:
            raise KeyError(f"M8 NPZ {m8_p} missing required f_info/rho_info arrays (keys={sorted(keys)})")
        f_info = np.asarray(d["f_info"], dtype=np.float64)
        rho_info = np.asarray(d["rho_info"], dtype=np.float64)
        if f_info.ndim != 1 or rho_info.shape != f_info.shape:
            raise ValueError(f"M8 NPZ {m8_p} shape mismatch: f_info={f_info.shape}, rho_info={rho_info.shape}")

        # Momentum resolution: p_gev -> daf_p0 -> 1/|m8_kappa|
        if "p_gev" in keys:
            p_gev = np.asarray(d["p_gev"], dtype=np.float64)
        elif "daf_p0" in keys:
            p_gev = np.asarray(d["daf_p0"], dtype=np.float64)
        elif "m8_kappa" in keys:
            kap = np.asarray(d["m8_kappa"], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                p_gev = np.where(np.isfinite(kap) & (np.abs(kap) > 1.0e-12), 1.0 / np.abs(kap), np.nan)
        else:
            raise KeyError(f"M8 NPZ {m8_p} missing momentum array (expected p_gev, daf_p0, or m8_kappa)")
        if p_gev.shape != f_info.shape:
            raise ValueError(f"M8 NPZ {m8_p} momentum shape {p_gev.shape} != f_info shape {f_info.shape}")

        if "daf_valid" in keys:
            daf_valid = np.asarray(d["daf_valid"]) > 0
            if daf_valid.shape != f_info.shape:
                raise ValueError(f"M8 NPZ {m8_p} daf_valid shape {daf_valid.shape} != {f_info.shape}")
        else:
            daf_valid = np.isfinite(f_info) & np.isfinite(rho_info) & np.isfinite(p_gev) & (p_gev > 0.0)

        # Cat-A selection (fail-closed: NEVER default to np.ones!)
        if "is_cat_a" in keys:
            is_cat_a = np.asarray(d["is_cat_a"], dtype=bool) & daf_valid
        else:
            req_cata = ("daf_r_ift", "t3_r_max_s123", "p_ift_gsf")
            miss_cata = [k for k in req_cata if k not in keys]
            if miss_cata:
                raise KeyError(f"M8 NPZ {m8_p} missing Cat-A keys {miss_cata} (and no is_cat_a)")
            daf_r_ift = np.asarray(d["daf_r_ift"], dtype=np.float64)
            t3_r_max = np.asarray(d["t3_r_max_s123"], dtype=np.float64)
            p_ift_gsf = np.asarray(d["p_ift_gsf"], dtype=np.float64)
            is_cat_a = (
                daf_valid
                & np.isfinite(daf_r_ift) & (daf_r_ift < 95.0)
                & np.isfinite(t3_r_max) & (t3_r_max < 95.0)
                & np.isfinite(p_ift_gsf) & (p_ift_gsf >= 0.50)
            )

        # Charge-sign certainty p_q_cert >= 0.95 for Gold (Stage 235 Cure 1)
        has_pq_cert = True
        if "p_q_cert" in keys:
            p_q_cert = np.asarray(d["p_q_cert"], dtype=np.float64)
        elif "p_gsf_qpos" in keys:
            p_qpos = np.asarray(d["p_gsf_qpos"], dtype=np.float64)
            p_q_cert = np.where(np.isfinite(p_qpos), np.maximum(p_qpos, 1.0 - p_qpos), np.nan)
        else:
            has_pq_cert = False
            p_q_cert = np.full(f_info.shape, np.nan, dtype=np.float64)

        n_tot = int(f_info.size)
        n_valid = int(np.count_nonzero(daf_valid))
        n_cat_a = int(np.count_nonzero(is_cat_a))
        gold_m = (
            is_cat_a
            & np.isfinite(rho_info) & (rho_info >= 0.78)
            & np.isfinite(p_q_cert) & (p_q_cert >= 0.95)
        )
        n_gold = int(np.count_nonzero(gold_m))

        clean_m = daf_valid.copy()
        if camp == "3B_TargetExit":
            if "n_planes_active" in keys:
                clean_m &= (np.asarray(d["n_planes_active"]) == 6)
            if "f_merged" in keys:
                clean_m &= (np.asarray(d["f_merged"]) == 0)
            if "gsf_core_prob" in keys:
                gcore = np.asarray(d["gsf_core_prob"], dtype=np.float64)
                clean_m &= np.isfinite(gcore) & (gcore > 0.90)

        out_m8: dict[str, Any] = {
            "measured_m8": True,
            "n_m8_tracks": n_tot,
            "n_m8_valid": n_valid,
            "n_cat_a": n_cat_a,
            "n_gold": n_gold,
            "cat_a_frac": (float(n_cat_a) / float(n_valid)) if n_valid > 0 else float("nan"),
            "cat_a_frac_all_rows": (float(n_cat_a) / float(n_tot)) if n_tot > 0 else float("nan"),
            "med_f_info_all": _safe_median(f_info[daf_valid]),
            "med_rho_info_all": _safe_median(rho_info[daf_valid]),
            "gold_frac_rho078": (float(n_gold) / float(n_cat_a)) if (has_pq_cert and n_cat_a > 0) else float("nan"),
        }
        for e_ref in (140.0, 400.0):
            ewin = clean_m & np.isfinite(p_gev) & (p_gev >= 0.85 * e_ref) & (p_gev <= 1.15 * e_ref)
            out_m8[f"n_clean_{int(e_ref)}gev"] = int(np.count_nonzero(ewin))
            out_m8[f"med_f_info_{int(e_ref)}gev"] = _safe_median(f_info[ewin & np.isfinite(f_info)])
            out_m8[f"med_rho_info_{int(e_ref)}gev"] = _safe_median(rho_info[ewin & np.isfinite(rho_info)])
        return out_m8


def analyze_pillar3(
    g4_dir: Path,
    g4_sim_vault_dir: Path,
    m8_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Aggregate Exp 3A overlap matrix + Exp 3B FullDet / TargetExit / GenieCC Nom0 vs CoShiftM27."""
    ov_p = g4_dir / "s235_g4_overlap_matrix.json"
    ov_doc = _load_audited_external_json(ov_p, require_top_blinding=True) if ov_p.is_file() else None

    camp_patterns: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...]]] = {
        "3B_FullDet": (
            ("s235_3b_fulldet_{gtag}.root", "s235_3B_FullDet_{gtag}.root"),
            ("s235_m8_3b_fulldet_{gtag}.npz", "s235_m8_3B_FullDet_{gtag}.npz"),
        ),
        "3B_TargetExit": (
            ("s235_3b_tgtexit_{gtag}_s234.root", "s235_3B_TargetExit_{gtag}.root"),
            ("s235_m8_3b_tgtexit_{gtag}.npz", "s235_m8_3B_TargetExit_{gtag}.npz"),
        ),
        "3B_GenieCC": (
            None,  # Schema 23301 only (`s235_3b_geniecc_{gtag}_s233.root`); evaluated via M8 NPZ!
            ("s235_m8_3b_geniecc_{gtag}.npz", "s235_m8_3B_GenieCC_{gtag}.npz"),
        ),
    }

    sim3b: dict[str, Any] = {}
    for camp, (reco_pats, m8_pats) in camp_patterns.items():
        c_entry: dict[str, Any] = {}
        for gtag in ("Nom0", "CoShiftM27"):
            m8_p = _resolve_existing_path(m8_dir, [pat.format(gtag=gtag) for pat in m8_pats])
            g_obj: dict[str, Any] = {"m8_npz_path": str(m8_p)}
            if reco_pats is not None:
                vp = _resolve_existing_path(g4_sim_vault_dir, [pat.format(gtag=gtag) for pat in reco_pats])
                g_obj["vault_path"] = str(vp)
                if vp.is_file():
                    tbl = load_s234_root_vault(vp)
                    g_obj["measured_reco"] = True
                    g_obj["tracking"] = _summarize_vault_tracking(tbl)
                    g_obj["mc_truth"] = _summarize_mc_truth_point(tbl)
                else:
                    g_obj["measured_reco"] = False
            else:
                s233_vp = g4_sim_vault_dir / f"s235_3b_geniecc_{gtag}_s233.root"
                g_obj["vault_path"] = str(s233_vp)
                g_obj["s233_vault_present"] = bool(s233_vp.is_file())
                g_obj["measured_reco"] = False
                g_obj["reco_schema_note"] = "Schema 23301 only; evaluated via M8 NPZ"

            if m8_p.is_file():
                g_obj.update(_summarize_pillar3_m8_npz(m8_p, camp=camp))
            else:
                g_obj["measured_m8"] = False
            c_entry[gtag] = g_obj

        # Compare Nom0 vs CoShiftM27 when both M8 outputs exist (strict finite guards!)
        if c_entry["Nom0"].get("measured_m8") and c_entry["CoShiftM27"].get("measured_m8"):
            n0, m27 = c_entry["Nom0"], c_entry["CoShiftM27"]
            d_cata = float(m27["cat_a_frac"] - n0["cat_a_frac"])
            d_gold = float(m27["gold_frac_rho078"] - n0["gold_frac_rho078"])
            d_f140 = float(m27["med_f_info_140gev"] - n0["med_f_info_140gev"])
            d_r140 = float(m27["med_rho_info_140gev"] - n0["med_rho_info_140gev"])
            d_f400 = float(m27["med_f_info_400gev"] - n0["med_f_info_400gev"])
            d_r400 = float(m27["med_rho_info_400gev"] - n0["med_rho_info_400gev"])
            c_entry["comparison"] = {
                "delta_cat_a_frac": d_cata,
                "delta_gold_frac_rho078": d_gold,
                "delta_med_f_info_140gev": d_f140,
                "delta_med_rho_info_140gev": d_r140,
                "delta_med_f_info_400gev": d_f400,
                "delta_med_rho_info_400gev": d_r400,
                "cat_a_transfer_lt_0p3pct": bool(math.isfinite(d_cata) and (abs(d_cata) < 0.003)),
                "rho_gold_invariance_lt_0p5pct": bool(math.isfinite(d_gold) and (abs(d_gold) < 0.005)),
                "rho_info_140gev_invariance_lt_0p5pct": bool(math.isfinite(d_r140) and (abs(d_r140) < 0.005)),
                "rho_info_400gev_invariance_lt_0p5pct": bool(math.isfinite(d_r400) and (abs(d_r400) < 0.005)),
            }
        sim3b[camp] = c_entry

    p3_doc = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "exp3a_overlap_matrix_measured": ov_doc is not None,
        "exp3a_overlap_matrix_path": str(ov_p),
        "exp3a_overlap_matrix": ov_doc,
        "exp3b_full_sim": sim3b,
    }
    write_json_atomic_strict(out_dir / "s235_p3_g4_validation.json", p3_doc)
    return p3_doc


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Track 2 Pillars 1, 2 & 3 Analyzer & Deterministic Gate P1 Engine"
    )
    ap.add_argument(
        "--pillars",
        nargs="+",
        default=["p1", "p2", "p3"],
        choices=["p1", "p2", "p3"],
        help="Subset of pillars to analyze (default: p1 p2 p3)",
    )
    ap.add_argument("--vault-dir", default=str(DEFAULT_EOS_VAULT_ROOT))
    ap.add_argument("--geom-align-dir", default=str(DEFAULT_S235_GEOM_ALIGN_DIR))
    ap.add_argument("--g4-dir", default=str(DEFAULT_G4_DIR))
    ap.add_argument("--g4-sim-vault-dir", default=str(DEFAULT_G4_SIM_VAULT_DIR))
    ap.add_argument("--m8-dir", default=str(DEFAULT_M8_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_ANALYSIS_DIR))
    ap.add_argument(
        "--yets-xsec-quad-impact-rel",
        type=float,
        default=None,
        help="Measured relative cross-section quadrature impact of sigma_YETS=0.75 mm for Gate P1-2(iv)",
    )
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    vault_dir = Path(args.vault_dir).expanduser()
    geom_align_dir = Path(args.geom_align_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()

    summary: dict[str, Any] = {"status": "ok", "out_dir": str(out_dir), "pillars_run": list(args.pillars)}
    if "p1" in args.pillars:
        _, gp1 = analyze_pillar1(
            vault_dir, geom_align_dir, out_dir,
            yets_xsec_quad_impact_rel=args.yets_xsec_quad_impact_rel,
        )
        summary["gate_p1_passed"] = gp1["gate_p1_passed"]
        summary["gate_p1_winning_scheme"] = gp1["winning_scheme"]
        summary["gate_p1_all_5yr_measured"] = gp1["all_5yr_measured"]
    if "p2" in args.pillars:
        analyze_pillar2(vault_dir, geom_align_dir, out_dir)
    if "p3" in args.pillars:
        analyze_pillar3(
            Path(args.g4_dir).expanduser(),
            Path(args.g4_sim_vault_dir).expanduser(),
            Path(args.m8_dir).expanduser(),
            out_dir,
        )

    print(json.dumps(sanitize_json(summary), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
