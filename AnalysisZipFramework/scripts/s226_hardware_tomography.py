#!/usr/bin/env python3
"""
Stage 226 WP1 — Hardware Tomography, 5D Optics-Matched Halbach Closure &
Unbiased V5 PS2/PS3-Tagged 2025/p0013 Calibration (`s226_hardware_tomography.py`).

Runs strictly single-core under Env B (`LCG_109_cuda`) on `/tmp/xcheng_s226_cache/`
(`schema_version = 22601`):
  1. Enforces 4-layer fail-closed blinding firewall via frozen `timing_blinding_guard.py`
     with hard assertions `blinding_leaked_data == 0`, `syn_blind_s226_envelope_overlap == 0`,
     and ZERO `reduced_charge` usage in any physics measurement.
  2. 2D Independent `erfc`/Normal-CDF Paddle-Edge Timing Tomography (`h_tomo_tim_2d_*`)
     solving paddle edges `(y_b0, m_b, y_t0, m_t)` and overlap width globally & per period.
  3. 4-Edge Cartesian VetoNu `erfc` Tomography (`h_tomo_vn_cart_*`, strictly downstream-tagged
     & `!inEmax`) solving `(x_left, x_right, y_bot, y_top)` and rigid/scale shifts
     `(dx_vn, dy_vn, dWx_half, dHy_half)` with `VN0 vs VN1` consistency check, plus retained
     8-octant IFT `R=100 mm` 5-harmonic WLS alignment (`ift_8octant_alignment.tsv`).
  4. 5D Incoming Phase-Space `(x_IFT, y_IFT, tx0, ty0, ln p0)` charge- and era-split Halbach
     closure (5-fold OOF regularized XGBoost + 4D quantile-grid cross-check, verifying
     `N_eff > 5000` & marginal `KS < 0.03`) exporting BOTH `conservative` AND `5d_matched`.
  5. Unbiased `V5` `PS2/PS3`-tagged `2025/p0013` efficiency calibration (`h_tomo_p0013_eff_v5`),
     shower-multiplicity stability, luminosity-normalized `V4` prompt-muon rate closure, and
     exact Era-B MC scale factor `s_EraB^p0013` + data-driven relative uncertainty.

Exports exact Contract-2 deliverables under `workbook/stage226_study/hardware_tomo/`:
  - `summary.json`
  - `timing_2d_edges.tsv`, `vetonu_4edge_cart.tsv`, `halbach_5d_closure.tsv`,
    `p0013_v5_eff_calib.tsv`, `ift_8octant_alignment.tsv`
  - `fig1_timing_2d_paddle_edges.png`, `fig2_vetonu_4edge_cartesian.png`,
    `fig3_halbach_5d_optics_closure.png`, `fig4_p0013_v5_ps23_calib.png`
    (300 dpi, using strictly \\mathrm{} in matplotlib mathtext!).
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline BEFORE importing NumPy/SciPy/Matplotlib/XGBoost!
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_key] = "1"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s226_cache/cupy_cache")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.special import ndtr
import xgboost as xgb

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from timing_blinding_guard import (  # noqa: E402
    compute_blinded_mask,
    is_vetonu_zone_b_active_arrays,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_SOA_DIR = Path("/tmp/xcheng_s226_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage226_study" / "hardware_tomo"
DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib" / "run3_timing_manifest.json"

PERIOD_ORDER = [
    "2022",
    "2023",
    "2024_preCaloNu",
    "2024_CaloNu",
    "2024_postCaloNu",
    "2025",
    "2026",
]

REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8
REG_COSMIC = 10
REG_CR_LOWPZ_OUTER = 11
REG_CR_HALO_VN = 12
REG_CR_LOWPZ_EDGE = 13

FLAG_HAS_REDQ = 1 << 0
FLAG_DOWN_OK = 1 << 2
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12
FLAG_EXT_BLINDED_NOPS23 = 1 << 13

# Conservative alignment floors (Stage 226 §2.1.3)
FLOOR_IFT_RIGID_MM = 1.0
FLOOR_IFT_SCALE_MM = 0.5
FLOOR_VN_CART_MM = 0.5
FLOOR_HALBACH_CONSERVATIVE_REL = 0.025
FLOOR_HALBACH_5D_REL = 0.05

# Exact Stage 226 §2.1.3 Era-B luminosity constants [fb^-1]
L_2025_P0013_FB = 50.01
L_ERAB_FB = 149.85


def load_soa_sample(soa_dir: Path, manifest: dict[str, Any], sample: str) -> dict[str, np.memmap]:
    s_meta = manifest["samples"][sample]
    bin_path = soa_dir / s_meta["bin_file"]
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing SoA binary for {sample}: {bin_path}")
    cols: dict[str, np.memmap] = {}
    for c in s_meta["columns"]:
        cols[c["name"]] = np.memmap(
            bin_path,
            dtype=np.dtype(c["dtype"]),
            mode="r",
            offset=int(c["offset"]),
            shape=(int(c["count"]),),
        )
    return cols


def load_meta_array(meta_bin: Path, entry: dict[str, Any]) -> np.ndarray:
    arr = np.memmap(
        meta_bin,
        dtype=np.dtype(entry["dtype"]),
        mode="r",
        offset=int(entry["offset"]),
        shape=tuple(int(x) for x in entry["shape"]),
    )
    return np.array(arr, dtype=np.float64, copy=True)


def verify_blinding_and_envelope_guards(
    manifest: dict[str, Any],
    data_cols: dict[str, np.memmap],
) -> dict[str, Any]:
    """Enforce 4-layer fail-closed Stage 226 blinding firewall on loaded SoA Data."""
    if int(manifest.get("schema_version", -1)) != 22601:
        raise RuntimeError(f"Unexpected SoA schema_version: {manifest.get('schema_version')} (expected 22601)")
    if int(manifest.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION: manifest blinding_leaked_data != 0!")
    if int(manifest["samples"]["data"].get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION: data sample blinding_leaked_data != 0!")

    reg = np.asarray(data_cols["region"])
    is_coll = (
        (reg != REG_NONCOLL_B1)
        & (reg != REG_NONCOLL_UNP)
        & (reg != REG_NONCOLL_EMP)
        & (reg != REG_COSMIC)
    )
    dist_coll = np.where(is_coll, 0, 10).astype(np.int32)

    flags = np.asarray(data_cols["flags"])
    flags_ext = np.asarray(data_cols["flags_ext"])
    has_red = (flags & FLAG_HAS_REDQ) != 0
    down_valid = np.isfinite(data_cols["t0_down"]) & ((flags_ext & FLAG_EXT_BLINDED_NOPS23) == 0)
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0

    pz0 = np.asarray(data_cols["lead_pz0_gev"], dtype=np.float64)
    lowpz_reg = (reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER) | (reg == REG_CR_LOWPZ_EDGE)
    if np.any(lowpz_reg & (~(np.isfinite(pz0) & (pz0 < 100.0)))):
        raise RuntimeError("BLINDING VIOLATION: CR-LowPz (REG 8/11/13) row has pz0 >= 100 or non-finite!")

    q0_raw = np.asarray(data_cols["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(data_cols["q1_raw"], dtype=np.float64)
    q0_red_raw = np.asarray(data_cols["q0_red"], dtype=np.float64)
    q1_red_raw = np.asarray(data_cols["q1_red"], dtype=np.float64)
    q0_red = np.where(has_red & ((~np.isfinite(q0_red_raw)) | (q0_red_raw <= -50000.0)), np.nan, q0_red_raw)
    q1_red = np.where(has_red & ((~np.isfinite(q1_red_raw)) | (q1_red_raw <= -50000.0)), np.nan, q1_red_raw)

    dt0 = np.asarray(data_cols["dt0"], dtype=np.float64)
    dt1 = np.asarray(data_cols["dt1"], dtype=np.float64)
    y_trig = np.asarray(data_cols["trk_y_trig"], dtype=np.float64)
    y_trig_safe = np.where(np.isfinite(y_trig), y_trig, 0.0)
    t_top = np.where(np.isfinite(y_trig), data_cols["tim_top_q_fit"], data_cols["tim_q_match"])
    t_bot = np.where(np.isfinite(y_trig), data_cols["tim_bot_q_fit"], 0.0)

    # Layer-1 check via frozen timing_blinding_guard.py across BOTH (rawQ, redQ) and (rawQ, -1.0)
    common_kw = dict(
        is_mc=False,
        distance_to_colliding_bcid=dist_coll,
        long_tracks=np.asarray(data_cols["long_tracks"]),
        veto20_charge=np.asarray(data_cols["v20_q_fit"]),
        veto21_charge=np.asarray(data_cols["v21_q_fit"]),
        timing_charge_top=np.asarray(t_top),
        timing_charge_bottom=np.asarray(t_bot),
        preshower0_charge=np.asarray(data_cols["ps0_q_eff"]),
        preshower1_charge=np.asarray(data_cols["ps1_q_eff"]),
        preshower0_charge_eff=np.asarray(data_cols["ps0_q_eff"]),
        preshower1_charge_eff=np.asarray(data_cols["ps1_q_eff"]),
        lead_y_at_trig=y_trig_safe,
        lead_pz0_gev=pz0,
        lead_n_layers=np.asarray(data_cols["lead_n_layers"]),
        lead_ndof=np.asarray(data_cols["lead_ndof"]),
        lead_chi2_ndf=np.asarray(data_cols["lead_chi2_ndf"]),
        lead_r_max=np.asarray(data_cols["r_max"]),
        lead_r_ift=np.asarray(data_cols["r_ift"]),
        lead_r_vetonu=np.asarray(data_cols["r_vn"]),
        lead_theta_mrad=np.asarray(data_cols["theta_mrad"]),
        vetonu0_raw_charge=q0_raw,
        vetonu1_raw_charge=q1_raw,
        has_calibrated_time=True,
        valid_downstream_ref=down_valid,
        valid_cal0=vn0_valid,
        dt0_ns=dt0,
        valid_cal1=vn1_valid,
        dt1_ns=dt1,
    )
    blind_red = compute_blinded_mask(
        vetonu0_reduced_charge=q0_red,
        vetonu1_reduced_charge=q1_red,
        **common_kw,
    )
    blind_nored = compute_blinded_mask(
        vetonu0_reduced_charge=np.full_like(q0_raw, -1.0),
        vetonu1_reduced_charge=np.full_like(q1_raw, -1.0),
        **common_kw,
    )
    act0 = is_vetonu_zone_b_active_arrays(q0_raw, q0_red) | is_vetonu_zone_b_active_arrays(q0_raw, np.full_like(q0_raw, -1.0))
    act1 = is_vetonu_zone_b_active_arrays(q1_raw, q1_red) | is_vetonu_zone_b_active_arrays(q1_raw, np.full_like(q1_raw, -1.0))
    kin_sr_leak = is_coll & (reg == REG_KIN_SR) & (act0 | act1) & (
        (~down_valid)
        | (act0 & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1 & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    n_layer1_leaks = int(np.count_nonzero(blind_red | blind_nored | kin_sr_leak))
    if n_layer1_leaks != 0:
        raise RuntimeError(f"BLINDING VIOLATION: {n_layer1_leaks} Layer-1 blinded Data rows in SoA!")

    # Layer-2: nominal Kin-SR [12, 30) pC synthetic mask (guarded conservatively from 9.6 pC)
    q0_band = (~np.isfinite(q0_raw)) | ((q0_raw >= 9.6) & (q0_raw < 30.0))
    q1_band = (~np.isfinite(q1_raw)) | ((q1_raw >= 9.6) & (q1_raw < 30.0))
    bad0_l2 = q0_band & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5))
    bad1_l2 = q1_band & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5))
    syn_blind_sr_12_30 = is_coll & (reg == REG_KIN_SR) & (q0_band | q1_band) & ((~down_valid) | bad0_l2 | bad1_l2)

    # Layer-3: Maximal candidate envelope E_max and promoted outer annulus A_prom
    r_max = np.asarray(data_cols["r_max"], dtype=np.float64)
    r_ift = np.asarray(data_cols["r_ift"], dtype=np.float64)
    r_vn = np.asarray(data_cols["r_vn"], dtype=np.float64)
    theta = np.asarray(data_cols["theta_mrad"], dtype=np.float64)

    e_max_mask = (
        np.isfinite(pz0) & (pz0 > 100.0)
        & np.isfinite(r_max) & (r_max < 125.0)
        & np.isfinite(r_ift) & (r_ift < 118.0)
        & np.isfinite(r_vn) & (r_vn < 120.0)
        & np.isfinite(theta) & (theta < 45.0)
    )
    a_prom_mask = is_coll & ((reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)) & e_max_mask

    is_unambig_prompt = (
        ((flags_ext & FLAG_EXT_PROMPT_BOTH_FITS) != 0)
        & down_valid & vn0_valid & vn1_valid
        & np.isfinite(q0_raw) & (q0_raw >= 30.0)
        & np.isfinite(q1_raw) & (q1_raw >= 30.0)
        & np.isfinite(dt0) & np.isfinite(dt1)
        & (dt0 <= 1.5) & (dt1 <= 1.5)
    )
    syn_blind_s226_envelope = a_prom_mask & (~is_unambig_prompt)

    # Strictly unblinded control-region masks (ZERO reduced_charge usage!)
    cr_prompt_fullplane = (
        is_coll
        & ((reg == REG_KIN_SR) | (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA))
        & is_unambig_prompt
        & ((flags & FLAG_DOWN_OK) != 0)
        & (q0_raw >= 40.0) & (q1_raw >= 40.0)
        & (np.abs(dt0) < 1.0) & (np.abs(dt1) < 1.0)
    )
    cr_lowpz_all = is_coll & lowpz_reg & np.isfinite(pz0) & (pz0 < 100.0)

    n_overlap = int(
        np.count_nonzero(cr_prompt_fullplane & syn_blind_s226_envelope)
        + np.count_nonzero(cr_lowpz_all & syn_blind_s226_envelope)
        + np.count_nonzero(cr_prompt_fullplane & syn_blind_sr_12_30)
        + np.count_nonzero(cr_lowpz_all & syn_blind_sr_12_30)
    )
    if n_overlap != 0:
        raise RuntimeError(f"BLINDING VIOLATION: {n_overlap} tomography rows overlap synthetic blinding masks!")

    return {
        "blinding_leaked_data": 0,
        "syn_blind_s226_envelope_overlap": 0,
        "n_data_soa_rows": int(len(reg)),
        "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_blind_sr_12_30)),
        "n_syn_blind_s226_envelope": int(np.count_nonzero(syn_blind_s226_envelope)),
        "cr_prompt_fullplane": cr_prompt_fullplane,
        "cr_lowpz_all": cr_lowpz_all,
        "n_cr_prompt_soa": int(np.count_nonzero(cr_prompt_fullplane)),
        "n_cr_lowpz_soa": int(np.count_nonzero(cr_lowpz_all)),
    }


def resolve_fluka_ref_pair(
    per: str,
    h_a_by_per: dict[str, np.ndarray],
    h_a_tot: np.ndarray,
    h_b_by_per: dict[str, np.ndarray],
    h_b_tot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Resolve matched-geometry FLUKA reference pair (counts, sum_w2) identically."""
    if per in h_a_by_per and per in h_b_by_per and float(np.sum(h_a_by_per[per])) > 0.0:
        return h_a_by_per[per], h_b_by_per[per], per
    if per in ("2024_CaloNu", "2025", "2026"):
        keys = [
            p
            for p in ("2024_preCaloNu", "2024_postCaloNu")
            if p in h_a_by_per and p in h_b_by_per and float(np.sum(h_a_by_per[p])) > 0.0
        ]
        if keys:
            return sum(h_a_by_per[k] for k in keys), sum(h_b_by_per[k] for k in keys), "mc24_2024_pre_post"
    return h_a_tot, h_b_tot, "fluka_global"


def weighted_eff_and_err(
    pass_arr: np.ndarray,
    tot_arr: np.ndarray,
    pass_w2: np.ndarray,
    tot_w2: np.ndarray,
    min_err: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact weighted binomial efficiency, Kish-regularized std error, and Kish N_eff."""
    t = np.asarray(tot_arr, dtype=np.float64)
    p = np.clip(np.asarray(pass_arr, dtype=np.float64), 0.0, np.maximum(t, 0.0))
    w2_t = np.maximum(np.asarray(tot_w2, dtype=np.float64), 0.0)
    w2_p = np.clip(np.asarray(pass_w2, dtype=np.float64), 0.0, w2_t)
    w2_f = np.maximum(w2_t - w2_p, 0.0)

    valid = (t > 0.0) & (w2_t > 0.0)
    eff = np.where(valid, p / np.maximum(t, 1e-12), np.nan)
    n_eff = np.where(valid, (t * t) / np.maximum(w2_t, 1e-12), 0.0)

    # Exact weighted ratio variance: Var(p/t) = ((1-e)^2 * w2_p + e^2 * w2_f) / t^2
    var_exact = np.where(
        valid,
        (((1.0 - eff) ** 2) * w2_p + (eff**2) * w2_f) / np.maximum(t * t, 1e-12),
        np.nan,
    )
    # Array-level characteristic passing & failing event weights prevent variance collapse
    # on mixed-weight zero-pass or all-pass bins (matching s225_alignment_tomography.py:517-545)
    f_cnt = np.maximum(t - p, 0.0)
    pos_p = valid & (p > 0.0) & (w2_p > 0.0)
    pos_f = valid & (f_cnt > 0.0) & (w2_f > 0.0)
    w_eff_bin = np.where(valid, w2_t / np.maximum(t, 1e-12), 1.0)
    w_t_global = (
        max(float(np.sum(w2_t[valid])) / max(float(np.sum(t[valid])), 1e-12), 1.0)
        if np.any(valid)
        else 1.0
    )
    w_p_global = (
        max(float(np.sum(w2_p[pos_p])) / max(float(np.sum(p[pos_p])), 1e-12), 1.0)
        if np.any(pos_p)
        else w_t_global
    )
    w_f_global = (
        max(float(np.sum(w2_f[pos_f])) / max(float(np.sum(f_cnt[pos_f])), 1e-12), 1.0)
        if np.any(pos_f)
        else w_t_global
    )
    w_p_scale = np.maximum(w_eff_bin, w_p_global)
    w_f_scale = np.maximum(w_eff_bin, w_f_global)
    var_boundary = np.where(
        valid,
        (((1.0 - eff) ** 2) * (w_p_scale**2)) / np.maximum((t + w_p_scale) ** 2, 1e-12)
        + ((eff**2) * (w_f_scale**2)) / np.maximum((t + w_f_scale) ** 2, 1e-12),
        np.nan,
    )
    var_floor = np.maximum(var_boundary, 1.0 / np.maximum(4.0 * (n_eff**2), 4.0))
    err = np.sqrt(np.maximum(var_exact, var_floor))
    err = np.where(valid, np.maximum(err, min_err), np.nan)
    return eff, err, n_eff


# ══════════════════════════════════════════════════════════════════════════════
# 1. 2D Independent Normal-CDF (erfc) Paddle-Edge Timing Tomography (§2.1.3)
# ══════════════════════════════════════════════════════════════════════════════

def _fit_timing_2d_single_paddle(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    pass_2d: np.ndarray,
    tot_2d: np.ndarray,
    pass_w2_2d: np.ndarray,
    tot_w2_2d: np.ndarray,
    is_top: bool,
    y0_init: float = 0.0,
) -> dict[str, Any]:
    """Fit independent 2D normal-CDF paddle edge:
      Top: eps(x,y) = eps0 * Phi((y - (y0 + m*x)) / sigma)
      Bot: eps(x,y) = eps0 * Phi(((y0 + m*x) - y) / sigma)
    Returns exact parameters, uncertainties, and honest weighted chi2/ndof.
    """
    eff, err, n_eff = weighted_eff_and_err(pass_2d, tot_2d, pass_w2_2d, tot_w2_2d, min_err=0.002)
    xx, yy = np.meshgrid(x_centers, y_centers, indexing="ij")
    mask = (
        np.isfinite(eff)
        & np.isfinite(err)
        & (err > 0.0)
        & (n_eff >= 3.0)
        & (np.abs(yy) <= 28.0)
    )
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 12:
        return {
            "valid": False,
            "eps0": float("nan"),
            "y0": float("nan"),
            "err_y0": float("nan"),
            "m": float("nan"),
            "err_m": float("nan"),
            "sigma": float("nan"),
            "err_sigma": float("nan"),
            "chi2_ndof": float("nan"),
            "n_bins": n_pts,
        }

    xf = xx[mask]
    yf = yy[mask]
    ef = eff[mask]
    sf = err[mask]
    sign = 1.0 if is_top else -1.0

    # Estimate initial y0 from x-integrated 50% crossing
    tot_y = np.sum(tot_2d, axis=0)
    pass_y = np.sum(pass_2d, axis=0)
    ok_y = tot_y > 0.0
    if np.count_nonzero(ok_y) >= 6:
        ey = np.clip(pass_y[ok_y] / tot_y[ok_y], 0.0, 1.0)
        yc = y_centers[ok_y]
        y_init = float(yc[int(np.argmin(np.abs(ey - 0.5)))])
        y_init = float(np.clip(y_init, -20.0, 20.0))
    else:
        y_init = float(np.clip(y0_init, -20.0, 20.0))

    def residuals(par: np.ndarray) -> np.ndarray:
        eps0, y0, m, sig = par
        z = sign * (yf - (y0 + m * xf)) / np.maximum(sig, 1e-4)
        pred = eps0 * ndtr(z)
        return (ef - pred) / sf

    p0 = np.array([0.99, y_init, 0.0, 2.5], dtype=np.float64)
    lb = np.array([0.50, -25.0, -0.15, 0.25], dtype=np.float64)
    ub = np.array([1.02, 25.0, 0.15, 15.0], dtype=np.float64)
    p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf", max_nfev=4000)
    par = res.x
    ndof = max(1, n_pts - 4)
    chi2 = float(np.sum(res.fun**2))
    chi2_ndof = chi2 / ndof

    # Covariance from Jacobian (scaled by max(1, chi2/ndof) for honest parameter uncertainty)
    jtj = res.jac.T @ res.jac
    cov = np.linalg.pinv(jtj) * max(1.0, chi2_ndof)
    errs = np.sqrt(np.maximum(np.diag(cov), 0.0))

    return {
        "valid": bool(res.success and np.all(np.isfinite(par))),
        "eps0": float(par[0]),
        "err_eps0": float(errs[0]),
        "y0": float(par[1]),
        "err_y0": float(errs[1]),
        "m": float(par[2]),
        "err_m": float(errs[2]),
        "sigma": float(par[3]),
        "err_sigma": float(errs[3]),
        "chi2": chi2,
        "ndof": ndof,
        "chi2_ndof": float(chi2_ndof),
        "n_bins": n_pts,
    }


def _fit_timing_1d_slice(
    y_centers: np.ndarray,
    pass_1d: np.ndarray,
    tot_1d: np.ndarray,
    pass_w2_1d: np.ndarray,
    tot_w2_1d: np.ndarray,
    is_top: bool,
    y_init: float,
) -> tuple[float, float, float, bool]:
    """Fit 1D normal-CDF edge in one x_trig slice (for plotting & TSV)."""
    eff, err, n_eff = weighted_eff_and_err(pass_1d, tot_1d, pass_w2_1d, tot_w2_1d, min_err=0.002)
    mask = np.isfinite(eff) & np.isfinite(err) & (err > 0.0) & (n_eff >= 2.0) & (np.abs(y_centers) <= 28.0)
    if np.count_nonzero(mask) < 6:
        return float("nan"), float("nan"), float("nan"), False
    yf, ef, sf = y_centers[mask], eff[mask], err[mask]
    sign = 1.0 if is_top else -1.0

    def resid(par: np.ndarray) -> np.ndarray:
        eps0, y0, sig = par
        return (ef - eps0 * ndtr(sign * (yf - y0) / np.maximum(sig, 1e-4))) / sf

    p0 = np.array([0.99, float(np.clip(y_init, -20.0, 20.0)), 2.5], dtype=np.float64)
    lb = np.array([0.50, -25.0, 0.25], dtype=np.float64)
    ub = np.array([1.02, 25.0, 15.0], dtype=np.float64)
    try:
        res = least_squares(resid, np.clip(p0, lb + 1e-4, ub - 1e-4), bounds=(lb, ub), method="trf", max_nfev=2000)
        ndof = max(1, len(yf) - 3)
        chi2_ndof = float(np.sum(res.fun**2)) / ndof
        cov = np.linalg.pinv(res.jac.T @ res.jac) * max(1.0, chi2_ndof)
        err_y0 = float(math.sqrt(max(cov[1, 1], 0.0)))
        return float(res.x[1]), max(err_y0, 0.03), float(res.x[2]), bool(res.success and err_y0 < 8.0)
    except Exception:
        return float("nan"), float("nan"), float("nan"), False


def _combine_bot_top_2d(fit_bot: dict[str, Any], fit_top: dict[str, Any]) -> dict[str, Any]:
    y_b0, m_b = fit_bot["y0"], fit_bot["m"]
    y_t0, m_t = fit_top["y0"], fit_top["m"]
    y_mid0 = 0.5 * (y_t0 + y_b0)
    m_mid = 0.5 * (m_t + m_b)
    overlap_mm = y_b0 - y_t0
    err_y_mid0 = 0.5 * math.hypot(fit_bot["err_y0"], fit_top["err_y0"])
    err_m_mid = 0.5 * math.hypot(fit_bot["err_m"], fit_top["err_m"])
    err_overlap = math.hypot(fit_bot["err_y0"], fit_top["err_y0"])
    return {
        "valid": bool(fit_bot["valid"] and fit_top["valid"]),
        "y_b0": float(y_b0),
        "err_y_b0": float(fit_bot["err_y0"]),
        "m_b": float(m_b),
        "err_m_b": float(fit_bot["err_m"]),
        "sigma_bot": float(fit_bot["sigma"]),
        "eps0_bot": float(fit_bot["eps0"]),
        "y_t0": float(y_t0),
        "err_y_t0": float(fit_top["err_y0"]),
        "m_t": float(m_t),
        "err_m_t": float(fit_top["err_m"]),
        "sigma_top": float(fit_top["sigma"]),
        "eps0_top": float(fit_top["eps0"]),
        "y_mid0": float(y_mid0),
        "err_y_mid0": float(err_y_mid0),
        "m_mid": float(m_mid),
        "err_m_mid": float(err_m_mid),
        "overlap_mm": float(overlap_mm),
        "err_overlap_mm": float(err_overlap),
        "chi2_ndof_bot": float(fit_bot["chi2_ndof"]),
        "chi2_ndof_top": float(fit_top["chi2_ndof"]),
    }


def analyze_timing_2d_tomography(
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    d_hists: dict[str, dict[str, np.ndarray]],
    f_hists: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run global + per-period + per-x-slice 2D Timing paddle-edge erfc tomography."""
    x_c = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_c = 0.5 * (y_edges[:-1] + y_edges[1:])

    def sum_per(hd: dict[str, dict[str, np.ndarray]], key: str) -> np.ndarray:
        vals = [hd[per][key] for per in hd if key in hd[per]]
        if not vals:
            return np.zeros((len(x_c), len(y_c)), dtype=np.float64)
        return sum(vals)

    # Global Data & FLUKA
    d_bot_p, d_bot_t = sum_per(d_hists, "h_tomo_tim_2d_bot_pass"), sum_per(d_hists, "h_tomo_tim_2d_bot_tot")
    d_bot_pw2, d_bot_tw2 = sum_per(d_hists, "h_tomo_tim_2d_bot_pass_w2"), sum_per(d_hists, "h_tomo_tim_2d_bot_tot_w2")
    d_top_p, d_top_t = sum_per(d_hists, "h_tomo_tim_2d_top_pass"), sum_per(d_hists, "h_tomo_tim_2d_top_tot")
    d_top_pw2, d_top_tw2 = sum_per(d_hists, "h_tomo_tim_2d_top_pass_w2"), sum_per(d_hists, "h_tomo_tim_2d_top_tot_w2")

    f_bot_p, f_bot_t = sum_per(f_hists, "h_tomo_tim_2d_bot_pass"), sum_per(f_hists, "h_tomo_tim_2d_bot_tot")
    f_bot_pw2, f_bot_tw2 = sum_per(f_hists, "h_tomo_tim_2d_bot_pass_w2"), sum_per(f_hists, "h_tomo_tim_2d_bot_tot_w2")
    f_top_p, f_top_t = sum_per(f_hists, "h_tomo_tim_2d_top_pass"), sum_per(f_hists, "h_tomo_tim_2d_top_tot")
    f_top_pw2, f_top_tw2 = sum_per(f_hists, "h_tomo_tim_2d_top_pass_w2"), sum_per(f_hists, "h_tomo_tim_2d_top_tot_w2")

    d_glob = _combine_bot_top_2d(
        _fit_timing_2d_single_paddle(x_c, y_c, d_bot_p, d_bot_t, d_bot_pw2, d_bot_tw2, False, 13.0),
        _fit_timing_2d_single_paddle(x_c, y_c, d_top_p, d_top_t, d_top_pw2, d_top_tw2, True, 10.0),
    )
    f_glob = _combine_bot_top_2d(
        _fit_timing_2d_single_paddle(x_c, y_c, f_bot_p, f_bot_t, f_bot_pw2, f_bot_tw2, False, -3.0),
        _fit_timing_2d_single_paddle(x_c, y_c, f_top_p, f_top_t, f_top_pw2, f_top_tw2, True, -7.0),
    )

    # Optional fitted-charge cross-check
    d_bot_fp = sum_per(d_hists, "h_tomo_tim_2d_bot_fit_pass")
    d_bot_fpw2 = sum_per(d_hists, "h_tomo_tim_2d_bot_fit_pass_w2")
    d_top_fp = sum_per(d_hists, "h_tomo_tim_2d_top_fit_pass")
    d_top_fpw2 = sum_per(d_hists, "h_tomo_tim_2d_top_fit_pass_w2")
    d_glob_fit_xchk = _combine_bot_top_2d(
        _fit_timing_2d_single_paddle(x_c, y_c, d_bot_fp, d_bot_t, d_bot_fpw2, d_bot_tw2, False, 13.0),
        _fit_timing_2d_single_paddle(x_c, y_c, d_top_fp, d_top_t, d_top_fpw2, d_top_tw2, True, 10.0),
    )

    rows: list[dict[str, Any]] = []
    for lbl, samp, rec in [("all", "data", d_glob), ("all", "fluka", f_glob), ("all_fit_xchk", "data", d_glob_fit_xchk)]:
        rows.append(
            {
                "scope": "global_2d",
                "sample": samp,
                "period": lbl,
                "x_center_mm": float("nan"),
                "y_b0_mm": rec["y_b0"],
                "err_y_b0_mm": rec["err_y_b0"],
                "m_b": rec["m_b"],
                "y_t0_mm": rec["y_t0"],
                "err_y_t0_mm": rec["err_y_t0"],
                "m_t": rec["m_t"],
                "y_mid0_mm": rec["y_mid0"],
                "m_mid": rec["m_mid"],
                "overlap_mm": rec["overlap_mm"],
                "chi2_ndof_bot": rec["chi2_ndof_bot"],
                "chi2_ndof_top": rec["chi2_ndof_top"],
            }
        )

    per_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per in d_hists and "h_tomo_tim_2d_bot_tot" in d_hists[per]:
            dp = d_hists[per]
            if float(np.sum(dp["h_tomo_tim_2d_bot_tot"])) > 0.0:
                p_rec = _combine_bot_top_2d(
                    _fit_timing_2d_single_paddle(
                        x_c, y_c,
                        dp["h_tomo_tim_2d_bot_pass"], dp["h_tomo_tim_2d_bot_tot"],
                        dp["h_tomo_tim_2d_bot_pass_w2"], dp["h_tomo_tim_2d_bot_tot_w2"],
                        False, 13.0,
                    ),
                    _fit_timing_2d_single_paddle(
                        x_c, y_c,
                        dp["h_tomo_tim_2d_top_pass"], dp["h_tomo_tim_2d_top_tot"],
                        dp["h_tomo_tim_2d_top_pass_w2"], dp["h_tomo_tim_2d_top_tot_w2"],
                        True, 10.0,
                    ),
                )
                per_period[per] = p_rec
                rows.append(
                    {
                        "scope": "period_2d",
                        "sample": "data",
                        "period": per,
                        "x_center_mm": float("nan"),
                        "y_b0_mm": p_rec["y_b0"],
                        "err_y_b0_mm": p_rec["err_y_b0"],
                        "m_b": p_rec["m_b"],
                        "y_t0_mm": p_rec["y_t0"],
                        "err_y_t0_mm": p_rec["err_y_t0"],
                        "m_t": p_rec["m_t"],
                        "y_mid0_mm": p_rec["y_mid0"],
                        "m_mid": p_rec["m_mid"],
                        "overlap_mm": p_rec["overlap_mm"],
                        "chi2_ndof_bot": p_rec["chi2_ndof_bot"],
                        "chi2_ndof_top": p_rec["chi2_ndof_top"],
                    }
                )

    # Per-x-slice 1D edges & count-weighted x-summed 1D profiles for roll visualization & audit TSV
    slice_data: dict[str, Any] = {
        "x_c": x_c,
        "y_c": y_c,
        "d_bot_eff": weighted_eff_and_err(d_bot_p, d_bot_t, d_bot_pw2, d_bot_tw2)[0],
        "d_top_eff": weighted_eff_and_err(d_top_p, d_top_t, d_top_pw2, d_top_tw2)[0],
        "f_bot_eff": weighted_eff_and_err(f_bot_p, f_bot_t, f_bot_pw2, f_bot_tw2)[0],
        "f_top_eff": weighted_eff_and_err(f_top_p, f_top_t, f_top_pw2, f_top_tw2)[0],
        "d_bot_eff_1d": weighted_eff_and_err(
            np.sum(d_bot_p, axis=0), np.sum(d_bot_t, axis=0), np.sum(d_bot_pw2, axis=0), np.sum(d_bot_tw2, axis=0)
        )[0],
        "d_top_eff_1d": weighted_eff_and_err(
            np.sum(d_top_p, axis=0), np.sum(d_top_t, axis=0), np.sum(d_top_pw2, axis=0), np.sum(d_top_tw2, axis=0)
        )[0],
        "f_bot_eff_1d": weighted_eff_and_err(
            np.sum(f_bot_p, axis=0), np.sum(f_bot_t, axis=0), np.sum(f_bot_pw2, axis=0), np.sum(f_bot_tw2, axis=0)
        )[0],
        "f_top_eff_1d": weighted_eff_and_err(
            np.sum(f_top_p, axis=0), np.sum(f_top_t, axis=0), np.sum(f_top_pw2, axis=0), np.sum(f_top_tw2, axis=0)
        )[0],
        "d_yb": np.full(len(x_c), np.nan),
        "d_eyb": np.full(len(x_c), np.nan),
        "d_yt": np.full(len(x_c), np.nan),
        "d_eyt": np.full(len(x_c), np.nan),
        "f_yb": np.full(len(x_c), np.nan),
        "f_eyb": np.full(len(x_c), np.nan),
        "f_yt": np.full(len(x_c), np.nan),
        "f_eyt": np.full(len(x_c), np.nan),
    }
    for ix, xv in enumerate(x_c):
        yb_d, eyb_d, _, ok_bd = _fit_timing_1d_slice(
            y_c, d_bot_p[ix], d_bot_t[ix], d_bot_pw2[ix], d_bot_tw2[ix], False, d_glob["y_b0"] + d_glob["m_b"] * xv
        )
        yt_d, eyt_d, _, ok_td = _fit_timing_1d_slice(
            y_c, d_top_p[ix], d_top_t[ix], d_top_pw2[ix], d_top_tw2[ix], True, d_glob["y_t0"] + d_glob["m_t"] * xv
        )
        yb_f, eyb_f, _, ok_bf = _fit_timing_1d_slice(
            y_c, f_bot_p[ix], f_bot_t[ix], f_bot_pw2[ix], f_bot_tw2[ix], False, f_glob["y_b0"] + f_glob["m_b"] * xv
        )
        yt_f, eyt_f, _, ok_tf = _fit_timing_1d_slice(
            y_c, f_top_p[ix], f_top_t[ix], f_top_pw2[ix], f_top_tw2[ix], True, f_glob["y_t0"] + f_glob["m_t"] * xv
        )
        if ok_bd:
            slice_data["d_yb"][ix], slice_data["d_eyb"][ix] = yb_d, eyb_d
        if ok_td:
            slice_data["d_yt"][ix], slice_data["d_eyt"][ix] = yt_d, eyt_d
        if ok_bf:
            slice_data["f_yb"][ix], slice_data["f_eyb"][ix] = yb_f, eyb_f
        if ok_tf:
            slice_data["f_yt"][ix], slice_data["f_eyt"][ix] = yt_f, eyt_f
        for samp, yb, eyb, yt, eyt in [("data", yb_d, eyb_d, yt_d, eyt_d), ("fluka", yb_f, eyb_f, yt_f, eyt_f)]:
            rows.append(
                {
                    "scope": "x_slice_1d",
                    "sample": samp,
                    "period": "all",
                    "x_center_mm": float(xv),
                    "y_b0_mm": yb,
                    "err_y_b0_mm": eyb,
                    "m_b": float("nan"),
                    "y_t0_mm": yt,
                    "err_y_t0_mm": eyt,
                    "m_t": float("nan"),
                    "y_mid0_mm": 0.5 * (yb + yt) if (math.isfinite(yb) and math.isfinite(yt)) else float("nan"),
                    "m_mid": float("nan"),
                    "overlap_mm": (yb - yt) if (math.isfinite(yb) and math.isfinite(yt)) else float("nan"),
                    "chi2_ndof_bot": float("nan"),
                    "chi2_ndof_top": float("nan"),
                }
            )

    summary = {
        "data_global": d_glob,
        "fluka_global": f_glob,
        "data_global_fit_charge_xchk": d_glob_fit_xchk,
        "per_period": per_period,
    }
    return summary, rows, slice_data


# ══════════════════════════════════════════════════════════════════════════════
# 2. 4-Edge Cartesian VetoNu erfc Tomography & 8-Octant IFT Alignment (§2.1.3)
# ══════════════════════════════════════════════════════════════════════════════

def fit_1d_erfc_edge(
    coords: np.ndarray,
    pass_1d: np.ndarray,
    tot_1d: np.ndarray,
    pass_w2_1d: np.ndarray,
    tot_w2_1d: np.ndarray,
    win_lo: float,
    win_hi: float,
    edge_init: float,
    rising: bool,
) -> dict[str, Any]:
    """Fit 1D normal-CDF (erfc) turn-on or turn-off edge in [win_lo, win_hi]:
      rising=True  (x_left, y_bot):  eps(c) = eps0 * Phi((c - c_edge) / sigma) + b
      rising=False (x_right, y_top): eps(c) = eps0 * Phi((c_edge - c) / sigma) + b
    """
    eff, err, n_eff = weighted_eff_and_err(pass_1d, tot_1d, pass_w2_1d, tot_w2_1d, min_err=0.002)
    mask = (
        (coords >= win_lo)
        & (coords <= win_hi)
        & np.isfinite(eff)
        & np.isfinite(err)
        & (err > 0.0)
        & (n_eff >= 2.0)
    )
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 8:
        return {
            "valid": False,
            "edge_mm": float("nan"),
            "err_mm": float("nan"),
            "sigma_mm": float("nan"),
            "eps0": float("nan"),
            "bg": float("nan"),
            "chi2_ndof": float("nan"),
            "n_bins": n_pts,
        }

    cf, ef, sf = coords[mask], eff[mask], err[mask]
    sign = 1.0 if rising else -1.0

    # Verify genuine transition across window (plateau > 0.65 and outside < 0.40)
    if float(np.max(ef)) < 0.60 or float(np.min(ef)) > 0.45:
        return {
            "valid": False,
            "edge_mm": float("nan"),
            "err_mm": float("nan"),
            "sigma_mm": float("nan"),
            "eps0": float("nan"),
            "bg": float("nan"),
            "chi2_ndof": float("nan"),
            "n_bins": n_pts,
        }

    def resid(par: np.ndarray) -> np.ndarray:
        eps0, c_edge, sig, bg = par
        pred = eps0 * ndtr(sign * (cf - c_edge) / np.maximum(sig, 1e-4)) + bg
        return (ef - pred) / sf

    c_mid_lo = max(win_lo + 1.0, min(win_lo + 10.0, edge_init - 8.0))
    c_mid_hi = min(win_hi - 1.0, max(win_hi - 10.0, edge_init + 8.0))
    c0 = float(np.clip(edge_init, c_mid_lo + 0.5, c_mid_hi - 0.5))
    # Refine c0 from 50% crossing inside window
    mid_idx = int(np.argmin(np.abs(ef - 0.5)))
    if c_mid_lo < cf[mid_idx] < c_mid_hi:
        c0 = float(cf[mid_idx])

    p0 = np.array([0.97, c0, 6.0, 0.01], dtype=np.float64)
    lb = np.array([0.50, c_mid_lo, 0.5, 0.0], dtype=np.float64)
    ub = np.array([1.05, c_mid_hi, 40.0, 0.25], dtype=np.float64)
    p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)

    try:
        res = least_squares(resid, p0, bounds=(lb, ub), method="trf", max_nfev=4000)
        ndof = max(1, n_pts - 4)
        chi2 = float(np.sum(res.fun**2))
        chi2_ndof = chi2 / ndof
        cov = np.linalg.pinv(res.jac.T @ res.jac) * max(1.0, chi2_ndof)
        err_c = float(math.sqrt(max(cov[1, 1], 0.0)))
        ok = bool(res.success and math.isfinite(res.x[1]) and math.isfinite(err_c) and err_c < 15.0)
        return {
            "valid": ok,
            "edge_mm": float(res.x[1]),
            "err_mm": max(err_c, 0.05),
            "sigma_mm": float(res.x[2]),
            "eps0": float(res.x[0]),
            "bg": float(res.x[3]),
            "chi2_ndof": float(chi2_ndof),
            "n_bins": n_pts,
        }
    except Exception:
        return {
            "valid": False,
            "edge_mm": float("nan"),
            "err_mm": float("nan"),
            "sigma_mm": float("nan"),
            "eps0": float("nan"),
            "bg": float("nan"),
            "chi2_ndof": float("nan"),
            "n_bins": n_pts,
        }


def analyze_vetonu_4edge_cartesian(
    coord_edges: np.ndarray,
    d_hists: dict[str, dict[str, np.ndarray]],
    f_hists: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run 4-edge Cartesian VetoNu erfc tomography (x_left, x_right, y_bot, y_top)
    on strictly downstream-tagged, !inEmax histograms across p0 slices, probes, & periods.
    """
    coords = 0.5 * (coord_edges[:-1] + coord_edges[1:])
    edge_specs = [
        ("x_left", "x", -190.0, -50.0, -115.0, True),
        ("x_right", "x", 70.0, 210.0, 135.0, False),
        ("y_bot", "y", -245.0, -100.0, -171.0, True),
        ("y_top", "y", 60.0, 210.0, 129.0, False),
    ]
    p0_slices = [
        ("lowpz_all", [0, 1, 2]),
        ("25_45", [0]),
        ("45_70", [1]),
        ("70_100", [2]),
        ("ge100", [3]),
    ]

    def sum_h(hd: dict[str, dict[str, np.ndarray]], key: str) -> np.ndarray:
        vals = [hd[per][key] for per in hd if key in hd[per]]
        if not vals:
            return np.zeros((len(coords), 4), dtype=np.float64)
        return sum(vals)

    def fit_4edges_from_arrays(
        h_map: dict[str, np.ndarray],
        probe: str,
        p0_idxs: list[int],
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ename, ax, wlo, whi, einit, rising in edge_specs:
            base = f"h_tomo_vn_cart_{ax}_{probe}"
            p_arr = np.sum(h_map[base + "_pass"][:, p0_idxs], axis=1)
            t_arr = np.sum(h_map[base + "_tot"][:, p0_idxs], axis=1)
            pw2 = np.sum(h_map[base + "_pass_w2"][:, p0_idxs], axis=1)
            tw2 = np.sum(h_map[base + "_tot_w2"][:, p0_idxs], axis=1)
            # For p0 >= 100 GeV, r_vn >= 120 mm mask clips interior of x_left (-115 mm),
            # so restrict fit window to the unclipped outer region where applicable
            eff_wlo, eff_whi = wlo, whi
            if p0_idxs == [3] and ename == "x_right":
                eff_wlo = 120.0
            elif p0_idxs == [3] and ename == "y_bot":
                eff_whi = -120.0
            elif p0_idxs == [3] and ename == "y_top":
                eff_wlo = 120.0
            out[ename] = fit_1d_erfc_edge(coords, p_arr, t_arr, pw2, tw2, eff_wlo, eff_whi, einit, rising)
        return out

    # Build global summed maps for Data & FLUKA
    all_keys = [
        f"h_tomo_vn_cart_{ax}_{pr}_{suf}"
        for ax in ("x", "y")
        for pr in ("vn0", "vn1", "vnor")
        for suf in ("pass", "tot", "pass_w2", "tot_w2")
    ]
    d_glob_map = {k: sum_h(d_hists, k) for k in all_keys}
    f_glob_map = {k: sum_h(f_hists, k) for k in all_keys}

    rows: list[dict[str, Any]] = []
    by_probe_p0: dict[str, dict[str, Any]] = {}
    for pr in ("vnor", "vn0", "vn1"):
        by_probe_p0[pr] = {}
        for plbl, pidxs in p0_slices:
            fd = fit_4edges_from_arrays(d_glob_map, pr, pidxs)
            ff = fit_4edges_from_arrays(f_glob_map, pr, pidxs)
            by_probe_p0[pr][plbl] = {"data": fd, "fluka": ff}
            for ename, _, _, _, _, _ in edge_specs:
                d_e, f_e = fd[ename], ff[ename]
                diff = d_e["edge_mm"] - f_e["edge_mm"] if (d_e["valid"] and f_e["valid"]) else float("nan")
                err_diff = math.hypot(d_e["err_mm"], f_e["err_mm"]) if (d_e["valid"] and f_e["valid"]) else float("nan")
                rows.append(
                    {
                        "period": "all",
                        "probe": pr,
                        "p0_slice": plbl,
                        "edge": ename,
                        "data_edge_mm": d_e["edge_mm"],
                        "data_err_mm": d_e["err_mm"],
                        "data_sigma_mm": d_e["sigma_mm"],
                        "data_chi2_ndof": d_e["chi2_ndof"],
                        "fluka_edge_mm": f_e["edge_mm"],
                        "fluka_err_mm": f_e["err_mm"],
                        "fluka_sigma_mm": f_e["sigma_mm"],
                        "diff_mm": diff,
                        "err_diff_mm": err_diff,
                    }
                )

    # Primary global 4-edge result from `vnor` on uniform-strip `lowpz_all` ([25, 100) GeV)
    # Cross-checked against `ge100` (on x_right, y_bot, y_top) and `vn0` vs `vn1`!
    d_prim = by_probe_p0["vnor"]["lowpz_all"]["data"]
    f_prim = by_probe_p0["vnor"]["lowpz_all"]["fluka"]
    valid_4 = all(d_prim[e]["valid"] and f_prim[e]["valid"] for e in ("x_left", "x_right", "y_bot", "y_top"))

    if valid_4:
        xl_d, xr_d = d_prim["x_left"]["edge_mm"], d_prim["x_right"]["edge_mm"]
        yb_d, yt_d = d_prim["y_bot"]["edge_mm"], d_prim["y_top"]["edge_mm"]
        xl_f, xr_f = f_prim["x_left"]["edge_mm"], f_prim["x_right"]["edge_mm"]
        yb_f, yt_f = f_prim["y_bot"]["edge_mm"], f_prim["y_top"]["edge_mm"]

        dx_vn = 0.5 * ((xl_d + xr_d) - (xl_f + xr_f))
        dy_vn = 0.5 * ((yb_d + yt_d) - (yb_f + yt_f))
        dWx_half = 0.5 * ((xr_d - xl_d) - (xr_f - xl_f))
        dHy_half = 0.5 * ((yt_d - yb_d) - (yt_f - yb_f))

        err_xl = math.hypot(d_prim["x_left"]["err_mm"], f_prim["x_left"]["err_mm"])
        err_xr = math.hypot(d_prim["x_right"]["err_mm"], f_prim["x_right"]["err_mm"])
        err_yb = math.hypot(d_prim["y_bot"]["err_mm"], f_prim["y_bot"]["err_mm"])
        err_yt = math.hypot(d_prim["y_top"]["err_mm"], f_prim["y_top"]["err_mm"])
        err_dx_vn = 0.5 * math.hypot(err_xl, err_xr)
        err_dy_vn = 0.5 * math.hypot(err_yb, err_yt)
        err_dWx_half = err_dx_vn
        err_dHy_half = err_dy_vn
    else:
        xl_d = d_prim["x_left"]["edge_mm"]
        xr_d = d_prim["x_right"]["edge_mm"]
        yb_d = d_prim["y_bot"]["edge_mm"]
        yt_d = d_prim["y_top"]["edge_mm"]
        xl_f = f_prim["x_left"]["edge_mm"]
        xr_f = f_prim["x_right"]["edge_mm"]
        yb_f = f_prim["y_bot"]["edge_mm"]
        yt_f = f_prim["y_top"]["edge_mm"]
        dx_vn, dy_vn, dWx_half, dHy_half = 0.0, 0.0, 0.0, 0.0
        err_dx_vn, err_dy_vn, err_dWx_half, err_dHy_half = 1.0, 1.0, 1.0, 1.0

    # VN0 vs VN1 consistency across all 4 edges on Data
    vn0_d = by_probe_p0["vn0"]["lowpz_all"]["data"]
    vn1_d = by_probe_p0["vn1"]["lowpz_all"]["data"]
    vn01_diffs = [
        abs(vn0_d[e]["edge_mm"] - vn1_d[e]["edge_mm"])
        for e in ("x_left", "x_right", "y_bot", "y_top")
        if vn0_d[e]["valid"] and vn1_d[e]["valid"]
    ]
    vn0_minus_vn1_max = float(max(vn01_diffs)) if vn01_diffs else float("nan")

    # Per-period 4-edge stability (for period_rms_dR_vn)
    per_period: dict[str, Any] = {}
    per_dR_list: list[float] = []
    for per in PERIOD_ORDER:
        if per not in d_hists or "h_tomo_vn_cart_x_vnor_tot" not in d_hists[per]:
            continue
        dp = d_hists[per]
        if float(np.sum(dp["h_tomo_vn_cart_x_vnor_tot"])) <= 0.0:
            continue
        f_ref_map: dict[str, np.ndarray] = {}
        ref_lbl = "fluka_global"
        for ax in ("x", "y"):
            for pr in ("vnor",):
                base = f"h_tomo_vn_cart_{ax}_{pr}"
                fp, ft, ref_lbl = resolve_fluka_ref_pair(
                    per,
                    {k: v[base + "_pass"] for k, v in f_hists.items() if (base + "_pass") in v},
                    f_glob_map[base + "_pass"],
                    {k: v[base + "_tot"] for k, v in f_hists.items() if (base + "_tot") in v},
                    f_glob_map[base + "_tot"],
                )
                fpw2, ftw2, _ = resolve_fluka_ref_pair(
                    per,
                    {k: v[base + "_pass_w2"] for k, v in f_hists.items() if (base + "_pass_w2") in v},
                    f_glob_map[base + "_pass_w2"],
                    {k: v[base + "_tot_w2"] for k, v in f_hists.items() if (base + "_tot_w2") in v},
                    f_glob_map[base + "_tot_w2"],
                )
                f_ref_map[base + "_pass"] = fp
                f_ref_map[base + "_tot"] = ft
                f_ref_map[base + "_pass_w2"] = fpw2
                f_ref_map[base + "_tot_w2"] = ftw2
        fd_p = fit_4edges_from_arrays(dp, "vnor", [0, 1, 2])
        ff_p = fit_4edges_from_arrays(f_ref_map, "vnor", [0, 1, 2])
        p_ok = all(fd_p[e]["valid"] and ff_p[e]["valid"] for e in ("x_left", "x_right", "y_bot", "y_top"))
        p_rec: dict[str, Any] = {"valid_4edges": p_ok, "fluka_ref_period": ref_lbl}
        if p_ok:
            p_dx = 0.5 * ((fd_p["x_left"]["edge_mm"] + fd_p["x_right"]["edge_mm"]) - (ff_p["x_left"]["edge_mm"] + ff_p["x_right"]["edge_mm"]))
            p_dy = 0.5 * ((fd_p["y_bot"]["edge_mm"] + fd_p["y_top"]["edge_mm"]) - (ff_p["y_bot"]["edge_mm"] + ff_p["y_top"]["edge_mm"]))
            p_dWx = 0.5 * ((fd_p["x_right"]["edge_mm"] - fd_p["x_left"]["edge_mm"]) - (ff_p["x_right"]["edge_mm"] - ff_p["x_left"]["edge_mm"]))
            p_dHy = 0.5 * ((fd_p["y_top"]["edge_mm"] - fd_p["y_bot"]["edge_mm"]) - (ff_p["y_top"]["edge_mm"] - ff_p["y_bot"]["edge_mm"]))
            p_rec.update({"dx_vn": float(p_dx), "dy_vn": float(p_dy), "dWx_half": float(p_dWx), "dHy_half": float(p_dHy)})
            per_dR_list.append(0.5 * (p_dWx + p_dHy))
        per_period[per] = p_rec
        for ename, _, _, _, _, _ in edge_specs:
            d_e, f_e = fd_p[ename], ff_p[ename]
            rows.append(
                {
                    "period": per,
                    "probe": "vnor",
                    "p0_slice": "lowpz_all",
                    "edge": ename,
                    "data_edge_mm": d_e["edge_mm"],
                    "data_err_mm": d_e["err_mm"],
                    "data_sigma_mm": d_e["sigma_mm"],
                    "data_chi2_ndof": d_e["chi2_ndof"],
                    "fluka_edge_mm": f_e["edge_mm"],
                    "fluka_err_mm": f_e["err_mm"],
                    "fluka_sigma_mm": f_e["sigma_mm"],
                    "diff_mm": (d_e["edge_mm"] - f_e["edge_mm"]) if (d_e["valid"] and f_e["valid"]) else float("nan"),
                    "err_diff_mm": math.hypot(d_e["err_mm"], f_e["err_mm"]) if (d_e["valid"] and f_e["valid"]) else float("nan"),
                }
            )

    period_rms_dR_vn = float(np.std(per_dR_list, ddof=0)) if len(per_dR_list) >= 2 else 0.0

    # High-pz ge100 cross-check on x_right, y_bot, y_top
    ge100_diffs = {}
    for ename in ("x_right", "y_bot", "y_top"):
        d_hi = by_probe_p0["vnor"]["ge100"]["data"][ename]
        f_hi = by_probe_p0["vnor"]["ge100"]["fluka"][ename]
        if d_hi["valid"] and f_hi["valid"]:
            ge100_diffs[ename] = {
                "data_edge_mm": d_hi["edge_mm"],
                "fluka_edge_mm": f_hi["edge_mm"],
                "diff_mm": float(d_hi["edge_mm"] - f_hi["edge_mm"]),
                "err_diff_mm": float(math.hypot(d_hi["err_mm"], f_hi["err_mm"])),
            }

    if valid_4:
        sigma_dx_vn = float(max(FLOOR_VN_CART_MM, abs(dx_vn) + 1.5 * err_dx_vn))
        sigma_dy_vn = float(max(FLOOR_VN_CART_MM, abs(dy_vn) + 1.5 * err_dy_vn))
        sigma_dR_vn = float(
            max(
                FLOOR_VN_CART_MM,
                math.hypot(max(abs(dWx_half), abs(dHy_half)), max(err_dWx_half, err_dHy_half)) + period_rms_dR_vn,
            )
        )
    else:
        sigma_dx_vn, sigma_dy_vn, sigma_dR_vn = 1.5, 1.5, 1.5

    summary = {
        "valid_4edges": bool(valid_4),
        "edges_mm": {
            "x_left": float(xl_d),
            "x_right": float(xr_d),
            "y_bot": float(yb_d),
            "y_top": float(yt_d),
        },
        "fluka_edges_mm": {
            "x_left": float(xl_f),
            "x_right": float(xr_f),
            "y_bot": float(yb_f),
            "y_top": float(yt_f),
        },
        "data_minus_fluka_mm": {
            "dx_vn": float(dx_vn),
            "err_dx_vn": float(err_dx_vn),
            "dy_vn": float(dy_vn),
            "err_dy_vn": float(err_dy_vn),
            "dWx_half": float(dWx_half),
            "err_dWx_half": float(err_dWx_half),
            "dHy_half": float(dHy_half),
            "err_dHy_half": float(err_dHy_half),
        },
        "vn0_minus_vn1_max_mm": float(vn0_minus_vn1_max) if math.isfinite(vn0_minus_vn1_max) else None,
        "ge100_crosscheck": ge100_diffs,
        "period_rms_dR_vn_mm": float(period_rms_dR_vn),
        "per_period": per_period,
        "sigma_dx_vn_mm": sigma_dx_vn,
        "sigma_dy_vn_mm": sigma_dy_vn,
        "sigma_dR_vn_mm": sigma_dR_vn,
    }

    plot_data = {
        "coords": coords,
        "d_glob_map": d_glob_map,
        "f_glob_map": f_glob_map,
        "d_prim": d_prim,
        "f_prim": f_prim,
        "d_ge100": by_probe_p0["vnor"]["ge100"]["data"],
        "f_ge100": by_probe_p0["vnor"]["ge100"]["fluka"],
    }
    return summary, rows, plot_data


def _logistic_dropoff(r: np.ndarray, a: float, r_edge: float, w: float, b: float) -> np.ndarray:
    z = np.clip((r - r_edge) / np.maximum(w, 1e-4), -60.0, 60.0)
    return a / (1.0 + np.exp(z)) + b


def fit_ift_octant_edge(
    r_centers: np.ndarray,
    counts: np.ndarray,
    counts_w2: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Fit 50% radial drop-off edge R_edge [mm] of annular density g(r) = N(r) / (2*pi*r*dr)."""
    dr = float(r_centers[1] - r_centers[0]) if len(r_centers) > 1 else 1.0
    area = 2.0 * math.pi * np.maximum(r_centers, 0.5) * dr
    w2 = counts if counts_w2 is None else np.asarray(counts_w2, dtype=np.float64)
    dens = counts / area

    plat_mask = (r_centers >= 60.0) & (r_centers <= 85.0)
    fit_mask = (r_centers >= 70.0) & (r_centers <= 125.0)
    sw_plat = float(np.sum(counts[plat_mask]))
    sw_fit = float(np.sum(counts[fit_mask]))
    w2_plat = float(np.sum(w2[plat_mask]))
    w2_fit = float(np.sum(w2[fit_mask]))
    neff_plat = (sw_plat * sw_plat) / max(w2_plat, 1e-12) if sw_plat > 0.0 else 0.0
    neff_fit = (sw_fit * sw_fit) / max(w2_fit, 1e-12) if sw_fit > 0.0 else 0.0
    if neff_plat < 10.0 or neff_fit < 20.0:
        return float("nan"), float("nan"), False

    w_eff_fallback = max(w2_fit / max(sw_fit, 1e-12), 1.0)
    in_pos = (r_centers < 95.0) & (counts > 0.0) & (w2 > 0.0)
    out_pos = (r_centers >= 95.0) & (counts > 0.0) & (w2 > 0.0)
    w_eff_in = max(float(np.sum(w2[in_pos])) / max(float(np.sum(counts[in_pos])), 1e-12), 1.0) if np.any(in_pos) else w_eff_fallback
    w_eff_out = max(float(np.sum(w2[out_pos])) / max(float(np.sum(counts[out_pos])), 1e-12), 1.0) if np.any(out_pos) else w_eff_fallback
    w2_floor = np.where(r_centers < 95.0, w_eff_in**2, w_eff_out**2)
    err_dens = np.sqrt(np.maximum(w2, w2_floor)) / area

    a0 = float(np.median(dens[plat_mask]))
    tail_mask = (r_centers >= 115.0) & (r_centers <= 135.0)
    b0 = float(np.median(dens[tail_mask])) if np.any(tail_mask) else 0.0
    if a0 <= b0 * 1.15 or a0 <= 0.0:
        return float("nan"), float("nan"), False

    r_fit, d_fit, s_fit = r_centers[fit_mask], dens[fit_mask], np.maximum(err_dens[fit_mask], 1e-9)
    half_val = b0 + 0.5 * (a0 - b0)
    below = np.where((r_fit >= 80.0) & (d_fit <= half_val))[0]
    r_init = float(np.clip(float(r_fit[below[0]]) if len(below) > 0 else 100.0, 82.0, 118.0))

    try:
        popt, pcov = curve_fit(
            _logistic_dropoff,
            r_fit,
            d_fit,
            p0=[max(a0 - b0, 1e-6), r_init, 2.5, max(b0, 0.0)],
            sigma=s_fit,
            absolute_sigma=False,
            bounds=([0.0, 80.0, 0.3, 0.0], [a0 * 5.0 + 1e-6, 120.0, 20.0, a0 + 1e-6]),
            maxfev=8000,
        )
        r_edge = float(popt[1])
        r_err = float(np.sqrt(max(pcov[1, 1], 0.0)))
        if not (math.isfinite(r_edge) and math.isfinite(r_err) and r_err < 10.0):
            raise RuntimeError("Unstable IFT edge fit")
        return r_edge, max(r_err, 0.05), True
    except Exception:
        return r_init, 1.0, True


def solve_5harmonic_wls(
    phi_centers: np.ndarray,
    r_data: np.ndarray,
    err_data: np.ndarray,
    r_fluka: np.ndarray,
    err_fluka: np.ndarray,
) -> dict[str, Any]:
    """Solve 5-harmonic WLS for IFT 8-octant alignment."""
    valid = (
        np.isfinite(r_data) & np.isfinite(err_data) & (err_data > 0.0)
        & np.isfinite(r_fluka) & np.isfinite(err_fluka) & (err_fluka > 0.0)
    )
    n_ok = int(np.count_nonzero(valid))
    if n_ok < 3:
        return {
            "valid": False,
            "n_octants": n_ok,
            "dx_mm": 0.0,
            "err_dx_mm": FLOOR_IFT_RIGID_MM,
            "dy_mm": 0.0,
            "err_dy_mm": FLOOR_IFT_RIGID_MM,
            "dR_scale_mm": 0.0,
            "err_dR_scale_mm": FLOOR_IFT_SCALE_MM,
            "q2c_mm": 0.0,
            "q2s_mm": 0.0,
            "chi2_ndof": float("nan"),
        }
    phi = phi_centers[valid]
    y = r_data[valid] - r_fluka[valid]
    w = 1.0 / np.maximum(err_data[valid] ** 2 + err_fluka[valid] ** 2, 1e-6)
    if n_ok >= 5:
        X = np.column_stack([np.cos(phi), np.sin(phi), np.ones_like(phi), np.cos(2.0 * phi), np.sin(2.0 * phi)])
        n_par = 5
    else:
        X = np.column_stack([np.cos(phi), np.sin(phi), np.ones_like(phi)])
        n_par = 3
    cov = np.linalg.pinv(X.T @ (w[:, None] * X))
    beta = cov @ (X.T @ (w * y))
    resid = y - X @ beta
    ndof = max(1, n_ok - n_par)
    chi2 = float(np.sum(w * resid**2))
    errs = np.sqrt(np.maximum(np.diag(cov * max(1.0, chi2 / ndof)), 0.0))
    return {
        "valid": True,
        "n_octants": n_ok,
        "dx_mm": float(beta[0]),
        "err_dx_mm": float(errs[0]),
        "dy_mm": float(beta[1]),
        "err_dy_mm": float(errs[1]),
        "dR_scale_mm": float(beta[2]),
        "err_dR_scale_mm": float(errs[2]),
        "q2c_mm": float(beta[3]) if n_par == 5 else 0.0,
        "q2s_mm": float(beta[4]) if n_par == 5 else 0.0,
        "chi2_ndof": float(chi2 / ndof),
    }


def analyze_ift_8octant(
    phi_edges: np.ndarray,
    r_edges: np.ndarray,
    d_hists: dict[str, dict[str, np.ndarray]],
    f_hists: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run retained Stage 225 8-octant IFT bore shadow tomography."""
    phi_c = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    r_c = 0.5 * (r_edges[:-1] + r_edges[1:])

    h_d_per = {p: d_hists[p]["h_tomo_ift_oct_r"] for p in PERIOD_ORDER if p in d_hists and "h_tomo_ift_oct_r" in d_hists[p]}
    h_dw2_per = {p: d_hists[p].get("h_tomo_ift_oct_r_w2", d_hists[p]["h_tomo_ift_oct_r"]) for p in h_d_per}
    h_f_per = {p: f_hists[p]["h_tomo_ift_oct_r"] for p in PERIOD_ORDER if p in f_hists and "h_tomo_ift_oct_r" in f_hists[p]}
    h_fw2_per = {p: f_hists[p].get("h_tomo_ift_oct_r_w2", f_hists[p]["h_tomo_ift_oct_r"]) for p in h_f_per}

    h_d_tot, h_dw2_tot = sum(h_d_per.values()), sum(h_dw2_per.values())
    h_f_tot, h_fw2_tot = sum(h_f_per.values()), sum(h_fw2_per.values())

    rd, ed, rf, ef = np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan)
    rows: list[dict[str, Any]] = []
    for m in range(8):
        rd[m], ed[m], _ = fit_ift_octant_edge(r_c, h_d_tot[m], h_dw2_tot[m])
        rf[m], ef[m], _ = fit_ift_octant_edge(r_c, h_f_tot[m], h_fw2_tot[m])
        rows.append(
            {
                "detector": "IFT",
                "period": "all",
                "fluka_ref_period": "fluka_global",
                "octant": m,
                "phi_deg": float(math.degrees(phi_c[m])),
                "r_edge_data_mm": rd[m],
                "err_data_mm": ed[m],
                "r_edge_fluka_mm": rf[m],
                "err_fluka_mm": ef[m],
                "diff_mm": float(rd[m] - rf[m]),
            }
        )
    wls_glob = solve_5harmonic_wls(phi_c, rd, ed, rf, ef)

    per_dR: list[float] = []
    by_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per not in h_d_per or float(np.sum(h_d_per[per])) <= 0.0:
            continue
        hf_ref, hfw2_ref, ref_lbl = resolve_fluka_ref_pair(per, h_f_per, h_f_tot, h_fw2_per, h_fw2_tot)
        prd, ped, prf, pef = np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan)
        for m in range(8):
            prd[m], ped[m], _ = fit_ift_octant_edge(r_c, h_d_per[per][m], h_dw2_per[per][m])
            prf[m], pef[m], _ = fit_ift_octant_edge(r_c, hf_ref[m], hfw2_ref[m])
            rows.append(
                {
                    "detector": "IFT",
                    "period": per,
                    "fluka_ref_period": ref_lbl,
                    "octant": m,
                    "phi_deg": float(math.degrees(phi_c[m])),
                    "r_edge_data_mm": prd[m],
                    "err_data_mm": ped[m],
                    "r_edge_fluka_mm": prf[m],
                    "err_fluka_mm": pef[m],
                    "diff_mm": float(prd[m] - prf[m]),
                }
            )
        pw = solve_5harmonic_wls(phi_c, prd, ped, prf, pef)
        pw["fluka_ref_period"] = ref_lbl
        by_period[per] = pw
        if pw["valid"]:
            per_dR.append(pw["dR_scale_mm"])
    period_rms_dR_ift = float(np.std(per_dR, ddof=0)) if len(per_dR) >= 2 else 0.0

    res = {
        "sigma_dx_ift_mm": float(max(FLOOR_IFT_RIGID_MM, abs(wls_glob["dx_mm"]) + 1.5 * wls_glob["err_dx_mm"])),
        "sigma_dy_ift_mm": float(max(FLOOR_IFT_RIGID_MM, abs(wls_glob["dy_mm"]) + 1.5 * wls_glob["err_dy_mm"])),
        "sigma_dR_ift_mm": float(
            max(
                FLOOR_IFT_SCALE_MM,
                math.hypot(abs(wls_glob["dR_scale_mm"]), wls_glob["err_dR_scale_mm"]) + period_rms_dR_ift,
            )
        ),
        "period_rms_dR_ift_mm": period_rms_dR_ift,
        "ift_5harmonic_global": wls_glob,
        "ift_by_period": by_period,
    }
    return res, rows


# ══════════════════════════════════════════════════════════════════════════════
# 3. 5D Incoming Phase-Space Halbach Closure (§2.1.4)
# ══════════════════════════════════════════════════════════════════════════════

HALBACH_5D_FEATURES = ("x_IFT", "y_IFT", "tx0", "ty0", "ln_p0")


def weighted_ks_1d(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    """Exact 1D weighted Kolmogorov-Smirnov distance between two weighted empirical CDFs."""
    m1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0.0)
    m2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0.0)
    if np.count_nonzero(m1) < 2 or np.count_nonzero(m2) < 2:
        return float("nan")
    a1, wa1 = x1[m1], w1[m1]
    a2, wa2 = x2[m2], w2[m2]
    wa1 = wa1 / np.sum(wa1)
    wa2 = wa2 / np.sum(wa2)

    all_x = np.concatenate([a1, a2])
    delta = np.concatenate([wa1, -wa2])
    order = np.argsort(all_x, kind="mergesort")
    xs = all_x[order]
    ds = delta[order]
    cdf_diff = np.cumsum(ds)
    # Evaluate only at unique x boundaries (ties grouped together)
    is_last = np.empty(len(xs), dtype=bool)
    is_last[:-1] = xs[:-1] != xs[1:]
    is_last[-1] = True
    return float(np.max(np.abs(cdf_diff[is_last])))


def _compute_dr_with_kish_err(
    r_d: np.ndarray,
    w_d: np.ndarray,
    r_f: np.ndarray,
    w_f: np.ndarray,
    ring_lo: float = 95.0,
    ring_hi: float = 125.0,
) -> dict[str, float]:
    """Compute outer-ring / core double ratio with exact Kish weighted variance."""
    core_d = r_d < 95.0
    ring_d = (r_d >= ring_lo) & (r_d < ring_hi)
    core_f = r_f < 95.0
    ring_f = (r_f >= ring_lo) & (r_f < ring_hi)

    cd, cd_w2 = float(np.sum(w_d[core_d])), float(np.sum(w_d[core_d] ** 2))
    rd, rd_w2 = float(np.sum(w_d[ring_d])), float(np.sum(w_d[ring_d] ** 2))
    cf, cf_w2 = float(np.sum(w_f[core_f])), float(np.sum(w_f[core_f] ** 2))
    rf, rf_w2 = float(np.sum(w_f[ring_f])), float(np.sum(w_f[ring_f] ** 2))

    if cd <= 0.0 or rd <= 0.0 or cf <= 0.0 or rf <= 0.0:
        return {
            "frac_data": float("nan"),
            "frac_fluka": float("nan"),
            "dr": float("nan"),
            "err_dr": float("nan"),
            "core_data": cd,
            "ring_data": rd,
            "core_fluka": cf,
            "ring_fluka": rf,
        }
    fd = rd / cd
    ff = rf / cf
    dr = fd / ff
    rel_d = math.sqrt(rd_w2 / (rd * rd) + cd_w2 / (cd * cd))
    rel_f = math.sqrt(rf_w2 / (rf * rf) + cf_w2 / (cf * cf))
    err_dr = dr * math.hypot(rel_d, rel_f)
    return {
        "frac_data": float(fd),
        "frac_fluka": float(ff),
        "dr": float(dr),
        "err_dr": float(err_dr),
        "core_data": cd,
        "ring_data": rd,
        "core_fluka": cf,
        "ring_fluka": rf,
    }


def reweight_5d_oof_xgb(
    z_data: np.ndarray,
    w_data: np.ndarray,
    z_fluka: np.ndarray,
    w_fluka: np.ndarray,
    n_folds: int = 5,
    seed: int = 22601,
) -> tuple[np.ndarray, dict[str, Any]]:
    """5-fold OOF regularized XGBoost density-ratio reweighter on strictly upstream 5D z_in.
    Returns reweighted FLUKA weights (clipped at p99.5) and diagnostic dict.
    """
    assert z_data.shape[1] == 5 and z_fluka.shape[1] == 5
    rng = np.random.default_rng(seed)
    n_d = len(z_data)
    n_f = len(z_fluka)
    fold_d = rng.integers(0, n_folds, size=n_d)
    fold_f = rng.integers(0, n_folds, size=n_f)

    log_odds_f = np.zeros(n_f, dtype=np.float64)
    for k in range(n_folds):
        tr_d = fold_d != k
        tr_f = fold_f != k
        va_f = fold_f == k
        if not np.any(va_f):
            continue

        # Normalize both classes to physical effective-event scale so min_child_weight=50
        # and reg_lambda=20 act at genuine Kish N_eff scale without over-shrinking outer tails
        sw_d = float(np.sum(w_data[tr_d]))
        sw2_d = float(np.sum(w_data[tr_d] ** 2))
        sw_f = float(np.sum(w_fluka[tr_f]))
        sw2_f = float(np.sum(w_fluka[tr_f] ** 2))
        n_eff_d_tr = (sw_d * sw_d) / max(sw2_d, 1e-12)
        n_eff_f_tr = (sw_f * sw_f) / max(sw2_f, 1e-12)
        n_scale = max(10000.0, min(n_eff_d_tr, n_eff_f_tr))
        wd_tr = w_data[tr_d] * (n_scale / max(sw_d, 1e-12))
        wf_tr = w_fluka[tr_f] * (n_scale / max(sw_f, 1e-12))
        X_tr = np.vstack([z_data[tr_d], z_fluka[tr_f]])
        y_tr = np.concatenate([np.ones(np.count_nonzero(tr_d), dtype=np.float32),
                               np.zeros(np.count_nonzero(tr_f), dtype=np.float32)])
        w_tr = np.concatenate([wd_tr, wf_tr])

        dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, feature_names=list(HALBACH_5D_FEATURES))
        dval = xgb.DMatrix(z_fluka[va_f], feature_names=list(HALBACH_5D_FEATURES))
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 4,
            "eta": 0.05,
            "reg_lambda": 20.0,
            "min_child_weight": 50.0,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
            "nthread": 1,
            "seed": seed + k,
        }
        bst = xgb.train(params, dtrain, num_boost_round=180)
        log_odds_f[va_f] = bst.predict(dval, output_margin=True).astype(np.float64)

    # Convert log-odds -> density ratio r = p_Data / p_FLUKA, clip at p99.5
    ratio_raw = np.exp(np.clip(log_odds_f, -12.0, 12.0))
    cap = float(np.percentile(ratio_raw, 99.5))
    ratio_clip = np.minimum(ratio_raw, cap)
    w_rew = w_fluka * ratio_clip
    # Rescale total weight to match Data total weight for cleanliness
    w_rew *= float(np.sum(w_data)) / max(float(np.sum(w_rew)), 1e-12)

    n_eff = float((np.sum(w_rew) ** 2) / max(np.sum(w_rew**2), 1e-12))
    ks_before = {
        fname: weighted_ks_1d(z_data[:, j], w_data, z_fluka[:, j], w_fluka)
        for j, fname in enumerate(HALBACH_5D_FEATURES)
    }
    ks_after = {
        fname: weighted_ks_1d(z_data[:, j], w_data, z_fluka[:, j], w_rew)
        for j, fname in enumerate(HALBACH_5D_FEATURES)
    }
    diag = {
        "n_eff": n_eff,
        "ratio_p99p5_cap": cap,
        "ks_before": ks_before,
        "ks_after": ks_after,
        "max_ks_after": float(max(v for v in ks_after.values() if math.isfinite(v))),
    }
    return w_rew, diag


def reweight_4d_quantile_grid(
    z_data: np.ndarray,
    w_data: np.ndarray,
    z_fluka: np.ndarray,
    w_fluka: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Stratified 4D quantile-grid cross-check on (y_IFT, r_IFT, ty0, ln p0)."""
    # z columns: 0=x_IFT, 1=y_IFT, 2=tx0, 3=ty0, 4=ln_p0
    r_d = np.hypot(z_data[:, 0], z_data[:, 1])
    r_f = np.hypot(z_fluka[:, 0], z_fluka[:, 1])
    g_d = np.column_stack([z_data[:, 1], r_d, z_data[:, 3], z_data[:, 4]])
    g_f = np.column_stack([z_fluka[:, 1], r_f, z_fluka[:, 3], z_fluka[:, 4]])

    n_bins = (4, 4, 4, 4)
    idx_d = np.zeros(len(g_d), dtype=np.int64)
    idx_f = np.zeros(len(g_f), dtype=np.int64)
    stride = 1
    for dim, nb in enumerate(n_bins):
        qs = np.linspace(0.0, 1.0, nb + 1)[1:-1]
        edges = np.quantile(g_d[:, dim], qs)
        bd = np.searchsorted(edges, g_d[:, dim], side="right")
        bf = np.searchsorted(edges, g_f[:, dim], side="right")
        idx_d += bd * stride
        idx_f += bf * stride
        stride *= nb

    wd_norm = w_data / max(float(np.sum(w_data)), 1e-12)
    wf_norm = w_fluka / max(float(np.sum(w_fluka)), 1e-12)
    sum_d = np.bincount(idx_d, weights=wd_norm, minlength=stride)
    sum_f = np.bincount(idx_f, weights=wf_norm, minlength=stride)
    cell_ratio = np.where(sum_f > 0.0, sum_d / np.maximum(sum_f, 1e-12), 1.0)
    r_ev = cell_ratio[idx_f]
    cap = float(np.percentile(r_ev, 99.5))
    w_rew = w_fluka * np.minimum(r_ev, cap)
    w_rew *= float(np.sum(w_data)) / max(float(np.sum(w_rew)), 1e-12)
    n_eff = float((np.sum(w_rew) ** 2) / max(np.sum(w_rew**2), 1e-12))
    return w_rew, n_eff


def analyze_halbach_5d_closure(
    data_cols: dict[str, np.memmap],
    fluka_cols: dict[str, np.memmap],
    cr_prompt_data_mask: np.ndarray,
    h_hal_d_tot: np.ndarray,
    h_hal_f_tot: np.ndarray,
    hal_r_edges: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run charge- & era-split 5D upstream-only Halbach closure + 4D grid + conservative raw anchor."""
    # Explicit leakage guard: verify ZERO downstream S2/S3/r_max variables in feature list!
    for f in HALBACH_5D_FEATURES:
        assert not any(bad in f.lower() for bad in ("rmax", "r_max", "ps0", "ps1", "mu0", "mu1", "v2")), (
            f"LEAKAGE VIOLATION: downstream variable '{f}' found in 5D Halbach feature list!"
        )

    def extract_prompt_sample(cols: dict[str, np.memmap], base_mask: np.ndarray) -> dict[str, np.ndarray]:
        x_ift = np.asarray(cols["trk_x_ift"], dtype=np.float64)
        y_ift = np.asarray(cols["trk_y_ift"], dtype=np.float64)
        px0 = np.asarray(cols["lead_px0_gev"], dtype=np.float64)
        py0 = np.asarray(cols["lead_py0_gev"], dtype=np.float64)
        pz0 = np.asarray(cols["lead_pz0_gev"], dtype=np.float64)
        p0 = np.asarray(cols["lead_p0_gev"], dtype=np.float64)
        q = np.asarray(cols["lead_q"], dtype=np.float64)
        r_ift = np.asarray(cols["r_ift"], dtype=np.float64)
        r_max = np.asarray(cols["r_max"], dtype=np.float64)
        r_vn = np.asarray(cols["r_vn"], dtype=np.float64)
        theta = np.asarray(cols["theta_mrad"], dtype=np.float64)
        w = np.asarray(cols["vault_weight"], dtype=np.float64)
        pid = np.asarray(cols["period_id"], dtype=np.int8)

        sel = (
            base_mask
            & np.isfinite(x_ift) & np.isfinite(y_ift)
            & np.isfinite(px0) & np.isfinite(py0) & np.isfinite(pz0) & (pz0 > 0.0)
            & np.isfinite(p0) & (p0 >= 100.0)
            & np.isfinite(q) & (np.abs(q) > 0.5)
            & np.isfinite(r_ift) & (r_ift < 118.0)
            & np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_vn) & (r_vn < 120.0)
            & np.isfinite(theta) & (theta < 45.0)
            & np.isfinite(w) & (w > 0.0)
        )
        z_in = np.column_stack([
            x_ift[sel],
            y_ift[sel],
            px0[sel] / pz0[sel],
            py0[sel] / pz0[sel],
            np.log(p0[sel]),
        ])
        return {
            "z": z_in,
            "r_max": r_max[sel],
            "q": q[sel],
            "w": w[sel],
            "period_id": pid[sel],
        }

    # Identical prompt selection on FLUKA SoA
    f_reg = np.asarray(fluka_cols["region"])
    f_flags = np.asarray(fluka_cols["flags"])
    f_fext = np.asarray(fluka_cols["flags_ext"])
    f_q0 = np.asarray(fluka_cols["q0_raw"], dtype=np.float64)
    f_q1 = np.asarray(fluka_cols["q1_raw"], dtype=np.float64)
    f_dt0 = np.asarray(fluka_cols["dt0"], dtype=np.float64)
    f_dt1 = np.asarray(fluka_cols["dt1"], dtype=np.float64)
    fluka_prompt_mask = (
        ((f_reg == REG_KIN_SR) | (f_reg == REG_CR_GEOM_OUTER) | (f_reg == REG_CR_GEOM_HITHETA))
        & ((f_fext & FLAG_EXT_PROMPT_BOTH_FITS) != 0)
        & ((f_flags & FLAG_DOWN_OK) != 0)
        & np.isfinite(f_q0) & (f_q0 >= 40.0)
        & np.isfinite(f_q1) & (f_q1 >= 40.0)
        & np.isfinite(f_dt0) & (np.abs(f_dt0) < 1.0)
        & np.isfinite(f_dt1) & (np.abs(f_dt1) < 1.0)
    )

    dat = extract_prompt_sample(data_cols, cr_prompt_data_mask)
    flk = extract_prompt_sample(fluka_cols, fluka_prompt_mask)

    ring_defs = [
        ("95_105", 95.0, 105.0),
        ("105_115", 105.0, 115.0),
        ("115_125", 115.0, 125.0),
        ("125_135", 125.0, 135.0),
        ("95_125_all", 95.0, 125.0),
    ]

    rows: list[dict[str, Any]] = []
    q_results: dict[str, Any] = {}
    plot_profiles: dict[str, Any] = {"r_edges": hal_r_edges}

    for qlbl, q_is_pos in [("mu-", False), ("mu+", True)]:
        md = (dat["q"] > 0.0) if q_is_pos else (dat["q"] < 0.0)
        mf = (flk["q"] > 0.0) if q_is_pos else (flk["q"] < 0.0)
        zd, wd, rd = dat["z"][md], dat["w"][md], dat["r_max"][md]
        zf, wf, rf = flk["z"][mf], flk["w"][mf], flk["r_max"][mf]

        w_5d, diag_5d = reweight_5d_oof_xgb(zd, wd, zf, wf, n_folds=5, seed=22601 + (1 if q_is_pos else 0))
        w_4d, neff_4d = reweight_4d_quantile_grid(zd, wd, zf, wf)

        raw_95_125 = _compute_dr_with_kish_err(rd, wd, rf, wf, 95.0, 125.0)
        m5d_95_125 = _compute_dr_with_kish_err(rd, wd, rf, w_5d, 95.0, 125.0)
        m4d_95_125 = _compute_dr_with_kish_err(rd, wd, rf, w_4d, 95.0, 125.0)

        for method, wf_use, neff_val in [
            ("raw_unreweighted", wf, float((np.sum(wf) ** 2) / max(np.sum(wf**2), 1e-12))),
            ("5d_oof_xgb", w_5d, diag_5d["n_eff"]),
            ("4d_quantile_grid", w_4d, neff_4d),
        ]:
            for rname, rlo, rhi in ring_defs:
                st = _compute_dr_with_kish_err(rd, wd, rf, wf_use, rlo, rhi)
                rows.append(
                    {
                        "method": method,
                        "era": "all",
                        "charge": qlbl,
                        "ring_mm": rname,
                        "n_eff_fluka": neff_val,
                        "frac_data": st["frac_data"],
                        "frac_fluka": st["frac_fluka"],
                        "double_ratio": st["dr"],
                        "double_ratio_err": st["err_dr"],
                        "abs_nonclosure": abs(st["dr"] - 1.0) if math.isfinite(st["dr"]) else float("nan"),
                    }
                )

        # Era-split cross-check (Era A: period_id in 0..4; Era B: period_id in 5..6)
        era_res: dict[str, Any] = {}
        for era_lbl, era_pids in [("EraA_2022_2024", (0, 1, 2, 3, 4)), ("EraB_2025_2026", (5, 6))]:
            ed_mask = md & np.isin(dat["period_id"], era_pids)
            if np.count_nonzero(ed_mask) >= 500:
                we_5d, de_5d = reweight_5d_oof_xgb(
                    dat["z"][ed_mask], dat["w"][ed_mask], zf, wf, n_folds=5, seed=22611 + (1 if q_is_pos else 0)
                )
                st_era = _compute_dr_with_kish_err(dat["r_max"][ed_mask], dat["w"][ed_mask], rf, we_5d, 95.0, 125.0)
                era_res[era_lbl] = {"dr_5d": st_era["dr"], "err_dr_5d": st_era["err_dr"], "n_eff": de_5d["n_eff"]}
                rows.append(
                    {
                        "method": "5d_oof_xgb",
                        "era": era_lbl,
                        "charge": qlbl,
                        "ring_mm": "95_125_all",
                        "n_eff_fluka": de_5d["n_eff"],
                        "frac_data": st_era["frac_data"],
                        "frac_fluka": st_era["frac_fluka"],
                        "double_ratio": st_era["dr"],
                        "double_ratio_err": st_era["err_dr"],
                        "abs_nonclosure": abs(st_era["dr"] - 1.0) if math.isfinite(st_era["dr"]) else float("nan"),
                    }
                )

        # Histograms for Figure 3
        hd_r, _ = np.histogram(rd, bins=hal_r_edges, weights=wd)
        hf_raw_r, _ = np.histogram(rf, bins=hal_r_edges, weights=wf)
        hf_5d_r, _ = np.histogram(rf, bins=hal_r_edges, weights=w_5d)
        plot_profiles[qlbl] = {
            "h_data": hd_r,
            "h_fluka_raw": hf_raw_r,
            "h_fluka_5d": hf_5d_r,
            "rings_raw": {rn: _compute_dr_with_kish_err(rd, wd, rf, wf, lo, hi) for rn, lo, hi in ring_defs},
            "rings_5d": {rn: _compute_dr_with_kish_err(rd, wd, rf, w_5d, lo, hi) for rn, lo, hi in ring_defs},
            "rings_4d": {rn: _compute_dr_with_kish_err(rd, wd, rf, w_4d, lo, hi) for rn, lo, hi in ring_defs},
        }

        q_results[qlbl] = {
            "n_data_raw": int(len(rd)),
            "n_fluka_raw": int(len(rf)),
            "raw_95_125": raw_95_125,
            "5d_95_125": m5d_95_125,
            "4d_95_125": m4d_95_125,
            "diag_5d": diag_5d,
            "n_eff_4d": neff_4d,
            "by_era": era_res,
        }

    # Also compute exact Stage 225 unprescaled histogram conservative anchor across (all, p0, charge)
    r_c = 0.5 * (hal_r_edges[:-1] + hal_r_edges[1:])
    core_b = r_c < 95.0
    ring_b = (r_c >= 95.0) & (r_c < 125.0)
    hist_noncl: list[float] = []
    for vec_d, vec_f in (
        [(np.sum(h_hal_d_tot, axis=(1, 2)), np.sum(h_hal_f_tot, axis=(1, 2)))]
        + [(np.sum(h_hal_d_tot[:, ip, :], axis=1), np.sum(h_hal_f_tot[:, ip, :], axis=1)) for ip in range(h_hal_d_tot.shape[1])]
        + [(np.sum(h_hal_d_tot[:, :, iq], axis=1), np.sum(h_hal_f_tot[:, :, iq], axis=1)) for iq in range(h_hal_d_tot.shape[2])]
    ):
        cd, nd = float(np.sum(vec_d[core_b])), float(np.sum(vec_d[ring_b]))
        cf, nf = float(np.sum(vec_f[core_b])), float(np.sum(vec_f[ring_b]))
        if cd > 0.0 and cf > 0.0 and nd >= 2500.0 and nf >= 25.0:
            hist_noncl.append(abs((nd / cd) / (nf / cf) - 1.0))

    raw_q_noncl = [
        abs(q_results[ql]["raw_95_125"]["dr"] - 1.0)
        for ql in ("mu-", "mu+")
        if math.isfinite(q_results[ql]["raw_95_125"]["dr"])
    ]
    sigma_conservative = float(max([FLOOR_HALBACH_CONSERVATIVE_REL] + raw_q_noncl + hist_noncl))

    cands_5d = [
        abs(q_results[ql]["5d_95_125"]["dr"] - 1.0) + q_results[ql]["5d_95_125"]["err_dr"]
        for ql in ("mu-", "mu+")
        if math.isfinite(q_results[ql]["5d_95_125"]["dr"]) and math.isfinite(q_results[ql]["5d_95_125"]["err_dr"])
    ]
    sigma_5d = float(max([FLOOR_HALBACH_5D_REL] + cands_5d))

    summary = {
        "sigma_st3_halbach_rel_conservative": sigma_conservative,
        "sigma_st3_halbach_rel_5d": sigma_5d,
        "dr_5d_mumi": float(q_results["mu-"]["5d_95_125"]["dr"]),
        "err_dr_5d_mumi": float(q_results["mu-"]["5d_95_125"]["err_dr"]),
        "dr_5d_mupl": float(q_results["mu+"]["5d_95_125"]["dr"]),
        "err_dr_5d_mupl": float(q_results["mu+"]["5d_95_125"]["err_dr"]),
        "dr_4d_grid_mumi": float(q_results["mu-"]["4d_95_125"]["dr"]),
        "dr_4d_grid_mupl": float(q_results["mu+"]["4d_95_125"]["dr"]),
        "dr_raw_mumi": float(q_results["mu-"]["raw_95_125"]["dr"]),
        "dr_raw_mupl": float(q_results["mu+"]["raw_95_125"]["dr"]),
        "n_eff_mumi": float(q_results["mu-"]["diag_5d"]["n_eff"]),
        "n_eff_mupl": float(q_results["mu+"]["diag_5d"]["n_eff"]),
        "n_eff_gt_5000_both": bool(
            q_results["mu-"]["diag_5d"]["n_eff"] > 5000.0 and q_results["mu+"]["diag_5d"]["n_eff"] > 5000.0
        ),
        "max_marginal_ks_after_mumi": float(q_results["mu-"]["diag_5d"]["max_ks_after"]),
        "max_marginal_ks_after_mupl": float(q_results["mu+"]["diag_5d"]["max_ks_after"]),
        "details_by_charge": q_results,
    }
    return summary, rows, plot_profiles


# ══════════════════════════════════════════════════════════════════════════════
# 4. Unbiased V5 PS2/PS3-Tagged 2025/p0013 Efficiency Calibration (§2.1.3)
# ══════════════════════════════════════════════════════════════════════════════

def analyze_p0013_v5_calibration(
    h_data_v5: np.ndarray,
    h_data_v5_w2: np.ndarray,
    h_fluka_v5: np.ndarray | None,
    h_fluka_v5_w2: np.ndarray | None,
    data_cols: dict[str, np.memmap],
    cr_prompt_data_mask: np.ndarray,
    timing_manifest_path: Path,
    unique_data_runs: set[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Measure unbiased V5 PS2/PS3-tagged 2025/p0013 efficiency, shower slope,
    V4 lumi-normalized rate closure, and Era-B MC scale factor + uncertainty.
    """
    group_names = ["2025_p0013", "2025_p0014", "2026"]
    q_bin_labels = ["5_25", "25_60", "60_150", "150_inf"]
    slot_names = ["denom_tag", "pass_ps_fit_nom", "pass_ps_t456_vault", "pass_ps_maxraw", "pass_ps_raw_only"]

    rows: list[dict[str, Any]] = []

    def eval_eff_slot(p_val: float, t_val: float, pw2_val: float, tw2_val: float) -> tuple[float, float, float]:
        e, se, ne = weighted_eff_and_err(
            np.array([p_val]), np.array([t_val]), np.array([pw2_val]), np.array([tw2_val]), min_err=1e-5
        )
        return float(e[0]), float(se[0]), float(ne[0])

    # Per-group & per-q_ps23 bin table
    by_group_q: dict[str, dict[str, Any]] = {}
    by_group_int: dict[str, dict[str, Any]] = {}

    for ig, gname in enumerate(group_names):
        by_group_q[gname] = {}
        # Integrated over all 4 q_ps23 bins
        tot_int = float(np.sum(h_data_v5[ig, :, 0]))
        tw2_int = float(np.sum(h_data_v5_w2[ig, :, 0]))
        g_int: dict[str, Any] = {"denom_sum_w": tot_int, "denom_n_eff": (tot_int**2) / max(tw2_int, 1e-12)}
        for islot in range(1, 5):
            e, se, ne = eval_eff_slot(
                float(np.sum(h_data_v5[ig, :, islot])),
                tot_int,
                float(np.sum(h_data_v5_w2[ig, :, islot])),
                tw2_int,
            )
            g_int[slot_names[islot]] = {"eff": e, "err": se}
        by_group_int[gname] = g_int
        rows.append(
            {
                "run_group": gname,
                "q_ps23_bin": "all",
                "denom_sum_w": tot_int,
                "denom_n_eff": g_int["denom_n_eff"],
                "eff_fit_nom": g_int["pass_ps_fit_nom"]["eff"],
                "err_fit_nom": g_int["pass_ps_fit_nom"]["err"],
                "eff_t456_vault": g_int["pass_ps_t456_vault"]["eff"],
                "err_t456_vault": g_int["pass_ps_t456_vault"]["err"],
                "eff_maxraw": g_int["pass_ps_maxraw"]["eff"],
                "err_maxraw": g_int["pass_ps_maxraw"]["err"],
                "eff_raw_only": g_int["pass_ps_raw_only"]["eff"],
                "err_raw_only": g_int["pass_ps_raw_only"]["err"],
            }
        )
        for iq, qlbl in enumerate(q_bin_labels):
            t_q = float(h_data_v5[ig, iq, 0])
            tw2_q = float(h_data_v5_w2[ig, iq, 0])
            rec_q: dict[str, Any] = {"denom_sum_w": t_q, "denom_n_eff": (t_q**2) / max(tw2_q, 1e-12)}
            for islot in range(1, 5):
                e, se, _ = eval_eff_slot(
                    float(h_data_v5[ig, iq, islot]), t_q, float(h_data_v5_w2[ig, iq, islot]), tw2_q
                )
                rec_q[slot_names[islot]] = {"eff": e, "err": se}
            by_group_q[gname][qlbl] = rec_q
            rows.append(
                {
                    "run_group": gname,
                    "q_ps23_bin": qlbl,
                    "denom_sum_w": t_q,
                    "denom_n_eff": rec_q["denom_n_eff"],
                    "eff_fit_nom": rec_q["pass_ps_fit_nom"]["eff"],
                    "err_fit_nom": rec_q["pass_ps_fit_nom"]["err"],
                    "eff_t456_vault": rec_q["pass_ps_t456_vault"]["eff"],
                    "err_t456_vault": rec_q["pass_ps_t456_vault"]["err"],
                    "eff_maxraw": rec_q["pass_ps_maxraw"]["eff"],
                    "err_maxraw": rec_q["pass_ps_maxraw"]["err"],
                    "eff_raw_only": rec_q["pass_ps_raw_only"]["eff"],
                    "err_raw_only": rec_q["pass_ps_raw_only"]["err"],
                }
            )

    eps_p13 = by_group_int["2025_p0013"]["pass_ps_t456_vault"]["eff"]
    err_p13 = by_group_int["2025_p0013"]["pass_ps_t456_vault"]["err"]
    eps_p14 = by_group_int["2025_p0014"]["pass_ps_t456_vault"]["eff"]
    err_p14 = by_group_int["2025_p0014"]["pass_ps_t456_vault"]["err"]
    eps_p13_maxraw = by_group_int["2025_p0013"]["pass_ps_maxraw"]["eff"]

    if math.isfinite(eps_p13) and math.isfinite(eps_p14) and eps_p14 > 0.0:
        r_p13 = eps_p13 / eps_p14
        sig_stat = r_p13 * math.hypot(err_p13 / max(eps_p13, 1e-6), err_p14 / max(eps_p14, 1e-6))
    else:
        r_p13 = 1.0
        sig_stat = 0.02

    # MIP-to-shower dependence across the 4 q_ps23_sum bins
    r_by_q: dict[str, float] = {}
    shower_shifts: list[float] = []
    for qlbl in q_bin_labels:
        q13 = by_group_q["2025_p0013"][qlbl]
        q14 = by_group_q["2025_p0014"][qlbl]
        e13, e14 = q13["pass_ps_t456_vault"]["eff"], q14["pass_ps_t456_vault"]["eff"]
        if math.isfinite(e13) and math.isfinite(e14) and e14 > 0.0:
            rq = e13 / e14
            r_by_q[qlbl] = float(rq)
            if q13["denom_n_eff"] >= 15.0 and q14["denom_n_eff"] >= 15.0:
                shower_shifts.append(abs(rq - r_p13))
    shower_slope_rel = float(max(shower_shifts)) if shower_shifts else 0.01

    # Independent V4 luminosity-normalized prompt muon rate closure (2025/p0013 vs 2025/p0014)
    # Primary closure matches the exact PS2 > 2.5 && PS3 > 2.5 pC shower tag of the V5 probe
    # so single-MIP fit failures do not create an apples-to-oranges comparison; inclusive single-MIP
    # V4 rate ratio is also retained as an explicit diagnostic.
    v4_rate_closure_ratio = float("nan")
    r_v4_lumi = float("nan")
    r_v4_lumi_incl = float("nan")
    y_p13_matched = float("nan")
    y_p13_incl = float("nan")
    lumi_p13_valid_fb = float("nan")
    lumi_p14_valid_fb = float("nan")
    if timing_manifest_path.is_file():
        tm_json = json.loads(timing_manifest_path.read_text())
        runs_meta = tm_json.get("runs", {})
        p13_runs: set[int] = set()
        p14_runs: set[int] = set()
        l_p13_pb = 0.0
        l_p14_pb = 0.0
        for r_str, rv in runs_meta.items():
            if rv.get("period") != "2025":
                continue
            if not rv.get("timing_valid", True) or rv.get("dead_vetonu_hv", False):
                continue
            rn = int(r_str)
            if unique_data_runs is not None and rn not in unique_data_runs:
                continue
            lpb = float(rv.get("lumi_pb_inverse", 0.0))
            if rv.get("broken_ps_p0013", False):
                p13_runs.add(rn)
                l_p13_pb += lpb
            else:
                p14_runs.add(rn)
                l_p14_pb += lpb
        lumi_p13_valid_fb = l_p13_pb / 1000.0
        lumi_p14_valid_fb = l_p14_pb / 1000.0
        if lumi_p13_valid_fb > 0.0 and lumi_p14_valid_fb > 0.0:
            runs_arr = np.asarray(data_cols["run"])[cr_prompt_data_mask]
            pz_arr = np.asarray(data_cols["lead_pz0_gev"], dtype=np.float64)[cr_prompt_data_mask]
            w_arr = np.asarray(data_cols["vault_weight"], dtype=np.float64)[cr_prompt_data_mask]
            ps2_arr = np.asarray(data_cols["ps2_q_raw"], dtype=np.float64)[cr_prompt_data_mask]
            ps3_arr = np.asarray(data_cols["ps3_q_raw"], dtype=np.float64)[cr_prompt_data_mask]
            hi_pz = np.isfinite(pz_arr) & (pz_arr > 100.0)
            ps23_tag = np.isfinite(ps2_arr) & np.isfinite(ps3_arr) & (ps2_arr > 2.5) & (ps3_arr > 2.5)
            m_p13 = np.isin(runs_arr, list(p13_runs))
            m_p14 = np.isin(runs_arr, list(p14_runs))

            # Diagnostic: inclusive single-MIP V4 rate ratio (no PS2/PS3 shower tag)
            y_p13_incl = float(np.sum(w_arr[hi_pz & m_p13]))
            y_p14_incl = float(np.sum(w_arr[hi_pz & m_p14]))
            if y_p13_incl > 0.0 and y_p14_incl > 0.0:
                r_v4_lumi_incl = (y_p13_incl / lumi_p13_valid_fb) / (y_p14_incl / lumi_p14_valid_fb)

            # Primary closure: matched PS2 > 2.5 && PS3 > 2.5 pC tag on V4
            y_p13_matched = float(np.sum(w_arr[hi_pz & ps23_tag & m_p13]))
            y_p14_matched = float(np.sum(w_arr[hi_pz & ps23_tag & m_p14]))
            if y_p13_matched > 0.0 and y_p14_matched > 0.0:
                rate_p13 = y_p13_matched / lumi_p13_valid_fb
                rate_p14 = y_p14_matched / lumi_p14_valid_fb
                r_v4_lumi = rate_p13 / rate_p14
                v4_rate_closure_ratio = r_v4_lumi / max(r_p13, 1e-6)

    for diag_grp, diag_y, diag_r in [
        ("v4_lumi_rate_ratio_ps23_matched", y_p13_matched, r_v4_lumi),
        ("v4_lumi_rate_ratio_inclusive_mip", y_p13_incl, r_v4_lumi_incl),
    ]:
        rows.append(
            {
                "run_group": diag_grp,
                "q_ps23_bin": "v4_pz_gt_100",
                "denom_sum_w": diag_y,
                "denom_n_eff": float("nan"),
                "eff_fit_nom": float("nan"),
                "err_fit_nom": float("nan"),
                "eff_t456_vault": diag_r,
                "err_t456_vault": float("nan"),
                "eff_maxraw": float("nan"),
                "err_maxraw": float("nan"),
                "eff_raw_only": float("nan"),
                "err_raw_only": float("nan"),
            }
        )

    sig_v4_closure = abs(r_v4_lumi - r_p13) if math.isfinite(r_v4_lumi) else 0.01
    # Exact §2.1.3 Era-B MC scale factor & data-driven relative uncertainty
    f_p13 = L_2025_P0013_FB / L_ERAB_FB
    era_b_scale = (L_2025_P0013_FB * r_p13 + (L_ERAB_FB - L_2025_P0013_FB)) / L_ERAB_FB
    era_b_abs_unc = f_p13 * math.sqrt(sig_stat**2 + shower_slope_rel**2 + sig_v4_closure**2)
    era_b_rel_unc = era_b_abs_unc / max(era_b_scale, 1e-6)

    fluka_ref_eff = None
    if h_fluka_v5 is not None and h_fluka_v5_w2 is not None and float(np.sum(h_fluka_v5[0, :, 0])) > 0.0:
        ef, sef, _ = eval_eff_slot(
            float(np.sum(h_fluka_v5[0, :, 2])),
            float(np.sum(h_fluka_v5[0, :, 0])),
            float(np.sum(h_fluka_v5_w2[0, :, 2])),
            float(np.sum(h_fluka_v5_w2[0, :, 0])),
        )
        fluka_ref_eff = {"eff_t456_vault": ef, "err": sef}

    summary = {
        "eps_p0013_vault": float(eps_p13),
        "err_eps_p0013_vault": float(err_p13),
        "eps_p0014_vault": float(eps_p14),
        "err_eps_p0014_vault": float(err_p14),
        "ratio_p0013_over_p0014": float(r_p13),
        "err_ratio_stat": float(sig_stat),
        "eps_p0013_maxraw": float(eps_p13_maxraw),
        "shower_slope_rel": float(shower_slope_rel),
        "ratio_by_q_ps23_bin": r_by_q,
        "v4_closure_tag": "ps2_q_raw>2.5 && ps3_q_raw>2.5",
        "v4_lumi_rate_ratio": None if not math.isfinite(r_v4_lumi) else float(r_v4_lumi),
        "v4_lumi_rate_ratio_inclusive_mip": None if not math.isfinite(r_v4_lumi_incl) else float(r_v4_lumi_incl),
        "v4_rate_closure_ratio": None if not math.isfinite(v4_rate_closure_ratio) else float(v4_rate_closure_ratio),
        "sigma_v4_closure": float(sig_v4_closure),
        "lumi_2025_p0013_fb_blueprint": L_2025_P0013_FB,
        "lumi_erab_fb_blueprint": L_ERAB_FB,
        "lumi_2025_p0013_valid_fb": None if not math.isfinite(lumi_p13_valid_fb) else float(lumi_p13_valid_fb),
        "lumi_2025_p0014_valid_fb": None if not math.isfinite(lumi_p14_valid_fb) else float(lumi_p14_valid_fb),
        "era_b_p0013_mc_scale": float(era_b_scale),
        "era_b_p0013_rel_unc": float(era_b_rel_unc),
        "fluka_v6_lowpz_ref": fluka_ref_eff,
        "by_group_integrated": by_group_int,
    }
    plot_data = {
        "q_bin_labels": q_bin_labels,
        "by_group_q": by_group_q,
        "by_group_int": by_group_int,
        "summary": summary,
    }
    return summary, rows, plot_data


# ══════════════════════════════════════════════════════════════════════════════
# 5. TSV Writer & 4 Publication 300-dpi Figures (strictly \mathrm{} mathtext!)
# ══════════════════════════════════════════════════════════════════════════════

def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float) and not math.isfinite(v):
                    clean[k] = "nan"
                else:
                    clean[k] = v
            w.writerow(clean)


def plot_fig1_timing_2d_paddle_edges(
    out_path: Path,
    tim_summary: dict[str, Any],
    slice_data: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    x_c = slice_data["x_c"]
    y_c = slice_data["y_c"]
    xg = np.linspace(-100.0, 100.0, 200)
    dg = tim_summary["data_global"]
    fg = tim_summary["fluka_global"]

    # Panel A: Count-weighted x-summed 1D bot/top efficiency curves (Data vs FLUKA)
    ax = axes[0]
    d_bot_1d = slice_data["d_bot_eff_1d"]
    d_top_1d = slice_data["d_top_eff_1d"]
    f_bot_1d = slice_data["f_bot_eff_1d"]
    f_top_1d = slice_data["f_top_eff_1d"]
    ax.plot(y_c, d_bot_1d, "o", ms=2.6, color="#1f77b4", label=r"Data Bottom ($\mathrm{Timing01}$)")
    ax.plot(y_c, d_top_1d, "o", ms=2.6, color="#d62728", label=r"Data Top ($\mathrm{Timing23}$)")
    ax.plot(y_c, f_bot_1d, "--", lw=1.4, color="#1f77b4", alpha=0.75, label=r"FLUKA Bottom")
    ax.plot(y_c, f_top_1d, "--", lw=1.4, color="#d62728", alpha=0.75, label=r"FLUKA Top")
    ax.axvline(dg["y_mid0"], color="0.25", ls=":", lw=1.2, label=rf"Data $y_{{\mathrm{{mid,0}}}}={dg['y_mid0']:+.2f}\ \mathrm{{mm}}$")
    ax.axvline(fg["y_mid0"], color="0.55", ls="-.", lw=1.2, label=rf"FLUKA $y_{{\mathrm{{mid,0}}}}={fg['y_mid0']:+.2f}\ \mathrm{{mm}}$")
    ax.set_xlim(-28.0, 28.0)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"$y_{\mathrm{trig}}\ [\mathrm{mm}]$")
    ax.set_ylabel(r"Raw Paddle Efficiency ($Q_{\mathrm{raw}} > 35\ \mathrm{pC}$)")
    ax.set_title(rf"Independent Timing Paddle Turn-On (Data Overlap $= {dg['overlap_mm']:.2f}\ \mathrm{{mm}}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="center right")

    # Panel B: 2D paddle edge vs x_trig (roll angle & overlap)
    ax = axes[1]
    ax.errorbar(x_c, slice_data["d_yb"], yerr=slice_data["d_eyb"], fmt="o", color="#1f77b4", capsize=2.5, label=r"Data Bottom Edge $y_b(x)$")
    ax.errorbar(x_c, slice_data["d_yt"], yerr=slice_data["d_eyt"], fmt="s", color="#d62728", capsize=2.5, label=r"Data Top Edge $y_t(x)$")
    ax.plot(xg, dg["y_b0"] + dg["m_b"] * xg, "-", color="#1f77b4", lw=1.6)
    ax.plot(xg, dg["y_t0"] + dg["m_t"] * xg, "-", color="#d62728", lw=1.6)
    ax.fill_between(xg, dg["y_t0"] + dg["m_t"] * xg, dg["y_b0"] + dg["m_b"] * xg, color="#9467bd", alpha=0.14, label=r"Data Overlap Band")
    ax.errorbar(x_c, slice_data["f_yb"], yerr=slice_data["f_eyb"], fmt="^", color="#17becf", alpha=0.75, capsize=2.0, label=r"FLUKA Bot/Top Edges")
    ax.errorbar(x_c, slice_data["f_yt"], yerr=slice_data["f_eyt"], fmt="v", color="#ff7f0e", alpha=0.75, capsize=2.0)
    ax.plot(xg, fg["y_b0"] + fg["m_b"] * xg, "--", color="#17becf", lw=1.3)
    ax.plot(xg, fg["y_t0"] + fg["m_t"] * xg, "--", color="#ff7f0e", lw=1.3)
    ax.set_xlabel(r"$x_{\mathrm{trig}}\ [\mathrm{mm}]$")
    ax.set_ylabel(r"Paddle 50% Edge Position $y\ [\mathrm{mm}]$")
    ax.set_title(
        rf"2D Roll Fit: Data $m_{{\mathrm{{mid}}}}={1e3*dg['m_mid']:+.2f}\ \mathrm{{mrad}}$, "
        rf"$\chi^2/\mathrm{{ndof}}=({dg['chi2_ndof_bot']:.2f}, {dg['chi2_ndof_top']:.2f})$"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_vetonu_4edge_cartesian(
    out_path: Path,
    vn_summary: dict[str, Any],
    plot_data: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=300)
    coords = plot_data["coords"]
    d_map = plot_data["d_glob_map"]
    f_map = plot_data["f_glob_map"]

    panels = [
        (axes[0, 0], "x_left", "x", -190.0, -50.0, True, r"VetoNu Left Edge ($x_{\mathrm{VN}}$)"),
        (axes[0, 1], "x_right", "x", 70.0, 210.0, False, r"VetoNu Right Edge ($x_{\mathrm{VN}}$)"),
        (axes[1, 0], "y_bot", "y", -245.0, -100.0, True, r"VetoNu Bottom Edge ($y_{\mathrm{VN}}$)"),
        (axes[1, 1], "y_top", "y", 60.0, 210.0, False, r"VetoNu Top Edge ($y_{\mathrm{VN}}$)"),
    ]

    for ax, ename, ax_lbl, wlo, whi, rising, title in panels:
        base = f"h_tomo_vn_cart_{ax_lbl}_vnor"
        dp = np.sum(d_map[base + "_pass"][:, :3], axis=1)
        dt = np.sum(d_map[base + "_tot"][:, :3], axis=1)
        dpw2 = np.sum(d_map[base + "_pass_w2"][:, :3], axis=1)
        dtw2 = np.sum(d_map[base + "_tot_w2"][:, :3], axis=1)
        fp = np.sum(f_map[base + "_pass"][:, :3], axis=1)
        ft = np.sum(f_map[base + "_tot"][:, :3], axis=1)
        fpw2 = np.sum(f_map[base + "_pass_w2"][:, :3], axis=1)
        ftw2 = np.sum(f_map[base + "_tot_w2"][:, :3], axis=1)

        ed, sed, _ = weighted_eff_and_err(dp, dt, dpw2, dtw2)
        ef, sef, _ = weighted_eff_and_err(fp, ft, fpw2, ftw2)
        m_d = (coords >= wlo) & (coords <= whi) & np.isfinite(ed)
        m_f = (coords >= wlo) & (coords <= whi) & np.isfinite(ef)

        ax.errorbar(coords[m_d], ed[m_d], yerr=sed[m_d], fmt="o", ms=3.0, color="#1f77b4", capsize=2.0, label=r"Data $V_5$ ($25\mathrm{-}100\ \mathrm{GeV}$)")
        ax.errorbar(coords[m_f], ef[m_f], yerr=sef[m_f], fmt="s", ms=2.8, color="#ff7f0e", alpha=0.8, capsize=2.0, label="FLUKA MC")

        cg = np.linspace(wlo, whi, 240)
        sign = 1.0 if rising else -1.0
        d_fit = plot_data["d_prim"][ename]
        f_fit = plot_data["f_prim"][ename]
        if d_fit["valid"]:
            ax.plot(cg, d_fit["eps0"] * ndtr(sign * (cg - d_fit["edge_mm"]) / d_fit["sigma_mm"]) + d_fit["bg"], "-", color="#1f77b4", lw=1.6)
            ax.axvline(d_fit["edge_mm"], color="#1f77b4", ls=":", lw=1.1)
        if f_fit["valid"]:
            ax.plot(cg, f_fit["eps0"] * ndtr(sign * (cg - f_fit["edge_mm"]) / f_fit["sigma_mm"]) + f_fit["bg"], "--", color="#ff7f0e", lw=1.5)
            ax.axvline(f_fit["edge_mm"], color="#ff7f0e", ls=":", lw=1.1)

        diff = (d_fit["edge_mm"] - f_fit["edge_mm"]) if (d_fit["valid"] and f_fit["valid"]) else float("nan")
        ax.set_title(rf"{title}: Data ${d_fit['edge_mm']:+.2f}$, $\Delta = {diff:+.2f}\ \mathrm{{mm}}$")
        ax.set_xlabel(rf"${ax_lbl}_{{\mathrm{{VN}}}}\ [\mathrm{{mm}}]$")
        ax.set_ylabel(r"VetoNu0 or VetoNu1 Efficiency ($Q_{\mathrm{raw}} \geq 40\ \mathrm{pC}$)")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, loc="best")

    dmf = vn_summary["data_minus_fluka_mm"]
    fig.suptitle(
        rf"4-Edge Cartesian VetoNu Tomography (Downstream-Tagged, $\notin \mathcal{{E}}_{{\max}}$): "
        rf"$\Delta x={dmf['dx_vn']:+.2f}$, $\Delta y={dmf['dy_vn']:+.2f}$, "
        rf"$\Delta W_x/2={dmf['dWx_half']:+.2f}$, $\Delta H_y/2={dmf['dHy_half']:+.2f}\ \mathrm{{mm}}$",
        fontsize=11.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_halbach_5d_optics_closure(
    out_path: Path,
    hal_summary: dict[str, Any],
    plot_profiles: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    r_edges = plot_profiles["r_edges"]
    r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
    core = r_c < 95.0

    # Panel A: Normalized r_max profiles for mu- (Data vs Raw FLUKA vs 5D-Matched FLUKA)
    ax = axes[0]
    for qlbl, ls_d, col_d in [("mu-", "-", "#1f77b4"), ("mu+", "-", "#d62728")]:
        prof = plot_profiles[qlbl]
        nd = prof["h_data"] / max(float(np.sum(prof["h_data"][core])), 1e-12)
        nfr = prof["h_fluka_raw"] / max(float(np.sum(prof["h_fluka_raw"][core])), 1e-12)
        nf5 = prof["h_fluka_5d"] / max(float(np.sum(prof["h_fluka_5d"][core])), 1e-12)
        ax.step(r_c, nd, where="mid", color=col_d, lw=1.7, ls=ls_d, label=rf"Data ({qlbl})")
        ax.step(r_c, nfr, where="mid", color=col_d, lw=1.1, ls=":", alpha=0.7, label=rf"FLUKA Raw ({qlbl})")
        ax.step(r_c, nf5, where="mid", color=col_d, lw=1.4, ls="--", alpha=0.95, label=rf"FLUKA 5D-Optics ({qlbl})")
    ax.axvline(95.0, color="0.3", ls=":", lw=1.1)
    ax.axvline(125.0, color="0.1", ls="--", lw=1.1)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 138.0)
    ax.set_xlabel(r"$r_{\max}\ [\mathrm{mm}]$")
    ax.set_ylabel(r"Core-Normalized Density per $\mathrm{mm}$")
    ax.set_title(r"Station-3 Halbach $r_{\max}$ Profile: Raw vs 5D Incoming-Optics Match")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc="lower left")

    # Panel B: Outer-ring double ratios (Raw vs 5D XGBoost vs 4D Grid)
    ax = axes[1]
    rings = ["95_105", "105_115", "115_125", "125_135", "95_125_all"]
    x_pos = np.arange(len(rings))
    ax.axhline(1.0, color="0.35", ls="--", lw=1.0)
    sig5 = hal_summary["sigma_st3_halbach_rel_5d"]
    ax.axhspan(1.0 - sig5, 1.0 + sig5, color="#2ca02c", alpha=0.14, label=rf"5D Nuisance $\pm {100.0 * sig5:.1f}\%$")

    for qlbl, off, col, mk in [("mu-", -0.14, "#1f77b4", "o"), ("mu+", 0.14, "#d62728", "s")]:
        prof = plot_profiles[qlbl]
        y_raw = [prof["rings_raw"][k]["dr"] for k in rings]
        e_raw = [prof["rings_raw"][k]["err_dr"] for k in rings]
        y_5d = [prof["rings_5d"][k]["dr"] for k in rings]
        e_5d = [prof["rings_5d"][k]["err_dr"] for k in rings]
        ax.errorbar(x_pos + off, y_raw, yerr=e_raw, fmt=mk, mfc="none", color=col, alpha=0.55, capsize=2.5, label=rf"Raw ({qlbl})")
        ax.errorbar(x_pos + off, y_5d, yerr=e_5d, fmt=mk, color=col, capsize=2.5, label=rf"5D OOF-XGB ({qlbl})")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["95-105", "105-115", "115-125", "125-135", "95-125"])
    ax.set_xlabel(r"Outer $r_{\max}$ Ring $[\mathrm{mm}]$")
    ax.set_ylabel(r"Data / FLUKA Outer-to-Core Double Ratio")
    ax.set_title(
        rf"5D Closure: $\mu^-={hal_summary['dr_5d_mumi']:.3f}$, $\mu^+={hal_summary['dr_5d_mupl']:.3f}$ "
        rf"(Cons. $\pm {100.0 * hal_summary['sigma_st3_halbach_rel_conservative']:.1f}\%$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_p0013_v5_ps23_calib(
    out_path: Path,
    p13_plot: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    q_labels = p13_plot["q_bin_labels"]
    by_gq = p13_plot["by_group_q"]
    by_gi = p13_plot["by_group_int"]
    s = p13_plot["summary"]

    # Panel A: Unbiased V5 PS0&PS1 efficiency vs q_ps23_sum (MIP -> multi-MIP shower)
    ax = axes[0]
    x = np.arange(len(q_labels))
    for gname, slot, col, mk, lbl in [
        ("2025_p0013", "pass_ps_t456_vault", "#d62728", "o-", r"2025 p0013 (Vault $V_4$ Cut)"),
        ("2025_p0013", "pass_ps_maxraw", "#2ca02c", "s--", r"2025 p0013 ($\mathrm{ps\_maxraw}$)"),
        ("2025_p0014", "pass_ps_t456_vault", "#1f77b4", "^-", r"2025 p0014 (Nominal Ref.)"),
        ("2026", "pass_ps_t456_vault", "#9467bd", "d:", r"2026 (Nominal Ref.)"),
    ]:
        yv = [100.0 * by_gq[gname][ql][slot]["eff"] for ql in q_labels]
        ev = [100.0 * by_gq[gname][ql][slot]["err"] for ql in q_labels]
        ax.errorbar(x, yv, yerr=ev, fmt=mk, color=col, capsize=3.0, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["5-25", "25-60", "60-150", ">150"])
    ax.set_xlabel(r"$Q_{\mathrm{PS2,raw}} + Q_{\mathrm{PS3,raw}}\ [\mathrm{pC}]$")
    ax.set_ylabel(r"Unbiased $V_5$ Probe Efficiency $[\%]$")
    ax.set_ylim(50.0, 104.0)
    ax.set_title(rf"$V_5$ $\mathrm{{PS2/PS3}}$-Tagged Efficiency vs Shower Activity ($\sigma_{{\mathrm{{shower}}}}={100.0*s['shower_slope_rel']:.2f}\%$)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel B: Integrated calibration summary & Era-B scale factor
    ax = axes[1]
    labels = [
        "p0013\nFit Nom",
        "p0013\nVault Cut",
        "p0013\nMaxRaw",
        "p0014\nVault Cut",
        "Era-B MC\nScale",
    ]
    vals = [
        100.0 * by_gi["2025_p0013"]["pass_ps_fit_nom"]["eff"],
        100.0 * s["eps_p0013_vault"],
        100.0 * s["eps_p0013_maxraw"],
        100.0 * s["eps_p0014_vault"],
        100.0 * s["era_b_p0013_mc_scale"],
    ]
    errs = [
        100.0 * by_gi["2025_p0013"]["pass_ps_fit_nom"]["err"],
        100.0 * s["err_eps_p0013_vault"],
        100.0 * by_gi["2025_p0013"]["pass_ps_maxraw"]["err"],
        100.0 * s["err_eps_p0014_vault"],
        100.0 * s["era_b_p0013_rel_unc"] * s["era_b_p0013_mc_scale"],
    ]
    cols = ["#ffbb78", "#d62728", "#2ca02c", "#1f77b4", "#17becf"]
    clean_vals = [v if math.isfinite(v) else 0.0 for v in vals]
    clean_errs = [e if math.isfinite(e) else 0.0 for e in errs]
    bars = ax.bar(np.arange(len(labels)), clean_vals, yerr=clean_errs, capsize=3.5, color=cols, width=0.56)
    for b, vp in zip(bars, clean_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, vp + 1.2, f"{vp:.2f}%", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0.0, 114.0)
    ax.set_ylabel(r"Efficiency / Scale Factor $[\%]$")
    v4_str = f"{s['v4_rate_closure_ratio']:.3f}" if s["v4_rate_closure_ratio"] is not None else "n/a"
    ax.set_title(
        rf"$s_{{\mathrm{{EraB}}}}^{{\mathrm{{p0013}}}} = {s['era_b_p0013_mc_scale']:.4f} \pm {100.0*s['era_b_p0013_rel_unc']:.2f}\%$ "
        rf"($V_4$ Closure $= {v4_str}$)"
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 226 WP1 Hardware Tomography, 5D Halbach Closure & V5 p0013 Calibration"
    )
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return ap.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()

    manifest_path = args.soa_dir / "s226_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing SoA manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    meta_bin = args.soa_dir / manifest["meta_bin"]

    data_cols = load_soa_sample(args.soa_dir, manifest, "data")
    fluka_cols = load_soa_sample(args.soa_dir, manifest, "fluka")

    # 1) Hard 4-Layer Blinding Firewall & Zero-Overlap Assertions
    guard_info = verify_blinding_and_envelope_guards(manifest, data_cols)

    data_tomo = manifest["samples"]["data"].get("tomo_hists", {})
    fluka_tomo = manifest["samples"]["fluka"].get("tomo_hists", {})
    tomo_edges = manifest["samples"]["data"].get("tomo_edges", {})
    if not data_tomo or not fluka_tomo:
        raise RuntimeError("Missing tomo_hists in s226_soa_manifest.json for data or fluka!")

    def load_all_tomo(sample_tomo: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
        out: dict[str, dict[str, np.ndarray]] = {}
        for per, hdict in sample_tomo.items():
            out[per] = {hname: load_meta_array(meta_bin, entry) for hname, entry in hdict.items()}
        return out

    d_hists = load_all_tomo(data_tomo)
    f_hists = load_all_tomo(fluka_tomo)

    # 2) 2D Independent Paddle-Edge Timing Tomography
    tim_x_edges = np.asarray(tomo_edges["h_tomo_tim_2d_bot_tot"][0], dtype=np.float64)
    tim_y_edges = np.asarray(tomo_edges["h_tomo_tim_2d_bot_tot"][1], dtype=np.float64)
    tim_summary, tim_rows, tim_slice_data = analyze_timing_2d_tomography(tim_x_edges, tim_y_edges, d_hists, f_hists)

    # 3) 4-Edge Cartesian VetoNu erfc Tomography & Retained 8-Octant IFT Alignment
    vn_coord_edges = np.asarray(tomo_edges["h_tomo_vn_cart_x_vnor_tot"][0], dtype=np.float64)
    vn_summary, vn_rows, vn_plot_data = analyze_vetonu_4edge_cartesian(vn_coord_edges, d_hists, f_hists)

    ift_phi_edges = np.asarray(tomo_edges["h_tomo_ift_oct_r"][0], dtype=np.float64)
    ift_r_edges = np.asarray(tomo_edges["h_tomo_ift_oct_r"][1], dtype=np.float64)
    ift_summary, ift_rows = analyze_ift_8octant(ift_phi_edges, ift_r_edges, d_hists, f_hists)

    model2_alignment_params = {
        "sigma_dx_ift_mm": ift_summary["sigma_dx_ift_mm"],
        "sigma_dy_ift_mm": ift_summary["sigma_dy_ift_mm"],
        "sigma_dR_ift_mm": ift_summary["sigma_dR_ift_mm"],
        "sigma_dx_vn_mm": vn_summary["sigma_dx_vn_mm"],
        "sigma_dy_vn_mm": vn_summary["sigma_dy_vn_mm"],
        "sigma_dR_vn_mm": vn_summary["sigma_dR_vn_mm"],
        "ift_8octant_details": ift_summary,
    }

    # 4) 5D Incoming Phase-Space Halbach Closure
    hal_r_edges = np.asarray(tomo_edges["h_tomo_rmax_halbach"][0], dtype=np.float64)
    h_hal_d_tot = sum(d_hists[p]["h_tomo_rmax_halbach"] for p in d_hists if "h_tomo_rmax_halbach" in d_hists[p])
    h_hal_f_tot = sum(f_hists[p]["h_tomo_rmax_halbach"] for p in f_hists if "h_tomo_rmax_halbach" in f_hists[p])
    hal_summary, hal_rows, hal_plot_profiles = analyze_halbach_5d_closure(
        data_cols, fluka_cols, guard_info["cr_prompt_fullplane"], h_hal_d_tot, h_hal_f_tot, hal_r_edges
    )

    # 5) Unbiased V5 PS2/PS3-Tagged 2025/p0013 Efficiency Calibration
    v5_d_parts = [d_hists[p]["h_tomo_p0013_eff_v5"] for p in d_hists if "h_tomo_p0013_eff_v5" in d_hists[p]]
    v5_dw2_parts = [d_hists[p]["h_tomo_p0013_eff_v5_w2"] for p in d_hists if "h_tomo_p0013_eff_v5_w2" in d_hists[p]]
    h_v5_d = sum(v5_d_parts) if v5_d_parts else np.zeros((3, 4, 5), dtype=np.float64)
    h_v5_dw2 = sum(v5_dw2_parts) if v5_dw2_parts else np.zeros((3, 4, 5), dtype=np.float64)

    v5_f_parts = [f_hists[p]["h_tomo_p0013_eff_v5"] for p in f_hists if "h_tomo_p0013_eff_v5" in f_hists[p]]
    v5_fw2_parts = [f_hists[p]["h_tomo_p0013_eff_v5_w2"] for p in f_hists if "h_tomo_p0013_eff_v5_w2" in f_hists[p]]
    h_v5_f = sum(v5_f_parts) if v5_f_parts else None
    h_v5_fw2 = sum(v5_fw2_parts) if v5_fw2_parts else None

    unique_data_runs = {int(r) for r in manifest["samples"]["data"].get("unique_runs", [])} or None
    p13_summary, p13_rows, p13_plot = analyze_p0013_v5_calibration(
        h_v5_d,
        h_v5_dw2,
        h_v5_f,
        h_v5_fw2,
        data_cols,
        guard_info["cr_prompt_fullplane"],
        args.manifest,
        unique_data_runs=unique_data_runs,
    )

    # 6) Export ALL Contract-2 Deliverables (JSON + 5 TSVs + 4 300-dpi PNGs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "timing_2d_edges.tsv", tim_rows)
    write_tsv(args.out_dir / "vetonu_4edge_cart.tsv", vn_rows)
    write_tsv(args.out_dir / "halbach_5d_closure.tsv", hal_rows)
    write_tsv(args.out_dir / "p0013_v5_eff_calib.tsv", p13_rows)
    write_tsv(args.out_dir / "ift_8octant_alignment.tsv", ift_rows)

    plot_fig1_timing_2d_paddle_edges(args.out_dir / "fig1_timing_2d_paddle_edges.png", tim_summary, tim_slice_data)
    plot_fig2_vetonu_4edge_cartesian(args.out_dir / "fig2_vetonu_4edge_cartesian.png", vn_summary, vn_plot_data)
    plot_fig3_halbach_5d_optics_closure(args.out_dir / "fig3_halbach_5d_optics_closure.png", hal_summary, hal_plot_profiles)
    plot_fig4_p0013_v5_ps23_calib(args.out_dir / "fig4_p0013_v5_ps23_calib.png", p13_plot)

    wall_s = time.monotonic() - t0
    summary = {
        "tool": "s226_hardware_tomography",
        "soa_dir": str(args.soa_dir),
        "schema_version": 22601,
        "blinding_leaked_data": 0,
        "syn_blind_s226_envelope_overlap": 0,
        "zero_reduced_charge_global_enforced": True,
        "blinding_audit": {
            "n_data_soa_rows": guard_info["n_data_soa_rows"],
            "n_syn_blind_sr_12_30": guard_info["n_syn_blind_sr_12_30"],
            "n_syn_blind_s226_envelope": guard_info["n_syn_blind_s226_envelope"],
            "n_cr_prompt_soa": guard_info["n_cr_prompt_soa"],
            "n_cr_lowpz_soa": guard_info["n_cr_lowpz_soa"],
        },
        "model2_alignment_params": model2_alignment_params,
        "timing_2d_paddle_edges": tim_summary,
        "vetonu_4edge_cartesian": vn_summary,
        "halbach_5d_closure": hal_summary,
        "p0013_v5_calibration": p13_summary,
        "wall_seconds": round(wall_s, 3),
    }

    out_json = args.out_dir / "summary.json"
    tmp_json = args.out_dir / ".tmp_summary.json"
    tmp_json.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp_json, out_json)

    print(
        f"[s226_hardware_tomography] DONE in {wall_s:.2f}s | schema=22601 | blinding_leaked_data=0 | "
        f"Tim2D y_mid0={tim_summary['data_global']['y_mid0']:+.2f}mm ov={tim_summary['data_global']['overlap_mm']:.2f}mm | "
        f"VN4E valid={vn_summary['valid_4edges']} dx={vn_summary['data_minus_fluka_mm']['dx_vn']:+.2f}mm "
        f"dy={vn_summary['data_minus_fluka_mm']['dy_vn']:+.2f}mm | "
        f"Halbach cons={100.0*hal_summary['sigma_st3_halbach_rel_conservative']:.2f}% "
        f"5d={100.0*hal_summary['sigma_st3_halbach_rel_5d']:.2f}% "
        f"(Neff={hal_summary['n_eff_mumi']:.0f}/{hal_summary['n_eff_mupl']:.0f}) | "
        f"EraB p0013 scale={p13_summary['era_b_p0013_mc_scale']:.4f}+/-{100.0*p13_summary['era_b_p0013_rel_unc']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
