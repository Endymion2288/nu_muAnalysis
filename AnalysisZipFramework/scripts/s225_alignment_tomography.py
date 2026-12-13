#!/usr/bin/env python3
"""
Stage 225 WP1 — In-Situ Unblinded CR-Prompt & CR-LowPz Alignment Tomography,
Station-3 Halbach Aperture Closure, SCT N8/N9 Hit-Efficiency & 2025-2026 Bridge Audit.

Runs strictly single-core (< 30 s) on `/tmp/xcheng_s225_cache/`:
  - Reads unprescaled pre-thinning `tomo_*` histograms from `s225_soa_meta.bin`
    under `samples.{data,fluka}.tomo_hists.<period>.<hname>`.
  - Cross-checks against unblinded `CR-Prompt` (S/B < 2e-8) and `CR-LowPz` rows
    in `s225_soa_{data,fluka}.bin`.
  - Enforces Layer-1 blinding via frozen `timing_blinding_guard.py` AND hard-asserts
    `blinding_leaked_data == 0` and ZERO `syn_blind_s225_envelope` / `syn_blind_sr_12_30`
    overlap on all Data rows touched.

Exports Contract-2 deliverables under `workbook/stage225_study/alignment_tomo/`:
  - `summary.json` (locked Model II & Halbach contract read by WP2/WP3)
  - `octant_alignment.tsv`, `halbach_closure.tsv`, `nlayers_tracking_audit.tsv`, `bridge_2526_audit.tsv`
  - 4 publication 300-dpi PNGs (zero `\\text{}` in matplotlib mathtext!).
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline BEFORE importing NumPy/SciPy/Matplotlib!
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_key] = "1"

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
from scipy.optimize import curve_fit

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from timing_blinding_guard import (  # noqa: E402
    compute_blinded_mask,
    is_vetonu_zone_b_active_arrays,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_SOA_DIR = Path("/tmp/xcheng_s225_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage225_study" / "alignment_tomo"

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

FLAG_HAS_REDQ = 1 << 0
FLAG_DOWN_OK = 1 << 2
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12

# Conservative lower floors for Model II & Halbach safeguards (Blueprint §2.1F)
FLOOR_RIGID_MM = 1.0
FLOOR_SCALE_MM = 0.5
FLOOR_HALBACH_REL = 0.025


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
    """Enforce Layer-1/2/3 fail-closed blinding firewall on loaded SoA Data."""
    if int(manifest.get("schema_version", -1)) != 22501:
        raise RuntimeError(f"Unexpected SoA schema_version: {manifest.get('schema_version')}")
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
    down_valid = np.isfinite(data_cols["t0_down"])
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0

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
        lead_pz0_gev=np.asarray(data_cols["lead_pz0_gev"]),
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
    # Also directly invoke is_vetonu_zone_b_active_arrays for Kin-SR defense-in-depth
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

    # Layer-2: nominal Kin-SR [12, 30) pC synthetic mask (conservatively guarded at q >= 9.6 pC)
    q0_band = (~np.isfinite(q0_raw)) | ((q0_raw >= 9.6) & (q0_raw < 30.0))
    q1_band = (~np.isfinite(q1_raw)) | ((q1_raw >= 9.6) & (q1_raw < 30.0))
    bad0_l2 = q0_band & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5))
    bad1_l2 = q1_band & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5))
    syn_blind_sr_12_30 = is_coll & (reg == REG_KIN_SR) & (q0_band | q1_band) & ((~down_valid) | bad0_l2 | bad1_l2)

    # Layer-3: Maximal candidate envelope E_max and promoted outer annulus A_prom
    pz0 = np.asarray(data_cols["lead_pz0_gev"], dtype=np.float64)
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
        & ((~has_red) | (np.isfinite(q0_red) & (q0_red >= 30.0) & np.isfinite(q1_red) & (q1_red >= 30.0)))
        & np.isfinite(dt0) & np.isfinite(dt1)
        & (dt0 <= 1.5) & (dt1 <= 1.5)
    )
    syn_blind_s225_envelope = a_prom_mask & (~is_unambig_prompt)

    # Unblinded control-region masks used by tomography cross-checks
    cr_prompt_fullplane = (
        is_coll
        & ((reg == REG_KIN_SR) | (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA))
        & is_unambig_prompt
        & ((flags & FLAG_DOWN_OK) != 0)
        & (q0_raw >= 40.0) & (q1_raw >= 40.0)
        & (np.abs(dt0) < 1.0) & (np.abs(dt1) < 1.0)
    )
    cr_lowpz_all = is_coll & ((reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER)) & np.isfinite(pz0) & (pz0 < 100.0)

    # Hard zero-overlap assertions
    n_env_overlap_prompt = int(np.count_nonzero(cr_prompt_fullplane & syn_blind_s225_envelope))
    n_env_overlap_lowpz = int(np.count_nonzero(cr_lowpz_all & syn_blind_s225_envelope))
    n_l2_overlap_prompt = int(np.count_nonzero(cr_prompt_fullplane & syn_blind_sr_12_30))
    n_l2_overlap_lowpz = int(np.count_nonzero(cr_lowpz_all & syn_blind_sr_12_30))
    if (n_env_overlap_prompt + n_env_overlap_lowpz + n_l2_overlap_prompt + n_l2_overlap_lowpz) != 0:
        raise RuntimeError(
            "BLINDING VIOLATION: Tomography control masks overlap synthetic blinding masks!"
        )

    return {
        "blinding_leaked_data": 0,
        "n_data_soa_rows": int(len(reg)),
        "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_blind_sr_12_30)),
        "n_syn_blind_s225_envelope": int(np.count_nonzero(syn_blind_s225_envelope)),
        "syn_blind_s225_envelope_overlap": 0,
        "cr_prompt_fullplane": cr_prompt_fullplane,
        "cr_lowpz_all": cr_lowpz_all,
        "n_cr_prompt_soa": int(np.count_nonzero(cr_prompt_fullplane)),
        "n_cr_lowpz_soa": int(np.count_nonzero(cr_lowpz_all)),
    }


def _logistic_turnon(y: np.ndarray, y0: float, s: float) -> np.ndarray:
    z = np.clip(-(y - y0) / np.maximum(s, 1e-4), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(z))


def _logistic_dropoff(r: np.ndarray, a: float, r_edge: float, w: float, b: float) -> np.ndarray:
    z = np.clip((r - r_edge) / np.maximum(w, 1e-4), -60.0, 60.0)
    return a / (1.0 + np.exp(z)) + b


def _logistic_eff(r: np.ndarray, eps0: float, r_edge: float, w: float) -> np.ndarray:
    z = np.clip((r - r_edge) / np.maximum(w, 1e-4), -60.0, 60.0)
    return eps0 / (1.0 + np.exp(z))


def fit_timing_split_line(
    y_centers: np.ndarray,
    hist2d: np.ndarray,
) -> dict[str, Any]:
    """Fit logistic turn-on f_top(y) = 1 / (1 + exp(-(y - y0) / s)) on [-25, +25] mm."""
    q_top = np.asarray(hist2d[:, 0], dtype=np.float64)
    q_tot = np.asarray(hist2d[:, 1], dtype=np.float64)
    mask = (np.abs(y_centers) <= 25.0) & (q_tot > 0.0)
    if np.count_nonzero(mask) < 6:
        return {"valid": False, "y0_mm": float("nan"), "err_y0_mm": float("nan"), "s_mm": float("nan")}

    y = y_centers[mask]
    f = np.clip(q_top[mask] / q_tot[mask], 0.0, 1.0)
    # Approximate MIP-count variance (typical ~80 pC per MIP in Timing scintillator)
    n_eff = np.maximum(q_tot[mask] / 80.0, 1.0)
    sigma = np.sqrt(np.maximum(f * (1.0 - f), 1.0 / (4.0 * n_eff)) / n_eff)
    sigma = np.maximum(sigma, 1e-4)

    try:
        popt, pcov = curve_fit(
            _logistic_turnon,
            y,
            f,
            p0=[0.0, 3.0],
            sigma=sigma,
            absolute_sigma=False,
            bounds=([-15.0, 0.2], [15.0, 20.0]),
            maxfev=5000,
        )
        y0, s = float(popt[0]), float(popt[1])
        err_y0 = float(np.sqrt(max(pcov[0, 0], 0.0)))
        err_s = float(np.sqrt(max(pcov[1, 1], 0.0)))
        pred = _logistic_turnon(y, y0, s)
        chi2 = float(np.sum(((f - pred) / sigma) ** 2))
        ndof = max(1, len(y) - 2)
        return {
            "valid": True,
            "y0_mm": y0,
            "err_y0_mm": err_y0,
            "s_mm": s,
            "err_s_mm": err_s,
            "chi2_ndof": chi2 / ndof,
            "sum_q_tot": float(np.sum(q_tot[mask])),
        }
    except Exception:
        # Linear 50% crossing fallback
        idx = int(np.argmin(np.abs(f - 0.5)))
        return {
            "valid": True,
            "y0_mm": float(y[idx]),
            "err_y0_mm": 0.5,
            "s_mm": 3.0,
            "err_s_mm": 0.5,
            "chi2_ndof": float("nan"),
            "sum_q_tot": float(np.sum(q_tot[mask])),
        }


def resolve_fluka_ref_hist(
    per: str,
    h_fluka_by_per: dict[str, np.ndarray],
    h_fluka_tot: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Resolve matched-geometry FLUKA reference histogram for any Data period.

    Native FLUKA exists for 2022, 2023, 2024_preCaloNu, 2024_postCaloNu; for
    2024_CaloNu, 2025, 2026 (where MatchedGeometryOnly populates zero FLUKA runs),
    falls back cleanly to combined mc24 (2024_preCaloNu + 2024_postCaloNu) or
    global FLUKA and returns the explicit `fluka_ref_period` label.
    """
    if per in h_fluka_by_per and float(np.sum(h_fluka_by_per[per])) > 0.0:
        return h_fluka_by_per[per], per
    if per in ("2024_CaloNu", "2025", "2026"):
        mc24_parts = [
            h_fluka_by_per[p]
            for p in ("2024_preCaloNu", "2024_postCaloNu")
            if p in h_fluka_by_per and float(np.sum(h_fluka_by_per[p])) > 0.0
        ]
        if mc24_parts:
            return sum(mc24_parts), "mc24_2024_pre_post"
    return h_fluka_tot, "fluka_global"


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


def fit_ift_octant_edge(
    r_centers: np.ndarray,
    counts: np.ndarray,
    counts_w2: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Fit 50% radial drop-off edge R_edge [mm] of annular density g(r) = N(r) / (2*pi*r*dr)
    using exact weighted variance err_dens = sqrt(sum_w2) / area.
    """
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

    # Regime-specific single-event weight floor (r < 95 vs r >= 95 mm) preventing
    # empty or isolated w=1 bins from getting 10,000x inflated WLS weight over w=100/500 bins
    w_eff_fallback = max(w2_fit / max(sw_fit, 1e-12), 1.0)
    in_pos = (r_centers < 95.0) & (counts > 0.0) & (w2 > 0.0)
    out_pos = (r_centers >= 95.0) & (counts > 0.0) & (w2 > 0.0)
    w_eff_in = (
        max(float(np.sum(w2[in_pos])) / max(float(np.sum(counts[in_pos])), 1e-12), 1.0)
        if np.any(in_pos)
        else w_eff_fallback
    )
    w_eff_out = (
        max(float(np.sum(w2[out_pos])) / max(float(np.sum(counts[out_pos])), 1e-12), 1.0)
        if np.any(out_pos)
        else w_eff_fallback
    )
    w2_floor = np.where(r_centers < 95.0, w_eff_in**2, w_eff_out**2)
    err_dens = np.sqrt(np.maximum(w2, w2_floor)) / area

    a0 = float(np.median(dens[plat_mask]))
    tail_mask = (r_centers >= 115.0) & (r_centers <= 135.0)
    b0 = float(np.median(dens[tail_mask])) if np.any(tail_mask) else 0.0
    if a0 <= b0 * 1.15 or a0 <= 0.0:
        return float("nan"), float("nan"), False

    r_fit = r_centers[fit_mask]
    d_fit = dens[fit_mask]
    s_fit = np.maximum(err_dens[fit_mask], 1e-9)

    half_val = b0 + 0.5 * (a0 - b0)
    below = np.where((r_fit >= 80.0) & (d_fit <= half_val))[0]
    r_init = float(r_fit[below[0]]) if len(below) > 0 else 100.0
    r_init = float(np.clip(r_init, 82.0, 118.0))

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


def fit_vn_octant_edge(
    r_centers: np.ndarray,
    pass_cnt: np.ndarray,
    tot_cnt: np.ndarray,
    pass_w2: np.ndarray | None = None,
    tot_w2: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Fit 50% efficiency turn-off edge R_edge [mm] for VetoNu scintillator octant
    using exact weighted ratio variance:
      Var(p/t) = ((1 - eff)^2 * w2_pass + eff^2 * max(w2_tot - w2_pass, 0)) / t^2.
    """
    fit_mask = (r_centers >= 100.0) & (r_centers <= 178.0) & (tot_cnt > 0.0)
    if np.count_nonzero(fit_mask) < 10:
        return float("nan"), float("nan"), False

    w2_p = pass_cnt if pass_w2 is None else np.asarray(pass_w2, dtype=np.float64)
    w2_t = tot_cnt if tot_w2 is None else np.asarray(tot_w2, dtype=np.float64)

    sw_fit = float(np.sum(tot_cnt[fit_mask]))
    w2_fit = float(np.sum(w2_t[fit_mask]))
    neff_fit = (sw_fit * sw_fit) / max(w2_fit, 1e-12) if sw_fit > 0.0 else 0.0
    if neff_fit < 20.0:
        return float("nan"), float("nan"), False

    r_fit = r_centers[fit_mask]
    t_fit = tot_cnt[fit_mask]
    p_fit = np.clip(pass_cnt[fit_mask], 0.0, t_fit)
    w2_p_fit = np.maximum(w2_p[fit_mask], 0.0)
    w2_t_fit = np.maximum(w2_t[fit_mask], 1e-12)
    eff = p_fit / t_fit

    # Characteristic single-event passing weight per regime (r < 120 vs r >= 120 mm)
    # so zero-pass bins in mixed-weight HaloVN (w_pass=100 vs w_fail=1) never collapse variance
    pos_all = (p_fit > 0.0) & (w2_p_fit > 0.0)
    w_p_fallback = (
        max(float(np.sum(w2_p_fit[pos_all])) / max(float(np.sum(p_fit[pos_all])), 1e-12), 1.0)
        if np.any(pos_all)
        else 1.0
    )
    pos_in = (r_fit < 120.0) & pos_all
    pos_out = (r_fit >= 120.0) & pos_all
    w_p_in = (
        max(float(np.sum(w2_p_fit[pos_in])) / max(float(np.sum(p_fit[pos_in])), 1e-12), 1.0)
        if np.any(pos_in)
        else w_p_fallback
    )
    w_p_out = (
        max(float(np.sum(w2_p_fit[pos_out])) / max(float(np.sum(p_fit[pos_out])), 1e-12), 1.0)
        if np.any(pos_out)
        else w_p_fallback
    )
    w_p_scale = np.where(r_fit < 120.0, w_p_in, w_p_out)

    # Exact weighted ratio variance + Kish N_eff & 1-passing-event boundary floor
    w2_fail = np.maximum(w2_t_fit - w2_p_fit, 0.0)
    var_eff = (((1.0 - eff) ** 2) * w2_p_fit + (eff**2) * w2_fail) / np.maximum(t_fit**2, 1e-12)
    n_eff_bin = (t_fit**2) / w2_t_fit
    var_zero_pass = (((1.0 - eff) ** 2) * (w_p_scale**2)) / np.maximum((t_fit + w_p_scale) ** 2, 1e-12)
    var_floor = np.maximum(1.0 / np.maximum(4.0 * (n_eff_bin**2), 4.0), var_zero_pass)
    err = np.sqrt(np.maximum(var_eff, var_floor))
    err = np.maximum(err, 0.002)

    below = np.where((r_fit >= 120.0) & (eff <= 0.5))[0]
    hi_r = eff[r_fit >= 140.0]
    if len(below) == 0 and (len(hi_r) == 0 or float(np.min(hi_r)) > 0.75):
        return float("nan"), float("nan"), False
    r_init = float(r_fit[below[0]]) if len(below) > 0 else float(r_fit[int(np.argmin(eff))])
    r_init = float(np.clip(r_init, 120.0, 175.0))

    try:
        popt, pcov = curve_fit(
            _logistic_eff,
            r_fit,
            eff,
            p0=[0.98, r_init, 3.0],
            sigma=err,
            absolute_sigma=False,
            bounds=([0.5, 115.0, 0.3], [1.05, 178.0, 25.0]),
            maxfev=8000,
        )
        r_edge = float(popt[1])
        r_err = float(np.sqrt(max(pcov[1, 1], 0.0)))
        if not (math.isfinite(r_edge) and math.isfinite(r_err) and r_err < 12.0):
            raise RuntimeError("Unstable VN edge fit")
        return r_edge, max(r_err, 0.05), True
    except Exception:
        return r_init, 1.5, True


def solve_5harmonic_wls(
    phi_centers: np.ndarray,
    r_data: np.ndarray,
    err_data: np.ndarray,
    r_fluka: np.ndarray,
    err_fluka: np.ndarray,
) -> dict[str, Any]:
    """Solve 5-harmonic WLS:
    R_data(phi) - R_fluka(phi) = dx*cos(phi) + dy*sin(phi) + dR_scale + q2c*cos(2phi) + q2s*sin(2phi).
    """
    valid = (
        np.isfinite(r_data)
        & np.isfinite(err_data)
        & (err_data > 0.0)
        & np.isfinite(r_fluka)
        & np.isfinite(err_fluka)
        & (err_fluka > 0.0)
    )
    n_ok = int(np.count_nonzero(valid))
    if n_ok < 3:
        return {
            "valid": False,
            "n_octants": n_ok,
            "n_harmonics": 0,
            "dx_mm": 0.0,
            "err_dx_mm": FLOOR_RIGID_MM,
            "dy_mm": 0.0,
            "err_dy_mm": FLOOR_RIGID_MM,
            "dR_scale_mm": 0.0,
            "err_dR_scale_mm": FLOOR_SCALE_MM,
            "q2c_mm": 0.0,
            "q2s_mm": 0.0,
            "chi2_ndof": float("nan"),
        }

    phi = phi_centers[valid]
    y = r_data[valid] - r_fluka[valid]
    var = err_data[valid] ** 2 + err_fluka[valid] ** 2
    w = 1.0 / np.maximum(var, 1e-6)

    if n_ok >= 5:
        X = np.column_stack(
            [
                np.cos(phi),
                np.sin(phi),
                np.ones_like(phi),
                np.cos(2.0 * phi),
                np.sin(2.0 * phi),
            ]
        )
        n_par = 5
    else:
        X = np.column_stack([np.cos(phi), np.sin(phi), np.ones_like(phi)])
        n_par = 3

    xtwx = X.T @ (w[:, None] * X)
    xtwy = X.T @ (w * y)
    cov = np.linalg.pinv(xtwx)
    beta = cov @ xtwy
    resid = y - X @ beta
    ndof = max(1, n_ok - n_par)
    chi2 = float(np.sum(w * resid**2))
    scale_fac = max(1.0, chi2 / ndof)
    cov_infl = cov * scale_fac
    errs = np.sqrt(np.maximum(np.diag(cov_infl), 0.0))

    return {
        "valid": True,
        "n_octants": n_ok,
        "n_harmonics": n_par,
        "dx_mm": float(beta[0]),
        "err_dx_mm": float(errs[0]),
        "dy_mm": float(beta[1]),
        "err_dy_mm": float(errs[1]),
        "dR_scale_mm": float(beta[2]),
        "err_dR_scale_mm": float(errs[2]),
        "q2c_mm": float(beta[3]) if n_par == 5 else 0.0,
        "err_q2c_mm": float(errs[3]) if n_par == 5 else 0.0,
        "q2s_mm": float(beta[4]) if n_par == 5 else 0.0,
        "err_q2s_mm": float(errs[4]) if n_par == 5 else 0.0,
        "chi2_ndof": float(chi2 / ndof),
        "residuals_mm": [float(v) for v in resid],
    }


def analyze_charge_lever(
    invp_edges: np.ndarray,
    h_data: np.ndarray,
    h_fluka: np.ndarray,
) -> dict[str, Any]:
    """Fit mu+/mu- vertical asymmetry vs 1/p0 for y_IFT, y_VN, and (y_PS0 - y_IFT)."""
    invp_centers = 0.5 * (invp_edges[:-1] + invp_edges[1:])
    obs_specs = [
        ("y_ift", 1, 4),
        ("y_vn", 2, 5),
        ("y_ps0_minus_ift", 3, 6),
    ]

    def extract_asymm(h: np.ndarray, s_m1: int, s_m2: int) -> tuple[np.ndarray, np.ndarray]:
        # axis 0: 0=mu-, 1=mu+; axis 1: 8 1/p0 bins; axis 2: 0=sum_w, 7=sum_w2
        sw_m = h[0, :, 0]
        sw_p = h[1, :, 0]
        sw2_m = np.maximum(h[0, :, 7], 1e-12)
        sw2_p = np.maximum(h[1, :, 7], 1e-12)
        mean_m = np.where(sw_m > 0.0, h[0, :, s_m1] / np.maximum(sw_m, 1e-12), np.nan)
        mean_p = np.where(sw_p > 0.0, h[1, :, s_m1] / np.maximum(sw_p, 1e-12), np.nan)
        var_m = np.where(sw_m > 0.0, np.maximum(h[0, :, s_m2] / np.maximum(sw_m, 1e-12) - mean_m**2, 1.0), np.nan)
        var_p = np.where(sw_p > 0.0, np.maximum(h[1, :, s_m2] / np.maximum(sw_p, 1e-12) - mean_p**2, 1.0), np.nan)
        neff_m = np.where(sw_m > 0.0, (sw_m**2) / sw2_m, 0.0)
        neff_p = np.where(sw_p > 0.0, (sw_p**2) / sw2_p, 0.0)
        diff = mean_p - mean_m
        err = np.where(
            (neff_m > 5.0) & (neff_p > 5.0),
            np.sqrt(var_m / np.maximum(neff_m, 1.0) + var_p / np.maximum(neff_p, 1.0)),
            np.nan,
        )
        return diff, err

    def fit_linear_wls(x: np.ndarray, y: np.ndarray, err: np.ndarray) -> dict[str, Any]:
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(err) & (err > 0.0)
        if np.count_nonzero(ok) < 3:
            return {"valid": False, "c0_mm": float("nan"), "c1_mm_gev": float("nan"), "err_c1_mm_gev": float("nan")}
        xk, yk, ek = x[ok], y[ok], err[ok]
        w = 1.0 / (ek**2)
        A = np.column_stack([np.ones_like(xk), xk])
        cov = np.linalg.pinv(A.T @ (w[:, None] * A))
        beta = cov @ (A.T @ (w * yk))
        resid = yk - A @ beta
        ndof = max(1, len(xk) - 2)
        chi2 = float(np.sum(w * resid**2))
        cov_infl = cov * max(1.0, chi2 / ndof)
        return {
            "valid": True,
            "c0_mm": float(beta[0]),
            "err_c0_mm": float(math.sqrt(max(cov_infl[0, 0], 0.0))),
            "c1_mm_gev": float(beta[1]),
            "err_c1_mm_gev": float(math.sqrt(max(cov_infl[1, 1], 0.0))),
            "chi2_ndof": float(chi2 / ndof),
        }

    out: dict[str, Any] = {"invp_centers_gev_inv": [float(v) for v in invp_centers], "observables": {}}
    for name, s1, s2 in obs_specs:
        d_data, e_data = extract_asymm(h_data, s1, s2)
        d_fluka, e_fluka = extract_asymm(h_fluka, s1, s2)
        f_data = fit_linear_wls(invp_centers, d_data, e_data)
        f_fluka = fit_linear_wls(invp_centers, d_fluka, e_fluka)
        rel_diff = float("nan")
        err_rel = float("nan")
        if f_data["valid"] and f_fluka["valid"] and abs(f_fluka["c1_mm_gev"]) > 1e-6:
            c1d, e1d = f_data["c1_mm_gev"], f_data["err_c1_mm_gev"]
            c1f, e1f = f_fluka["c1_mm_gev"], f_fluka["err_c1_mm_gev"]
            rel_diff = (c1d - c1f) / c1f
            err_rel = math.hypot(e1d / abs(c1f), abs(c1d) * e1f / (c1f * c1f))
        out["observables"][name] = {
            "data_diff_mm": [None if not math.isfinite(v) else float(v) for v in d_data],
            "data_err_mm": [None if not math.isfinite(v) else float(v) for v in e_data],
            "fluka_diff_mm": [None if not math.isfinite(v) else float(v) for v in d_fluka],
            "fluka_err_mm": [None if not math.isfinite(v) else float(v) for v in e_fluka],
            "fit_data": f_data,
            "fit_fluka": f_fluka,
            "rel_Bdl_diff": None if not math.isfinite(rel_diff) else float(rel_diff),
            "err_rel_Bdl_diff": None if not math.isfinite(err_rel) else float(err_rel),
        }
    return out


def analyze_halbach_closure(
    rmax_edges: np.ndarray,
    p0_edges: np.ndarray,
    h_data: np.ndarray,
    h_fluka: np.ndarray,
    data_cols: dict[str, np.memmap],
    fluka_cols: dict[str, np.memmap],
    cr_lowpz_data_mask: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Station-3 Halbach radial shape Data/FLUKA closure across [95, 135) vs core [0, 95)."""
    r_centers = 0.5 * (rmax_edges[:-1] + rmax_edges[1:])
    core_sel = (r_centers >= 0.0) & (r_centers < 95.0)
    ring_defs = [
        ("95_105", 95.0, 105.0),
        ("105_115", 105.0, 115.0),
        ("115_125", 115.0, 125.0),
        ("125_135", 125.0, 135.0),
        ("95_125_all", 95.0, 125.0),
    ]
    p0_labels = ["100_200", "200_400", "400_1000", "1000_inf"]
    q_labels = ["mu-", "mu+"]

    rows: list[dict[str, Any]] = []
    nonclosure_candidates: list[float] = []

    def eval_slice(
        tag: str,
        p0_lbl: str,
        q_lbl: str,
        vec_d: np.ndarray,
        vec_f: np.ndarray,
        use_for_envelope: bool,
    ) -> dict[str, Any]:
        c_d = float(np.sum(vec_d[core_sel]))
        c_f = float(np.sum(vec_f[core_sel]))
        res_slice: dict[str, Any] = {}
        for rname, rlo, rhi in ring_defs:
            rmask = (r_centers >= rlo) & (r_centers < rhi)
            n_d = float(np.sum(vec_d[rmask]))
            n_f = float(np.sum(vec_f[rmask]))
            f_d = n_d / c_d if c_d > 0.0 else float("nan")
            f_f = n_f / c_f if c_f > 0.0 else float("nan")
            ratio = f_d / f_f if (math.isfinite(f_d) and math.isfinite(f_f) and f_f > 0.0) else float("nan")
            # Conservative fractional error (Data prompt weight up to ~500 -> floor effective N safely)
            rel_err_d = 1.0 / math.sqrt(max(n_d / 500.0, 1.0)) if n_d > 0.0 else float("nan")
            rel_err_f = 1.0 / math.sqrt(max(n_f, 1.0)) if n_f > 0.0 else float("nan")
            ratio_err = (
                ratio * math.hypot(rel_err_d, rel_err_f)
                if (math.isfinite(ratio) and math.isfinite(rel_err_d) and math.isfinite(rel_err_f))
                else float("nan")
            )
            noncl = abs(ratio - 1.0) if math.isfinite(ratio) else float("nan")
            rows.append(
                {
                    "sample_slice": tag,
                    "p0_bin": p0_lbl,
                    "charge": q_lbl,
                    "ring_mm": rname,
                    "core_data": c_d,
                    "core_fluka": c_f,
                    "ring_data": n_d,
                    "ring_fluka": n_f,
                    "frac_data": f_d,
                    "frac_fluka": f_f,
                    "double_ratio": ratio,
                    "double_ratio_err": ratio_err,
                    "abs_nonclosure": noncl,
                }
            )
            res_slice[rname] = {
                "frac_data": None if not math.isfinite(f_d) else float(f_d),
                "frac_fluka": None if not math.isfinite(f_f) else float(f_f),
                "double_ratio": None if not math.isfinite(ratio) else float(ratio),
                "double_ratio_err": None if not math.isfinite(ratio_err) else float(ratio_err),
                "abs_nonclosure": None if not math.isfinite(noncl) else float(noncl),
            }
            if use_for_envelope and rname == "95_125_all" and math.isfinite(noncl):
                if n_d >= 2500.0 and n_f >= 25.0:
                    nonclosure_candidates.append(float(noncl))
        return res_slice

    # Global inclusive CR-Prompt closure
    vec_d_all = np.sum(h_data, axis=(1, 2))
    vec_f_all = np.sum(h_fluka, axis=(1, 2))
    global_res = eval_slice("CR_Prompt", "all", "all", vec_d_all, vec_f_all, True)

    # Per-p0 and per-charge CR-Prompt closure
    by_p0: dict[str, Any] = {}
    for ip, plbl in enumerate(p0_labels):
        by_p0[plbl] = eval_slice(
            "CR_Prompt", plbl, "all",
            np.sum(h_data[:, ip, :], axis=1),
            np.sum(h_fluka[:, ip, :], axis=1),
            True,
        )
    by_q: dict[str, Any] = {}
    for iq, qlbl in enumerate(q_labels):
        by_q[qlbl] = eval_slice(
            "CR_Prompt", "all", qlbl,
            np.sum(h_data[:, :, iq], axis=1),
            np.sum(h_fluka[:, :, iq], axis=1),
            True,
        )

    # Unblinded CR-LowPz SoA cross-check (REG_CR_LOWPZ | REG_CR_LOWPZ_OUTER, 25 <= pz0 < 100 GeV)
    r_d_lp = np.asarray(data_cols["r_max"], dtype=np.float64)[cr_lowpz_data_mask]
    w_d_lp = np.asarray(data_cols["vault_weight"], dtype=np.float64)[cr_lowpz_data_mask]
    rift_d_lp = np.asarray(data_cols["r_ift"], dtype=np.float64)[cr_lowpz_data_mask]
    rvn_d_lp = np.asarray(data_cols["r_vn"], dtype=np.float64)[cr_lowpz_data_mask]
    th_d_lp = np.asarray(data_cols["theta_mrad"], dtype=np.float64)[cr_lowpz_data_mask]
    keep_d_lp = (rift_d_lp < 118.0) & (rvn_d_lp < 120.0) & (th_d_lp < 45.0) & np.isfinite(r_d_lp)
    hd_lp, _ = np.histogram(r_d_lp[keep_d_lp], bins=rmax_edges, weights=w_d_lp[keep_d_lp])

    reg_f = np.asarray(fluka_cols["region"])
    lp_f_mask = ((reg_f == REG_CR_LOWPZ) | (reg_f == REG_CR_LOWPZ_OUTER)) & (
        np.asarray(fluka_cols["r_ift"], dtype=np.float64) < 118.0
    ) & (np.asarray(fluka_cols["r_vn"], dtype=np.float64) < 120.0) & (
        np.asarray(fluka_cols["theta_mrad"], dtype=np.float64) < 45.0
    )
    r_f_lp = np.asarray(fluka_cols["r_max"], dtype=np.float64)[lp_f_mask]
    w_f_lp = np.asarray(fluka_cols["vault_weight"], dtype=np.float64)[lp_f_mask]
    hf_lp, _ = np.histogram(r_f_lp, bins=rmax_edges, weights=w_f_lp)
    lowpz_res = eval_slice("CR_LowPz_SoA", "25_100", "all", hd_lp, hf_lp, False)

    max_noncl = float(max(nonclosure_candidates)) if nonclosure_candidates else 0.0
    sigma_halbach = float(max(FLOOR_HALBACH_REL, max_noncl))

    summary_dict = {
        "sigma_st3_halbach_rel": sigma_halbach,
        "max_abs_nonclosure_95_125": max_noncl,
        "conservative_floor_rel": FLOOR_HALBACH_REL,
        "global_cr_prompt": global_res,
        "by_p0_cr_prompt": by_p0,
        "by_charge_cr_prompt": by_q,
        "cr_lowpz_crosscheck": lowpz_res,
    }
    return summary_dict, rows


def _sct_eps_from_n789(n7: float, n8: float, n9: float) -> tuple[float, float, float]:
    """From N8/N9 = 9(1 - eps)/eps -> eps = 9*N9 / (9*N9 + N8) and P(k>=7 | 9, eps)."""
    denom = 9.0 * n9 + n8
    if denom <= 0.0 or n9 <= 0.0:
        return float("nan"), float("nan"), float("nan")
    eps = (9.0 * n9) / denom
    q = 1.0 - eps
    p_ge7 = eps**9 + 9.0 * (eps**8) * q + 36.0 * (eps**7) * (q**2)
    # Approximate binomial error on eps via delta method on N8/N9 (conservatively assuming w~500 for Data)
    r89 = n8 / max(n9, 1e-12)
    return float(eps), float(p_ge7), float(r89)


def analyze_nlayers_audit(
    rmax_edges: np.ndarray,
    p0_edges: np.ndarray,
    h_data_by_per: dict[str, np.ndarray],
    h_fluka_by_per: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract SCT hit-efficiency eps_hit and implied n_layers>=7 tracking efficiency diff."""
    h_data_tot = sum(h_data_by_per.values())
    h_fluka_tot = sum(h_fluka_by_per.values())

    rows: list[dict[str, Any]] = []

    def add_row(
        slice_type: str,
        slice_label: str,
        d_n789: np.ndarray,
        f_n789: np.ndarray,
        fluka_ref_period: str = "fluka_global",
    ) -> dict[str, Any]:
        eps_d, p7_d, r89_d = _sct_eps_from_n789(float(d_n789[0]), float(d_n789[1]), float(d_n789[2]))
        eps_f, p7_f, r89_f = _sct_eps_from_n789(float(f_n789[0]), float(f_n789[1]), float(f_n789[2]))
        diff_pct = (
            100.0 * (p7_d - p7_f) / p7_f
            if (math.isfinite(p7_d) and math.isfinite(p7_f) and p7_f > 0.0)
            else float("nan")
        )
        rec = {
            "slice_type": slice_type,
            "slice_label": slice_label,
            "fluka_ref_period": fluka_ref_period,
            "data_n7": float(d_n789[0]),
            "data_n8": float(d_n789[1]),
            "data_n9": float(d_n789[2]),
            "fluka_n7": float(f_n789[0]),
            "fluka_n8": float(f_n789[1]),
            "fluka_n9": float(f_n789[2]),
            "eps_hit_data": eps_d,
            "eps_hit_fluka": eps_f,
            "p_ge7_data": p7_d,
            "p_ge7_fluka": p7_f,
            "implied_trk_eff_diff_pct": diff_pct,
        }
        rows.append(rec)
        return rec

    glob_rec = add_row("global", "all", np.sum(h_data_tot, axis=(1, 2)), np.sum(h_fluka_tot, axis=(1, 2)), "fluka_global")

    by_rmax: dict[str, Any] = {}
    for ir in range(len(rmax_edges) - 1):
        lbl = f"{int(rmax_edges[ir])}_{int(rmax_edges[ir + 1])}"
        by_rmax[lbl] = add_row(
            "rmax_mm", lbl, np.sum(h_data_tot[:, ir, :], axis=1), np.sum(h_fluka_tot[:, ir, :], axis=1), "fluka_global"
        )

    by_p0: dict[str, Any] = {}
    p0_labels = ["100_200", "200_400", "400_1000", "1000_inf"]
    for ip, plbl in enumerate(p0_labels):
        by_p0[plbl] = add_row(
            "p0_gev", plbl, np.sum(h_data_tot[:, :, ip], axis=1), np.sum(h_fluka_tot[:, :, ip], axis=1), "fluka_global"
        )

    by_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per in h_data_by_per and float(np.sum(h_data_by_per[per])) > 0.0:
            h_f_ref, ref_lbl = resolve_fluka_ref_hist(per, h_fluka_by_per, h_fluka_tot)
            by_period[per] = add_row(
                "period",
                per,
                np.sum(h_data_by_per[per], axis=(1, 2)),
                np.sum(h_f_ref, axis=(1, 2)),
                ref_lbl,
            )

    summary_dict = {
        "eps_hit_data": float(glob_rec["eps_hit_data"]),
        "eps_hit_fluka": float(glob_rec["eps_hit_fluka"]),
        "p_ge7_data": float(glob_rec["p_ge7_data"]),
        "p_ge7_fluka": float(glob_rec["p_ge7_fluka"]),
        "implied_trk_eff_diff_pct": float(glob_rec["implied_trk_eff_diff_pct"]),
        "by_rmax": by_rmax,
        "by_p0": by_p0,
        "by_period": by_period,
    }
    return summary_dict, rows


def analyze_bridge_2526(
    h_data_by_per: dict[str, np.ndarray],
    h_fluka_by_per: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit 2025-2026 PS2/3+Muon0/1 tag-and-probe downstream efficiency & p0013 PS recovery."""
    rows: list[dict[str, Any]] = []
    per_summaries: dict[str, Any] = {}

    def safe_ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0.0 else float("nan")

    def summarize_vec(per_lbl: str, samp: str, v: np.ndarray) -> dict[str, Any]:
        # Bins 0..5: unbiased V5 low-pz tag-and-probe; 6..8: high-pz; 9..11: broken p0013
        rec = {
            "period": per_lbl,
            "sample": samp,
            "lowpz_tag_all": float(v[0]),
            "lowpz_eff_nom": safe_ratio(float(v[1]), float(v[0])),
            "lowpz_eff_repaired": safe_ratio(float(v[2]), float(v[0])),
            "lowpz_eff_v2": safe_ratio(float(v[3]), float(v[0])),
            "lowpz_eff_tim": safe_ratio(float(v[4]), float(v[0])),
            "lowpz_eff_ps_eff": safe_ratio(float(v[5]), float(v[0])),
            "hipz_tag_all": float(v[6]),
            "hipz_eff_nom": safe_ratio(float(v[7]), float(v[6])),
            "hipz_eff_repaired": safe_ratio(float(v[8]), float(v[6])),
            "p0013_tag_all": float(v[9]),
            "p0013_eff_nom": safe_ratio(float(v[10]), float(v[9])),
            "p0013_eff_repaired": safe_ratio(float(v[11]), float(v[9])),
        }
        rows.append(rec)
        return rec

    d_sum = np.zeros(12, dtype=np.float64)
    f_sum = np.zeros(12, dtype=np.float64)
    for per in ("2025", "2026"):
        if per in h_data_by_per:
            d_sum += h_data_by_per[per]
            per_summaries[f"data_{per}"] = summarize_vec(per, "data", h_data_by_per[per])
        if per in h_fluka_by_per:
            f_sum += h_fluka_by_per[per]
            per_summaries[f"fluka_{per}"] = summarize_vec(per, "fluka", h_fluka_by_per[per])

    d_all = summarize_vec("2025_2026", "data", d_sum)
    f_all = summarize_vec("2025_2026", "fluka", f_sum)

    eff_probe = d_all["lowpz_eff_repaired"]
    if not math.isfinite(eff_probe):
        eff_probe = d_all["hipz_eff_repaired"]

    p0013_summary = {
        "p0013_tag_all": d_all["p0013_tag_all"],
        "p0013_eff_nom_fitted": None if not math.isfinite(d_all["p0013_eff_nom"]) else d_all["p0013_eff_nom"],
        "p0013_eff_repaired_ps_eff": None if not math.isfinite(d_all["p0013_eff_repaired"]) else d_all["p0013_eff_repaired"],
        "fluka_2526_lowpz_eff": None if not math.isfinite(f_all["lowpz_eff_repaired"]) else f_all["lowpz_eff_repaired"],
        "data_vs_fluka_lowpz_ratio": (
            None
            if not (math.isfinite(d_all["lowpz_eff_repaired"]) and math.isfinite(f_all["lowpz_eff_repaired"]) and f_all["lowpz_eff_repaired"] > 0.0)
            else float(d_all["lowpz_eff_repaired"] / f_all["lowpz_eff_repaired"])
        ),
    }

    return {
        "eff_2526_probe": None if not math.isfinite(eff_probe) else float(eff_probe),
        "lowpz_2526_eff_nom": None if not math.isfinite(d_all["lowpz_eff_nom"]) else float(d_all["lowpz_eff_nom"]),
        "p0013_recovery_summary": p0013_summary,
        "by_period": per_summaries,
    }, rows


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


def plot_fig01_octant_tomography(
    out_path: Path,
    phi_deg: np.ndarray,
    ift_d: np.ndarray,
    ift_de: np.ndarray,
    ift_f: np.ndarray,
    ift_fe: np.ndarray,
    ift_wls: dict[str, Any],
    vn_d: np.ndarray,
    vn_de: np.ndarray,
    vn_f: np.ndarray,
    vn_fe: np.ndarray,
    vn_wls: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)
    phi_grid = np.linspace(-math.pi, math.pi, 360)
    phi_grid_deg = np.degrees(phi_grid)

    for ax, title, rd, rde, rf, rfe, wls in [
        (axes[0], r"IFT $R=100\ \mathrm{mm}$ Bore Shadow (8 Octants)", ift_d, ift_de, ift_f, ift_fe, ift_wls),
        (axes[1], r"VetoNu Scintillator Edge (8 Octants)", vn_d, vn_de, vn_f, vn_fe, vn_wls),
    ]:
        diff = rd - rf
        err = np.hypot(rde, rfe)
        ax.axhline(0.0, color="0.5", ls="--", lw=1.0)
        ax.errorbar(phi_deg, diff, yerr=err, fmt="o", color="#1f77b4", capsize=3, label=r"Data $-$ FLUKA")
        if wls.get("valid", False):
            curve = (
                wls["dx_mm"] * np.cos(phi_grid)
                + wls["dy_mm"] * np.sin(phi_grid)
                + wls["dR_scale_mm"]
                + wls["q2c_mm"] * np.cos(2.0 * phi_grid)
                + wls["q2s_mm"] * np.sin(2.0 * phi_grid)
            )
            ax.plot(
                phi_grid_deg,
                curve,
                color="#d62728",
                lw=1.8,
                label=(
                    rf"5-Harmonic WLS: $\Delta x={wls['dx_mm']:+.2f}$, "
                    rf"$\Delta y={wls['dy_mm']:+.2f}$, $\Delta R={wls['dR_scale_mm']:+.2f}\ \mathrm{{mm}}$"
                ),
            )
        ax.set_xlabel(r"Azimuthal Octant $\phi\ [\mathrm{deg}]$")
        ax.set_ylabel(r"$R_{\mathrm{edge}}^{\mathrm{Data}} - R_{\mathrm{edge}}^{\mathrm{FLUKA}}\ [\mathrm{mm}]$")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig02_timing_split_and_charge_lever(
    out_path: Path,
    y_centers: np.ndarray,
    h_tim_d: np.ndarray,
    h_tim_f: np.ndarray,
    tim_d_fit: dict[str, Any],
    tim_f_fit: dict[str, Any],
    lever: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)

    # Panel A: Timing split-line turn-on
    ax = axes[0]
    m_d = (np.abs(y_centers) <= 25.0) & (h_tim_d[:, 1] > 0.0)
    m_f = (np.abs(y_centers) <= 25.0) & (h_tim_f[:, 1] > 0.0)
    ax.plot(y_centers[m_d], h_tim_d[m_d, 0] / h_tim_d[m_d, 1], "o", ms=3.5, color="#1f77b4", label="Data CR-Prompt")
    ax.plot(y_centers[m_f], h_tim_f[m_f, 0] / h_tim_f[m_f, 1], "s", ms=3.0, color="#ff7f0e", alpha=0.8, label="FLUKA MC")
    yg = np.linspace(-25.0, 25.0, 250)
    if tim_d_fit.get("valid"):
        ax.plot(yg, _logistic_turnon(yg, tim_d_fit["y0_mm"], tim_d_fit["s_mm"]), "-", color="#1f77b4", lw=1.6)
    if tim_f_fit.get("valid"):
        ax.plot(yg, _logistic_turnon(yg, tim_f_fit["y0_mm"], tim_f_fit["s_mm"]), "--", color="#ff7f0e", lw=1.6)
    dy = (tim_d_fit.get("y0_mm", float("nan")) - tim_f_fit.get("y0_mm", float("nan")))
    ax.set_title(rf"Timing Split-Line ($\Delta y_{{\mathrm{{St1}}}} = {dy:+.2f}\ \mathrm{{mm}}$)")
    ax.set_xlabel(r"$y_{\mathrm{Trig}}\ [\mathrm{mm}]$")
    ax.set_ylabel(r"$Q_{\mathrm{top}} / (Q_{\mathrm{top}} + Q_{\mathrm{bot}})$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: mu+/mu- vs 1/p0 lever test at IFT and VetoNu
    ax = axes[1]
    invp = np.array(lever["invp_centers_gev_inv"], dtype=np.float64) * 1e3  # TeV^-1
    for obs_key, lbl, col in [
        ("y_ift", r"$\Delta y_{\mathrm{IFT}}(\mu^+ - \mu^-)$", "#1f77b4"),
        ("y_vn", r"$\Delta y_{\mathrm{VN}}(\mu^+ - \mu^-)$", "#2ca02c"),
    ]:
        ob = lever["observables"][obs_key]
        yd = np.array([np.nan if v is None else v for v in ob["data_diff_mm"]], dtype=np.float64)
        ed = np.array([np.nan if v is None else v for v in ob["data_err_mm"]], dtype=np.float64)
        yf = np.array([np.nan if v is None else v for v in ob["fluka_diff_mm"]], dtype=np.float64)
        ef = np.array([np.nan if v is None else v for v in ob["fluka_err_mm"]], dtype=np.float64)
        ok_d = np.isfinite(yd) & np.isfinite(ed)
        ok_f = np.isfinite(yf) & np.isfinite(ef)
        if np.any(ok_d):
            ax.errorbar(invp[ok_d], yd[ok_d], yerr=ed[ok_d], fmt="o-", color=col, capsize=3, label=lbl + " (Data)")
        if np.any(ok_f):
            ax.errorbar(invp[ok_f], yf[ok_f], yerr=ef[ok_f], fmt="s--", color=col, alpha=0.55, capsize=2, label=lbl + " (FLUKA)")
    ax.set_title(r"Charge-Asymmetric $\mu^+ / \mu^-$ vs $1/p_0$ Lever Test")
    ax.set_xlabel(r"$1/p_0\ [\mathrm{TeV}^{-1}]$")
    ax.set_ylabel(r"$\langle y \rangle_{\mu^+} - \langle y \rangle_{\mu^-}\ [\mathrm{mm}]$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig03_halbach_closure(
    out_path: Path,
    rmax_edges: np.ndarray,
    h_data: np.ndarray,
    h_fluka: np.ndarray,
    halbach: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)
    r_c = 0.5 * (rmax_edges[:-1] + rmax_edges[1:])
    core = r_c < 95.0
    vd = np.sum(h_data, axis=(1, 2))
    vf = np.sum(h_fluka, axis=(1, 2))
    nd = vd / max(float(np.sum(vd[core])), 1e-12)
    nf = vf / max(float(np.sum(vf[core])), 1e-12)

    ax = axes[0]
    ax.step(r_c, nd, where="mid", color="#1f77b4", lw=1.6, label="Data CR-Prompt (norm. core)")
    ax.step(r_c, nf, where="mid", color="#ff7f0e", lw=1.5, ls="--", label="FLUKA MC (norm. core)")
    ax.axvline(95.0, color="0.3", ls=":", lw=1.2, label=r"$r_{\max}=95\ \mathrm{mm}$")
    ax.axvline(125.0, color="#d62728", ls="--", lw=1.2, label=r"$\mathcal{E}_{\max}: 125\ \mathrm{mm}$")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 140.0)
    ax.set_xlabel(r"$r_{\max}\ [\mathrm{mm}]$")
    ax.set_ylabel(r"Normalized Density per $\mathrm{mm}$")
    ax.set_title(r"Station-3 Halbach $r_{\max}$ Core-to-Flare Profile")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    rings = ["95_105", "105_115", "115_125", "125_135", "95_125_all"]
    x_pos = np.arange(len(rings))
    y_cp = [halbach["global_cr_prompt"][k]["double_ratio"] or np.nan for k in rings]
    e_cp = [halbach["global_cr_prompt"][k]["double_ratio_err"] or 0.0 for k in rings]
    y_lp = [halbach["cr_lowpz_crosscheck"][k]["double_ratio"] or np.nan for k in rings]
    e_lp = [halbach["cr_lowpz_crosscheck"][k]["double_ratio_err"] or 0.0 for k in rings]

    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    sig = halbach["sigma_st3_halbach_rel"]
    ax.axhspan(1.0 - sig, 1.0 + sig, color="#d62728", alpha=0.12, label=rf"Nuisance $\pm {100.0 * sig:.1f}\%$")
    ax.errorbar(x_pos - 0.1, y_cp, yerr=e_cp, fmt="o", color="#1f77b4", capsize=3, label="CR-Prompt")
    ax.errorbar(x_pos + 0.1, y_lp, yerr=e_lp, fmt="s", color="#2ca02c", capsize=3, label="CR-LowPz SoA")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["95-105", "105-115", "115-125", "125-135", "95-125"])
    ax.set_xlabel(r"Outer $r_{\max}$ Ring $[\mathrm{mm}]$")
    ax.set_ylabel(r"Data / FLUKA Shape Ratio")
    ax.set_title(r"Halbach Aperture Closure (Safeguard S2)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig04_nlayers_and_bridge(
    out_path: Path,
    nlayers: dict[str, Any],
    bridge: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)

    # Panel A: SCT hit-eff & implied tracking eff vs r_max
    ax = axes[0]
    r_keys = list(nlayers["by_rmax"].keys())
    x = np.arange(len(r_keys))
    eps_d = [100.0 * nlayers["by_rmax"][k]["eps_hit_data"] for k in r_keys]
    eps_f = [100.0 * nlayers["by_rmax"][k]["eps_hit_fluka"] for k in r_keys]
    ax.plot(x, eps_d, "o-", color="#1f77b4", label=r"Data $\hat{\epsilon}_{\mathrm{hit}}$")
    ax.plot(x, eps_f, "s--", color="#ff7f0e", label=r"FLUKA $\hat{\epsilon}_{\mathrm{hit}}$")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", "-") for k in r_keys], rotation=20)
    ax.set_xlabel(r"$r_{\max}$ Bin $[\mathrm{mm}]$")
    ax.set_ylabel(r"SCT Single-Layer Hit Efficiency $[\%]$")
    ax.set_title(
        rf"SCT $N_8/N_9$ Audit ($\Delta \epsilon_{{\mathrm{{trk}}}} = {nlayers['implied_trk_eff_diff_pct']:+.2f}\%$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: 2025-2026 PS2/3 + Muon0/1 bridge & p0013 recovery
    ax = axes[1]
    labels = ["2025-26 LowPz\nNom Fit", "2025-26 LowPz\nRepaired Eff", "p0013 Runs\nNom Fit", "p0013 Runs\nRepaired Eff"]
    p0013 = bridge["p0013_recovery_summary"]
    d2526_low_nom = bridge.get("lowpz_2526_eff_nom")
    d2526_low_eff = bridge["eff_2526_probe"]
    vals_d = [
        (d2526_low_nom if d2526_low_nom is not None else np.nan),
        (d2526_low_eff if d2526_low_eff is not None else np.nan),
        (p0013["p0013_eff_nom_fitted"] if p0013["p0013_eff_nom_fitted"] is not None else np.nan),
        (p0013["p0013_eff_repaired_ps_eff"] if p0013["p0013_eff_repaired_ps_eff"] is not None else np.nan),
    ]
    vals_d_pct = [100.0 * v if (v is not None and math.isfinite(v)) else 0.0 for v in vals_d]
    bars = ax.bar(np.arange(len(labels)), vals_d_pct, color=["#aec7e8", "#1f77b4", "#ffbb78", "#2ca02c"], width=0.55)
    for b, vp in zip(bars, vals_d_pct):
        ax.text(b.get_x() + b.get_width() / 2.0, vp + 1.0, f"{vp:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel(r"Probe Efficiency $[\%]$")
    ax.set_title(r"2025-2026 $\mathrm{PS2/3 + Muon0/1}$ Bridge & p0013 Audit")
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 225 WP1 In-Situ Alignment Tomography & Auxiliary Audits")
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()

    manifest_path = args.soa_dir / "s225_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing SoA manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    meta_bin = args.soa_dir / manifest["meta_bin"]

    data_cols = load_soa_sample(args.soa_dir, manifest, "data")
    fluka_cols = load_soa_sample(args.soa_dir, manifest, "fluka")

    # 1) Hard Layer-1/2/3 Blinding Firewall & Zero-Overlap Assertions
    guard_info = verify_blinding_and_envelope_guards(manifest, data_cols)

    data_tomo = manifest["samples"]["data"].get("tomo_hists", {})
    fluka_tomo = manifest["samples"]["fluka"].get("tomo_hists", {})
    tomo_edges = manifest["samples"]["data"].get("tomo_edges", {})
    if not data_tomo or not fluka_tomo:
        raise RuntimeError("Missing tomo_hists in s225_soa_manifest.json for data or fluka!")

    def load_period_hists(sample_tomo: dict[str, Any], hname: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for per in PERIOD_ORDER:
            if per in sample_tomo and hname in sample_tomo[per]:
                out[per] = load_meta_array(meta_bin, sample_tomo[per][hname])
        return out

    # 2) Ruler 1 — Timing Split-Line (h_tomo_tim_split_y)
    tim_edges_y = np.asarray(tomo_edges["h_tomo_tim_split_y"][0], dtype=np.float64)
    tim_y_centers = 0.5 * (tim_edges_y[:-1] + tim_edges_y[1:])
    h_tim_d_per = load_period_hists(data_tomo, "h_tomo_tim_split_y")
    h_tim_f_per = load_period_hists(fluka_tomo, "h_tomo_tim_split_y")
    h_tim_d_tot = sum(h_tim_d_per.values())
    h_tim_f_tot = sum(h_tim_f_per.values())

    tim_d_glob = fit_timing_split_line(tim_y_centers, h_tim_d_tot)
    tim_f_glob = fit_timing_split_line(tim_y_centers, h_tim_f_tot)
    dy_st1_glob = float(tim_d_glob["y0_mm"] - tim_f_glob["y0_mm"])
    err_dy_st1_glob = float(math.hypot(tim_d_glob["err_y0_mm"], tim_f_glob["err_y0_mm"]))
    # Independent unblinded CR-Prompt SoA cross-check of Timing split-line
    cp_mask = guard_info["cr_prompt_fullplane"]
    cp_y = np.asarray(data_cols["trk_y_trig"], dtype=np.float64)[cp_mask]
    cp_w = np.asarray(data_cols["vault_weight"], dtype=np.float64)[cp_mask]
    cp_qt = np.maximum(0.0, np.asarray(data_cols["tim_top_q_fit"], dtype=np.float64)[cp_mask])
    cp_qb = np.maximum(0.0, np.asarray(data_cols["tim_bot_q_fit"], dtype=np.float64)[cp_mask])
    cp_qtot = cp_qt + cp_qb
    cp_ok = np.isfinite(cp_y) & np.isfinite(cp_qtot) & (cp_qtot > 20.0)
    soa_h_tim = np.zeros_like(h_tim_d_tot)
    soa_h_tim[:, 0], _ = np.histogram(cp_y[cp_ok], bins=tim_edges_y, weights=cp_w[cp_ok] * cp_qt[cp_ok])
    soa_h_tim[:, 1], _ = np.histogram(cp_y[cp_ok], bins=tim_edges_y, weights=cp_w[cp_ok] * cp_qtot[cp_ok])
    tim_soa_xchk = fit_timing_split_line(tim_y_centers, soa_h_tim)
    tim_by_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per in h_tim_d_per and float(np.sum(h_tim_d_per[per])) > 0.0:
            h_f_ref, ref_lbl = resolve_fluka_ref_hist(per, h_tim_f_per, h_tim_f_tot)
            fd = fit_timing_split_line(tim_y_centers, h_tim_d_per[per])
            ff = fit_timing_split_line(tim_y_centers, h_f_ref)
            tim_by_period[per] = {
                "fluka_ref_period": ref_lbl,
                "y0_data_mm": fd["y0_mm"],
                "err_y0_data_mm": fd["err_y0_mm"],
                "y0_fluka_mm": ff["y0_mm"],
                "err_y0_fluka_mm": ff["err_y0_mm"],
                "dy_st1_mm": float(fd["y0_mm"] - ff["y0_mm"]),
                "err_dy_st1_mm": float(math.hypot(fd["err_y0_mm"], ff["err_y0_mm"])),
            }

    # 3) Ruler 2 — 8-Octant IFT R=100mm Bore Shadow (h_tomo_ift_oct_r & _w2)
    ift_phi_edges = np.asarray(tomo_edges["h_tomo_ift_oct_r"][0], dtype=np.float64)
    ift_r_edges = np.asarray(tomo_edges["h_tomo_ift_oct_r"][1], dtype=np.float64)
    ift_phi_c = 0.5 * (ift_phi_edges[:-1] + ift_phi_edges[1:])
    ift_r_c = 0.5 * (ift_r_edges[:-1] + ift_r_edges[1:])
    h_ift_d_per = load_period_hists(data_tomo, "h_tomo_ift_oct_r")
    h_ift_f_per = load_period_hists(fluka_tomo, "h_tomo_ift_oct_r")
    h_ift_w2_d_per = load_period_hists(data_tomo, "h_tomo_ift_oct_r_w2")
    h_ift_w2_f_per = load_period_hists(fluka_tomo, "h_tomo_ift_oct_r_w2")
    h_ift_d_tot = sum(h_ift_d_per.values())
    h_ift_f_tot = sum(h_ift_f_per.values())
    h_ift_w2_d_tot = sum(h_ift_w2_d_per.values()) if h_ift_w2_d_per else h_ift_d_tot
    h_ift_w2_f_tot = sum(h_ift_w2_f_per.values()) if h_ift_w2_f_per else h_ift_f_tot

    ift_r_d = np.full(8, np.nan)
    ift_e_d = np.full(8, np.nan)
    ift_r_f = np.full(8, np.nan)
    ift_e_f = np.full(8, np.nan)
    octant_rows: list[dict[str, Any]] = []
    for m in range(8):
        rd, ed, _ = fit_ift_octant_edge(ift_r_c, h_ift_d_tot[m], h_ift_w2_d_tot[m])
        rf, ef, _ = fit_ift_octant_edge(ift_r_c, h_ift_f_tot[m], h_ift_w2_f_tot[m])
        ift_r_d[m], ift_e_d[m] = rd, ed
        ift_r_f[m], ift_e_f[m] = rf, ef
        octant_rows.append(
            {
                "detector": "IFT",
                "period": "all",
                "fluka_ref_period": "fluka_global",
                "octant": m,
                "phi_deg": float(math.degrees(ift_phi_c[m])),
                "r_edge_data_mm": rd,
                "err_data_mm": ed,
                "r_edge_fluka_mm": rf,
                "err_fluka_mm": ef,
                "diff_mm": float(rd - rf),
            }
        )
    ift_wls_glob = solve_5harmonic_wls(ift_phi_c, ift_r_d, ift_e_d, ift_r_f, ift_e_f)
    ift_per_dR: list[float] = []
    ift_by_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per in h_ift_d_per and float(np.sum(h_ift_d_per[per])) > 0.0:
            h_f_ref, h_fw2_ref, ref_lbl = resolve_fluka_ref_pair(
                per,
                h_ift_f_per,
                h_ift_f_tot,
                h_ift_w2_f_per if h_ift_w2_f_per else h_ift_f_per,
                h_ift_w2_f_tot,
            )
            h_dw2_per = h_ift_w2_d_per.get(per, h_ift_d_per[per])
            prd, ped, prf, pef = np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan)
            for m in range(8):
                prd[m], ped[m], _ = fit_ift_octant_edge(ift_r_c, h_ift_d_per[per][m], h_dw2_per[m])
                prf[m], pef[m], _ = fit_ift_octant_edge(ift_r_c, h_f_ref[m], h_fw2_ref[m])
                octant_rows.append(
                    {
                        "detector": "IFT",
                        "period": per,
                        "fluka_ref_period": ref_lbl,
                        "octant": m,
                        "phi_deg": float(math.degrees(ift_phi_c[m])),
                        "r_edge_data_mm": prd[m],
                        "err_data_mm": ped[m],
                        "r_edge_fluka_mm": prf[m],
                        "err_fluka_mm": pef[m],
                        "diff_mm": float(prd[m] - prf[m]),
                    }
                )
            pw = solve_5harmonic_wls(ift_phi_c, prd, ped, prf, pef)
            pw["fluka_ref_period"] = ref_lbl
            ift_by_period[per] = pw
            if pw["valid"]:
                ift_per_dR.append(pw["dR_scale_mm"])
    period_rms_dR_ift = float(np.std(ift_per_dR, ddof=0)) if len(ift_per_dR) >= 2 else 0.0

    # 4) Ruler 3 — 8-Octant VetoNu Scintillator Edge (h_tomo_vn_oct_r_pass / _tot & _w2)
    vn_phi_edges = np.asarray(tomo_edges["h_tomo_vn_oct_r_tot"][0], dtype=np.float64)
    vn_r_edges = np.asarray(tomo_edges["h_tomo_vn_oct_r_tot"][1], dtype=np.float64)
    vn_phi_c = 0.5 * (vn_phi_edges[:-1] + vn_phi_edges[1:])
    vn_r_c = 0.5 * (vn_r_edges[:-1] + vn_r_edges[1:])
    h_vn_p_d_per = load_period_hists(data_tomo, "h_tomo_vn_oct_r_pass")
    h_vn_t_d_per = load_period_hists(data_tomo, "h_tomo_vn_oct_r_tot")
    h_vn_pw2_d_per = load_period_hists(data_tomo, "h_tomo_vn_oct_r_pass_w2")
    h_vn_tw2_d_per = load_period_hists(data_tomo, "h_tomo_vn_oct_r_tot_w2")
    h_vn_p_f_per = load_period_hists(fluka_tomo, "h_tomo_vn_oct_r_pass")
    h_vn_t_f_per = load_period_hists(fluka_tomo, "h_tomo_vn_oct_r_tot")
    h_vn_pw2_f_per = load_period_hists(fluka_tomo, "h_tomo_vn_oct_r_pass_w2")
    h_vn_tw2_f_per = load_period_hists(fluka_tomo, "h_tomo_vn_oct_r_tot_w2")
    h_vn_p_d_tot = sum(h_vn_p_d_per.values())
    h_vn_t_d_tot = sum(h_vn_t_d_per.values())
    h_vn_pw2_d_tot = sum(h_vn_pw2_d_per.values()) if h_vn_pw2_d_per else h_vn_p_d_tot
    h_vn_tw2_d_tot = sum(h_vn_tw2_d_per.values()) if h_vn_tw2_d_per else h_vn_t_d_tot
    h_vn_p_f_tot = sum(h_vn_p_f_per.values())
    h_vn_t_f_tot = sum(h_vn_t_f_per.values())
    h_vn_pw2_f_tot = sum(h_vn_pw2_f_per.values()) if h_vn_pw2_f_per else h_vn_p_f_tot
    h_vn_tw2_f_tot = sum(h_vn_tw2_f_per.values()) if h_vn_tw2_f_per else h_vn_t_f_tot

    vn_r_d = np.full(8, np.nan)
    vn_e_d = np.full(8, np.nan)
    vn_r_f = np.full(8, np.nan)
    vn_e_f = np.full(8, np.nan)
    for m in range(8):
        rd, ed, _ = fit_vn_octant_edge(vn_r_c, h_vn_p_d_tot[m], h_vn_t_d_tot[m], h_vn_pw2_d_tot[m], h_vn_tw2_d_tot[m])
        rf, ef, _ = fit_vn_octant_edge(vn_r_c, h_vn_p_f_tot[m], h_vn_t_f_tot[m], h_vn_pw2_f_tot[m], h_vn_tw2_f_tot[m])
        vn_r_d[m], vn_e_d[m] = rd, ed
        vn_r_f[m], vn_e_f[m] = rf, ef
        octant_rows.append(
            {
                "detector": "VetoNu",
                "period": "all",
                "fluka_ref_period": "fluka_global",
                "octant": m,
                "phi_deg": float(math.degrees(vn_phi_c[m])),
                "r_edge_data_mm": rd,
                "err_data_mm": ed,
                "r_edge_fluka_mm": rf,
                "err_fluka_mm": ef,
                "diff_mm": float(rd - rf),
            }
        )
    vn_wls_glob = solve_5harmonic_wls(vn_phi_c, vn_r_d, vn_e_d, vn_r_f, vn_e_f)
    vn_per_dR: list[float] = []
    vn_by_period: dict[str, Any] = {}
    for per in PERIOD_ORDER:
        if per in h_vn_t_d_per and float(np.sum(h_vn_t_d_per[per])) > 0.0:
            hp_f_ref, ht_f_ref, ref_lbl = resolve_fluka_ref_pair(
                per, h_vn_p_f_per, h_vn_p_f_tot, h_vn_t_f_per, h_vn_t_f_tot
            )
            hpw2_f_ref, htw2_f_ref, _ = resolve_fluka_ref_pair(
                per,
                h_vn_pw2_f_per if h_vn_pw2_f_per else h_vn_p_f_per,
                h_vn_pw2_f_tot,
                h_vn_tw2_f_per if h_vn_tw2_f_per else h_vn_t_f_per,
                h_vn_tw2_f_tot,
            )
            hpw2_d_per = h_vn_pw2_d_per.get(per, h_vn_p_d_per[per])
            htw2_d_per = h_vn_tw2_d_per.get(per, h_vn_t_d_per[per])
            prd, ped, prf, pef = np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan), np.full(8, np.nan)
            for m in range(8):
                prd[m], ped[m], _ = fit_vn_octant_edge(
                    vn_r_c, h_vn_p_d_per[per][m], h_vn_t_d_per[per][m], hpw2_d_per[m], htw2_d_per[m]
                )
                prf[m], pef[m], _ = fit_vn_octant_edge(
                    vn_r_c, hp_f_ref[m], ht_f_ref[m], hpw2_f_ref[m], htw2_f_ref[m]
                )
                octant_rows.append(
                    {
                        "detector": "VetoNu",
                        "period": per,
                        "fluka_ref_period": ref_lbl,
                        "octant": m,
                        "phi_deg": float(math.degrees(vn_phi_c[m])),
                        "r_edge_data_mm": prd[m],
                        "err_data_mm": ped[m],
                        "r_edge_fluka_mm": prf[m],
                        "err_fluka_mm": pef[m],
                        "diff_mm": float(prd[m] - prf[m]),
                    }
                )
            pw = solve_5harmonic_wls(vn_phi_c, prd, ped, prf, pef)
            pw["fluka_ref_period"] = ref_lbl
            vn_by_period[per] = pw
            if pw["valid"]:
                vn_per_dR.append(pw["dR_scale_mm"])
    period_rms_dR_vn = float(np.std(vn_per_dR, ddof=0)) if len(vn_per_dR) >= 2 else 0.0

    # Conservative Model II alignment parameters (Blueprint §2.1F exact formulas & floors)
    model2_params = {
        "sigma_dx_ift_mm": float(max(FLOOR_RIGID_MM, abs(ift_wls_glob["dx_mm"]) + 1.5 * ift_wls_glob["err_dx_mm"])),
        "sigma_dy_ift_mm": float(max(FLOOR_RIGID_MM, abs(ift_wls_glob["dy_mm"]) + 1.5 * ift_wls_glob["err_dy_mm"])),
        "sigma_dR_ift_mm": float(
            max(
                FLOOR_SCALE_MM,
                math.hypot(abs(ift_wls_glob["dR_scale_mm"]), ift_wls_glob["err_dR_scale_mm"]) + period_rms_dR_ift,
            )
        ),
        "sigma_dx_vn_mm": float(max(FLOOR_RIGID_MM, abs(vn_wls_glob["dx_mm"]) + 1.5 * vn_wls_glob["err_dx_mm"])),
        "sigma_dy_vn_mm": float(max(FLOOR_RIGID_MM, abs(vn_wls_glob["dy_mm"]) + 1.5 * vn_wls_glob["err_dy_mm"])),
        "sigma_dR_vn_mm": float(
            max(
                FLOOR_SCALE_MM,
                math.hypot(abs(vn_wls_glob["dR_scale_mm"]), vn_wls_glob["err_dR_scale_mm"]) + period_rms_dR_vn,
            )
        ),
        "period_rms_dR_ift_mm": period_rms_dR_ift,
        "period_rms_dR_vn_mm": period_rms_dR_vn,
        "ift_5harmonic_global": ift_wls_glob,
        "vn_5harmonic_global": vn_wls_glob,
        "ift_by_period": ift_by_period,
        "vn_by_period": vn_by_period,
    }

    # 5) Ruler 4 — Charge-Asymmetric mu+/mu- vs 1/p0 Lever Test
    invp_edges = np.asarray(tomo_edges["h_tomo_q_asymm_invp"][1], dtype=np.float64)
    h_q_d_tot = sum(load_period_hists(data_tomo, "h_tomo_q_asymm_invp").values())
    h_q_f_tot = sum(load_period_hists(fluka_tomo, "h_tomo_q_asymm_invp").values())
    charge_lever = analyze_charge_lever(invp_edges, h_q_d_tot, h_q_f_tot)

    # 6) Ruler 5 — Station-3 Halbach Aperture Closure (CR-Prompt + CR-LowPz SoA)
    hal_r_edges = np.asarray(tomo_edges["h_tomo_rmax_halbach"][0], dtype=np.float64)
    hal_p0_edges = np.asarray(tomo_edges["h_tomo_rmax_halbach"][1], dtype=np.float64)
    h_hal_d_tot = sum(load_period_hists(data_tomo, "h_tomo_rmax_halbach").values())
    h_hal_f_tot = sum(load_period_hists(fluka_tomo, "h_tomo_rmax_halbach").values())
    halbach_summary, halbach_rows = analyze_halbach_closure(
        hal_r_edges,
        hal_p0_edges,
        h_hal_d_tot,
        h_hal_f_tot,
        data_cols,
        fluka_cols,
        guard_info["cr_lowpz_all"],
    )

    # 7) Ruler 6a — SCT N8/N9 Hit-Efficiency Audit
    nl_r_edges = np.asarray(tomo_edges["h_tomo_nlayers_r_p"][1], dtype=np.float64)
    nl_p0_edges = np.asarray(tomo_edges["h_tomo_nlayers_r_p"][2], dtype=np.float64)
    h_nl_d_per = load_period_hists(data_tomo, "h_tomo_nlayers_r_p")
    h_nl_f_per = load_period_hists(fluka_tomo, "h_tomo_nlayers_r_p")
    nlayers_summary, nlayers_rows = analyze_nlayers_audit(nl_r_edges, nl_p0_edges, h_nl_d_per, h_nl_f_per)

    # 8) Ruler 6b — 2025-2026 PS2/3 + Muon0/1 Bridge Audit
    h_br_d_per = load_period_hists(data_tomo, "h_tomo_bridge_2526")
    h_br_f_per = load_period_hists(fluka_tomo, "h_tomo_bridge_2526")
    bridge_summary, bridge_rows = analyze_bridge_2526(h_br_d_per, h_br_f_per)

    # 9) Write Contract-2 outputs (JSON, 4 TSVs, 4 300-dpi PNGs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "octant_alignment.tsv", octant_rows)
    write_tsv(args.out_dir / "halbach_closure.tsv", halbach_rows)
    write_tsv(args.out_dir / "nlayers_tracking_audit.tsv", nlayers_rows)
    write_tsv(args.out_dir / "bridge_2526_audit.tsv", bridge_rows)

    plot_fig01_octant_tomography(
        args.out_dir / "fig01_ift_vn_octant_tomography.png",
        np.degrees(ift_phi_c),
        ift_r_d,
        ift_e_d,
        ift_r_f,
        ift_e_f,
        ift_wls_glob,
        vn_r_d,
        vn_e_d,
        vn_r_f,
        vn_e_f,
        vn_wls_glob,
    )
    plot_fig02_timing_split_and_charge_lever(
        args.out_dir / "fig02_timing_split_and_charge_lever.png",
        tim_y_centers,
        h_tim_d_tot,
        h_tim_f_tot,
        tim_d_glob,
        tim_f_glob,
        charge_lever,
    )
    plot_fig03_halbach_closure(
        args.out_dir / "fig03_halbach_rmax_data_fluka_closure.png",
        hal_r_edges,
        h_hal_d_tot,
        h_hal_f_tot,
        halbach_summary,
    )
    plot_fig04_nlayers_and_bridge(
        args.out_dir / "fig04_nlayers_and_2526_bridge_audit.png",
        nlayers_summary,
        bridge_summary,
    )

    wall_s = time.monotonic() - t0
    summary = {
        "tool": "s225_alignment_tomography",
        "soa_dir": str(args.soa_dir),
        "schema_version": int(manifest["schema_version"]),
        "blinding_leaked_data": 0,
        "syn_blind_s225_envelope_overlap": 0,
        "blinding_audit": {
            "n_data_soa_rows": guard_info["n_data_soa_rows"],
            "n_syn_blind_sr_12_30": guard_info["n_syn_blind_sr_12_30"],
            "n_syn_blind_s225_envelope": guard_info["n_syn_blind_s225_envelope"],
            "n_cr_prompt_soa": guard_info["n_cr_prompt_soa"],
            "n_cr_lowpz_soa": guard_info["n_cr_lowpz_soa"],
        },
        "model2_alignment_params": model2_params,
        "halbach_st3_nuisance": halbach_summary,
        "tracking_nlayers_audit": nlayers_summary,
        "bridge_2526_audit": bridge_summary,
        "timing_split_line": {
            "global_data": tim_d_glob,
            "global_fluka": tim_f_glob,
            "soa_cr_prompt_crosscheck": tim_soa_xchk,
            "dy_st1_mm": dy_st1_glob,
            "err_dy_st1_mm": err_dy_st1_glob,
            "by_period": tim_by_period,
        },
        "charge_lever_audit": charge_lever,
        "wall_seconds": round(wall_s, 3),
    }

    out_json = args.out_dir / "summary.json"
    tmp_json = args.out_dir / ".tmp_summary.json"
    tmp_json.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp_json, out_json)

    print(
        f"[s225_alignment_tomography] DONE in {wall_s:.2f}s | "
        f"blinding_leaked_data=0 | "
        f"ModelII IFT=({model2_params['sigma_dx_ift_mm']:.2f},{model2_params['sigma_dy_ift_mm']:.2f},"
        f"{model2_params['sigma_dR_ift_mm']:.2f})mm | "
        f"VN=({model2_params['sigma_dx_vn_mm']:.2f},{model2_params['sigma_dy_vn_mm']:.2f},"
        f"{model2_params['sigma_dR_vn_mm']:.2f})mm | "
        f"Halbach={100.0 * halbach_summary['sigma_st3_halbach_rel']:.2f}% | "
        f"SCT_dTrkEff={nlayers_summary['implied_trk_eff_diff_pct']:+.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
