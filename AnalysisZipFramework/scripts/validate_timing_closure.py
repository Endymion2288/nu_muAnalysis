#!/usr/bin/env python3
"""
Stage T1 Closure Validation & Publication Diagnostics.

Evaluates full 2022-2026 calibration tables (ref_offsets_run3.json + tof_maps_run3.json):
  1. Single-muon LOO residual closure (|mu| < 0.03 ns) & intrinsic resolutions vs Quirk PRL Fig. 6
  2. Multi-track (N_long = 2, 3) in-time Pull widths (target 1.00 +- 0.12) & d12 dependence
  3. Speed beta = v/c & reduced chi2/ndof across Run 3 + Runs 14647/16023 + 2022-2024_back schema subset
  4. VetoNu circular-cone area-weighted lookup (R = 15, 30, 50 mm) vs point-lookup closure
  5. Emits TSVs, acceptance gate JSON, and 7 diagnostic PNG plots in workbook/stage212_timing_t1/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import uproot

from calibrate_scint_timing import (
    CHANNELS,
    CH_TO_IDX,
    CHANNEL_PLANE_IDX,
    CHANNEL_STATION_IDX,
    DEFAULT_SIGMAS,
    GRID_MAX_MM,
    GRID_MIN_MM,
    GRID_N,
    GRID_STEP_MM,
    HALF_CLOCK_PERIOD_NS,
    LHC_CLOCK_FREQ_MHZ,
    LHC_CLOCK_PERIOD_NS,
    MIP_THRESHOLDS,
    PERIOD_ORDER,
    PERIOD_TO_ID,
    PRIMARY_DOWNSTREAM_CH_INDICES,
    QUARTER_CLOCK_PERIOD_NS,
    active_channels_for_period,
    evaluate_spatial_flatness,
    infer_channel_resolution_split_station,
    period_id_for_run_vec,
    split_runs_train_holdout,
    split_station_reference_groups,
    wrap_lhc_clock,
    _calibrate_one_period,
    _weighted_core_gauss,
    _eval_tw_vec,
)

QUIRK_REF_SIGMA = {
    "VetoNu0": 0.53, "VetoNu1": 0.54,
    "Veto10": 0.23, "Veto11": 0.23,
    "Veto20": 0.23, "Veto21": 0.24,
    "Timing01": 0.35, "Timing23": 0.35,
    "Preshower0": 0.28, "Preshower1": 0.28,
}

C_LIGHT_M_PER_NS = 0.299792458
CH_Z_M = np.array([
    -3.123, -3.102,  # VetoNu0, VetoNu1
    -1.790, -1.770,  # Veto10, Veto11
    -1.620, -1.599,  # Veto20, Veto21
    -0.022, -0.037,  # Timing01, Timing23
     2.583,  2.658,  # Preshower0, Preshower1
     2.583,  2.658,  # Preshower2, Preshower3
     3.825,  4.005,  # Muon0, Muon1
], dtype=np.float64)


def _gauss(x: np.ndarray, a: float, mu: float, sig: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((x - mu) / sig) ** 2)


def _core_gauss_unitless(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Scale-free weighted truncated Gaussian core (mean, sigma) without ns floor."""
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(m) < 20:
        if np.count_nonzero(m) == 0:
            return float("nan"), float("nan")
        v = vals[m]
        w = weights[m]
        mu = float(np.average(v, weights=w))
        sig = float(math.sqrt(max(1e-10, np.average((v - mu) ** 2, weights=w))))
        return mu, sig
    v = vals[m]
    w = weights[m]
    order = np.argsort(v)
    vs = v[order]
    ws = w[order]
    cw = np.cumsum(ws)
    med = float(vs[np.searchsorted(cw, 0.5 * cw[-1])])
    ad = np.abs(v - med)
    ord_ad = np.argsort(ad)
    ads = ad[ord_ad]
    w_ad = w[ord_ad]
    cwa = np.cumsum(w_ad)
    mad = float(ads[np.searchsorted(cwa, 0.5 * cwa[-1])])
    sig = max(1.4826 * mad, 1e-5)
    mu = med
    for _ in range(3):
        c = np.abs(v - mu) <= 2.5 * sig
        if np.count_nonzero(c) < 20:
            break
        wc = w[c]
        vc = v[c]
        mu = float(np.average(vc, weights=wc))
        sig = max(float(math.sqrt(np.average((vc - mu) ** 2, weights=wc))), 1e-5)
    return mu, sig


def _fit_hist_gauss(vals: np.ndarray, weights: np.ndarray | None = None, xrange: tuple[float, float] = (-3.5, 3.5), nbins: int = 70) -> tuple[float, float, int]:
    m = np.isfinite(vals) & (vals >= xrange[0]) & (vals <= xrange[1])
    if weights is not None:
        m &= np.isfinite(weights) & (weights > 0)
    n = int(np.count_nonzero(m))
    if n < 30:
        return np.nan, np.nan, n
    v = vals[m]
    w = None if weights is None else weights[m]
    mu_c, sig_c, _ = _weighted_core_gauss(v, np.ones_like(v) if w is None else w)
    return mu_c, sig_c, n


def _lookup_maps_period(
    pmap: dict[str, Any],
    period: str,
    trk_x: np.ndarray,
    trk_y: np.ndarray,
    q_raw: np.ndarray,
    out_dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2D TOF + time-walk + floored power-law sigma lookup for N events.
    Promotes only per-channel 1D slices to float64 so inputs can stay in float32.
    """
    n = len(q_raw)
    t_bar_ev = np.zeros((n, len(CHANNELS)), dtype=out_dtype)
    tw_ev = np.zeros((n, len(CHANNELS)), dtype=out_dtype)
    sig_ev = np.zeros((n, len(CHANNELS)), dtype=out_dtype)

    ch_dict = pmap["channels"]
    for c_idx, cname in enumerate(CHANNELS):
        if cname not in ch_dict:
            t_bar_ev[:, c_idx] = np.nan
            tw_ev[:, c_idx] = np.nan
            sig_ev[:, c_idx] = DEFAULT_SIGMAS[cname]
            continue
        cd = ch_dict[cname]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        px = trk_x[:, p_idx].astype(np.float64, copy=False)
        py = trk_y[:, p_idx].astype(np.float64, copy=False)
        px_safe = np.where(np.isfinite(px), px, GRID_MIN_MM)
        py_safe = np.where(np.isfinite(py), py, GRID_MIN_MM)
        ix = np.clip(np.floor((px_safe - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        iy = np.clip(np.floor((py_safe - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        cells = ix * GRID_N + iy

        tb_arr = np.asarray(cd["t_bar"], dtype=np.float64)
        sg_arr = np.asarray(cd["sigma_2d"], dtype=np.float64)
        aa_arr = np.asarray(cd["amp_a"], dtype=np.float64)
        pa_arr = np.asarray(cd["power_a"], dtype=np.float64)
        fc_arr = np.asarray(cd["floor_c"], dtype=np.float64)
        hpl_arr = np.asarray(cd["has_power_law"], dtype=bool)

        qr = q_raw[:, c_idx].astype(np.float64, copy=False)
        t_bar_ev[:, c_idx] = tb_arr[cells]
        tw_ev[:, c_idx] = _eval_tw_vec(cd.get("time_walk_q", []), cd.get("time_walk_dt", []), qr)

        sig = sg_arr[cells].copy()
        m_pl = hpl_arr[cells] & np.isfinite(qr) & (qr > 1.0)
        if np.any(m_pl):
            pl = aa_arr[cells][m_pl] * np.power(qr[m_pl], -pa_arr[cells][m_pl])
            fl = fc_arr[cells][m_pl]
            sig[m_pl] = np.sqrt(pl * pl + fl * fl)
        sig_ev[:, c_idx] = np.clip(sig, 0.05, 3.5)

    return t_bar_ev, tw_ev, sig_ev


def _circular_cone_lookup(cd: dict[str, Any], t2: np.ndarray, q_raw: np.ndarray, xc: np.ndarray, yc: np.ndarray, radius_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized replica of TimingCalibrator::calibrateCircularRegion (5x5 quadrature over 144 cells)."""
    n = len(t2)
    tb_144 = np.asarray(cd["t_bar"], dtype=np.float64)
    sg_144 = np.asarray(cd["sigma_2d"], dtype=np.float64)
    aa_144 = np.asarray(cd["amp_a"], dtype=np.float64)
    pa_144 = np.asarray(cd["power_a"], dtype=np.float64)
    fc_144 = np.asarray(cd["floor_c"], dtype=np.float64)
    hpl_144 = np.asarray(cd["has_power_law"], dtype=bool)

    # 60x60 sub-grid across [-150, +150]^2 (5 sub-cells per 25mm bin)
    k_sub = 5
    sub_n = GRID_N * k_sub
    sub_step = GRID_STEP_MM / k_sub
    coords = GRID_MIN_MM + (np.arange(sub_n) + 0.5) * sub_step
    sx, sy = np.meshgrid(coords, coords, indexing="ij")  # (60, 60)
    sx_flat = sx.ravel()
    sy_flat = sy.ravel()

    r2 = radius_mm * radius_mm
    tw = _eval_tw_vec(cd.get("time_walk_q", []), cd.get("time_walk_dt", []), q_raw)

    tcal_out = np.full(n, np.nan, dtype=np.float64)
    sig_out = np.full(n, np.nan, dtype=np.float64)

    # Process in chunks vectorized across the 144 cells to keep memory minimal and avoid Python loops
    for s0 in range(0, n, 2000):
        s1 = min(n, s0 + 2000)
        chunk = s1 - s0
        dx = sx_flat[None, :] - xc[s0:s1, None]
        dy = sy_flat[None, :] - yc[s0:s1, None]
        inside = (dx * dx + dy * dy) <= r2
        cell_counts = inside.reshape(chunk, GRID_N, k_sub, GRID_N, k_sub).sum(axis=(2, 4)).reshape(chunk, GRID_N * GRID_N)
        cnt = cell_counts.sum(axis=1)
        ok = cnt > 0
        if not np.any(ok):
            continue
        f_cell = cell_counts / np.maximum(cnt[:, None], 1)
        tb_eff = f_cell @ tb_144
        var_sp = np.sum(f_cell * (tb_144[None, :] - tb_eff[:, None]) ** 2, axis=1)

        qr_chunk = q_raw[s0:s1]
        q_ok = np.isfinite(qr_chunk) & (qr_chunk > 1.0)
        q_safe = np.where(q_ok, qr_chunk, 2.0)[:, None]
        sig_pl = np.sqrt((aa_144[None, :] * np.power(q_safe, -pa_144[None, :])) ** 2 + fc_144[None, :] ** 2)
        sig_cell = np.where(hpl_144[None, :] & q_ok[:, None], sig_pl, sg_144[None, :])
        sig_eff = np.sum(f_cell * sig_cell, axis=1)

        tcal_out[s0:s1] = np.where(ok, t2[s0:s1] - tb_eff - tw[s0:s1], np.nan)
        sig_out[s0:s1] = np.where(ok, np.sqrt(sig_eff * sig_eff + var_sp), np.nan)

    return tcal_out, sig_out


def _fit_speed_and_down_batch(
    tcal: np.ndarray,
    sig: np.ndarray,
    valid: np.ndarray,
    down_mask: np.ndarray,
    all_mask: np.ndarray,
    return_w_down: bool = True,
    chunk_size: int = 500_000,
) -> dict[str, np.ndarray]:
    """Chunked FP64 vectorized weighted downstream reference (excluding VetoNu) and speed fit.
    Chunking avoids multi-GB transient (N, 14) float64 allocations while preserving exact FP64 math.
    """
    n = len(tcal)
    n_ch = len(CHANNELS)
    t0_down = np.full(n, np.nan, dtype=np.float64)
    sig_t0_down = np.full(n, np.nan, dtype=np.float64)
    chi2_down = np.zeros(n, dtype=np.float64)
    ndof_down = np.zeros(n, dtype=np.int32)
    n_down = np.zeros(n, dtype=np.int32)
    t0_sp = np.full(n, np.nan, dtype=np.float64)
    beta = np.full(n, np.nan, dtype=np.float64)
    sig_beta = np.full(n, np.nan, dtype=np.float64)
    chi2_sp = np.zeros(n, dtype=np.float64)
    ndof_sp = np.zeros(n, dtype=np.int32)
    ok_sp = np.zeros(n, dtype=bool)
    sum_wd = np.zeros(n, dtype=np.float64)
    sum_wtd = np.zeros(n, dtype=np.float64)
    w_down_full = np.zeros((n, n_ch), dtype=np.float64) if return_w_down else None

    dm = down_mask[None, :]
    am = all_mask[None, :]
    inv_c = 1.0 / C_LIGHT_M_PER_NS
    ch_z2 = CH_Z_M ** 2

    step = max(1, int(chunk_size))
    for s0 in range(0, n, step):
        s1 = min(n, s0 + step)
        tc_c = tcal[s0:s1].astype(np.float64, copy=False)
        sg_c = sig[s0:s1].astype(np.float64, copy=False)
        va_c = valid[s0:s1]

        w = np.where(va_c, 1.0 / (sg_c ** 2), 0.0)
        wd = w * dm
        swd = np.sum(wd, axis=1)
        swtd = np.sum(wd * np.where(va_c, tc_c, 0.0), axis=1)
        nd = np.sum(wd > 0, axis=1)
        t0d = np.where((nd >= 2) & (swd > 0), swtd / np.maximum(swd, 1e-12), np.nan)
        st0d = np.where((nd >= 2) & (swd > 0), 1.0 / np.sqrt(np.maximum(swd, 1e-12)), np.nan)
        res_d = np.where(wd > 0, (tc_c - t0d[:, None]) / sg_c, 0.0)

        t0_down[s0:s1] = t0d
        sig_t0_down[s0:s1] = st0d
        chi2_down[s0:s1] = np.sum(res_d ** 2, axis=1)
        ndof_down[s0:s1] = np.maximum(0, nd - 1)
        n_down[s0:s1] = nd
        sum_wd[s0:s1] = swd
        sum_wtd[s0:s1] = swtd
        if w_down_full is not None:
            w_down_full[s0:s1] = wd

        w_sp = w * am
        t_safe = np.where(w_sp > 0, tc_c, 0.0)
        S = np.sum(w_sp, axis=1)
        Sd = w_sp @ CH_Z_M
        St = np.sum(w_sp * t_safe, axis=1)
        Sdd = w_sp @ ch_z2
        Sdt = np.sum(w_sp * t_safe * CH_Z_M[None, :], axis=1)
        n_sp = np.sum(w_sp > 0, axis=1)
        det = S * Sdd - Sd * Sd
        ok = (n_sp >= 3) & (S > 0) & (det > 1e-9)

        t0s = np.where(ok, (Sdd * St - Sd * Sdt) / np.maximum(det, 1e-12), np.nan)
        s_rel = np.where(ok, (S * Sdt - Sd * St) / np.maximum(det, 1e-12), np.nan)
        inv_v = s_rel + inv_c
        bt = np.where(ok & (inv_v > 1e-9), inv_c / np.maximum(inv_v, 1e-9), np.nan)
        sbt = np.where(ok & (inv_v > 1e-9), (bt ** 2 / inv_c) * np.sqrt(np.maximum(S, 0.0) / np.maximum(det, 1e-12)), np.nan)
        pred = t0s[:, None] + s_rel[:, None] * CH_Z_M[None, :]
        c2s = np.sum(np.where(w_sp > 0, ((t_safe - pred) / sg_c) ** 2, 0.0), axis=1)

        t0_sp[s0:s1] = t0s
        beta[s0:s1] = bt
        sig_beta[s0:s1] = sbt
        chi2_sp[s0:s1] = c2s
        ndof_sp[s0:s1] = np.maximum(0, n_sp - 2)
        ok_sp[s0:s1] = ok

    out: dict[str, np.ndarray] = {
        "t0_down": t0_down, "sig_t0_down": sig_t0_down, "chi2_down": chi2_down, "ndof_down": ndof_down, "n_down": n_down,
        "t0_sp": t0_sp, "beta": beta, "sig_beta": sig_beta, "chi2_sp": chi2_sp, "ndof_sp": ndof_sp, "ok_sp": ok_sp,
        "sum_wd": sum_wd, "sum_wtd": sum_wtd,
    }
    if w_down_full is not None:
        out["w_down"] = w_down_full
    return out


def _period_for_run_vec(runs: np.ndarray) -> np.ndarray:
    out = np.full(len(runs), "2026", dtype=object)
    out[runs < 21500] = "2025"
    out[runs < 18500] = "2024_postCaloNu"
    out[runs <= 16924] = "2024_CaloNu"
    out[runs < 15821] = "2024_preCaloNu"
    out[runs < 14000] = "2023"
    out[runs < 10000] = "2022"
    return out


def _period_mask(ev_periods: np.ndarray, per: str) -> np.ndarray:
    """Match period either on compact uint8 period IDs or legacy object/string arrays."""
    if np.issubdtype(ev_periods.dtype, np.integer):
        return ev_periods == PERIOD_TO_ID[per]
    return ev_periods == per


def _get_w_down_col(
    fits: dict[str, np.ndarray],
    valid_mip: np.ndarray,
    sig_all: np.ndarray,
    down_mask: np.ndarray,
    row_mask: np.ndarray,
    c_idx: int,
) -> np.ndarray | float:
    if not down_mask[c_idx]:
        return 0.0
    if "w_down" in fits:
        return fits["w_down"][row_mask, c_idx]
    sig_c = sig_all[row_mask, c_idx].astype(np.float64, copy=False)
    return np.where(valid_mip[row_mask, c_idx], 1.0 / (sig_c ** 2), 0.0)


def evaluate_single_muon_split_closure(
    ev_periods: np.ndarray,
    t2_all: np.ndarray,
    tcal_all: np.ndarray,
    sig_all: np.ndarray,
    valid_mip: np.ndarray,
    fits: dict[str, np.ndarray],
    is_c0: np.ndarray,
    w0: np.ndarray,
    down_mask: np.ndarray,
    sample_mask: np.ndarray | None = None,
    split_label: str = "in_sample",
    min_events: int = 100,
) -> tuple[list[dict[str, Any]], float]:
    """
    Evaluate single-muon closure using Leave-One-Station-Out (LOSO) residuals and
    split-station three-cornered-hat resolution inference that explicitly accounts
    for -2 Cov(t_ch, t_ref) instead of zero-covariance variance subtraction.
    """
    rows: list[dict[str, Any]] = []
    max_abs_mu = 0.0
    base_mask = is_c0 if sample_mask is None else (is_c0 & sample_mask)

    for per in PERIOD_ORDER:
        m_per = base_mask & _period_mask(ev_periods, per)
        if not np.any(m_per):
            continue
        active = active_channels_for_period(per)
        sum_wd_p = fits["sum_wd"][m_per]
        sum_wtd_p = fits["sum_wtd"][m_per]
        n_down_p = fits["n_down"][m_per]
        tcal_p = tcal_all[m_per].astype(np.float64, copy=False)
        t2_p = t2_all[m_per].astype(np.float64, copy=False)
        sig_p = sig_all[m_per].astype(np.float64, copy=False)
        vmip_p = valid_mip[m_per]
        w0_p = w0[m_per].astype(np.float64, copy=False)
        if "w_down" in fits:
            w_down_p = fits["w_down"][m_per]
        else:
            w_down_p = np.where(vmip_p & down_mask[None, :], 1.0 / (sig_p ** 2), 0.0)

        for c_idx, cname in enumerate(CHANNELS):
            if cname not in active:
                continue
            st_c = CHANNEL_STATION_IDX[c_idx]
            same_st_down = [j for j in range(len(CHANNELS)) if down_mask[j] and CHANNEL_STATION_IDX[j] == st_c]
            sum_w_same = np.sum(w_down_p[:, same_st_down], axis=1) if same_st_down else 0.0
            sum_wt_same = np.sum(w_down_p[:, same_st_down] * np.where(vmip_p[:, same_st_down], tcal_p[:, same_st_down], 0.0), axis=1) if same_st_down else 0.0
            n_same = np.sum(w_down_p[:, same_st_down] > 0, axis=1) if same_st_down else 0

            sum_wl = sum_wd_p - sum_w_same
            sum_wtl = sum_wtd_p - sum_wt_same
            n_l = n_down_p - n_same
            ok = vmip_p[:, c_idx] & (n_l >= 2) & (sum_wl > 0)
            if np.count_nonzero(ok) < min_events:
                continue

            t_loo = sum_wtl[ok] / sum_wl[ok]
            var_loo = 1.0 / sum_wl[ok]
            res_cal = tcal_p[ok, c_idx] - t_loo
            res_pre = t2_p[ok, c_idx] - t_loo
            wt_ok = w0_p[ok]

            # Station-disjoint split references (group_a, group_b) for -2 Cov(t_ch, t_ref)
            grp_a, grp_b = split_station_reference_groups(c_idx)
            grp_a_d = [j for j in grp_a if down_mask[j]]
            grp_b_d = [j for j in grp_b if down_mask[j]]
            sw_a = np.sum(w_down_p[ok][:, grp_a_d], axis=1) if grp_a_d else np.zeros(np.count_nonzero(ok))
            swt_a = np.sum(w_down_p[ok][:, grp_a_d] * np.where(vmip_p[ok][:, grp_a_d], tcal_p[ok][:, grp_a_d], 0.0), axis=1) if grp_a_d else np.zeros(np.count_nonzero(ok))
            sw_b = np.sum(w_down_p[ok][:, grp_b_d], axis=1) if grp_b_d else np.zeros(np.count_nonzero(ok))
            swt_b = np.sum(w_down_p[ok][:, grp_b_d] * np.where(vmip_p[ok][:, grp_b_d], tcal_p[ok][:, grp_b_d], 0.0), axis=1) if grp_b_d else np.zeros(np.count_nonzero(ok))
            t_ref_a = np.where(sw_a > 0.0, swt_a / np.maximum(sw_a, 1e-12), np.nan)
            t_ref_b = np.where(sw_b > 0.0, swt_b / np.maximum(sw_b, 1e-12), np.nan)

            split_res = infer_channel_resolution_split_station(
                tcal_p[ok, c_idx],
                t_ref_a,
                t_ref_b,
                weights=wt_ok,
                t_ref_comb=t_loo,
                var_ref_comb_formal=var_loo,
            )

            mu_pre, sig_pre, n_eff = _weighted_core_gauss(res_pre, wt_ok)
            mu_cal, sig_obs, _ = _weighted_core_gauss(res_cal, wt_ok)
            sig_int_naive = math.sqrt(max(0.04 ** 2, sig_obs ** 2 - float(np.median(var_loo))))
            cov_val = split_res["cov_ch_ref_ns2"]
            sig_int_split = (
                split_res["sigma_c_split"]
                if np.isfinite(split_res["sigma_c_split"])
                else sig_int_naive
            )
            cov_term = float(cov_val) if np.isfinite(cov_val) else 0.0
            pull_den = np.sqrt(np.maximum(0.04 ** 2, sig_p[ok, c_idx] ** 2 + var_loo - 2.0 * cov_term))
            pull = res_cal / pull_den
            mu_pull, sig_pull, _ = _weighted_core_gauss(pull, wt_ok)

            if cname in ("VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21", "Timing01", "Timing23", "Muon0", "Muon1"):
                max_abs_mu = max(max_abs_mu, abs(mu_cal))

            rows.append({
                "split": split_label,
                "period": per,
                "channel": cname,
                "n_raw": int(np.count_nonzero(ok)),
                "n_eff": round(n_eff, 1),
                "pre_mu_ns": f"{mu_pre:.4f}",
                "pre_sigma_obs_ns": f"{sig_pre:.4f}",
                "cal_mu_ns": f"{mu_cal:.5f}",
                "cal_sigma_obs_ns": f"{sig_obs:.4f}",
                "cal_sigma_int_ns": f"{sig_int_split:.4f}",
                "cal_sigma_int_naive_ns": f"{sig_int_naive:.4f}",
                "cov_ch_ref_ns2": "" if not np.isfinite(cov_val) else f"{cov_val:.6f}",
                "quirk_ref_sigma_ns": "" if cname not in QUIRK_REF_SIGMA else f"{QUIRK_REF_SIGMA[cname]:.2f}",
                "loo_pull_mu": f"{mu_pull:.4f}",
                "loo_pull_sigma": f"{sig_pull:.4f}",
            })
    return rows, max_abs_mu


def validate_prebuilt_holdout_tof_maps(
    holdout_tof_json: dict[str, Any],
    expected_split: dict[str, dict[str, list[int]]],
    holdout_fraction: float,
    holdout_seed: int,
) -> dict[str, Any]:
    """
    FAIL-CLOSED ZERO-LEAKAGE CHECK before reusing a prebuilt holdout TOF map JSON
    (skipping redundant _calibrate_one_period refits).

    Asserts bit-for-bit equality of:
      - holdout_fraction (> 0 and exact match)
      - holdout_seed (exact integer match)
      - period keys in holdout_split
      - set(train_runs) and set(holdout_runs) per period (and strict disjointness)
      - presence of calibrated channel tables for every period with train_runs.

    Raises ValueError on ANY mismatch or missing field.
    """
    if not isinstance(holdout_tof_json, dict):
        raise ValueError("Prebuilt holdout TOF maps JSON must be a dict")

    for req_key in ("holdout_fraction", "holdout_seed", "holdout_split", "periods"):
        if req_key not in holdout_tof_json:
            raise ValueError(f"Prebuilt holdout TOF maps JSON missing required key '{req_key}'")

    json_frac_raw = holdout_tof_json["holdout_fraction"]
    if isinstance(json_frac_raw, bool) or not isinstance(json_frac_raw, (int, float)):
        raise ValueError(f"Invalid holdout_fraction type in prebuilt holdout JSON: {json_frac_raw!r}")
    json_frac = float(json_frac_raw)
    if not math.isfinite(json_frac) or json_frac <= 0.0:
        raise ValueError(
            f"Prebuilt holdout TOF maps JSON has holdout_fraction={json_frac} <= 0 "
            "(cannot reuse a 100% map for zero-leakage holdout validation!)"
        )
    exp_frac = float(holdout_fraction)
    if not math.isfinite(exp_frac) or exp_frac <= 0.0:
        raise ValueError(f"Expected holdout_fraction must be finite and > 0, got {holdout_fraction!r}")
    if abs(json_frac - exp_frac) > 1e-12:
        raise ValueError(
            f"Holdout fraction mismatch: prebuilt JSON has {json_frac}, expected {holdout_fraction}"
        )

    json_seed_raw = holdout_tof_json["holdout_seed"]
    if isinstance(json_seed_raw, bool) or not isinstance(json_seed_raw, int):
        raise ValueError(f"Invalid holdout_seed type in prebuilt holdout JSON: {json_seed_raw!r}")
    if int(json_seed_raw) != int(holdout_seed):
        raise ValueError(
            f"Holdout seed mismatch: prebuilt JSON has {json_seed_raw}, expected {holdout_seed}"
        )

    json_split = holdout_tof_json["holdout_split"]
    json_periods = holdout_tof_json["periods"]
    if not isinstance(json_split, dict) or not isinstance(json_periods, dict):
        raise ValueError("Prebuilt holdout JSON 'holdout_split' and 'periods' must be dicts")

    if set(json_split.keys()) != set(expected_split.keys()):
        raise ValueError(
            f"Holdout split period keys mismatch: prebuilt JSON has {sorted(json_split.keys())}, "
            f"expected {sorted(expected_split.keys())}"
        )

    train_maps: dict[str, Any] = {}
    for per, exp_info in expected_split.items():
        j_info = json_split[per]
        if not isinstance(j_info, dict) or "train_runs" not in j_info or "holdout_runs" not in j_info:
            raise ValueError(f"Prebuilt holdout JSON split entry for period '{per}' is malformed")
        if not isinstance(j_info["train_runs"], list) or not isinstance(j_info["holdout_runs"], list):
            raise ValueError(f"Prebuilt holdout JSON train_runs/holdout_runs for period '{per}' must be lists")
        if any(isinstance(r, bool) or not isinstance(r, int) for r in j_info["train_runs"]) or any(
            isinstance(r, bool) or not isinstance(r, int) for r in j_info["holdout_runs"]
        ):
            raise ValueError(f"Non-integer run IDs in prebuilt holdout JSON for period '{per}'")
        j_tr = {int(r) for r in j_info["train_runs"]}
        j_ho = {int(r) for r in j_info["holdout_runs"]}

        exp_tr = {int(r) for r in exp_info["train_runs"]}
        exp_ho = {int(r) for r in exp_info["holdout_runs"]}

        if not j_tr.isdisjoint(j_ho):
            overlap = sorted(j_tr & j_ho)
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION in prebuilt holdout JSON for period '{per}': "
                f"runs present in BOTH train_runs and holdout_runs: {overlap[:10]}"
            )
        if j_tr != exp_tr:
            raise ValueError(
                f"train_runs mismatch for period '{per}': "
                f"extra_in_json={sorted(j_tr - exp_tr)[:10]}, missing_in_json={sorted(exp_tr - j_tr)[:10]}"
            )
        if j_ho != exp_ho:
            raise ValueError(
                f"holdout_runs mismatch for period '{per}': "
                f"extra_in_json={sorted(j_ho - exp_ho)[:10]}, missing_in_json={sorted(exp_ho - j_ho)[:10]}"
            )
        if exp_tr:
            if (
                per not in json_periods
                or not isinstance(json_periods[per], dict)
                or not isinstance(json_periods[per].get("channels"), dict)
                or len(json_periods[per]["channels"]) == 0
            ):
                raise ValueError(f"Prebuilt holdout JSON missing calibrated period table for '{per}'")
            train_maps[per] = json_periods[per]

    return train_maps


def run_independent_run_holdout_validation(
    ev: dict[str, np.ndarray],
    holdout_fraction: float = 0.25,
    holdout_seed: int = 20261120,
    min_events: int = 50,
    holdout_tof_json: dict[str, Any] | None = None,
    strict_holdout_tof: bool = True,
) -> dict[str, Any]:
    """
    Independent run-level holdout validation: splits runs within each period into
    strictly disjoint train vs holdout sets, obtains train-only Pass-2 maps
    (either from a fail-closed bit-for-bit verified prebuilt holdout JSON or by
    fitting _calibrate_one_period strictly on train_runs), and evaluates LOSO +
    split-station closure + spatial flatness strictly on unseen holdout_runs,
    one period at a time for minimal memory footprint.
    """
    runs = ev["run"]
    ev_period_ids = period_id_for_run_vec(runs)
    split = split_runs_train_holdout(runs, holdout_fraction=holdout_fraction, seed=holdout_seed)

    train_runs = {r for pinfo in split.values() for r in pinfo["train_runs"]}
    hold_runs = {r for pinfo in split.values() for r in pinfo["holdout_runs"]}
    assert not (train_runs & hold_runs), "Train and holdout run sets must be strictly disjoint!"

    is_train = np.isin(runs, list(train_runs))
    is_hold = np.isin(runs, list(hold_runs))

    # Obtain train-only maps: reuse prebuilt holdout JSON ONLY after fail-closed verification
    train_maps: dict[str, Any] = {}
    holdout_maps_source = "refit_from_events"
    if holdout_tof_json is not None:
        try:
            train_maps = validate_prebuilt_holdout_tof_maps(
                holdout_tof_json, split, holdout_fraction=holdout_fraction, holdout_seed=holdout_seed
            )
            holdout_maps_source = "prebuilt_verified"
        except ValueError:
            if strict_holdout_tof:
                raise
            train_maps = {}

    if holdout_maps_source != "prebuilt_verified":
        branch_keys = list(ev.keys())
        for pid, per in enumerate(PERIOD_ORDER):
            m_tr = (ev_period_ids == pid) & is_train
            if not np.any(m_tr):
                continue
            sub_tr = {k: ev[k][m_tr] for k in branch_keys}
            if "is_cat1" not in sub_tr:
                sub_tr["is_cat1"] = np.zeros(len(sub_tr["run"]), dtype=np.uint8)
            if "w1" not in sub_tr:
                sub_tr["w1"] = np.ones(len(sub_tr["run"]), dtype=np.float32)
            _, pmap = _calibrate_one_period(per, sub_tr)
            train_maps[per] = pmap

    # Evaluate calibrated times strictly on holdout runs, ONE period at a time (lean memory, full FP64!)
    down_mask = np.zeros(len(CHANNELS), dtype=bool)
    down_mask[PRIMARY_DOWNSTREAM_CH_INDICES] = True
    prim_mask = down_mask.copy()
    prim_mask[[0, 1]] = True

    hold_rows: list[dict[str, Any]] = []
    max_abs_hold_mu = 0.0
    flatness_rows: list[dict[str, Any]] = []
    max_abs_hold_y_slope = 0.0
    max_hold_ptv = 0.0
    holdout_t0_down_by_period: dict[str, dict[str, float]] = {}
    max_abs_hold_mu_t0_down = 0.0

    for pid, per in enumerate(PERIOD_ORDER):
        pmap = train_maps.get(per)
        if pmap is None:
            continue
        m_h = (ev_period_ids == pid) & is_hold
        if not np.any(m_h):
            continue

        t2_h = ev["t2"][m_h].astype(np.float64)
        q_h = ev["q_raw"][m_h].astype(np.float64)
        tx_h = ev["trk_x"][m_h].astype(np.float64)
        ty_h = ev["trk_y"][m_h].astype(np.float64)
        vm_h = ev["valid_mask"][m_h]
        am_h = ev["above_mip_mask"][m_h]
        is_c0_h = ev["is_cat0"][m_h] == 1
        w0_h = ev["w0"][m_h].astype(np.float64)
        n_h = len(w0_h)

        tb_p, tw_p, sg_p = _lookup_maps_period(pmap, per, tx_h, ty_h, q_h, out_dtype=np.float64)
        tcal_h = t2_h - tb_p - tw_p
        sig_h = sg_p

        valid_mip_h = np.zeros((n_h, len(CHANNELS)), dtype=bool)
        for c_idx, cname in enumerate(CHANNELS):
            p_idx = CHANNEL_PLANE_IDX[c_idx]
            px, py = tx_h[:, p_idx], ty_h[:, p_idx]
            pos_ok = np.isfinite(px) & np.isfinite(py) & (np.abs(px) < 150.0) & (np.abs(py) < 150.0)
            if cname == "Timing01":
                pos_ok &= py < 10.0
            elif cname == "Timing23":
                pos_ok &= py > -10.0
            v_bit = ((vm_h & (1 << c_idx)) != 0) & np.isfinite(tcal_h[:, c_idx]) & pos_ok
            valid_mip_h[:, c_idx] = v_bit & ((am_h & (1 << c_idx)) != 0)

        fits_h = _fit_speed_and_down_batch(tcal_h, sig_h, valid_mip_h, down_mask, prim_mask, return_w_down=False)
        per_id_h = np.full(n_h, pid, dtype=np.uint8)
        rows_p, max_mu_p = evaluate_single_muon_split_closure(
            per_id_h,
            t2_h,
            tcal_h,
            sig_h,
            valid_mip_h,
            fits_h,
            is_c0_h,
            w0_h,
            down_mask,
            sample_mask=None,
            split_label="run_holdout",
            min_events=min_events,
        )
        hold_rows.extend(rows_p)
        max_abs_hold_mu = max(max_abs_hold_mu, max_mu_p)

        # Stage 220 (BUG-3-ROOT): Per-channel y-slope & peak-to-valley flatness diagnostics
        # strictly on the unseen 25%-holdout split (zero leakage from train calibration!)
        if not np.any(is_c0_h):
            continue
        active_p = active_channels_for_period(per)
        flat_map = evaluate_spatial_flatness(
            tcal_h[is_c0_h], ty_h[is_c0_h], valid_mip_h[is_c0_h], w0_h[is_c0_h], active_p
        )
        for cname, fdict in flat_map.items():
            if math.isfinite(fdict["y_slope_ns_per_mm"]):
                max_abs_hold_y_slope = max(max_abs_hold_y_slope, abs(fdict["y_slope_ns_per_mm"]))
            if math.isfinite(fdict["peak_to_valley_ns"]):
                max_hold_ptv = max(max_hold_ptv, fdict["peak_to_valley_ns"])
            flatness_rows.append({
                "split": "run_holdout",
                "period": per,
                "channel": cname,
                "n_events": int(fdict["n_events"]),
                "n_bins_used": int(fdict["n_bins_used"]),
                "y_slope_ns_per_mm": f"{fdict['y_slope_ns_per_mm']:.6f}",
                "y_slope_err_ns_per_mm": f"{fdict['y_slope_err_ns_per_mm']:.6f}",
                "peak_to_valley_ns": f"{fdict['peak_to_valley_ns']:.5f}",
                "max_abs_bin_mu_ns": f"{fdict['max_abs_bin_mu_ns']:.5f}",
            })

        v2_ok_h = np.isfinite(tx_h[:, 2]) & np.isfinite(ty_h[:, 2]) & (np.abs(tx_h[:, 2]) < 150.0) & (np.abs(ty_h[:, 2]) < 150.0)
        tr_ok_h = np.isfinite(tx_h[:, 3]) & np.isfinite(ty_h[:, 3]) & (np.abs(tx_h[:, 3]) < 150.0) & (np.abs(ty_h[:, 3]) < 150.0)
        r_v2_h = np.where(v2_ok_h, np.hypot(tx_h[:, 2], ty_h[:, 2]), np.nan)
        r_tr_h = np.where(tr_ok_h, np.hypot(tx_h[:, 3], ty_h[:, 3]), np.nan)
        r_fid_h = np.where(np.isfinite(r_v2_h), r_v2_h, r_tr_h)

        m_fid = is_c0_h & np.isfinite(fits_h["t0_down"]) & np.isfinite(r_fid_h) & (r_fid_h < 95.0)
        if int(np.count_nonzero(m_fid)) < 20:
            m_fid = is_c0_h & np.isfinite(fits_h["t0_down"])
        if int(np.count_nonzero(m_fid)) >= 20:
            mu_t0, sig_t0, _ = _weighted_core_gauss(fits_h["t0_down"][m_fid], w0_h[m_fid])
            if math.isfinite(mu_t0):
                max_abs_hold_mu_t0_down = max(max_abs_hold_mu_t0_down, abs(mu_t0))
                holdout_t0_down_by_period[per] = {
                    "n_fiducial": int(np.count_nonzero(m_fid)),
                    "mu_t0_down_ns": round(float(mu_t0), 5),
                    "sigma_t0_down_ns": round(float(sig_t0), 5),
                }

    return {
        "holdout_maps_source": holdout_maps_source,
        "holdout_split": split,
        "n_train_runs": len(train_runs),
        "n_holdout_runs": len(hold_runs),
        "n_holdout_events": int(np.count_nonzero(is_hold)),
        "rows": hold_rows,
        "max_abs_holdout_mu_ns": max_abs_hold_mu,
        "holdout_mean_under_0p05ns": bool(max_abs_hold_mu < 0.05),
        "spatial_flatness_rows": flatness_rows,
        "max_abs_holdout_y_slope_ns_per_mm": round(max_abs_hold_y_slope, 6),
        "max_holdout_peak_to_valley_ns": round(max_hold_ptv, 5),
        "holdout_t0_down_by_period": holdout_t0_down_by_period,
        "max_abs_holdout_mu_t0_down_ns": round(max_abs_hold_mu_t0_down, 5),
    }


def evaluate_paired_ps23_ab(
    tcal_all: np.ndarray,
    sig_all: np.ndarray,
    valid_mip: np.ndarray,
    is_c0: np.ndarray,
    ev_periods: np.ndarray,
) -> list[dict[str, Any]]:
    """Paired A/B comparison of legacy (no PS2/3) vs default (with PS2/3) downstream masks on identical events.
    Evaluates one period at a time without storing (N, 14) w_down to keep RSS minimal.
    """
    mask_leg = np.zeros(len(CHANNELS), dtype=bool)
    mask_leg[[2, 3, 4, 5, 6, 7, 8, 9, 12, 13]] = True
    mask_ps23 = mask_leg.copy()
    mask_ps23[[10, 11]] = True
    prim_leg = mask_leg.copy()
    prim_leg[[0, 1]] = True
    prim_ps23 = mask_ps23.copy()
    prim_ps23[[0, 1]] = True

    ab_rows: list[dict[str, Any]] = []
    for per in PERIOD_ORDER:
        m = is_c0 & _period_mask(ev_periods, per)
        n_m = int(np.count_nonzero(m))
        if n_m == 0:
            continue
        f_leg = _fit_speed_and_down_batch(
            tcal_all[m], sig_all[m], valid_mip[m], mask_leg, prim_leg, return_w_down=False
        )
        f_ps = _fit_speed_and_down_batch(
            tcal_all[m], sig_all[m], valid_mip[m], mask_ps23, prim_ps23, return_w_down=False
        )
        ok_leg = np.isfinite(f_leg["t0_down"])
        ok_ps = np.isfinite(f_ps["t0_down"])
        both = ok_leg & ok_ps
        dt0 = f_ps["t0_down"][both] - f_leg["t0_down"][both]
        dsig = f_ps["sig_t0_down"][both] - f_leg["sig_t0_down"][both]
        ab_rows.append({
            "period": per,
            "n_cat0": n_m,
            "cov_legacy": f"{np.count_nonzero(ok_leg) / max(1, n_m):.6f}",
            "cov_with_ps23": f"{np.count_nonzero(ok_ps) / max(1, n_m):.6f}",
            "n_both_valid": int(np.count_nonzero(both)),
            "mean_dt0_ps23_minus_legacy_ns": "" if len(dt0) == 0 else f"{float(np.mean(dt0)):.5f}",
            "rms_dt0_ps23_minus_legacy_ns": "" if len(dt0) == 0 else f"{float(np.std(dt0)):.5f}",
            "mean_dsigma_t0_ns": "" if len(dsig) == 0 else f"{float(np.mean(dsig)):.5f}",
        })
    return ab_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage T1 Timing Closure Validation & Plotting")
    parser.add_argument("--manifest", default="AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
    parser.add_argument("--ref-offsets", default="AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json")
    parser.add_argument("--pass1-tsv", default="workbook/stage212_timing_t1/pass1_run_offsets_summary.tsv")
    parser.add_argument("--tof-maps", default="AnalysisZipFramework/config/timing_calib/tof_maps_run3.json")
    parser.add_argument(
        "--holdout-tof-maps",
        default="",
        help=(
            "Optional prebuilt holdout TOF maps JSON (e.g. tof_maps_run3_holdout75.json). "
            "Verified fail-closed bit-for-bit against split_runs_train_holdout() before skipping refit."
        ),
    )
    parser.add_argument("--merged-calib", default="ntuples/timing_stage212/pass2_merged_calib_events.root")
    parser.add_argument("--unwrap-tsv", default="workbook/stage212_timing_t1/pass2_unwrap_audit.tsv")
    parser.add_argument("--out-dir", default="workbook/stage212_timing_t1")
    parser.add_argument("--holdout-fraction", type=float, default=0.25,
                        help="Run-level holdout fraction for independent out-of-sample validation (0 disables)")
    parser.add_argument("--holdout-seed", type=int, default=20261120)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.ref_offsets) as f:
        ref_json = json.load(f)
    with open(args.tof_maps) as f:
        tof_json = json.load(f)

    ref_size = Path(args.ref_offsets).stat().st_size
    tof_size = Path(args.tof_maps).stat().st_size
    tot_calib_bytes = ref_size + tof_size
    print(f"[validate] Table sizes: ref_offsets={ref_size/1024:.1f} KB, tof_maps={tof_size/1024:.1f} KB, total={tot_calib_bytes/1024:.1f} KB")

    # Load merged Pass 2 events + unwrap histograms (keeping native float32 arrays)
    tf = uproot.open(args.merged_calib)
    read_cols = [
        "run", "is_cat0", "is_cat2", "is_cat3", "w0",
        "valid_mask", "above_mip_mask", "d12_trig_mm",
        "t2", "q_raw", "trk_x", "trk_y",
    ]
    if args.workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as decomp_ex:
            ev = tf["calib_events"].arrays(
                expressions=read_cols,
                library="np",
                decompression_executor=decomp_ex,
            )
    else:
        ev = tf["calib_events"].arrays(expressions=read_cols, library="np")

    # Compact uint8 period IDs (16.8 MB vs 1.3 GB dtype=object strings)
    ev_period_ids = period_id_for_run_vec(ev["run"])

    # Keep bulk event arrays in native float32 (zero global float64 copies!)
    n_tot = len(ev["run"])
    t2_all = np.asarray(ev["t2"], dtype=np.float32)
    q_all = np.asarray(ev["q_raw"], dtype=np.float32)
    trk_x_all = np.asarray(ev["trk_x"], dtype=np.float32)
    trk_y_all = np.asarray(ev["trk_y"], dtype=np.float32)
    valid_mask_all = ev["valid_mask"]
    above_mip_all = ev["above_mip_mask"]

    tcal_all = np.full((n_tot, len(CHANNELS)), np.nan, dtype=np.float32)
    sig_all = np.full((n_tot, len(CHANNELS)), 0.35, dtype=np.float32)

    for pid, per in enumerate(PERIOD_ORDER):
        m = ev_period_ids == pid
        if not np.any(m) or per not in tof_json["periods"]:
            continue
        tb_p, tw_p, sg_p = _lookup_maps_period(
            tof_json["periods"][per], per, trk_x_all[m], trk_y_all[m], q_all[m], out_dtype=np.float64
        )
        tcal_all[m] = (t2_all[m].astype(np.float64) - tb_p - tw_p).astype(np.float32)
        sig_all[m] = sg_p.astype(np.float32)

    # Valid & above-MIP matrix (N, 14) with fiducial/opposite-bar Timing protection
    valid_mip = np.zeros((n_tot, len(CHANNELS)), dtype=bool)
    valid_anyq = np.zeros((n_tot, len(CHANNELS)), dtype=bool)
    for c_idx, cname in enumerate(CHANNELS):
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        px, py = trk_x_all[:, p_idx], trk_y_all[:, p_idx]
        pos_ok = np.isfinite(px) & np.isfinite(py) & (np.abs(px) < 150.0) & (np.abs(py) < 150.0)
        if cname == "Timing01":
            pos_ok &= py < 10.0
        elif cname == "Timing23":
            pos_ok &= py > -10.0
        v_bit = ((valid_mask_all & (1 << c_idx)) != 0) & np.isfinite(tcal_all[:, c_idx]) & pos_ok
        valid_anyq[:, c_idx] = v_bit
        valid_mip[:, c_idx] = v_bit & ((above_mip_all & (1 << c_idx)) != 0)

    down_mask = np.zeros(len(CHANNELS), dtype=bool)
    down_mask[PRIMARY_DOWNSTREAM_CH_INDICES] = True
    prim_mask = down_mask.copy()
    prim_mask[0] = True
    prim_mask[1] = True

    fits = _fit_speed_and_down_batch(tcal_all, sig_all, valid_mip, down_mask, prim_mask, return_w_down=False)

    # ── 1) Single-muon LOSO + Split-Station Closure & Run-Level Holdout ──────
    is_c0 = ev["is_cat0"] == 1
    w0 = np.asarray(ev["w0"], dtype=np.float32)
    closure_1trk_rows, max_abs_mu = evaluate_single_muon_split_closure(
        ev_period_ids, t2_all, tcal_all, sig_all, valid_mip, fits, is_c0, w0, down_mask,
        sample_mask=None, split_label="in_sample", min_events=100,
    )

    with open(out_dir / "closure_single_muon_summary.tsv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(closure_1trk_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(closure_1trk_rows)
    print(f"[validate] 1-track LOSO+split closure: max |mu_cal| across primary scintillators = {max_abs_mu:.5f} ns")

    # Independent run-level holdout validation (reuses prebuilt holdout maps ONLY after fail-closed check!)
    holdout_summary: dict[str, Any] = {"enabled": False}
    if args.holdout_fraction > 0.0:
        prebuilt_holdout_json: dict[str, Any] | None = None
        strict_prebuilt = True
        need_refit_cols = True

        if args.holdout_tof_maps:
            with open(args.holdout_tof_maps) as f:
                prebuilt_holdout_json = json.load(f)
            strict_prebuilt = True
            need_refit_cols = False
        else:
            # Auto-detect if --tof-maps itself already carries a matching holdout_split
            expected_split_probe = split_runs_train_holdout(
                ev["run"], holdout_fraction=args.holdout_fraction, seed=args.holdout_seed
            )
            try:
                validate_prebuilt_holdout_tof_maps(
                    tof_json, expected_split_probe,
                    holdout_fraction=args.holdout_fraction,
                    holdout_seed=args.holdout_seed,
                )
                prebuilt_holdout_json = tof_json
                strict_prebuilt = True
                need_refit_cols = False
                print("[validate] Auto-detected matching holdout_split in --tof-maps; skipping redundant refit.")
            except ValueError:
                prebuilt_holdout_json = None
                strict_prebuilt = False
                need_refit_cols = True

        hold_ev = dict(ev)
        if need_refit_cols:
            # Load optional Pass-2 columns only when falling back to refit on train runs
            for extra_col in (
                "is_cat1", "w1", "dig2_mask",
                "Timing0_bcidtime", "Timing1_bcidtime", "Timing2_bcidtime", "Timing3_bcidtime",
                "Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status",
                "x_at_Timing",
            ):
                if extra_col in tf["calib_events"]:
                    hold_ev[extra_col] = tf["calib_events"][extra_col].array(library="np")

        holdout_res = run_independent_run_holdout_validation(
            hold_ev,
            holdout_fraction=args.holdout_fraction,
            holdout_seed=args.holdout_seed,
            holdout_tof_json=prebuilt_holdout_json,
            strict_holdout_tof=strict_prebuilt,
        )
        del hold_ev
        if holdout_res["rows"]:
            with open(out_dir / "closure_holdout_summary.tsv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(holdout_res["rows"][0].keys()), delimiter="\t")
                writer.writeheader()
                writer.writerows(holdout_res["rows"])
        if holdout_res.get("spatial_flatness_rows"):
            with open(out_dir / "closure_spatial_flatness_holdout.tsv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(holdout_res["spatial_flatness_rows"][0].keys()), delimiter="\t"
                )
                writer.writeheader()
                writer.writerows(holdout_res["spatial_flatness_rows"])
        holdout_summary = {
            "enabled": True,
            "holdout_maps_source": holdout_res["holdout_maps_source"],
            "holdout_fraction": args.holdout_fraction,
            "holdout_seed": args.holdout_seed,
            "n_train_runs": holdout_res["n_train_runs"],
            "n_holdout_runs": holdout_res["n_holdout_runs"],
            "n_holdout_events": holdout_res["n_holdout_events"],
            "max_abs_holdout_mu_ns": round(holdout_res["max_abs_holdout_mu_ns"], 5),
            "holdout_mean_under_0p05ns": holdout_res["holdout_mean_under_0p05ns"],
            "max_abs_holdout_y_slope_ns_per_mm": holdout_res["max_abs_holdout_y_slope_ns_per_mm"],
            "max_holdout_peak_to_valley_ns": holdout_res["max_holdout_peak_to_valley_ns"],
            "max_abs_holdout_mu_t0_down_ns": holdout_res["max_abs_holdout_mu_t0_down_ns"],
            "holdout_t0_down_by_period": holdout_res["holdout_t0_down_by_period"],
        }
        print(
            f"[validate] Independent run-holdout closure ({holdout_res['holdout_maps_source']}): "
            f"n_hold_runs={holdout_res['n_holdout_runs']} "
            f"max |mu_holdout|={holdout_res['max_abs_holdout_mu_ns']:.5f} ns "
            f"max |y_slope|={holdout_res['max_abs_holdout_y_slope_ns_per_mm']:.6f} ns/mm "
            f"max P2V={holdout_res['max_holdout_peak_to_valley_ns']:.4f} ns "
            f"max |mu(t0_down)|={holdout_res['max_abs_holdout_mu_t0_down_ns']:.5f} ns"
        )

    # Also emit in-sample per-channel y-slope & peak-to-valley flatness diagnostics
    insample_flat_rows: list[dict[str, Any]] = []
    for pid, per in enumerate(PERIOD_ORDER):
        mp = is_c0 & (ev_period_ids == pid)
        if not np.any(mp):
            continue
        fmap = evaluate_spatial_flatness(
            tcal_all[mp].astype(np.float64),
            trk_y_all[mp].astype(np.float64),
            valid_mip[mp],
            w0[mp].astype(np.float64),
            active_channels_for_period(per),
        )
        for cname, fdict in fmap.items():
            insample_flat_rows.append({
                "split": "in_sample",
                "period": per,
                "channel": cname,
                "n_events": int(fdict["n_events"]),
                "n_bins_used": int(fdict["n_bins_used"]),
                "y_slope_ns_per_mm": f"{fdict['y_slope_ns_per_mm']:.6f}",
                "y_slope_err_ns_per_mm": f"{fdict['y_slope_err_ns_per_mm']:.6f}",
                "peak_to_valley_ns": f"{fdict['peak_to_valley_ns']:.5f}",
                "max_abs_bin_mu_ns": f"{fdict['max_abs_bin_mu_ns']:.5f}",
            })
    if insample_flat_rows:
        with open(out_dir / "closure_spatial_flatness_insample.tsv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(insample_flat_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(insample_flat_rows)

    # Paired A/B evaluation of legacy vs PS2/3 downstream mask on identical cat0 cohort
    ps23_ab_rows = evaluate_paired_ps23_ab(tcal_all, sig_all, valid_mip, is_c0, ev_period_ids)
    if ps23_ab_rows:
        with open(out_dir / "closure_ps23_ab_summary.tsv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ps23_ab_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(ps23_ab_rows)

    # ── 2) Multi-track (N_long = 2, 3) Pull Validation & d12 Dependence ───────
    in_time = fits["ok_sp"] & (fits["beta"] > 0.98) & (fits["beta"] < 1.02) & (np.abs(fits["t0_sp"]) < 1.0)
    mt_rows: list[dict[str, Any]] = []
    mt_pulls_ok = True
    for ntrk, cat_flag in ((2, ev["is_cat2"] == 1), (3, ev["is_cat3"] == 1)):
        m_nt = cat_flag & in_time
        for cname in ("VetoNu0", "VetoNu1", "Veto10", "Veto20", "Veto21", "Timing01", "Timing23", "Preshower0", "Muon0"):
            c_idx = CH_TO_IDX[cname]
            w_c = _get_w_down_col(fits, valid_mip, sig_all, down_mask, m_nt, c_idx)
            tc_c = tcal_all[m_nt, c_idx].astype(np.float64, copy=False)
            sg_c = sig_all[m_nt, c_idx].astype(np.float64, copy=False)
            sum_wl = fits["sum_wd"][m_nt] - w_c
            sum_wtl = fits["sum_wtd"][m_nt] - (w_c * tc_c if down_mask[c_idx] else 0.0)
            n_l = fits["n_down"][m_nt] - (1 if down_mask[c_idx] else 0) * (valid_mip[m_nt, c_idx].astype(np.int32))
            ok = valid_mip[m_nt, c_idx] & (n_l >= 2) & (sum_wl > 0)
            if np.count_nonzero(ok) < 40:
                continue
            pull = (tc_c[ok] - sum_wtl[ok] / sum_wl[ok]) / np.sqrt(sg_c[ok] ** 2 + 1.0 / sum_wl[ok])
            mu_p, sig_p, _ = _weighted_core_gauss(pull, np.ones_like(pull))
            if ntrk == 2 and cname in ("VetoNu0", "VetoNu1", "Veto10", "Veto20", "Timing01", "Timing23") and not (0.88 <= sig_p <= 1.12):
                mt_pulls_ok = False
            mt_rows.append({
                "n_long_tracks": ntrk,
                "slice": "all_intime",
                "channel": cname,
                "n_events": int(np.count_nonzero(ok)),
                "pull_mu": f"{mu_p:.4f}",
                "pull_sigma": f"{sig_p:.4f}",
            })
        # Also bin VetoNu0 & Veto20 vs d12_trig_mm
        d12 = ev["d12_trig_mm"][m_nt]
        for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 400)):
            md = (d12 >= lo) & (d12 < hi)
            for cname in ("VetoNu0", "Veto20"):
                c_idx = CH_TO_IDX[cname]
                w_c = _get_w_down_col(fits, valid_mip, sig_all, down_mask, m_nt, c_idx)
                tc_c = tcal_all[m_nt, c_idx].astype(np.float64, copy=False)
                sg_c = sig_all[m_nt, c_idx].astype(np.float64, copy=False)
                sum_wl = fits["sum_wd"][m_nt] - w_c
                sum_wtl = fits["sum_wtd"][m_nt] - (w_c * tc_c if down_mask[c_idx] else 0.0)
                ok = md & valid_mip[m_nt, c_idx] & (sum_wl > 0)
                if np.count_nonzero(ok) < 25:
                    continue
                pull = (tc_c[ok] - sum_wtl[ok] / sum_wl[ok]) / np.sqrt(sg_c[ok] ** 2 + 1.0 / sum_wl[ok])
                mu_p, sig_p, _ = _weighted_core_gauss(pull, np.ones_like(pull))
                mt_rows.append({
                    "n_long_tracks": ntrk,
                    "slice": f"d12_{lo}_{hi}mm",
                    "channel": cname,
                    "n_events": int(np.count_nonzero(ok)),
                    "pull_mu": f"{mu_p:.4f}",
                    "pull_sigma": f"{sig_p:.4f}",
                })

    with open(out_dir / "closure_multitrack_pull_summary.tsv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mt_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(mt_rows)

    # ── 3) Speed, Runs 14647/16023, _back Schema Subset, & VetoNu Cone Check ──
    speed_rows: list[dict[str, Any]] = []
    # Check full Run 3 periods + highlighted runs 14647 / 16023 + simulated _back schema (without Veto11 in 2022/23, without PS23/Muon)
    back_mask = np.zeros(len(CHANNELS), dtype=bool)
    back_mask[[2, 3, 4, 5, 6, 7, 8, 9]] = True
    back_prim_mask = back_mask.copy()
    back_prim_mask[[0, 1]] = True
    fits_noback_mups = _fit_speed_and_down_batch(
        tcal_all, sig_all, valid_mip, back_mask, back_prim_mask, return_w_down=False
    )

    for label, mask_ev, fdict in [
        ("Run3_all_cat0", is_c0, fits),
        ("Run3_back_subset_cat0", is_c0, fits_noback_mups),
        ("Run_14647", is_c0 & (ev["run"] == 14647), fits),
        ("Run_16023", is_c0 & (ev["run"] == 16023), fits),
        ("Period_2025", is_c0 & (ev_period_ids == PERIOD_TO_ID["2025"]), fits),
        ("Period_2026", is_c0 & (ev_period_ids == PERIOD_TO_ID["2026"]), fits),
    ]:
        ok = mask_ev & fdict["ok_sp"] & np.isfinite(fdict["beta"]) & (fdict["beta"] > 0.7) & (fdict["beta"] < 1.3)
        if np.count_nonzero(ok) < 20:
            continue
        mu_b, sig_b = _core_gauss_unitless(fdict["beta"][ok], w0[ok].astype(np.float64))
        chi2_ndof = fdict["chi2_sp"][ok] / np.maximum(fdict["ndof_sp"][ok], 1)
        speed_rows.append({
            "sample": label,
            "n_events": int(np.count_nonzero(ok)),
            "beta_mu": f"{mu_b:.5f}",
            "beta_sigma": f"{sig_b:.5f}",
            "chi2_ndof_median": f"{float(np.median(chi2_ndof)):.4f}",
            "chi2_ndof_mean": f"{float(np.mean(chi2_ndof[chi2_ndof < 20])):.4f}",
        })

    # Circular cone area-weighted lookup vs point lookup on VetoNu0 (2024_CaloNu cat0)
    cone_results: dict[str, Any] = {}
    m_vn_test = is_c0 & (ev_period_ids == PERIOD_TO_ID["2024_CaloNu"]) & valid_mip[:, 0] & (fits["n_down"] >= 3)
    idx_vn = np.flatnonzero(m_vn_test)[:20000]
    if len(idx_vn) >= 200:
        t0_vn = fits["t0_down"][idx_vn]
        s0_vn = fits["sig_t0_down"][idx_vn]
        # Point lookup pull
        p_pt = (tcal_all[idx_vn, 0].astype(np.float64) - t0_vn) / np.sqrt(sig_all[idx_vn, 0].astype(np.float64) ** 2 + s0_vn ** 2)
        mu_pt, sig_pt, _ = _weighted_core_gauss(p_pt, np.ones_like(p_pt))
        cone_results["point_R0"] = (round(mu_pt, 4), round(sig_pt, 4))
        cd_vn0 = tof_json["periods"]["2024_CaloNu"]["channels"]["VetoNu0"]
        t2_vn = t2_all[idx_vn, 0].astype(np.float64)
        q_vn = q_all[idx_vn, 0].astype(np.float64)
        tx_vn = trk_x_all[idx_vn, 0].astype(np.float64)
        ty_vn = trk_y_all[idx_vn, 0].astype(np.float64)
        for R_mm in (15.0, 30.0, 50.0):
            tc_c, sc_c = _circular_cone_lookup(cd_vn0, t2_vn, q_vn, tx_vn, ty_vn, R_mm)
            p_c = (tc_c - t0_vn) / np.sqrt(sc_c ** 2 + s0_vn ** 2)
            mu_c, sig_c, _ = _weighted_core_gauss(p_c, np.ones_like(p_c))
            cone_results[f"cone_R{int(R_mm)}"] = (round(mu_c, 4), round(sig_c, 4))
            speed_rows.append({
                "sample": f"VetoNu0_cone_R{int(R_mm)}mm",
                "n_events": len(idx_vn),
                "beta_mu": f"{mu_c:.4f} (pull_mu)",
                "beta_sigma": f"{sig_c:.4f} (pull_sig)",
                "chi2_ndof_median": f"pt={sig_pt:.4f}",
                "chi2_ndof_mean": "",
            })

    with open(out_dir / "closure_speed_and_cone_summary.tsv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(speed_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(speed_rows)

    # ── 4) Generate All 7 Diagnostic Plots ───────────────────────────────────
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Pass 1 offsets stability + Digitizer-2 -16 ns audit
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    run_nums = sorted(int(r) for r in ref_json["runs"].keys())
    for cname, col in (("Veto20", "C0"), ("Veto10", "C1"), ("Timing01", "C2"), ("Preshower0", "C3"), ("Muon0", "C4")):
        xs, ys_b, ys_t = [], [], []
        for r in run_nums:
            ch = ref_json["runs"][str(r)]["channels"].get(cname)
            if ch and ch.get("t_ref_bcid") is not None:
                xs.append(r)
                ys_b.append(ch["t_ref_bcid"])
                ys_t.append(ch["t_trig_rel_ref"])
        axes[0, 0].scatter(xs, ys_b, s=8, label=cname, alpha=0.8, color=col)
        axes[0, 1].scatter(xs, ys_t, s=8, label=cname, alpha=0.8, color=col)
    axes[0, 0].set_title(r"Pass 1 Per-Run $t_{\mathrm{ref}}^{\mathrm{BCID}}$ across 717 Run 3 Runs")
    axes[0, 0].set_xlabel("Run Number")
    axes[0, 0].set_ylabel(r"$t_{\mathrm{ref}}^{\mathrm{BCID}}$ [ns]")
    axes[0, 0].legend(markerscale=2, ncol=2, fontsize=8)
    axes[0, 1].set_title(r"Pass 1 $t_{\mathrm{trig}} - t_{\mathrm{trig}}(\mathrm{Veto20})$ across Run 3")
    axes[0, 1].set_xlabel("Run Number")
    axes[0, 1].set_ylabel(r"$t_{\mathrm{trig}}^{\mathrm{rel}}$ [ns]")
    axes[0, 1].legend(markerscale=2, ncol=2, fontsize=8)

    # Read Digitizer-2 shifts from pass1_run_offsets_summary.tsv
    dtrig_512, dloc_512, r_512, ch_512 = [], [], [], []
    with open(args.pass1_tsv) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["dloc_shift_512_ns"] and row["dtrig_shift_512_ns"]:
                r_512.append(int(row["run"]))
                ch_512.append(row["channel"])
                dtrig_512.append(float(row["dtrig_shift_512_ns"]))
                dloc_512.append(float(row["dloc_shift_512_ns"]))
    if dloc_512:
        med_dloc = float(np.median(dloc_512))
        axes[1, 0].hist(dloc_512, bins=60, range=(-17.5, -14.5), color="crimson", alpha=0.8)
        axes[1, 0].axvline(med_dloc, color="k", linestyle="--", label=f"Median {med_dloc:.3f} ns")
        axes[1, 0].set_title("Digitizer-2 (status & 512) localtime Jump vs VetoNu0")
        axes[1, 0].set_xlabel(r"$\Delta t_{\mathrm{local}}(\mathrm{st512} - \mathrm{st0})$ [ns]")
        axes[1, 0].set_ylabel("Run-Channel Entries")
        axes[1, 0].legend()
        axes[1, 1].hist(dtrig_512, bins=60, range=(-0.5, 0.5), color="teal", alpha=0.8)
        axes[1, 1].axvline(0.0, color="k", linestyle="--")
        axes[1, 1].set_title("Digitizer-2 (status & 512) triggertime Alignment")
        axes[1, 1].set_xlabel(r"$\Delta t_{\mathrm{trig}}(\mathrm{st512} - \mathrm{st0})$ [ns]")
        axes[1, 1].set_ylabel("Run-Channel Entries")
    fig.savefig(out_dir / "fig1_pass1_offsets_and_digitizer2.png", dpi=180)
    plt.close(fig)

    # Fig 2: Unwrap residual |r_unwrap| + fail rates across periods
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    r_edges = np.linspace(0.0, HALF_CLOCK_PERIOD_NS, 126)
    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    for cname in ("VetoNu0", "Veto10", "Veto20", "Timing01", "Preshower0", "Muon0"):
        tot_h = np.zeros(125, dtype=np.float64)
        for per in PERIOD_ORDER:
            hk = f"h_r_unwrap_{per}_{cname}"
            if hk in tf:
                tot_h += tf[hk].values(flow=False)
        if np.sum(tot_h) > 0:
            ax1.step(r_cent, tot_h / np.sum(tot_h), where="mid", label=cname)
    ax1.axvline(QUARTER_CLOCK_PERIOD_NS, color="red", linestyle="--", label=f"Cut {QUARTER_CLOCK_PERIOD_NS:.3f} ns")
    ax1.set_yscale("log")
    ax1.set_title(r"Full Run 3 $r_{\mathrm{unwrap}}$ Distribution (19.67B entries)")
    ax1.set_xlabel(r"$r_{\mathrm{unwrap}}$ [ns]")
    ax1.set_ylabel("Normalized Fraction")
    ax1.legend(fontsize=8, ncol=2)

    urows = list(csv.DictReader(open(args.unwrap_tsv), delimiter="\t"))
    chs_u = ["VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21", "Timing01", "Timing23", "Preshower0", "Preshower1", "Muon0", "Muon1"]
    x_u = np.arange(len(chs_u))
    any_pos_u = False
    for per in PERIOD_ORDER:
        vals_u = []
        for c in chs_u:
            hit = [float(r["fail_rate_pct"]) for r in urows if r["period"] == per and r["channel"] == c]
            v = hit[0] if hit else np.nan
            if np.isfinite(v) and v > 0.0:
                any_pos_u = True
            vals_u.append(v)
        ax2.plot(x_u, vals_u, "o-", markersize=4, label=per)
    ax2.axhline(0.10, color="k", linestyle="--", label="Quirk ~0.1%")
    ax2.set_xticks(x_u)
    ax2.set_xticklabels(chs_u, rotation=35, ha="right", fontsize=8)
    ax2.set_title(rf"Step 2 $r_{{\mathrm{{unwrap}}}} > {QUARTER_CLOCK_PERIOD_NS:.3f}\ \mathrm{{ns}}$ Fail Rate [%]")
    ax2.set_ylabel("Fail Rate [%]")
    if any_pos_u:
        ax2.set_yscale("log")
    else:
        ax2.set_ylim(-0.005, 0.12)
        ax2.text(
            0.5, 0.45,
            f"All 76 period-channel entries: 0 / 2.87B unwrap failures (>{QUARTER_CLOCK_PERIOD_NS:.3f} ns)",
            transform=ax2.transAxes, ha="center", va="center", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="honeydew", alpha=0.85),
        )
    ax2.legend(fontsize=8, ncol=2)
    fig.savefig(out_dir / "fig2_unwrap_residual_and_fail_rate.png", dpi=180)
    plt.close(fig)

    # Fig 3: Single-muon LOO closure mean & sigma_int across periods & channels
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.0), sharex=True, constrained_layout=True)
    x_c = np.arange(len(CHANNELS))
    for per in PERIOD_ORDER:
        mus, sigs = [], []
        for c in CHANNELS:
            match = [r for r in closure_1trk_rows if r["period"] == per and r["channel"] == c]
            mus.append(float(match[0]["cal_mu_ns"]) if match else np.nan)
            sigs.append(float(match[0]["cal_sigma_int_ns"]) if match else np.nan)
        ax1.plot(x_c, mus, "o-", markersize=4, label=per)
        ax2.plot(x_c, sigs, "o-", markersize=4, label=per)
    ax1.axhline(0.03, color="r", linestyle="--", label=r"$\pm 0.03\ \mathrm{ns}$ target")
    ax1.axhline(-0.03, color="r", linestyle="--")
    ax1.axhline(0.0, color="k", linewidth=0.8)
    ax1.set_ylabel(r"LOO Mean $\mu$ [ns]")
    ax1.set_title("Single-Muon Leave-One-Out Core Gaussian Mean & Deconvolved Resolution across Run 3")
    ax1.legend(ncol=4, fontsize=8)
    q_xs = [CH_TO_IDX[c] for c in QUIRK_REF_SIGMA]
    q_ys = [QUIRK_REF_SIGMA[c] for c in QUIRK_REF_SIGMA]
    ax2.plot(q_xs, q_ys, "k*--", markersize=9, label="Quirk PRL Fig. 6 ref")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(CHANNELS, rotation=30, ha="right")
    ax2.set_ylabel(r"Intrinsic Resolution $\sigma_{\mathrm{int}}$ [ns]")
    ax2.set_ylim(0.0, 2.3)
    ax2.legend(ncol=4, fontsize=8)
    fig.savefig(out_dir / "fig3_loo_single_muon_closure.png", dpi=180)
    plt.close(fig)

    # Fig 4: 2D TOF & sigma_2d maps for representative channels (2024_CaloNu & 2026)
    show_2d = [
        ("2024_CaloNu", "VetoNu0"), ("2024_CaloNu", "Veto10"), ("2024_CaloNu", "Veto20"),
        ("2024_CaloNu", "Timing01"), ("2024_CaloNu", "Timing23"), ("2024_CaloNu", "Preshower0"),
        ("2026", "Muon0"), ("2026", "Muon1"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), constrained_layout=True)
    for ax, (per, cname) in zip(axes.ravel(), show_2d):
        tb = np.asarray(tof_json["periods"][per]["channels"][cname]["t_bar"]).reshape(GRID_N, GRID_N).T
        im = ax.imshow(tb, origin="lower", extent=[GRID_MIN_MM, GRID_MAX_MM, GRID_MIN_MM, GRID_MAX_MM], cmap="coolwarm", vmin=-1.2, vmax=1.2)
        ax.set_title(f"{cname} ({per})")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        fig.colorbar(im, ax=ax, shrink=0.82, label=r"$\bar{t}$ [ns]")
    fig.suptitle(r"Calibrated $12 \times 12$ ($25 \times 25\ \mathrm{mm}^2$) 2D Photon TOF Maps $\bar{t}_{i;ab}(x,y)$", fontsize=13)
    fig.savefig(out_dir / "fig4_tof_and_sigma_2d_maps.png", dpi=180)
    plt.close(fig)

    # Fig 5: Time-walk delta_t(Q) & floored power-law sigma(Q)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    p24c = tof_json["periods"]["2024_CaloNu"]["channels"]
    p26 = tof_json["periods"]["2026"]["channels"]
    for src, lbl_p, cname in [
        (p24c, "2024_CaloNu", "VetoNu0"), (p24c, "2024_CaloNu", "Veto10"),
        (p24c, "2024_CaloNu", "Veto20"), (p24c, "2024_CaloNu", "Timing23"),
        (p26, "2026", "Muon0"),
    ]:
        cd = src[cname]
        if cd["time_walk_q"]:
            ax1.plot(cd["time_walk_q"], cd["time_walk_dt"], "o-", markersize=4, label=f"{cname} ({lbl_p})")
        qgrid = np.linspace(15.0, 200.0, 120)
        # Center cell (5,5) power-law curve
        k0 = 5 * GRID_N + 5
        if cd["has_power_law"][k0]:
            sig_q = np.sqrt((cd["amp_a"][k0] * (qgrid ** (-cd["power_a"][k0]))) ** 2 + cd["floor_c"][k0] ** 2)
            ax2.plot(qgrid, sig_q, label=f"{cname} ({lbl_p}): A={cd['amp_a'][k0]:.1f}, a={cd['power_a'][k0]:.2f}, c={cd['floor_c'][k0]:.2f}")
    ax1.axhline(0.0, color="k", linewidth=0.8)
    ax1.set_xlim(10, 210)
    ax1.set_title(r"Low-Charge Time-Walk Curve $\delta\bar{t}_i(Q)$")
    ax1.set_xlabel("Raw Charge $Q$ [pC]")
    ax1.set_ylabel(r"$\delta\bar{t}_i(Q)$ [ns]")
    ax1.legend(fontsize=8)
    ax2.set_title(r"Floored Power-Law Resolution $\sigma(Q) = \sqrt{(AQ^{-a})^2 + c^2}$")
    ax2.set_xlabel("Raw Charge $Q$ [pC]")
    ax2.set_ylabel(r"$\sigma(Q)$ [ns]")
    ax2.legend(fontsize=8)
    fig.savefig(out_dir / "fig5_timewalk_and_charge_resolution.png", dpi=180)
    plt.close(fig)

    # Fig 6: Multi-track Pull distributions & d12 dependence
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    m2 = (ev["is_cat2"] == 1) & in_time
    p_edges = np.linspace(-4.0, 4.0, 41)
    for cname in ("VetoNu0", "Veto10", "Veto20", "Timing01"):
        c_idx = CH_TO_IDX[cname]
        w_c = _get_w_down_col(fits, valid_mip, sig_all, down_mask, m2, c_idx)
        tc_c = tcal_all[m2, c_idx].astype(np.float64, copy=False)
        sg_c = sig_all[m2, c_idx].astype(np.float64, copy=False)
        sum_wl = fits["sum_wd"][m2] - w_c
        sum_wtl = fits["sum_wtd"][m2] - (w_c * tc_c if down_mask[c_idx] else 0.0)
        ok = valid_mip[m2, c_idx] & (sum_wl > 0)
        if np.count_nonzero(ok) >= 40:
            pull = (tc_c[ok] - sum_wtl[ok] / sum_wl[ok]) / np.sqrt(sg_c[ok] ** 2 + 1.0 / sum_wl[ok])
            mu_p, sig_p, _ = _weighted_core_gauss(pull, np.ones_like(pull))
            axes[0].hist(pull, bins=p_edges, density=True, histtype="step", linewidth=1.6, label=f"{cname}: $\\mu={mu_p:+.2f},\\ \\sigma={sig_p:.2f}$")
    xs_u = np.linspace(-4, 4, 200)
    axes[0].plot(xs_u, np.exp(-0.5 * xs_u ** 2) / math.sqrt(2 * math.pi), "k--", label=r"$\mathcal{N}(0,1)$")
    axes[0].set_title(r"$N_{\mathrm{long}}=2$ In-Time LOO Pulls ($0.98<v/c<1.02,\ |t_0|<1\ \mathrm{ns}$)")
    axes[0].set_xlabel("Pull")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)

    # Right panel: Pull sigma vs d12 slice
    d12_labels = ["d12_0_30mm", "d12_30_60mm", "d12_60_120mm", "d12_120_400mm"]
    xd = np.arange(len(d12_labels))
    for cname in ("VetoNu0", "Veto20"):
        sigs_d = []
        for sl in d12_labels:
            hit = [float(r["pull_sigma"]) for r in mt_rows if int(r["n_long_tracks"]) == 2 and r["slice"] == sl and r["channel"] == cname]
            sigs_d.append(hit[0] if hit else np.nan)
        axes[1].plot(xd, sigs_d, "o-", label=f"2-track {cname}")
    axes[1].axhspan(0.88, 1.12, color="green", alpha=0.12, label=r"$1.00 \pm 0.12$ target")
    axes[1].axhline(1.0, color="k", linestyle="--")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(["0-30 mm", "30-60 mm", "60-120 mm", ">120 mm"])
    axes[1].set_ylabel("Pull Gaussian Width $\\sigma$")
    axes[1].set_ylim(0.6, 1.4)
    axes[1].set_title(r"$N_{\mathrm{long}}=2$ Pull Width vs Track Separation $d_{12}$")
    axes[1].legend(fontsize=8)
    fig.savefig(out_dir / "fig6_multitrack_pull_and_d12.png", dpi=180)
    plt.close(fig)

    # Fig 7: Speed beta=v/c, chi2/ndof, Runs 14647/16023 + back schema + VetoNu cone
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), constrained_layout=True)
    for lbl, mask_ev, fdict in [
        ("Run 3 Full", is_c0, fits),
        ("Run 14647", is_c0 & (ev["run"] == 14647), fits),
        ("Run 16023", is_c0 & (ev["run"] == 16023), fits),
        ("2022-24 back subset", is_c0, fits_noback_mups),
    ]:
        ok = mask_ev & fdict["ok_sp"] & (fdict["beta"] > 0.85) & (fdict["beta"] < 1.15)
        if np.count_nonzero(ok) >= 30:
            axes[0, 0].hist(fdict["beta"][ok], bins=60, range=(0.88, 1.12), density=True, histtype="step", label=lbl, weights=w0[ok])
            c2 = fdict["chi2_sp"][ok] / np.maximum(fdict["ndof_sp"][ok], 1)
            axes[0, 1].hist(c2, bins=50, range=(0.0, 5.0), density=True, histtype="step", label=lbl, weights=w0[ok])
    axes[0, 0].axvline(1.0, color="k", linestyle="--")
    axes[0, 0].set_title(r"1-Track Muon Speed $\beta = v/c$")
    axes[0, 0].set_xlabel(r"$\beta = v/c$")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_title(r"Speed Fit Reduced $\chi^2 / \mathrm{ndof}$")
    axes[0, 1].set_xlabel(r"$\chi^2 / \mathrm{ndof}$")
    axes[0, 1].legend(fontsize=8)

    if cone_results:
        keys_c = list(cone_results.keys())
        yc_s = [cone_results[k][1] for k in keys_c]
        axes[1, 0].bar(range(len(keys_c)), yc_s, color=["steelblue", "orange", "coral", "crimson"][:len(keys_c)])
        axes[1, 0].axhspan(0.88, 1.12, color="green", alpha=0.12)
        axes[1, 0].axhline(1.0, color="k", linestyle="--")
        axes[1, 0].set_xticks(range(len(keys_c)))
        axes[1, 0].set_xticklabels(keys_c)
        axes[1, 0].set_ylim(0.5, 1.35)
        axes[1, 0].set_ylabel("Pull Width $\\sigma$")
        axes[1, 0].set_title(r"VetoNu0 Circular-Cone Lookup ($R=15,30,50\ \mathrm{mm}$) vs Point")

    # Bottom-right: Period-by-period mean chi2/ndof & VetoNu0 LOO mean
    p_mus = []
    for per in PERIOD_ORDER:
        hit = [float(r["cal_mu_ns"]) for r in closure_1trk_rows if r["period"] == per and r["channel"] == "VetoNu0"]
        p_mus.append(hit[0] if hit else np.nan)
    axes[1, 1].plot(range(len(PERIOD_ORDER)), p_mus, "o-", color="navy", label="VetoNu0 LOO mean")
    axes[1, 1].axhline(0.03, color="r", linestyle="--")
    axes[1, 1].axhline(-0.03, color="r", linestyle="--")
    axes[1, 1].axhline(0.0, color="k", linewidth=0.8)
    axes[1, 1].set_xticks(range(len(PERIOD_ORDER)))
    axes[1, 1].set_xticklabels(PERIOD_ORDER, rotation=25, ha="right", fontsize=8)
    axes[1, 1].set_ylabel(r"$\mu(\Delta t_{\mathrm{VetoNu0}})$ [ns]")
    axes[1, 1].set_title("VetoNu0 Closure Stability Across All 7 Periods")
    axes[1, 1].legend(fontsize=8)
    fig.savefig(out_dir / "fig7_speed_chi2_cone_and_back_closure.png", dpi=180)
    plt.close(fig)

    gates = {
        "total_calib_json_bytes": int(tot_calib_bytes),
        "size_under_2mb": tot_calib_bytes < 2 * 1024 * 1024,
        "max_abs_primary_loo_mu_ns": round(max_abs_mu, 5),
        "single_muon_mean_under_0p03ns": max_abs_mu < 0.03,
        "multitrack_pull_widths_in_band": mt_pulls_ok,
        "run_level_holdout_validation": holdout_summary,
        "n_runs_offsets": len(ref_json["runs"]),
        "n_excluded_runs_offsets": len(ref_json.get("excluded_runs", {})),
        "n_periods_tof_maps": len(tof_json["periods"]),
        "cone_results": cone_results,
    }
    with open(out_dir / "closure_acceptance_checks.json", "w") as f:
        json.dump(gates, f, indent=2)
    print("[validate] Acceptance checks:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
