#!/usr/bin/env python3
"""
Stage T1 (Run 3 Scintillator Timing Calibration) Pass 1 & Pass 2 fitter.

Subcommands:
  fit-pass1: Merge per-run Pass 1 histograms/summaries across 717 Run 3 runs,
             fit circular bcidtime zero-points and full-aperture Preshower0
             triggertime offsets, audit Digitizer-2 (status & 512) alignment,
             and emit ref_offsets_run3.json + pass1_run_offsets_summary.tsv.
  fit-pass2: Merge Pass 2 unwrap residuals & stratified calibration records,
             run 5-iteration inverse-variance weighted Leave-One-Out (LOO)
             calibration (2D 12x12 TOF maps, low-charge time-walk, floored
             power-law resolution) across all 7 periods, and emit
             tof_maps_run3.json + pass2_unwrap_audit.tsv.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ctypes
import gc
import glob
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit, minimize
import uproot

# Exact LHC clock period from Calypso WaveformClock_v1.cxx:34-35 (40.07897 MHz)
LHC_CLOCK_FREQ_MHZ = 40.07897
LHC_CLOCK_PERIOD_NS = 1000.0 / LHC_CLOCK_FREQ_MHZ  # 24.95074100... ns
HALF_CLOCK_PERIOD_NS = 0.5 * LHC_CLOCK_PERIOD_NS   # 12.47537050... ns
QUARTER_CLOCK_PERIOD_NS = 0.25 * LHC_CLOCK_PERIOD_NS  # 6.23768525... ns
DIG2_ALIAS_PHASE_NS = LHC_CLOCK_PERIOD_NS - 16.0   # 8.95074100... ns (16.0 ns = 500 MHz 8-tick dig shift)

CHANNELS = [
    "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
    "Timing01", "Timing23", "Preshower0", "Preshower1",
    "Preshower2", "Preshower3", "Muon0", "Muon1",
]
CH_TO_IDX = {c: i for i, c in enumerate(CHANNELS)}

STATION_NAMES = ["VetoNu", "Veto1", "Veto2", "Timing", "Preshower", "Muon"]
CHANNEL_STATION_IDX = [
    0, 0,        # VetoNu0, VetoNu1
    1, 1,        # Veto10, Veto11
    2, 2,        # Veto20, Veto21
    3, 3,        # Timing01, Timing23
    4, 4, 4, 4,  # Preshower0, Preshower1, Preshower2, Preshower3
    5, 5,        # Muon0, Muon1
]

# Physical plate group matching TimingCalibration.cxx channelMetadata()
# Only (Preshower0, Preshower2) and (Preshower1, Preshower3) share a physical plate.
CHANNEL_PLATE_GROUP = [
    0, 1,        # VetoNu0, VetoNu1
    2, 3,        # Veto10, Veto11
    4, 5,        # Veto20, Veto21
    6, 7,        # Timing01, Timing23
    8, 9, 8, 9,  # Preshower0, Preshower1, Preshower2, Preshower3
    10, 11,      # Muon0, Muon1
]

CHANNEL_Z_M = np.array([
    -3.123, -3.102,  # VetoNu0, VetoNu1
    -1.790, -1.770,  # Veto10, Veto11
    -1.620, -1.599,  # Veto20, Veto21
    -0.022, -0.037,  # Timing01, Timing23
     2.583,  2.658,  # Preshower0, Preshower1
     2.583,  2.658,  # Preshower2, Preshower3
     3.825,  4.005,  # Muon0, Muon1
], dtype=np.float64)

DEFAULT_COVARIANCE_MODEL: dict[str, float] = {
    "rho_same_plate": 0.50,
    "rho_same_station": 0.20,
    "sigma_shared_board_ns": 0.04,
    "sigma_track_extrap_ns": 0.03,
    "track_corr_length_m": 2.0,
    "sigma_global_common_ns": 0.0,
}

CHANNEL_PLANE_IDX = [
    0, 0,  # VetoNu0, VetoNu1
    1, 1,  # Veto10, Veto11
    2, 2,  # Veto20, Veto21
    3, 3,  # Timing01, Timing23
    4, 5,  # Preshower0, Preshower1
    4, 5,  # Preshower2, Preshower3
    6, 7,  # Muon0, Muon1
]

MIP_THRESHOLDS = {
    "VetoNu0": 63.3, "VetoNu1": 64.1,
    "Veto10": 61.2, "Veto11": 59.0,
    "Veto20": 59.2, "Veto21": 57.0,
    "Timing01": 35.0, "Timing23": 35.0,
    "Preshower0": 3.50, "Preshower1": 3.12,
    "Preshower2": 0.90, "Preshower3": 0.60,
    "Muon0": 35.0, "Muon1": 35.0,
}

DEFAULT_SIGMAS = {
    "VetoNu0": 0.53, "VetoNu1": 0.54,
    "Veto10": 0.23, "Veto11": 0.23,
    "Veto20": 0.23, "Veto21": 0.24,
    "Timing01": 0.35, "Timing23": 0.35,
    "Preshower0": 0.28, "Preshower1": 0.28,
    "Preshower2": 0.30, "Preshower3": 0.32,
    "Muon0": 0.35, "Muon1": 0.35,
}

PRIMARY_DOWNSTREAM_CH_INDICES = [2, 3, 4, 5, 6, 7, 8, 9, 12, 13]
GRID_N = 12
GRID_MIN_MM = -150.0
GRID_MAX_MM = 150.0
GRID_STEP_MM = (GRID_MAX_MM - GRID_MIN_MM) / GRID_N  # 25 mm

PERIOD_ORDER = [
    "2022", "2023", "2024_preCaloNu", "2024_CaloNu",
    "2024_postCaloNu", "2025", "2026",
]
PERIOD_TO_ID = {p: i for i, p in enumerate(PERIOD_ORDER)}


def period_id_for_run_vec(runs: np.ndarray) -> np.ndarray:
    """Compact uint8 period ID array matching PERIOD_ORDER and period_for_run()."""
    r = np.asarray(runs)
    out = np.full(len(r), 6, dtype=np.uint8)  # 2026
    out[r < 21500] = 5  # 2025
    out[r < 18500] = 4  # 2024_postCaloNu
    out[r <= 16924] = 3  # 2024_CaloNu
    out[r < 15821] = 2  # 2024_preCaloNu
    out[r < 14000] = 1  # 2023
    out[r < 10000] = 0  # 2022
    return out


def wrap_lhc_clock(dt_ns: float | np.ndarray) -> float | np.ndarray:
    """
    Wrap time difference(s) symmetrically into [-T_BCID/2, +T_BCID/2] using the
    exact Calypso LHC clock period (T_BCID = 1000 / 40.07897 = 24.95074100... ns)
    and round-half-away-from-zero semantics matching C++ TimingCalibrator::wrapLhcClock.
    """
    if isinstance(dt_ns, np.ndarray):
        arr = np.asarray(dt_ns, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        fin = np.isfinite(arr)
        if np.any(fin):
            vals = arr[fin]
            q = vals / LHC_CLOCK_PERIOD_NS
            n = np.where(q >= 0.0, np.floor(q + 0.5), np.ceil(q - 0.5))
            out[fin] = vals - LHC_CLOCK_PERIOD_NS * n
        return out
    val = float(dt_ns)
    if not math.isfinite(val):
        return float("nan")
    q = val / LHC_CLOCK_PERIOD_NS
    n = math.floor(q + 0.5) if q >= 0.0 else math.ceil(q - 0.5)
    return val - LHC_CLOCK_PERIOD_NS * n


def is_good_timing_status(status: int | np.ndarray) -> bool | np.ndarray:
    """Strict Calypso timing status gate: accepts ONLY status == 0 or 512 (TimingShifted)."""
    if isinstance(status, np.ndarray):
        st = np.asarray(status, dtype=np.int64)
        return (st >= 0) & ((st & ~512) == 0)
    st_i = int(status)
    return st_i >= 0 and (st_i & ~512) == 0


def period_for_run(run: int) -> str:
    if run < 10000:
        return "2022"
    if run < 14000:
        return "2023"
    if run < 15821:
        return "2024_preCaloNu"
    if run <= 16924:
        return "2024_CaloNu"
    if run < 18500:
        return "2024_postCaloNu"
    if run < 21500:
        return "2025"
    return "2026"


def split_station_reference_groups(c_idx: int) -> tuple[list[int], list[int]]:
    """
    Return two mutually station-disjoint downstream reference channel index lists
    (group_a, group_b) that are BOTH disjoint from the physical station of c_idx.
    Used for three-cornered-hat covariance-corrected resolution inference.
    """
    st = CHANNEL_STATION_IDX[c_idx]
    if st == 0:    # VetoNu -> Front vs Back
        return [2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]
    if st == 1:    # Veto1 -> {Veto2, Timing} vs {Preshower, Muon}
        return [4, 5, 6, 7], [8, 9, 10, 11, 12, 13]
    if st == 2:    # Veto2 -> {Veto1, Timing} vs {Preshower, Muon}
        return [2, 3, 6, 7], [8, 9, 10, 11, 12, 13]
    if st == 3:    # Timing -> {Veto1, Veto2} vs {Preshower, Muon}
        return [2, 3, 4, 5], [8, 9, 10, 11, 12, 13]
    if st == 4:    # Preshower -> {Veto1, Veto2} vs {Timing, Muon}
        return [2, 3, 4, 5], [6, 7, 12, 13]
    # Muon -> {Veto1, Veto2} vs {Timing, Preshower}
    return [2, 3, 4, 5], [6, 7, 8, 9, 10, 11]


def split_runs_train_holdout(
    runs: np.ndarray | list[int],
    holdout_fraction: float = 0.25,
    seed: int = 20261120,
) -> dict[str, dict[str, list[int]]]:
    """
    Deterministically partition unique runs within each period into disjoint
    calibration (train) and independent holdout sets using SHA-256 ordering
    (independent of PYTHONHASHSEED).
    """
    if not (0.0 <= holdout_fraction < 1.0):
        raise ValueError(f"holdout_fraction must be in [0, 1), got {holdout_fraction}")
    unique_runs = sorted({int(r) for r in runs})
    by_period: dict[str, list[int]] = defaultdict(list)
    for r in unique_runs:
        by_period[period_for_run(r)].append(r)

    split: dict[str, dict[str, list[int]]] = {}
    for per, rlist in sorted(by_period.items()):
        if holdout_fraction <= 0.0 or len(rlist) < 2:
            split[per] = {"train_runs": list(rlist), "holdout_runs": []}
            continue
        ranked = sorted(
            rlist,
            key=lambda r: hashlib.sha256(f"{seed}:{per}:{r}".encode("utf-8")).hexdigest(),
        )
        n_hold = max(1, min(len(rlist) - 1, int(round(len(rlist) * holdout_fraction))))
        hold = sorted(ranked[:n_hold])
        train = sorted(ranked[n_hold:])
        split[per] = {"train_runs": train, "holdout_runs": hold}
    return split


def infer_channel_resolution_split_station(
    t_ch: np.ndarray,
    t_ref_a: np.ndarray,
    t_ref_b: np.ndarray,
    weights: np.ndarray | None = None,
    t_ref_comb: np.ndarray | None = None,
    var_ref_comb_formal: np.ndarray | None = None,
    sigma_floor: float = 0.04,
) -> dict[str, float]:
    """
    Covariance-aware channel resolution inference using two mutually disjoint
    station-group references (t_ref_a, t_ref_b) orthogonal to the target station.

    Identity (cancels global common-mode jitter and requires no zero-covariance assumption):
      r_ca = t_ch - t_ref_a,  r_cb = t_ch - t_ref_b,  r_ab = t_ref_a - t_ref_b
      Var(r_ca) = sigma_c^2 + sigma_A^2 - 2 Cov(c, A)
      Var(r_cb) = sigma_c^2 + sigma_B^2 - 2 Cov(c, B)
      Var(r_ab) = sigma_A^2 + sigma_B^2 - 2 Cov(A, B)
      Cov(r_ca, r_cb) = 0.5 * (Var(r_ca) + Var(r_cb) - Var(r_ab))
                      = sigma_c^2 - Cov(c, A) - Cov(c, B) + Cov(A, B).

    When t_ref_comb and var_ref_comb_formal are also supplied, directly measures the
    effective -2 Cov(t_ch, t_ref_comb) bias omitted by naive variance subtraction:
      cov_ch_ref = 0.5 * (sigma_c_split^2 + var_ref_formal - Var(t_ch - t_ref_comb)).
    """
    m = np.isfinite(t_ch) & np.isfinite(t_ref_a) & np.isfinite(t_ref_b)
    if weights is None:
        w_in = np.ones(len(t_ch), dtype=np.float64)
    else:
        w_in = np.asarray(weights, dtype=np.float64)
        m &= np.isfinite(w_in) & (w_in > 0.0)
    if t_ref_comb is not None:
        m &= np.isfinite(t_ref_comb)
    if var_ref_comb_formal is not None:
        m &= np.isfinite(var_ref_comb_formal) & (var_ref_comb_formal >= 0.0)

    n = int(np.count_nonzero(m))
    if n < 20:
        return {
            "n_events": float(n),
            "sigma_c_split": float("nan"),
            "sigma_a_emp": float("nan"),
            "sigma_b_emp": float("nan"),
            "var_ca": float("nan"),
            "var_cb": float("nan"),
            "var_ab": float("nan"),
            "cov_ch_ref_ns2": float("nan"),
            "sigma_c_naive": float("nan"),
            "mu_ca": float("nan"),
            "mu_cb": float("nan"),
            "mu_ab": float("nan"),
        }

    r_ca = (t_ch[m] - t_ref_a[m]).astype(np.float64)
    r_cb = (t_ch[m] - t_ref_b[m]).astype(np.float64)
    r_ab = (t_ref_a[m] - t_ref_b[m]).astype(np.float64)
    w = w_in[m]

    # Joint robust outlier rejection (4-sigma MAD box) so heavy non-Gaussian tails
    # do not distort the three-cornered-hat core variance/covariance matrix.
    def _mad_sig(x: np.ndarray) -> tuple[float, float]:
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        return med, max(0.05, 1.4826 * mad)

    m_ca, s_ca = _mad_sig(r_ca)
    m_cb, s_cb = _mad_sig(r_cb)
    m_ab, s_ab = _mad_sig(r_ab)
    core = (
        (np.abs(r_ca - m_ca) <= 4.0 * s_ca)
        & (np.abs(r_cb - m_cb) <= 4.0 * s_cb)
        & (np.abs(r_ab - m_ab) <= 4.0 * s_ab)
    )
    if np.count_nonzero(core) >= 20:
        r_ca = r_ca[core]
        r_cb = r_cb[core]
        r_ab = r_ab[core]
        w = w[core]
        m_idx = np.where(m)[0][core]
    else:
        m_idx = np.where(m)[0]

    wsum = float(np.sum(w))
    mu_ca = float(np.sum(w * r_ca) / wsum)
    mu_cb = float(np.sum(w * r_cb) / wsum)
    mu_ab = float(np.sum(w * r_ab) / wsum)

    dca = r_ca - mu_ca
    dcb = r_cb - mu_cb
    dab = r_ab - mu_ab

    var_ca = float(np.sum(w * dca * dca) / wsum)
    var_cb = float(np.sum(w * dcb * dcb) / wsum)
    var_ab = float(np.sum(w * dab * dab) / wsum)

    # Exact algebraic three-cornered-hat decomposition:
    # var_c = Cov(r_ca, r_cb) = 0.5 * (var_ca + var_cb - var_ab)
    var_c_split = 0.5 * (var_ca + var_cb - var_ab)
    var_a_emp = 0.5 * (var_ca + var_ab - var_cb)
    var_b_emp = 0.5 * (var_cb + var_ab - var_ca)

    sigma_c_split = math.sqrt(max(sigma_floor ** 2, var_c_split))
    sigma_a_emp = math.sqrt(max(sigma_floor ** 2, var_a_emp))
    sigma_b_emp = math.sqrt(max(sigma_floor ** 2, var_b_emp))

    cov_ch_ref = float("nan")
    sigma_c_naive = float("nan")
    if t_ref_comb is not None and var_ref_comb_formal is not None:
        r_comb = (t_ch[m_idx] - t_ref_comb[m_idx]).astype(np.float64)
        mu_comb = float(np.sum(w * r_comb) / wsum)
        var_comb = float(np.sum(w * (r_comb - mu_comb) ** 2) / wsum)
        med_var_ref = float(np.median(var_ref_comb_formal[m_idx]))
        sigma_c_naive = math.sqrt(max(sigma_floor ** 2, var_comb - med_var_ref))
        # Var(t_ch - t_ref) = sigma_c^2 + Var(t_ref) - 2 Cov(t_ch, t_ref)
        cov_ch_ref = 0.5 * (var_c_split + med_var_ref - var_comb)

    return {
        "n_events": float(len(r_ca)),
        "sigma_c_split": sigma_c_split,
        "sigma_a_emp": sigma_a_emp,
        "sigma_b_emp": sigma_b_emp,
        "var_ca": var_ca,
        "var_cb": var_cb,
        "var_ab": var_ab,
        "cov_ch_ref_ns2": cov_ch_ref,
        "sigma_c_naive": sigma_c_naive,
        "mu_ca": mu_ca,
        "mu_cb": mu_cb,
        "mu_ab": mu_ab,
    }


def active_channels_for_period(period: str) -> list[str]:
    base = [
        "VetoNu0", "VetoNu1", "Veto10", "Veto20", "Veto21",
        "Timing01", "Timing23", "Preshower0", "Preshower1",
    ]
    if period not in ("2022", "2023"):
        base.insert(3, "Veto11")
    if period in ("2025", "2026"):
        base.extend(["Preshower2", "Preshower3", "Muon0", "Muon1"])
    return base


def _gauss(x: np.ndarray, amp: float, mu: float, sig: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)


def fit_circular_bcid_peak(
    counts: np.ndarray,
    hist_x_max: float = LHC_CLOCK_PERIOD_NS,
) -> tuple[float | None, float | None, float, str]:
    """Fit peak of a 500-bin [0, T_BCID) ns bcidtime histogram, returning (mu, sigma, R, method)."""
    total = float(np.sum(counts))
    if total < 20.0:
        return None, None, 0.0, "insufficient"

    n_bins = len(counts)
    x_hi = float(hist_x_max) if (hist_x_max is not None and math.isfinite(hist_x_max) and hist_x_max > 0.0) else LHC_CLOCK_PERIOD_NS
    bw = x_hi / n_bins
    centers = (np.arange(n_bins) + 0.5) * bw

    # Circular harmonic initial guess + concentration R using exact LHC clock period
    angles = 2.0 * np.pi * centers / LHC_CLOCK_PERIOD_NS
    c_mean = float(np.sum(counts * np.cos(angles))) / total
    s_mean = float(np.sum(counts * np.sin(angles))) / total
    R_conc = math.hypot(c_mean, s_mean)
    circ_mu = (math.atan2(s_mean, c_mean) * LHC_CLOCK_PERIOD_NS / (2.0 * math.pi)) % LHC_CLOCK_PERIOD_NS

    if total >= 50.0 and R_conc < 0.55:
        return None, None, round(R_conc, 4), "uncorrelated_masked"

    # Local 3-bin wrapped smoothing to reject single-bin statistical spikes
    padded = np.roll(counts, 1) + counts + np.roll(counts, -1)
    peak_idx = int(np.argmax(padded))
    peak_x = float(centers[peak_idx])

    # Wrap centers symmetrically into [-T_BCID/2, +T_BCID/2] around peak_x
    dx = wrap_lhc_clock(centers - peak_x)
    if total < 60.0:
        # Low-stat run: circular weighted mean within +-2.0 ns of mode
        m = np.abs(dx) <= 2.0
        if np.sum(counts[m]) <= 0:
            return circ_mu, 0.5, round(R_conc, 4), "circ_harmonic"
        mu_delta = float(np.sum(counts[m] * dx[m]) / np.sum(counts[m]))
        mu = (peak_x + mu_delta) % LHC_CLOCK_PERIOD_NS
        sig = float(np.sqrt(np.sum(counts[m] * (dx[m] - mu_delta) ** 2) / np.sum(counts[m])))
        return round(mu, 5), round(max(0.05, sig), 4), round(R_conc, 4), "circ_window"

    # Iterative core Gaussian fit within +-2.5 ns -> +-2.0 ns
    m = np.abs(dx) <= 2.5
    mu_cur = float(np.sum(counts[m] * dx[m]) / max(1.0, float(np.sum(counts[m]))))
    sig_cur = 0.45
    for half_w in (2.4, 2.0):
        mw = np.abs(dx - mu_cur) <= half_w
        xw = dx[mw]
        yw = counts[mw]
        if len(xw) < 5 or np.sum(yw) < 30.0:
            break
        err = np.sqrt(np.maximum(yw, 1.0))
        try:
            p0 = [float(np.max(yw)), mu_cur, max(0.15, sig_cur)]
            popt, _ = curve_fit(
                _gauss, xw, yw, p0=p0, sigma=err, absolute_sigma=False,
                bounds=([0.0, mu_cur - half_w, 0.05], [1e12, mu_cur + half_w, 3.0]),
                maxfev=2000,
            )
            mu_cur = float(popt[1])
            sig_cur = float(popt[2])
        except Exception:
            break

    mu_abs = (peak_x + mu_cur) % LHC_CLOCK_PERIOD_NS
    return round(mu_abs, 5), round(sig_cur, 4), round(R_conc, 4), "gauss"


def fit_linear_peak(counts: np.ndarray, x_min: float, x_max: float) -> tuple[float | None, float | None, float, str]:
    """Fit core Gaussian peak on linear 1D histogram, returning (mu, sigma, f_core, method)."""
    total = float(np.sum(counts))
    if total < 20.0:
        return None, None, 0.0, "insufficient"

    n_bins = len(counts)
    bw = (x_max - x_min) / n_bins
    centers = x_min + (np.arange(n_bins) + 0.5) * bw

    # 3-bin moving sum for robust mode
    smooth = np.convolve(counts, [1.0, 1.0, 1.0], mode="same")
    peak_idx = int(np.argmax(smooth))
    peak_x = float(centers[peak_idx])

    m = np.abs(centers - peak_x) <= 3.5
    if np.sum(counts[m]) < 20.0:
        f_core = float(np.sum(counts[np.abs(centers - peak_x) <= 6.0]) / total)
        if total >= 50.0 and f_core < 0.50:
            return None, None, round(f_core, 4), "uncorrelated_masked"
        return round(peak_x, 4), 0.7, round(f_core, 4), "mode"

    mu_cur = float(np.sum(counts[m] * centers[m]) / np.sum(counts[m]))
    sig_cur = 0.7
    f_core = float(np.sum(counts[np.abs(centers - mu_cur) <= 6.0]) / total)
    if total >= 50.0 and f_core < 0.50:
        return None, None, round(f_core, 4), "uncorrelated_masked"

    if total < 50.0:
        var = np.sum(counts[m] * (centers[m] - mu_cur) ** 2) / np.sum(counts[m])
        return round(mu_cur, 4), round(math.sqrt(max(0.01, float(var))), 4), round(f_core, 4), "win_mean"

    for half_w in (3.5, 2.8):
        mw = np.abs(centers - mu_cur) <= half_w
        xw = centers[mw]
        yw = counts[mw]
        if len(xw) < 6 or np.sum(yw) < 25.0:
            break
        err = np.sqrt(np.maximum(yw, 1.0))
        try:
            p0 = [float(np.max(yw)), mu_cur, max(0.25, sig_cur)]
            popt, _ = curve_fit(
                _gauss, xw, yw, p0=p0, sigma=err, absolute_sigma=False,
                bounds=([0.0, mu_cur - half_w, 0.08], [1e12, mu_cur + half_w, 4.0]),
                maxfev=2500,
            )
            mu_cur = float(popt[1])
            sig_cur = float(popt[2])
        except Exception:
            break

    f_core = float(np.sum(counts[np.abs(centers - mu_cur) <= 6.0]) / total)
    if total >= 50.0 and f_core < 0.50:
        return None, None, round(f_core, 4), "uncorrelated_masked"
    return round(mu_cur, 5), round(sig_cur, 4), round(f_core, 4), "gauss"


# ─────────────────────────────────────────────────────────────────────────────
# Pass 1 Reader / Merger / Fitter
# ─────────────────────────────────────────────────────────────────────────────

def _open_uproot_retry(path: str, retries: int = 3):
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return uproot.open(path)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    raise last_err if last_err is not None else RuntimeError(f"Failed to open {path}")


def _read_pass1_file(path: str) -> dict[str, Any]:
    with _open_uproot_retry(path) as tf:
        sum_arr = tf["pass1_summary"].arrays(library="np")
        runs_summary: dict[int, dict[str, Any]] = {}
        hists: dict[int, dict[str, np.ndarray]] = {}
        hists_xmax: dict[int, dict[str, float]] = {}

        n_runs = len(sum_arr["run"])
        for idx in range(n_runs):
            r = int(sum_arr["run"][idx])
            rs = {
                "run": r,
                "period": str(sum_arr["period"][idx]),
                "n_total": int(sum_arr["n_total"][idx]),
                "n_grl_fail": int(sum_arr["n_grl_fail"][idx]),
                "n_non_colliding": int(sum_arr["n_non_colliding"][idx]),
                "n_blinded": int(sum_arr["n_blinded"][idx]),
                "n_single_muon": int(sum_arr["n_single_muon"][idx]),
                "has_veto11": bool(sum_arr["has_veto11"][idx]),
                "has_preshower23": bool(sum_arr["has_preshower23"][idx]),
                "has_muon": bool(sum_arr["has_muon"][idx]),
                "n_v20_ref_events": int(sum_arr["n_v20_ref_events"][idx]),
                "n_v10_ref_events": int(sum_arr["n_v10_ref_events"][idx]),
                "ch_n_good": sum_arr["ch_n_good"][idx].astype(np.int64),
                "ch_n_st512": sum_arr["ch_n_st512"][idx].astype(np.int64),
                "ch_n_st16": sum_arr["ch_n_st16"][idx].astype(np.int64),
                "ch_n_st4": sum_arr["ch_n_st4"][idx].astype(np.int64),
                "ch_n_bcid_r50": sum_arr["ch_n_bcid_r50"][idx].astype(np.int64),
                "ch_n_bcid_all": sum_arr["ch_n_bcid_all"][idx].astype(np.int64),
                "ch_n_dtrig_v20": sum_arr["ch_n_dtrig_v20"][idx].astype(np.int64),
                "ch_n_dtrig_v10": sum_arr["ch_n_dtrig_v10"][idx].astype(np.int64),
            }
            runs_summary[r] = rs

            rdir_name = f"run_{r}"
            rh: dict[str, np.ndarray] = {}
            rh_xmax: dict[str, float] = {}
            if rdir_name in tf:
                rdir = tf[rdir_name]
                for hkey in rdir.keys(cycle=False):
                    hobj = rdir[hkey]
                    rh[hkey] = hobj.values(flow=False).astype(np.float64)
                    if hkey.startswith("h_bcid_"):
                        try:
                            rh_xmax[hkey] = float(hobj.axis().edges()[-1])
                        except Exception:
                            rh_xmax[hkey] = LHC_CLOCK_PERIOD_NS
            hists[r] = rh
            hists_xmax[r] = rh_xmax

        return {"runs": runs_summary, "hists": hists, "hists_xmax": hists_xmax}


def _fit_pass1_single_run(
    item: tuple[int, dict[str, Any], dict[str, np.ndarray]] | tuple[int, dict[str, Any], dict[str, np.ndarray], dict[str, float]],
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    if len(item) == 4:
        run, rsum, rh, rh_xmax = item
    else:
        run, rsum, rh = item
        rh_xmax = {}
    period = period_for_run(run)
    active = set(active_channels_for_period(period))
    ch_results: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []

    # Bridge offset Veto10 - Veto20 for v10 fallback
    v10_vs_v20_mu = None
    if "h_dtrig_v20_Veto10" in rh:
        mu10, _, _, _ = fit_linear_peak(rh["h_dtrig_v20_Veto10"], -250.0, 250.0)
        v10_vs_v20_mu = mu10

    for c_idx, cname in enumerate(CHANNELS):
        if cname not in active:
            continue

        # 1) BCID reference (prefer r<50, fallback all)
        bcid_key = f"h_bcid_r50_{cname}"
        bcid_arr = rh.get(bcid_key)
        bcid_src = "r50"
        mu_b, sig_b, r_conc, meth_b = (
            fit_circular_bcid_peak(bcid_arr, hist_x_max=rh_xmax.get(bcid_key, LHC_CLOCK_PERIOD_NS))
            if bcid_arr is not None else (None, None, 0.0, "missing")
        )
        if mu_b is None and meth_b != "uncorrelated_masked":
            bcid_all_key = f"h_bcid_all_{cname}"
            bcid_all = rh.get(bcid_all_key)
            if bcid_all is not None:
                mu_b, sig_b, r_conc, meth_b = fit_circular_bcid_peak(
                    bcid_all, hist_x_max=rh_xmax.get(bcid_all_key, LHC_CLOCK_PERIOD_NS)
                )
                bcid_src = "all"

        # 2) Trigger reference relative to Veto20 (fallback Veto10 bridge)
        if cname == "Veto20":
            mu_t, sig_t, f_core, meth_t, trig_src = 0.0, 0.0, 1.0, "ref_zero", "Veto20"
        else:
            dtrig_v20 = rh.get(f"h_dtrig_v20_{cname}")
            mu_t, sig_t, f_core, meth_t = fit_linear_peak(dtrig_v20, -250.0, 250.0) if dtrig_v20 is not None else (None, None, 0.0, "missing")
            trig_src = "vs_V20"
            if mu_t is None and meth_t != "uncorrelated_masked" and v10_vs_v20_mu is not None:
                dtrig_v10 = rh.get(f"h_dtrig_v10_{cname}")
                mu1, sig1, fc1, meth1 = fit_linear_peak(dtrig_v10, -250.0, 250.0) if dtrig_v10 is not None else (None, None, 0.0, "missing")
                if mu1 is not None:
                    mu_t = round(mu1 + v10_vs_v20_mu, 5)
                    sig_t = sig1
                    f_core = fc1
                    meth_t = f"v10_bridge_{meth1}"
                    trig_src = "vs_V10"

        # Joint coherence gate: if either bcid or dtrig failed coherence, mask both cleanly
        if meth_b == "uncorrelated_masked" or meth_t == "uncorrelated_masked":
            mu_b = None
            mu_t = None
            meth_b = "uncorrelated_masked"
            meth_t = "uncorrelated_masked"

        # 3) Status & 512 alignment shift audit vs Digitizer-1 VetoNu0
        n_st512 = int(rsum["ch_n_st512"][c_idx])
        n_good = int(rsum["ch_n_good"][c_idx])
        dtrig_shift_512 = None
        dloc_shift_512 = None
        if n_st512 >= 30 and f"h_dtrig_dig1_st512_{cname}" in rh and f"h_dtrig_dig1_st0_{cname}" in rh:
            m512, _, _, _ = fit_linear_peak(rh[f"h_dtrig_dig1_st512_{cname}"], -250.0, 250.0)
            m0, _, _, _ = fit_linear_peak(rh[f"h_dtrig_dig1_st0_{cname}"], -250.0, 250.0)
            if m512 is not None and m0 is not None:
                dtrig_shift_512 = round(m512 - m0, 4)
            l512, _, _, _ = fit_linear_peak(rh.get(f"h_dloc_dig1_st512_{cname}", np.zeros(1)), -250.0, 250.0)
            l0, _, _, _ = fit_linear_peak(rh.get(f"h_dloc_dig1_st0_{cname}", np.zeros(1)), -250.0, 250.0)
            if l512 is not None and l0 is not None:
                dloc_shift_512 = round(l512 - l0, 4)

        ch_results[cname] = {
            "t_ref_bcid": mu_b,
            "sigma_bcid": sig_b,
            "bcid_R": r_conc,
            "t_trig_rel_ref": mu_t,
            "sigma_dtrig": sig_t,
            "dtrig_f_core": f_core,
            "bcid_method": f"{bcid_src}:{meth_b}",
            "trig_method": f"{trig_src}:{meth_t}",
            "n_bcid_r50": int(rsum["ch_n_bcid_r50"][c_idx]),
            "n_dtrig_v20": int(rsum["ch_n_dtrig_v20"][c_idx]),
            "n_st512": n_st512,
            "dtrig_shift_512_ns": dtrig_shift_512,
            "dloc_shift_512_ns": dloc_shift_512,
        }
        tsv_rows.append({
            "run": run,
            "period": period,
            "channel": cname,
            "n_total": rsum["n_total"],
            "n_blinded": rsum["n_blinded"],
            "n_single_muon": rsum["n_single_muon"],
            "n_good": n_good,
            "n_bcid_r50": int(rsum["ch_n_bcid_r50"][c_idx]),
            "n_dtrig_v20": int(rsum["ch_n_dtrig_v20"][c_idx]),
            "n_st512": n_st512,
            "n_st16": int(rsum["ch_n_st16"][c_idx]),
            "n_st4": int(rsum["ch_n_st4"][c_idx]),
            "t_ref_bcid_ns": "" if mu_b is None else f"{mu_b:.5f}",
            "sigma_bcid_ns": "" if sig_b is None else f"{sig_b:.4f}",
            "bcid_R": f"{r_conc:.4f}",
            "t_trig_rel_ref_ns": "" if mu_t is None else f"{mu_t:.5f}",
            "sigma_dtrig_ns": "" if sig_t is None else f"{sig_t:.4f}",
            "dtrig_f_core": f"{f_core:.4f}",
            "dtrig_shift_512_ns": "" if dtrig_shift_512 is None else f"{dtrig_shift_512:.4f}",
            "dloc_shift_512_ns": "" if dloc_shift_512 is None else f"{dloc_shift_512:.4f}",
            "bcid_method": f"{bcid_src}:{meth_b}",
            "trig_method": f"{trig_src}:{meth_t}",
        })

    return run, {
        "period": period,
        "n_total": rsum["n_total"],
        "n_grl_fail": rsum["n_grl_fail"],
        "n_non_colliding": rsum["n_non_colliding"],
        "n_blinded": rsum["n_blinded"],
        "n_single_muon": rsum["n_single_muon"],
        "channels": ch_results,
    }, tsv_rows


def cmd_fit_pass1(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    with open(args.manifest) as f:
        manifest = json.load(f)
    expected_runs = {int(r) for r in manifest["runs"].keys()}

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.root")))
    if not files:
        raise RuntimeError(f"No ROOT files found in {args.input_dir}")
    print(f"[fit-pass1] Reading {len(files)} shard files using {args.workers} workers...")

    merged_runs: dict[int, dict[str, Any]] = {}
    merged_hists: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    merged_hists_xmax: dict[int, dict[str, float]] = defaultdict(dict)

    sum_keys = [
        "n_total", "n_grl_fail", "n_non_colliding", "n_blinded", "n_single_muon",
        "n_v20_ref_events", "n_v10_ref_events",
        "ch_n_good", "ch_n_st512", "ch_n_st16", "ch_n_st4",
        "ch_n_bcid_r50", "ch_n_bcid_all", "ch_n_dtrig_v20", "ch_n_dtrig_v10",
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_read_pass1_file, files, chunksize=4):
            for r, rs in res["runs"].items():
                if r not in merged_runs:
                    merged_runs[r] = rs
                else:
                    cur = merged_runs[r]
                    for k in sum_keys:
                        cur[k] = cur[k] + rs[k]
                    cur["has_veto11"] = cur["has_veto11"] or rs["has_veto11"]
                    cur["has_preshower23"] = cur["has_preshower23"] or rs["has_preshower23"]
                    cur["has_muon"] = cur["has_muon"] or rs["has_muon"]
            for r, rh in res["hists"].items():
                dst = merged_hists[r]
                for hname, arr in rh.items():
                    if hname not in dst:
                        dst[hname] = arr
                    else:
                        dst[hname] = dst[hname] + arr
            for r, rhx in res.get("hists_xmax", {}).items():
                merged_hists_xmax[r].update(rhx)

    present_runs = set(merged_runs.keys())
    missing_runs = sorted(expected_runs - present_runs)
    print(f"[fit-pass1] Merged {len(present_runs)} runs (expected {len(expected_runs)}, missing={len(missing_runs)}).")
    if missing_runs:
        print(f"[fit-pass1] WARNING: missing runs sample: {missing_runs[:20]}")

    total_events = sum(d["n_total"] for d in merged_runs.values())
    total_blinded = sum(d["n_blinded"] for d in merged_runs.values())
    total_single_mu = sum(d["n_single_muon"] for d in merged_runs.values())
    print(f"[fit-pass1] Totals: n_total={total_events:,} n_blinded={total_blinded:,} n_single_muon={total_single_mu:,}")

    fit_items = [
        (r, merged_runs[r], merged_hists[r], merged_hists_xmax.get(r, {}))
        for r in sorted(merged_runs.keys())
    ]
    runs_out: dict[str, Any] = {}
    all_tsv_rows: list[dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r, rout, tsv in ex.map(_fit_pass1_single_run, fit_items, chunksize=8):
            runs_out[str(r)] = rout
            all_tsv_rows.extend(tsv)

    # Fill any rare low-stat active channel nulls via same-(period, reco_tag) median fallback
    by_pt_bcid: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    by_pt_trig: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r_str, rout in runs_out.items():
        tag = manifest["runs"].get(r_str, {}).get("reco_tag", rout["period"])
        per = rout["period"]
        for cname, cobj in rout["channels"].items():
            if cobj["t_ref_bcid"] is not None:
                by_pt_bcid[(per, tag, cname)].append(float(cobj["t_ref_bcid"]))
            if cobj["t_trig_rel_ref"] is not None:
                by_pt_trig[(per, tag, cname)].append(float(cobj["t_trig_rel_ref"]))

    n_fallbacks = 0
    n_masked = 0
    for r_str, rout in runs_out.items():
        tag = manifest["runs"].get(r_str, {}).get("reco_tag", rout["period"])
        per = rout["period"]
        for cname, cobj in rout["channels"].items():
            if "uncorrelated_masked" in cobj.get("bcid_method", "") or "uncorrelated_masked" in cobj.get("trig_method", ""):
                n_masked += 1
                continue
            if cobj["t_ref_bcid"] is None and by_pt_bcid[(per, tag, cname)]:
                vals = np.array(by_pt_bcid[(per, tag, cname)])
                ang = 2.0 * np.pi * vals / LHC_CLOCK_PERIOD_NS
                cobj["t_ref_bcid"] = round((math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))) * LHC_CLOCK_PERIOD_NS / (2.0 * math.pi)) % LHC_CLOCK_PERIOD_NS, 5)
                cobj["bcid_method"] = "period_fallback"
                n_fallbacks += 1
            if cobj["t_trig_rel_ref"] is None and by_pt_trig[(per, tag, cname)]:
                cobj["t_trig_rel_ref"] = round(float(np.median(by_pt_trig[(per, tag, cname)])), 5)
                cobj["trig_method"] = "period_fallback"
                n_fallbacks += 1

    compact_runs: dict[str, Any] = {}
    for r_str, rout in runs_out.items():
        ch_min: dict[str, Any] = {}
        for cname, cobj in rout["channels"].items():
            entry: dict[str, Any] = {}
            if cobj["t_ref_bcid"] is not None:
                entry["t_ref_bcid"] = round(float(cobj["t_ref_bcid"]), 4)
            if cobj["t_trig_rel_ref"] is not None:
                entry["t_trig_rel_ref"] = round(float(cobj["t_trig_rel_ref"]), 4)
            if entry:
                ch_min[cname] = entry
        compact_runs[r_str] = {"period": rout["period"], "channels": ch_min}

    excluded_runs_out: dict[str, Any] = {}
    for mr in missing_runs:
        m_info = manifest["runs"].get(str(mr), {})
        excluded_runs_out[str(mr)] = {
            "period": m_info.get("period", period_for_run(mr)),
            "reco_tag": m_info.get("reco_tag", ""),
            "lumi_pb_inverse": float(m_info.get("lumi_pb_inverse", 0.0)),
            "nt_entries": int(m_info.get("nt_entries_verified", 0)),
            "reason": m_info.get("timing_exclusion_reason", "missing_or_zero_entries_in_pass1"),
        }

    out_payload = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_runs": len(compact_runs),
        "n_excluded_runs": len(excluded_runs_out),
        "n_manifest_runs_accounted": len(compact_runs) + len(excluded_runs_out),
        "n_total_entries": int(total_events),
        "n_blinded_entries": int(total_blinded),
        "n_single_muon_entries": int(total_single_mu),
        "n_period_fallbacks": n_fallbacks,
        "n_uncorrelated_masked": n_masked,
        "trigger_reference_channel": "Veto20",
        "excluded_runs": excluded_runs_out,
        "runs": compact_runs,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_payload, f, separators=(",", ":"), allow_nan=False)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[fit-pass1] Wrote {out_path} ({size_kb:.1f} KB, n_period_fallbacks={n_fallbacks})")

    if args.summary_tsv and all_tsv_rows:
        tsv_path = Path(args.summary_tsv)
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tsv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_tsv_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(all_tsv_rows)
        print(f"[fit-pass1] Wrote {tsv_path} ({len(all_tsv_rows)} rows) in {time.perf_counter() - t0:.2f}s")


# ─────────────────────────────────────────────────────────────────────────────
# Pass 2 Reader / Iterative Weighted LOO Fitter
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Native C++17/OpenMP Core Gaussian Fitter & CSR Plane Index (ctypes + fallback)
# ─────────────────────────────────────────────────────────────────────────────

_NATIVE_FIT_LIB: ctypes.CDLL | None = None
_NATIVE_FIT_LIB_PATH: str | None = None
_NATIVE_FIT_INIT_DONE: bool = False

_CALIB_CORE_BRANCHES: tuple[str, ...] = (
    "run",
    "eventID",
    "is_cat0",
    "is_cat1",
    "w0",
    "w1",
    "valid_mask",
    "above_mip_mask",
    "dig2_mask",
    "t2",
    "q_raw",
    "trk_x",
    "trk_y",
    "Timing0_bcidtime",
    "Timing1_bcidtime",
    "Timing2_bcidtime",
    "Timing3_bcidtime",
    "Timing0_status",
    "Timing1_status",
    "Timing2_status",
    "Timing3_status",
    "x_at_Timing",
)


def _configure_native_fit_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)

    lib.timing_calib_fit_openmp_max_threads.argtypes = []
    lib.timing_calib_fit_openmp_max_threads.restype = ctypes.c_int

    lib.timing_weighted_core_gauss_single.argtypes = [
        c_dp, c_dp, ctypes.c_int64, c_dp, c_dp, c_dp,
    ]
    lib.timing_weighted_core_gauss_single.restype = None

    lib.timing_build_plane_csr.argtypes = [
        c_i32p, c_i32p, ctypes.c_int64, ctypes.c_int32, c_i32p, c_i64p,
    ]
    lib.timing_build_plane_csr.restype = None

    lib.timing_weighted_core_gauss_csr_batch.argtypes = [
        c_dp, c_dp, c_u8p, c_i32p, c_i64p,
        ctypes.c_int32, ctypes.c_int32,
        c_dp, c_dp,
        c_dp, c_dp, c_dp, c_i64p, c_dp, c_dp,
    ]
    lib.timing_weighted_core_gauss_csr_batch.restype = None
    return lib


def load_native_calib_fit_lib(lib_path: str | None = None, reload: bool = False) -> ctypes.CDLL | None:
    """Auto-load libtiming_calib_fit.so via ctypes with clean fallback to Python."""
    global _NATIVE_FIT_LIB, _NATIVE_FIT_LIB_PATH, _NATIVE_FIT_INIT_DONE
    if _NATIVE_FIT_INIT_DONE and not reload and lib_path is None:
        return _NATIVE_FIT_LIB

    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    else:
        env_p = os.environ.get("TIMING_CALIB_FIT_LIB", "").strip()
        if env_p:
            candidates.append(Path(env_p))
        script_dir = Path(__file__).resolve().parent
        fw_dir = script_dir.parent
        repo_dir = fw_dir.parent
        cwd = Path.cwd()
        for p in (
            script_dir / "libtiming_calib_fit.so",
            fw_dir / "libtiming_calib_fit.so",
            repo_dir / "build" / "libtiming_calib_fit.so",
            repo_dir / "build_timing" / "libtiming_calib_fit.so",
            cwd / "libtiming_calib_fit.so",
            cwd / "build" / "libtiming_calib_fit.so",
            cwd / "extra_inputs" / "libtiming_calib_fit.so",
        ):
            candidates.append(p)

    loaded: ctypes.CDLL | None = None
    loaded_path: str | None = None
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            loaded = _configure_native_fit_lib(ctypes.CDLL(str(cand)))
            loaded_path = str(cand)
            break
        except (OSError, AttributeError):
            continue

    _NATIVE_FIT_LIB = loaded
    _NATIVE_FIT_LIB_PATH = loaded_path
    _NATIVE_FIT_INIT_DONE = True
    return _NATIVE_FIT_LIB


def get_native_calib_fit_info() -> dict[str, Any]:
    lib = load_native_calib_fit_lib()
    return {
        "loaded": lib is not None,
        "path": _NATIVE_FIT_LIB_PATH,
        "omp_max_threads": int(lib.timing_calib_fit_openmp_max_threads()) if lib is not None else 1,
    }


def _worker_init_single_thread() -> None:
    """Prevent OpenMP/BLAS thread oversubscription inside shard-reader worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _read_pass2_file(path: str, branches: list[str] | None = None) -> dict[str, Any]:
    with _open_uproot_retry(path) as tf:
        p2s = tf["pass2_summary"].arrays(library="np")
        runs_summary: dict[int, dict[str, Any]] = {}
        hists_r_unwrap: dict[int, dict[str, np.ndarray]] = {}

        for idx in range(len(p2s["run"])):
            r = int(p2s["run"][idx])
            runs_summary[r] = {
                "run": r,
                "period": str(p2s["period"][idx]),
                "n_total": int(p2s["n_total"][idx]),
                "n_grl_fail": int(p2s["n_grl_fail"][idx]),
                "n_non_colliding": int(p2s["n_non_colliding"][idx]),
                "n_blinded": int(p2s["n_blinded"][idx]),
                "n_clean_1trk": int(p2s["n_clean_1trk"][idx]),
                "n_clean_2trk": int(p2s["n_clean_2trk"][idx]),
                "n_clean_3trk": int(p2s["n_clean_3trk"][idx]),
                "ch_n_unwrap_pass": p2s["ch_n_unwrap_pass"][idx].astype(np.int64),
                "ch_n_unwrap_fail": p2s["ch_n_unwrap_fail"][idx].astype(np.int64),
                "anchor_counts": p2s["anchor_counts"][idx].astype(np.int64),
            }
            rdir_name = f"run_{r}"
            rh: dict[str, np.ndarray] = {}
            if rdir_name in tf:
                rdir = tf[rdir_name]
                for hkey in rdir.keys(cycle=False):
                    rh[hkey] = rdir[hkey].values(flow=False).astype(np.int64)
            hists_r_unwrap[r] = rh

        ce = tf["calib_events"]
        if ce.num_entries > 0:
            if branches is not None:
                avail = set(ce.keys())
                expr = [b for b in branches if b in avail]
                rec_arrays = ce.arrays(expressions=expr, library="np")
            else:
                rec_arrays = ce.arrays(library="np")
        else:
            rec_arrays = {}
        return {"runs": runs_summary, "hists": hists_r_unwrap, "events": rec_arrays, "n_events": ce.num_entries}


def _read_pass2_file_task(task: tuple[str, list[str] | None]) -> dict[str, Any]:
    return _read_pass2_file(task[0], task[1])


def _weighted_core_gauss_python(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """
    Reference pure-Python/SciPy weighted truncated Gaussian core estimate (mean, std, effective count).
    Uses weighted median/IQR initialization + 2 passes of +-3.0/+-2.5 sigma clipping + 34-bin curve_fit.
    """
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    if np.count_nonzero(m) < 5:
        return 0.0, 0.35, 0.0
    v = vals[m].astype(np.float64)
    w = weights[m].astype(np.float64)

    order = np.argsort(v)
    vs = v[order]
    ws = w[order]
    cw = np.cumsum(ws)
    tot = cw[-1]
    if tot <= 0:
        return 0.0, 0.35, 0.0

    # Weighted quantiles 16%, 50%, 84%
    med = float(np.interp(0.50 * tot, cw, vs))
    q16 = float(np.interp(0.15865 * tot, cw, vs))
    q84 = float(np.interp(0.84135 * tot, cw, vs))
    sig_init = max(0.08, min(2.5, 0.5 * (q84 - q16)))

    mu = med
    sig = sig_init
    # Histogram core Gaussian fit if high stats, else truncated moments + analytical Gaussian variance correction
    for n_sig in (3.0, 2.5):
        keep = np.abs(v - mu) <= n_sig * max(sig, 0.12)
        if np.count_nonzero(keep) < 5:
            break
        vk = v[keep]
        wk = w[keep]
        wsum = float(np.sum(wk))
        mu = float(np.sum(wk * vk) / wsum)
        var = float(np.sum(wk * (vk - mu) ** 2) / wsum)
        # Correct variance truncation for symmetric +-n_sig Gaussian clip:
        # Var(|Z| < k) = 1 - 2*k*phi(k)/(Phi(k)-Phi(-k)) -> 2.5 sigma factor = 0.9163, 3.0 sigma = 0.9733
        trunc_fac = 0.9163 if abs(n_sig - 2.5) < 0.1 else 0.9733
        sig = math.sqrt(max(0.04 ** 2, var / trunc_fac))

    # For large samples (>150 unweighted points), do binned core Gaussian fit to resist asymmetric radiative tails
    if len(v) >= 150:
        lo = mu - 2.6 * sig
        hi = mu + 2.6 * sig
        bins = np.linspace(lo, hi, 35)
        hist, edges = np.histogram(v, bins=bins, weights=w)
        c = 0.5 * (edges[:-1] + edges[1:])
        pos = hist > 0
        if np.count_nonzero(pos) >= 6:
            try:
                popt, _ = curve_fit(
                    _gauss, c[pos], hist[pos],
                    p0=[float(np.max(hist)), mu, sig],
                    bounds=([0.0, lo, 0.04], [1e14, hi, 3.5]),
                    maxfev=1500,
                )
                mu = float(popt[1])
                sig = float(popt[2])
            except Exception:
                pass

    n_eff = float((np.sum(w) ** 2) / max(1e-12, float(np.sum(w ** 2))))
    return mu, sig, n_eff


def _weighted_core_gauss_native(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    lib = load_native_calib_fit_lib()
    if lib is None:
        raise RuntimeError("libtiming_calib_fit.so is not loaded")
    v = np.ascontiguousarray(vals, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    n = int(v.size)
    if n < 5 or w.size != n:
        return 0.0, 0.35, 0.0
    c_dp = ctypes.POINTER(ctypes.c_double)
    out_mu = ctypes.c_double(0.0)
    out_sig = ctypes.c_double(0.35)
    out_neff = ctypes.c_double(0.0)
    lib.timing_weighted_core_gauss_single(
        v.ctypes.data_as(c_dp),
        w.ctypes.data_as(c_dp),
        ctypes.c_int64(n),
        ctypes.byref(out_mu),
        ctypes.byref(out_sig),
        ctypes.byref(out_neff),
    )
    return float(out_mu.value), float(out_sig.value), float(out_neff.value)


def _weighted_core_gauss(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """
    Robust weighted truncated Gaussian core estimate (mean, std, effective count).
    Dispatches to compiled C++17 libtiming_calib_fit.so when available, with exact
    fallback to the reference Python/SciPy implementation.
    """
    lib = load_native_calib_fit_lib()
    if lib is not None:
        return _weighted_core_gauss_native(vals, weights)
    return _weighted_core_gauss_python(vals, weights)


def build_plane_csr_indices(
    plane_cell: np.ndarray,
    plane_valid_150: np.ndarray,
    is_c0_sub: np.ndarray,
    n_cells: int = GRID_N * GRID_N,
    use_native: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Build static 8-plane CSR cell index (csr_order[p], csr_offsets[p]) ONCE per period
    over single-muon fiducial events (is_c0_sub & plane_valid_150[:, p]).
    Preserves exact ascending event-index order within each cell (bit-identical to mergesort).
    """
    lib = load_native_calib_fit_lib() if use_native else None
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)

    csr_orders: list[np.ndarray] = []
    csr_offsets_list: list[np.ndarray] = []
    n_planes = plane_cell.shape[1]

    for p in range(n_planes):
        idx_p = np.flatnonzero(is_c0_sub & plane_valid_150[:, p]).astype(np.int32, copy=False)
        if idx_p.size == 0:
            csr_orders.append(np.empty(0, dtype=np.int32))
            csr_offsets_list.append(np.zeros(n_cells + 1, dtype=np.int64))
            continue

        cells_p = np.ascontiguousarray(plane_cell[idx_p, p], dtype=np.int32)
        ok_c = (cells_p >= 0) & (cells_p < n_cells)
        if not np.all(ok_c):
            idx_p = np.ascontiguousarray(idx_p[ok_c], dtype=np.int32)
            cells_p = np.ascontiguousarray(cells_p[ok_c], dtype=np.int32)
        else:
            idx_p = np.ascontiguousarray(idx_p, dtype=np.int32)

        n_in = int(idx_p.size)
        if n_in == 0:
            csr_orders.append(np.empty(0, dtype=np.int32))
            csr_offsets_list.append(np.zeros(n_cells + 1, dtype=np.int64))
            continue

        if lib is not None:
            order_arr = np.empty(n_in, dtype=np.int32)
            offsets_arr = np.zeros(n_cells + 1, dtype=np.int64)
            lib.timing_build_plane_csr(
                idx_p.ctypes.data_as(c_i32p),
                cells_p.ctypes.data_as(c_i32p),
                ctypes.c_int64(n_in),
                ctypes.c_int32(n_cells),
                order_arr.ctypes.data_as(c_i32p),
                offsets_arr.ctypes.data_as(c_i64p),
            )
            csr_orders.append(order_arr)
            csr_offsets_list.append(offsets_arr)
        else:
            sort_ord = np.argsort(cells_p, kind="mergesort")
            order_arr = np.ascontiguousarray(idx_p[sort_ord], dtype=np.int32)
            counts = np.bincount(cells_p, minlength=n_cells).astype(np.int64, copy=False)
            offsets_arr = np.zeros(n_cells + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets_arr[1:])
            csr_orders.append(order_arr)
            csr_offsets_list.append(offsets_arr)

    return csr_orders, csr_offsets_list


def _fit_cells_csr_batch(
    vals: np.ndarray,
    weights: np.ndarray,
    sel_mask: np.ndarray | None,
    csr_order: np.ndarray,
    csr_offsets: np.ndarray,
    n_cells: int = GRID_N * GRID_N,
    min_hits: int = 25,
    aux1: np.ndarray | None = None,
    aux2: np.ndarray | None = None,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Batch-fit all n_cells cells using static CSR index (csr_order, csr_offsets).
    Uses C++17 OpenMP timing_weighted_core_gauss_csr_batch when available, falling
    back cleanly to Python _weighted_core_gauss_python over the CSR slices.
    """
    v_c = np.ascontiguousarray(vals, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    ord_c = np.ascontiguousarray(csr_order, dtype=np.int32)
    off_c = np.ascontiguousarray(csr_offsets, dtype=np.int64)
    sel_c = None if sel_mask is None else np.ascontiguousarray(sel_mask, dtype=np.uint8)
    a1_c = None if aux1 is None else np.ascontiguousarray(aux1, dtype=np.float64)
    a2_c = None if aux2 is None else np.ascontiguousarray(aux2, dtype=np.float64)

    out_mu = np.zeros(n_cells, dtype=np.float64)
    out_sig = np.full(n_cells, 0.35, dtype=np.float64)
    out_neff = np.zeros(n_cells, dtype=np.float64)
    out_cnt = np.zeros(n_cells, dtype=np.int64)
    out_m1 = np.full(n_cells, np.nan, dtype=np.float64) if a1_c is not None else None
    out_m2 = np.full(n_cells, np.nan, dtype=np.float64) if a2_c is not None else None

    lib = load_native_calib_fit_lib() if use_native else None
    if lib is not None:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        null_dp = c_dp()
        null_u8p = c_u8p()

        lib.timing_weighted_core_gauss_csr_batch(
            v_c.ctypes.data_as(c_dp),
            w_c.ctypes.data_as(c_dp),
            null_u8p if sel_c is None else sel_c.ctypes.data_as(c_u8p),
            ord_c.ctypes.data_as(c_i32p),
            off_c.ctypes.data_as(c_i64p),
            ctypes.c_int32(n_cells),
            ctypes.c_int32(min_hits),
            null_dp if a1_c is None else a1_c.ctypes.data_as(c_dp),
            null_dp if a2_c is None else a2_c.ctypes.data_as(c_dp),
            out_mu.ctypes.data_as(c_dp),
            out_sig.ctypes.data_as(c_dp),
            out_neff.ctypes.data_as(c_dp),
            out_cnt.ctypes.data_as(c_i64p),
            null_dp if out_m1 is None else out_m1.ctypes.data_as(c_dp),
            null_dp if out_m2 is None else out_m2.ctypes.data_as(c_dp),
        )
        return out_mu, out_sig, out_neff, out_cnt, out_m1, out_m2

    # Clean pure-Python fallback over the exact same CSR slices
    for uc in range(n_cells):
        p0 = int(off_c[uc])
        p1 = int(off_c[uc + 1])
        if p1 <= p0:
            continue
        ev_ids = ord_c[p0:p1]
        if sel_c is not None:
            ev_ids = ev_ids[sel_c[ev_ids] != 0]
        uc_cnt = int(ev_ids.size)
        out_cnt[uc] = uc_cnt
        if uc_cnt < min_hits:
            continue
        mu_c, sig_c, neff_c = _weighted_core_gauss_python(v_c[ev_ids], w_c[ev_ids])
        out_mu[uc] = mu_c
        out_sig[uc] = sig_c
        out_neff[uc] = neff_c
        if out_m1 is not None and a1_c is not None:
            out_m1[uc] = float(np.median(a1_c[ev_ids]))
        if out_m2 is not None and a2_c is not None:
            out_m2[uc] = float(np.median(a2_c[ev_ids]))

    return out_mu, out_sig, out_neff, out_cnt, out_m1, out_m2


def _interp_grid_missing(
    t_bar: np.ndarray,
    sigma_2d: np.ndarray,
    counts: np.ndarray,
    min_hits: int = 25,
    use_linear_trend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fill sparse outer/corner cells (< min_hits) via smooth 2D linear-trend +
    inverse-distance neighbor residual interpolation (for t_bar) and pure
    positive inverse-distance weighting (for sigma_2d).
    """
    tb = t_bar.reshape(GRID_N, GRID_N).copy()
    sg = sigma_2d.reshape(GRID_N, GRID_N).copy()
    cnt = counts.reshape(GRID_N, GRID_N)
    valid = cnt >= min_hits
    if not np.any(valid):
        return tb.ravel(), sg.ravel()

    v_ix, v_iy = np.where(valid)
    v_tb = tb[v_ix, v_iy]
    v_sg = sg[v_ix, v_iy]
    v_w = np.sqrt(np.maximum(cnt[v_ix, v_iy].astype(np.float64), 1.0))

    # Fit smooth 2D planar trend p(ix, iy) = a + bx*ix + by*iy on populated cells
    # so sparse outer/edge cells preserve true physical slopes instead of pulling
    # toward the interior mean.
    trend_grid = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    has_trend = False
    if use_linear_trend and len(v_ix) >= 4:
        X = np.column_stack([np.ones(len(v_ix), dtype=np.float64), v_ix.astype(np.float64), v_iy.astype(np.float64)])
        XtW = X.T * v_w[None, :]
        A = XtW @ X
        b = XtW @ v_tb
        if abs(float(np.linalg.det(A))) > 1e-6:
            try:
                coef = np.linalg.solve(A, b)
                if np.all(np.isfinite(coef)):
                    gx, gy = np.mgrid[0:GRID_N, 0:GRID_N]
                    trend_grid = coef[0] + coef[1] * gx + coef[2] * gy
                    has_trend = True
            except np.linalg.LinAlgError:
                has_trend = False

    v_res = v_tb - trend_grid[v_ix, v_iy] if has_trend else v_tb

    for ix in range(GRID_N):
        for iy in range(GRID_N):
            if valid[ix, iy]:
                continue
            d2 = (ix - v_ix) ** 2 + (iy - v_iy) ** 2
            inv_d = 1.0 / np.maximum(d2, 0.5) ** 1.5
            w_sum = float(np.sum(inv_d))
            res_interp = float(np.sum(inv_d * v_res) / w_sum)
            tb[ix, iy] = float(trend_grid[ix, iy] + res_interp) if has_trend else res_interp
            sg[ix, iy] = float(np.sum(inv_d * v_sg) / w_sum)

    return tb.ravel(), sg.ravel()


def fit_empirical_covariance_model(
    tcal: np.ndarray,
    sig_cal: np.ndarray,
    valid_mask: np.ndarray,
    weights: np.ndarray | None,
    active_channels: list[str],
    dig2_mask: np.ndarray | None = None,
    track_corr_length_m: float = 2.0,
    min_pair_events: int = 100,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Empirically fit WP1's guaranteed-SPD TimingCovarianceModel on single-muon
    inter-channel pair differences d_ab = t_cal_a - t_cal_b (which cancel
    event-level common-mode t_bunch identically!).

    Model (exact match to TimingCalibrator::computeChannelCovariance):
      Var(t_a - t_b) = C_aa + C_bb - 2 C_ab
        = s_a^2 + s_b^2
          - 2 * rho_st * s_a * s_b * I[same_station]
          - 2 * (rho_pl - rho_st) * s_a * s_b * I[same_plate]
          + 2 * sigma_board^2 * (1 - f_same_board)
          + 2 * sigma_extrap^2 * (1 - exp(-|z_a - z_b| / L_z))

    Bounded strictly within the physical SPD box:
      rho_same_station      in [0.0, 0.65]
      rho_same_plate        in [rho_same_station, 0.85]
      sigma_shared_board_ns in [0.0, 0.15]
      sigma_track_extrap_ns in [0.0, 0.10]
    """
    n_ev = tcal.shape[0]
    w_all = np.ones(n_ev, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    active_indices = [CH_TO_IDX[c] for c in active_channels if c in CH_TO_IDX]

    if dig2_mask is not None:
        dm_arr = np.asarray(dig2_mask, dtype=np.int64)
        is_dig2 = ((dm_arr[:, None] & (1 << np.arange(len(CHANNELS))[None, :])) != 0)
    else:
        is_dig2 = np.zeros((n_ev, len(CHANNELS)), dtype=bool)

    pair_records: list[dict[str, float]] = []
    has_same_plate_pair = False
    has_cross_board_pair = False
    Lz = max(0.05, float(track_corr_length_m))

    for i_pos in range(len(active_indices)):
        a = active_indices[i_pos]
        for j_pos in range(i_pos + 1, len(active_indices)):
            b = active_indices[j_pos]
            m = (
                valid_mask[:, a]
                & valid_mask[:, b]
                & np.isfinite(tcal[:, a])
                & np.isfinite(tcal[:, b])
                & np.isfinite(sig_cal[:, a])
                & np.isfinite(sig_cal[:, b])
                & (sig_cal[:, a] > 0.0)
                & (sig_cal[:, b] > 0.0)
                & np.isfinite(w_all)
                & (w_all > 0.0)
            )
            n_pair = int(np.count_nonzero(m))
            if n_pair < min_pair_events:
                continue
            wp = w_all[m]
            dab = tcal[m, a] - tcal[m, b]
            _, sig_ab, n_eff = _weighted_core_gauss(dab, wp)
            if not math.isfinite(sig_ab) or n_eff < 30.0:
                continue
            var_emp = sig_ab * sig_ab
            e_sa2 = float(np.average(sig_cal[m, a] ** 2, weights=wp))
            e_sb2 = float(np.average(sig_cal[m, b] ** 2, weights=wp))
            e_sasb = float(np.average(sig_cal[m, a] * sig_cal[m, b], weights=wp))
            same_st = 1.0 if CHANNEL_STATION_IDX[a] == CHANNEL_STATION_IDX[b] else 0.0
            same_pl = 1.0 if CHANNEL_PLATE_GROUP[a] == CHANNEL_PLATE_GROUP[b] else 0.0
            f_same_board = float(np.average((is_dig2[m, a] == is_dig2[m, b]).astype(np.float64), weights=wp))
            ou_diff = 1.0 - math.exp(-abs(float(CHANNEL_Z_M[a] - CHANNEL_Z_M[b])) / Lz)
            if same_pl > 0.5:
                has_same_plate_pair = True
            if f_same_board < 0.99:
                has_cross_board_pair = True

            se_var = max(1e-4, var_emp * math.sqrt(2.0 / max(n_eff, 20.0)))
            pair_records.append({
                "var_emp": var_emp,
                "wt": 1.0 / (se_var * se_var),
                "base_var": e_sa2 + e_sb2,
                "sasb": e_sasb,
                "same_st": same_st,
                "same_pl": same_pl,
                "diff_board": 1.0 - f_same_board,
                "ou_diff": ou_diff,
            })

    if len(pair_records) < 3:
        return dict(DEFAULT_COVARIANCE_MODEL), {
            "fitted": False,
            "n_pairs_used": len(pair_records),
            "has_same_plate_pair": has_same_plate_pair,
            "has_cross_board_pair": has_cross_board_pair,
            "rms_var_resid_ns2": None,
        }

    var_emp_arr = np.array([p["var_emp"] for p in pair_records], dtype=np.float64)
    wt_arr = np.array([p["wt"] for p in pair_records], dtype=np.float64)
    base_arr = np.array([p["base_var"] for p in pair_records], dtype=np.float64)
    sasb_arr = np.array([p["sasb"] for p in pair_records], dtype=np.float64)
    same_st_arr = np.array([p["same_st"] for p in pair_records], dtype=np.float64)
    same_pl_arr = np.array([p["same_pl"] for p in pair_records], dtype=np.float64)
    diff_bd_arr = np.array([p["diff_board"] for p in pair_records], dtype=np.float64)
    ou_arr = np.array([p["ou_diff"] for p in pair_records], dtype=np.float64)

    # Normalize weights for numerical stability
    wt_norm = wt_arr / max(float(np.mean(wt_arr)), 1e-12)

    def _predict_var(rho_st: float, rho_pl: float, sig_bd: float, sig_ex: float) -> np.ndarray:
        return (
            base_arr
            - 2.0 * rho_st * sasb_arr * same_st_arr
            - 2.0 * (rho_pl - rho_st) * sasb_arr * same_pl_arr
            + 2.0 * (sig_bd ** 2) * diff_bd_arr
            + 2.0 * (sig_ex ** 2) * ou_arr
        )

    # Reparameterize u_pl in [0, 1] -> rho_pl = rho_st + u_pl * (0.85 - rho_st)
    # guaranteeing 0 <= rho_st <= rho_pl <= 0.85 strictly inside the SPD box.
    def _loss(theta: np.ndarray) -> float:
        rho_st = float(theta[0])
        u_pl = float(theta[1])
        sig_bd = float(theta[2])
        sig_ex = float(theta[3])
        rho_pl = rho_st + u_pl * (0.85 - rho_st)
        pred = _predict_var(rho_st, rho_pl, sig_bd, sig_ex)
        diff = pred - var_emp_arr
        return float(np.sum(wt_norm * diff * diff))

    bounds = [(0.0, 0.65), (0.0, 1.0), (0.0, 0.15), (0.0, 0.10)]
    best_res = None
    for init in (
        np.array([0.20, 0.46, 0.04, 0.03], dtype=np.float64),
        np.array([0.05, 0.20, 0.02, 0.01], dtype=np.float64),
        np.array([0.40, 0.60, 0.08, 0.06], dtype=np.float64),
    ):
        res = minimize(_loss, init, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    rho_st = float(np.clip(best_res.x[0], 0.0, 0.65))
    u_pl = float(np.clip(best_res.x[1], 0.0, 1.0))
    rho_pl = float(np.clip(rho_st + u_pl * (0.85 - rho_st), rho_st, 0.85))
    sig_bd = float(np.clip(best_res.x[2], 0.0, 0.15))
    sig_ex = float(np.clip(best_res.x[3], 0.0, 0.10))

    # When a physical correlation class has zero active pairs in this period
    # (e.g. PS2/3 absent in 2022-2024 or single-board period), keep WP1 physical default.
    if not has_same_plate_pair:
        rho_pl = float(np.clip(max(DEFAULT_COVARIANCE_MODEL["rho_same_plate"], rho_st), rho_st, 0.85))
    if not has_cross_board_pair:
        sig_bd = float(DEFAULT_COVARIANCE_MODEL["sigma_shared_board_ns"])

    pred_final = _predict_var(rho_st, rho_pl, sig_bd, sig_ex)
    rms_resid = float(math.sqrt(float(np.mean((pred_final - var_emp_arr) ** 2))))

    cov_out = {
        "rho_same_plate": round(rho_pl, 5),
        "rho_same_station": round(rho_st, 5),
        "sigma_shared_board_ns": round(sig_bd, 5),
        "sigma_track_extrap_ns": round(sig_ex, 5),
        "track_corr_length_m": round(Lz, 4),
        "sigma_global_common_ns": 0.0,
    }
    diag = {
        "fitted": True,
        "n_pairs_used": len(pair_records),
        "has_same_plate_pair": has_same_plate_pair,
        "has_cross_board_pair": has_cross_board_pair,
        "rms_var_resid_ns2": round(rms_resid, 6),
    }
    return cov_out, diag


def _empty_timing_pair_entry(max_abs_resid_ns: float = 3.5) -> dict[str, Any]:
    return {
        "valid": False,
        "dt_ref_ns": 0.0,
        "slope_lr_ns_per_mm": 0.0,
        "max_abs_resid_ns": float(max_abs_resid_ns),
        "enable_single_pmt_rescue": True,
    }


def fit_timing_pair_calib(
    t0: np.ndarray | None,
    t1: np.ndarray | None,
    x_timing: np.ndarray | None,
    y_timing: np.ndarray | None,
    valid_mask: np.ndarray | None,
    pair_name: str,
    circular: bool = True,
    max_abs_resid_ns: float = 3.5,
    min_events: int = 50,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Robust trimmed/Huber linear regression of differential Timing bar time
      dt = wrap_lhc_clock(t1 - t0) [Data] or (t1 - t0) [MC]
    against horizontal hit position x_Timing [mm]:
      E[t1 - t0 | x] = dt_ref_ns + slope_lr_ns_per_mm * x.

    Emits exact WP1 parseTimingPairCalibJson keys; gracefully returns
    {"valid": False, ...} if branches are absent or statistics are insufficient.
    """
    if t0 is None or t1 is None or x_timing is None:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": 0, "iqr_sigma_ns": None, "reason": "missing_branches"}

    t0_a = np.asarray(t0, dtype=np.float64)
    t1_a = np.asarray(t1, dtype=np.float64)
    x_a = np.asarray(x_timing, dtype=np.float64)
    m = np.isfinite(t0_a) & np.isfinite(t1_a) & np.isfinite(x_a) & (np.abs(x_a) < 115.0)
    if valid_mask is not None:
        m &= np.asarray(valid_mask, dtype=bool)
    if y_timing is not None:
        y_a = np.asarray(y_timing, dtype=np.float64)
        m &= np.isfinite(y_a)
        if pair_name == "Timing01":
            m &= (y_a < -5.0) & (y_a > -130.0)
        elif pair_name == "Timing23":
            m &= (y_a > 5.0) & (y_a < 130.0)

    n_sel = int(np.count_nonzero(m))
    if n_sel < min_events:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": n_sel, "iqr_sigma_ns": None, "reason": "insufficient_events"}

    xv = x_a[m]
    if float(np.std(xv)) < 10.0:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": n_sel, "iqr_sigma_ns": None, "reason": "narrow_x_lever_arm"}

    if circular:
        dt_raw = wrap_lhc_clock(t1_a[m] - t0_a[m])
        # Circular unwrap around harmonic center so seam crossings never bias regression
        ang = 2.0 * np.pi * dt_raw / LHC_CLOCK_PERIOD_NS
        dt_center = float(wrap_lhc_clock(math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))) * LHC_CLOCK_PERIOD_NS / (2.0 * math.pi)))
        yv = dt_center + wrap_lhc_clock(dt_raw - dt_center)
    else:
        yv = t1_a[m] - t0_a[m]

    # Initial coarse trim around median to remove extreme pileup/mis-reconstructed outliers
    y_med = float(np.median(yv))
    y_mad = max(0.35, 1.4826 * float(np.median(np.abs(yv - y_med))))
    keep0 = np.abs(yv - y_med) <= max(4.5 * y_mad, 4.0)
    if int(np.count_nonzero(keep0)) < min_events:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": int(np.count_nonzero(keep0)), "iqr_sigma_ns": None, "reason": "trimmed_insufficient"}

    xk = xv[keep0]
    yk = yv[keep0]
    if float(np.std(xk)) < 10.0:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": len(xk), "iqr_sigma_ns": None, "reason": "narrow_x_after_trim"}

    # Initialize with unweighted OLS on trimmed sample, then 10 Huber IRLS passes
    w = np.ones(len(xk), dtype=np.float64)
    dt_ref = float(np.median(yk))
    slope = 0.0
    for it in range(10):
        sw = float(np.sum(w))
        if sw <= 0.0:
            break
        mx = float(np.sum(w * xk) / sw)
        my = float(np.sum(w * yk) / sw)
        dx = xk - mx
        varx = float(np.sum(w * dx * dx))
        if varx <= 1e-6:
            break
        slope = float(np.sum(w * dx * (yk - my)) / varx)
        dt_ref = my - slope * mx
        resid = yk - (dt_ref + slope * xk)
        sig_r = max(0.10, 1.4826 * float(np.median(np.abs(resid - np.median(resid)))))
        delta = 1.345 * sig_r
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        if it >= 4:
            # Hard-trim > 4.0 sigma outliers in late iterations
            w = np.where(abs_r <= 4.0 * sig_r, w, 0.0)

    if not (math.isfinite(dt_ref) and math.isfinite(slope)) or abs(slope) > 0.1:
        return _empty_timing_pair_entry(max_abs_resid_ns), {"n_used": len(xk), "iqr_sigma_ns": None, "reason": "unphysical_fit"}

    if circular:
        dt_ref = float(wrap_lhc_clock(dt_ref))
        r_lr = wrap_lhc_clock((t1_a[m] - t0_a[m]) - dt_ref - slope * xv)
    else:
        r_lr = (t1_a[m] - t0_a[m]) - dt_ref - slope * xv

    q25, q75 = np.percentile(r_lr[np.isfinite(r_lr)], [25.0, 75.0])
    iqr_sig = float((q75 - q25) / 1.3489795)

    entry = {
        "valid": True,
        "dt_ref_ns": round(float(dt_ref), 5),
        "slope_lr_ns_per_mm": round(float(slope), 6),
        "max_abs_resid_ns": float(max_abs_resid_ns),
        "enable_single_pmt_rescue": True,
    }
    diag = {
        "n_used": int(len(xk)),
        "iqr_sigma_ns": round(iqr_sig, 5),
        "pass_rate_pct": round(100.0 * float(np.mean(np.abs(r_lr) <= max_abs_resid_ns)), 3),
        "reason": "ok",
    }
    return entry, diag


def evaluate_spatial_flatness(
    tcal: np.ndarray,
    trk_y: np.ndarray,
    valid_mask: np.ndarray,
    weights: np.ndarray | None,
    active_channels: list[str],
    y_range: tuple[float, float] = (-125.0, 125.0),
    n_bins: int = 10,
    min_bin_events: int = 15,
) -> dict[str, dict[str, float]]:
    """
    Evaluate per-channel vertical (y) spatial flatness across y_range [-125, +125] mm
    on exact 25 mm grid-aligned bins (n_bins=10, zero grid-aliasing sawtooth against
    GRID_STEP_MM=25 mm): weighted linear y-slope [ns/mm], slope error,
    peak-to-valley [ns], and max |bin_mu| [ns].
    Respects single-bar geometry for Timing01 (y < 0) and Timing23 (y > 0).
    """
    n_ev = tcal.shape[0]
    w_all = np.ones(n_ev, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}

    for cname in active_channels:
        if cname not in CH_TO_IDX:
            continue
        c_idx = CH_TO_IDX[cname]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        if cname == "Timing01":
            lo_y, hi_y = (max(y_range[0], -125.0), min(y_range[1], 0.0))
            nb_use = max(3, n_bins // 2)
        elif cname == "Timing23":
            lo_y, hi_y = (max(y_range[0], 0.0), min(y_range[1], 125.0))
            nb_use = max(3, n_bins // 2)
        else:
            lo_y, hi_y = y_range
            nb_use = n_bins

        yv = trk_y[:, p_idx]
        tv = tcal[:, c_idx]
        m = (
            valid_mask[:, c_idx]
            & np.isfinite(tv)
            & np.isfinite(yv)
            & (yv >= lo_y)
            & (yv <= hi_y)
            & np.isfinite(w_all)
            & (w_all > 0.0)
        )
        n_ch = int(np.count_nonzero(m))
        if n_ch < max(30, 2 * min_bin_events):
            continue

        edges = np.linspace(lo_y, hi_y, nb_use + 1)
        by_c, bm_c, be_c = [], [], []
        y_sel = yv[m]
        t_sel = tv[m]
        w_sel = w_all[m]
        for bi in range(nb_use):
            inb = (y_sel >= edges[bi]) & (y_sel < edges[bi + 1] if bi + 1 < nb_use else y_sel <= edges[bi + 1])
            if int(np.count_nonzero(inb)) < min_bin_events:
                continue
            mu_b, sig_b, n_eff_b = _weighted_core_gauss(t_sel[inb], w_sel[inb])
            if not math.isfinite(mu_b) or n_eff_b < 5.0:
                continue
            by_c.append(0.5 * (edges[bi] + edges[bi + 1]))
            bm_c.append(mu_b)
            be_c.append(max(sig_b, 0.04) / math.sqrt(n_eff_b))

        if len(by_c) < 3:
            continue
        bxa = np.asarray(by_c, dtype=np.float64)
        bya = np.asarray(bm_c, dtype=np.float64)
        bea = np.asarray(be_c, dtype=np.float64)
        wb = 1.0 / (bea * bea)
        sw = float(np.sum(wb))
        mx = float(np.sum(wb * bxa) / sw)
        my = float(np.sum(wb * bya) / sw)
        varx = float(np.sum(wb * (bxa - mx) ** 2))
        if varx <= 0.0:
            continue
        slope = float(np.sum(wb * (bxa - mx) * (bya - my)) / varx)
        slope_err = float(1.0 / math.sqrt(varx))
        ptv = float(np.max(bya) - np.min(bya))
        max_abs_mu = float(np.max(np.abs(bya)))

        out[cname] = {
            "n_events": float(n_ch),
            "n_bins_used": float(len(by_c)),
            "y_slope_ns_per_mm": round(slope, 6),
            "y_slope_err_ns_per_mm": round(slope_err, 6),
            "peak_to_valley_ns": round(ptv, 5),
            "max_abs_bin_mu_ns": round(max_abs_mu, 5),
        }

    return out


def _eval_tw_vec(qs_table: list[float], dts_table: list[float], q: np.ndarray) -> np.ndarray:
    if not qs_table:
        return np.zeros_like(q, dtype=np.float64)
    return np.interp(q, np.asarray(qs_table, dtype=np.float64), np.asarray(dts_table, dtype=np.float64),
                     left=dts_table[0], right=dts_table[-1])


def _fit_power_law_3param(q_vals: np.ndarray, sig_obs: np.ndarray, q_weights: np.ndarray, default_sig: float) -> tuple[float, float, float, bool]:
    """Fit sigma(Q) = sqrt((A * Q^-a)^2 + c^2)."""
    m = np.isfinite(q_vals) & np.isfinite(sig_obs) & (q_vals > 0.5) & (sig_obs > 0.05) & (q_weights > 0)
    if np.count_nonzero(m) < 4:
        return 0.0, 0.5, default_sig, False
    qv = q_vals[m]
    sv = sig_obs[m]
    wv = 1.0 / np.sqrt(np.maximum(q_weights[m], 1.0))

    def model(qq: np.ndarray, A: float, a: float, c: float) -> np.ndarray:
        return np.sqrt((A * np.power(qq, -a)) ** 2 + c ** 2)

    try:
        popt, _ = curve_fit(
            model, qv, sv,
            p0=[max(0.5, sv[0] * math.sqrt(qv[0])), 0.55, max(0.08, float(np.min(sv)))],
            sigma=wv,
            bounds=([0.0, 0.15, 0.05], [500.0, 1.50, 3.00]),
            maxfev=3000,
        )
        return float(popt[0]), float(popt[1]), float(popt[2]), True
    except Exception:
        return 0.0, 0.5, float(np.median(sv)), False


def _calibrate_one_period(
    period: str,
    ev: dict[str, np.ndarray],
    use_native: bool = True,
) -> tuple[str, dict[str, Any]]:
    t_p0 = time.perf_counter()
    active = active_channels_for_period(period)
    active_set = set(active)
    core_gauss_fn = _weighted_core_gauss if use_native else _weighted_core_gauss_python

    is_cat0 = ev["is_cat0"] == 1
    is_cat1 = ev["is_cat1"] == 1
    n_c0 = int(np.count_nonzero(is_cat0))
    n_c1 = int(np.count_nonzero(is_cat1))

    # Extract arrays needed for LOO; keep bulk arrays in native float32 to minimize RSS
    cat0_idx = np.flatnonzero(is_cat0)
    cat01_mask = is_cat0 | is_cat1
    n_ev = int(np.count_nonzero(cat01_mask))
    all_c01 = (n_ev == len(is_cat0))
    if all_c01:
        cat01_idx = np.arange(n_ev, dtype=np.int64)
        valid_mask = ev["valid_mask"]
        t2 = np.asarray(ev["t2"], dtype=np.float32)         # (N, 14) float32
        q_raw = np.asarray(ev["q_raw"], dtype=np.float32)   # (N, 14) float32
        trk_x = np.asarray(ev["trk_x"], dtype=np.float32)   # (N, 8) float32
        trk_y = np.asarray(ev["trk_y"], dtype=np.float32)   # (N, 8) float32
        is_c0_sub = is_cat0
        w0_sub = np.ascontiguousarray(ev["w0"], dtype=np.float64)
        w01 = np.where(is_c0_sub, ev["w0"], ev["w1"]).astype(np.float64)
    else:
        cat01_idx = np.flatnonzero(cat01_mask)
        valid_mask = ev["valid_mask"][cat01_idx]
        t2 = np.asarray(ev["t2"][cat01_idx], dtype=np.float32)
        q_raw = np.asarray(ev["q_raw"][cat01_idx], dtype=np.float32)
        trk_x = np.asarray(ev["trk_x"][cat01_idx], dtype=np.float32)
        trk_y = np.asarray(ev["trk_y"][cat01_idx], dtype=np.float32)
        is_c0_sub = is_cat0[cat01_idx]
        w0_sub = np.ascontiguousarray(ev["w0"][cat01_idx], dtype=np.float64)
        w01 = np.where(is_c0_sub, ev["w0"][cat01_idx], ev["w1"][cat01_idx]).astype(np.float64)

    # Precompute grid indices per plane (0..7) in compact int16 + bool
    n_cells = GRID_N * GRID_N
    plane_cell = np.full((n_ev, 8), -1, dtype=np.int16)
    plane_valid_150 = np.zeros((n_ev, 8), dtype=bool)
    for p in range(8):
        px = trk_x[:, p].astype(np.float64)
        py = trk_y[:, p].astype(np.float64)
        ok = np.isfinite(px) & np.isfinite(py) & (np.abs(px) < 150.0) & (np.abs(py) < 150.0)
        px_safe = np.where(ok, px, GRID_MIN_MM)
        py_safe = np.where(ok, py, GRID_MIN_MM)
        ix = np.clip(np.floor((px_safe - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        iy = np.clip(np.floor((py_safe - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        plane_cell[:, p] = (ix * GRID_N + iy).astype(np.int16)
        plane_valid_150[:, p] = ok

    # Build static 8-plane CSR cell index ONCE per period (eliminates 60 mergesorts!)
    csr_orders, csr_offsets = build_plane_csr_indices(
        plane_cell, plane_valid_150, is_c0_sub, n_cells=n_cells, use_native=use_native
    )

    # Initialize parameters
    t_bar = {c: np.zeros(n_cells, dtype=np.float64) for c in CHANNELS}
    sigma_2d = {c: np.full(n_cells, DEFAULT_SIGMAS[c], dtype=np.float64) for c in CHANNELS}
    amp_a = {c: np.zeros(n_cells, dtype=np.float64) for c in CHANNELS}
    power_a = {c: np.full(n_cells, 0.5, dtype=np.float64) for c in CHANNELS}
    floor_c = {c: np.full(n_cells, DEFAULT_SIGMAS[c], dtype=np.float64) for c in CHANNELS}
    has_pl = {c: np.zeros(n_cells, dtype=bool) for c in CHANNELS}
    tw_q: dict[str, list[float]] = {c: [] for c in CHANNELS}
    tw_dt: dict[str, list[float]] = {c: [] for c in CHANNELS}

    # Precompute MIP masks & fiducial flags per channel
    ch_valid_bit = np.zeros((n_ev, len(CHANNELS)), dtype=bool)
    ch_above_mip = np.zeros((n_ev, len(CHANNELS)), dtype=bool)
    ch_fid_tw = np.zeros((n_ev, len(CHANNELS)), dtype=bool)
    for c_idx, cname in enumerate(CHANNELS):
        if cname not in active_set:
            continue
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        bit_ok = ((valid_mask & (1 << c_idx)) != 0) & np.isfinite(t2[:, c_idx]) & np.isfinite(q_raw[:, c_idx])
        bit_ok &= plane_valid_150[:, p_idx]
        # Avoid opposite-bar contamination in Timing01/Timing23
        if cname == "Timing01":
            bit_ok &= (trk_y[:, p_idx] < 10.0)
        elif cname == "Timing23":
            bit_ok &= (trk_y[:, p_idx] > -10.0)
        ch_valid_bit[:, c_idx] = bit_ok
        ch_above_mip[:, c_idx] = bit_ok & (q_raw[:, c_idx] > MIP_THRESHOLDS[cname])
        ch_fid_tw[:, c_idx] = bit_ok & (np.abs(trk_x[:, p_idx]) < 120.0) & (np.abs(trk_y[:, p_idx]) < 120.0)

    # Per-channel FP64 working helpers (1D arrays < 20 MB)
    def eval_channel_sigma_arr(c_idx: int) -> np.ndarray:
        cname = CHANNELS[c_idx]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        cells = np.clip(plane_cell[:, p_idx], 0, n_cells - 1)
        qr = np.maximum(q_raw[:, c_idx].astype(np.float64), 0.5)
        sig = sigma_2d[cname][cells].copy()
        pl_mask = has_pl[cname][cells] & (qr > 1.0)
        if np.any(pl_mask):
            aa = amp_a[cname][cells][pl_mask]
            pa = power_a[cname][cells][pl_mask]
            fc = floor_c[cname][cells][pl_mask]
            sig[pl_mask] = np.sqrt((aa * np.power(qr[pl_mask], -pa)) ** 2 + fc ** 2)
        return np.clip(sig, 0.08, 3.00)

    def eval_channel_tbar_tw(c_idx: int) -> tuple[np.ndarray, np.ndarray]:
        cname = CHANNELS[c_idx]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        cells = np.clip(plane_cell[:, p_idx], 0, n_cells - 1)
        tb = t_bar[cname][cells]
        tw = _eval_tw_vec(tw_q[cname], tw_dt[cname], q_raw[:, c_idx].astype(np.float64))
        return tb, tw

    # Stage 220 (BUG-3-ROOT): 5-iteration solver breaking the top-PMT spatial gauge null-space:
    #   - Iteration 0: Fit t_bar[c](ix, iy) directly on ABSOLUTE t2[:, c] (NOT t2 - t_loo!),
    #     with smooth 2D linear-trend + IDW neighbor fallback for sparse cells (< 25 entries).
    #   - Iterations 1..4: Compute t_loo from ALREADY t_bar-subtracted (t2 - t_bar - tw) of
    #     all other stations, fit incremental residual delta_t_bar[c](ix, iy) on
    #     (t2 - t_bar - tw) - t_loo, and accumulate t_bar[c] += delta_t_bar[c].
    #     At the end of each LOO iteration, apply per-layer downstream common-mode gauge
    #     restoration ONLY to active physical downstream layers in PRIMARY_DOWNSTREAM_CH_INDICES.
    #   - Post-Iteration 4: Apply a single scalar zero-mean gauge anchor mu0 = core_mean(t0_down)
    #     on fiducial single muons (r < 95 mm) to t_bar[c] for ALL 14 channels identically.
    n_iters = 5
    cm_gauge_groups: list[tuple[int, list[int], list[int]]] = []
    for p_idx, prim_ids, apply_ids in (
        (1, [2, 3], [2, 3]),    # Veto10, Veto11
        (2, [4, 5], [4, 5]),    # Veto20, Veto21
        (3, [6], [6]),          # Timing01 (y < 10 mm)
        (3, [7], [7]),          # Timing23 (y > -10 mm)
        (4, [8], [8, 10]),      # Preshower0 (+ Preshower2 on same plate)
        (5, [9], [9, 11]),      # Preshower1 (+ Preshower3 on same plate)
        (6, [12], [12]),        # Muon0
        (7, [13], [13]),        # Muon1
    ):
        prim_act = [j for j in prim_ids if CHANNELS[j] in active_set]
        apply_act = [j for j in apply_ids if CHANNELS[j] in active_set]
        if prim_act and apply_act:
            cm_gauge_groups.append((p_idx, prim_act, apply_act))

    # Precompute station-slot mapping (downstream stations 1..5 -> slots 0..4)
    prim_set = set(PRIMARY_DOWNSTREAM_CH_INDICES)
    st_slots_ab: list[tuple[list[int], list[int]]] = []
    for c_idx in range(len(CHANNELS)):
        grp_a, grp_b = split_station_reference_groups(c_idx)
        slots_a = sorted({CHANNEL_STATION_IDX[j] - 1 for j in grp_a if j in prim_set})
        slots_b = sorted({CHANNEL_STATION_IDX[j] - 1 for j in grp_b if j in prim_set})
        st_slots_ab.append((slots_a, slots_b))

    cov_ch_ref_diag: dict[str, float] = {}
    st_w = np.zeros((n_ev, 5), dtype=np.float64)
    st_wt = np.zeros((n_ev, 5), dtype=np.float64)
    st_n = np.zeros((n_ev, 5), dtype=np.uint8)

    for it in range(n_iters):
        if it == 0:
            # Iteration 0: direct absolute t2[:, c] initialization (breaks spatial gauge null-space)
            for c_idx, cname in enumerate(CHANNELS):
                if cname not in active_set:
                    continue
                p_idx = CHANNEL_PLANE_IDX[c_idx]
                sel_0 = is_c0_sub & ch_above_mip[:, c_idx]
                sg_init = sigma_2d[cname].copy()
                if np.any(sel_0):
                    t2_c = np.ascontiguousarray(t2[:, c_idx], dtype=np.float64)
                    mu_arr, _, _, cnt_init, _, _ = _fit_cells_csr_batch(
                        t2_c, w0_sub, sel_0, csr_orders[p_idx], csr_offsets[p_idx],
                        n_cells=n_cells, min_hits=25, use_native=use_native,
                    )
                    tb_init = np.where(cnt_init >= 25, mu_arr, 0.0)
                else:
                    tb_init = np.zeros(n_cells, dtype=np.float64)
                    cnt_init = np.zeros(n_cells, dtype=np.int64)

                tb_interp, _ = _interp_grid_missing(
                    tb_init, sg_init, cnt_init, min_hits=25, use_linear_trend=True
                )
                t_bar[cname] = tb_interp
            continue

        # Iterations 1..4: Compute station-aggregated primary downstream sums (5 stations instead of 14 channels)
        st_w.fill(0.0)
        st_wt.fill(0.0)
        st_n.fill(0)
        for j in PRIMARY_DOWNSTREAM_CH_INDICES:
            cname_j = CHANNELS[j]
            if cname_j not in active_set:
                continue
            s_slot = CHANNEL_STATION_IDX[j] - 1
            ok_j = ch_above_mip[:, j]
            tb_j, tw_j = eval_channel_tbar_tw(j)
            sig_j = eval_channel_sigma_arr(j)
            w = np.where(ok_j, 1.0 / (sig_j ** 2), 0.0)
            t2_j = t2[:, j].astype(np.float64)
            st_w[:, s_slot] += w
            st_wt[:, s_slot] += np.where(ok_j, w * (t2_j - tb_j - tw_j), 0.0)
            st_n[:, s_slot] += (w > 0.0).astype(np.uint8)

        sum_w_all = np.sum(st_w, axis=1)
        sum_wt_all = np.sum(st_wt, axis=1)
        n_prim_all = np.sum(st_n, axis=1, dtype=np.int32)

        # Update each active channel incrementally: delta_t_bar & covariance-corrected intrinsic 2D sigma
        cov_ch_ref_diag = {}
        for c_idx, cname in enumerate(CHANNELS):
            if cname not in active_set:
                continue
            st_c = CHANNEL_STATION_IDX[c_idx]
            if st_c >= 1:
                s_c = st_c - 1
                sum_w_loo = sum_w_all - st_w[:, s_c]
                sum_wt_loo = sum_wt_all - st_wt[:, s_c]
                n_loo = n_prim_all - st_n[:, s_c]
            else:
                sum_w_loo = sum_w_all
                sum_wt_loo = sum_wt_all
                n_loo = n_prim_all

            loo_ok = (n_loo >= 2) & (sum_w_loo > 0.0)
            t_loo = np.where(loo_ok, sum_wt_loo / np.maximum(sum_w_loo, 1e-12), np.nan)
            var_loo = np.where(loo_ok, 1.0 / np.maximum(sum_w_loo, 1e-12), np.nan)

            # Build station-disjoint split references (group_a, group_b) for -2 Cov(t_ch, t_ref) correction
            slots_a, slots_b = st_slots_ab[c_idx]
            sw_a = np.sum(st_w[:, slots_a], axis=1) if slots_a else np.zeros(n_ev, dtype=np.float64)
            swt_a = np.sum(st_wt[:, slots_a], axis=1) if slots_a else np.zeros(n_ev, dtype=np.float64)
            sw_b = np.sum(st_w[:, slots_b], axis=1) if slots_b else np.zeros(n_ev, dtype=np.float64)
            swt_b = np.sum(st_wt[:, slots_b], axis=1) if slots_b else np.zeros(n_ev, dtype=np.float64)
            t_ref_a = np.where(sw_a > 0.0, swt_a / np.maximum(sw_a, 1e-12), np.nan)
            t_ref_b = np.where(sw_b > 0.0, swt_b / np.maximum(sw_b, 1e-12), np.nan)

            p_idx = CHANNEL_PLANE_IDX[c_idx]
            cells = np.clip(plane_cell[:, p_idx], 0, n_cells - 1)
            t2_c = t2[:, c_idx].astype(np.float64)
            q_c = np.ascontiguousarray(q_raw[:, c_idx], dtype=np.float64)
            tb_cur = t_bar[cname][cells]
            tw_cur = _eval_tw_vec(tw_q[cname], tw_dt[cname], q_c)
            sel_2d = is_c0_sub & ch_above_mip[:, c_idx] & loo_ok
            # Incremental residual on ALREADY t_bar- and tw-subtracted channel time vs t_loo
            res_2d_delta = (t2_c - tb_cur - tw_cur) - t_loo

            # Channel-level split-station covariance correction term: +2 Cov(t_ch, t_ref)
            cov_corr_ns2 = 0.0
            if np.count_nonzero(sel_2d) >= 100:
                t_ch_cal_cur = t2_c[sel_2d] - tb_cur[sel_2d] - tw_cur[sel_2d]
                split_info = infer_channel_resolution_split_station(
                    t_ch_cal_cur,
                    t_ref_a[sel_2d],
                    t_ref_b[sel_2d],
                    weights=w0_sub[sel_2d],
                    t_ref_comb=t_loo[sel_2d],
                    var_ref_comb_formal=var_loo[sel_2d],
                )
                if np.isfinite(split_info["cov_ch_ref_ns2"]):
                    cov_corr_ns2 = float(np.clip(2.0 * split_info["cov_ch_ref_ns2"], -0.15, 0.25))
                    cov_ch_ref_diag[cname] = round(split_info["cov_ch_ref_ns2"], 6)

            mu_cells, sig_obs_cells, _, cnt_new, med_var_loo, med_q_cells = _fit_cells_csr_batch(
                res_2d_delta,
                w0_sub,
                sel_2d,
                csr_orders[p_idx],
                csr_offsets[p_idx],
                n_cells=n_cells,
                min_hits=25,
                aux1=var_loo,
                aux2=q_c,
                use_native=use_native,
            )

            delta_tb = np.zeros(n_cells, dtype=np.float64)
            sg_new = sigma_2d[cname].copy()
            ok_cells = cnt_new >= 25
            if np.any(ok_cells):
                delta_tb[ok_cells] = mu_cells[ok_cells]
                mvl = med_var_loo[ok_cells] if med_var_loo is not None else np.zeros(int(np.count_nonzero(ok_cells)))
                sg_new[ok_cells] = np.sqrt(np.maximum(0.06 ** 2, sig_obs_cells[ok_cells] ** 2 - mvl + cov_corr_ns2))

            delta_tb_interp, sg_interp = _interp_grid_missing(
                delta_tb, sg_new, cnt_new, min_hits=25, use_linear_trend=False
            )
            # Accumulate incremental update (NEVER erase Iteration 0's f_common!)
            t_bar[cname] = t_bar[cname] + delta_tb_interp
            sigma_2d[cname] = np.clip(sg_interp, 0.08, 3.00)

            # Time-walk & charge resolution on iterations >= 1
            sel_tw = ch_fid_tw[:, c_idx] & loo_ok
            res_tw = (t2_c - t_bar[cname][cells]) - t_loo
            is_ps = cname.startswith("Preshower")
            if is_ps:
                q_edges = np.array([0.5, 0.9, 1.4, 2.1, 3.1, 4.5, 6.5, 10.0, 20.0])
                q_anchor_lo, q_anchor_hi = (1.2, 5.0) if cname in ("Preshower2", "Preshower3") else (3.2, 8.5)
            else:
                q_edges = np.array([12.0, 18.0, 25.0, 35.0, 48.0, 63.0, 80.0, 105.0, 145.0, 220.0])
                q_anchor_lo, q_anchor_hi = 63.0, 150.0

            idx_tw = np.flatnonzero(sel_tw)
            if len(idx_tw) >= 100:
                qt = q_c[idx_tw]
                rt = res_tw[idx_tw]
                wt = w01[idx_tw]
                vlt = var_loo[idx_tw]

                # Compute baseline anchor at MIP range so delta_t -> 0 at normal MIP
                m_anc = (qt >= q_anchor_lo) & (qt <= q_anchor_hi)
                tw_base = 0.0
                if np.count_nonzero(m_anc) >= 30:
                    tw_base, _, _ = core_gauss_fn(rt[m_anc], wt[m_anc])

                pts_q = []
                pts_dt = []
                pl_q = []
                pl_sig = []
                pl_w = []
                for b in range(len(q_edges) - 1):
                    mb = (qt >= q_edges[b]) & (qt < q_edges[b + 1])
                    cnt_b = int(np.count_nonzero(mb))
                    if cnt_b < 25:
                        continue
                    mu_b, sig_b_obs, n_eff_b = core_gauss_fn(rt[mb], wt[mb])
                    q_med = float(np.median(qt[mb]))
                    sig_b_int = math.sqrt(max(0.06 ** 2, sig_b_obs ** 2 - float(np.median(vlt[mb])) + cov_corr_ns2))
                    pts_q.append(round(q_med, 2))
                    pts_dt.append(round(mu_b - tw_base, 4))
                    pl_q.append(q_med)
                    pl_sig.append(sig_b_int)
                    pl_w.append(n_eff_b)

                if pts_q:
                    pts_q_out = []
                    pts_dt_out = []
                    for pq, pdt in zip(pts_q, pts_dt):
                        pts_q_out.append(pq)
                        pts_dt_out.append(0.0 if pq >= q_anchor_hi else pdt)
                    if pts_q_out[-1] < (30.0 if is_ps else 300.0):
                        pts_q_out.append(30.0 if is_ps else 300.0)
                        pts_dt_out.append(0.0)
                    tw_q[cname] = pts_q_out
                    tw_dt[cname] = pts_dt_out

                # Channel-level floored power-law fit sigma(Q) = sqrt((A * Q^-a)^2 + c^2)
                A_ch, a_ch, c_ch, ok_pl = _fit_power_law_3param(
                    np.asarray(pl_q), np.asarray(pl_sig), np.asarray(pl_w), DEFAULT_SIGMAS[cname]
                )
                if ok_pl:
                    m_medq = is_c0_sub & ch_above_mip[:, c_idx]
                    q_mip_default = float(np.median(q_c[m_medq])) if np.any(m_medq) else 90.0
                    q_mip_cells = np.full(n_cells, q_mip_default, dtype=np.float64)
                    if med_q_cells is not None:
                        valid_q = ok_cells & np.isfinite(med_q_cells)
                        q_mip_cells[valid_q] = med_q_cells[valid_q]

                    for k in range(n_cells):
                        pl_term = A_ch * (max(q_mip_cells[k], 1.0) ** (-a_ch))
                        s2_val = sigma_2d[cname][k]
                        if s2_val > pl_term + 0.03:
                            fc_k = math.sqrt(max(0.05 ** 2, s2_val ** 2 - pl_term ** 2))
                        else:
                            fc_k = max(0.05, min(c_ch, 0.7 * s2_val))
                        amp_a[cname][k] = A_ch
                        power_a[cname][k] = a_ch
                        floor_c[cname][k] = fc_k
                        has_pl[cname][k] = True

        # Per-layer downstream common-mode gauge restoration (1D accumulators, zero (N,14) temp arrays)
        sum_w_cm = np.zeros(n_ev, dtype=np.float64)
        sum_wt_cm = np.zeros(n_ev, dtype=np.float64)
        n_cm = np.zeros(n_ev, dtype=np.uint8)
        for j in PRIMARY_DOWNSTREAM_CH_INDICES:
            cname_j = CHANNELS[j]
            if cname_j not in active_set:
                continue
            ok_j = ch_above_mip[:, j]
            tb_j, tw_j = eval_channel_tbar_tw(j)
            sig_j = eval_channel_sigma_arr(j)
            w = np.where(ok_j, 1.0 / (sig_j ** 2), 0.0)
            t2_j = t2[:, j].astype(np.float64)
            sum_w_cm += w
            sum_wt_cm += np.where(ok_j, w * (t2_j - tb_j - tw_j), 0.0)
            n_cm += (w > 0.0).astype(np.uint8)

        t0_cm = np.where(
            (n_cm >= 2) & (sum_w_cm > 0.0),
            sum_wt_cm / np.maximum(sum_w_cm, 1e-12),
            np.nan,
        )
        t0_cm_fin = np.isfinite(t0_cm)
        if np.any(t0_cm_fin):
            sg_dummy = np.full(n_cells, 0.35, dtype=np.float64)
            for p_idx, prim_act, apply_act in cm_gauge_groups:
                grp_hit = np.zeros(n_ev, dtype=bool)
                for j in prim_act:
                    grp_hit |= ch_above_mip[:, j]
                sel_cm = is_c0_sub & grp_hit & t0_cm_fin
                if int(np.count_nonzero(sel_cm)) < 25:
                    continue
                mu_cm_arr, _, _, cnt_cm, _, _ = _fit_cells_csr_batch(
                    t0_cm, w0_sub, sel_cm, csr_orders[p_idx], csr_offsets[p_idx],
                    n_cells=n_cells, min_hits=25, use_native=use_native,
                )
                if np.any(cnt_cm >= 25):
                    dcm_p = np.where((cnt_cm >= 25) & np.isfinite(mu_cm_arr), mu_cm_arr, 0.0)
                    dcm_interp, _ = _interp_grid_missing(
                        dcm_p, sg_dummy, cnt_cm, min_hits=25, use_linear_trend=False
                    )
                    for c_idx in apply_act:
                        t_bar[CHANNELS[c_idx]] = t_bar[CHANNELS[c_idx]] + dcm_interp

    # Free station working buffers before post-iteration diagnostics
    del st_w, st_wt, st_n, csr_orders, csr_offsets

    # Global Zero-Mean Scalar Gauge Anchor (strictly on train single muons c0_rows!)
    c0_rows = np.flatnonzero(is_c0_sub)
    n_c0_sub = len(c0_rows)
    w0_c0 = w0_sub[c0_rows]
    tcal_c0 = np.full((n_c0_sub, len(CHANNELS)), np.nan, dtype=np.float64)
    sig_c0 = np.full((n_c0_sub, len(CHANNELS)), 0.35, dtype=np.float64)
    sum_wd_c0 = np.zeros(n_c0_sub, dtype=np.float64)
    sum_wtd_c0 = np.zeros(n_c0_sub, dtype=np.float64)
    n_down_c0 = np.zeros(n_c0_sub, dtype=np.uint8)

    for c_idx, cname in enumerate(CHANNELS):
        if cname not in active_set:
            continue
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        cells_c0 = np.clip(plane_cell[c0_rows, p_idx], 0, n_cells - 1)
        q_c0 = q_raw[c0_rows, c_idx].astype(np.float64)
        t2_c0 = t2[c0_rows, c_idx].astype(np.float64)
        tb_c = t_bar[cname][cells_c0]
        tw_c = _eval_tw_vec(tw_q[cname], tw_dt[cname], q_c0)
        qr_c0 = np.maximum(q_c0, 0.5)
        sig_c = sigma_2d[cname][cells_c0].copy()
        pl_mask = has_pl[cname][cells_c0] & (qr_c0 > 1.0)
        if np.any(pl_mask):
            aa = amp_a[cname][cells_c0][pl_mask]
            pa = power_a[cname][cells_c0][pl_mask]
            fc = floor_c[cname][cells_c0][pl_mask]
            sig_c[pl_mask] = np.sqrt((aa * np.power(qr_c0[pl_mask], -pa)) ** 2 + fc ** 2)
        sig_c = np.clip(sig_c, 0.08, 3.00)
        tc_c = t2_c0 - tb_c - tw_c
        tcal_c0[:, c_idx] = tc_c
        sig_c0[:, c_idx] = sig_c

        if c_idx >= 2:
            ok_j = ch_above_mip[c0_rows, c_idx] & np.isfinite(tc_c)
            wj = np.where(ok_j, 1.0 / (sig_c ** 2), 0.0)
            sum_wd_c0 += wj
            sum_wtd_c0 += np.where(ok_j, wj * tc_c, 0.0)
            n_down_c0 += (wj > 0.0).astype(np.uint8)

    t0_down_c0 = np.where(
        (n_down_c0 >= 2) & (sum_wd_c0 > 0.0),
        sum_wtd_c0 / np.maximum(sum_wd_c0, 1e-12),
        np.nan,
    )

    tx_c0_2 = trk_x[c0_rows, 2].astype(np.float64)
    ty_c0_2 = trk_y[c0_rows, 2].astype(np.float64)
    tx_c0_3 = trk_x[c0_rows, 3].astype(np.float64)
    ty_c0_3 = trk_y[c0_rows, 3].astype(np.float64)
    r_v2 = np.where(plane_valid_150[c0_rows, 2], np.hypot(tx_c0_2, ty_c0_2), np.nan)
    r_trig = np.where(plane_valid_150[c0_rows, 3], np.hypot(tx_c0_3, ty_c0_3), np.nan)
    r_fid = np.where(np.isfinite(r_v2), r_v2, r_trig)
    fid_mask = np.isfinite(t0_down_c0) & np.isfinite(r_fid) & (r_fid < 95.0)
    if int(np.count_nonzero(fid_mask)) < 50:
        fid_mask = np.isfinite(t0_down_c0)

    mu0_gauge = 0.0
    sig0_down_train = float("nan")
    if int(np.count_nonzero(fid_mask)) >= 20:
        mu0_gauge, sig0_down_train, _ = core_gauss_fn(t0_down_c0[fid_mask], w0_c0[fid_mask])
        if not math.isfinite(mu0_gauge):
            mu0_gauge = 0.0

    # Add exact same scalar mu0_gauge to ALL 14 channels' t_bar (dt_k invariant to 1e-15)
    for cname in CHANNELS:
        t_bar[cname] = t_bar[cname] + mu0_gauge
    tcal_c0 = tcal_c0 - mu0_gauge

    # Empirical SPD Covariance Model fit strictly on train single muons (c0_rows)
    dig2_c0 = ev["dig2_mask"][cat01_idx[c0_rows]] if "dig2_mask" in ev else None
    cov_model, cov_fit_diag = fit_empirical_covariance_model(
        tcal_c0,
        sig_c0,
        ch_above_mip[c0_rows],
        w0_c0,
        active,
        dig2_mask=dig2_c0,
    )

    # P1-4: Timing0..3 differential (dt_ref_ns, slope_lr_ns_per_mm) fitter (strictly on train)
    timing_pair_calib: dict[str, Any] = {}
    timing_pair_diag: dict[str, Any] = {}
    has_tpmt_bcid = all(f"Timing{p}_bcidtime" in ev for p in range(4)) and all(f"Timing{p}_status" in ev for p in range(4))
    if has_tpmt_bcid and len(cat0_idx) > 0:
        x_tim_arr = ev["x_at_Timing"][cat0_idx] if "x_at_Timing" in ev else ev["trk_x"][cat0_idx, 3]
        y_tim_arr = ev["trk_y"][cat0_idx, 3]
        for pair_name, p0, p1 in (("Timing01", 0, 1), ("Timing23", 2, 3)):
            st0 = ev[f"Timing{p0}_status"][cat0_idx]
            st1 = ev[f"Timing{p1}_status"][cat0_idx]
            vm_pair = (
                is_good_timing_status(st0)
                & is_good_timing_status(st1)
                & ((st0.astype(np.int64) & 512) == (st1.astype(np.int64) & 512))
            )
            tp_entry, tp_diag = fit_timing_pair_calib(
                ev[f"Timing{p0}_bcidtime"][cat0_idx],
                ev[f"Timing{p1}_bcidtime"][cat0_idx],
                x_tim_arr,
                y_tim_arr,
                vm_pair,
                pair_name=pair_name,
                circular=True,
            )
            timing_pair_calib[pair_name] = tp_entry
            timing_pair_diag[pair_name] = tp_diag
    else:
        for pair_name in ("Timing01", "Timing23"):
            timing_pair_calib[pair_name] = _empty_timing_pair_entry()
            timing_pair_diag[pair_name] = {"n_used": 0, "iqr_sigma_ns": None, "reason": "missing_branches"}

    # Train-split spatial flatness self-diagnostic
    flatness_train = evaluate_spatial_flatness(
        tcal_c0,
        trk_y[c0_rows].astype(np.float64),
        ch_above_mip[c0_rows],
        w0_c0,
        active,
    )

    # Package per-period output matching TimingCalibration.cxx JSON schema
    ch_out: dict[str, Any] = {}
    for cname in active:
        ch_out[cname] = {
            "t_bar": [round(float(x), 4) for x in t_bar[cname]],
            "sigma_2d": [round(float(x), 4) for x in sigma_2d[cname]],
            "amp_a": [round(float(x), 4) for x in amp_a[cname]],
            "power_a": [round(float(x), 4) for x in power_a[cname]],
            "floor_c": [round(float(x), 4) for x in floor_c[cname]],
            "has_power_law": [bool(x) for x in has_pl[cname]],
            "time_walk_q": tw_q[cname],
            "time_walk_dt": tw_dt[cname],
        }

    print(
        f"[fit-pass2] Calibrated period {period:16s}: n_cat0={n_c0:,} n_cat1={n_c1:,} "
        f"active_ch={len(active)} mu0_gauge={mu0_gauge:+.4f}ns "
        f"cov=(rPl={cov_model['rho_same_plate']:.3f},rSt={cov_model['rho_same_station']:.3f},"
        f"sBd={cov_model['sigma_shared_board_ns']:.3f},sEx={cov_model['sigma_track_extrap_ns']:.3f}) "
        f"wall={time.perf_counter() - t_p0:.2f}s"
    )
    return period, {
        "channels": ch_out,
        "covariance_model": cov_model,
        "covariance_fit_diagnostics": cov_fit_diag,
        "timing_pair_calib": timing_pair_calib,
        "timing_pair_diagnostics": timing_pair_diag,
        "global_gauge_anchor_ns": round(float(mu0_gauge), 6),
        "train_fiducial_sigma_t0_down_ns": None if not math.isfinite(sig0_down_train) else round(float(sig0_down_train), 5),
        "spatial_flatness_train": flatness_train,
        "n_cat0": n_c0,
        "n_cat1": n_c1,
        "cov_ch_ref_ns2": cov_ch_ref_diag,
    }


def _calibrate_one_period_star(pair: tuple[str, dict[str, np.ndarray]]) -> tuple[str, dict[str, Any]]:
    return _calibrate_one_period(pair[0], pair[1])


def _uproot_zstd3_compression() -> Any:
    zstd_cls = getattr(uproot, "ZSTD", None)
    return zstd_cls(3) if zstd_cls is not None else None


class _PeriodEventSpooler:
    """
    Streaming period-partitioned event spooler (7 period buckets backed by raw
    binary files in $_CONDOR_SCRATCH_DIR / temp dir). Keeps ingestion RSS < 400 MB
    across 16.77M Run-3 stratified calib_events while keeping small test datasets in RAM.
    """

    def __init__(self, flush_rows_per_period: int = 100_000, max_total_ram_rows: int = 250_000) -> None:
        scratch_root = os.environ.get("_CONDOR_SCRATCH_DIR") or None
        if scratch_root and not os.path.isdir(scratch_root):
            scratch_root = None
        self._tmpdir = tempfile.TemporaryDirectory(prefix="t1_pass2_spool_", dir=scratch_root)
        self._root = Path(self._tmpdir.name)
        self._flush_rows = int(flush_rows_per_period)
        self._max_total_ram_rows = int(max_total_ram_rows)

        self.branch_names: list[str] = []
        self.branch_specs: dict[str, tuple[np.dtype, tuple[int, ...]]] = {}
        self.observed_runs: set[int] = set()
        self.total_events: int = 0

        self._ram_chunks: list[list[dict[str, np.ndarray]]] = [[] for _ in PERIOD_ORDER]
        self._ram_rows: list[int] = [0 for _ in PERIOD_ORDER]
        self._disk_rows: list[int] = [0 for _ in PERIOD_ORDER]
        self._total_ram_rows: int = 0

    def _bin_path(self, pid: int, branch: str) -> Path:
        return self._root / f"p{pid}_{branch}.bin"

    def _init_schema(self, chunk: dict[str, np.ndarray]) -> None:
        self.branch_names = list(chunk.keys())
        for k in self.branch_names:
            arr = np.asarray(chunk[k])
            self.branch_specs[k] = (arr.dtype, tuple(arr.shape[1:]))

    def _flush_period(self, pid: int) -> None:
        chunks = self._ram_chunks[pid]
        if not chunks:
            return
        n_rows = self._ram_rows[pid]
        for k in self.branch_names:
            dt, _ = self.branch_specs[k]
            path = self._bin_path(pid, k)
            with open(path, "ab") as f:
                for ch in chunks:
                    arr = np.ascontiguousarray(ch[k], dtype=dt)
                    f.write(arr.tobytes())
        self._disk_rows[pid] += n_rows
        self._total_ram_rows -= n_rows
        self._ram_rows[pid] = 0
        self._ram_chunks[pid].clear()

    def _append_period(self, pid: int, sub: dict[str, np.ndarray]) -> None:
        n_sub = int(len(sub["run"]))
        if n_sub == 0:
            return
        self._ram_chunks[pid].append(sub)
        self._ram_rows[pid] += n_sub
        self._total_ram_rows += n_sub
        if self._ram_rows[pid] >= self._flush_rows:
            self._flush_period(pid)
        elif self._total_ram_rows >= self._max_total_ram_rows:
            # Flush the largest buffered period to keep RAM strictly bounded
            largest_pid = max(range(len(PERIOD_ORDER)), key=lambda i: self._ram_rows[i])
            if self._ram_rows[largest_pid] > 0:
                self._flush_period(largest_pid)

    def add_chunk(self, chunk: dict[str, np.ndarray]) -> None:
        if not chunk or "run" not in chunk:
            return
        runs = chunk["run"]
        n = int(len(runs))
        if n == 0:
            return
        if not self.branch_names:
            self._init_schema(chunk)
        self.total_events += n
        for r in np.unique(runs):
            self.observed_runs.add(int(r))

        pids = period_id_for_run_vec(runs)
        first_pid = int(pids[0])
        if bool(np.all(pids == first_pid)):
            self._append_period(first_pid, {k: chunk[k] for k in self.branch_names})
        else:
            for pid_val in np.unique(pids):
                pid = int(pid_val)
                m = pids == pid_val
                self._append_period(pid, {k: chunk[k][m] for k in self.branch_names})

    def period_total_rows(self, pid: int) -> int:
        return self._disk_rows[pid] + self._ram_rows[pid]

    def pop_period(self, pid: int) -> dict[str, np.ndarray] | None:
        n_tot = self.period_total_rows(pid)
        if n_tot == 0:
            return None
        n_disk = self._disk_rows[pid]
        ram_chunks = self._ram_chunks[pid]
        per_ev: dict[str, np.ndarray] = {}

        for k in self.branch_names:
            dt, tail_shape = self.branch_specs[k]
            parts: list[np.ndarray] = []
            if n_disk > 0:
                bpath = self._bin_path(pid, k)
                arr_d = np.fromfile(bpath, dtype=dt).reshape((n_disk,) + tail_shape)
                parts.append(arr_d)
                try:
                    bpath.unlink()
                except OSError:
                    pass
            if ram_chunks:
                for ch in ram_chunks:
                    parts.append(np.asarray(ch[k], dtype=dt))
            per_ev[k] = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

        self._total_ram_rows -= self._ram_rows[pid]
        self._ram_rows[pid] = 0
        self._disk_rows[pid] = 0
        self._ram_chunks[pid].clear()
        return per_ev

    def close(self) -> None:
        self._ram_chunks.clear()
        self._tmpdir.cleanup()


def _evaluate_period_holdout_diagnostics(
    per: str,
    per_ev: dict[str, np.ndarray],
    is_hold_per: np.ndarray,
    pout: dict[str, Any],
) -> None:
    """
    Evaluate per-channel y-slope & peak-to-valley spatial flatness and fiducial
    r < 95 mm t0_down check strictly on the unseen holdout split of one period.
    """
    mh = is_hold_per & (per_ev["is_cat0"] == 1)
    if not np.any(mh):
        return
    active_p = active_channels_for_period(per)
    t2_h = per_ev["t2"][mh].astype(np.float64)
    q_h = per_ev["q_raw"][mh].astype(np.float64)
    tx_h = per_ev["trk_x"][mh].astype(np.float64)
    ty_h = per_ev["trk_y"][mh].astype(np.float64)
    vm_h = per_ev["valid_mask"][mh]
    w0_h = per_ev["w0"][mh].astype(np.float64)
    n_h = len(w0_h)
    tcal_h = np.full((n_h, len(CHANNELS)), np.nan, dtype=np.float64)
    sig_h = np.full((n_h, len(CHANNELS)), 0.35, dtype=np.float64)
    valid_mip_h = np.zeros((n_h, len(CHANNELS)), dtype=bool)
    ch_map = pout["channels"]

    for cname in active_p:
        if cname not in ch_map:
            continue
        c_idx = CH_TO_IDX[cname]
        cd = ch_map[cname]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        px, py = tx_h[:, p_idx], ty_h[:, p_idx]
        pos_ok = np.isfinite(px) & np.isfinite(py) & (np.abs(px) < 150.0) & (np.abs(py) < 150.0)
        if cname == "Timing01":
            pos_ok &= py < 10.0
        elif cname == "Timing23":
            pos_ok &= py > -10.0
        px_s = np.where(np.isfinite(px), px, GRID_MIN_MM)
        py_s = np.where(np.isfinite(py), py, GRID_MIN_MM)
        ix = np.clip(np.floor((px_s - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        iy = np.clip(np.floor((py_s - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        cells_h = ix * GRID_N + iy
        tb_arr = np.asarray(cd["t_bar"], dtype=np.float64)
        sg_arr = np.asarray(cd["sigma_2d"], dtype=np.float64)
        tw_h = _eval_tw_vec(cd.get("time_walk_q", []), cd.get("time_walk_dt", []), q_h[:, c_idx])
        tcal_h[:, c_idx] = t2_h[:, c_idx] - tb_arr[cells_h] - tw_h
        sig_h[:, c_idx] = np.clip(sg_arr[cells_h], 0.08, 3.00)
        valid_mip_h[:, c_idx] = (
            ((vm_h & (1 << c_idx)) != 0)
            & np.isfinite(tcal_h[:, c_idx])
            & (q_h[:, c_idx] > MIP_THRESHOLDS[cname])
            & pos_ok
        )

    pout["spatial_flatness_holdout"] = evaluate_spatial_flatness(
        tcal_h, ty_h, valid_mip_h, w0_h, active_p
    )
    sw_h = np.zeros(n_h, dtype=np.float64)
    swt_h = np.zeros(n_h, dtype=np.float64)
    nd_h = np.zeros(n_h, dtype=np.uint8)
    for j in range(2, len(CHANNELS)):
        ok_j = valid_mip_h[:, j]
        wj = np.where(ok_j, 1.0 / (sig_h[:, j] ** 2), 0.0)
        sw_h += wj
        swt_h += np.where(ok_j, wj * tcal_h[:, j], 0.0)
        nd_h += (wj > 0.0).astype(np.uint8)
    t0_h = np.where((nd_h >= 2) & (sw_h > 0.0), swt_h / np.maximum(sw_h, 1e-12), np.nan)
    v2_ok_h = np.isfinite(tx_h[:, 2]) & np.isfinite(ty_h[:, 2]) & (np.abs(tx_h[:, 2]) < 150.0) & (np.abs(ty_h[:, 2]) < 150.0)
    tr_ok_h = np.isfinite(tx_h[:, 3]) & np.isfinite(ty_h[:, 3]) & (np.abs(tx_h[:, 3]) < 150.0) & (np.abs(ty_h[:, 3]) < 150.0)
    r_h = np.where(v2_ok_h, np.hypot(tx_h[:, 2], ty_h[:, 2]), np.where(tr_ok_h, np.hypot(tx_h[:, 3], ty_h[:, 3]), np.nan))
    fid_h = np.isfinite(t0_h) & np.isfinite(r_h) & (r_h < 95.0)
    if int(np.count_nonzero(fid_h)) >= 20:
        mu_h0, sig_h0, _ = _weighted_core_gauss(t0_h[fid_h], w0_h[fid_h])
        if math.isfinite(mu_h0) and math.isfinite(sig_h0):
            pout["holdout_fiducial_mu_t0_down_ns"] = round(float(mu_h0), 5)
            pout["holdout_fiducial_sigma_t0_down_ns"] = round(float(sig_h0), 5)


def _sort_period_events_inplace(per_ev: dict[str, np.ndarray]) -> None:
    """Canonical sort of one period's events by (run, eventID), one branch at a time."""
    if len(per_ev["run"]) <= 1:
        return
    order = np.lexsort((per_ev["eventID"], per_ev["run"]))
    for k in list(per_ev.keys()):
        per_ev[k] = per_ev[k][order]


def cmd_fit_pass2(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    input_dir = str(getattr(args, "input_dir", "") or "").strip()
    input_merged = str(getattr(args, "input_merged", "") or "").strip()
    if not input_dir and not input_merged:
        raise ValueError("fit-pass2 requires either --input-dir or --input-merged")
    if input_dir and input_merged:
        raise ValueError("fit-pass2 accepts only one of --input-dir or --input-merged, not both")

    merged_out_str = str(getattr(args, "merged_calib_events", "") or "").strip()
    if input_merged and merged_out_str and os.path.abspath(merged_out_str) == os.path.abspath(input_merged):
        raise ValueError("--merged-calib-events cannot point to the same path as --input-merged")

    holdout_frac = float(getattr(args, "holdout_fraction", 0.0))
    holdout_seed = int(getattr(args, "holdout_seed", 20261120))
    also_holdout_frac = float(getattr(args, "also_fit_holdout", 0.0))
    holdout_output = str(getattr(args, "holdout_output", "") or "").strip()
    if not math.isfinite(also_holdout_frac) or also_holdout_frac < 0.0 or also_holdout_frac >= 1.0:
        raise ValueError(f"--also-fit-holdout must be in [0, 1), got {also_holdout_frac}")
    if also_holdout_frac > 0.0 and not holdout_output:
        raise ValueError("--also-fit-holdout > 0 requires --holdout-output")
    if holdout_output and also_holdout_frac <= 0.0:
        raise ValueError("--holdout-output requires --also-fit-holdout > 0")
    if holdout_output and os.path.abspath(holdout_output) == os.path.abspath(args.output):
        raise ValueError("--holdout-output cannot point to the same path as --output")

    native_info = get_native_calib_fit_info()
    print(
        f"[fit-pass2] Native fitter: loaded={native_info['loaded']} "
        f"omp_max_threads={native_info['omp_max_threads']} path={native_info['path']}"
    )

    with open(args.manifest) as f:
        manifest = json.load(f)
    expected_runs = {int(r) for r in manifest["runs"].keys()}

    merged_runs: dict[int, dict[str, Any]] = {}
    merged_h_unwrap: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    merged_h_unwrap_by_per: dict[tuple[str, str], np.ndarray] = {}
    sum_keys = [
        "n_total", "n_grl_fail", "n_non_colliding", "n_blinded",
        "n_clean_1trk", "n_clean_2trk", "n_clean_3trk",
        "ch_n_unwrap_pass", "ch_n_unwrap_fail", "anchor_counts",
    ]
    read_branches = None if merged_out_str else list(_CALIB_CORE_BRANCHES)

    spooler = _PeriodEventSpooler()
    try:
        if input_merged:
            print(f"[fit-pass2] Streaming merged calib events from {input_merged}...")
            with _open_uproot_retry(input_merged) as tf:
                if "pass2_summary" in tf:
                    p2s = tf["pass2_summary"].arrays(library="np")
                    for idx in range(len(p2s["run"])):
                        r = int(p2s["run"][idx])
                        merged_runs[r] = {
                            "run": r,
                            "period": str(p2s["period"][idx]) if "period" in p2s else period_for_run(r),
                            "n_total": int(p2s["n_total"][idx]),
                            "n_grl_fail": int(p2s["n_grl_fail"][idx]),
                            "n_non_colliding": int(p2s["n_non_colliding"][idx]),
                            "n_blinded": int(p2s["n_blinded"][idx]),
                            "n_clean_1trk": int(p2s["n_clean_1trk"][idx]),
                            "n_clean_2trk": int(p2s["n_clean_2trk"][idx]),
                            "n_clean_3trk": int(p2s["n_clean_3trk"][idx]),
                            "ch_n_unwrap_pass": p2s["ch_n_unwrap_pass"][idx].astype(np.int64),
                            "ch_n_unwrap_fail": p2s["ch_n_unwrap_fail"][idx].astype(np.int64),
                            "anchor_counts": p2s["anchor_counts"][idx].astype(np.int64),
                        }
                if merged_out_str:
                    for per in PERIOD_ORDER:
                        for cname in CHANNELS:
                            hk = f"h_r_unwrap_{per}_{cname}"
                            if hk in tf:
                                merged_h_unwrap_by_per[(per, cname)] = tf[hk].values(flow=False).astype(np.int64)
                ce = tf["calib_events"]
                avail = set(ce.keys())
                expr = None if read_branches is None else [b for b in read_branches if b in avail]
                for chunk in ce.iterate(expressions=expr, step_size="128 MB", library="np"):
                    spooler.add_chunk(chunk)
                    del chunk
        else:
            files = sorted(glob.glob(os.path.join(input_dir, "*.root")))
            if not files:
                raise RuntimeError(f"No Pass 2 shard files found in {input_dir}")
            n_readers = max(1, min(int(args.workers), len(files)))
            print(f"[fit-pass2] Streaming {len(files)} Pass 2 shard files using {n_readers} reader(s)...")

            def _consume_shard(res: dict[str, Any]) -> None:
                for r, rs in res["runs"].items():
                    if r not in merged_runs:
                        merged_runs[r] = rs
                    else:
                        cur = merged_runs[r]
                        for k in sum_keys:
                            cur[k] = cur[k] + rs[k]
                for r, rh in res["hists"].items():
                    dst = merged_h_unwrap[r]
                    for hname, arr in rh.items():
                        if hname not in dst:
                            dst[hname] = arr
                        else:
                            dst[hname] = dst[hname] + arr
                if res["n_events"] > 0 and res["events"]:
                    spooler.add_chunk(res["events"])

            if n_readers == 1:
                for fp in files:
                    res = _read_pass2_file(fp, read_branches)
                    _consume_shard(res)
                    del res
            else:
                # Bounded-in-flight sliding window prevents buffering all 854 shards in RAM
                max_in_flight = min(len(files), n_readers + 4)
                file_iter = iter(files)
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=n_readers,
                    initializer=_worker_init_single_thread,
                ) as ex:
                    pending: set[concurrent.futures.Future[dict[str, Any]]] = set()
                    for _ in range(max_in_flight):
                        fp = next(file_iter, None)
                        if fp is None:
                            break
                        pending.add(ex.submit(_read_pass2_file_task, (fp, read_branches)))
                    while pending:
                        done, pending = concurrent.futures.wait(
                            pending, return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for fut in done:
                            res = fut.result()
                            _consume_shard(res)
                            del res
                            fp = next(file_iter, None)
                            if fp is not None:
                                pending.add(ex.submit(_read_pass2_file_task, (fp, read_branches)))

        n_tot_ev = spooler.total_events
        if n_tot_ev == 0:
            raise RuntimeError("No calib_events found in Pass 2 input")

        present_runs = set(merged_runs.keys()) if merged_runs else set(spooler.observed_runs)
        missing_runs = sorted(expected_runs - present_runs)
        print(f"[fit-pass2] Merged {len(present_runs)} runs (expected {len(expected_runs)}, missing={len(missing_runs)}).")

        total_entries = sum(d["n_total"] for d in merged_runs.values()) if merged_runs else n_tot_ev
        total_blinded = sum(d["n_blinded"] for d in merged_runs.values()) if merged_runs else 0
        total_1trk = sum(d["n_clean_1trk"] for d in merged_runs.values()) if merged_runs else 0
        total_2trk = sum(d["n_clean_2trk"] for d in merged_runs.values()) if merged_runs else 0
        total_3trk = sum(d["n_clean_3trk"] for d in merged_runs.values()) if merged_runs else 0
        print(
            f"[fit-pass2] Entries={total_entries:,} Blinded={total_blinded:,} "
            f"1-trk={total_1trk:,} 2-trk={total_2trk:,} 3-trk={total_3trk:,} "
            f"stratified={n_tot_ev:,} ingest_wall={time.perf_counter() - t0:.2f}s"
        )

        # Write unwrap audit TSV (from merged_runs summaries)
        if args.unwrap_tsv and merged_runs:
            utsv = Path(args.unwrap_tsv)
            utsv.parent.mkdir(parents=True, exist_ok=True)
            urows = []
            for per in PERIOD_ORDER:
                per_runs = [r for r in merged_runs if period_for_run(r) == per]
                if not per_runs:
                    continue
                p_pass = np.sum([merged_runs[r]["ch_n_unwrap_pass"] for r in per_runs], axis=0)
                p_fail = np.sum([merged_runs[r]["ch_n_unwrap_fail"] for r in per_runs], axis=0)
                for c_idx, cname in enumerate(CHANNELS):
                    tot_u = int(p_pass[c_idx] + p_fail[c_idx])
                    if tot_u == 0:
                        continue
                    urows.append({
                        "period": per,
                        "channel": cname,
                        "n_pass": int(p_pass[c_idx]),
                        "n_fail": int(p_fail[c_idx]),
                        "n_total": tot_u,
                        "fail_rate_pct": f"{100.0 * p_fail[c_idx] / tot_u:.5f}",
                    })
            if urows:
                with open(utsv, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(urows[0].keys()), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(urows)
                print(f"[fit-pass2] Wrote {utsv}")

        # Deterministic run-level splits computed from the exact observed event runs
        obs_runs_sorted = sorted(spooler.observed_runs)
        holdout_split = split_runs_train_holdout(
            obs_runs_sorted,
            holdout_fraction=holdout_frac,
            seed=holdout_seed,
        )
        also_split = (
            split_runs_train_holdout(
                obs_runs_sorted,
                holdout_fraction=also_holdout_frac,
                seed=holdout_seed,
            )
            if also_holdout_frac > 0.0
            else None
        )

        # Open kZSTD-3 merged ROOT writer if requested (streamed period-by-period!)
        merged_outf = None
        merged_tree_created = False
        mpath: Path | None = None
        if merged_out_str:
            mpath = Path(merged_out_str)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            comp = _uproot_zstd3_compression()
            merged_outf = (
                uproot.recreate(str(mpath), compression=comp)
                if comp is not None
                else uproot.recreate(str(mpath))
            )

        periods_out: dict[str, Any] = {}
        also_periods_out: dict[str, Any] = {}
        n_calib_primary = 0
        n_calib_also = 0
        calib_keys_set = set(_CALIB_CORE_BRANCHES)

        try:
            # Process strictly ONE period at a time in the main process (NO fork/pickle IPC!)
            for pid, per in enumerate(PERIOD_ORDER):
                per_ev = spooler.pop_period(pid)
                if per_ev is None or len(per_ev["run"]) == 0:
                    continue

                _sort_period_events_inplace(per_ev)

                # Stream sorted period events into kZSTD-3 merged calib_events TTree in 250k-row baskets
                if merged_outf is not None:
                    n_per_rows = int(len(per_ev["run"]))
                    basket_rows = 250_000
                    for s0 in range(0, n_per_rows, basket_rows):
                        s1 = min(n_per_rows, s0 + basket_rows)
                        chunk_out = {k: per_ev[k][s0:s1] for k in spooler.branch_names}
                        if not merged_tree_created:
                            merged_outf["calib_events"] = chunk_out
                            merged_tree_created = True
                        else:
                            merged_outf["calib_events"].extend(chunk_out)

                # Drop non-calibration branches immediately before fitting to keep peak RSS lean
                for k in list(per_ev.keys()):
                    if k not in calib_keys_set:
                        del per_ev[k]

                per_runs = per_ev["run"]
                # 1) Primary fit (full 100% if holdout_frac == 0, else train split)
                tr_runs_p = holdout_split.get(per, {}).get("train_runs", [])
                if holdout_frac <= 0.0:
                    n_calib_primary += len(per_runs)
                    _, pout = _calibrate_one_period(per, per_ev)
                    periods_out[per] = pout
                else:
                    is_tr_p = np.isin(per_runs, tr_runs_p)
                    n_tr_p = int(np.count_nonzero(is_tr_p))
                    if n_tr_p > 0:
                        n_calib_primary += n_tr_p
                        sub_tr = {k: v[is_tr_p] for k, v in per_ev.items()}
                        _, pout = _calibrate_one_period(per, sub_tr)
                        del sub_tr
                        is_ho_p = ~is_tr_p
                        if np.any(is_ho_p):
                            _evaluate_period_holdout_diagnostics(per, per_ev, is_ho_p, pout)
                        periods_out[per] = pout

                # 2) Optional simultaneous holdout fit from the EXACT same single ingestion
                if also_split is not None:
                    tr_runs_a = also_split.get(per, {}).get("train_runs", [])
                    is_tr_a = np.isin(per_runs, tr_runs_a)
                    n_tr_a = int(np.count_nonzero(is_tr_a))
                    if n_tr_a > 0:
                        n_calib_also += n_tr_a
                        sub_tr_a = {k: v[is_tr_a] for k, v in per_ev.items()}
                        _, pout_a = _calibrate_one_period(per, sub_tr_a)
                        del sub_tr_a
                        is_ho_a = ~is_tr_a
                        if np.any(is_ho_a):
                            _evaluate_period_holdout_diagnostics(per, per_ev, is_ho_a, pout_a)
                        also_periods_out[per] = pout_a

                del per_ev
                gc.collect()

            # Write pass2_summary and aggregated r_unwrap histograms to merged ROOT file
            if merged_outf is not None:
                if merged_runs:
                    sorted_r = sorted(merged_runs.keys())
                    merged_outf["pass2_summary"] = {
                        "run": np.array(sorted_r, dtype=np.int32),
                        "n_total": np.array([merged_runs[r]["n_total"] for r in sorted_r], dtype=np.uint64),
                        "n_grl_fail": np.array([merged_runs[r]["n_grl_fail"] for r in sorted_r], dtype=np.uint64),
                        "n_non_colliding": np.array([merged_runs[r]["n_non_colliding"] for r in sorted_r], dtype=np.uint64),
                        "n_blinded": np.array([merged_runs[r]["n_blinded"] for r in sorted_r], dtype=np.uint64),
                        "n_clean_1trk": np.array([merged_runs[r]["n_clean_1trk"] for r in sorted_r], dtype=np.uint64),
                        "n_clean_2trk": np.array([merged_runs[r]["n_clean_2trk"] for r in sorted_r], dtype=np.uint64),
                        "n_clean_3trk": np.array([merged_runs[r]["n_clean_3trk"] for r in sorted_r], dtype=np.uint64),
                        "ch_n_unwrap_pass": np.stack([merged_runs[r]["ch_n_unwrap_pass"] for r in sorted_r]),
                        "ch_n_unwrap_fail": np.stack([merged_runs[r]["ch_n_unwrap_fail"] for r in sorted_r]),
                        "anchor_counts": np.stack([merged_runs[r]["anchor_counts"] for r in sorted_r]),
                    }
                r_edges = np.linspace(0.0, HALF_CLOCK_PERIOD_NS, 126)
                for per in PERIOD_ORDER:
                    for cname in CHANNELS:
                        if (per, cname) in merged_h_unwrap_by_per:
                            acc = merged_h_unwrap_by_per[(per, cname)]
                        else:
                            acc = np.zeros(125, dtype=np.int64)
                            hname = f"h_r_unwrap_{cname}"
                            for r, rh in merged_h_unwrap.items():
                                if period_for_run(r) == per and hname in rh:
                                    acc += rh[hname]
                        if np.sum(acc) > 0:
                            merged_outf[f"h_r_unwrap_{per}_{cname}"] = (acc, r_edges)
        finally:
            if merged_outf is not None:
                merged_outf.close()
                if mpath is not None and mpath.exists():
                    print(f"[fit-pass2] Wrote compact kZSTD-3 merged validation file {mpath} ({mpath.stat().st_size / 1e6:.1f} MB)")
    finally:
        spooler.close()

    def _write_tof_json(
        path_str: str,
        n_calib: int,
        h_frac: float,
        h_split: dict[str, dict[str, list[int]]],
        p_out: dict[str, Any],
    ) -> None:
        payload = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "grid_n": GRID_N,
            "grid_min_mm": GRID_MIN_MM,
            "grid_max_mm": GRID_MAX_MM,
            "n_calib_events": int(n_calib),
            "n_total_stratified_events": int(n_tot_ev),
            "n_total_entries": int(total_entries),
            "n_blinded_entries": int(total_blinded),
            "holdout_fraction": float(h_frac),
            "holdout_seed": int(holdout_seed),
            "holdout_split": h_split,
            "periods": {p: p_out[p] for p in PERIOD_ORDER if p in p_out},
        }
        out_path = Path(path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[fit-pass2] Wrote {out_path} ({size_kb:.1f} KB, holdout={h_frac:g}) in {time.perf_counter() - t0:.2f}s")

    _write_tof_json(args.output, n_calib_primary, holdout_frac, holdout_split, periods_out)
    if also_split is not None:
        _write_tof_json(holdout_output, n_calib_also, also_holdout_frac, also_split, also_periods_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage T1 scintillator timing calibration fitter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("fit-pass1", help="Fit Pass 1 per-run bcid/triggertime offsets")
    p1.add_argument("--input-dir", required=True)
    p1.add_argument("--manifest", default="AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
    p1.add_argument("--output", default="AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json")
    p1.add_argument("--summary-tsv", default="workbook/stage212_timing_t1/pass1_run_offsets_summary.tsv")
    p1.add_argument("--workers", type=int, default=28)

    p2 = sub.add_parser("fit-pass2", help="Run 5-iteration weighted LOSO calibration for Pass 2")
    p2.add_argument("--input-dir", default="", help="Directory containing Pass 2 per-shard ROOT files")
    p2.add_argument("--input-merged", default="", help="Pre-merged calib_events ROOT file (e.g. pass2_merged_calib_events.root or Vault V2)")
    p2.add_argument("--manifest", default="AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
    p2.add_argument("--ref-offsets", default="AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json")
    p2.add_argument("--output", default="AnalysisZipFramework/config/timing_calib/tof_maps_run3.json")
    p2.add_argument("--merged-calib-events", default="ntuples/timing_stage212/pass2_merged_calib_events.root")
    p2.add_argument("--unwrap-tsv", default="workbook/stage212_timing_t1/pass2_unwrap_audit.tsv")
    p2.add_argument("--holdout-fraction", type=float, default=0.0,
                    help="Fraction of runs per period held out from Pass 2 calibration for independent closure (e.g. 0.25)")
    p2.add_argument("--holdout-seed", type=int, default=20261120)
    p2.add_argument("--also-fit-holdout", type=float, default=0.0,
                    help="Simultaneously fit a run-level holdout split (e.g. 0.25) in the same single ingestion pass")
    p2.add_argument("--holdout-output", default="",
                    help="Output JSON path for the simultaneous holdout fit when --also-fit-holdout > 0")
    p2.add_argument("--workers", type=int, default=28)

    args = parser.parse_args()
    if args.cmd == "fit-pass1":
        cmd_fit_pass1(args)
    else:
        cmd_fit_pass2(args)


if __name__ == "__main__":
    main()
