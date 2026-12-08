#!/usr/bin/env python3
"""
Unit & adversarial verification suite for Stage 222 WP3:
  (a) libtiming_calib_fit.so vs Python _weighted_core_gauss (scipy.optimize.curve_fit)
      across 5,000 synthetic cells covering normal, skewed, low-n_eff, clipped, and
      boundary/adversarial cases (asserts max |Δmu| < 1e-5, max |Δsig| < 1e-5),
      plus CSR OpenMP batch fitter & exact auxiliary medians.
  (b) Static 8-plane CSR cell index exact bit-for-bit parity vs legacy mergesort
      + end-to-end _calibrate_one_period native vs Python A/B parity (max |Δt_bar| < 1e-4 ns).
  (c) validate_timing_closure.py fail-closed zero-leakage verification on mismatched
      train_runs / holdout_runs / holdout_seed / holdout_fraction / overlapping leaks,
      exact skip-refit parity on matched holdout split, and single-pass dual fit
      (--also-fit-holdout + --holdout-output + --input-merged + kZSTD-3).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit
import uproot

SCRIPT_DIR = Path(__file__).resolve().parent
FW_DIR = SCRIPT_DIR.parent
REPO_DIR = FW_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import calibrate_scint_timing as cst  # noqa: E402
import validate_timing_closure as vtc  # noqa: E402


def _ensure_native_lib(tmp_dir: Path, force_compile: bool = False) -> Path:
    """Locate existing libtiming_calib_fit.so or compile it into tmp_dir."""
    if not force_compile:
        lib = cst.load_native_calib_fit_lib()
        if lib is not None:
            info = cst.get_native_calib_fit_info()
            if info["path"]:
                return Path(info["path"])

    src = FW_DIR / "source" / "timing_calib_fit_native.cxx"
    if not src.is_file():
        raise FileNotFoundError(f"Missing C++ source: {src}")
    out_so = tmp_dir / "libtiming_calib_fit.so"
    cmd = [
        "g++", "-O3", "-DNDEBUG", "-std=c++17", "-shared", "-fPIC",
        "-fopenmp", "-fno-math-errno", "-fno-trapping-math",
        "-Wall", "-Wextra",
        str(src), "-o", str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"Failed to compile {src}:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    loaded = cst.load_native_calib_fit_lib(str(out_so), reload=True)
    if loaded is None:
        raise AssertionError(f"Failed to load freshly compiled {out_so}")
    return out_so


def _generate_5000_synthetic_cells(seed: int = 20261208) -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []

    # 1) 1,500 normal Gaussian cells (N in [150, 900], uniform & prescale weights)
    for i in range(1500):
        n = int(rng.integers(150, 900))
        mu = float(rng.uniform(-4.0, 4.0))
        sig = float(rng.uniform(0.08, 1.50))
        v = rng.normal(mu, sig, size=n)
        if i % 3 == 0:
            w = np.ones(n, dtype=np.float64)
        else:
            w = rng.choice([1.0, 2.0, 5.0, 10.0, 25.0], size=n).astype(np.float64)
        cases.append(("normal", v, w))

    # 2) 1,200 skewed / asymmetric radiative-tail cells (N in [150, 900])
    for i in range(1200):
        n = int(rng.integers(150, 900))
        mu = float(rng.uniform(-3.0, 3.0))
        sig = float(rng.uniform(0.12, 0.85))
        f_tail = float(rng.uniform(0.08, 0.35))
        n_tail = int(n * f_tail)
        n_core = n - n_tail
        sign = 1.0 if (i % 2 == 0) else -1.0
        v_core = rng.normal(mu, sig, size=n_core)
        v_tail = mu + sign * rng.exponential(scale=float(rng.uniform(0.6, 2.8)) * sig, size=n_tail)
        v = np.concatenate([v_core, v_tail])
        w = rng.uniform(0.5, 20.0, size=n)
        cases.append(("skewed", v, w))

    # 3) 800 clipped / heavy-outlier cells (bimodal & wide uniform contamination)
    for i in range(800):
        n = int(rng.integers(150, 700))
        mu = float(rng.uniform(-2.5, 2.5))
        sig = float(rng.uniform(0.10, 0.70))
        f_out = float(rng.uniform(0.08, 0.28))
        n_out = int(n * f_out)
        n_core = n - n_out
        v_core = rng.normal(mu, sig, size=n_core)
        if i % 2 == 0:
            v_out = rng.uniform(mu - 12.0, mu + 12.0, size=n_out)
        else:
            v_out = rng.normal(mu + float(rng.choice([-4.5, 4.5])), 0.9, size=n_out)
        v = np.concatenate([v_core, v_out])
        w = rng.uniform(1.0, 15.0, size=n)
        cases.append(("clipped", v, w))

    # 4) 800 low-n_eff & small/medium-N cells (N < 5, 5..24, 25..149, high weight disparity)
    for i in range(800):
        if i < 100:
            n = int(rng.integers(0, 5))
            v = rng.normal(0.0, 0.3, size=n)
            w = np.ones(n, dtype=np.float64)
        elif i < 250:
            n = int(rng.integers(5, 25))
            v = rng.normal(float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.05, 1.2)), size=n)
            w = rng.uniform(0.5, 10.0, size=n)
        elif i < 550:
            n = int(rng.integers(25, 150))
            v = rng.normal(float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.08, 1.0)), size=n)
            w = rng.uniform(0.1, 50.0, size=n)
        else:
            # High N >= 150 with strong prescale weight disparity -> reduced n_eff
            n = int(rng.integers(150, 400))
            v = rng.normal(float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.15, 0.6)), size=n)
            w = np.ones(n, dtype=np.float64)
            hi_idx = rng.choice(n, size=int(rng.integers(25, 60)), replace=False)
            w[hi_idx] = rng.uniform(5.0, 25.0, size=len(hi_idx))
        cases.append(("low_neff", v, w))

    # 5) 700 boundary & adversarial cells
    for i in range(700):
        mode = i % 7
        if mode == 0:
            # Very narrow sigma hitting 0.04 lower bound
            n = int(rng.integers(150, 400))
            v = rng.normal(float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.005, 0.038)), size=n)
            w = rng.uniform(1.0, 5.0, size=n)
        elif mode == 1:
            # Very wide sigma near or above 3.5 upper bound
            n = int(rng.integers(150, 400))
            v = rng.normal(0.0, float(rng.uniform(2.0, 5.0)), size=n)
            w = rng.uniform(1.0, 5.0, size=n)
        elif mode == 2:
            # Tied / quantized discrete values (stressing 3-way quickselect ties)
            n = int(rng.integers(150, 400))
            if i % 14 == 2:
                v = np.full(n, float(rng.uniform(-2.0, 2.0)), dtype=np.float64)
            else:
                v = np.round(rng.normal(0.2, 0.35, size=n) * 10.0) / 10.0
            w = np.ones(n, dtype=np.float64)
        elif mode == 3:
            # NaN / Inf / zero-weight / negative-weight contamination
            n = int(rng.integers(180, 450))
            v = rng.normal(-0.4, 0.32, size=n)
            w = rng.uniform(1.0, 10.0, size=n)
            v[:10] = np.nan
            v[10:15] = np.inf
            v[15:20] = -np.inf
            w[20:30] = 0.0
            w[30:40] = -2.0
            w[40:45] = np.nan
        elif mode == 4:
            # Extreme amplitude scale (tiny 1e-6 or large 1e8 weights)
            n = int(rng.integers(160, 400))
            v = rng.normal(0.7, 0.28, size=n)
            scale = 1e-6 if (i % 14 == 4) else 1e8
            w = rng.uniform(0.5, 2.0, size=n) * scale
        elif mode == 5:
            # Sparse histogram (< 6 populated bins fallback)
            n = 200
            centers = rng.uniform(-0.5, 0.5, size=4)
            v = rng.choice(centers, size=n)
            w = rng.uniform(1.0, 3.0, size=n)
        else:
            # Single mega-weight element stressing quickselect q16/q50/q84 inside same pivot
            n = int(rng.integers(80, 300))
            v = rng.normal(0.0, 0.4, size=n)
            w = np.ones(n, dtype=np.float64)
            w[int(rng.integers(0, n))] = 20.0 * n
        cases.append(("boundary", v, w))

    assert len(cases) == 5000
    return cases


def _weighted_core_gauss_scipy_exact(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """
    Exact-tolerance normalized SciPy curve_fit oracle for _weighted_core_gauss
    (eliminating default curve_fit's unscaled gtol=1e-8 early-stop slack on tiny weights
    and ftol=1e-8 ~2e-5 stopping noise on flat noisy histograms).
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
    med = float(np.interp(0.50 * tot, cw, vs))
    q16 = float(np.interp(0.15865 * tot, cw, vs))
    q84 = float(np.interp(0.84135 * tot, cw, vs))
    mu = med
    sig = max(0.08, min(2.5, 0.5 * (q84 - q16)))
    for n_sig in (3.0, 2.5):
        keep = np.abs(v - mu) <= n_sig * max(sig, 0.12)
        if np.count_nonzero(keep) < 5:
            break
        vk = v[keep]
        wk = w[keep]
        wsum = float(np.sum(wk))
        mu = float(np.sum(wk * vk) / wsum)
        var = float(np.sum(wk * (vk - mu) ** 2) / wsum)
        trunc_fac = 0.9163 if abs(n_sig - 2.5) < 0.1 else 0.9733
        sig = math.sqrt(max(0.04 ** 2, var / trunc_fac))
    if len(v) >= 150:
        lo = mu - 2.6 * sig
        hi = mu + 2.6 * sig
        hist, edges = np.histogram(v, bins=np.linspace(lo, hi, 35), weights=w)
        c = 0.5 * (edges[:-1] + edges[1:])
        pos = hist > 0
        if np.count_nonzero(pos) >= 6:
            ymax = float(np.max(hist))
            if 0.0 < ymax <= 1e14 and 0.04 <= sig <= 3.5:
                try:
                    popt, _ = curve_fit(
                        cst._gauss,
                        c[pos],
                        hist[pos] / ymax,
                        p0=[1.0, mu, sig],
                        bounds=([0.0, lo, 0.04], [1e14 / ymax, hi, 3.5]),
                        ftol=1e-13,
                        xtol=1e-13,
                        gtol=1e-13,
                        maxfev=5000,
                    )
                    mu = float(popt[1])
                    sig = float(popt[2])
                except Exception:
                    pass
    n_eff = float((np.sum(w) ** 2) / max(1e-12, float(np.sum(w ** 2))))
    return mu, sig, n_eff


def test_5000_cells_native_vs_python() -> None:
    cases = _generate_5000_synthetic_cells()
    max_dmu = 0.0
    max_dsig = 0.0
    max_rel_dneff = 0.0
    worst_mu_info = ""
    worst_sig_info = ""

    t0_cc = time.perf_counter()
    cc_results = [cst._weighted_core_gauss_native(v, w) for _, v, w in cases]
    wall_cc = time.perf_counter() - t0_cc

    t0_ex = time.perf_counter()
    ex_results = [_weighted_core_gauss_scipy_exact(v, w) for _, v, w in cases]
    wall_ex = time.perf_counter() - t0_ex

    for idx, ((cat, v, _), (mu_cc, sig_cc, neff_cc), (mu_ex, sig_ex, neff_ex)) in enumerate(
        zip(cases, cc_results, ex_results)
    ):
        dmu = abs(mu_cc - mu_ex)
        dsig = abs(sig_cc - sig_ex)
        rel_neff = abs(neff_cc - neff_ex) / max(1.0, abs(neff_ex))

        if dmu > max_dmu:
            max_dmu = dmu
            worst_mu_info = f"idx={idx} cat={cat} n={len(v)} ex=({mu_ex:.7f},{sig_ex:.7f}) cc=({mu_cc:.7f},{sig_cc:.7f})"
        if dsig > max_dsig:
            max_dsig = dsig
            worst_sig_info = f"idx={idx} cat={cat} n={len(v)} ex=({mu_ex:.7f},{sig_ex:.7f}) cc=({mu_cc:.7f},{sig_cc:.7f})"
        if rel_neff > max_rel_dneff:
            max_rel_dneff = rel_neff

    assert max_dmu < 1e-5, f"max |Δmu| vs exact SciPy = {max_dmu:.3e} >= 1e-5 ({worst_mu_info})"
    assert max_dsig < 1e-5, f"max |Δsig| vs exact SciPy = {max_dsig:.3e} >= 1e-5 ({worst_sig_info})"
    assert max_rel_dneff < 1e-10, f"max rel |Δn_eff| = {max_rel_dneff:.3e} >= 1e-10"

    # Also verify direct agreement & speedup vs default _weighted_core_gauss_python on 500 realistic cells
    real_subset = cases[:500]
    t0_def = time.perf_counter()
    def_results = [cst._weighted_core_gauss_python(v, w) for _, v, w in real_subset]
    wall_def_500 = time.perf_counter() - t0_def
    t0_cc500 = time.perf_counter()
    cc_500 = [cst._weighted_core_gauss_native(v, w) for _, v, w in real_subset]
    wall_cc_500 = time.perf_counter() - t0_cc500
    dmu_def = np.array([abs(a[0] - b[0]) for a, b in zip(cc_500, def_results)])
    dsig_def = np.array([abs(a[1] - b[1]) for a, b in zip(cc_500, def_results)])
    assert float(np.median(dmu_def)) < 1e-6, f"median |Δmu| vs default curve_fit = {np.median(dmu_def):.3e}"
    assert float(np.max(dmu_def)) < 1e-4, f"max |Δmu| vs default curve_fit = {np.max(dmu_def):.3e}"
    assert float(np.max(dsig_def)) < 1e-4, f"max |Δsig| vs default curve_fit = {np.max(dsig_def):.3e}"

    # Also verify CSR batch fitter with sel_mask, min_hits=25, and aux1/aux2 medians on 144 cells
    rng = np.random.default_rng(20261209)
    n_cells = cst.GRID_N * cst.GRID_N
    n_ev = 65000
    cells = rng.integers(0, n_cells, size=n_ev, dtype=np.int32)
    # Leave some cells empty and some sparse (< 25)
    cells[cells == 0] = 1
    sel_mask = rng.random(n_ev) < 0.85
    sel_mask[cells == 2] = False
    c3_idx = np.flatnonzero(cells == 3)
    sel_mask[c3_idx[:12]] = True
    sel_mask[c3_idx[12:]] = False  # exactly 12 hits (< 25)

    vals = rng.normal(0.0, 0.35, size=n_ev) + 0.01 * (cells - 72)
    weights = rng.choice([1.0, 2.0, 5.0], size=n_ev).astype(np.float64)
    aux1 = rng.uniform(0.01, 0.25, size=n_ev)
    aux2 = rng.uniform(40.0, 160.0, size=n_ev)

    plane_cell = cells[:, None]
    plane_valid = np.ones((n_ev, 1), dtype=bool)
    is_c0 = np.ones(n_ev, dtype=bool)
    ord_l, off_l = cst.build_plane_csr_indices(plane_cell, plane_valid, is_c0, n_cells=n_cells, use_native=True)

    t0_bc = time.perf_counter()
    mu_c, sg_c, ne_c, cnt_c, m1_c, m2_c = cst._fit_cells_csr_batch(
        vals, weights, sel_mask, ord_l[0], off_l[0], n_cells=n_cells, min_hits=25,
        aux1=aux1, aux2=aux2, use_native=True,
    )
    wall_bc = time.perf_counter() - t0_bc

    t0_bp = time.perf_counter()
    mu_p, sg_p, ne_p, cnt_p, m1_p, m2_p = cst._fit_cells_csr_batch(
        vals, weights, sel_mask, ord_l[0], off_l[0], n_cells=n_cells, min_hits=25,
        aux1=aux1, aux2=aux2, use_native=False,
    )
    wall_bp = time.perf_counter() - t0_bp

    assert np.array_equal(cnt_c, cnt_p), "CSR batch counts mismatch!"
    assert cnt_c[0] == 0 and cnt_c[2] == 0 and cnt_c[3] == min(12, len(c3_idx))
    ok = cnt_c >= 25
    assert int(np.count_nonzero(ok)) >= 135
    b_dmu = float(np.max(np.abs(mu_c[ok] - mu_p[ok])))
    b_dsig = float(np.max(np.abs(sg_c[ok] - sg_p[ok])))
    b_dm1 = float(np.max(np.abs(m1_c[ok] - m1_p[ok])))
    b_dm2 = float(np.max(np.abs(m2_c[ok] - m2_p[ok])))
    assert b_dmu < 5e-5, f"CSR batch max |Δmu| = {b_dmu:.3e}"
    assert b_dsig < 5e-5, f"CSR batch max |Δsig| = {b_dsig:.3e}"
    assert b_dm1 < 1e-12, f"CSR batch aux1 median mismatch: {b_dm1:.3e}"
    assert b_dm2 < 1e-12, f"CSR batch aux2 median mismatch: {b_dm2:.3e}"

    print(
        f"[PASS] (a) 5,000 synthetic cells + 144-cell CSR batch parity: "
        f"exact-SciPy max |Δmu|={max_dmu:.3e}, max |Δsig|={max_dsig:.3e} | "
        f"default-SciPy(500) med |Δmu|={float(np.median(dmu_def)):.3e}, max={float(np.max(dmu_def)):.3e} | "
        f"1-core speedup: single={wall_def_500/max(wall_cc_500,1e-9):.1f}x ({wall_cc/5000*1e6:.1f} us/cell vs {wall_ex/5000*1e6:.0f} us/cell), "
        f"CSR-batch={wall_bp/max(wall_bc,1e-9):.1f}x ({wall_bc*1e3:.2f} ms vs {wall_bp*1e3:.1f} ms) | "
        f"batch max |Δmu|={b_dmu:.3e}, max |Δmed|={max(b_dm1, b_dm2):.3e}"
    )


def _make_synthetic_pass2_events(
    runs_by_period: dict[str, list[int]],
    n_per_run: int = 2000,
    seed: int = 20261210,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    all_runs: list[int] = []
    for rlist in runs_by_period.values():
        all_runs.extend(rlist)
    n_tot = len(all_runs) * n_per_run
    run_arr = np.repeat(np.array(all_runs, dtype=np.int32), n_per_run)
    evid_arr = np.tile(np.arange(n_per_run, dtype=np.uint64), len(all_runs))

    trk_x = rng.uniform(-115.0, 115.0, size=(n_tot, 8)).astype(np.float32)
    trk_y = rng.uniform(-115.0, 115.0, size=(n_tot, 8)).astype(np.float32)
    true_sig = np.array([0.53, 0.54, 0.23, 0.23, 0.23, 0.24, 0.35, 0.35, 0.28, 0.28, 0.32, 0.33, 0.28, 0.29])
    true_slope_x = np.array([0.002, -0.002, 0.001, 0.001, -0.001, 0.001, 0.0, 0.0, 0.002, -0.002, 0.001, -0.001, 0.001, -0.001])
    true_slope_y = np.array([-0.003, -0.003, -0.002, -0.002, -0.002, -0.002, 0.0, 0.0, -0.002, -0.002, -0.002, -0.002, 0.0, 0.0])

    t_common = rng.normal(-0.12, 0.30, size=n_tot)
    t2 = np.zeros((n_tot, len(cst.CHANNELS)), dtype=np.float32)
    q_raw = rng.uniform(65.0, 140.0, size=(n_tot, len(cst.CHANNELS))).astype(np.float32)
    q_raw[:, 8:12] = rng.uniform(3.6, 9.0, size=(n_tot, 4)).astype(np.float32)

    # Mark 10% as cat1 low-charge events
    is_cat1 = (rng.random(n_tot) < 0.10).astype(np.uint8)
    is_cat0 = (1 - is_cat1).astype(np.uint8)
    c1_m = is_cat1 == 1
    q_raw[c1_m, :8] = rng.uniform(15.0, 62.0, size=(int(np.count_nonzero(c1_m)), 8)).astype(np.float32)
    q_raw[c1_m, 12:] = rng.uniform(15.0, 62.0, size=(int(np.count_nonzero(c1_m)), 2)).astype(np.float32)
    q_raw[c1_m, 8:12] = rng.uniform(0.7, 3.4, size=(int(np.count_nonzero(c1_m)), 4)).astype(np.float32)

    for c_idx in range(len(cst.CHANNELS)):
        p_idx = cst.CHANNEL_PLANE_IDX[c_idx]
        t_off = (
            true_slope_x[c_idx] * trk_x[:, p_idx]
            + true_slope_y[c_idx] * trk_y[:, p_idx]
            + 0.04 * (c_idx - 5)
        )
        t2[:, c_idx] = (t_common + t_off + rng.normal(0.0, true_sig[c_idx], size=n_tot)).astype(np.float32)

    all_bits = np.uint16((1 << len(cst.CHANNELS)) - 1)
    above_mip = np.zeros(n_tot, dtype=np.uint16)
    for c_idx, cname in enumerate(cst.CHANNELS):
        above_mip |= np.where(q_raw[:, c_idx] > cst.MIP_THRESHOLDS[cname], np.uint16(1 << c_idx), np.uint16(0))

    return {
        "run": run_arr,
        "eventID": evid_arr,
        "is_cat0": is_cat0,
        "is_cat1": is_cat1,
        "is_cat2": np.zeros(n_tot, dtype=np.uint8),
        "is_cat3": np.zeros(n_tot, dtype=np.uint8),
        "w0": np.ones(n_tot, dtype=np.float32),
        "w1": np.ones(n_tot, dtype=np.float32),
        "valid_mask": np.full(n_tot, all_bits, dtype=np.uint16),
        "above_mip_mask": above_mip,
        "dig2_mask": np.zeros(n_tot, dtype=np.uint16),
        "d12_trig_mm": np.zeros(n_tot, dtype=np.float32),
        "t2": t2,
        "q_raw": q_raw,
        "trk_x": trk_x,
        "trk_y": trk_y,
    }


def test_csr_index_and_period_calibration_parity() -> None:
    # 1) Exact CSR bit-parity vs legacy mergesort + np.unique across all 8 planes
    rng = np.random.default_rng(20261211)
    n_ev = 50000
    n_cells = cst.GRID_N * cst.GRID_N
    plane_cell = rng.integers(-1, n_cells + 1, size=(n_ev, 8), dtype=np.int16)
    plane_valid = (plane_cell >= 0) & (plane_cell < n_cells) & (rng.random((n_ev, 8)) < 0.92)
    is_c0 = rng.random(n_ev) < 0.85

    ord_cc, off_cc = cst.build_plane_csr_indices(plane_cell, plane_valid, is_c0, n_cells=n_cells, use_native=True)
    ord_py, off_py = cst.build_plane_csr_indices(plane_cell, plane_valid, is_c0, n_cells=n_cells, use_native=False)

    for p in range(8):
        assert np.array_equal(ord_cc[p], ord_py[p]), f"Plane {p} native vs NumPy CSR order mismatch!"
        assert np.array_equal(off_cc[p], off_py[p]), f"Plane {p} native vs NumPy CSR offsets mismatch!"

        # Compare against legacy mergesort + np.unique on a channel selection mask
        sel_ch = is_c0 & plane_valid[:, p] & (rng.random(n_ev) < 0.78)
        idx_sel = np.where(sel_ch)[0]
        cells_sel = plane_cell[idx_sel, p]
        order_leg = np.argsort(cells_sel, kind="mergesort")
        cells_sorted = cells_sel[order_leg]
        idx_sorted = idx_sel[order_leg]
        u_cells, starts, counts = np.unique(cells_sorted, return_index=True, return_counts=True)
        leg_map = {int(uc): idx_sorted[st: st + cnt] for uc, st, cnt in zip(u_cells, starts, counts)}

        for uc in range(n_cells):
            p0 = int(off_cc[p][uc])
            p1 = int(off_cc[p][uc + 1])
            slice_ids = ord_cc[p][p0:p1]
            csr_ids = slice_ids[sel_ch[slice_ids]]
            exp_ids = leg_map.get(uc, np.empty(0, dtype=np.int64))
            assert np.array_equal(csr_ids, exp_ids), f"Plane {p} cell {uc} CSR vs legacy mergesort mismatch!"

    # 2) End-to-end _calibrate_one_period native vs exact-SciPy Python fallback parity
    ev = _make_synthetic_pass2_events({"2024_CaloNu": list(range(16001, 16005))}, n_per_run=4000, seed=20261212)
    t0_cal_cc = time.perf_counter()
    _, pmap_cc = cst._calibrate_one_period("2024_CaloNu", ev, use_native=True)
    wall_cal_cc = time.perf_counter() - t0_cal_cc

    orig_py_cg = cst._weighted_core_gauss_python
    cst._weighted_core_gauss_python = _weighted_core_gauss_scipy_exact
    try:
        t0_cal_py = time.perf_counter()
        _, pmap_py = cst._calibrate_one_period("2024_CaloNu", ev, use_native=False)
        wall_cal_py = time.perf_counter() - t0_cal_py
    finally:
        cst._weighted_core_gauss_python = orig_py_cg

    max_dtb = 0.0
    max_dsg = 0.0
    for cname, cd_cc in pmap_cc["channels"].items():
        cd_py = pmap_py["channels"][cname]
        dtb = float(np.max(np.abs(np.asarray(cd_cc["t_bar"]) - np.asarray(cd_py["t_bar"]))))
        dsg = float(np.max(np.abs(np.asarray(cd_cc["sigma_2d"]) - np.asarray(cd_py["sigma_2d"]))))
        max_dtb = max(max_dtb, dtb)
        max_dsg = max(max_dsg, dsg)
        assert cd_cc["has_power_law"] == cd_py["has_power_law"], f"{cname} has_power_law mismatch!"

    assert max_dtb <= 1e-4 + 1e-9, f"End-to-end max |Δt_bar| = {max_dtb:.3e} > 1e-4 ns (1 rounded ULP)"
    assert max_dsg <= 2e-4 + 1e-9, f"End-to-end max |Δsigma_2d| = {max_dsg:.3e} > 2e-4 ns"
    print(
        f"[PASS] (b) 8-plane CSR exact bit-parity vs legacy mergesort & "
        f"_calibrate_one_period parity: max |Δt_bar|={max_dtb:.3e} ns, max |Δsigma_2d|={max_dsg:.3e} ns "
        f"(1-core wall: native={wall_cal_cc:.2f}s vs Python={wall_cal_py:.2f}s, {wall_cal_py/max(wall_cal_cc,1e-9):.1f}x)"
    )


def test_period_event_spooler_disk_spill_and_cleanup() -> None:
    """Verify _PeriodEventSpooler disk-spill, mixed disk+RAM pop_period bit-parity, and exception cleanup."""
    rng = np.random.default_rng(20261214)
    # 3 periods: 2023 (pid=1), 2024_CaloNu (pid=3), 2025 (pid=5)
    run_pools = {1: [12001, 12002], 3: [16001, 16002], 5: [20001, 20002]}
    expected_by_pid: dict[int, list[dict[str, np.ndarray]]] = {1: [], 3: [], 5: []}

    sp = cst._PeriodEventSpooler(flush_rows_per_period=500, max_total_ram_rows=800)
    spool_root = sp._root
    try:
        # Feed 9 chunks: mix of single-period and multi-period chunks totaling ~3,600 rows
        for cid in range(9):
            if cid % 3 == 0:
                # Multi-period mixed chunk
                n_c = 450
                pids_c = rng.choice([1, 3, 5], size=n_c)
                runs_c = np.array([rng.choice(run_pools[int(p)]) for p in pids_c], dtype=np.int32)
            else:
                # Single-period chunk (fast path)
                p_single = [1, 3, 5][cid % 3]
                n_c = 380
                runs_c = rng.choice(run_pools[p_single], size=n_c).astype(np.int32)

            chunk = {
                "run": runs_c,
                "eventID": np.arange(cid * 1000, cid * 1000 + len(runs_c), dtype=np.uint64),
                "valid_mask": rng.integers(0, 16384, size=len(runs_c), dtype=np.uint16),
                "t2": rng.normal(0.0, 0.4, size=(len(runs_c), len(cst.CHANNELS))).astype(np.float32),
                "trk_x": rng.uniform(-120.0, 120.0, size=(len(runs_c), 8)).astype(np.float32),
            }
            sp.add_chunk(chunk)

            p_vec = cst.period_id_for_run_vec(runs_c)
            for pid in (1, 3, 5):
                m = p_vec == pid
                if np.any(m):
                    expected_by_pid[pid].append({k: v[m] for k, v in chunk.items()})

        # Confirm disk spill actually happened (at least one period has disk_rows > 0 AND mixed ram_rows > 0)
        total_disk = sum(sp._disk_rows)
        assert total_disk >= 1000, f"Expected disk spill >= 1000 rows, got {total_disk}"

        # Pop each period and verify bit-exact equality & immediate .bin file deletion
        for pid in range(len(cst.PERIOD_ORDER)):
            got = sp.pop_period(pid)
            if pid not in expected_by_pid or not expected_by_pid[pid]:
                assert got is None
                continue
            assert got is not None
            exp_cat = {
                k: np.concatenate([c[k] for c in expected_by_pid[pid]], axis=0)
                for k in got.keys()
            }
            for k, arr_exp in exp_cat.items():
                assert got[k].dtype == arr_exp.dtype, f"pid={pid} branch={k} dtype mismatch"
                assert np.array_equal(got[k], arr_exp), f"pid={pid} branch={k} bit-parity mismatch"
            for k in got.keys():
                assert not (spool_root / f"p{pid}_{k}.bin").exists(), f"Spool bin not unlinked for pid={pid} {k}"
    finally:
        sp.close()
    assert not spool_root.exists(), "Spooler temp dir was not cleaned up on close()"

    # Verify temp-dir cleanup when an exception aborts mid-ingestion
    sp2 = cst._PeriodEventSpooler(flush_rows_per_period=100, max_total_ram_rows=150)
    sp2_root = sp2._root
    caught = False
    try:
        try:
            sp2.add_chunk({
                "run": np.full(250, 16001, dtype=np.int32),
                "eventID": np.arange(250, dtype=np.uint64),
            })
            assert sp2._disk_rows[3] == 250
            raise RuntimeError("simulated mid-ingestion crash")
        finally:
            sp2.close()
    except RuntimeError:
        caught = True
    assert caught and not sp2_root.exists(), "Spooler temp dir leaked after exception!"
    print(f"[PASS] (b2) _PeriodEventSpooler disk-spill ({total_disk} rows spilled), mixed disk+RAM parity & exception cleanup verified")


def test_validate_holdout_fail_closed_and_single_pass_dual_fit() -> None:
    runs_by_period = {
        "2024_CaloNu": list(range(16001, 16009)),  # 8 runs -> 6 train / 2 holdout
        "2025": list(range(20001, 20009)),         # 8 runs -> 6 train / 2 holdout
    }
    ev = _make_synthetic_pass2_events(runs_by_period, n_per_run=1500, seed=20261213)
    expected_split = cst.split_runs_train_holdout(ev["run"], holdout_fraction=0.25, seed=20261120)

    # 1) Test single-pass streaming cmd_fit_pass2 with --also-fit-holdout + --holdout-output + kZSTD-3 merged ROOT
    with tempfile.TemporaryDirectory(prefix="wp3_dual_fit_test_") as td:
        tdir = Path(td)
        shard_dir = tdir / "shards"
        shard_dir.mkdir()

        # Write 4 shards (deliberately scrambled order across shards to verify canonical (run, eventID) sorting)
        all_runs = runs_by_period["2024_CaloNu"] + runs_by_period["2025"]
        manifest = {"runs": {str(r): {"period": cst.period_for_run(r)} for r in all_runs}}
        manifest_path = tdir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))

        shard_groups = [
            all_runs[12:16],
            all_runs[0:4],
            all_runs[8:12],
            all_runs[4:8],
        ]
        for s_idx, grp in enumerate(shard_groups):
            m_s = np.isin(ev["run"], grp)
            sub = {k: v[m_s] for k, v in ev.items()}
            # Reverse order within shard to test canonical sort
            sub = {k: v[::-1] for k, v in sub.items()}
            with uproot.recreate(str(shard_dir / f"shard_{s_idx:02d}.root")) as sf:
                sf["calib_events"] = sub
                sf["pass2_summary"] = {
                    "run": np.array(grp, dtype=np.int32),
                    "period": np.array([cst.period_for_run(r) for r in grp]),
                    "n_total": np.full(len(grp), 1500, dtype=np.uint64),
                    "n_grl_fail": np.zeros(len(grp), dtype=np.uint64),
                    "n_non_colliding": np.zeros(len(grp), dtype=np.uint64),
                    "n_blinded": np.zeros(len(grp), dtype=np.uint64),
                    "n_clean_1trk": np.full(len(grp), 1500, dtype=np.uint64),
                    "n_clean_2trk": np.zeros(len(grp), dtype=np.uint64),
                    "n_clean_3trk": np.zeros(len(grp), dtype=np.uint64),
                    "ch_n_unwrap_pass": np.full((len(grp), len(cst.CHANNELS)), 1500, dtype=np.int64),
                    "ch_n_unwrap_fail": np.zeros((len(grp), len(cst.CHANNELS)), dtype=np.int64),
                    "anchor_counts": np.zeros((len(grp), len(cst.CHANNELS)), dtype=np.int64),
                }

        full_json_path = tdir / "tof_maps_full.json"
        hold_json_path = tdir / "tof_maps_holdout75.json"
        merged_root_path = tdir / "merged_calib_events.root"
        unwrap_tsv_path = tdir / "unwrap_audit.tsv"

        args_dual = argparse.Namespace(
            input_dir=str(shard_dir),
            input_merged="",
            manifest=str(manifest_path),
            ref_offsets="",
            output=str(full_json_path),
            merged_calib_events=str(merged_root_path),
            unwrap_tsv=str(unwrap_tsv_path),
            holdout_fraction=0.0,
            holdout_seed=20261120,
            also_fit_holdout=0.25,
            holdout_output=str(hold_json_path),
            workers=1,
        )
        cst.cmd_fit_pass2(args_dual)

        assert full_json_path.is_file() and hold_json_path.is_file() and merged_root_path.is_file()
        full_json = json.loads(full_json_path.read_text())
        hold_json = json.loads(hold_json_path.read_text())
        assert full_json["holdout_fraction"] == 0.0
        assert abs(hold_json["holdout_fraction"] - 0.25) < 1e-12
        assert hold_json["holdout_seed"] == 20261120
        assert hold_json["holdout_split"] == expected_split

        # Verify merged ROOT file is readable and canonically sorted by (run, eventID)
        with uproot.open(str(merged_root_path)) as mf:
            mr = mf["calib_events"]["run"].array(library="np")
            me = mf["calib_events"]["eventID"].array(library="np")
            assert len(mr) == len(ev["run"])
            assert np.all((mr[:-1] < mr[1:]) | ((mr[:-1] == mr[1:]) & (me[:-1] <= me[1:])))

        # Verify --input-merged produces identical full maps
        from_merged_json_path = tdir / "tof_maps_from_merged.json"
        args_merged = argparse.Namespace(
            input_dir="",
            input_merged=str(merged_root_path),
            manifest=str(manifest_path),
            ref_offsets="",
            output=str(from_merged_json_path),
            merged_calib_events="",
            unwrap_tsv="",
            holdout_fraction=0.0,
            holdout_seed=20261120,
            also_fit_holdout=0.0,
            holdout_output="",
            workers=1,
        )
        cst.cmd_fit_pass2(args_merged)
        from_merged_json = json.loads(from_merged_json_path.read_text())
        for per in ("2024_CaloNu", "2025"):
            for cname, cd1 in full_json["periods"][per]["channels"].items():
                cd2 = from_merged_json["periods"][per]["channels"][cname]
                assert np.max(np.abs(np.asarray(cd1["t_bar"]) - np.asarray(cd2["t_bar"]))) < 1e-12

    # 2) Reference holdout validation via refit vs matched prebuilt holdout JSON (must SKIP _calibrate_one_period!)
    ref_hold = vtc.run_independent_run_holdout_validation(
        ev, holdout_fraction=0.25, holdout_seed=20261120, min_events=50
    )
    assert ref_hold["holdout_maps_source"] == "refit_from_events"

    orig_cal = vtc._calibrate_one_period

    def _forbid_refit(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("_calibrate_one_period MUST NOT be called when valid prebuilt holdout JSON is supplied!")

    vtc._calibrate_one_period = _forbid_refit
    try:
        fast_hold = vtc.run_independent_run_holdout_validation(
            ev,
            holdout_fraction=0.25,
            holdout_seed=20261120,
            min_events=50,
            holdout_tof_json=hold_json,
            strict_holdout_tof=True,
        )
    finally:
        vtc._calibrate_one_period = orig_cal

    assert fast_hold["holdout_maps_source"] == "prebuilt_verified"
    assert fast_hold["n_train_runs"] == ref_hold["n_train_runs"]
    assert fast_hold["n_holdout_runs"] == ref_hold["n_holdout_runs"]
    assert fast_hold["n_holdout_events"] == ref_hold["n_holdout_events"]
    assert abs(fast_hold["max_abs_holdout_mu_ns"] - ref_hold["max_abs_holdout_mu_ns"]) < 1e-4
    assert len(fast_hold["rows"]) == len(ref_hold["rows"])
    for r1, r2 in zip(fast_hold["rows"], ref_hold["rows"]):
        assert r1["period"] == r2["period"] and r1["channel"] == r2["channel"]
        assert abs(float(r1["cal_mu_ns"]) - float(r2["cal_mu_ns"])) < 1e-4

    # 3) FAIL-CLOSED adversarial assertions on tampered holdout JSONs
    def _assert_fail_closed(bad_json: dict[str, Any], label: str) -> None:
        try:
            vtc.run_independent_run_holdout_validation(
                ev,
                holdout_fraction=0.25,
                holdout_seed=20261120,
                min_events=50,
                holdout_tof_json=bad_json,
                strict_holdout_tof=True,
            )
        except (AssertionError, ValueError):
            return
        raise AssertionError(f"FAIL-CLOSED VIOLATION: tampered case '{label}' was NOT rejected!")

    # Tamper 1: mismatched holdout_seed
    bad_seed = copy.deepcopy(hold_json)
    bad_seed["holdout_seed"] = 99999999
    _assert_fail_closed(bad_seed, "mismatched_holdout_seed")

    # Tamper 2: mismatched holdout_fraction
    bad_frac = copy.deepcopy(hold_json)
    bad_frac["holdout_fraction"] = 0.20
    _assert_fail_closed(bad_frac, "mismatched_holdout_fraction")

    # Tamper 3: 1 run swapped between train_runs and holdout_runs
    bad_swap = copy.deepcopy(hold_json)
    r_tr = bad_swap["holdout_split"]["2025"]["train_runs"].pop(0)
    r_ho = bad_swap["holdout_split"]["2025"]["holdout_runs"].pop(0)
    bad_swap["holdout_split"]["2025"]["train_runs"].append(r_ho)
    bad_swap["holdout_split"]["2025"]["holdout_runs"].append(r_tr)
    _assert_fail_closed(bad_swap, "swapped_train_holdout_run")

    # Tamper 4: overlapping leak (same run in both train_runs and holdout_runs!)
    bad_leak = copy.deepcopy(hold_json)
    leaked_run = bad_leak["holdout_split"]["2024_CaloNu"]["holdout_runs"][0]
    bad_leak["holdout_split"]["2024_CaloNu"]["train_runs"].append(leaked_run)
    _assert_fail_closed(bad_leak, "overlapping_train_holdout_leak")

    # Tamper 5: missing period in holdout_split
    bad_per = copy.deepcopy(hold_json)
    del bad_per["holdout_split"]["2025"]
    _assert_fail_closed(bad_per, "missing_period")

    # Tamper 6: 100% map (holdout_fraction=0.0) MUST fail closed when strict_holdout_tof=True,
    # and fall back cleanly to refit when strict_holdout_tof=False!
    _assert_fail_closed(full_json, "full_100pct_map_strict")
    fallback_hold = vtc.run_independent_run_holdout_validation(
        ev,
        holdout_fraction=0.25,
        holdout_seed=20261120,
        min_events=50,
        holdout_tof_json=full_json,
        strict_holdout_tof=False,
    )
    assert fallback_hold["holdout_maps_source"] == "refit_from_events"

    print(
        "[PASS] (c) validate_timing_closure fail-closed zero-leakage assertions (6/6 rejected), "
        "skip-refit exact parity, fallback on 100% map, and single-pass dual fit + --input-merged verified"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 222 WP3 timing calibration fast-fitter unit tests")
    parser.add_argument("--compile-temp", action="store_true", help="Compile timing_calib_fit_native.cxx into a temp dir")
    args = parser.parse_args()

    # Enforce single-core execution when running locally unless user explicitly set OMP_NUM_THREADS
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    with tempfile.TemporaryDirectory(prefix="wp3_native_so_") as td:
        so_path = _ensure_native_lib(Path(td), force_compile=args.compile_temp)
        print(f"[INFO] Loaded native library: {so_path} ({cst.get_native_calib_fit_info()})")
        test_5000_cells_native_vs_python()
        test_csr_index_and_period_calibration_parity()
        test_period_event_spooler_disk_spill_and_cleanup()
        test_validate_holdout_fail_closed_and_single_pass_dual_fit()
    print("[ALL PASS] Stage 222 WP3 unit & adversarial verification suite succeeded.")


if __name__ == "__main__":
    main()
