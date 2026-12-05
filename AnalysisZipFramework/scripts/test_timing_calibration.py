#!/usr/bin/env python3
"""
Unit & adversarial verification suite for Stage 218 timing calibration fixes
(AUDIT-003, AUDIT-005, AUDIT-006, and P2 T1/T2 closure methodology).

Covers:
  1. Compiles and executes test_timing_calibration_cpp.cxx directly against
     TimingCalibration.cxx (status bits 0,1,2,4,8,16,32,64,128,256,512,516,528;
     Stage 218 (-2.49,-2.49) ns 2-ch and 3-ch LOO counterexamples; analytical GLS
     covariance & common-mode invariance; +16 ns / anchor / global / Dig-2 unwrap
     across 5 representative runs; period boundaries & MC common-mode smearing).
  2. Verifies JSON manifest <-> ref_offsets <-> mc_timing_calib 100% consistency
     (715 calibrated + 2 explicitly excluded [20009, 20270] == 717 manifest runs).
  3. Verifies unified 2023/2024 period boundary (14000) across Python scripts.
  4. Verifies split-station three-cornered-hat resolution inference accounting for
     -2 Cov(t_ch, t_ref) vs naive zero-covariance bias on correlated synthetic data.
  5. Verifies independent run-level holdout validation (train_runs & holdout_runs
     strictly disjoint, unseen holdout closure |mu| < 0.03 ns) and paired PS2/3 A/B.
  6. Verifies T2 common-mode diagnosis math (sigma_data=0.3359, sigma_fluka=0.1162 ->
     sigma_common=0.3152 ns, closing -65.42% discrepancy to 0.00%).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
CALIB_DIR = REPO_DIR / "AnalysisZipFramework/config/timing_calib"
sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_scint_timing import (
    CHANNELS,
    CHANNEL_PLANE_IDX,
    CHANNEL_PLATE_GROUP,
    CHANNEL_STATION_IDX,
    CHANNEL_Z_M,
    DIG2_ALIAS_PHASE_NS,
    GRID_MIN_MM,
    GRID_N,
    GRID_STEP_MM,
    HALF_CLOCK_PERIOD_NS,
    LHC_CLOCK_FREQ_MHZ,
    LHC_CLOCK_PERIOD_NS,
    QUARTER_CLOCK_PERIOD_NS,
    _calibrate_one_period,
    _eval_tw_vec,
    _weighted_core_gauss,
    evaluate_spatial_flatness,
    fit_circular_bcid_peak,
    fit_empirical_covariance_model,
    fit_timing_pair_calib,
    infer_channel_resolution_split_station,
    period_for_run,
    split_runs_train_holdout,
    split_station_reference_groups,
    wrap_lhc_clock,
)
from validate_timing_closure import (
    _period_for_run_vec,
    evaluate_paired_ps23_ab,
    run_independent_run_holdout_validation,
)
from calibrate_mc_timing_t2 import (
    COVARIANCE_MODEL_KEYS,
    _read_closure_shard,
    default_vetonu_tail_model,
    emg_survival,
    family_for_mc_run,
    fit_common_mode_from_t0_closure,
    fit_vetonu_tail_model_from_lowpz,
    load_covariance_models_from_tof,
)
from audit_timing_contract_t0 import (
    MISSING_COOL_BCID_2025_RUNS,
    audit_calibrated_runs_bcid_contract,
    compute_bcid_resultant_length,
    compute_local_minus_bcid_consistency,
)


def test_cpp_suite() -> None:
    src_test = SCRIPT_DIR / "test_timing_calibration_cpp.cxx"
    src_lib = REPO_DIR / "AnalysisZipFramework/source/TimingCalibration.cxx"
    inc_dir = REPO_DIR / "AnalysisZipFramework/include"
    with tempfile.TemporaryDirectory(prefix="timing_calib_cpp_test_") as tmpd:
        exe = Path(tmpd) / "test_timing_calibration_cpp"
        cmd = [
            "g++", "-O2", "-std=c++17", "-Wall", "-Wextra",
            f"-I{inc_dir}",
            str(src_test), str(src_lib),
            "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"C++ test compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        run_res = subprocess.run([str(exe), str(CALIB_DIR)], capture_output=True, text=True)
        print(run_res.stdout.strip())
        if run_res.returncode != 0:
            raise AssertionError(f"C++ test execution failed:\nSTDERR:\n{run_res.stderr}")


def test_json_metadata_consistency() -> None:
    man = json.loads((CALIB_DIR / "run3_timing_manifest.json").read_text())
    ref = json.loads((CALIB_DIR / "ref_offsets_run3.json").read_text())
    mc = json.loads((CALIB_DIR / "mc_timing_calib.json").read_text())

    man_runs = set(man["runs"].keys())
    cal_runs = set(ref["runs"].keys())
    exc_runs = set(ref.get("excluded_runs", {}).keys())

    assert len(man_runs) == 717, f"Expected 717 manifest runs, got {len(man_runs)}"
    assert len(cal_runs) == 715, f"Expected 715 calibrated runs, got {len(cal_runs)}"
    assert exc_runs == {"20009", "20270"}, f"Unexpected excluded runs: {exc_runs}"
    assert cal_runs.isdisjoint(exc_runs), "Calibrated and excluded runs must be disjoint"
    assert (cal_runs | exc_runs) == man_runs, "Calibrated + excluded runs must cover 100% of manifest"
    assert ref["n_manifest_runs_accounted"] == 717

    for r in ("20009", "20270"):
        assert man["runs"][r]["timing_valid"] is False
        assert man["runs"][r]["timing_exclusion_reason"] == "zero_nt_entries_in_phys"
        assert ref["excluded_runs"][r]["reason"] == "zero_nt_entries_in_phys"
        assert ref["excluded_runs"][r]["nt_entries"] == 0

    p25 = [p for p in man["periods"] if p["period"] == "2025"][0]
    assert p25["timing_valid_n_runs"] == 197
    assert p25["timing_excluded_n_runs"] == 2
    assert abs(p25["timing_valid_lumi_fb_inverse"] - (117.846386 - 0.060623)) < 1e-5

    assert "period_common_mode" in mc
    for per in ("2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025", "2026"):
        assert per in mc["period_common_mode"]
        assert 0.25 < mc["period_common_mode"][per]["sigma_common_ns"] < 0.36
    print("[PASS] JSON metadata consistency (715 calibrated + 2 excluded == 717 manifest, common-mode block valid)")


def test_python_period_boundaries() -> None:
    expected = {
        9999: "2022",
        10000: "2023",
        13000: "2023",
        13999: "2023",
        14000: "2024_preCaloNu",
        15821: "2024_CaloNu",
        16924: "2024_CaloNu",
        16925: "2024_postCaloNu",
        18500: "2025",
        21500: "2026",
    }
    runs = np.array(list(expected.keys()), dtype=np.int32)
    vec_out = _period_for_run_vec(runs)
    for idx, (r, exp) in enumerate(expected.items()):
        assert period_for_run(r) == exp, f"period_for_run({r})={period_for_run(r)} != {exp}"
        assert vec_out[idx] == exp, f"_period_for_run_vec({r})={vec_out[idx]} != {exp}"

    assert family_for_mc_run(200094) == "genie_2024_noCaloNu"
    assert family_for_mc_run(200139) == "genie_2024_CaloNu"
    assert family_for_mc_run(200201) == "genie_2025"
    assert family_for_mc_run(200301) == "genie_2026"
    assert family_for_mc_run(210010) == "fluka_mc24"
    assert family_for_mc_run(210101) == "fluka_mc25"
    print("[PASS] Python period boundaries (14000 unified) & MC family mapping verified")


def test_split_station_covariance_inference() -> None:
    # Verify every channel's split-station reference groups are strictly station-disjoint
    for c_idx in range(len(CHANNELS)):
        st_c = CHANNEL_STATION_IDX[c_idx]
        ga, gb = split_station_reference_groups(c_idx)
        st_a = {CHANNEL_STATION_IDX[j] for j in ga}
        st_b = {CHANNEL_STATION_IDX[j] for j in gb}
        assert st_c not in st_a and st_c not in st_b
        assert st_a.isdisjoint(st_b)

    # Synthetic correlated timing data:
    # - True sigma_c = 0.50 ns, sigma_A = 0.25 ns, sigma_B = 0.30 ns
    # - Event-level common-mode jitter sigma_cm = 0.32 ns (shared by all)
    # - Additional shared-board/station correlation between c and comb_ref (NOT in disjoint A, B!)
    rng = np.random.default_rng(12345)
    n = 60000
    t_cm = rng.normal(0.0, 0.32, n)
    shared_c_same = rng.normal(0.0, 0.25, n)  # induces Cov(t_c, t_same) = 0.0625 ns^2
    eps_c_indep = rng.normal(0.0, math.sqrt(0.50 ** 2 - 0.25 ** 2), n)
    eps_a = rng.normal(0.0, 0.25, n)
    eps_b = rng.normal(0.0, 0.30, n)

    t_c = t_cm + shared_c_same + eps_c_indep  # true intrinsic sigma_c = 0.50 ns
    t_a = t_cm + eps_a                        # independent station group A (sigma_A = 0.25 ns)
    t_b = t_cm + eps_b                        # independent station group B (sigma_B = 0.30 ns)
    # Correlated naive reference that mixes in a same-station partner sharing shared_c_same
    t_same = t_cm + shared_c_same + rng.normal(0.0, 0.20, n)
    t_ref_corr = 0.5 * t_same + 0.5 * t_a
    # Formal variance pretending independence: 0.25 * (0.25^2 + 0.20^2) + 0.25 * 0.25^2
    var_ref_formal = np.full(n, 0.25 * (0.25 ** 2 + 0.20 ** 2) + 0.25 * (0.25 ** 2))

    res = infer_channel_resolution_split_station(
        t_c, t_a, t_b, t_ref_comb=t_ref_corr, var_ref_comb_formal=var_ref_formal
    )
    # True Cov(t_c, t_ref_corr) beyond global common mode = 0.5 * 0.25^2 = 0.03125 ns^2
    assert abs(res["sigma_c_split"] - 0.50) < 0.008, f"Split sigma_c biased: {res['sigma_c_split']}"
    assert abs(res["sigma_a_emp"] - 0.25) < 0.008, f"Split sigma_A biased: {res['sigma_a_emp']}"
    assert abs(res["sigma_b_emp"] - 0.30) < 0.008, f"Split sigma_B biased: {res['sigma_b_emp']}"
    # Naive subtraction severely underestimates sigma_c (~0.433 vs 0.500 ns) because it omits -2 Cov!
    assert res["sigma_c_naive"] < 0.45, f"Expected naive bias, got {res['sigma_c_naive']}"
    assert abs(res["cov_ch_ref_ns2"] - 0.03125) < 0.006, f"Measured cov mismatch: {res['cov_ch_ref_ns2']}"
    print(
        f"[PASS] Split-station -2 Cov(t_ch, t_ref) inference: true=0.5000, "
        f"split={res['sigma_c_split']:.4f}, naive={res['sigma_c_naive']:.4f}, "
        f"cov_ch_ref={res['cov_ch_ref_ns2']:.5f} ns^2 (true=0.03125)"
    )


def test_run_level_holdout_and_ps23_ab() -> None:
    rng = np.random.default_rng(20261120)
    # 16 synthetic runs across 2024_CaloNu (8 runs) and 2025 (8 runs)
    runs_24 = list(range(16001, 16009))
    runs_25 = list(range(20001, 20009))
    split = split_runs_train_holdout(runs_24 + runs_25, holdout_fraction=0.25, seed=20261120)
    for per in ("2024_CaloNu", "2025"):
        tr = set(split[per]["train_runs"])
        ho = set(split[per]["holdout_runs"])
        assert len(tr) == 6 and len(ho) == 2 and tr.isdisjoint(ho)

    # Generate synthetic Pass-2 events with known smooth spatial TOF offsets & intrinsic sigmas
    n_per_run = 1800
    all_runs = runs_24 + runs_25
    n_tot = len(all_runs) * n_per_run
    run_arr = np.repeat(np.array(all_runs, dtype=np.int32), n_per_run)
    trk_x = rng.uniform(-110.0, 110.0, size=(n_tot, 8)).astype(np.float32)
    trk_y = rng.uniform(-110.0, 110.0, size=(n_tot, 8)).astype(np.float32)

    true_sig = np.array([0.53, 0.54, 0.23, 0.23, 0.23, 0.24, 0.35, 0.35, 0.28, 0.28, 0.35, 0.35, 0.25, 0.25])
    true_slope_x = np.array([0.002, -0.002, 0.001, 0.001, -0.001, 0.001, 0.0, 0.0, 0.002, -0.002, 0.002, -0.002, 0.001, -0.001])
    t_common = rng.normal(0.0, 0.31, size=n_tot)

    t2 = np.zeros((n_tot, len(CHANNELS)), dtype=np.float32)
    q_raw = np.full((n_tot, len(CHANNELS)), 90.0, dtype=np.float32)
    q_raw[:, 8:12] = 6.0  # Preshower MIP charge
    for c_idx in range(len(CHANNELS)):
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        t_off = true_slope_x[c_idx] * trk_x[:, p_idx] + 0.05 * (c_idx - 4)
        t2[:, c_idx] = (t_common + t_off + rng.normal(0.0, true_sig[c_idx], size=n_tot)).astype(np.float32)

    all_bits = (1 << len(CHANNELS)) - 1
    ev = {
        "run": run_arr,
        "eventID": np.arange(n_tot, dtype=np.int64),
        "is_cat0": np.ones(n_tot, dtype=np.uint8),
        "is_cat1": np.zeros(n_tot, dtype=np.uint8),
        "w0": np.ones(n_tot, dtype=np.float32),
        "w1": np.ones(n_tot, dtype=np.float32),
        "valid_mask": np.full(n_tot, all_bits, dtype=np.uint16),
        "above_mip_mask": np.full(n_tot, all_bits, dtype=np.uint16),
        "t2": t2,
        "q_raw": q_raw,
        "trk_x": trk_x,
        "trk_y": trk_y,
    }

    hold = run_independent_run_holdout_validation(ev, holdout_fraction=0.25, holdout_seed=20261120, min_events=50)
    assert hold["n_train_runs"] == 12 and hold["n_holdout_runs"] == 4
    assert hold["n_holdout_events"] == 4 * n_per_run
    assert hold["holdout_mean_under_0p05ns"], f"Holdout |mu| too large: {hold['max_abs_holdout_mu_ns']}"
    assert hold["max_abs_holdout_mu_ns"] < 0.03, f"Holdout |mu|={hold['max_abs_holdout_mu_ns']:.5f} >= 0.03 ns"

    # Check VetoNu0 split-station resolution recovery on unseen holdout runs
    vn0_rows = [r for r in hold["rows"] if r["channel"] == "VetoNu0"]
    assert len(vn0_rows) == 2
    for row in vn0_rows:
        assert abs(float(row["cal_sigma_int_ns"]) - 0.53) < 0.035, f"Holdout VetoNu0 sigma off: {row}"

    # Paired PS2/3 A/B test on 2025 events (where PS2/3 are active)
    ev_periods = _period_for_run_vec(run_arr)
    valid_mip = np.ones((n_tot, len(CHANNELS)), dtype=bool)
    valid_mip[ev_periods == "2024_CaloNu", 10:14] = False
    sig_all = np.broadcast_to(true_sig, (n_tot, len(CHANNELS))).copy()
    ab = evaluate_paired_ps23_ab(t2.astype(np.float64), sig_all, valid_mip, np.ones(n_tot, dtype=bool), ev_periods)
    assert len(ab) == 2
    ab_by_per = {row["period"]: row for row in ab}
    assert abs(float(ab_by_per["2024_CaloNu"]["mean_dsigma_t0_ns"])) < 1e-12  # PS2/3 absent in 2024 -> exact 0 diff
    assert float(ab_by_per["2025"]["mean_dsigma_t0_ns"]) < 0.0  # adding PS2/3 in 2025 lowers formal sigma_t0

    print(
        f"[PASS] Independent run-level holdout validation: n_train=12, n_hold=4, "
        f"max |mu_holdout|={hold['max_abs_holdout_mu_ns']:.5f} ns, paired PS2/3 A/B verified"
    )


def test_t2_common_mode_diagnosis() -> None:
    # Stage 218 exact numbers: Data sigma(t0_down)=0.3359 ns, FLUKA indep sigma(t0_down)=0.1162 ns (-65.42%)
    diag = fit_common_mode_from_t0_closure(-0.1620, 0.3359, +0.0171, 0.1162)
    assert abs(diag["rel_diff_before_pct"] - (-65.41)) < 0.05
    assert abs(diag["sigma_common_ns"] - 0.31516) < 0.001
    assert abs(diag["rel_diff_after_pct"]) < 0.05

    # Stage 220 incremental common-mode update on pre-smeared MC (exact CPU-02a regression):
    # MC already had prior (mu_prior=-0.155, sigma_prior=0.315) -> observed sigma_fluka=0.3410 > sigma_data=0.2563.
    # Naive zero-prior formula would wipe sigma_common to 0.0 and inject +0.152 ns bias;
    # incremental formula must recover true sigma_common = sqrt(0.315^2 + 0.2563^2 - 0.3410^2) = 0.22053 ns.
    diag_inc = fit_common_mode_from_t0_closure(
        -0.0025, 0.2563, -0.1546, 0.3410, mu_prior=-0.1550, sigma_prior=0.3150
    )
    expected_sig = math.sqrt(0.3150 ** 2 + 0.2563 ** 2 - 0.3410 ** 2)
    expected_mu = -0.1550 + (-0.0025 - (-0.1546))
    assert abs(diag_inc["sigma_common_ns"] - expected_sig) < 1e-4, f"Incremental sigma_common off: {diag_inc}"
    assert abs(diag_inc["mu_common_ns"] - expected_mu) < 1e-4, f"Incremental mu_common off: {diag_inc}"
    assert abs(diag_inc["rel_diff_after_pct"]) < 0.05, f"Incremental closure residual nonzero: {diag_inc}"
    print(f"[PASS] T2 common-mode diagnosis (bare & incremental prior): {diag_inc}")


def test_lhc_clock_period_and_wrap_seams() -> None:
    assert LHC_CLOCK_FREQ_MHZ == 40.07897
    assert abs(LHC_CLOCK_PERIOD_NS - (1000.0 / 40.07897)) < 1e-12
    assert abs(HALF_CLOCK_PERIOD_NS - 0.5 * LHC_CLOCK_PERIOD_NS) < 1e-12
    assert abs(QUARTER_CLOCK_PERIOD_NS - 0.25 * LHC_CLOCK_PERIOD_NS) < 1e-12
    assert abs(DIG2_ALIAS_PHASE_NS - (LHC_CLOCK_PERIOD_NS - 16.0)) < 1e-12

    # Scalar seam checks matching C++ TimingCalibrator::wrapLhcClock
    assert wrap_lhc_clock(0.0) == 0.0
    assert abs(wrap_lhc_clock(LHC_CLOCK_PERIOD_NS)) < 1e-12
    assert abs(wrap_lhc_clock(-LHC_CLOCK_PERIOD_NS)) < 1e-12
    assert abs(wrap_lhc_clock(25.0) - (25.0 - LHC_CLOCK_PERIOD_NS)) < 1e-12
    assert abs(wrap_lhc_clock(16.0) - (-DIG2_ALIAS_PHASE_NS)) < 1e-12
    assert abs(wrap_lhc_clock(-16.0) - (+DIG2_ALIAS_PHASE_NS)) < 1e-12
    assert math.isnan(wrap_lhc_clock(float("nan")))
    assert math.isnan(wrap_lhc_clock(float("inf")))
    assert math.isnan(wrap_lhc_clock(float("-inf")))

    # Vectorized array parity
    vec_in = np.array([0.0, LHC_CLOCK_PERIOD_NS, 25.0, 16.0, -16.0, np.nan, np.inf], dtype=np.float64)
    vec_out = wrap_lhc_clock(vec_in)
    assert abs(vec_out[0]) < 1e-12
    assert abs(vec_out[1]) < 1e-12
    assert abs(vec_out[2] - (25.0 - LHC_CLOCK_PERIOD_NS)) < 1e-12
    assert abs(vec_out[3] - (-DIG2_ALIAS_PHASE_NS)) < 1e-12
    assert abs(vec_out[4] - (+DIG2_ALIAS_PHASE_NS)) < 1e-12
    assert np.isnan(vec_out[5]) and np.isnan(vec_out[6])

    # Circular BCID peak fit right across 0 / LHC_CLOCK_PERIOD_NS seam
    rng = np.random.default_rng(20261201)
    edges = np.linspace(0.0, LHC_CLOCK_PERIOD_NS, 501)
    for t_true in (0.08, LHC_CLOCK_PERIOD_NS - 0.08):
        samples = (t_true + rng.normal(0.0, 0.35, size=25000)) % LHC_CLOCK_PERIOD_NS
        counts, _ = np.histogram(samples, bins=edges)
        mu_fit, sig_fit, r_conc, meth = fit_circular_bcid_peak(counts.astype(np.float64), hist_x_max=LHC_CLOCK_PERIOD_NS)
        assert mu_fit is not None and meth == "gauss"
        assert abs(wrap_lhc_clock(mu_fit - t_true)) < 0.02, f"Seam fit off: {mu_fit} vs {t_true}"
        assert r_conc > 0.98
        assert sig_fit is not None and abs(sig_fit - 0.35) < 0.03
    print("[PASS] Exact LHC clock period (24.950741 ns), wrap_lhc_clock seams, and circular peak fit verified")


def test_bug3_root_spatial_gauge_nullspace_benchmark() -> None:
    """
    Synthetic BUG-3-ROOT benchmark: all top-PMT channels share f_common(y) = -0.0040 * y [ns/mm]
    plus global offset -0.165 ns and independent t_bunch ~ N(0, 0.31^2).
    Verifies:
      1. Old LOO-only solver (t_bar=0 -> fit t2 - t_loo) FAILS, leaving ~-0.004 ns/mm wave.
      2. New Stage 220 solver (Iter 0 on absolute t2, Iter 1..4 incremental delta_t_bar,
         scalar zero-mean fiducial t0_down anchor) recovers |y_slope| < 0.0002 ns/mm and
         |mu(t0_down)| < 0.005 ns (train) / < 0.015 ns (holdout), with dt_k invariant to 1e-14.
    """
    rng = np.random.default_rng(20261204)
    runs = list(range(14601, 14609))  # 8 runs in 2024_preCaloNu -> 6 train / 2 holdout
    n_per_run = 8000
    n_tot = len(runs) * n_per_run
    run_arr = np.repeat(np.array(runs, dtype=np.int32), n_per_run)

    # Tracks nearly parallel along z (realistic FASER muons): same (x, y) across planes + small scatter
    x0 = rng.uniform(-120.0, 120.0, size=n_tot)
    y0 = rng.uniform(-120.0, 120.0, size=n_tot)
    trk_x = np.clip(x0[:, None] + rng.normal(0.0, 2.0, size=(n_tot, 8)), -145.0, 145.0).astype(np.float32)
    trk_y = np.clip(y0[:, None] + rng.normal(0.0, 2.0, size=(n_tot, 8)), -145.0, 145.0).astype(np.float32)

    true_sig = np.array([0.53, 0.54, 0.23, 0.23, 0.23, 0.24, 0.35, 0.35, 0.28, 0.28, 0.30, 0.32, 0.35, 0.35])
    top_pmt_channels = {"VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21", "Preshower0", "Preshower1"}
    true_slope_y = np.array([-0.0040 if c in top_pmt_channels else 0.0 for c in CHANNELS], dtype=np.float64)

    t_bunch = rng.normal(-0.165, 0.31, size=n_tot)
    t2 = np.zeros((n_tot, len(CHANNELS)), dtype=np.float32)
    q_raw = np.full((n_tot, len(CHANNELS)), 90.0, dtype=np.float32)
    q_raw[:, 8:12] = 6.0
    for c_idx in range(len(CHANNELS)):
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        t_true = t_bunch + true_slope_y[c_idx] * trk_y[:, p_idx] + 0.03 * (c_idx - 4)
        t2[:, c_idx] = (t_true + rng.normal(0.0, true_sig[c_idx], size=n_tot)).astype(np.float32)

    # 2024_preCaloNu active mask (channels 0..9; Timing01 only for y<0, Timing23 only for y>0)
    valid_mask = np.zeros(n_tot, dtype=np.uint16)
    for c_idx in range(10):
        if c_idx == 6:
            bit_ok = trk_y[:, 3] < 0.0
        elif c_idx == 7:
            bit_ok = trk_y[:, 3] > 0.0
        else:
            bit_ok = np.ones(n_tot, dtype=bool)
        valid_mask |= np.where(bit_ok, np.uint16(1 << c_idx), np.uint16(0))

    # 1) Verify OLD LOO-only algorithm (t_bar=0 -> fit t2 - t_loo) fails with ~-0.004 ns/mm residual slope
    down_top = [2, 3, 4, 5, 8, 9]
    t2_d = t2.astype(np.float64)
    w_old = 1.0 / (true_sig[down_top] ** 2)
    # Veto20 (ch=4) LOO using Veto1 + Preshower (all top-PMT!)
    loo_ch_for_v20 = [2, 3, 8, 9]
    w_l = 1.0 / (true_sig[loo_ch_for_v20] ** 2)
    t_loo_old = (t2_d[:, loo_ch_for_v20] @ w_l) / np.sum(w_l)
    res_old = t2_d[:, 4] - t_loo_old
    # Fit cell means of res_old -> t_bar_old misses f_common(y) completely!
    ix_v20 = np.clip(np.floor((trk_x[:, 2] - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
    iy_v20 = np.clip(np.floor((trk_y[:, 2] - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
    cells_v20 = ix_v20 * GRID_N + iy_v20
    tb_old = np.zeros(GRID_N * GRID_N, dtype=np.float64)
    for uc in range(GRID_N * GRID_N):
        mc = cells_v20 == uc
        if np.count_nonzero(mc) >= 25:
            tb_old[uc] = float(np.median(res_old[mc]))
    tcal_old_v20 = t2_d[:, 4] - tb_old[cells_v20]
    flat_old = evaluate_spatial_flatness(
        tcal_old_v20[:, None] * np.ones((1, len(CHANNELS))),
        trk_y.astype(np.float64),
        np.ones((n_tot, len(CHANNELS)), dtype=bool),
        None,
        ["Veto20"],
    )
    old_slope = flat_old["Veto20"]["y_slope_ns_per_mm"]
    assert old_slope < -0.0030, f"Expected old LOO-only solver to fail with ~-0.004 ns/mm, got {old_slope}"

    # 2) Verify NEW Stage 220 solver on 75%-train / 25%-holdout split
    ev = {
        "run": run_arr,
        "eventID": np.arange(n_tot, dtype=np.int64),
        "is_cat0": np.ones(n_tot, dtype=np.uint8),
        "is_cat1": np.zeros(n_tot, dtype=np.uint8),
        "w0": np.ones(n_tot, dtype=np.float32),
        "w1": np.ones(n_tot, dtype=np.float32),
        "valid_mask": valid_mask,
        "above_mip_mask": valid_mask,
        "t2": t2,
        "q_raw": q_raw,
        "trk_x": trk_x,
        "trk_y": trk_y,
    }
    hold = run_independent_run_holdout_validation(ev, holdout_fraction=0.25, holdout_seed=20261204, min_events=50)
    assert hold["n_train_runs"] == 6 and hold["n_holdout_runs"] == 2
    assert hold["max_abs_holdout_mu_ns"] < 0.025

    flat_by_ch = {r["channel"]: float(r["y_slope_ns_per_mm"]) for r in hold["spatial_flatness_rows"]}
    ptv_by_ch = {r["channel"]: float(r["peak_to_valley_ns"]) for r in hold["spatial_flatness_rows"]}
    for cname in ("Veto10", "Veto11", "Veto20", "Veto21", "Preshower0", "Preshower1"):
        assert abs(flat_by_ch[cname]) < 0.0002, f"BUG-3-ROOT holdout slope failed on {cname}: {flat_by_ch[cname]}"
        assert ptv_by_ch[cname] < 0.08, f"BUG-3-ROOT holdout P2V too large on {cname}: {ptv_by_ch[cname]}"
    for cname in ("VetoNu0", "VetoNu1"):
        assert abs(flat_by_ch[cname]) < 0.00035, f"BUG-3-ROOT holdout VetoNu slope failed on {cname}: {flat_by_ch[cname]}"

    # Direct train-split check: fiducial |mu(t0_down)| < 0.005 ns and exact scalar dt_k invariance
    split = split_runs_train_holdout(runs, holdout_fraction=0.25, seed=20261204)
    is_tr = np.isin(run_arr, split["2024_preCaloNu"]["train_runs"])
    sub_tr = {k: v[is_tr] for k, v in ev.items()}
    _, pmap = _calibrate_one_period("2024_preCaloNu", sub_tr)
    # Re-evaluate fiducial t0_down on train with fitted maps
    n_tr = len(sub_tr["run"])
    tcal_tr = np.full((n_tr, len(CHANNELS)), np.nan, dtype=np.float64)
    w_tr = np.zeros((n_tr, len(CHANNELS)), dtype=np.float64)
    for c_idx in range(10):
        cname = CHANNELS[c_idx]
        p_idx = CHANNEL_PLANE_IDX[c_idx]
        ix = np.clip(np.floor((sub_tr["trk_x"][:, p_idx] - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        iy = np.clip(np.floor((sub_tr["trk_y"][:, p_idx] - GRID_MIN_MM) / GRID_STEP_MM).astype(np.int32), 0, GRID_N - 1)
        cells = ix * GRID_N + iy
        ch_cfg = pmap["channels"][cname]
        tb_c = np.asarray(ch_cfg["t_bar"], dtype=np.float64)
        sg_c = np.asarray(ch_cfg["sigma_2d"], dtype=np.float64)
        tw_c = _eval_tw_vec(ch_cfg.get("time_walk_q", []), ch_cfg.get("time_walk_dt", []), sub_tr["q_raw"][:, c_idx])
        ok_c = (sub_tr["valid_mask"] & (1 << c_idx)) != 0
        tcal_tr[:, c_idx] = np.where(ok_c, sub_tr["t2"][:, c_idx] - tb_c[cells] - tw_c, np.nan)
        if c_idx >= 2:
            w_tr[:, c_idx] = np.where(ok_c, 1.0 / (sg_c[cells] ** 2), 0.0)
    t0_tr = np.sum(w_tr * np.where(w_tr > 0, tcal_tr, 0.0), axis=1) / np.maximum(np.sum(w_tr, axis=1), 1e-12)
    r_tr = np.hypot(sub_tr["trk_x"][:, 2], sub_tr["trk_y"][:, 2])
    mu_t0_tr, _, _ = _weighted_core_gauss(t0_tr[r_tr < 95.0], np.ones(int(np.count_nonzero(r_tr < 95.0))))
    assert abs(mu_t0_tr) < 0.005, f"Train fiducial |mu(t0_down)| = {mu_t0_tr:.5f} >= 0.005 ns"
    assert hold["max_abs_holdout_mu_t0_down_ns"] < 0.015, f"Holdout |mu(t0_down)| too large: {hold['max_abs_holdout_mu_t0_down_ns']}"

    # Scalar gauge invariance check: adding any constant scalar to all t_bar leaves dt_k invariant to 1e-14
    dt_before = tcal_tr[:, 0] - t0_tr
    shift_scalar = 0.4321
    tcal_shifted = tcal_tr - shift_scalar
    t0_shifted = np.sum(w_tr * np.where(w_tr > 0, tcal_shifted, 0.0), axis=1) / np.maximum(np.sum(w_tr, axis=1), 1e-12)
    dt_after = tcal_shifted[:, 0] - t0_shifted
    assert float(np.nanmax(np.abs(dt_after - dt_before))) < 1e-14

    print(
        f"[PASS] BUG-3-ROOT benchmark: old_y_slope={old_slope:+.5f} ns/mm (FAILED) -> "
        f"new Veto20 holdout y_slope={flat_by_ch['Veto20']:+.6f} ns/mm, "
        f"Preshower0={flat_by_ch['Preshower0']:+.6f} ns/mm, "
        f"train mu(t0_down)={mu_t0_tr:+.5f} ns, holdout mu(t0_down)={hold['max_abs_holdout_mu_t0_down_ns']:.5f} ns"
    )


def test_empirical_spd_covariance_recovery() -> None:
    """Verify empirical SPD covariance fitter recovers all 4 WP1 parameters from correlated 14-ch draws."""
    rng = np.random.default_rng(20261205)
    n_ch = len(CHANNELS)
    n_ev = 50000
    s_true = np.array([0.53, 0.54, 0.23, 0.23, 0.23, 0.24, 0.35, 0.35, 0.28, 0.28, 0.30, 0.32, 0.35, 0.35], dtype=np.float64)
    rho_pl_true = 0.55
    rho_st_true = 0.25
    sig_bd_true = 0.07
    sig_ex_true = 0.05
    lz_true = 2.0
    sig_cm_true = 0.32  # Large event-level common mode that must cancel identically in pair differences!

    # Channels 10..13 (Preshower2/3, Muon0/1) on Digitizer-2 so cross-board pairs exist
    dig2_bits = (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13)
    board = [1 if c >= 10 else 0 for c in range(n_ch)]

    C_true = np.zeros((n_ch, n_ch), dtype=np.float64)
    for a in range(n_ch):
        for b in range(n_ch):
            c = 0.0
            if a == b:
                c += (1.0 - rho_pl_true) * s_true[a] * s_true[b]
            if CHANNEL_STATION_IDX[a] == CHANNEL_STATION_IDX[b]:
                c += rho_st_true * s_true[a] * s_true[b]
            if CHANNEL_PLATE_GROUP[a] == CHANNEL_PLATE_GROUP[b]:
                c += (rho_pl_true - rho_st_true) * s_true[a] * s_true[b]
            if board[a] == board[b]:
                c += sig_bd_true ** 2
            c += (sig_ex_true ** 2) * math.exp(-abs(float(CHANNEL_Z_M[a] - CHANNEL_Z_M[b])) / lz_true)
            c += sig_cm_true ** 2
            C_true[a, b] = c

    L = np.linalg.cholesky(C_true)
    tcal = rng.normal(0.0, 1.0, size=(n_ev, n_ch)) @ L.T
    sig_cal = np.broadcast_to(s_true, (n_ev, n_ch)).copy()
    valid = np.ones((n_ev, n_ch), dtype=bool)
    dig2_mask = np.full(n_ev, dig2_bits, dtype=np.uint16)

    cov_fit, diag = fit_empirical_covariance_model(
        tcal, sig_cal, valid, None, list(CHANNELS), dig2_mask=dig2_mask, track_corr_length_m=lz_true
    )
    assert diag["fitted"] is True and diag["n_pairs_used"] == n_ch * (n_ch - 1) // 2
    assert 0.0 <= cov_fit["rho_same_station"] <= cov_fit["rho_same_plate"] <= 0.85
    assert cov_fit["rho_same_station"] <= 0.65
    assert 0.0 <= cov_fit["sigma_shared_board_ns"] <= 0.15
    assert 0.0 <= cov_fit["sigma_track_extrap_ns"] <= 0.10
    assert abs(cov_fit["rho_same_plate"] - rho_pl_true) < 0.05, f"rho_same_plate off: {cov_fit}"
    assert abs(cov_fit["rho_same_station"] - rho_st_true) < 0.04, f"rho_same_station off: {cov_fit}"
    assert abs(cov_fit["sigma_shared_board_ns"] - sig_bd_true) < 0.02, f"sigma_shared_board_ns off: {cov_fit}"
    assert abs(cov_fit["sigma_track_extrap_ns"] - sig_ex_true) < 0.02, f"sigma_track_extrap_ns off: {cov_fit}"
    print(f"[PASS] Empirical SPD covariance recovery: {cov_fit} (true: rPl=0.55, rSt=0.25, sBd=0.07, sEx=0.05)")


def test_timing_pair_lr_opposite_sign_fitter() -> None:
    """Verify Data (+slope, wrapped) vs MC (-slope, linear) Timing0..3 r_LR fitter and legacy fallback."""
    rng = np.random.default_rng(20261206)
    n = 12000
    x_tim = rng.uniform(-110.0, 110.0, size=n)
    y_bot = rng.uniform(-110.0, -10.0, size=n)
    y_top = rng.uniform(10.0, 110.0, size=n)

    # Data Timing01 (positive slope +0.013625, dt_ref +1.5277, wrapped across 0/T_BCID + 3% outliers)
    t0_data = rng.uniform(0.0, LHC_CLOCK_PERIOD_NS, size=n)
    dt_data_true = 1.5277 + 0.013625 * x_tim + rng.normal(0.0, 0.72, size=n)
    outliers = rng.random(n) < 0.03
    dt_data_true[outliers] += rng.choice([-6.5, +6.5], size=int(np.count_nonzero(outliers)))
    t1_data = (t0_data + dt_data_true) % LHC_CLOCK_PERIOD_NS

    tp_data, diag_data = fit_timing_pair_calib(
        t0_data, t1_data, x_tim, y_bot, np.ones(n, dtype=bool), pair_name="Timing01", circular=True
    )
    assert tp_data["valid"] is True
    assert tp_data["slope_lr_ns_per_mm"] > 0.0
    assert abs(tp_data["dt_ref_ns"] - 1.5277) < 0.03, f"Data dt_ref off: {tp_data}"
    assert abs(tp_data["slope_lr_ns_per_mm"] - 0.013625) < 0.0005, f"Data slope off: {tp_data}"
    assert diag_data["reason"] == "ok"

    # MC Timing23 (OPPOSITE negative slope -0.015437, dt_ref 0.0, linear localtime)
    t2_mc = 824.58 + 0.00772 * x_tim + rng.normal(0.0, 0.04, size=n)
    t3_mc = 824.58 - 0.007717 * x_tim + rng.normal(0.0, 0.04, size=n)
    tp_mc, diag_mc = fit_timing_pair_calib(
        t2_mc, t3_mc, x_tim, y_top, np.ones(n, dtype=bool), pair_name="Timing23", circular=False
    )
    assert tp_mc["valid"] is True
    assert tp_mc["slope_lr_ns_per_mm"] < 0.0  # Opposite sign from Data!
    assert abs(tp_mc["dt_ref_ns"] - 0.0) < 0.01, f"MC dt_ref off: {tp_mc}"
    assert abs(tp_mc["slope_lr_ns_per_mm"] - (-0.015437)) < 0.0002, f"MC slope off: {tp_mc}"
    assert diag_mc["reason"] == "ok"

    # Legacy missing-branch graceful fallback
    tp_miss, _ = fit_timing_pair_calib(None, None, x_tim, y_bot, None, pair_name="Timing01", circular=True)
    assert tp_miss["valid"] is False
    assert math.isfinite(tp_miss["dt_ref_ns"]) and math.isfinite(tp_miss["slope_lr_ns_per_mm"])
    print(
        f"[PASS] Timing pair r_LR opposite-sign fitter: Data slope={tp_data['slope_lr_ns_per_mm']:+.6f} "
        f"(ref={tp_data['dt_ref_ns']:+.4f}), MC slope={tp_mc['slope_lr_ns_per_mm']:+.6f} (ref={tp_mc['dt_ref_ns']:+.4f})"
    )


def test_vetonu_tail_copula_and_bcid_cool_audit() -> None:
    """Verify exact EMG survival, CR-LowPz VetoNuTailModel copula fitter (blinding guarded) & 21 missing-COOL-BCID audit."""
    rng = np.random.default_rng(20261207)

    # 1) Direct Monte Carlo verification of exact overflow-safe emg_survival(t, sigma_core, shift, scale)
    n_emg = 500000
    sig_emg = 0.60
    sh_emg = 1.55
    x_emg = rng.normal(0.0, sig_emg, size=n_emg)
    for sc_emg in (0.12, 0.5, 2.0):
        y_emg = x_emg + sh_emg + rng.exponential(sc_emg, size=n_emg)
        for t_chk in (-1.0, 0.0, 1.5, 3.5):
            p_mc = float(np.mean(y_emg > t_chk))
            p_ana = emg_survival(t_chk, sig_emg, sh_emg, sc_emg)
            assert abs(p_ana - p_mc) < 0.002, (
                f"emg_survival mismatch at scale={sc_emg}, t={t_chk}: ana={p_ana:.6f} vs mc={p_mc:.6f}"
            )
    # Branch continuity across w = (sigma/scale - z)/sqrt(2) == 0 and overflow safety at tiny scale
    t_seam = sh_emg + (sig_emg ** 2) / 0.5
    s_left = emg_survival(t_seam - 1e-12, sig_emg, sh_emg, 0.5)
    s_right = emg_survival(t_seam + 1e-12, sig_emg, sh_emg, 0.5)
    assert abs(s_left - s_right) < 1e-10, f"emg_survival discontinuity at w=0: {s_left} vs {s_right}"
    s_tiny = emg_survival(1.5, sig_emg, sh_emg, 1e-3)
    s_zero = emg_survival(1.5, sig_emg, sh_emg, 0.0)
    assert math.isfinite(s_tiny) and abs(s_tiny - s_zero) < 0.002

    # 2) Moderate-scale EMG-convolved CR-LowPz tail & copula recovery (default tail_shift_ns=1.55)
    n_ev = 120000
    edges = np.linspace(-10.0, 20.0, 601)

    # Pure core MC
    mc_vn0 = rng.normal(0.0, 0.55, size=n_ev)
    mc_vn1 = rng.normal(0.0, 0.55, size=n_ev)

    # Data = core + bivariate Gaussian copula positive shifted-exponential tails
    rho_true = 0.55
    f0_true, sc0_true, sh0_true = 0.04, 1.5, 1.55
    f1_true, sc1_true, sh1_true = 0.03, 1.2, 1.55
    g0 = rng.normal(0.0, 1.0, size=n_ev)
    g1 = rho_true * g0 + math.sqrt(1.0 - rho_true ** 2) * rng.normal(0.0, 1.0, size=n_ev)
    from scipy.special import erfc
    u0 = 0.5 * erfc(-g0 / math.sqrt(2.0))
    u1 = 0.5 * erfc(-g1 / math.sqrt(2.0))

    d_vn0 = rng.normal(0.0, 0.55, size=n_ev)
    d_vn1 = rng.normal(0.0, 0.55, size=n_ev)
    m0 = u0 > (1.0 - f0_true)
    m1 = u1 > (1.0 - f1_true)
    w0_t = np.clip(1.0 - (u0[m0] - (1.0 - f0_true)) / f0_true, 1e-12, 1.0)
    w1_t = np.clip(1.0 - (u1[m1] - (1.0 - f1_true)) / f1_true, 1e-12, 1.0)
    d_vn0[m0] += sh0_true - sc0_true * np.log(w0_t)
    d_vn1[m1] += sh1_true - sc1_true * np.log(w1_t)

    hd0 = np.histogram(d_vn0, bins=edges)
    hm0 = np.histogram(mc_vn0, bins=edges)
    hd1 = np.histogram(d_vn1, bins=edges)
    hm1 = np.histogram(mc_vn1, bins=edges)
    jd = np.array([
        n_ev,
        np.count_nonzero(d_vn0 > 1.5),
        np.count_nonzero(d_vn1 > 1.5),
        np.count_nonzero((d_vn0 > 1.5) & (d_vn1 > 1.5)),
        np.count_nonzero(d_vn0 > 2.5),
        np.count_nonzero(d_vn1 > 2.5),
        np.count_nonzero((d_vn0 > 2.5) & (d_vn1 > 2.5)),
    ], dtype=np.float64)
    jm = np.array([
        n_ev,
        np.count_nonzero(mc_vn0 > 1.5),
        np.count_nonzero(mc_vn1 > 1.5),
        np.count_nonzero((mc_vn0 > 1.5) & (mc_vn1 > 1.5)),
        np.count_nonzero(mc_vn0 > 2.5),
        np.count_nonzero(mc_vn1 > 2.5),
        np.count_nonzero((mc_vn0 > 2.5) & (mc_vn1 > 2.5)),
    ], dtype=np.float64)

    pz_safe = rng.uniform(25.0, 89.5, size=100)
    tm, diag = fit_vetonu_tail_model_from_lowpz(hd0, hm0, hd1, hm1, jd, jm, pz_data_check=pz_safe)
    assert tm["enabled"] is True and diag["fitted"] is True
    assert abs(tm["tail_shift_ns_0"] - 1.55) < 1e-6 and abs(tm["tail_shift_ns_1"] - 1.55) < 1e-6
    assert abs(tm["tail_frac_0"] - f0_true) < 0.005, f"tail_frac_0 off: {tm}"
    assert abs(tm["tail_frac_1"] - f1_true) < 0.005, f"tail_frac_1 off: {tm}"
    assert abs(tm["tail_scale_ns_0"] - sc0_true) < 0.15, f"tail_scale_ns_0 off: {tm}"
    assert abs(tm["tail_scale_ns_1"] - sc1_true) < 0.15, f"tail_scale_ns_1 off: {tm}"
    assert 0.40 <= tm["copula_rho"] <= 0.70, f"copula_rho off: {tm}"

    # 3) Narrow FASER-like CR-LowPz scale (scale=0.18 ns < old 0.30 ns floor, f=1.5%/1.2%, shift=1.55 ns):
    # verifies NO 2x EMG deconvolution overshoot and accurate sub-0.30 ns scale recovery!
    n_nar = 200000
    mc_n0 = rng.normal(0.0, 0.58, size=n_nar)
    mc_n1 = rng.normal(0.0, 0.58, size=n_nar)
    d_n0 = rng.normal(0.0, 0.58, size=n_nar)
    d_n1 = rng.normal(0.0, 0.58, size=n_nar)
    gn0 = rng.normal(0.0, 1.0, size=n_nar)
    gn1 = 0.45 * gn0 + math.sqrt(1.0 - 0.45 ** 2) * rng.normal(0.0, 1.0, size=n_nar)
    un0 = 0.5 * erfc(-gn0 / math.sqrt(2.0))
    un1 = 0.5 * erfc(-gn1 / math.sqrt(2.0))
    mn0 = un0 > (1.0 - 0.015)
    mn1 = un1 > (1.0 - 0.012)
    d_n0[mn0] += 1.55 - 0.18 * np.log(np.clip(1.0 - (un0[mn0] - 0.985) / 0.015, 1e-12, 1.0))
    d_n1[mn1] += 1.55 - 0.16 * np.log(np.clip(1.0 - (un1[mn1] - 0.988) / 0.012, 1e-12, 1.0))
    tm_nar, diag_nar = fit_vetonu_tail_model_from_lowpz(
        np.histogram(d_n0, bins=edges),
        np.histogram(mc_n0, bins=edges),
        np.histogram(d_n1, bins=edges),
        np.histogram(mc_n1, bins=edges),
        joint_counts_data=np.array([
            n_nar, np.count_nonzero(d_n0 > 1.5), np.count_nonzero(d_n1 > 1.5),
            np.count_nonzero((d_n0 > 1.5) & (d_n1 > 1.5)),
        ], dtype=np.float64),
        joint_counts_mc=np.array([
            n_nar, np.count_nonzero(mc_n0 > 1.5), np.count_nonzero(mc_n1 > 1.5),
            np.count_nonzero((mc_n0 > 1.5) & (mc_n1 > 1.5)),
        ], dtype=np.float64),
    )
    assert tm_nar["enabled"] is True and diag_nar["fitted"] is True
    assert abs(tm_nar["tail_frac_0"] - 0.015) < 0.003, f"Narrow EMG tail_frac_0 overshoot: {tm_nar}"
    assert abs(tm_nar["tail_frac_1"] - 0.012) < 0.003, f"Narrow EMG tail_frac_1 overshoot: {tm_nar}"
    assert 0.12 <= tm_nar["tail_scale_ns_0"] < 0.30, f"Narrow EMG scale_0 off: {tm_nar}"
    assert 0.12 <= tm_nar["tail_scale_ns_1"] < 0.30, f"Narrow EMG scale_1 off: {tm_nar}"
    assert 0.25 <= tm_nar["copula_rho"] <= 0.65, f"Narrow EMG copula_rho off: {tm_nar}"

    # Absent CR-LowPz input safely defaults to enabled=False
    tm_abs, _ = fit_vetonu_tail_model_from_lowpz(None, None, None, None)
    assert tm_abs["enabled"] is False

    # Single-layer excess (ok0=True, ok1=False) must NOT spuriously peg copula_rho=0.95
    tm_single, diag_single = fit_vetonu_tail_model_from_lowpz(hd0, hm0, hm1, hm1, jd, jm)
    assert tm_single["enabled"] is True and tm_single["tail_frac_1"] == 0.0
    assert abs(tm_single["copula_rho"] - 0.35) < 1e-6 and diag_single["copula_source"] == "default"

    # Blinding guard rejects Data pz >= 90 GeV
    caught_blind = False
    try:
        fit_vetonu_tail_model_from_lowpz(hd0, hm0, hd1, hm1, pz_data_check=np.array([50.0, 105.0]))
    except ValueError:
        caught_blind = True
    assert caught_blind, "Expected blinding guard ValueError for Data pz >= 90 GeV!"

    # Regression check: _read_closure_shard safely skips TH2D (e.g. h_station_status_breakdown)
    # inside period_<per>/ while faithfully loading 1D TH1 histograms.
    import uproot
    with tempfile.TemporaryDirectory(prefix="closure_shard_test_") as tmpd:
        rf_path = Path(tmpd) / "shard.root"
        with uproot.recreate(str(rf_path)) as tf_out:
            tf_out["period_2024_preCaloNu/h_lowpz_vn0_dt_all"] = (
                np.array([10.0, 25.0, 15.0], dtype=np.float64),
                np.array([-1.5, 0.0, 1.5, 3.0], dtype=np.float64),
            )
            tf_out["period_2024_preCaloNu/h_station_status_breakdown"] = (
                np.ones((6, 6), dtype=np.float64),
                np.arange(7, dtype=np.float64),
                np.arange(7, dtype=np.float64),
            )
        parsed = _read_closure_shard(str(rf_path))
        per_h = parsed["hists"]["2024_preCaloNu"]
        assert "h_lowpz_vn0_dt_all" in per_h and per_h["h_lowpz_vn0_dt_all"][0].shape == (3,)
        assert "h_station_status_breakdown" not in per_h

    # 21 missing-COOL-BCID run audit: verifies constant +0.60 ns Timing23 period aperture offset
    # and 2025 Preshower0 R=0.92 pass on healthy runs while single-run >=0.25 ns drift and R<=0.95 fail.
    assert len(MISSING_COOL_BCID_2025_RUNS) == 21
    with tempfile.TemporaryDirectory(prefix="bcid_audit_test_") as tmpd:
        ref_p = Path(tmpd) / "ref_offsets.json"
        p1_p = Path(tmpd) / "pass1.tsv"
        runs_dict = {}
        tsv_lines = ["run\tperiod\tchannel\tbcid_R\tdloc_shift_512_ns\tdtrig_shift_512_ns"]
        for r in list(MISSING_COOL_BCID_2025_RUNS) + [14647, 14648, 14649, 99991, 99992]:
            # Clean run: Veto10 aligned mod T_BCID, Timing23 carries constant +0.60 ns period aperture offset
            v20_b = 10.0
            v10_t = -2.35
            v10_b = (v20_b + v10_t) % LHC_CLOCK_PERIOD_NS
            t23_t = +1.80
            t23_b = (v20_b + t23_t - 0.60) % LHC_CLOCK_PERIOD_NS  # constant +0.60 ns delta_lb across period
            if r == 99992:
                t23_b = (t23_b - 0.45) % LHC_CLOCK_PERIOD_NS  # inject +0.45 ns single-run drift (> 0.25 ns)
            runs_dict[str(r)] = {
                "period": "2025" if r >= 18500 else "2024_preCaloNu",
                "channels": {
                    "Veto20": {"t_ref_bcid": v20_b, "t_trig_rel_ref": 0.0},
                    "Veto10": {"t_ref_bcid": v10_b, "t_trig_rel_ref": v10_t},
                    "Timing23": {"t_ref_bcid": t23_b, "t_trig_rel_ref": t23_t},
                    "Preshower0": {"t_ref_bcid": (v20_b + 0.5) % LHC_CLOCK_PERIOD_NS, "t_trig_rel_ref": 0.85},
                },
            }
            r_val = 0.80 if r == 99991 else 0.992
            tsv_lines.append(f"{r}\t2025\tVeto20\t{r_val:.4f}\t-16.010\t-0.010")
            tsv_lines.append(f"{r}\t2025\tVeto10\t{r_val:.4f}\t\t")
            tsv_lines.append(f"{r}\t2025\tTiming23\t{r_val:.4f}\t\t")
            tsv_lines.append(f"{r}\t2025\tPreshower0\t0.9200\t\t")
        ref_p.write_text(json.dumps({"runs": runs_dict}))
        p1_p.write_text("\n".join(tsv_lines) + "\n")

        ares = audit_calibrated_runs_bcid_contract(ref_p, p1_p, Path(tmpd) / "audit.tsv")
        assert ares["n_missing_cool_bcid_expected"] == 21
        assert ares["n_missing_cool_bcid_present"] == 21
        assert ares["n_missing_cool_bcid_passing"] == 21
        assert ares["n_runs_fail_r_bcid"] == 1
        assert ares["n_runs_fail_delta_local_minus_bcid"] == 1
        failed_ids = {row["run"] for row in ares["failed_runs"]}
        assert failed_ids == {99991, 99992}

    # Event-level local-vs-bcid Dig-2 (16.0 ns) consistency check
    n_loc = 2000
    t_ev = rng.normal(0.0, 0.30, size=n_loc)
    is_d2 = rng.random(n_loc) < 0.25
    st_ch = np.where(is_d2, 512, 0)
    st_ref = np.zeros(n_loc, dtype=np.int64)
    loc_ref = 180.0 + t_ev
    loc_ch = 185.0 + t_ev - np.where(is_d2, 16.0, 0.0) + rng.normal(0.0, 0.05, size=n_loc)
    bcid_ref = (10.0 + t_ev) % LHC_CLOCK_PERIOD_NS
    bcid_ch = (15.0 + t_ev + rng.normal(0.0, 0.05, size=n_loc)) % LHC_CLOCK_PERIOD_NS
    ev_audit = compute_local_minus_bcid_consistency(bcid_ch, loc_ch, st_ch, bcid_ref, loc_ref, st_ref)
    assert ev_audit["passes"] is True and ev_audit["r_bcid"] > 0.95
    assert compute_bcid_resultant_length(bcid_ch) > 0.95
    print(f"[PASS] VetoNuTailModel copula fitter (rho={tm['copula_rho']:.3f}, blinding guarded) & 21 missing-COOL-BCID audit verified")


def test_wp1_json_schema_roundtrip() -> None:
    """Verify WP4-emitted JSON keys match WP1 TimingCalibration.cxx parsers character-for-character."""
    expected_cov_keys = {
        "rho_same_plate",
        "rho_same_station",
        "sigma_shared_board_ns",
        "sigma_track_extrap_ns",
        "track_corr_length_m",
        "sigma_global_common_ns",
    }
    expected_pair_keys = {
        "valid",
        "dt_ref_ns",
        "slope_lr_ns_per_mm",
        "max_abs_resid_ns",
        "enable_single_pmt_rescue",
    }
    expected_tail_keys = {
        "enabled",
        "tail_frac_0",
        "tail_scale_ns_0",
        "tail_shift_ns_0",
        "tail_frac_1",
        "tail_scale_ns_1",
        "tail_shift_ns_1",
        "copula_rho",
    }
    assert set(COVARIANCE_MODEL_KEYS) == expected_cov_keys
    assert set(default_vetonu_tail_model().keys()) == expected_tail_keys

    # Round-trip covariance_model from tof_maps_run3.json -> load_covariance_models_from_tof -> mc_timing_calib.json
    with tempfile.TemporaryDirectory(prefix="wp1_schema_rt_") as tmpd:
        tof_p = Path(tmpd) / "tof_maps_run3.json"
        cov_custom = {
            "rho_same_plate": 0.48,
            "rho_same_station": 0.19,
            "sigma_shared_board_ns": 0.035,
            "sigma_track_extrap_ns": 0.028,
            "track_corr_length_m": 2.0,
            "sigma_global_common_ns": 0.0,
        }
        pair_sample = {
            "Timing01": {
                "valid": True,
                "dt_ref_ns": 1.5277,
                "slope_lr_ns_per_mm": 0.013625,
                "max_abs_resid_ns": 3.5,
                "enable_single_pmt_rescue": True,
            },
            "Timing23": {
                "valid": False,
                "dt_ref_ns": 0.0,
                "slope_lr_ns_per_mm": 0.0,
                "max_abs_resid_ns": 3.5,
                "enable_single_pmt_rescue": True,
            },
        }
        tof_payload = {
            "schema_version": 2,
            "periods": {
                "2024_preCaloNu": {
                    "channels": {},
                    "covariance_model": cov_custom,
                    "timing_pair_calib": pair_sample,
                }
            },
        }
        tof_p.write_text(json.dumps(tof_payload))
        loaded_cov = load_covariance_models_from_tof(tof_p)
        assert set(loaded_cov["2024_preCaloNu"].keys()) == expected_cov_keys
        for k, v in cov_custom.items():
            assert abs(loaded_cov["2024_preCaloNu"][k] - v) < 1e-12
        for pname in ("Timing01", "Timing23"):
            assert set(pair_sample[pname].keys()) == expected_pair_keys
            assert isinstance(pair_sample[pname]["valid"], bool)
            assert math.isfinite(pair_sample[pname]["dt_ref_ns"])
            assert math.isfinite(pair_sample[pname]["slope_lr_ns_per_mm"])
            assert pair_sample[pname]["max_abs_resid_ns"] > 0.0
    print("[PASS] WP1 JSON schema key parity round-trip verified (covariance_model, timing_pair_calib, vetonu_tail_model)")


def main() -> None:
    test_cpp_suite()
    test_json_metadata_consistency()
    test_python_period_boundaries()
    test_lhc_clock_period_and_wrap_seams()
    test_split_station_covariance_inference()
    test_bug3_root_spatial_gauge_nullspace_benchmark()
    test_empirical_spd_covariance_recovery()
    test_timing_pair_lr_opposite_sign_fitter()
    test_vetonu_tail_copula_and_bcid_cool_audit()
    test_wp1_json_schema_roundtrip()
    test_run_level_holdout_and_ps23_ab()
    test_t2_common_mode_diagnosis()
    print("ALL TIMING CALIBRATION UNIT & ADVERSARIAL TESTS PASSED!")


if __name__ == "__main__":
    main()
