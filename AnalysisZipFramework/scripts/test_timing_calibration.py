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
    CHANNEL_STATION_IDX,
    GRID_MIN_MM,
    GRID_N,
    GRID_STEP_MM,
    infer_channel_resolution_split_station,
    period_for_run,
    split_runs_train_holdout,
    split_station_reference_groups,
)
from validate_timing_closure import (
    _period_for_run_vec,
    evaluate_paired_ps23_ab,
    run_independent_run_holdout_validation,
)
from calibrate_mc_timing_t2 import (
    family_for_mc_run,
    fit_common_mode_from_t0_closure,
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
    print(f"[PASS] T2 common-mode diagnosis: {diag}")


def main() -> None:
    test_cpp_suite()
    test_json_metadata_consistency()
    test_python_period_boundaries()
    test_split_station_covariance_inference()
    test_run_level_holdout_and_ps23_ab()
    test_t2_common_mode_diagnosis()
    print("ALL TIMING CALIBRATION UNIT & ADVERSARIAL TESTS PASSED!")


if __name__ == "__main__":
    main()
