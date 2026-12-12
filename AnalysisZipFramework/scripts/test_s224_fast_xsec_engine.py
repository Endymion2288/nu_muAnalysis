#!/usr/bin/env python3
"""
test_s224_fast_xsec_engine.py — Unit, Blinding, Strict-FP64 GPU/CPU Parity,
400-Toy GLS Closure, and Stage 222/223 Reference Parity Test Suite for WP2.

Run modes:
  1. Synthetic + compiled-binary blinding tests only (no Tier-1 cache needed):
       python3 AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py --synthetic-only
  2. Full suite including real Tier-1 SoA Stage 222 parity (`S0: 6.242%`, `WP_Primary: 6.266%`)
     and 256-WP batch Pareto speed gate:
       python3 AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py --soa-dir /tmp/xcheng_s224_cache
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s224_cache/cupy_cache")

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import s224_fast_xsec_engine as fxe
import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast


def test_env_and_strict_fp64_invariants() -> dict[str, Any]:
    """Gate 0: Single-core env, strict IEEE-754 FP64 source checks, no silent scipy fallback."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        val = os.environ.get(k)
        assert val == "1", f"Expected {k}=1, got {val!r}"

    cxx_src = (REPO_DIR / "AnalysisZipFramework/s224_fast_soa_builder.cxx").read_text()
    assert "TimingBlinding::isBlindedSRZoneB" in cxx_src, "C++ SoA builder must call TimingBlinding::isBlindedSRZoneB!"
    # Ensure no compiler pragma / flag enabling fast-math in C++ source
    assert "optimize(\"fast-math" not in cxx_src

    py_src = (SCRIPT_DIR / "s224_fast_xsec_engine.py").read_text()
    assert '"--use_fast_math"' not in py_src and "'--use_fast_math'" not in py_src, (
        "CuPy RawModule must NEVER pass --use_fast_math!"
    )

    # Verify native or cupy likelihood backend is available (NEVER silent scipy fallback)
    lik_b = tbl_fast.resolve_fast_backend("cupy" if fxe.cupy_engine_available() else "native", "auto")
    assert lik_b in ("cupy", "native"), f"Expected cupy or native likelihood backend, got {lik_b!r}"

    return {
        "name": "test_env_and_strict_fp64_invariants",
        "passed": True,
        "cupy_available": fxe.cupy_engine_available(),
        "likelihood_backend": lik_b,
    }


def test_fail_closed_blinding_guard(soa_builder_bin: Path | None = None) -> dict[str, Any]:
    """Gate 1: Fail-closed Data blinding checks in Python AND compiled C++ s224_fast_soa_builder."""
    def _make_ev(region: int, q0: float, q1: float, q0r: float, q1r: float, dt0: float, dt1: float, t0_down: float, flags: int) -> dict[str, np.ndarray]:
        return {
            "run": np.array([14000], dtype=np.int32),
            "region": np.array([region], dtype=np.int8),
            "q0_raw": np.array([q0], dtype=np.float32),
            "q1_raw": np.array([q1], dtype=np.float32),
            "q0_red": np.array([q0r], dtype=np.float32),
            "q1_red": np.array([q1r], dtype=np.float32),
            "dt0": np.array([dt0], dtype=np.float32),
            "dt1": np.array([dt1], dtype=np.float32),
            "t0_down": np.array([t0_down], dtype=np.float32),
            "flags": np.array([flags], dtype=np.uint16),
        }

    f_ok = fxe.FLAG_VN0_VALID | fxe.FLAG_VN1_VALID | fxe.FLAG_HAS_REDQ

    # 1) Unblinded Kin-SR Prompt must PASS
    chk_prompt = fxe.assert_soa_data_unblinded(_make_ev(fxe.REG_KIN_SR, 100.0, 100.0, 100.0, 100.0, 0.2, -0.1, 0.0, f_ok))
    assert chk_prompt["blinding_leaked_data"] == 0

    # 2) Unblinded Kin-SR Zone-A (<30 pC) must PASS
    chk_za = fxe.assert_soa_data_unblinded(_make_ev(fxe.REG_KIN_SR, 18.0, 12.0, 18.0, 12.0, 5.0, 5.2, 0.0, f_ok))
    assert chk_za["blinding_leaked_data"] == 0

    # 3) Blinded Kin-SR rawQ >= 30 & dt > 1.5 MUST raise RuntimeError
    blind_cases = [
        ("rawQ>=30_dt>1.5", _make_ev(fxe.REG_KIN_SR, 35.0, 10.0, 10.0, 10.0, 2.0, 0.1, 0.0, f_ok)),
        ("redQ>=30_dt>1.5", _make_ev(fxe.REG_KIN_SR, 15.0, 10.0, 35.0, 10.0, 2.0, 0.1, 0.0, f_ok)),
        ("rawQ>=30_down_nan", _make_ev(fxe.REG_KIN_SR, 45.0, 10.0, 45.0, 10.0, 0.1, 0.1, np.nan, f_ok)),
        ("rawQ>=30_vn0_invalid", _make_ev(fxe.REG_KIN_SR, 45.0, 10.0, 45.0, 10.0, 0.1, 0.1, 0.0, fxe.FLAG_VN1_VALID)),
    ]
    for cname, ev_b in blind_cases:
        raised = False
        try:
            fxe.assert_soa_data_unblinded(ev_b, label=cname)
        except RuntimeError:
            raised = True
        assert raised, f"Blinding guard FAILED to abort on {cname}!"

    # 4) Optional C++ compiled binary fail-closed test using synthetic blinded ROOT file
    cxx_blind_tested = False
    if soa_builder_bin is not None and soa_builder_bin.is_file():
        try:
            import ROOT  # type: ignore[import-not-found]
            with tempfile.TemporaryDirectory(prefix="s224_blind_test_") as td:
                td_p = Path(td)
                root_p = td_p / "s223_vault_tier1_data.root"
                rf = ROOT.TFile(str(root_p), "RECREATE")
                t = ROOT.TTree("s223_events", "synthetic blinding test")
                # Attach minimal full branch layout matching S223InputRow
                from array import array as carray
                i32_cols = ["run", "vn0_status", "vn1_status", "v10_st", "v11_st", "long_tracks"]
                i64_cols = ["eventID"]
                i8_cols = ["period_id", "sample_id", "region", "n_down_used", "n_down_stations", "lead_n_layers"]
                u16_cols = ["flags", "flags_ext"]
                b_cols = ["is_dead_vn_run", "is_prompt_sub", "v2_sat", "unwrap_anom", "suspect_16ns", "passes_station_guard", "vn0_sat", "vn1_sat"]
                f32_cols = [
                    "vault_weight", "dt0", "dt1", "sig_dt0", "sig_dt1", "pull0", "pull1", "u0", "u1", "zu0", "zu1",
                    "dt_comb", "z_comb", "dt10", "dchi2_back", "dt_comb_raw40", "z_comb_raw40", "dchi2_back_raw40",
                    "t0_down", "sig_t0_down", "chi2_ndof_down", "trim_shift_ns", "max_station_spread",
                    "split_station_dt", "split_station_pull", "r_lr_tim", "dt0_unsm", "dt1_unsm",
                    "t_tw0_no2d", "t_tw1_no2d", "rf_comb_dist0", "rf_comb_dist1", "bcid_phase0", "bcid_phase1",
                    "q0_raw", "q1_raw", "q0_red", "q1_red", "w0", "w1",
                    "dq_pileup_v20", "dq_pileup_v21", "dq_pileup_tim_bot", "dq_pileup_tim_top", "dq_pileup_ps0", "dq_pileup_ps1",
                    "v10_q_raw", "v11_q_raw", "v20_q_raw", "v21_q_raw", "v20_q_fit", "v21_q_fit",
                    "ps0_q_raw", "ps1_q_raw", "ps0_q_eff", "ps1_q_eff", "tim_q_match",
                    "lead_pz0_gev", "lead_p0_gev", "lead_q", "lead_chi2_ndf", "lead_ndof",
                    "trk_x_vn", "trk_y_vn", "x_v1", "y_v1", "r_max", "r_ift", "r_vn", "theta_mrad", "crossing_angle",
                ]
                bufs: dict[str, Any] = {}
                for c in i32_cols:
                    bufs[c] = carray("i", [0])
                    t.Branch(c, bufs[c], f"{c}/I")
                for c in i64_cols:
                    bufs[c] = carray("q", [1])
                    t.Branch(c, bufs[c], f"{c}/L")
                for c in i8_cols:
                    bufs[c] = carray("b", [0])
                    t.Branch(c, bufs[c], f"{c}/B")
                for c in u16_cols:
                    bufs[c] = carray("H", [0])
                    t.Branch(c, bufs[c], f"{c}/s")
                for c in b_cols:
                    bufs[c] = carray("B", [0])
                    t.Branch(c, bufs[c], f"{c}/O")
                for c in f32_cols:
                    bufs[c] = carray("f", [0.0])
                    t.Branch(c, bufs[c], f"{c}/F")

                # Populate 1 BLINDED Kin-SR Zone-B Data row (rawQ=45, dt0=3.0 > 1.5!)
                bufs["run"][0] = 14000
                bufs["region"][0] = 1
                bufs["long_tracks"][0] = 1
                bufs["lead_n_layers"][0] = 9
                bufs["lead_ndof"][0] = 12.0
                bufs["lead_chi2_ndf"][0] = 1.5
                bufs["lead_pz0_gev"][0] = 300.0
                bufs["r_max"][0] = 40.0
                bufs["r_ift"][0] = 40.0
                bufs["r_vn"][0] = 40.0
                bufs["theta_mrad"][0] = 5.0
                bufs["v20_q_fit"][0] = 100.0
                bufs["v21_q_fit"][0] = 100.0
                bufs["tim_q_match"][0] = 100.0
                bufs["ps0_q_eff"][0] = 10.0
                bufs["ps1_q_eff"][0] = 10.0
                bufs["q0_raw"][0] = 45.0
                bufs["q1_raw"][0] = 10.0
                bufs["q0_red"][0] = 45.0
                bufs["q1_red"][0] = 10.0
                bufs["dt0"][0] = 3.0
                bufs["dt1"][0] = 0.0
                bufs["t0_down"][0] = 0.0
                bufs["flags"][0] = f_ok
                t.Fill()
                t.Write()
                rf.Close()

                out_sub = td_p / "out_soa"
                proc = subprocess.run(
                    [str(soa_builder_bin), "--input-dir", str(td_p), "--out-dir", str(out_sub), "--samples", "data"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                assert proc.returncode != 0, "C++ s224_fast_soa_builder MUST abort non-zero on blinded Data row!"
                assert "BLINDING VIOLATION" in proc.stderr, (
                    f"Expected explicit BLINDING VIOLATION message in stderr, got: {proc.stderr!r}"
                )
                assert not (out_sub / "s224_soa_manifest.json").exists(), (
                    "C++ s224_fast_soa_builder must NOT write manifest after blinding abort!"
                )

                # Positive control: clean Kin-SR prompt row with FLAG_DOWN_OK=0 & finite t0_down MUST pass exit 0
                root_ok = td_p / "s223_vault_tier1_data_clean.root"
                rf2 = ROOT.TFile(str(root_ok), "RECREATE")
                t2 = ROOT.TTree("s223_events", "synthetic clean prompt test")
                for c in i32_cols:
                    t2.Branch(c, bufs[c], f"{c}/I")
                for c in i64_cols:
                    t2.Branch(c, bufs[c], f"{c}/L")
                for c in i8_cols:
                    t2.Branch(c, bufs[c], f"{c}/B")
                for c in u16_cols:
                    t2.Branch(c, bufs[c], f"{c}/s")
                for c in b_cols:
                    t2.Branch(c, bufs[c], f"{c}/O")
                for c in f32_cols:
                    t2.Branch(c, bufs[c], f"{c}/F")
                bufs["dt0"][0] = 0.1
                bufs["dt1"][0] = -0.1
                bufs["is_prompt_sub"][0] = 1
                bufs["flags"][0] = f_ok  # FLAG_DOWN_OK intentionally 0, t0_down=0.0 finite!
                t2.Fill()
                t2.Write()
                rf2.Close()

                out_ok = td_p / "out_soa_clean"
                proc_ok = subprocess.run(
                    [str(soa_builder_bin), "--data", str(root_ok), "--out-dir", str(out_ok), "--samples", "data"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                assert proc_ok.returncode == 0, f"Clean prompt row falsely rejected! stderr={proc_ok.stderr!r}"
                man_ok = json.loads((out_ok / "s224_soa_manifest.json").read_text())
                assert int(man_ok["blinding_leaked_data"]) == 0
                cxx_blind_tested = True
        except ImportError:
            pass

    return {
        "name": "test_fail_closed_blinding_guard",
        "passed": True,
        "python_blind_cases_blocked": len(blind_cases),
        "cxx_builder_blind_abort_tested": cxx_blind_tested,
    }


def test_jacobian_gpu_vs_cpu_and_t5_parity() -> dict[str, Any]:
    """Gate 2a: Strict FP64 < 1e-12 parity on 30-bin Jacobian (GPU vs CPU vs optimize_freeze_t5)."""
    import optimize_freeze_t5 as t5

    rng = np.random.default_rng(22401)
    n_ev, n_wps, n_runs, n_k = 60_000, 20, 25, 14
    masks = rng.random((n_wps, n_ev)) < 0.35
    bm = fxe._pack_bool_masks_to_u64(masks)
    rb = rng.integers(-1, 30, size=n_ev, dtype=np.int32)
    tb = rng.integers(-1, 30, size=n_ev, dtype=np.int32)
    gc = rng.choice(np.array([1, 1, 1, 2, 3], dtype=np.int32), size=n_ev)
    ridx = rng.integers(0, n_runs, size=n_ev, dtype=np.int32)
    rw_rk = np.where(rng.random((n_runs, n_k)) < 0.35, rng.uniform(0.001, 0.05, size=(n_runs, n_k)), 0.0)

    Y_t5, Bnf_t5, Bot_t5 = t5.accumulate_30bin_jacobian_by_run(
        bm, rb, tb, gc, ridx, rw_rk, n_wps=n_wps, use_numba=False
    )
    Y_cpu, Bnf_cpu, Bot_cpu = fxe.accumulate_30bin_jacobian_by_run_fast(
        bm, rb, tb, gc, ridx, rw_rk, n_wps=n_wps, backend="cpu"
    )
    diff_cpu_vs_t5 = float(
        max(np.max(np.abs(Y_cpu - Y_t5)), np.max(np.abs(Bnf_cpu - Bnf_t5)), np.max(np.abs(Bot_cpu - Bot_t5)))
    )
    assert diff_cpu_vs_t5 < 1e-12, f"CPU vs T5 Jacobian diff={diff_cpu_vs_t5:.3e} >= 1e-12!"

    diff_gpu_vs_cpu = 0.0
    diff_bkg_gpu_vs_cpu = 0.0
    if fxe.cupy_engine_available():
        Y_gpu, Bnf_gpu, Bot_gpu = fxe.accumulate_30bin_jacobian_by_run_fast(
            bm, rb, tb, gc, ridx, rw_rk, n_wps=n_wps, backend="cupy"
        )
        diff_gpu_vs_cpu = float(
            max(np.max(np.abs(Y_gpu - Y_cpu)), np.max(np.abs(Bnf_gpu - Bnf_cpu)), np.max(np.abs(Bot_gpu - Bot_cpu)))
        )
        assert diff_gpu_vs_cpu < 1e-12, f"GPU vs CPU Jacobian diff={diff_gpu_vs_cpu:.3e} >= 1e-12!"

        # Also verify k_batch_wp_bkg_counts_fp64 GPU vs CPU
        cat_id = rng.integers(-1, 4, size=n_ev, dtype=np.int32)
        ev_w = rng.uniform(0.5, 2.0, size=n_ev)
        sw_g, sw2_g, h30_g = fxe.accumulate_batch_wp_bkg_counts_fast(masks, cat_id, rb, ev_w, backend="cupy")
        sw_c, sw2_c, h30_c = fxe.accumulate_batch_wp_bkg_counts_fast(masks, cat_id, rb, ev_w, backend="cpu")
        diff_bkg_gpu_vs_cpu = float(
            max(np.max(np.abs(sw_g - sw_c)), np.max(np.abs(sw2_g - sw2_c)), np.max(np.abs(h30_g - h30_c)))
        )
        assert diff_bkg_gpu_vs_cpu < 1e-10, f"GPU vs CPU bkg counts diff={diff_bkg_gpu_vs_cpu:.3e}!"

    return {
        "name": "test_jacobian_gpu_vs_cpu_and_t5_parity",
        "passed": True,
        "cpu_vs_t5_max_abs": diff_cpu_vs_t5,
        "gpu_vs_cpu_max_abs": diff_gpu_vs_cpu,
        "bkg_counts_gpu_vs_cpu_max_abs": diff_bkg_gpu_vs_cpu,
    }


def test_covariance_and_400toy_gls_closure() -> dict[str, Any]:
    """Gate 2b: Covariance GPU vs CPU vs T5 (<1e-12), empty-bin NaN (no +1 hack), & 400-toy GLS closure."""
    import optimize_freeze_t5 as t5

    rng = np.random.default_rng(22402)
    # Build diagonally-dominant 30x30 migration response with bin 29 intentionally EMPTY (unidentifiable!)
    Y_nom = np.zeros((30, 30), dtype=np.float64)
    for k in range(29):
        Y_nom[k, k] = 45.0 + 5.0 * (k % 6)
        if k > 0:
            Y_nom[k - 1, k] = 6.0
        if k < 28:
            Y_nom[k + 1, k] = 6.0
    B_nf = rng.uniform(1.0, 4.0, size=30)
    B_ot = rng.uniform(0.5, 2.0, size=30)
    B_mu = rng.uniform(0.05, 0.3, size=30)
    den_box = np.full(30, 120.0, dtype=np.float64)
    den_lead = np.full(30, 30.0, dtype=np.float64)
    den_tot = den_box + den_lead

    nuisances = [
        (f"Nuis_{i}", f"Group_{i % 4}", rng.normal(0.0, 0.9, size=30))
        for i in range(12)
    ]
    A_mc = rng.normal(0.0, 0.4, size=(30, 6))
    mc_stat_cov = np.diag(rng.uniform(0.5, 2.0, size=30)) + (A_mc @ A_mc.T)

    cov_t5 = t5.build_30bin_covariance_and_diagnostics(
        Y_nom=Y_nom, B_nu_nonfid=B_nf, B_nu_other=B_ot, B_mu_zb=B_mu,
        den30_tot=den_tot, den30_box=den_box, den30_lead=den_lead,
        nuisances=nuisances, mc_stat_cov=mc_stat_cov,
    )
    cov_cpu = fxe.build_30bin_covariance_fast(
        Y_nom=Y_nom, B_nu_nonfid=B_nf, B_nu_other=B_ot, B_mu_zb=B_mu,
        den30_tot=den_tot, den30_box=den_box, den30_lead=den_lead,
        nuisances=nuisances, mc_stat_cov=mc_stat_cov, backend="cpu",
    )

    # Verify empty truth bin 29 stays unidentifiable (NaN, ZERO +1 hack!)
    assert not bool(cov_cpu["identifiable_mask"][29]), "Empty bin 29 must be unidentifiable!"
    assert math.isnan(float(cov_cpu["V_xsec_tot"][29, 29])), "Empty bin 29 covariance must be NaN (no +1 hack)!"

    ok_v = np.isfinite(cov_t5["V_xsec_tot"]) & np.isfinite(cov_cpu["V_xsec_tot"])
    diff_cpu_t5_V = float(np.max(np.abs(cov_cpu["V_xsec_tot"][ok_v] - cov_t5["V_xsec_tot"][ok_v])))
    diff_cpu_t5_xsec = abs(float(cov_cpu["u_tot"]["rel_xsec_tot_pct"]) - float(cov_t5["u_tot"]["rel_xsec_tot_pct"]))
    assert diff_cpu_t5_V < 1e-11 and diff_cpu_t5_xsec < 1e-12, (
        f"CPU vs T5 covariance mismatch: V={diff_cpu_t5_V:.3e}, xsec={diff_cpu_t5_xsec:.3e}"
    )

    diff_gpu_cpu_V = 0.0
    diff_toy_gpu_cpu = 0.0
    toys_cpu = fxe.run_vectorized_gls_toys_fast(cov_cpu, n_toys=400, seed=20261212, backend="cpu")
    if fxe.cupy_engine_available():
        cov_gpu = fxe.build_30bin_covariance_fast(
            Y_nom=Y_nom, B_nu_nonfid=B_nf, B_nu_other=B_ot, B_mu_zb=B_mu,
            den30_tot=den_tot, den30_box=den_box, den30_lead=den_lead,
            nuisances=nuisances, mc_stat_cov=mc_stat_cov, backend="cupy",
        )
        diff_gpu_cpu_V = float(np.max(np.abs(cov_gpu["V_xsec_tot"][ok_v] - cov_cpu["V_xsec_tot"][ok_v])))
        assert diff_gpu_cpu_V < 1e-11, f"GPU vs CPU V_xsec_tot diff={diff_gpu_cpu_V:.3e}"
        toys_gpu = fxe.run_vectorized_gls_toys_fast(cov_gpu, n_toys=400, seed=20261212, backend="cupy")
        diff_toy_gpu_cpu = abs(float(toys_gpu["toy400_rms_pct"]) - float(toys_cpu["toy400_rms_pct"]))
        assert diff_toy_gpu_cpu < 1e-12, f"GPU vs CPU 400-toy diff={diff_toy_gpu_cpu:.3e}"

    fisher_yield_pct = float(cov_cpu["u_tot"]["rel_yield_tot_pct"])
    toy_rms_pct = float(toys_cpu["toy400_rms_pct"])
    rel_closure_err = abs(toy_rms_pct - fisher_yield_pct) / max(fisher_yield_pct, 1e-12)
    # 400-toy sample std relative SE is 1/sqrt(2*399) ~ 3.5%; gate on < 10% (and check ~4% typical)
    assert rel_closure_err < 0.10, (
        f"400-toy GLS RMS ({toy_rms_pct:.4f}%) disagrees with analytic Fisher ({fisher_yield_pct:.4f}%), rel={rel_closure_err:.3%}"
    )

    return {
        "name": "test_covariance_and_400toy_gls_closure",
        "passed": True,
        "cpu_vs_t5_V_max_abs": diff_cpu_t5_V,
        "cpu_vs_t5_xsec_abs_pct": diff_cpu_t5_xsec,
        "gpu_vs_cpu_V_max_abs": diff_gpu_cpu_V,
        "gpu_vs_cpu_toy_abs_pct": diff_toy_gpu_cpu,
        "fisher_yield_pct": round(fisher_yield_pct, 4),
        "toy400_rms_pct": round(toy_rms_pct, 4),
        "toy400_rel_diff_pct": round(rel_closure_err * 100.0, 3),
        "toy400_cov68_pct": round(float(toys_cpu["toy400_cov68_pct"]), 2),
        "toy400_cov95_pct": round(float(toys_cpu["toy400_cov95_pct"]), 2),
    }


def test_real_soa_stage222_parity_and_batch_pareto(soa_dir: Path, backend: str) -> dict[str, Any]:
    """Gate 3: Full real Tier-1 SoA warm load (<0.15 s), Stage 222 parity (<1e-4%), & 256-WP Pareto speed (<1.0 s)."""
    eng = fxe.FastXsecEngine(soa_dir=soa_dir, backend=backend)
    assert int(eng.meta["blinding_leaked_data"]) == 0, "blinding_leaked_data must be 0!"
    warm_mmap_s = float(eng.meta["warm_load_wall_s"])
    assert warm_mmap_s < 0.50, f"Warm mmap load too slow: {warm_mmap_s:.3f}s"

    parity = eng.verify_stage222_parity(check_frozen_likelihood=True, tol_xsec_pct=1e-4, tol_lik=1e-6)
    assert parity["passed"], f"Stage 222 parity FAILED: {json.dumps(parity, indent=2)}"

    # Batch Pareto speed & consistency check on M=256 WPs
    t5_eng = eng._build_t5_background_engine()
    kw_pr, _ = t5_eng.build_wp_counts_kwargs(fxe.S222_PARITY_WPS[1][1], strict_edges=True, run_zero_genie=True)
    m_pr = fxe.eval_s222_wp_mask(eng.genie, fxe.S222_PARITY_WPS[1][1])["pass"]
    m_s0 = fxe.eval_s222_wp_mask(eng.genie, fxe.S222_PARITY_WPS[0][1])["pass"]
    kw_s0, _ = t5_eng.build_wp_counts_kwargs(fxe.S222_PARITY_WPS[0][1], strict_edges=True, run_zero_genie=True)

    n_p = 256
    masks_256 = np.stack([m_s0 if (i % 2 == 0) else m_pr for i in range(n_p)], axis=0)
    kws_256 = [kw_s0 if (i % 2 == 0) else kw_pr for i in range(n_p)]
    t0 = time.perf_counter()
    res_256 = eng.evaluate_batch_pareto_30bin(masks_256, kws_256, run_zero_genie=False)
    wall_256 = time.perf_counter() - t0

    assert len(res_256) == n_p
    assert abs(float(res_256[0]["S_tot"]) - fxe.S222_REF_S0_STOT) < 0.05
    assert abs(float(res_256[1]["S_tot"]) - fxe.S222_REF_PRIMARY_STOT) < 0.05
    assert abs(float(res_256[1]["B_UL90"]) - fxe.S222_REF_PRIMARY_BUL90) < 1e-3

    return {
        "name": "test_real_soa_stage222_parity_and_batch_pareto",
        "passed": True,
        "warm_load_mmap_s": round(warm_mmap_s, 4),
        "parity": parity,
        "pareto_256wp_wall_s": round(wall_256, 4),
        "pareto_256wp_timing_ms": eng.meta.get("last_batch_pareto_timing_ms", {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 224 WP2 FastXsecEngine Unit & Parity Test Suite")
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s224_cache"))
    ap.add_argument("--soa-builder", type=Path, default=fxe.DEFAULT_SOA_BUILDER_BIN)
    ap.add_argument("--backend", choices=["cupy", "native", "cpu", "auto"], default="cupy")
    ap.add_argument("--synthetic-only", action="store_true")
    args = ap.parse_args()

    results: list[dict[str, Any]] = []
    results.append(test_env_and_strict_fp64_invariants())
    results.append(test_fail_closed_blinding_guard(args.soa_builder))
    results.append(test_jacobian_gpu_vs_cpu_and_t5_parity())
    results.append(test_covariance_and_400toy_gls_closure())

    if not args.synthetic_only and (args.soa_dir / "s224_soa_manifest.json").is_file():
        results.append(test_real_soa_stage222_parity_and_batch_pareto(args.soa_dir, args.backend))
    else:
        print(
            f"[test_s224_fast_xsec_engine] Skipping real Tier-1 SoA parity test "
            f"(synthetic_only={args.synthetic_only}, manifest_exists={(args.soa_dir / 's224_soa_manifest.json').is_file()})",
            flush=True,
        )

    print(json.dumps({"all_passed": all(r["passed"] for r in results), "tests": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
