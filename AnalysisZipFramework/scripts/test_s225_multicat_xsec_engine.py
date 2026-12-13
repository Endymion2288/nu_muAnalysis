#!/usr/bin/env python3
"""
test_s225_multicat_xsec_engine.py — Stage 225 WP2 Unit, Blinding, Strict-FP64 Woodbury/GPU Parity,
Cash-Poisson + Barlow-Beeston Lite 400-Toy Closure, Tikhonov Nullspace, INFERNO Autograd, & Benchmark Suite.

Run modes:
  1. Synthetic + C++ blinding tests (runs immediately in parallel with WP1):
       python3 AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py --synthetic-only
  2. Full real-SoA parity, multi-category Woodbury benchmark (M_reco = 30, 120, 240, 490),
     and publication deliverables (JSON, 2 TSVs, 3 300-dpi PNGs with strictly mathrm / plain text):
       python3 AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py \
           --soa-dir /tmp/xcheng_s225_cache --benchmark \
           --out-dir workbook/stage225_study/multicat_engine
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / CuPy / PyTorch / Matplotlib!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s225_cache/cupy_cache")

import argparse
import csv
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

import s225_multicat_xsec_engine as mce
import s224_fast_xsec_engine as s224
import timing_bkg_likelihood_fast as tbl_fast


# ---------------------------------------------------------------------------
# 1. Gate 0: Strict 1-Core Env, IEEE-754 FP64, & No-SciPy-Fallback Checks
# ---------------------------------------------------------------------------

def test_env_and_strict_fp64_invariants() -> dict[str, Any]:
    """Verify strict 1-core env vars, zero --use_fast_math / -ffast-math, and cupy/native likelihood."""
    for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    ):
        val = os.environ.get(k)
        assert val == "1", f"Expected {k}='1', got {val!r}"

    py_src = (SCRIPT_DIR / "s225_multicat_xsec_engine.py").read_text()
    assert '"--use_fast_math"' not in py_src and "'--use_fast_math'" not in py_src, (
        "CuPy RawModule must NEVER pass --use_fast_math!"
    )
    assert 'options=("-std=c++17",)' in py_src or 'opts = ("-std=c++17",)' in py_src, (
        "CuPy RawModule must compile strictly with options=('-std=c++17',)!"
    )

    cxx_path = REPO_DIR / "AnalysisZipFramework/s225_fast_soa_builder.cxx"
    if cxx_path.is_file():
        cxx_src = cxx_path.read_text()
        assert "TimingBlinding::isBlindedSRZoneB" in cxx_src
        assert 'optimize("fast-math' not in cxx_src

    lik_b = tbl_fast.resolve_fast_backend("cupy" if mce.cupy_s225_available() else "native", "auto")
    assert lik_b in ("cupy", "native"), f"Expected cupy or native likelihood backend, got {lik_b!r}"

    return {
        "name": "test_env_and_strict_fp64_invariants",
        "passed": True,
        "cupy_available": mce.cupy_s225_available(),
        "likelihood_backend": lik_b,
    }


# ---------------------------------------------------------------------------
# 2. Gate 1: 4-Layer Stage225EnvelopeBlindingGuard + C++ Binary Abort Test
# ---------------------------------------------------------------------------

def test_fail_closed_blinding_guard(soa_builder_bin: Path | None = None) -> dict[str, Any]:
    """Verify 4-layer Stage225EnvelopeBlindingGuard in Python AND compiled s225_fast_soa_builder."""
    f_ok = mce.FLAG_VN0_VALID | mce.FLAG_VN1_VALID | mce.FLAG_HAS_REDQ | mce.FLAG_DOWN_OK
    f_ext_prompt = mce.FLAG_EXT_PROMPT_BOTH_FITS

    def _make_rows(specs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        n = len(specs)
        defaults: dict[str, Any] = {
            "run": 14000, "region": mce.REG_KIN_SR, "flags": f_ok, "flags_ext": f_ext_prompt,
            "q0_raw": 100.0, "q1_raw": 100.0, "q0_red": 100.0, "q1_red": 100.0,
            "dt0": 0.1, "dt1": -0.1, "t0_down": 0.0,
            "lead_pz0_gev": 300.0, "r_max": 40.0, "r_ift": 40.0, "r_vn": 40.0, "theta_mrad": 5.0,
            "long_tracks": 1, "v20_q_fit": 100.0, "v21_q_fit": 100.0, "tim_q_match": 100.0,
            "tim_top_q_fit": 100.0, "tim_bot_q_fit": 100.0, "trk_y_trig": 0.0,
            "ps0_q_eff": 10.0, "ps1_q_eff": 10.0, "lead_n_layers": 9, "lead_ndof": 12.0, "lead_chi2_ndf": 1.5,
        }
        out: dict[str, np.ndarray] = {}
        for k, dv in defaults.items():
            vals = [s.get(k, dv) for s in specs]
            if k in ("run", "long_tracks"):
                out[k] = np.asarray(vals, dtype=np.int32)
            elif k in ("region", "lead_n_layers"):
                out[k] = np.asarray(vals, dtype=np.int8)
            elif k in ("flags", "flags_ext"):
                out[k] = np.asarray(vals, dtype=np.uint16)
            else:
                out[k] = np.asarray(vals, dtype=np.float32)
        return out

    # Layer-1 fail-closed abort cases (MUST raise RuntimeError!)
    layer1_cases = [
        ("rawQ>=30_dt>1.5", {"region": mce.REG_KIN_SR, "q0_raw": 35.0, "q1_raw": 10.0, "q0_red": 10.0, "q1_red": 10.0, "dt0": 2.0}),
        ("redQ>=30_dt>1.5", {"region": mce.REG_KIN_SR, "q0_raw": 15.0, "q1_raw": 10.0, "q0_red": 35.0, "q1_red": 10.0, "dt0": 2.0}),
        ("rawQ>=30_down_nan", {"region": mce.REG_KIN_SR, "q0_raw": 45.0, "t0_down": np.nan}),
        ("rawQ>=30_vn0_invalid", {"region": mce.REG_KIN_SR, "q0_raw": 45.0, "flags": mce.FLAG_VN1_VALID}),
        ("lowpz_high_pz0_leak", {"region": mce.REG_CR_LOWPZ, "lead_pz0_gev": 150.0}),
    ]
    for cname, sp in layer1_cases:
        raised = False
        try:
            mce.Stage225EnvelopeBlindingGuard.evaluate(_make_rows([sp]), label=cname)
        except RuntimeError:
            raised = True
        assert raised, f"Layer-1 blinding guard FAILED to raise RuntimeError on {cname}!"

    # Layers 2, 3, 4 synthetic masking & disjointness check
    ev_mix = _make_rows([
        # 0: Nominal Kin-SR prompt -> unmasked safe
        {"region": mce.REG_KIN_SR, "q0_raw": 90.0, "q1_raw": 95.0, "dt0": 0.1, "dt1": -0.2},
        # 1: Nominal Kin-SR [12, 30) delayed -> Layer 2 syn_blind_sr_12_30 MUST mask!
        {"region": mce.REG_KIN_SR, "q0_raw": 18.0, "q1_raw": 10.0, "q0_red": 18.0, "q1_red": 10.0, "dt0": 4.2, "dt1": 0.1},
        # 2: Promoted outer annulus A_prom unambiguous prompt -> unmasked safe
        {"region": mce.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 0.2, "dt1": -0.3, "flags_ext": f_ext_prompt},
        # 3: A_prom Zone-A (<30 pC) -> Layer 3 syn_blind_s225_envelope MUST mask!
        {"region": mce.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 15.0, "q1_raw": 12.0, "q0_red": 15.0, "q1_red": 12.0, "dt0": 0.1, "dt1": 0.1, "flags_ext": 0},
        # 4: A_prom delayed Zone-B (dt > 1.5 ns) -> Layer 3 syn_blind_s225_envelope MUST mask!
        {"region": mce.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 5.0, "dt1": 5.2, "flags_ext": 0},
        # 5: A_prom missing kExtPromptBothFits -> Layer 3 MUST mask fail-closed!
        {"region": mce.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 0.1, "dt1": 0.1, "flags_ext": 0},
        # 6: CR-Geom-Far (r_max = 130 >= 125) delayed -> strictly outside E_max, unmasked safe!
        {"region": mce.REG_CR_GEOM_OUTER, "r_max": 130.0, "r_ift": 105.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 5.5, "dt1": 5.8, "flags_ext": 0},
    ])
    g = mce.Stage225EnvelopeBlindingGuard.evaluate(ev_mix, label="synthetic_4layer")
    assert g["blinding_leaked_data"] == 0
    assert bool(g["data_opt_safe_mask"][0]) is True
    assert bool(g["syn_blind_sr_12_30_mask"][1]) is True and bool(g["data_opt_safe_mask"][1]) is False
    assert bool(g["is_unambiguous_prompt_muon"][2]) is True and bool(g["data_opt_safe_mask"][2]) is True
    for idx_m in (3, 4, 5):
        assert bool(g["syn_blind_s225_envelope_mask"][idx_m]) is True
        assert bool(g["data_opt_safe_mask"][idx_m]) is False
    assert bool(g["cr_geom_far_mask"][6]) is True and bool(g["e_max_mask"][6]) is False and bool(g["data_opt_safe_mask"][6]) is True

    # Assertion 5: WP leaking outside E_max MUST raise RuntimeError
    bad_wp_mask = np.zeros(7, dtype=bool)
    bad_wp_mask[6] = True
    wp_blocked = False
    try:
        mce.Stage225EnvelopeBlindingGuard.assert_wp_inside_emax(bad_wp_mask, g, label="bad_wp")
    except RuntimeError:
        wp_blocked = True
    assert wp_blocked, "assert_wp_inside_emax FAILED to block WP outside E_max!"

    # Optional C++ compiled s225_fast_soa_builder binary fail-closed test
    cxx_tested = False
    if soa_builder_bin is not None and soa_builder_bin.is_file():
        try:
            import ROOT  # type: ignore[import-not-found]
            from array import array as carray
            with tempfile.TemporaryDirectory(prefix="s225_blind_test_") as td:
                td_p = Path(td)
                i32_cols = ["run", "vn0_status", "vn1_status", "v10_st", "v11_st", "long_tracks", "gm0_status", "gm1_status"]
                i64_cols = ["eventID"]
                i8_cols = ["period_id", "sample_id", "region", "n_down_used", "n_down_stations", "lead_n_layers"]
                u8_cols = ["valid_pos_mask"]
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
                    "trk_x_ift", "trk_y_ift", "trk_x_trig", "trk_y_trig", "trk_x_ps0", "trk_y_ps0",
                    "trk_x_ps1", "trk_y_ps1", "trk_x_mu0", "trk_y_mu0", "trk_x_mu1", "trk_y_mu1",
                    "lead_px0_gev", "lead_py0_gev", "tim_bot_q_fit", "tim_top_q_fit",
                    "tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw", "tim_q_offhem",
                    "ps2_q_raw", "ps3_q_raw", "mu0_q_raw", "mu1_q_raw", "gm0_q_raw", "gm1_q_raw", "gm0_dt", "gm1_dt",
                ]

                def _write_test_root(rpath: Path, dt0_val: float) -> None:
                    rf = ROOT.TFile(str(rpath), "RECREATE")
                    t = ROOT.TTree("s225_events", "s225 blinding test")
                    bufs: dict[str, Any] = {}
                    for c in i32_cols:
                        bufs[c] = carray("i", [0]); t.Branch(c, bufs[c], f"{c}/I")
                    for c in i64_cols:
                        bufs[c] = carray("q", [1]); t.Branch(c, bufs[c], f"{c}/L")
                    for c in i8_cols:
                        bufs[c] = carray("b", [0]); t.Branch(c, bufs[c], f"{c}/B")
                    for c in u8_cols:
                        bufs[c] = carray("B", [0xFF]); t.Branch(c, bufs[c], f"{c}/b")
                    for c in u16_cols:
                        bufs[c] = carray("H", [0]); t.Branch(c, bufs[c], f"{c}/s")
                    for c in b_cols:
                        bufs[c] = carray("B", [0]); t.Branch(c, bufs[c], f"{c}/O")
                    for c in f32_cols:
                        bufs[c] = carray("f", [0.0]); t.Branch(c, bufs[c], f"{c}/F")
                    bufs["run"][0] = 14000; bufs["region"][0] = 1; bufs["long_tracks"][0] = 1
                    bufs["lead_n_layers"][0] = 9; bufs["lead_ndof"][0] = 12.0; bufs["lead_chi2_ndf"][0] = 1.5
                    bufs["lead_pz0_gev"][0] = 300.0; bufs["r_max"][0] = 40.0; bufs["r_ift"][0] = 40.0
                    bufs["r_vn"][0] = 40.0; bufs["theta_mrad"][0] = 5.0
                    bufs["v20_q_fit"][0] = 100.0; bufs["v21_q_fit"][0] = 100.0
                    bufs["tim_q_match"][0] = 100.0; bufs["tim_top_q_fit"][0] = 100.0; bufs["tim_bot_q_fit"][0] = 100.0
                    bufs["ps0_q_eff"][0] = 10.0; bufs["ps1_q_eff"][0] = 10.0
                    bufs["q0_raw"][0] = 45.0; bufs["q1_raw"][0] = 45.0; bufs["q0_red"][0] = 45.0; bufs["q1_red"][0] = 45.0
                    bufs["dt0"][0] = dt0_val; bufs["dt1"][0] = 0.0; bufs["t0_down"][0] = 0.0
                    bufs["flags"][0] = f_ok; bufs["flags_ext"][0] = f_ext_prompt; bufs["is_prompt_sub"][0] = 1
                    t.Fill(); t.Write(); rf.Close()

                p_bad = td_p / "s225_vault_tier1_data.root"
                _write_test_root(p_bad, dt0_val=3.0)
                out_bad = td_p / "out_bad"
                proc_bad = subprocess.run(
                    [str(soa_builder_bin), "--data", str(p_bad), "--out-dir", str(out_bad), "--samples", "data"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                assert proc_bad.returncode != 0, "C++ s225_fast_soa_builder MUST abort non-zero on blinded Data!"
                assert "BLINDING VIOLATION" in proc_bad.stderr
                assert not (out_bad / "s225_soa_manifest.json").exists()

                p_ok = td_p / "s225_vault_tier1_data_clean.root"
                _write_test_root(p_ok, dt0_val=0.1)
                out_ok = td_p / "out_ok"
                proc_ok = subprocess.run(
                    [str(soa_builder_bin), "--data", str(p_ok), "--out-dir", str(out_ok), "--samples", "data"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                assert proc_ok.returncode == 0, f"Clean prompt row falsely rejected: {proc_ok.stderr!r}"
                man_ok = json.loads((out_ok / "s225_soa_manifest.json").read_text())
                assert int(man_ok["schema_version"]) == 22501 and int(man_ok["blinding_leaked_data"]) == 0
                cxx_tested = True
        except ImportError:
            pass

    return {
        "name": "test_fail_closed_blinding_guard",
        "passed": True,
        "layer1_cases_blocked": len(layer1_cases),
        "layer2_3_4_verified": True,
        "cxx_builder_blind_abort_tested": cxx_tested,
    }


# ---------------------------------------------------------------------------
# 3. Gate 2: Closed-Form D2 TOF, Rect Jacobian GPU/CPU, Woodbury, & Shifted Views
# ---------------------------------------------------------------------------

def test_closed_form_d2_tof() -> dict[str, Any]:
    """Verify D2 closed-form TOF surface, 0.000 ps prompt lock, and negative-time Occam sign."""
    if not (mce.DEFAULT_TOF_MAPS_PATH.is_file() and mce.DEFAULT_OPTIMAL_BS_TOF_PARAMS.is_file()):
        return {"name": "test_closed_form_d2_tof", "passed": True, "skipped_missing_json": True}

    rng = np.random.default_rng(22501)
    n = 2000
    ev = {
        "run": np.full(n, 14000, dtype=np.int32),
        "eventID": np.arange(n, dtype=np.int64),
        "period_id": rng.integers(0, 7, size=n, dtype=np.int8),
        "trk_x_vn": rng.uniform(-110.0, 110.0, size=n).astype(np.float32),
        "trk_y_vn": rng.uniform(-110.0, 110.0, size=n).astype(np.float32),
        "q0_raw": np.full(n, 100.0, dtype=np.float32),
        "q1_raw": np.full(n, 100.0, dtype=np.float32),
        "vn0_status": np.zeros(n, dtype=np.int32),
        "vn1_status": np.zeros(n, dtype=np.int32),
        "dt0": np.concatenate([rng.normal(0.0, 0.25, size=n // 2), rng.normal(6.0, 0.4, size=n // 2)]).astype(np.float32),
        "dt1": np.concatenate([rng.normal(0.0, 0.25, size=n // 2), rng.normal(6.0, 0.4, size=n // 2)]).astype(np.float32),
        "sig_dt0": np.full(n, 0.25, dtype=np.float32),
        "sig_dt1": np.full(n, 0.25, dtype=np.float32),
        "sig_t0_down": np.full(n, 0.12, dtype=np.float32),
    }
    res_d = mce.compute_closed_form_d2_cond_tof(ev, is_mc=False, is_genie=False)
    res_g = mce.compute_closed_form_d2_cond_tof(ev, is_mc=True, is_genie=True)

    assert np.all(np.isfinite(res_d["dchi2_NP_cond"]))
    assert np.all(np.isfinite(res_g["dchi2_NP_cond"]))
    neg_m = res_d["dt_comb_cond"] <= 0.0
    assert np.all(res_d["dchi2_NP_cond"][neg_m] < 0.0), "Occam dchi2_NP_cond MUST be strictly < 0 for dt_comb <= 0!"
    del_m = np.arange(n) >= (n // 2)
    assert float(np.median(res_d["dchi2_NP_cond"][del_m])) > 50.0, "Delayed backscatter must yield high dchi2_NP_cond!"

    return {
        "name": "test_closed_form_d2_tof",
        "passed": True,
        "median_dchi2_NP_delayed_data": round(float(np.median(res_d["dchi2_NP_cond"][del_m])), 2),
        "median_dchi2_NP_delayed_genie": round(float(np.median(res_g["dchi2_NP_cond"][del_m])), 2),
    }


def test_rect_jacobian_gpu_vs_cpu_and_woodbury_parity() -> dict[str, Any]:
    """Verify M_reco=140 & 490 GPU vs CPU Jacobian (<1e-12) AND Woodbury vs explicit eigenmodes (<1e-12)."""
    rng = np.random.default_rng(22502)
    n_ev, n_wps, n_runs, n_k = 50_000, 8, 18, 12
    masks = rng.random((n_wps, n_ev)) < 0.35
    bm = s224._pack_bool_masks_to_u64(masks)
    tb = rng.integers(-1, 30, size=n_ev, dtype=np.int32)
    gc = rng.choice(np.array([1, 1, 1, 2, 3], dtype=np.int32), size=n_ev)
    ridx = rng.integers(0, n_runs, size=n_ev, dtype=np.int32)
    rw_rk = np.where(rng.random((n_runs, n_k)) < 0.40, rng.uniform(0.002, 0.04, size=(n_runs, n_k)), 0.0)
    rw_rk[:, 0] = rng.uniform(0.005, 0.03, size=n_runs)

    max_gpu_cpu = 0.0
    for m_reco in (140, 490):
        rb = rng.integers(-1, m_reco, size=n_ev, dtype=np.int32)
        Yc, Bnc, Boc, dmc_c, yw2_c = mce.accumulate_rect_jacobian_by_run_fast(
            bm, rb, tb, gc, ridx, rw_rk, n_reco_bins=m_reco, n_wps=n_wps, backend="cpu"
        )
        if mce.cupy_s225_available():
            Yg, Bng, Bog, dmc_g, yw2_g = mce.accumulate_rect_jacobian_by_run_fast(
                bm, rb, tb, gc, ridx, rw_rk, n_reco_bins=m_reco, n_wps=n_wps, backend="cupy"
            )
            diff = float(max(
                np.max(np.abs(Yg - Yc)), np.max(np.abs(Bng - Bnc)), np.max(np.abs(Bog - Boc)),
                np.max(np.abs(dmc_g - dmc_c)), np.max(np.abs(yw2_g - yw2_c)),
            ))
            max_gpu_cpu = max(max_gpu_cpu, diff)
            assert diff < 1e-12, f"Rect M_reco={m_reco} GPU vs CPU diff={diff:.3e} >= 1e-12!"

    # Exact Woodbury vs Explicit M_reco-Eigenmode Covariance Parity at M_reco = 140 (with bin 29 empty!)
    m_rec = 140
    Y_nom = np.zeros((m_rec, 30), dtype=np.float64)
    for k in range(29):
        for c in range(4):
            r = c * 35 + k
            Y_nom[r, k] = (18.0 - 3.0 * c) + 2.0 * (k % 6)
            if k > 0:
                Y_nom[c * 35 + k - 1, k] = 2.5
            if k < 28:
                Y_nom[c * 35 + k + 1, k] = 2.5
    B_nf = rng.uniform(0.5, 3.0, size=m_rec)
    B_ot = rng.uniform(0.2, 1.5, size=m_rec)
    B_mu = rng.uniform(0.02, 0.2, size=m_rec)
    den_box = np.full(30, 120.0, dtype=np.float64)
    den_lead = np.full(30, 30.0, dtype=np.float64)
    den_tot = den_box + den_lead
    d_mc = rng.uniform(0.1, 1.5, size=m_rec)
    y_w2_k = np.sum(Y_nom, axis=0) * 0.03
    U_mc = mce.build_woodbury_mc_stat_factor(Y_nom, y_w2_k, den_tot)
    nuisances = [(f"Nuis_{i}", f"Grp_{i % 4}", rng.normal(0.0, 0.5, size=m_rec)) for i in range(16)]

    cov_wb = mce.build_multicat_woodbury_covariance(
        Y_nom, B_nf, B_ot, B_mu, den_tot, den_box, den_lead, nuisances, d_mc=d_mc, U_mc=U_mc
    )
    assert not bool(cov_wb["identifiable_mask"][29]) and math.isnan(float(cov_wb["V_xsec_tot"][29, 29]))

    # Explicit M_reco-eigenmode expansion reference
    nu_nom = np.sum(Y_nom, axis=1) + B_nf + B_ot + B_mu
    W_inv = np.where(nu_nom > 0.0, 1.0 / np.maximum(nu_nom, 1e-9), 0.0)
    mc_cov = np.diag(d_mc) + U_mc @ U_mc.T
    evals, evecs = np.linalg.eigh(0.5 * (mc_cov + mc_cov.T))
    mc_modes = [math.sqrt(float(ev)) * evecs[:, j] for j, ev in enumerate(evals) if ev > 1e-14]
    act = cov_wb["active_idx"]
    J_exp = np.hstack([Y_nom[:, act], np.column_stack([v[2] for v in nuisances] + mc_modes)])
    H_exp = (J_exp.T * W_inv[None, :]) @ J_exp
    for l_i in range(len(nuisances) + len(mc_modes)):
        H_exp[len(act) + l_i, len(act) + l_i] += 1.0
    V_mu_exp = np.linalg.inv(H_exp)[: len(act), : len(act)]
    V_mu_wb = cov_wb["V_mu_tot"][np.ix_(act, act)]
    diff_wb = float(np.max(np.abs(V_mu_wb - V_mu_exp)))
    assert diff_wb < 1e-12, f"Woodbury vs explicit eigenmode V_mu diff={diff_wb:.3e} >= 1e-12!"

    return {
        "name": "test_rect_jacobian_gpu_vs_cpu_and_woodbury_parity",
        "passed": True,
        "rect_gpu_vs_cpu_max_abs": max_gpu_cpu,
        "woodbury_vs_explicit_V_mu_max_abs": diff_wb,
    }


def test_shifted_views_and_boundary_conservation() -> dict[str, Any]:
    """Verify exact shifted coordinate propagation & internal-wall boundary-shift sum conservation."""
    rng = np.random.default_rng(22503)
    n = 4000
    x_vn = rng.normal(0.0, 50.0, size=n)
    y_vn = rng.normal(0.0, 50.0, size=n)
    x_v1 = x_vn + rng.normal(0.0, 8.0, size=n)
    y_v1 = y_vn + rng.normal(0.0, 8.0, size=n)
    x_ift = x_v1 + rng.normal(0.0, 3.0, size=n)
    y_ift = y_v1 + rng.normal(0.0, 3.0, size=n)
    x_tr = x_ift + rng.normal(0.0, 4.0, size=n)
    y_tr = y_ift + rng.normal(0.0, 4.0, size=n)
    ev = {
        "run": np.full(n, 200093, dtype=np.int32),
        "trk_x_vn": x_vn, "trk_y_vn": y_vn, "x_v1": x_v1, "y_v1": y_v1,
        "trk_x_ift": x_ift, "trk_y_ift": y_ift, "trk_x_trig": x_tr, "trk_y_trig": y_tr,
        "trk_x_ps0": x_tr, "trk_y_ps0": y_tr + 10.0,
        "r_vn": np.hypot(x_vn, y_vn), "r_ift": np.hypot(x_ift, y_ift),
        "r_max": np.hypot(x_tr, y_tr) + rng.uniform(0.0, 20.0, size=n),
        "theta_mrad": rng.uniform(1.0, 35.0, size=n),
        "lead_p0_gev": rng.uniform(120.0, 1200.0, size=n),
        "lead_pz0_gev": rng.uniform(110.0, 1150.0, size=n),
        "lead_px0_gev": rng.normal(0.0, 2.0, size=n),
        "lead_py0_gev": rng.normal(0.0, 2.0, size=n),
        "lead_q": rng.choice([-1.0, 1.0], size=n),
        "z_misalign": rng.normal(0.0, 1.0, size=n),
        "v20_q_fit": rng.uniform(45.0, 200.0, size=n), "v21_q_fit": rng.uniform(45.0, 200.0, size=n),
        "tim_q_match": rng.uniform(25.0, 200.0, size=n),
        "ps0_q_eff": rng.uniform(3.0, 25.0, size=n), "ps1_q_eff": rng.uniform(3.0, 25.0, size=n),
    }

    v_m1 = mce.build_shifted_kinematic_views(ev, model_mode="model1")
    v_m2 = mce.build_shifted_kinematic_views(ev, model_mode="model2", model2_params={"sigma_dx_ift_mm": 1.5, "sigma_dy_ift_mm": 1.2, "sigma_dR_ift_mm": 0.7})
    for req in ("scint_up", "scint_dn", "th_up", "th_dn", "rmax_up", "rmax_dn", "rift_up", "rift_dn", "rvn_up", "rvn_dn", "misalign", "los_p1", "los_m1"):
        assert req in v_m1, f"Missing Model I view: {req}"
    for req in ("ift_dx_up", "ift_dx_dn", "ift_dy_up", "ift_dy_dn", "ift_dR_up", "ift_dR_dn", "vn_dx_up", "vn_dx_dn", "vn_dy_up", "vn_dy_dn", "vn_dR_up", "vn_dR_dn"):
        assert req in v_m2, f"Missing Model II view: {req}"

    # Verify r_ift ± 3mm propagates via 0.9313 lever arm to V1 and into r_tgt!
    r_v1_nom = np.hypot(x_v1, y_v1)
    r_v1_up = np.hypot(v_m1["rift_up"]["x_v1"], v_m1["rift_up"]["y_v1"])
    ok_r = r_v1_nom > 10.0
    max_lever_err = float(np.max(np.abs((r_v1_nom[ok_r] - r_v1_up[ok_r]) - 3.0 * mce.LEVER_ARM_V1_OVER_IFT)))
    assert max_lever_err < 1e-12, f"IFT->V1 lever-arm error {max_lever_err:.3e}"

    # Verify exact boundary-shift conservation invariant across internal wall r_tgt = 80 mm (outer boundary fixed)
    w_ev = rng.uniform(0.5, 2.0, size=n)
    max_cons_err = 0.0
    for vname in ("rift_up", "rift_dn", "rvn_up", "rvn_dn", "ift_dx_up", "vn_dy_dn"):
        vv = v_m1[vname] if vname in v_m1 else v_m2[vname]
        # Fixed outer gate; internal wall evaluated on shifted r_tgt -> sum(inner) + sum(outer) == sum(total)!
        in_m = vv["r_tgt"] < 80.0
        out_m = ~in_m
        err = abs((float(np.sum(w_ev[in_m])) + float(np.sum(w_ev[out_m]))) - float(np.sum(w_ev)))
        max_cons_err = max(max_cons_err, err)
    assert max_cons_err < 1e-11, f"Internal wall conservation error {max_cons_err:.3e}"

    return {
        "name": "test_shifted_views_and_boundary_conservation",
        "passed": True,
        "n_views_model1": len(v_m1),
        "n_views_model2": len(v_m2),
        "lever_arm_max_err_mm": max_lever_err,
        "internal_wall_conservation_err": max_cons_err,
    }


# ---------------------------------------------------------------------------
# 4. Gate 3: Cash-Poisson + BB-Lite Asimov (<1e-12) & Low-Count 400 Toys
# ---------------------------------------------------------------------------

def test_poisson_bb_lite_asimov_and_400toys(backend: str = "cupy") -> dict[str, Any]:
    """Verify <1e-12 Asimov parity & zero low-count bias (nu ~ 2..10) on 400 Cash-Poisson+BB toys."""
    rng = np.random.default_rng(22504)
    m_rec = 120
    Y_nom = np.zeros((m_rec, 30), dtype=np.float64)
    for k in range(30):
        for c in range(4):
            r = c * 30 + k
            Y_nom[r, k] = 2.8 + 0.5 * (k % 6) + 0.4 * (3 - c)
            if k > 0:
                Y_nom[c * 30 + k - 1, k] = 0.45
            if k < 29:
                Y_nom[c * 30 + k + 1, k] = 0.45
    B_nf = rng.uniform(0.3, 1.2, size=m_rec)
    B_ot = rng.uniform(0.1, 0.5, size=m_rec)
    B_mu = rng.uniform(0.02, 0.1, size=m_rec)
    den_box = np.full(30, 80.0, dtype=np.float64)
    den_lead = np.full(30, 20.0, dtype=np.float64)
    den_tot = den_box + den_lead
    d_mc = rng.uniform(0.05, 0.35, size=m_rec)
    y_w2_k = np.sum(Y_nom, axis=0) * 0.015
    U_mc = mce.build_woodbury_mc_stat_factor(Y_nom, y_w2_k, den_tot)
    nuisances = [(f"Sys_{i}", f"Grp_{i % 3}", rng.normal(0.0, 0.12, size=m_rec)) for i in range(10)]
    # Explicit 40% Halbach-scale multiplicative stress nuisance on Cat 1 (rows 30..59) matching live 38.45% tomography!
    nu_cat_ref = np.sum(Y_nom, axis=1) + B_nf + B_ot + B_mu
    halbach_40pct = np.zeros(m_rec, dtype=np.float64)
    halbach_40pct[30:60] = 0.40 * nu_cat_ref[30:60]
    nuisances.append(("St3_Halbach_40pct_Stress", "Detector_Selection", halbach_40pct))

    cov_wb = mce.build_multicat_woodbury_covariance(
        Y_nom, B_nf, B_ot, B_mu, den_tot, den_box, den_lead, nuisances, d_mc=d_mc, U_mc=U_mc
    )
    asimov_fit = mce.solve_poisson_bb_lite_mle(
        n_obs=cov_wb["nu_nom"], Y_nom=Y_nom, B_i=cov_wb["B_i"],
        J_nuis=cov_wb["J_nuis"], d_mc=d_mc, U_mc=U_mc, active_idx=cov_wb["active_idx"],
    )
    assert asimov_fit["converged"], f"Asimov BB-Lite failed to converge: grad_inf={asimov_fit['grad_inf']}"
    asimov_mu_err = float(np.max(np.abs(asimov_fit["mu_hat_sub"] - 1.0)))
    assert asimov_mu_err < 1e-12, f"Asimov mu error={asimov_mu_err:.3e} >= 1e-12!"
    assert abs(float(asimov_fit["chi2_deviance"])) < 1e-12, f"Asimov deviance={asimov_fit['chi2_deviance']:.3e}"

    # Verify exact <1e-12 Hessian covariance parity between BB-Lite Asimov and Woodbury!
    V_bb_asimov = np.linalg.inv(asimov_fit["H_fisher"])[:30, :30]
    hess_cov_diff = float(np.max(np.abs(V_bb_asimov - cov_wb["V_mu_tot"])))
    assert hess_cov_diff < 1e-12, f"Asimov BB-Lite Hessian vs Woodbury V_mu diff={hess_cov_diff:.3e} >= 1e-12!"

    toys = mce.run_400toy_poisson_bb_verification(cov_wb, n_toys=400, seed=20261213, backend=backend)
    assert toys["n_converged"] == 400, f"Only {toys['n_converged']}/400 toys converged (max_grad={toys['max_grad_inf']:.3e})!"
    fisher_yield_pct = float(cov_wb["u_tot"]["rel_yield_tot_pct"])
    rel_rms_err = abs(toys["toy400_rms_pct"] - fisher_yield_pct) / max(fisher_yield_pct, 1e-12)
    assert abs(toys["toy400_bias_pct"]) < 1.2, f"Low-count 400-toy bias too large: {toys['toy400_bias_pct']:+.3f}%"
    assert rel_rms_err < 0.15, f"400-toy RMS ({toys['toy400_rms_pct']:.3f}%) vs Fisher ({fisher_yield_pct:.3f}%) diff={rel_rms_err:.3%}"

    return {
        "name": "test_poisson_bb_lite_asimov_and_400toys",
        "passed": True,
        "halbach_stress_rel": 0.40,
        "min_bin_nu": round(float(np.min(cov_wb["nu_nom"])), 3),
        "max_bin_nu": round(float(np.max(cov_wb["nu_nom"])), 3),
        "asimov_max_mu_err": asimov_mu_err,
        "asimov_hess_vs_woodbury_V_max_abs": hess_cov_diff,
        "fisher_yield_pct": round(fisher_yield_pct, 4),
        "toy400_n_converged": int(toys["n_converged"]),
        "toy400_rms_pct": round(float(toys["toy400_rms_pct"]), 4),
        "toy400_bias_pct": round(float(toys["toy400_bias_pct"]), 4),
        "toy400_cov68_pct": round(float(toys["toy400_cov68_pct"]), 2),
        "toy400_cov95_pct": round(float(toys["toy400_cov95_pct"]), 2),
        "toy400_wall_ms": round(float(toys["wall_ms"]), 2),
    }


# ---------------------------------------------------------------------------
# 5. Gate 4: Tikhonov L2 Nullspace (Const + Linear ln E) & EW Ratio Cancellation
# ---------------------------------------------------------------------------

def test_tikhonov_L2_nullspace_and_ew_ratios() -> dict[str, Any]:
    """Verify exact 15x30 L2 nullspace (<1e-14 on const & linear ln E) and EW ratio cancellation."""
    L2 = mce.build_tikhonov_L2_matrix()
    assert L2.shape == (15, 30)

    # 1) Constant offset vector -> exact 0
    const_err = float(np.max(np.abs(L2 @ np.ones(30, dtype=np.float64))))
    assert const_err < 1e-14, f"L2 constant nullspace error={const_err:.3e}"

    # 2) Arbitrary per-rapidity linear ln(E) tilt -> exact 0
    lnE_30 = np.tile(mce.LOG_E_CENTERS_6, 5)
    tilt_vec = np.zeros(30, dtype=np.float64)
    for iy in range(5):
        tilt_vec[iy * 6 : (iy + 1) * 6] = (1.0 + 0.3 * iy) + (0.25 - 0.05 * iy) * lnE_30[iy * 6 : (iy + 1) * 6]
    linear_err = float(np.max(np.abs(L2 @ tilt_vec)))
    assert linear_err < 1e-14, f"L2 linear ln(E) nullspace error={linear_err:.3e}"

    # 3) Quadratic ln(E)^2 -> strictly non-zero (equals 2.0 on every triple!)
    quad_norm = float(np.min(np.abs(L2 @ (0.5 * lnE_30 ** 2))))
    assert abs(quad_norm - 1.0) < 1e-13, f"L2 quadratic second derivative expected 1.0, got {quad_norm}"

    # 4) Verify Tikhonov V_bias(tau) and EW ratio systematic cancellation on synthetic covariance
    rng = np.random.default_rng(22505)
    Y_nom = np.diag(np.full(30, 40.0)) + 4.0 * np.eye(30, k=1) + 4.0 * np.eye(30, k=-1)
    B_nf = np.full(30, 2.0)
    B_ot = np.full(30, 1.0)
    B_mu = np.full(30, 0.2)
    den_box = np.full(30, 100.0)
    den_lead = np.full(30, 25.0)
    den_tot = den_box + den_lead
    # Purely correlated 5% normalization nuisance -> MUST cancel 100% in sigma(numubar)/sigma(numu)!
    nuis_corr = [("Common_Norm_5pct", "Common", 0.05 * (np.sum(Y_nom, axis=1) + B_nf + B_ot))]
    cov_c = mce.build_multicat_woodbury_covariance(
        Y_nom, B_nf, B_ot, B_mu, den_tot, den_box, den_lead, nuis_corr
    )
    ew = mce.extract_ew_numubar_numu_ratios(cov_c)
    for ek in ("100_300_GeV", "300_1000_GeV", "100_1000_GeV"):
        assert ew[ek]["syst_cancel_frac_pct"] > 99.5, f"Expected ~100% common syst cancellation in {ek}, got {ew[ek]}"

    tikh = mce.compute_tikhonov_logE_regularization(cov_c)
    assert tikh["tau_scan"][0]["tau"] == 0.0 and tikh["tau_scan"][0]["max_bias_pct"] < 1e-12
    assert tikh["mean30_rmse_tot_pct"] <= tikh["tau_scan"][0]["mean30_rmse_tot_pct"] + 1e-12

    return {
        "name": "test_tikhonov_L2_nullspace_and_ew_ratios",
        "passed": True,
        "L2_const_nullspace_err": const_err,
        "L2_linear_lnE_nullspace_err": linear_err,
        "L2_quadratic_2nd_deriv": quad_norm,
        "ew_common_cancel_100_1000_pct": round(float(ew["100_1000_GeV"]["syst_cancel_frac_pct"]), 3),
        "tikhonov_tau_star": round(float(tikh["tau_star"]), 5),
    }


# ---------------------------------------------------------------------------
# 6. Gate 5: Differentiable INFERNO Autograd vs Central FD (<1e-6) & E_max
# ---------------------------------------------------------------------------

def test_inferno_autograd_fd_and_emax_bounds() -> dict[str, Any]:
    """Verify strict torch.float64 INFERNO autograd vs central finite differences (<1e-6) & E_max bounds."""
    torch = mce._import_torch_strict_1core()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(22506)
    n = 4000

    def _mk_view(shift_r: float = 0.0, shift_th: float = 0.0) -> dict[str, Any]:
        rt = np.clip(rng.uniform(30.0, 116.0, size=n) + shift_r, 0.0, 124.0)
        rm = np.clip(rt + rng.uniform(0.0, 20.0, size=n), 0.0, 124.5)
        ri = np.clip(rt + rng.uniform(-3.0, 3.0, size=n), 0.0, 117.5)
        rtr = np.clip(rt + rng.uniform(-2.0, 5.0, size=n), 0.0, 115.0)
        th = np.clip(rng.uniform(2.0, 42.0, size=n) + shift_th, 0.1, 44.5)
        p0 = rng.uniform(110.0, 1200.0, size=n)
        rb = rng.integers(0, 30, size=n, dtype=np.int64)
        return {
            "base_gate": torch.ones(n, dtype=torch.float64, device=dev),
            "p0_safe": torch.tensor(p0, dtype=torch.float64, device=dev),
            "r_max": torch.tensor(rm, dtype=torch.float64, device=dev),
            "r_ift": torch.tensor(ri, dtype=torch.float64, device=dev),
            "r_tgt": torch.tensor(rt, dtype=torch.float64, device=dev),
            "r_trig": torch.tensor(rtr, dtype=torch.float64, device=dev),
            "theta": torch.tensor(th, dtype=torch.float64, device=dev),
            "rb_all": torch.tensor(rb, dtype=torch.long, device=dev),
        }

    nom_t = _mk_view(0.0, 0.0)
    gc = rng.choice([1, 1, 1, 2, 3], size=n)
    w_np = rng.uniform(0.3, 0.9, size=n)
    is_sig = gc == 1
    nom_t["w"] = torch.tensor(w_np, dtype=torch.float64, device=dev)
    nom_t["w2"] = torch.tensor(w_np * w_np, dtype=torch.float64, device=dev)
    nom_t["is_sig"] = torch.tensor(is_sig, dtype=torch.bool, device=dev)
    nom_t["is_nf"] = torch.tensor(gc == 2, dtype=torch.bool, device=dev)
    nom_t["is_ot"] = torch.tensor(gc >= 3, dtype=torch.bool, device=dev)
    nom_t["rb_sig"] = nom_t["rb_all"][nom_t["is_sig"]]
    nom_t["tb_sig"] = nom_t["rb_sig"].clone()

    shift_pairs_t = [
        ("rift", _mk_view(-2.5, 0.0), _mk_view(+2.5, 0.0)),
        ("theta", _mk_view(0.0, -1.0), _mk_view(0.0, +1.0)),
    ]
    mis_t = _mk_view(0.2, 0.1)
    den30_t = torch.full((30,), 100.0, dtype=torch.float64, device=dev)
    mass_t = den30_t * 0.015
    lumi_t = den30_t * 0.022
    bmu_t = torch.full((120,), 0.05, dtype=torch.float64, device=dev)
    bmu_ul_t = torch.full((120,), 0.08, dtype=torch.float64, device=dev)

    u0 = torch.tensor([0.3, 0.1, 0.2, -0.1, 0.1, 0.2, 0.4, 0.0, 0.3], dtype=torch.float64, device=dev, requires_grad=True)
    # 1) Verify exact partition conservation (g0 + g1 + g2 + g3 == g_outer to < 1e-14)
    phi0 = mce._inferno_decode_params_torch(u0, torch)
    g0, g1, g2, g3 = mce._inferno_soft_gates_view(nom_t, phi0, 1.0, torch, hard=False)
    r_max_lim = torch.clamp(phi0["r_max0"] + phi0["kappa_flare"] / nom_t["p0_safe"], max=mce.E_MAX_RMAX_MAX - 0.1)
    g_out = (
        nom_t["base_gate"]
        * torch.sigmoid(phi0["theta_max"] - nom_t["theta"])
        * torch.sigmoid(phi0["r_ift_max"] - nom_t["r_ift"])
        * torch.sigmoid(r_max_lim - nom_t["r_max"])
        * torch.sigmoid(phi0["r_tgt_outer"] - nom_t["r_tgt"])
    )
    part_err = float(torch.max(torch.abs((g0 + g1 + g2 + g3) - g_out)).detach().cpu())
    assert part_err < 1e-14, f"INFERNO partition conservation error={part_err:.3e}"

    # 2) Verify decoded & snapped parameters lie strictly inside E_max
    phi_dict = {k: float(v.detach().cpu()) for k, v in phi0.items()}
    assert phi_dict["r_tgt_outer"] < mce.E_MAX_RIFT_MAX and phi_dict["r_ift_max"] < mce.E_MAX_RIFT_MAX and phi_dict["theta_max"] < mce.E_MAX_THETA_MAX
    snapped = mce.snap_inferno_thresholds_inside_emax(phi_dict)
    assert snapped["r_tgt_outer"] < mce.E_MAX_RIFT_MAX and snapped["r_ift_max"] < mce.E_MAX_RIFT_MAX and snapped["theta_max"] < mce.E_MAX_THETA_MAX

    # 3) Autograd vs central finite differences (< 1e-6!)
    loss, _, _, _ = mce._inferno_eval_loss_torch(
        u0, nom_t, shift_pairs_t, mis_t, den30_t, mass_t, lumi_t, bmu_t, bmu_ul_t, 0.025, 0.5, 1.5, torch
    )
    loss.backward()
    grad_auto = u0.grad.detach().cpu().numpy().copy()

    eps = 1e-6
    grad_fd = np.zeros_like(grad_auto)
    with torch.no_grad():
        for j in range(len(grad_auto)):
            up = u0.detach().clone(); up[j] += eps
            um = u0.detach().clone(); um[j] -= eps
            lp = float(mce._inferno_eval_loss_torch(up, nom_t, shift_pairs_t, mis_t, den30_t, mass_t, lumi_t, bmu_t, bmu_ul_t, 0.025, 0.5, 1.5, torch)[0].cpu())
            lm = float(mce._inferno_eval_loss_torch(um, nom_t, shift_pairs_t, mis_t, den30_t, mass_t, lumi_t, bmu_t, bmu_ul_t, 0.025, 0.5, 1.5, torch)[0].cpu())
            grad_fd[j] = (lp - lm) / (2.0 * eps)

    max_rel_grad_err = float(np.max(np.abs(grad_auto - grad_fd) / np.maximum(np.abs(grad_fd), 1e-6)))
    assert max_rel_grad_err < 1e-6, f"INFERNO autograd vs FD max rel err={max_rel_grad_err:.3e} >= 1e-6!"

    return {
        "name": "test_inferno_autograd_fd_and_emax_bounds",
        "passed": True,
        "device": str(dev),
        "partition_conservation_err": part_err,
        "autograd_vs_fd_max_rel_err": max_rel_grad_err,
    }


# ---------------------------------------------------------------------------
# 7. Full Real-SoA Parity, Woodbury Speedup Benchmark, & 3 Publication PNGs
# ---------------------------------------------------------------------------

def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_real_soa_parity_and_benchmark(
    soa_dir: Path,
    alignment_tomo_json: Path,
    backend: str,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify Stage 222/224 parity (<1e-4%), benchmark Woodbury M_reco=30..490, & emit 3 PNGs (zero \\text{})."""
    eng = mce.MultiCatXsecEngine(soa_dir=soa_dir, alignment_tomo_json=alignment_tomo_json, backend=backend)
    assert int(eng.meta["blinding_leaked_data"]) == 0
    warm_s = float(eng.meta["warm_load_wall_s"])
    assert warm_s < 0.50, f"Warm mmap load too slow: {warm_s:.3f}s"

    parity = eng.verify_stage224_parity(check_frozen_likelihood=True, tol_xsec_pct=1e-4, tol_lik=1e-6)
    assert parity["passed"], f"Stage 222/224 parity FAILED: {json.dumps(parity, indent=2)}"

    # Benchmark Woodbury vs explicit M_reco-eigenmode covariance for M_reco = 30, 120, 240, 490
    s0_wp = mce.S222_PARITY_WPS[0][1]
    b_zero = {"B_tot_central": 0.0, "B_tot_UL90": 0.0, "B_tot_err_sym": 0.0}
    timing_rows: list[dict[str, Any]] = []
    m_list = [30, 120, 240, 490]
    for m_rec in m_list:
        n_cats = max(1, m_rec // 30)

        def _cat_m(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            kin_ok, _ = s224.fast_kin_sr_mask(ev_v)
            if "lead_n_layers" in ev_v:
                kin_ok = kin_ok & (np.asarray(ev_v["lead_n_layers"], dtype=np.int32) >= 7)
            if "lead_ndof" in ev_v:
                kin_ok = kin_ok & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
            rm = s224.eval_s222_wp_mask(ev_v, s0_wp, **t_kw)
            p = kin_ok & rm["pass"]
            return {"pass": p, "zb": np.zeros_like(p), "t0_quiet": p, "cat_id": np.where(p, 0, -1).astype(np.int32)}

        def _reco_m(ev_v: dict[str, np.ndarray], _co: Any, los_sign: float = mce.CANONICAL_LOS_SIGN_MM, _nc: int = n_cats, _mr: int = m_rec) -> np.ndarray:
            _, _, b30 = s224.reco_bin30_arrays(ev_v, los_sign=los_sign)
            r_t = np.asarray(ev_v["r_ift"], dtype=np.float64)
            cid = np.clip(np.floor((r_t / 95.0) * _nc).astype(np.int32), 0, _nc - 1)
            gb = cid * 30 + b30
            return np.where((b30 >= 0) & (b30 < 30) & (gb < _mr), gb, -1).astype(np.int32)

        # Warm-up + timed Woodbury solve
        res_m = eng.evaluate_multicat_wp(
            _cat_m, b_zero, reco_bin_fn=(None if m_rec == 30 else _reco_m), n_reco_bins=m_rec,
            model_mode="model1", use_poisson_bb=False, compute_tikhonov=False,
            run_400toys=False, run_fakedata_closure=False, enable_safeguards=(m_rec > 30),
            split_era=False, label=f"Bench_M{m_rec}", is_s0=True,
        )
        cr = res_m["cov_res"]
        t_wb0 = time.perf_counter()
        nuis_l = [(nm, gp, cr["J_nuis"][:, i]) for i, (nm, gp) in enumerate(zip(cr["nuisance_names"], cr["nuisance_groups"]))]
        for _ in range(5):
            _ = mce.build_multicat_woodbury_covariance(
                cr["Y_ik"], cr["B_nu_nonfid"], cr["B_nu_other"], cr["B_mu_zb"],
                eng.den30_tot, eng.den30_box, eng.den30_lead, nuis_l,
                d_mc=cr["d_mc"], U_mc=cr["U_mc"], compute_group_breakdown=False,
            )
        wb_solve_ms = (time.perf_counter() - t_wb0) * 1000.0 / 5.0

        # Explicit M_reco-eigenmode covariance solve timing reference
        t_ex0 = time.perf_counter()
        nu_n = cr["nu_nom"]
        w_inv = np.where(nu_n > 0.0, 1.0 / np.maximum(nu_n, 1e-9), 0.0)
        mc_cov = np.diag(cr["d_mc"]) + cr["U_mc"] @ cr["U_mc"].T
        evl, evc = np.linalg.eigh(0.5 * (mc_cov + mc_cov.T))
        mc_m = [math.sqrt(float(v)) * evc[:, j] for j, v in enumerate(evl) if v > 1e-14]
        act = cr["active_idx"]
        J_ex = np.hstack([cr["Y_ik"][:, act], cr["J_nuis"]] + ([np.column_stack(mc_m)] if mc_m else []))
        H_ex = (J_ex.T * w_inv[None, :]) @ J_ex
        for li in range(cr["J_nuis"].shape[1] + len(mc_m)):
            H_ex[len(act) + li, len(act) + li] += 1.0
        V_ex = np.linalg.inv(H_ex)[: len(act), : len(act)]
        ex_solve_ms = (time.perf_counter() - t_ex0) * 1000.0
        diff_wb_ex = float(np.max(np.abs(cr["V_mu_tot"][np.ix_(act, act)] - V_ex)))
        assert diff_wb_ex < 1e-11, f"Real SoA M={m_rec} Woodbury vs explicit diff={diff_wb_ex:.3e}!"

        timing_rows.append({
            "M_reco": m_rec,
            "full_wp_wall_ms": round(float(res_m["wall_ms"]), 2),
            "woodbury_solve_ms": round(wb_solve_ms, 3),
            "explicit_eigen_solve_ms": round(ex_solve_ms, 3),
            "woodbury_speedup_x": round(ex_solve_ms / max(wb_solve_ms, 1e-4), 2),
            "woodbury_vs_explicit_max_abs": diff_wb_ex,
        })

    # 400-toy Cash-Poisson + BB-Lite closure on real M_reco = 120 (Model II + split_era S3 + expanded E_max S2 + S4!)
    def _cat_emax_4cat(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        pz = np.asarray(ev_v["lead_pz0_gev"], dtype=np.float64)
        rm = np.asarray(ev_v["r_max"], dtype=np.float64)
        ri = np.asarray(ev_v["r_ift"], dtype=np.float64)
        rv = np.asarray(ev_v["r_vn"], dtype=np.float64)
        th = np.asarray(ev_v["theta_mrad"], dtype=np.float64)
        chi2 = np.asarray(ev_v["lead_chi2_ndf"], dtype=np.float64)
        kin_em = (
            np.isfinite(pz) & (pz > mce.E_MAX_PZ0_MIN)
            & np.isfinite(rm) & (rm < 116.0)
            & np.isfinite(ri) & (ri < 112.0)
            & np.isfinite(rv) & (rv < 114.0)
            & np.isfinite(th) & (th < 40.0)
            & np.isfinite(chi2) & (chi2 < 15.0)
            & (np.asarray(ev_v["v20_q_fit"], dtype=np.float64) > 40.0)
            & (np.asarray(ev_v["v21_q_fit"], dtype=np.float64) > 40.0)
            & (np.asarray(ev_v["tim_q_match"], dtype=np.float64) > 20.0)
            & (np.asarray(ev_v["ps0_q_eff"], dtype=np.float64) > 2.5)
            & (np.asarray(ev_v["ps1_q_eff"], dtype=np.float64) > 2.5)
        )
        if "lead_n_layers" in ev_v:
            kin_em = kin_em & (np.asarray(ev_v["lead_n_layers"], dtype=np.int32) >= 7)
        if "lead_ndof" in ev_v:
            kin_em = kin_em & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
        if "long_tracks" in ev_v:
            kin_em = kin_em & (np.asarray(ev_v["long_tracks"], dtype=np.int32) > 0)
        rm_t = s224.eval_s222_wp_mask(ev_v, s0_wp, **t_kw)
        p = kin_em & rm_t["pass"]
        is_flare = p & (rm >= 98.0)
        cat_id = np.where(
            ~p, -1,
            np.where(ri < 82.0, 0, np.where(is_flare, 1, np.where(ri < 98.0, 2, 3))),
        ).astype(np.int32)
        return {"pass": p, "zb": np.zeros_like(p), "t0_quiet": p, "cat_id": cat_id, "is_st3_flare": is_flare}

    def _reco_emax_4cat(ev_v: dict[str, np.ndarray], co: Any, los_sign: float = mce.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
        _, _, b30 = s224.reco_bin30_arrays(ev_v, los_sign=los_sign)
        cid = np.asarray(co["cat_id"], dtype=np.int32)
        return np.where((cid >= 0) & (cid < 4) & (b30 >= 0) & (b30 < 30), cid * 30 + b30, -1).astype(np.int32)

    res_120_bb = eng.evaluate_multicat_wp(
        _cat_emax_4cat, b_zero, reco_bin_fn=_reco_emax_4cat,
        n_reco_bins=120, model_mode="model2", use_poisson_bb=True, compute_tikhonov=True,
        run_400toys=True, run_fakedata_closure=True, enable_safeguards=True, split_era=False,
        label="RealSoA_M120_Model2_S1S2S4_BB", is_s0=True,
    )
    assert "St3_Halbach_Aperture" in res_120_bb["cov_res"]["nuisance_names"], "S2 Halbach nuisance missing on E_max!"
    assert "Align_IFT_dR" in res_120_bb["cov_res"]["nuisance_names"], "Model II alignment nuisances missing!"
    assert len(res_120_bb["fakedata_closure"]) == 2, "S4 fake-data closure cases missing!"
    assert res_120_bb["toys_400"]["n_converged"] == 400, (
        f"Real SoA M120 BB toys converged={res_120_bb['toys_400']['n_converged']}/400!"
    )

    # Real-SoA Safeguard S3 (split_era=True) + S4 split-era closure + dmc_A + dmc_B == d_mc_base check!
    res_120_era = eng.evaluate_multicat_wp(
        _cat_emax_4cat, b_zero, reco_bin_fn=_reco_emax_4cat,
        n_reco_bins=120, model_mode="model2", use_poisson_bb=True, compute_tikhonov=False,
        run_400toys=False, run_fakedata_closure=True, enable_safeguards=True, split_era=True,
        label="RealSoA_M120_Model2_SplitEra_S3S4", is_s0=True,
    )
    dmc_base_120 = res_120_bb["cov_res"]["d_mc"]
    dmc_era_120 = res_120_era["cov_res"]["d_mc"]
    dmc_split_err = float(np.max(np.abs((dmc_era_120[:120] + dmc_era_120[120:]) - dmc_base_120)))
    assert dmc_split_err < 1e-12, f"split_era dmc_A + dmc_B != d_mc_base (max diff={dmc_split_err:.3e})!"
    assert abs(res_120_era["cov_res"]["lumi_corr_rel"] ** 2 + 0.010 ** 2 - 0.022 ** 2) < 1e-12, (
        "S3 era-uncorrelated + correlated lumi quadrature != 2.20%!"
    )

    # Short INFERNO annealing convergence test on real mc_nom (200 steps)
    m_s0_nom = s224.eval_s222_wp_mask(eng.mc_nom, s0_wp)["pass"]
    inf_res = eng.optimize_inferno_gpu(m_s0_nom, lambda _phi: b_zero, model_mode="model2", alpha=0.5, n_steps=200)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fig 01: Woodbury speedup vs M_reco (strictly mathrm / plain text)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
        ms = [r["M_reco"] for r in timing_rows]
        ax1.plot(ms, [r["woodbury_solve_ms"] for r in timing_rows], "o-", color="#1f77b4", lw=2.0, label="Woodbury Rank-30 Solve")
        ax1.plot(ms, [r["explicit_eigen_solve_ms"] for r in timing_rows], "s--", color="#d62728", lw=2.0, label="Explicit Eigenmode Solve")
        ax1.set_yscale("log")
        ax1.set_xlabel(r"Number of Reco Bins $M_{\mathrm{reco}}$")
        ax1.set_ylabel("Covariance Solve Time [ms]")
        ax1.set_title("Woodbury Rank-30 vs Explicit Eigenmode Scaling")
        ax1.legend()
        ax1.grid(alpha=0.25)

        ax2.bar(np.arange(len(ms)), [r["full_wp_wall_ms"] for r in timing_rows], color="#2ca02c", width=0.55)
        ax2.axhline(35.0, color="crimson", ls="--", lw=1.2, label="35 ms/WP Target")
        ax2.set_xticks(np.arange(len(ms)))
        ax2.set_xticklabels([str(x) for x in ms])
        ax2.set_xlabel(r"Number of Reco Bins $M_{\mathrm{reco}}$")
        ax2.set_ylabel("Full Multi-Category WP Wall Time [ms]")
        ax2.set_title(r"End-to-End WP Wall Time (Parity $< 10^{-12}$)")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig01_woodbury_speedup_vs_mreco.png", dpi=300)
        plt.close(fig)

        # Fig 02: Cash-Poisson + Barlow-Beeston Lite 400-Toy Closure (strictly mathrm / plain text)
        toys = res_120_bb["toys_400"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
        s_rel = np.asarray(toys["S_hat_rel_pct"], dtype=np.float64)
        ax1.hist(s_rel, bins=28, color="#1f77b4", alpha=0.75, edgecolor="black")
        ax1.axvline(0.0, color="black", lw=1.2)
        ax1.set_xlabel(r"$(\hat{S} - S_{\mathrm{true}}) / S_{\mathrm{true}}\ [\%]$")
        ax1.set_ylabel("Toys / Bin")
        ax1.set_title(
            f"400-Toy Cash-Poisson+BB Closure (RMS={toys['toy400_rms_pct']:.2f}%, Bias={toys['toy400_bias_pct']:+.2f}%)"
        )
        ax1.grid(alpha=0.25)

        b_idx = np.arange(30)
        ax2.plot(b_idx, res_120_bb["per_bin30_rel_yield_pct"], "o-", color="#d62728", lw=1.8, label="Woodbury Fisher [%]")
        ax2.plot(b_idx, toys["per_bin30_toy_rms_pct"], "s--", color="#1f77b4", lw=1.6, label="400-Toy BB-Lite RMS [%]")
        ax2.set_xlabel("Canonical 30-Bin Index")
        ax2.set_ylabel("Per-Bin Relative Uncertainty [%]")
        ax2.set_title("Per-Bin 30-Bin Closure: Fisher vs 400-Toy Poisson+BB")
        ax2.legend()
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig02_poisson_bb_400toy_closure.png", dpi=300)
        plt.close(fig)

        # Fig 03: Differentiable INFERNO Annealing Convergence (strictly mathrm / plain text)
        tr = inf_res["convergence_trace"]
        steps = [r["step"] for r in tr]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
        ax1.plot(steps, [r["loss"] for r in tr], "o-", color="#1f77b4", lw=2.0, label="Composite Loss")
        ax1.set_xlabel("Adam Optimization Step")
        ax1.set_ylabel("INFERNO Objective")
        ax1.set_title(r"Shifted-Boundary INFERNO Annealing ($T: 2.0 \to 0.03$)")
        ax1.legend()
        ax1.grid(alpha=0.25)

        ax2.plot(steps, [r["rel_xsec_tot_pct"] for r in tr], "s-", color="#d62728", lw=2.0, label=r"Inclusive $\Delta\sigma/\sigma$ [%]")
        ax2_r = ax2.twinx()
        ax2_r.plot(steps, [r["geom_mean_30_pct"] for r in tr], "^--", color="#2ca02c", lw=1.8, label="30-Bin Geom Mean [%]")
        ax2.set_xlabel("Adam Optimization Step")
        ax2.set_ylabel(r"Inclusive $\Delta\sigma/\sigma$ [%]", color="#d62728")
        ax2_r.set_ylabel("30-Bin Geom Mean [%]", color="#2ca02c")
        ax2.set_title(f"INFERNO Convergence (Hard Parity={inf_res['hard_vs_torch_parity_max_diff']:.1e})")
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig03_inferno_annealing_convergence.png", dpi=300)
        plt.close(fig)

        _write_tsv(out_dir / "parity_and_closure.tsv", parity["rows"])
        _write_tsv(out_dir / "timing_breakdown.tsv", timing_rows)
        bench_summary = {
            "warm_load_mmap_s": round(warm_s, 4),
            "parity": parity,
            "timing_breakdown": timing_rows,
            "m120_bb_400toys": {
                "model_mode": "model2",
                "fisher_yield_pct": round(float(res_120_bb["rel_yield_tot_pct"]), 4),
                "toy400_n_converged": int(toys["n_converged"]),
                "toy400_rms_pct": round(float(toys["toy400_rms_pct"]), 4),
                "toy400_bias_pct": round(float(toys["toy400_bias_pct"]), 4),
                "toy400_cov68_pct": round(float(toys["toy400_cov68_pct"]), 2),
                "toy400_cov95_pct": round(float(toys["toy400_cov95_pct"]), 2),
                "wall_ms": round(float(toys["wall_ms"]), 2),
                "fakedata_closure": {
                    k: {kk: round(float(vv), 4) for kk, vv in v.items() if kk != "pulls_30bin"}
                    for k, v in res_120_bb["fakedata_closure"].items()
                },
            },
            "m120_split_era_s3_s4": {
                "dmc_split_conservation_max_abs": dmc_split_err,
                "lumi_corr_rel": round(float(res_120_era["cov_res"]["lumi_corr_rel"]), 6),
                "rel_xsec_tot_pct": round(float(res_120_era["rel_xsec_tot_pct"]), 4),
                "fakedata_closure": {
                    k: {kk: round(float(vv), 4) for kk, vv in v.items() if kk != "pulls_30bin"}
                    for k, v in res_120_era["fakedata_closure"].items()
                },
            },
            "inferno_bench": {
                "wall_s": round(float(inf_res["wall_s"]), 3),
                "hard_vs_torch_parity_max_diff": float(inf_res["hard_vs_torch_parity_max_diff"]),
                "snapped_thresholds": inf_res["snapped_thresholds"],
            },
        }
        (out_dir / "benchmark_summary.json").write_text(json.dumps(bench_summary, indent=2) + "\n")

    return {
        "name": "run_real_soa_parity_and_benchmark",
        "passed": True,
        "warm_load_mmap_s": round(warm_s, 4),
        "parity": parity,
        "timing_breakdown": timing_rows,
        "inferno_hard_parity_diff": float(inf_res["hard_vs_torch_parity_max_diff"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 225 WP2 MultiCatXsecEngine Unit, Parity & Benchmark Suite")
    ap.add_argument("--soa-dir", type=Path, default=mce.DEFAULT_SOA_DIR)
    ap.add_argument("--alignment-tomo-json", type=Path, default=mce.DEFAULT_ALIGNMENT_TOMO_JSON)
    ap.add_argument("--soa-builder", type=Path, default=mce.DEFAULT_SOA_BUILDER_BIN)
    ap.add_argument("--backend", choices=["cupy", "native", "cpu", "auto"], default="cupy")
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "workbook/stage225_study/multicat_engine")
    args = ap.parse_args()

    results: list[dict[str, Any]] = [
        test_env_and_strict_fp64_invariants(),
        test_fail_closed_blinding_guard(args.soa_builder),
        test_closed_form_d2_tof(),
        test_rect_jacobian_gpu_vs_cpu_and_woodbury_parity(),
        test_shifted_views_and_boundary_conservation(),
        test_poisson_bb_lite_asimov_and_400toys(args.backend),
        test_tikhonov_L2_nullspace_and_ew_ratios(),
        test_inferno_autograd_fd_and_emax_bounds(),
    ]

    manifest_ok = (args.soa_dir / "s225_soa_manifest.json").is_file()
    if (not args.synthetic_only) and manifest_ok:
        results.append(
            run_real_soa_parity_and_benchmark(
                args.soa_dir,
                args.alignment_tomo_json,
                args.backend,
                args.out_dir if args.benchmark else None,
            )
        )
    else:
        print(
            f"[test_s225_multicat_xsec_engine] Skipping real Tier-1 SoA parity/benchmark "
            f"(synthetic_only={args.synthetic_only}, manifest_exists={manifest_ok})",
            flush=True,
        )

    print(json.dumps({"all_passed": all(r["passed"] for r in results), "tests": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
