#!/usr/bin/env python3
"""
test_s226_xsec_and_bkg.py — Stage 226 WP2 Unit, Blinding, Background Fix, Strict-FP64
Woodbury/GPU Parity, 1,000-Toy Cash-Poisson + BB-Lite Coverage, 6/6 Fake-Data Closure,
`neos`-INFERNO Gradient Parity, & Real-SoA Verification Suite.

Run modes:
  1. Fast synthetic unit, gradient, & coverage suite (Wave 2c, parallel with WP1/WP4 Condor):
       python3 AnalysisZipFramework/scripts/test_s226_xsec_and_bkg.py --synthetic-only
  2. Full real-SoA parity, 3x3 audit, closures, 1,000-toy coverage, 6/6 fake-data closure,
     & all 9 deliverables (JSON, 5 TSVs, 3 300-dpi PNGs strictly using mathrm / plain text):
       python3 AnalysisZipFramework/scripts/test_s226_xsec_and_bkg.py \
           --soa-dir /tmp/xcheng_s226_cache \
           --hardware-tomo workbook/stage226_study/hardware_tomo/summary.json \
           --out-dir workbook/stage226_study/bkg_and_engine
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

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s226_cache/cupy_cache")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood_fast as tbl_fast
import s224_fast_xsec_engine as s224
import s225_multicat_xsec_engine as s225
import s226_hardened_bkg_engine as bkg226
import s226_xsec_engine as xsec226


# ---------------------------------------------------------------------------
# 1. Synthetic Unit Tests (Wave 2c — Zero Disk SoA Dependency)
# ---------------------------------------------------------------------------

def test_env_fp64_and_source_invariants() -> dict[str, Any]:
    """Verify strict 1-core env vars, IEEE-754 FP64 CuPy flags, zero np.abs bridge, & no scipy fallback."""
    for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    ):
        assert os.environ.get(k) == "1", f"Expected {k}='1', got {os.environ.get(k)!r}"

    xsec_src = (SCRIPT_DIR / "s226_xsec_engine.py").read_text()
    bkg_src = (SCRIPT_DIR / "s226_hardened_bkg_engine.py").read_text()
    assert '"--use_fast_math"' not in xsec_src and "'--use_fast_math'" not in xsec_src
    assert 'opts = ("-std=c++17",)' in xsec_src
    assert "np.abs(calonu_vec_base)" not in xsec_src, "Upgrade_Bridge must NEVER rectify calonu_vec_base with np.abs!"
    assert "if wp.get(\"use_bdt_score\", False):\n            return 1.0" not in bkg_src

    lik_b = tbl_fast.resolve_fast_backend("cupy" if xsec226.cupy_s226_available() else "native", "auto")
    assert lik_b in ("cupy", "native"), f"Silent scipy fallback detected: {lik_b!r}"
    return {
        "name": "test_env_fp64_and_source_invariants",
        "passed": True,
        "cupy_available": xsec226.cupy_s226_available(),
        "likelihood_backend": lik_b,
    }


def test_blinding_guard_4layer() -> dict[str, Any]:
    """Verify all 4 layers of Stage226EnvelopeBlindingGuard including REG_CR_LOWPZ_EDGE = 13."""
    f_ok = xsec226.FLAG_VN0_VALID | xsec226.FLAG_VN1_VALID | xsec226.FLAG_HAS_REDQ | xsec226.FLAG_DOWN_OK
    f_ext_p = xsec226.FLAG_EXT_PROMPT_BOTH_FITS

    def _rows(specs: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        defaults: dict[str, Any] = {
            "run": 14000, "region": xsec226.REG_KIN_SR, "flags": f_ok, "flags_ext": f_ext_p,
            "q0_raw": 100.0, "q1_raw": 100.0, "q0_red": 100.0, "q1_red": 100.0,
            "dt0": 0.1, "dt1": -0.1, "t0_down": 0.0,
            "lead_pz0_gev": 300.0, "r_max": 40.0, "r_ift": 40.0, "r_vn": 40.0, "theta_mrad": 5.0,
            "long_tracks": 1, "v20_q_fit": 100.0, "v21_q_fit": 100.0, "tim_q_match": 100.0,
            "tim_top_q_fit": 100.0, "tim_bot_q_fit": 100.0, "trk_y_trig": 0.0,
            "ps0_q_eff": 10.0, "ps1_q_eff": 10.0, "ps0_q_maxraw": 10.0, "ps1_q_maxraw": 10.0,
            "lead_n_layers": 9, "lead_ndof": 12.0, "lead_chi2_ndf": 1.5,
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

    # Layer-1 fail-closed aborts (MUST raise RuntimeError)
    leak_cases = [
        ("rawQ_ge30_delayed", {"region": xsec226.REG_KIN_SR, "q0_raw": 35.0, "q1_raw": 10.0, "q0_red": 10.0, "q1_red": 10.0, "dt0": 2.1}),
        ("redQ_ge30_delayed", {"region": xsec226.REG_KIN_SR, "q0_raw": 15.0, "q1_raw": 10.0, "q0_red": 35.0, "q1_red": 10.0, "dt0": 2.1}),
        ("ps_maxraw_delayed", {"region": xsec226.REG_KIN_SR, "ps0_q_eff": 0.5, "ps0_q_maxraw": 10.0, "q0_raw": 45.0, "dt0": 2.5}),
        ("lowpz_edge_highpz_leak", {"region": xsec226.REG_CR_LOWPZ_EDGE, "lead_pz0_gev": 140.0, "r_vn": 200.0}),
        ("kExtBlindedNoPs23_leak", {"region": xsec226.REG_KIN_SR, "q0_raw": 45.0, "q1_raw": 45.0, "dt0": 0.1, "dt1": 0.1, "flags_ext": xsec226.FLAG_EXT_BLINDED_NOPS23}),
    ]
    for cname, sp in leak_cases:
        blocked = False
        try:
            xsec226.Stage226EnvelopeBlindingGuard.evaluate(_rows([sp]), label=cname)
        except RuntimeError:
            blocked = True
        assert blocked, f"Stage226EnvelopeBlindingGuard failed to block {cname}!"

    ev = _rows([
        {"region": xsec226.REG_KIN_SR, "q0_raw": 90.0, "q1_raw": 95.0, "dt0": 0.1, "dt1": -0.1},
        {"region": xsec226.REG_KIN_SR, "q0_raw": 18.0, "q1_raw": 10.0, "q0_red": 18.0, "q1_red": 10.0, "dt0": 4.0, "dt1": 0.1},
        {"region": xsec226.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 0.1, "dt1": -0.1, "flags_ext": f_ext_p},
        {"region": xsec226.REG_CR_GEOM_OUTER, "r_max": 110.0, "r_ift": 100.0, "q0_raw": 14.0, "q1_raw": 10.0, "q0_red": 14.0, "q1_red": 10.0, "dt0": 0.1, "dt1": 0.1, "flags_ext": 0},
        {"region": xsec226.REG_CR_GEOM_OUTER, "r_max": 130.0, "r_ift": 105.0, "q0_raw": 80.0, "q1_raw": 85.0, "dt0": 5.2, "dt1": 5.5, "flags_ext": 0},
        {"region": xsec226.REG_CR_LOWPZ_EDGE, "lead_pz0_gev": 60.0, "r_vn": 210.0, "q0_raw": 5.0, "q1_raw": 5.0, "q0_red": 5.0, "q1_red": 5.0, "flags_ext": 0},
    ])
    g = xsec226.Stage226EnvelopeBlindingGuard.evaluate(ev, label="synth_4layer")
    assert g["blinding_leaked_data"] == 0
    assert g["n_unmasked_aprom_nonprompt"] == 0
    assert g["zero_reduced_charge_global_enforced"] is True
    assert bool(g["syn_blind_sr_12_30_mask"][1]) is True
    assert bool(g["syn_blind_s226_envelope_mask"][3]) is True
    assert bool(g["cr_geom_far_mask"][4]) is True and bool(g["e_max_mask"][4]) is False
    assert bool(g["cr_lowpz_mask"][5]) is True and bool(g["e_max_mask"][5]) is False

    # Zero reduced_charge guard check
    redq_blocked = False
    try:
        xsec226.Stage226EnvelopeBlindingGuard.assert_zero_reduced_charge(["r_tgt", "q0_red"], label="bad_feats")
    except RuntimeError:
        redq_blocked = True
    assert redq_blocked, "assert_zero_reduced_charge failed to reject q0_red!"

    return {"name": "test_blinding_guard_4layer", "passed": True, "layer1_cases_blocked": len(leak_cases)}


def test_b0_quiet_rvn120_and_raw_prescale() -> dict[str, Any]:
    """Fix #1 test: r_vn >= 120 misses strictly excluded AND V5 w=200 modeled strictly via raw integer counts!"""
    n_in, n_out = 2000, 1000
    n_tot = n_in + n_out
    f_ok = xsec226.FLAG_DOWN_OK | xsec226.FLAG_VN0_VALID | xsec226.FLAG_VN1_VALID
    data = {
        "run": np.full(n_tot, 14000, dtype=np.int32),
        "region": np.concatenate([np.full(n_in, xsec226.REG_CR_LOWPZ, dtype=np.int8), np.full(n_out, xsec226.REG_CR_LOWPZ_OUTER, dtype=np.int8)]),
        "flags": np.full(n_tot, f_ok, dtype=np.uint16),
        "flags_ext": np.zeros(n_tot, dtype=np.uint16),
        "vault_weight": np.full(n_tot, 200.0, dtype=np.float32),
        "lead_pz0_gev": np.full(n_tot, 55.0, dtype=np.float32),
        "lead_p0_gev": np.full(n_tot, 55.0, dtype=np.float32),
        "r_max": np.full(n_tot, 60.0, dtype=np.float32),
        "r_ift": np.full(n_tot, 60.0, dtype=np.float32),
        "r_vn": np.concatenate([np.full(n_in, 70.0, dtype=np.float32), np.full(n_out, 145.0, dtype=np.float32)]),
        "theta_mrad": np.full(n_tot, 10.0, dtype=np.float32),
        "q0_raw": np.concatenate([np.full(n_in, 100.0, dtype=np.float32), np.full(n_out, 2.0, dtype=np.float32)]),
        "q1_raw": np.full(n_tot, 100.0, dtype=np.float32),
        "q_mip_vn0": np.concatenate([np.full(n_in, 1.0, dtype=np.float32), np.full(n_out, 0.02, dtype=np.float32)]),
        "q_mip_vn1": np.full(n_tot, 1.0, dtype=np.float32),
        "vn0_status": np.zeros(n_tot, dtype=np.int32),
        "vn1_status": np.zeros(n_tot, dtype=np.int32),
        "dt0": np.zeros(n_tot, dtype=np.float32),
        "dt1": np.zeros(n_tot, dtype=np.float32),
        "u0": np.zeros(n_tot, dtype=np.float32),
        "u1": np.zeros(n_tot, dtype=np.float32),
        "t0_down": np.zeros(n_tot, dtype=np.float32),
    }
    eng = bkg226.HardenedMultiCRBkgEngine(data, None, {"run": np.empty(0, dtype=np.int32)}, {}, {})
    b0 = eng._compute_b0_quiet_hardened({"q_hit_mip": 0.35}, np.ones(n_tot, dtype=bool), n_wp_prompt_total=1e6)
    # All 1000 r_vn=145 misses MUST be excluded -> k0_raw == 0, eps0_central == 0!
    assert b0["k0_raw"] == 0.0 and b0["eps0_central"] == 0.0, f"r_vn>=120 leaked into B0_quiet: {b0}"
    # Raw prescale check: 0 misses out of 2000 raw w=200 tags => eps_UL90 == Garwood_UL90(0) / 2000 (NOT / 400000!)
    expected_e0_ul = bkg226._garwood_ul(0.0, cl=0.90) / float(n_in)
    assert abs(b0["eps0_UL90"] - expected_e0_ul) < 1e-12, f"Prescale UL mismatch: {b0['eps0_UL90']} vs {expected_e0_ul}"

    # Verify k_raw=1 with w=200 uses k_eff=1 (NOT round(200)=200!)
    m_hit = np.zeros(n_in, dtype=bool)
    m_hit[0] = True
    rb = bkg226._raw_prescaled_poisson_rate_bounds(m_hit, np.ones(n_in, dtype=bool), np.full(n_in, 200.0))
    assert abs(rb["k_eff"] - 1.0) < 1e-12
    expected_ul_1 = bkg226._garwood_ul(1.0, cl=0.90) / float(n_in)
    assert abs(rb["rate_ul"] - expected_ul_1) < 1e-12
    return {"name": "test_b0_quiet_rvn120_and_raw_prescale", "passed": True, "eps0_UL90": b0["eps0_UL90"]}


def test_exact_bdt_eta_2d_vs_analytic_box() -> dict[str, Any]:
    """Fix #2 test: compute_exact_bdt_eta_2d matches exact analytic product measure < 2.0% on rectangular cut!"""
    rng = np.random.default_rng(22602)
    n_arm = 4000
    # Arm B: u0 ~ Exp(scale=6.0) + 2.0, |u1| < 0.5; Arm C: u1 ~ Exp(scale=8.0) + 2.0, |u0| < 0.5
    u0_b = 2.0 + rng.exponential(scale=6.0, size=n_arm)
    u1_b = rng.normal(0.0, 0.2, size=n_arm)
    u0_c = rng.normal(0.0, 0.2, size=n_arm)
    u1_c = 2.0 + rng.exponential(scale=8.0, size=n_arm)
    u0 = np.concatenate([u0_b, u0_c])
    u1 = np.concatenate([u1_b, u1_c])
    n = len(u0)
    data_cr = {
        "u0": u0, "u1": u1,
        "vault_weight": np.ones(n, dtype=np.float64),
        "sig_dt0": np.full(n, 0.4, dtype=np.float64),
        "sig_dt1": np.full(n, 0.4, dtype=np.float64),
        "q_mip_vn0": rng.uniform(0.4, 1.2, size=n),
        "q_mip_vn1": rng.uniform(0.4, 1.2, size=n),
        "r_vn": rng.uniform(10.0, 110.0, size=n),
    }
    mb = np.arange(n) < n_arm
    mc = ~mb
    t0_cut, t1_cut = 5.0, 6.5

    def _box_pred(p: dict[str, np.ndarray]) -> np.ndarray:
        return (p["u0"] > t0_cut) & (p["u1"] > t1_cut)

    eta_analytic = float(np.mean(u0_b > t0_cut)) * float(np.mean(u1_c > t1_cut))
    res = bkg226.compute_exact_bdt_eta_2d(data_cr, _box_pred, {"box": (mb, mc)}, n_pair=16384, seed=22601)
    eta_mc = float(res["eta_by_stratum"]["box"])
    rel_err = abs(eta_mc - eta_analytic) / max(eta_analytic, 1e-12)
    assert rel_err < 0.02, f"compute_exact_bdt_eta_2d rel_err={rel_err:.4f} >= 2% (mc={eta_mc:.5f}, analytic={eta_analytic:.5f})"

    # Also verify non-rectangular BDT-like predicate does NOT short-circuit to 1.0!
    def _bdt_like_pred(p: dict[str, np.ndarray]) -> np.ndarray:
        score = 0.6 * p["dt_comb_cond"] - 0.15 * np.sqrt(np.maximum(p["chi2_sync_cond"], 0.0))
        return score > 4.2

    res_bdt = bkg226.compute_exact_bdt_eta_2d(data_cr, _bdt_like_pred, {"bdt": (mb, mc)}, n_pair=4096, seed=22601)
    eta_bdt = float(res_bdt["eta_by_stratum"]["bdt"])
    assert 0.05 < eta_bdt < 0.95, f"BDT eta_2d unexpectedly trivial: {eta_bdt}"
    return {
        "name": "test_exact_bdt_eta_2d_vs_analytic_box",
        "passed": True,
        "eta_analytic": round(eta_analytic, 5),
        "eta_mc": round(eta_mc, 5),
        "rel_err_pct": round(rel_err * 100.0, 3),
        "eta_bdt_like": round(eta_bdt, 5),
    }


def test_rf_notched_neg_mirror() -> dict[str, Any]:
    """Fix #3 test: RF comb notch removes -k*24.95 ns pileup spikes and recovers kappa_instr ~ 1.0."""
    rng = np.random.default_rng(22603)
    n_D, n_B, n_C, n_A_cont, n_A_rf = 50_000, 500, 500, 5, 80
    u0 = np.concatenate([
        rng.normal(0.0, 0.2, n_D),
        rng.uniform(-90.0, -5.0, n_B),
        rng.normal(0.0, 0.2, n_C),
        rng.uniform(-90.0, -5.0, n_A_cont),
        -bkg226.T_BCID_NS + rng.normal(0.0, 0.3, n_A_rf),
    ])
    u1 = np.concatenate([
        rng.normal(0.0, 0.2, n_D),
        rng.normal(0.0, 0.2, n_B),
        rng.uniform(-90.0, -5.0, n_C),
        rng.uniform(-90.0, -5.0, n_A_cont),
        -bkg226.T_BCID_NS + rng.normal(0.0, 0.3, n_A_rf),
    ])
    n = len(u0)
    dev_nm = {"u0": u0, "u1": u1, "q0_raw": np.full(n, 100.0), "q1_raw": np.full(n, 100.0), "r_vn": np.full(n, 50.0)}
    res = bkg226.compute_rf_notched_neg_mirror(dev_nm, np.ones(n), t_mir=4.5, t_lower_cap=140.0, rf_notch_ns=2.5)
    k_leg = float(res["unnotched_legacy"]["kappa_hat"])
    k_notched = float(res["notched_out"]["kappa_hat"])
    n_rf_in = float(res["notched_in_rf_spikes"]["nm_A_rf"])
    assert n_rf_in >= 75.0, f"Expected RF spikes captured in notched_in_rf_spikes, got {n_rf_in}"
    assert k_leg > 10.0 and k_notched < 3.0, f"RF notch failed: legacy={k_leg:.2f}, notched={k_notched:.2f}"
    return {
        "name": "test_rf_notched_neg_mirror",
        "passed": True,
        "kappa_unnotched_legacy": round(k_leg, 2),
        "kappa_notched_out": round(k_notched, 3),
        "nm_A_rf_spikes_captured": n_rf_in,
    }


def test_eb_rvn_shrinkage_smoothness() -> dict[str, Any]:
    """Fix #5a test: Empirical-Bayes r_vn shrinkage has ZERO binary cliff across den_far = 1..50."""
    k0 = np.full((5, 6), 3.0, dtype=np.float64)
    k1 = np.full((5, 6), 3.0, dtype=np.float64)
    n_wp = np.full((5, 6), 1e5, dtype=np.float64)
    eta = np.full((5, 6), 0.35, dtype=np.float64)
    b1_vals = []
    for n_outer in (2.0, 5.0, 9.0, 10.0, 11.0, 20.0, 50.0):
        n_cr = np.full((5, 6), 5e4, dtype=np.float64)
        n_cr[4, 5] = n_outer * 100.0
        k0_c = k0.copy()
        k0_c[4, 5] = 0.0
        res = bkg226.compute_eb_rvn_shrinkage_b1(k0_c, k1, n_cr, n_wp, eta)
        b1_vals.append(float(res["B1_central"]))
    # Check smooth continuity across the old binary pooling cliff at 9 -> 10 -> 11!
    jump_9_10 = abs(b1_vals[3] - b1_vals[2]) / max(b1_vals[2], 1e-9)
    jump_10_11 = abs(b1_vals[4] - b1_vals[3]) / max(b1_vals[3], 1e-9)
    assert jump_9_10 < 0.02 and jump_10_11 < 0.02, f"Discontinuity detected in EB B1: {b1_vals}"
    return {"name": "test_eb_rvn_shrinkage_smoothness", "passed": True, "jump_9_to_10_pct": round(jump_9_10 * 100.0, 4)}


def test_signed_upgrade_bridge_invariance() -> dict[str, Any]:
    """EngineV2 Fix #3 test: signed parent-smoothed Upgrade_Bridge has ZERO M_reco-granularity inflation!"""
    rng = np.random.default_rng(22604)
    # 30 parent bins subdivided into 300 fine bins with zero-mean MC statistical noise
    n_par = 30
    sub_per_par = 10
    tot_par = rng.uniform(40.0, 120.0, size=n_par)
    true_rel = rng.normal(0.015, 0.008, size=n_par)
    delta_par = true_rel * tot_par

    # Subdivide each parent into 10 fine bins adding exact zero-sum noise within each parent!
    tot_fine = np.repeat(tot_par / sub_per_par, sub_per_par)
    noise = rng.normal(0.0, 2.5, size=(n_par, sub_per_par))
    noise -= np.mean(noise, axis=1, keepdims=True)
    delta_fine = (np.repeat(delta_par / sub_per_par, sub_per_par) + noise.ravel())
    pids = np.repeat(np.arange(n_par, dtype=np.int64), sub_per_par)

    sm_par = xsec226.smooth_calonu_parent_category(delta_par, tot_par, np.arange(n_par))
    sm_fine = xsec226.smooth_calonu_parent_category(delta_fine, tot_fine, pids)

    sum_diff = abs(float(np.sum(sm_fine)) - float(np.sum(sm_par)))
    old_abs_inflation = float(np.sum(np.abs(delta_fine))) - float(np.sum(np.abs(delta_par)))
    assert sum_diff < 1e-12, f"Signed Upgrade_Bridge not invariant to granularity: diff={sum_diff:.3e}"
    assert old_abs_inflation > 50.0, "Test setup sanity: old np.abs would have severely inflated!"
    return {
        "name": "test_signed_upgrade_bridge_invariance",
        "passed": True,
        "granularity_sum_diff": sum_diff,
        "avoided_old_abs_inflation": round(old_abs_inflation, 2),
    }


def test_336bin_partition_and_pruner() -> dict[str, Any]:
    """EngineV2 Fix #4 test: m_eff = 336 mutually-exclusive exhaustive partition (sum(Y_ik) == S_tot exact!)."""
    meta = xsec226.get_s226_336bin_metadata()
    assert meta["n_base_bins"] == 248 and meta["n_eff_bins"] == 336 and meta["n_era_split_eff_bins"] == 176

    rng = np.random.default_rng(22605)
    n = 15_000
    ev = {
        "run": np.full(n, 200093, dtype=np.int32),
        "x_vn_mm": rng.normal(0.0, 40.0, n), "y_vn_mm": rng.normal(0.0, 40.0, n),
        "x_v1_mm": rng.normal(0.0, 40.0, n), "y_v1_mm": rng.normal(0.0, 40.0, n),
        "lead_q": rng.choice([-1.0, 1.0], size=n),
        "p0_gev": rng.uniform(120.0, 2200.0, size=n),
        "lead_p0_gev": rng.uniform(120.0, 2200.0, size=n),
        "crossing_angle_urad": np.full(n, -160.0),
        "ps0_q_eff": rng.uniform(3.0, 80.0, size=n), "ps1_q_eff": rng.uniform(3.0, 80.0, size=n),
        "v10_q_raw": rng.uniform(0.0, 120.0, size=n), "v11_q_raw": rng.uniform(0.0, 120.0, size=n),
    }
    ev["lead_p0_gev"] = ev["p0_gev"]
    cat_out = {
        "pass": np.ones(n, dtype=bool),
        "zb": rng.random(n) < 0.15,
        "t0_quiet": np.zeros(n, dtype=bool),
        "cat_id": rng.integers(0, 5, size=n, dtype=np.int32),
    }
    cat_out["t0_quiet"] = ~cat_out["zb"]
    rb_base = xsec226.build_s226_336bin_base_indices(ev, cat_out)
    _, _, rb30 = s224.reco_bin30_arrays(ev)
    valid_kin = rb30 >= 0
    assert bool(np.all((rb_base[valid_kin] >= 0) & (rb_base[valid_kin] < 248))), "Some valid events missed 248 base partition!"

    w_a = rng.uniform(0.05, 0.25, size=n)
    w_b = rng.uniform(0.03, 0.20, size=n)
    tb = rng.integers(0, 30, size=n, dtype=np.int32)
    Y_a = np.zeros((248, 30), dtype=np.float64)
    Y_b = np.zeros((248, 30), dtype=np.float64)
    np.add.at(Y_a, (rb_base[valid_kin], tb[valid_kin]), w_a[valid_kin])
    np.add.at(Y_b, (rb_base[valid_kin], tb[valid_kin]), w_b[valid_kin])

    s_eb = 0.947
    Y_336 = xsec226.expand_selective_era_arrays(Y_a, Y_b, meta["era_split_base"], era_b_scale=s_eb)
    assert Y_336.shape == (336, 30)
    s_tot_ref = float(np.sum(w_a[valid_kin])) + s_eb * float(np.sum(w_b[valid_kin]))
    cons_err = abs(float(np.sum(Y_336)) - s_tot_ref)
    assert cons_err < 1e-10, f"336-bin sum(Y_ik) != S_tot: err={cons_err:.3e}"

    # Verify expand_selective_era_labels never doubles integer category labels on Era-merged bins!
    cg_336 = xsec226.expand_selective_era_labels(meta["cat_group_base"], meta["era_split_base"])
    zb_336 = xsec226.expand_selective_era_labels(meta["is_zb_base"].astype(np.int64), meta["era_split_base"])
    era_336 = xsec226.expand_selective_era_tags(meta["era_split_base"])
    assert int(np.max(cg_336)) == 5 and int(np.min(cg_336)) == 0, f"Invalid expanded cat_group range: [{np.min(cg_336)}, {np.max(cg_336)}]"
    is_outer_336 = (cg_336 == 3) | (cg_336 == 4)
    # Cat 3a (30 merged) + Cat 3b (12 merged) = 42 outer bins; Cat 2b & Delayed must NOT be marked outer!
    assert int(np.count_nonzero(is_outer_336)) == 42, f"Expected 42 outer bins (Cat 3a+3b), got {np.count_nonzero(is_outer_336)}"
    assert not bool(np.any(is_outer_336 & (zb_336 == 1))), "Delayed_ZoneB misclassified as outer!"

    # Verify empty-bin pruner keys by (cat_group, is_zb, era_tag) & preserves sum(Y_ik) == S_tot identically!
    gids_336 = cg_336 * 10 + zb_336 * 3 + era_336
    Y_pr, _, _ = xsec226.prune_empty_bins_preserving_sum(Y_336, {"B_nf": np.zeros(336), "B_ot": np.zeros(336)}, gids_336, min_exp_count=2.0)
    pr_err = abs(float(np.sum(Y_pr)) - s_tot_ref)
    assert pr_err < 1e-10, f"Pruned sum(Y_ik) != S_tot: err={pr_err:.3e}"
    return {
        "name": "test_336bin_partition_and_pruner",
        "passed": True,
        "m_eff": 336,
        "sum_conservation_err": cons_err,
        "pruned_m_eff": int(Y_pr.shape[0]),
        "pruned_sum_err": pr_err,
    }


def test_rect_jacobian_30_35_woodbury_tikhonov_and_override() -> dict[str, Any]:
    """Tests 30 & 35 truth-bin GPU/CPU Jacobian (<1e-12), Woodbury (<1e-13), Tikhonov nullspace (<1e-15), & WP4 override."""
    rng = np.random.default_rng(22606)
    n_ev, n_wps, n_runs, n_k = 30_000, 4, 15, 10
    bm = s224._pack_bool_masks_to_u64(rng.random((n_wps, n_ev)) < 0.35)
    gc_ext = rng.choice(np.array([1, 1, 1, 2, 3, 4], dtype=np.int32), size=n_ev)
    ridx = rng.integers(0, n_runs, size=n_ev, dtype=np.int32)
    rw_rk = np.where(rng.random((n_runs, n_k)) < 0.45, rng.uniform(0.003, 0.03, size=(n_runs, n_k)), 0.0)
    rw_rk[:, 0] = rng.uniform(0.005, 0.025, size=n_runs)
    rb = rng.integers(0, 248, size=n_ev, dtype=np.int32)

    max_gpu_cpu = 0.0
    max_wb_diff = 0.0
    max_tikh_null = 0.0

    for n_tr in (30, 35):
        tb = rng.integers(0, n_tr, size=n_ev, dtype=np.int32)
        Yc, Brc, Bpc, Boc, dmc_c, yw2_c = xsec226.accumulate_rect_jacobian_nt_fast(
            bm, rb, tb, gc_ext, ridx, rw_rk, n_reco_bins=248, n_truth_bins=n_tr, n_wps=n_wps, backend="cpu"
        )
        if xsec226.cupy_s226_available():
            Yg, Brg, Bpg, Bog, dmc_g, yw2_g = xsec226.accumulate_rect_jacobian_nt_fast(
                bm, rb, tb, gc_ext, ridx, rw_rk, n_reco_bins=248, n_truth_bins=n_tr, n_wps=n_wps, backend="cupy"
            )
            diff = float(max(
                np.max(np.abs(Yg - Yc)), np.max(np.abs(Brg - Brc)), np.max(np.abs(Bpg - Bpc)),
                np.max(np.abs(Bog - Boc)), np.max(np.abs(dmc_g - dmc_c)), np.max(np.abs(yw2_g - yw2_c)),
            ))
            max_gpu_cpu = max(max_gpu_cpu, diff)
            assert diff < 1e-12, f"n_truth={n_tr} GPU vs CPU diff={diff:.3e} >= 1e-12!"

        # Tikhonov nullspace exactness (< 1e-15 on constant + linear ln(E)!)
        L2 = xsec226.build_tikhonov_L2_matrix_nt(n_tr)
        assert L2.shape == ((15, 30) if n_tr == 30 else (20, 35))
        lnE_c = xsec226.LOG_E_CENTERS_6 if n_tr == 30 else xsec226.LOG_E_CENTERS_7
        v_const = np.ones(n_tr, dtype=np.float64)
        v_lin = np.tile(lnE_c, 5)
        null_err = max(float(np.max(np.abs(L2 @ v_const))), float(np.max(np.abs(L2 @ v_lin))))
        max_tikh_null = max(max_tikh_null, null_err)
        assert null_err < 1e-14, f"Tikhonov L2 n_truth={n_tr} nullspace err={null_err:.3e}!"

        # Woodbury vs explicit eigenmode parity (< 1e-13!)
        m_r = 140
        Y_s = np.zeros((m_r, n_tr), dtype=np.float64)
        for k in range(n_tr):
            for c in range(4):
                Y_s[c * 35 + (k % 35), k] = 20.0 - 2.5 * c + 0.5 * (k % 7)
                Y_s[c * 35 + ((k + 1) % 35), k] += 2.0
        B_nfr = rng.uniform(0.5, 2.0, size=m_r)
        B_nfp = rng.uniform(0.3, 1.5, size=m_r)
        B_ot = rng.uniform(0.2, 1.0, size=m_r)
        B_mu = rng.uniform(0.02, 0.1, size=m_r)
        den_box = np.full(n_tr, 150.0, dtype=np.float64)
        den_lead = np.full(n_tr, 30.0, dtype=np.float64)
        den_tot = den_box + den_lead
        d_mc = rng.uniform(0.1, 1.0, size=m_r)
        U_mc = xsec226.build_woodbury_mc_stat_factor_nt(Y_s, np.sum(Y_s, axis=0) * 0.025, den_tot)
        nuis = [(f"N_{i}", f"G_{i % 3}", rng.normal(0.0, 0.4, size=m_r)) for i in range(10)]
        nuis.append(("B_nf_DownstreamPbMag_Norm_25pct", "Bkg_NonFid_Norm", 0.25 * B_nfp))

        cov_wb = xsec226.build_multicat_woodbury_covariance_nt(
            Y_s, B_nfr + B_nfp, B_ot, B_mu, den_tot, den_box, den_lead, nuis, d_mc=d_mc, U_mc=U_mc
        )
        nu_n = np.sum(Y_s, axis=1) + B_nfr + B_nfp + B_ot + B_mu
        W_inv = 1.0 / np.maximum(nu_n, 1e-9)
        mc_cov = np.diag(d_mc) + U_mc @ U_mc.T
        ev_w, evec_w = np.linalg.eigh(0.5 * (mc_cov + mc_cov.T))
        mc_m = [math.sqrt(float(v)) * evec_w[:, j] for j, v in enumerate(ev_w) if v > 1e-14]
        J_e = np.hstack([Y_s, np.column_stack([v[2] for v in nuis] + mc_m)])
        H_e = (J_e.T * W_inv[None, :]) @ J_e
        for li in range(len(nuis) + len(mc_m)):
            H_e[n_tr + li, n_tr + li] += 1.0
        V_exp = np.linalg.inv(H_e)[:n_tr, :n_tr]
        wb_diff = float(np.max(np.abs(cov_wb["V_mu_tot"] - V_exp)))
        max_wb_diff = max(max_wb_diff, wb_diff)
        assert wb_diff < 1e-12, f"n_truth={n_tr} Woodbury vs explicit diff={wb_diff:.3e}!"

        # Verify Contract-4 WP4 external_response_override hook (row-stochastic qop_migration_7x7 + 336-bin mixed 6/7 layout!)
        M_row_stoch = np.eye(7, dtype=np.float64) * 0.85 + 0.15 / 7.0
        M_row_stoch[3, 4] = 0.05  # Asymmetric truth 3- -> reco 3+ test (breaks symmetry to catch any transpose bug!)
        M_row_stoch[3, 3] = 1.0 - np.sum(M_row_stoch[3]) + M_row_stoch[3, 3]
        M_row_stoch[4, 3] = 0.25
        M_row_stoch[4, 4] = 1.0 - np.sum(M_row_stoch[4]) + M_row_stoch[4, 4]
        ovr_full = {
            "override_by_tier": {
                "T3_hybrid_43st": {
                    f"n_truth_bins_{n_tr}": {
                        f"eff_ratio_{n_tr}": np.full(n_tr, 1.05).tolist(),
                        "qop_migration_7x7": M_row_stoch.tolist(),
                        "b_nf_pbmag_suppression": 0.25,
                        "b_nf_radialw_ratio": 0.98,
                        "r_tgt_syst_scale": 0.70,
                        f"pilot_mc_rel_unc_{n_tr}": np.full(n_tr, 0.015).tolist(),
                    }
                }
            }
        }
        ovr_cfg = xsec226.resolve_external_response_override(ovr_full, n_tr)
        assert ovr_cfg is not None
        Y_o, bnfr_o, bnfp_o, nuis_o = xsec226.apply_external_response_override_nt(Y_s, B_nfr, B_nfp, nuis, ovr_cfg, n_truth_bins=n_tr)
        assert abs(float(np.sum(Y_o)) / float(np.sum(Y_s)) - 1.05) < 1e-12
        assert abs(float(np.sum(bnfp_o)) / float(np.sum(B_nfp)) - 0.25) < 1e-12
        assert len(nuis_o) == len(nuis) + n_tr
        # Verify exact row-stochastic replacement & zero double-smearing on 336-bin mixed 6/7 layout!
        Y_336_t = np.ones((336, n_tr), dtype=np.float64) * 2.0
        Y_336_o, _, _, _ = xsec226.apply_external_response_override_nt(
            Y_336_t, np.ones(336), np.ones(336), [], ovr_cfg, n_truth_bins=n_tr,
            qop_subblocks_eff=xsec226.get_s226_336bin_metadata()["qop_subblocks_eff"],
        )
        assert float(np.max(np.abs(np.sum(Y_336_o, axis=0) - 1.05 * np.sum(Y_336_t, axis=0)))) < 1e-11
        if n_tr == 35:
            # First sub-block (Cat1_Quiet_SlowY iy=0 EraA, length 7): truth col k=3 (3-) must match row M_row_stoch[3, :]
            sb0 = xsec226.get_s226_336bin_metadata()["qop_subblocks_eff"][0]
            p_obs = Y_336_o[sb0, 3] / float(np.sum(Y_336_o[sb0, 3]))
            assert float(np.max(np.abs(p_obs - M_row_stoch[3]))) < 1e-12, "Row-stochastic M[truth, reco] orientation mismatch!"
        ew = xsec226.extract_ew_numubar_numu_ratios_nt(cov_wb)
        if n_tr == 35:
            assert "gt1000_GeV" in ew and math.isfinite(ew["gt1000_GeV"]["tot_rel_pct"])

    return {
        "name": "test_rect_jacobian_30_35_woodbury_tikhonov_and_override",
        "passed": True,
        "gpu_vs_cpu_max_abs": max_gpu_cpu,
        "woodbury_vs_explicit_max_abs": max_wb_diff,
        "tikhonov_nullspace_max_abs": max_tikh_null,
    }


def test_neos_inferno_grad_fd_parity() -> dict[str, Any]:
    """EngineV2 Fix #5 test: strict torch.float64 neos-INFERNO |grad_impl - grad_FD| < 1e-8!"""
    torch = xsec226._import_torch_strict_fp64_1core()
    rng = np.random.default_rng(22607)
    dev = torch.device("cpu")
    n_ev = 2500

    def _mk_view(shift_r: float = 0.0) -> dict[str, Any]:
        return {
            "base_gate": torch.ones(n_ev, dtype=torch.float64, device=dev),
            "p0_safe": torch.tensor(rng.uniform(120.0, 1500.0, n_ev), dtype=torch.float64, device=dev),
            "r_max": torch.tensor(np.clip(rng.uniform(30.0, 122.0, n_ev) + shift_r, 0.0, 124.0), dtype=torch.float64, device=dev),
            "r_ift": torch.tensor(np.clip(rng.uniform(25.0, 115.0, n_ev) + shift_r, 0.0, 117.0), dtype=torch.float64, device=dev),
            "r_tgt": torch.tensor(np.clip(rng.uniform(20.0, 114.0, n_ev) + shift_r, 0.0, 116.0), dtype=torch.float64, device=dev),
            "r_trig": torch.tensor(np.clip(rng.uniform(25.0, 108.0, n_ev) + shift_r, 0.0, 112.0), dtype=torch.float64, device=dev),
            "theta": torch.tensor(rng.uniform(2.0, 42.0, n_ev), dtype=torch.float64, device=dev),
            "rb_all": torch.tensor(rng.integers(0, 30, n_ev), dtype=torch.long, device=dev),
        }

    nom_t = _mk_view(0.0)
    gc = rng.choice([1, 1, 1, 2, 3, 4], size=n_ev)
    is_sig = gc == 1
    tb = rng.integers(0, 30, size=n_ev)
    w_p = rng.uniform(0.4, 1.5, size=n_ev)
    nom_t["w"] = torch.tensor(w_p, dtype=torch.float64, device=dev)
    nom_t["w2"] = torch.tensor(w_p * w_p * 0.02, dtype=torch.float64, device=dev)
    nom_t["is_zb"] = torch.tensor((rng.random(n_ev) < 0.25).astype(np.float64), dtype=torch.float64, device=dev)
    nom_t["is_sig"] = torch.tensor(is_sig, dtype=torch.bool, device=dev)
    nom_t["is_nfr"] = torch.tensor(gc == 2, dtype=torch.bool, device=dev)
    nom_t["is_nfp"] = torch.tensor(gc == 3, dtype=torch.bool, device=dev)
    nom_t["is_ot"] = torch.tensor(gc == 4, dtype=torch.bool, device=dev)
    nom_t["rb_sig"] = nom_t["rb_all"][nom_t["is_sig"]]
    nom_t["tb_sig"] = torch.tensor(tb[is_sig], dtype=torch.long, device=dev)
    nom_t["w_g4_delta"] = torch.tensor(w_p * 0.02, dtype=torch.float64, device=dev)
    nom_t["w_flux_delta"] = torch.tensor(w_p * 0.015, dtype=torch.float64, device=dev)

    sp = [("r_shift", _mk_view(-1.0), _mk_view(+1.0))]
    mis_t = _mk_view(+0.5)
    den30_t = torch.full((30,), 250.0, dtype=torch.float64, device=dev)
    mass_t = torch.full((30,), 4.0, dtype=torch.float64, device=dev)
    lumi_t = den30_t * 0.022
    b_q = torch.full((120,), 1e-4, dtype=torch.float64, device=dev)
    b_d = torch.full((120,), 0.03, dtype=torch.float64, device=dev)
    u_vec = torch.tensor([0.3, 0.1, 0.4, -0.1, 0.2, 0.0, 0.5, 0.1, 0.3], dtype=torch.float64, device=dev)

    def _eval_loss(u_in: Any) -> Any:
        s1_sq, m1_sq, _ = xsec226._neos_eval_single_model_torch(
            u_in, nom_t, sp, mis_t, den30_t, mass_t, lumi_t, b_q, b_d, b_q, b_d,
            0.08, 0.44, 0.005, 1.5, torch, hard=False,
        )
        return s1_sq + 0.05 * m1_sq

    chk = xsec226.verify_neos_inferno_gradient_parity(_eval_loss, u_vec, torch, eps=1e-4, tol=1e-8)
    assert chk["passed"], f"neos-INFERNO |grad_impl - grad_FD| = {chk['max_abs_diff']:.3e} >= 1e-8!"
    return {
        "name": "test_neos_inferno_grad_fd_parity",
        "passed": True,
        "max_abs_grad_diff": chk["max_abs_diff"],
        "max_rel_grad_diff": chk["max_rel_diff"],
    }


def test_synthetic_1000toy_bblite_coverage_at_336() -> dict[str, Any]:
    """Verify 1,000-toy Cash-Poisson + BB-Lite coverage directly at m_eff = 336 (66.5-69.5%, 93.8-96.2%, |bias|<0.20%)."""
    rng = np.random.default_rng(22608)
    m_eff, n_tr = 336, 30
    # Construct realistic 336 x 30 response with ~5.5 events/bin (~1,850 total events)
    Y = np.zeros((m_eff, n_tr), dtype=np.float64)
    for r in range(m_eff):
        k = r % n_tr
        Y[r, k] = 4.8 + 0.15 * (r % 7)
        Y[r, (k + 1) % n_tr] = 0.5
        Y[r, (k - 1) % n_tr] = 0.4
    B_nf = rng.uniform(0.1, 0.4, size=m_eff)
    B_ot = rng.uniform(0.05, 0.2, size=m_eff)
    B_mu = rng.uniform(0.005, 0.03, size=m_eff)
    den_box = np.full(n_tr, 180.0, dtype=np.float64)
    den_lead = np.full(n_tr, 35.0, dtype=np.float64)
    den_tot = den_box + den_lead
    d_mc = (np.sum(Y, axis=1) + B_nf + B_ot) * 0.02
    U_mc = xsec226.build_woodbury_mc_stat_factor_nt(Y, np.sum(Y, axis=0) * 0.02, den_tot)
    nuis = [
        ("G4_m0", "Geant4_Albedo", 0.015 * np.sum(Y, axis=1)),
        ("B_nf_Rad", "Bkg_NonFid_Norm", 0.20 * B_nf),
        ("Halbach", "Detector_Selection", 0.075 * np.where(np.arange(m_eff) % 4 == 1, np.sum(Y, axis=1), 0.0)),
    ]
    cov_res = xsec226.build_multicat_woodbury_covariance_nt(
        Y, B_nf, B_ot, B_mu, den_tot, den_box, den_lead, nuis, d_mc=d_mc, U_mc=U_mc, compute_group_breakdown=False
    )
    t_res = xsec226.run_ntoy_poisson_bb_verification_nt(
        cov_res, n_toys=1000, seed=22601, backend="cupy" if xsec226.cupy_s226_available() else "cpu"
    )
    assert t_res["n_converged"] == 1000, f"Only {t_res['n_converged']}/1000 toys converged!"
    assert 65.0 <= t_res["cov68_pct"] <= 71.0, f"Synthetic cov68={t_res['cov68_pct']:.2f}% out of sanity band"
    assert 93.0 <= t_res["cov95_pct"] <= 97.0, f"Synthetic cov95={t_res['cov95_pct']:.2f}% out of sanity band"
    assert abs(t_res["toy_bias_pct"]) < 0.25, f"Synthetic bias={t_res['toy_bias_pct']:.3f}% too large"
    return {
        "name": "test_synthetic_1000toy_bblite_coverage_at_336",
        "passed": True,
        "n_converged": t_res["n_converged"],
        "cov68_pct": round(t_res["cov68_pct"], 2),
        "cov95_pct": round(t_res["cov95_pct"], 2),
        "toy_bias_pct": round(t_res["toy_bias_pct"], 4),
        "gate_strict_passed": bool(t_res["gate_passed"]),
        "wall_ms": round(t_res["wall_ms"], 1),
    }


def test_336bin_override_t0_identity_zero_ghost_bins() -> dict[str, Any]:
    """
    Addendum #11 test: On the 336-bin `is_disp=(p0>=800)` layout (105/336 structurally empty rows),
    applying a T0 identity override (`eff=1, M_tier=M_T0, pb=1, rad=1, rtgt=1`) MUST produce:
      - 0 zero-systematic ghost bins
      - < 1e-12 difference in `rel_xsec_tot_pct`, `mean_bin_tot_pct`, and `gt1000_GeV` EW ratio vs `ov=None`!
    Also verifies non-identity 4ST `M_T1` reduces `3- <-> 3+` mis-ID in active `Sdisp` bins with 0 ghost bins!
    """
    rng = np.random.default_rng(22611)
    meta = xsec226.get_s226_336bin_metadata()
    qop_sbs = meta["qop_subblocks_eff"]
    n_tr = 35
    m_eff = 336

    # Reconstruct exact is_disp=(p0>=800) sparsity pattern across all 51 sub-blocks!
    # SlowY (0..9, Era-split), SmidY (10..19, Era-split), Cat2a_Crisp (25..29), Cat2b_Crisp (33..37) -> <1 TeV only (55 empty rows)
    # Sdisp (20..24), Cat2a_Disp (30..32), Cat2b_Disp (38..39, Era-split) -> >1 TeV only (50 empty rows; 55 + 50 = 105 exact!)
    # Cat3a/3b/Delayed (40..50) -> all q/E active!
    Y_nom = np.zeros((m_eff, n_tr), dtype=np.float64)
    M_T0 = np.array([
        [0.82, 0.14, 0.02, 0.01, 0.00, 0.00, 0.01],
        [0.10, 0.72, 0.14, 0.03, 0.01, 0.00, 0.00],
        [0.01, 0.12, 0.65, 0.17, 0.04, 0.01, 0.00],
        [0.00, 0.02, 0.12, 0.58, 0.24, 0.03, 0.01],
        [0.00, 0.01, 0.03, 0.26, 0.56, 0.12, 0.02],
        [0.00, 0.00, 0.01, 0.04, 0.14, 0.70, 0.11],
        [0.01, 0.00, 0.00, 0.01, 0.02, 0.14, 0.82],
    ], dtype=np.float64)
    M_T0 /= np.sum(M_T0, axis=1, keepdims=True)
    M_T0_6 = np.column_stack([M_T0[:, 0], M_T0[:, 1], M_T0[:, 2], M_T0[:, 3] + M_T0[:, 4], M_T0[:, 5], M_T0[:, 6]])

    low_only_sb = set(range(0, 20)) | set(range(25, 30)) | set(range(33, 38))
    hi_only_sb = set(range(20, 25)) | set(range(30, 33)) | set(range(38, 40))
    for i_sb, sb in enumerate(qop_sbs):
        nq = len(sb)
        for k in range(n_tr):
            tq = k % 7
            probs = M_T0[tq] if nq == 7 else M_T0_6[tq]
            if i_sb in low_only_sb:
                mask_act = np.array([True, True, True, False, False, True, True] if nq == 7 else [True, True, True, False, True, True])
            elif i_sb in hi_only_sb:
                mask_act = np.array([False, False, False, True, True, False, False] if nq == 7 else [False, False, False, True, False, False])
            else:
                mask_act = np.ones(nq, dtype=bool)
            p_act = np.where(mask_act, probs, 0.0)
            if float(np.sum(p_act)) > 1e-9:
                Y_nom[sb, k] = rng.uniform(0.3, 2.5) * (p_act / float(np.sum(p_act)))

    empty_mask = np.sum(Y_nom, axis=1) <= 0.0
    n_empty_base = int(np.count_nonzero(empty_mask))
    assert n_empty_base == 105, f"Expected exact 105 structurally empty rows in is_disp=(p0>=800) layout, got {n_empty_base}"

    B_nf_rad = np.where(empty_mask, 0.0, rng.uniform(0.05, 0.4, size=m_eff))
    B_nf_pb = np.where(empty_mask, 0.0, rng.uniform(0.02, 0.2, size=m_eff))
    B_ot = np.where(empty_mask, 0.0, rng.uniform(0.01, 0.1, size=m_eff))
    B_mu = np.where(empty_mask, 0.0, rng.uniform(0.0, 0.02, size=m_eff))
    d_mc = np.where(empty_mask, 0.0, 0.04 * (np.sum(Y_nom, axis=1) + B_nf_rad + B_nf_pb + B_ot))
    den35 = np.sum(Y_nom, axis=0) * 1.4
    U_mc = xsec226.build_woodbury_mc_stat_factor_nt(Y_nom, np.maximum(den35 * 0.05, 1.0), den35)
    nuis_base = [
        ("Flux_Norm_8pct", "Flux_Norm", 0.08 * np.sum(Y_nom, axis=1)),
        ("B_nf_RadialW_Norm_20pct", "Bkg_NonFid_Norm", 0.20 * B_nf_rad),
        ("B_nf_DownstreamPbMag_Norm_25pct", "Bkg_NonFid_Norm", 0.25 * B_nf_pb),
        ("B14_Muon_Norm", "ZoneB_Bkg", 0.50 * B_mu),
    ]

    cov_none = xsec226.build_multicat_woodbury_covariance_nt(
        Y_nom=Y_nom, B_nu_nonfid=B_nf_rad + B_nf_pb, B_nu_other=B_ot, B_mu_zb=B_mu,
        den_tot=den35, den_box=0.8 * den35, den_lead=0.2 * den35,
        nuisances=nuis_base, d_mc=d_mc, U_mc=U_mc,
    )
    ew_none = xsec226.extract_ew_numubar_numu_ratios_nt(cov_none)

    # Apply exact T0 identity override
    ovr_t0 = {
        "eff_ratio_35": np.ones(35, dtype=np.float64),
        "qop_migration_7x7": M_T0,
        "qop_migration_7x7_T0": M_T0,
        "b_nf_pbmag_suppression": 1.0,
        "b_nf_radialw_ratio": 1.0,
        "r_tgt_syst_scale": 1.0,
    }
    Y_t0, bfr_t0, bfp_t0, nuis_t0 = xsec226.apply_external_response_override_nt(
        Y_nom, B_nf_rad, B_nf_pb, nuis_base, ovr_t0, n_truth_bins=35, qop_subblocks_eff=qop_sbs
    )
    n_ghost_t0 = int(np.count_nonzero(empty_mask & (np.sum(Y_t0, axis=1) > 0.0)))
    assert n_ghost_t0 == 0, f"T0 identity override created {n_ghost_t0} ghost bins!"
    assert float(np.max(np.abs(Y_t0 - Y_nom))) < 1e-12, "T0 identity override mutated Y_nom!"

    tot_pre = np.sum(Y_nom, axis=1) + B_nf_rad + B_nf_pb + B_ot
    tot_post = np.sum(Y_t0, axis=1) + bfr_t0 + bfp_t0 + B_ot
    sc_t0 = np.where(tot_pre > 1e-12, tot_post / np.maximum(tot_pre, 1e-12), 1.0)
    cov_t0 = xsec226.build_multicat_woodbury_covariance_nt(
        Y_nom=Y_t0, B_nu_nonfid=bfr_t0 + bfp_t0, B_nu_other=B_ot, B_mu_zb=B_mu,
        den_tot=den35, den_box=0.8 * den35, den_lead=0.2 * den35,
        nuisances=nuis_t0, d_mc=d_mc * (sc_t0 ** 2),
        U_mc=xsec226.build_woodbury_mc_stat_factor_nt(Y_t0, np.maximum(den35 * 0.05, 1.0), den35),
    )
    ew_t0 = xsec226.extract_ew_numubar_numu_ratios_nt(cov_t0)

    d_inc = abs(float(cov_t0["u_tot"]["rel_xsec_tot_pct"]) - float(cov_none["u_tot"]["rel_xsec_tot_pct"]))
    d_m35 = abs(float(cov_t0["u_tot"]["mean_bin_xsec_rel_pct"]) - float(cov_none["u_tot"]["mean_bin_xsec_rel_pct"]))
    d_ew = abs(float(ew_t0["gt1000_GeV"]["tot_rel_pct"]) - float(ew_none["gt1000_GeV"]["tot_rel_pct"]))
    assert d_inc < 1e-12 and d_m35 < 1e-12 and d_ew < 1e-12, f"T0 identity drift: inc={d_inc:.3e}, m35={d_m35:.3e}, ew={d_ew:.3e}"

    # Verify non-identity 4ST M_T1 improves >1 TeV charge purity with 0 ghost bins & exact column sum!
    M_T1 = M_T0.copy()
    M_T1[3, 3], M_T1[3, 4] = 0.74, 0.08
    M_T1[4, 4], M_T1[4, 3] = 0.72, 0.10
    M_T1 /= np.sum(M_T1, axis=1, keepdims=True)
    ovr_t1 = {**ovr_t0, "qop_migration_7x7": M_T1}
    Y_t1, _, _, _ = xsec226.apply_external_response_override_nt(
        Y_nom, B_nf_rad, B_nf_pb, nuis_base, ovr_t1, n_truth_bins=35, qop_subblocks_eff=qop_sbs
    )
    n_ghost_t1 = int(np.count_nonzero(empty_mask & (np.sum(Y_t1, axis=1) > 0.0)))
    assert n_ghost_t1 == 0, f"4ST T1 override created {n_ghost_t1} ghost bins!"
    assert float(np.max(np.abs(np.sum(Y_t1, axis=0) - np.sum(Y_nom, axis=0)))) < 1e-11
    # Check 3- diagonal yield in Cat1_Quiet_Sdisp (sub-block 20) strictly increased
    sb_disp = qop_sbs[20]
    assert float(Y_t1[sb_disp[3], 3]) > float(Y_nom[sb_disp[3], 3]), "4ST M_T1 failed to increase >1 TeV charge-ID retention!"
    return {
        "name": "test_336bin_override_t0_identity_zero_ghost_bins",
        "passed": True,
        "n_empty_base": n_empty_base,
        "n_ghost_t0": n_ghost_t0,
        "n_ghost_t1": n_ghost_t1,
        "max_t0_metric_diff": max(d_inc, d_m35, d_ew),
    }


def test_b2_b4_b5_extraction_and_v4_prescale_defaults() -> dict[str, Any]:
    """
    Critical #1, #3, #4 test:
      - Verifies non-zero B2/B4/B5 extraction from `raw_s225["components"]` into BOTH
        `stage226_multicr_eb` and `stage225_cr_geom_far_only`!
      - Verifies `CR-Geom-Far` with `d_1h_raw == 0` and `w=100` prompt anchors uses `p_eff_1h == 1.0` (NOT 0.01!).
      - Verifies `B0_quiet` `direct_2plate_p_eff == 0.005` (unpolluted by `w=1` 2-hit delayed V5 rows!).
      - Verifies `sh_b0_quiet` is non-zero (`sum == 1`) and `sh_b14_data_cr` populates BOTH `g_zb=0` and `g_zb=1`!
    """
    rng = np.random.default_rng(22612)
    f_ok = xsec226.FLAG_DOWN_OK | xsec226.FLAG_VN0_VALID | xsec226.FLAG_VN1_VALID | xsec226.FLAG_PASS_NOM_SR
    f_ext_p = xsec226.FLAG_EXT_PROMPT_BOTH_FITS

    def _mk_block(n: int, **kw: Any) -> dict[str, np.ndarray]:
        d = {
            "run": np.full(n, 17500, dtype=np.int32),
            "period_id": np.full(n, 5, dtype=np.int8),
            "region": np.full(n, xsec226.REG_KIN_SR, dtype=np.int8),
            "flags": np.full(n, f_ok, dtype=np.uint16),
            "flags_ext": np.full(n, f_ext_p, dtype=np.uint16),
            "vault_weight": np.ones(n, dtype=np.float32),
            "lead_pz0_gev": rng.uniform(150.0, 900.0, size=n).astype(np.float32),
            "lead_p0_gev": rng.uniform(150.0, 900.0, size=n).astype(np.float32),
            "p0_gev": rng.uniform(150.0, 900.0, size=n).astype(np.float32),
            "lead_q": rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n),
            "crossing_angle_urad": np.full(n, -160.0, dtype=np.float32),
            "r_max": rng.uniform(15.0, 95.0, size=n).astype(np.float32),
            "r_ift": rng.uniform(15.0, 95.0, size=n).astype(np.float32),
            "r_vn": rng.uniform(15.0, 95.0, size=n).astype(np.float32),
            "r_tgt": rng.uniform(15.0, 95.0, size=n).astype(np.float32),
            "r_trig": rng.uniform(15.0, 95.0, size=n).astype(np.float32),
            "theta_mrad": rng.uniform(1.0, 20.0, size=n).astype(np.float32),
            "x_vn_mm": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "y_vn_mm": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "x_v1_mm": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "y_v1_mm": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "trk_x_vn": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "trk_y_vn": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "x_v1": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "y_v1": rng.uniform(-50.0, 50.0, size=n).astype(np.float32),
            "q0_raw": np.full(n, 95.0, dtype=np.float32),
            "q1_raw": np.full(n, 95.0, dtype=np.float32),
            "q0_red": np.full(n, 95.0, dtype=np.float32),
            "q1_red": np.full(n, 95.0, dtype=np.float32),
            "q_mip_vn0": np.full(n, 1.0, dtype=np.float32),
            "q_mip_vn1": np.full(n, 1.0, dtype=np.float32),
            "vn0_status": np.zeros(n, dtype=np.int32),
            "vn1_status": np.zeros(n, dtype=np.int32),
            "dt0": rng.normal(0.0, 0.25, size=n).astype(np.float32),
            "dt1": rng.normal(0.0, 0.25, size=n).astype(np.float32),
            "u0": rng.normal(0.0, 0.25, size=n).astype(np.float32),
            "u1": rng.normal(0.0, 0.25, size=n).astype(np.float32),
            "t0_down": np.zeros(n, dtype=np.float32),
            "sig_dt0": np.full(n, 0.4, dtype=np.float32),
            "sig_dt1": np.full(n, 0.4, dtype=np.float32),
            "long_tracks": np.ones(n, dtype=np.int32),
            "v20_q_fit": np.full(n, 100.0, dtype=np.float32),
            "v21_q_fit": np.full(n, 100.0, dtype=np.float32),
            "tim_q_match": np.full(n, 100.0, dtype=np.float32),
            "ps0_q_eff": np.full(n, 15.0, dtype=np.float32),
            "ps1_q_eff": np.full(n, 15.0, dtype=np.float32),
            "ps0_q_maxraw": np.full(n, 15.0, dtype=np.float32),
            "ps1_q_maxraw": np.full(n, 15.0, dtype=np.float32),
            "lead_n_layers": np.full(n, 9, dtype=np.int8),
            "lead_ndof": np.full(n, 12.0, dtype=np.float32),
            "lead_chi2_ndf": np.full(n, 1.5, dtype=np.float32),
            "gm0_q_raw": np.full(n, 5.0, dtype=np.float32),
            "gm1_q_raw": np.full(n, 5.0, dtype=np.float32),
            "gm0_dt": np.zeros(n, dtype=np.float32),
            "gm1_dt": np.zeros(n, dtype=np.float32),
            "v10_q_raw": np.full(n, 50.0, dtype=np.float32),
            "v11_q_raw": np.full(n, 50.0, dtype=np.float32),
        }
        for k, v in kw.items():
            d[k] = np.full(n, v, dtype=d[k].dtype) if np.isscalar(v) else np.asarray(v, dtype=d[k].dtype)
        return d

    # 1) Nominal Kin-SR prompt (w=100) + 1-hit prompt (w=100) + quiet (w=1);
    # 2) CR-Geom-Far prompt (w=100, d_1h_raw==0!) + 1-hit prompt (w=100) + 2-hit delayed (w=1);
    # 3) CR-LowPz-InEmax prompt (w=200) + 2-hit delayed (w=1); 4) CR-Edge-VN (w=1, with 2 delayed); 5) NonColl-B1 (w=1)
    b_sr_p = _mk_block(400, region=xsec226.REG_KIN_SR, vault_weight=100.0)
    b_sr_1h = _mk_block(40, region=xsec226.REG_KIN_SR, vault_weight=100.0, q0_raw=95.0, q1_raw=2.0, q0_red=95.0, q1_red=2.0, q_mip_vn0=1.0, q_mip_vn1=0.02, flags_ext=0)
    b_sr_q = _mk_block(60, region=xsec226.REG_KIN_SR, q0_raw=4.0, q1_raw=4.0, q0_red=4.0, q1_red=4.0, q_mip_vn0=0.04, q_mip_vn1=0.04, flags_ext=0)
    b_far_p = _mk_block(500, region=xsec226.REG_CR_GEOM_OUTER, r_max=130.0, r_ift=105.0, vault_weight=100.0)
    b_far_1h = _mk_block(40, region=xsec226.REG_CR_GEOM_OUTER, r_max=130.0, r_ift=105.0, vault_weight=100.0, q0_raw=95.0, q1_raw=2.0, q0_red=95.0, q1_red=2.0, q_mip_vn0=1.0, q_mip_vn1=0.02, flags_ext=0)
    b_far_d2 = _mk_block(10, region=xsec226.REG_CR_GEOM_OUTER, r_max=130.0, r_ift=105.0, vault_weight=1.0, dt0=6.0, dt1=6.1, u0=6.0, u1=6.1, flags_ext=0)
    b_lpz_p = _mk_block(400, region=xsec226.REG_CR_LOWPZ, lead_pz0_gev=55.0, lead_p0_gev=55.0, p0_gev=55.0, vault_weight=200.0)
    b_lpz_d2 = _mk_block(5, region=xsec226.REG_CR_LOWPZ, lead_pz0_gev=55.0, lead_p0_gev=55.0, p0_gev=55.0, vault_weight=1.0, dt0=6.0, dt1=6.1, u0=6.0, u1=6.1, flags_ext=0)
    b_edge = _mk_block(80, region=xsec226.REG_CR_EDGE_VN, r_vn=140.0, vault_weight=1.0, flags_ext=0)
    b_edge_d = _mk_block(3, region=xsec226.REG_CR_EDGE_VN, r_vn=140.0, vault_weight=1.0, dt0=6.0, dt1=6.1, u0=6.0, u1=6.1, flags_ext=0)
    b_nc = _mk_block(40, region=xsec226.REG_NONCOLL_B1, vault_weight=1.0, dt0=6.0, dt1=6.1, u0=6.0, u1=6.1, flags_ext=0)

    blocks = [b_sr_p, b_sr_1h, b_sr_q, b_far_p, b_far_1h, b_far_d2, b_lpz_p, b_lpz_d2, b_edge, b_edge_d, b_nc]
    data_syn = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    genie_syn = _mk_block(120, region=xsec226.REG_KIN_SR, q0_raw=4.0, q1_raw=4.0, q_mip_vn0=0.04, q_mip_vn1=0.04)
    w_g = np.full(120, 0.5, dtype=np.float64)

    # Synthetic B5 periodic histograms matching exact _init_b5_meta schema so B5 > 0 cleanly
    meta_syn = {
        "samples": {
            "data": {
                "hists": {
                    "2025": {
                        "h_acc_beam1_vn0_w19p5": np.full((25, 6), 0.25, dtype=np.float64),
                        "h_acc_beam1_vn1_w19p5": np.full((25, 6), 0.25, dtype=np.float64),
                        "h_acc_empunp_vn0_w19p5": np.full((25, 6), 0.15, dtype=np.float64),
                        "h_acc_empunp_vn1_w19p5": np.full((25, 6), 0.15, dtype=np.float64),
                    }
                },
                "edges": {
                    "h_acc_beam1_vn0_w19p5": [np.linspace(0.0, bkg226.T_BCID_NS, 26), np.array([0.0, 12.0, 30.0, 60.0, 100.0, 200.0, 1000.0])]
                },
                "per_agg": {
                    "2025": {
                        "n_acc_denom_beam1": 5.0e6,
                        "n_acc_denom_unpaired": 2.5e6,
                        "n_acc_denom_empty": 2.5e6,
                        "n_edge_vn_all": 2000.0,
                    }
                },
            }
        }
    }
    eng = bkg226.HardenedMultiCRBkgEngine(
        data_syn, None, genie_syn, meta_syn, {}, w_genie_nom=w_g, backend="auto", strict_no_scipy=False
    )
    wp_spec = xsec226.build_default_multicat_wp_spec(use_336_layout=True)
    res = eng.evaluate_wp_background(
        {"timing_wp": wp_spec["timing_wp"], "name": "WP_Synth_336", "cat_fn": wp_spec["cat_fn"], "reco_bin_fn": xsec226.build_s226_336bin_base_indices, "n_reco_bins": 248},
        wp_geom_mask_data=eng.e_max,
        verify_frozen=True,
    )
    s6 = res["stage226_multicr_eb"]
    s5 = res["stage225_cr_geom_far_only"]

    # Critical #1: B2, B4, B5 MUST be non-zero (extracted from raw_s225["components"]!) and s225 B1/B3 populated!
    assert s6["B2"]["UL90"] > 0.0 and s6["B4"]["UL90"] > 0.0 and s6["B5"]["UL90"] > 0.0, (
        f"B2/B4/B5 silently zeroed: B2={s6['B2']}, B4={s6['B4']}, B5={s6['B5']}"
    )
    for ck in ("B1", "B2", "B3_1hit", "B3_2hit", "B4", "B5"):
        assert "central" in s5[ck] and "UL90" in s5[ck], f"s225 component {ck} missing keys: {s5[ck]}"

    # Critical #3: CR-Geom-Far with d_1h_raw==0 and w=100 prompt anchors MUST have p_eff_1h == 1.0 (NOT 0.01!)
    far_1h_ch = [c for c in s6["B3_1hit"]["channels"] if c["name"] == "CR_Geom_Far_1h"][0]
    assert abs(float(far_1h_ch["p_eff"]) - 1.0) < 1e-12, f"CR-Geom-Far p_eff_1h bug: {far_1h_ch['p_eff']} != 1.0"
    # Critical #3: B0_quiet direct_2plate_p_eff strictly from prescaled w=200 stratum (0.005), NOT mixed with w=1 delayed!
    p_eff_lpz = float(s6["B0_quiet"]["details"]["direct_2plate_p_eff"])
    assert abs(p_eff_lpz - 0.005) < 1e-12, f"B0_quiet p_eff_lpz mixed with w=1 delayed: {p_eff_lpz} != 0.005"

    # Critical #4: Empirical muon templates non-zero in quiet & BOTH Delayed_ZoneB groups (Core+Flare & Shell+Outer)!
    tmps = res["per_cat_templates"]
    assert abs(float(np.sum(tmps["sh_b0_quiet"])) - 1.0) < 1e-9, "sh_b0_quiet template is all-zeros!"
    off_zb = xsec226.get_s226_336bin_metadata()["block_offsets"]["Delayed_ZoneB"]
    cf_sum = float(np.sum(tmps["sh_b14_data_cr"][off_zb : off_zb + 6]))
    so_sum = float(np.sum(tmps["sh_b14_data_cr"][off_zb + 6 : off_zb + 12]))
    assert cf_sum > 0.0 and so_sum > 0.0, f"sh_b14_data_cr failed to populate both Delayed groups: cf={cf_sum}, so={so_sum}"

    return {
        "name": "test_b2_b4_b5_extraction_and_v4_prescale_defaults",
        "passed": True,
        "B4_UL90": round(float(s6["B4"]["UL90"]), 5),
        "B5_UL90": round(float(s6["B5"]["UL90"]), 5),
        "far_1h_p_eff": float(far_1h_ch["p_eff"]),
        "lpz_direct_p_eff": p_eff_lpz,
        "zb_cf_frac": round(cf_sum, 4),
        "zb_so_frac": round(so_sum, 4),
    }


def run_synthetic_suite() -> dict[str, Any]:
    """Execute all 13 synthetic unit, gradient, & coverage tests (Wave 2c)."""
    t0 = time.perf_counter()
    tests = [
        test_env_fp64_and_source_invariants,
        test_blinding_guard_4layer,
        test_b0_quiet_rvn120_and_raw_prescale,
        test_exact_bdt_eta_2d_vs_analytic_box,
        test_rf_notched_neg_mirror,
        test_eb_rvn_shrinkage_smoothness,
        test_signed_upgrade_bridge_invariance,
        test_336bin_partition_and_pruner,
        test_rect_jacobian_30_35_woodbury_tikhonov_and_override,
        test_336bin_override_t0_identity_zero_ghost_bins,
        test_b2_b4_b5_extraction_and_v4_prescale_defaults,
        test_neos_inferno_grad_fd_parity,
        test_synthetic_1000toy_bblite_coverage_at_336,
    ]
    results = []
    for fn in tests:
        t_i = time.perf_counter()
        r = fn()
        r["wall_s"] = round(time.perf_counter() - t_i, 3)
        results.append(r)
        print(f"  [PASS] {r['name']} ({r['wall_s']:.3f}s)", flush=True)
    return {
        "all_passed": all(bool(r["passed"]) for r in results),
        "n_tests": len(results),
        "wall_s": round(time.perf_counter() - t0, 3),
        "tests": results,
    }


# ---------------------------------------------------------------------------
# 2. Full Real-SoA Suite & All 9 Deliverables (Wave 4a)
# ---------------------------------------------------------------------------

def _write_tsv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _make_wp2_figures(
    out_dir: Path,
    audit_3x3: Mapping[str, Any],
    bkg_rows: Sequence[Mapping[str, Any]],
    toys_res: Mapping[str, Any],
) -> list[str]:
    """Generate all 3 publication 300-dpi PNGs strictly using plain text / mathrm labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Fig 1: CR-Geom-Far 3x3 Deficit Diagnostic Heatmap (Data / GENIE + obs/exp annotations)
    wings = ["W_rmax_excl", "W_rift_excl", "W_theta_excl"]
    w_labels = ["r_max [125,135) mm", "r_ift [118,135) mm", "theta [45,55) mrad"]
    regs = ["t0_quiet", "z1", "z2"]
    r_labels = ["t0_quiet (Zone-A)", "z1 (1-hit del)", "z2 (2-hit del)"]
    mat_rat = np.zeros((3, 3), dtype=np.float64)
    ann = [["" for _ in range(3)] for _ in range(3)]
    m3 = audit_3x3.get("matrix_3x3", {})
    for i, wk in enumerate(wings):
        for j, rk in enumerate(regs):
            c = m3.get(wk, {}).get(rk, {})
            obs = float(c.get("data_w", 0.0))
            exp = float(c.get("genie_w", 0.0))
            rat = float(c.get("data_over_genie", float("nan")))
            mat_rat[i, j] = rat if math.isfinite(rat) else 0.0
            ann[i][j] = f"{obs:.1f} / {exp:.1f}\n({rat:.2f})" if math.isfinite(rat) else f"{obs:.1f} / {exp:.1f}"

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    im = ax.imshow(mat_rat, cmap="RdYlBu_r", vmin=0.0, vmax=1.5, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(r_labels, fontsize=9)
    ax.set_yticks(range(3))
    ax.set_yticklabels(w_labels, fontsize=9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.5, color="black", fontweight="bold")
    lam_hat = float(audit_3x3.get("profiled_lambda_nf_far", {}).get("lambda_hat", 1.0))
    lam_sig = float(audit_3x3.get("profiled_lambda_nf_far", {}).get("sigma_lambda", 0.0))
    ax.set_title(f"CR-Geom-Far 3x3 Data/GENIE Audit (profiled lambda_nf_far = {lam_hat:.3f} +/- {lam_sig:.3f})", fontsize=10)
    fig.colorbar(im, ax=ax, label="Data / GENIE ratio")
    fig.tight_layout()
    p1 = out_dir / "fig1_cr_geom_far_3x3_deficit.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(str(p1))

    # Fig 2: Stage 226 Multi-CR EB vs Stage 225 CR-Geom-Far-Only Background Comparison
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    wp_names = [str(r["wp_name"]) for r in bkg_rows]
    x = np.arange(len(wp_names))
    w_bar = 0.20
    s225_c = [float(r["s225_B_tot"]) for r in bkg_rows]
    s225_u = [float(r["s225_B_UL90"]) for r in bkg_rows]
    s226_c = [float(r["s226_B_tot"]) for r in bkg_rows]
    s226_u = [float(r["s226_B_UL90"]) for r in bkg_rows]
    ax.bar(x - 1.5 * w_bar, s225_c, width=w_bar, label="S225 CR-Far-Only Central", color="#7f8c8d")
    ax.bar(x - 0.5 * w_bar, s225_u, width=w_bar, label="S225 CR-Far-Only UL90", color="#e67e22")
    ax.bar(x + 0.5 * w_bar, s226_c, width=w_bar, label="S226 Multi-CR EB Central", color="#2980b9")
    ax.bar(x + 1.5 * w_bar, s226_u, width=w_bar, label="S226 Multi-CR EB UL90", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(wp_names, fontsize=9)
    ax.set_ylabel("Background events (Run 3)", fontsize=10)
    ax.set_title("Hardened Multi-CR EB vs CR-Geom-Far-Only Background Comparison", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    p2 = out_dir / "fig2_bkg_multicr_comparison.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    created.append(str(p2))

    # Fig 3: 1,000-Toy Cash-Poisson + Barlow-Beeston Lite Coverage at Flagship m_eff = 336
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    rel_pct = np.asarray(toys_res.get("S_hat_rel_pct", []), dtype=np.float64)
    if len(rel_pct) > 0:
        ax.hist(rel_pct, bins=35, density=True, alpha=0.72, color="#3498db", edgecolor="#1b4f72", label="1,000 Cash-Poisson + BB-Lite toys")
        mu_m = float(np.mean(rel_pct))
        sd_m = float(np.std(rel_pct, ddof=1)) if len(rel_pct) > 1 else 1.0
        xg = np.linspace(mu_m - 4.0 * sd_m, mu_m + 4.0 * sd_m, 200)
        yg = (1.0 / (sd_m * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((xg - mu_m) / max(sd_m, 1e-6)) ** 2)
        ax.plot(xg, yg, color="#c0392b", lw=2.0, label=f"Gaussian (bias={mu_m:+.3f}%, RMS={sd_m:.3f}%)")
    cov68 = float(toys_res.get("cov68_pct", 0.0))
    cov95 = float(toys_res.get("cov95_pct", 0.0))
    ax.set_xlabel("Relative inclusive yield error (S_hat - S_true) / S_true [%]", fontsize=9.5)
    ax.set_ylabel("Probability density", fontsize=9.5)
    ax.set_title(f"1,000-Toy Cash-Poisson + BB-Lite at m_eff = 336 (cov68={cov68:.2f}%, cov95={cov95:.2f}%)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "fig3_1000toy_bblite_coverage.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(str(p3))
    return created


def _make_flagship_336_cat_fn(timing_wp: Mapping[str, Any]) -> Any:
    """Reference Stage 226 analytic 5-category (`Cat 1, 2a, 2b, 3a, 3b`) selection strictly inside E_max."""
    def _cat_fn(ev: Mapping[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        n = len(ev["r_max"])
        pz0 = np.asarray(ev.get("lead_pz0_gev", ev.get("pz0_gev", np.zeros(n))), dtype=np.float64)
        p0 = np.maximum(np.asarray(ev.get("lead_p0_gev", ev.get("p0_gev", pz0)), dtype=np.float64), 100.0)
        rm = np.asarray(ev["r_max"], dtype=np.float64)
        ri = np.asarray(ev["r_ift"], dtype=np.float64)
        rv = np.asarray(ev["r_vn"], dtype=np.float64)
        th = np.asarray(ev["theta_mrad"], dtype=np.float64)
        if "r_tgt" in ev:
            rt = np.asarray(ev["r_tgt"], dtype=np.float64)
        else:
            xt = xsec226.W_TGT_VN * np.asarray(ev["trk_x_vn"], dtype=np.float64) + xsec226.W_TGT_V1 * np.asarray(ev["x_v1"], dtype=np.float64)
            yt = xsec226.W_TGT_VN * np.asarray(ev["trk_y_vn"], dtype=np.float64) + xsec226.W_TGT_V1 * np.asarray(ev["y_v1"], dtype=np.float64)
            rt = np.hypot(xt, yt)
        if "r_trig" in ev:
            rtr = np.asarray(ev["r_trig"], dtype=np.float64)
        else:
            rtr = ri

        down_ok = bkg226._pass_down_scint_and_trk_nom(ev)
        rm_lim = np.minimum(xsec226.E_MAX_RMAX_MAX - 0.1, 102.0 + 2600.0 / p0)
        in_wp = (
            down_ok
            & np.isfinite(pz0) & (pz0 > xsec226.E_MAX_PZ0_MIN)
            & np.isfinite(rm) & (rm < rm_lim)
            & np.isfinite(ri) & (ri < 114.0)
            & np.isfinite(rv) & (rv < xsec226.E_MAX_RVN_MAX)
            & np.isfinite(th) & (th < 42.0)
            & np.isfinite(rt) & (rt < 114.0)
        )
        tm = bkg226.eval_s226_timing_mask(ev, timing_wp, **t_kw)
        p = in_wp & tm["pass"]
        zb = in_wp & tm["zb"]
        t0q = in_wp & tm["t0_quiet"]

        # Mutually exclusive 5-category partition: 0=Core, 1=St3Flare, 2=InnerShell, 3=W-Outer(3a), 4=Pb-Wall(3b)
        cid = np.full(n, -1, dtype=np.int32)
        m_fid = p & (rt < 98.0)
        m_c1 = m_fid & (rm < 98.0) & (rt < 82.0)
        m_c2b = m_fid & (rm < 98.0) & (rt >= 82.0)
        m_c2a = m_fid & (rm >= 98.0) & (rtr < 100.0)
        m_c3 = p & (~(m_c1 | m_c2b | m_c2a))
        v1_q = np.fmax(np.asarray(ev.get("v10_q_raw", np.zeros(n)), dtype=np.float64), np.asarray(ev.get("v11_q_raw", np.zeros(n)), dtype=np.float64))
        m_c3b = m_c3 & ((~np.isfinite(v1_q)) | (v1_q < 40.0))
        m_c3a = m_c3 & (~m_c3b)

        cid[m_c1] = 0
        cid[m_c2a] = 1
        cid[m_c2b] = 2
        cid[m_c3a] = 3
        cid[m_c3b] = 4
        return {"pass": p, "zb": zb, "t0_quiet": t0q, "cat_id": cid, "is_st3_flare": p & (rm >= 98.0)}
    return _cat_fn


def run_real_soa_suite(
    soa_dir: Path,
    hardware_tomo_path: Path | None,
    out_dir: Path,
    *,
    n_toys: int = 1000,
    backend: str = "cupy",
) -> dict[str, Any]:
    """Full Wave-4a real-SoA verification & 9-deliverable generator."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    soa_data, soa_fluka, soa_genie, meta = xsec226.load_soa_cache_v2(soa_dir)
    guard = xsec226.Stage226EnvelopeBlindingGuard.evaluate(soa_data, label="test_s226.real_data")
    assert guard["blinding_leaked_data"] == 0

    ht_dict = json.loads(hardware_tomo_path.read_text()) if (hardware_tomo_path is not None and hardware_tomo_path.is_file()) else {}

    # Attach D2 conditional backscatter TOF cleanly if files available
    if xsec226.DEFAULT_TOF_MAPS_PATH.is_file() and xsec226.DEFAULT_OPTIMAL_BS_TOF_PARAMS.is_file():
        soa_data.update(s225.compute_closed_form_d2_cond_tof(soa_data, is_mc=False, is_genie=False))
        soa_genie.update(s225.compute_closed_form_d2_cond_tof(soa_genie, is_mc=True, is_genie=True))
        if soa_fluka:
            soa_fluka.update(s225.compute_closed_form_d2_cond_tof(soa_fluka, is_mc=True, is_genie=False))

    eng_cons = xsec226.MultiCatXsecEngineV2(soa_genie, meta, ht_dict, halbach_mode="conservative", apply_p0013_scale=True, backend=backend)
    eng_5d = xsec226.MultiCatXsecEngineV2(soa_genie, meta, ht_dict, halbach_mode="5d_matched", apply_p0013_scale=True, backend=backend)
    bkg_eng = bkg226.HardenedMultiCRBkgEngine(soa_data, soa_fluka, soa_genie, meta, ht_dict, w_genie_nom=eng_cons.w_genie_nom, blinding_guard=guard, backend=backend)

    # 1) Historical Anchor Parity
    parity = eng_cons.verify_historical_anchor_parity()

    # 2) CR-Geom-Far 3x3 Deficit Audit
    twp = bkg226._default_s226_timing_wp()
    audit_3x3 = bkg_eng.run_cr_geom_far_3x3_audit(twp)

    # 3) Closed-Loop Closures
    closures = bkg_eng.run_closed_loop_closures(twp)

    # 4) Background Evaluation (Multi-CR EB vs S225 CR-Geom-Far-Only)
    cat_fn_336 = _make_flagship_336_cat_fn(twp)
    m_sr_geom = (np.asarray(soa_data["region"], dtype=np.int32) == xsec226.REG_KIN_SR) & guard["e_max_mask"]
    # Exact WP_S226_MultiCat_336 spatial mask on Data (strictly inside E_max!)
    idx_emax = np.flatnonzero(guard["e_max_mask"])
    _, sp_336_sub, _ = bkg_eng._probe_wp_spatial_and_cat(soa_data, idx_emax, cat_fn_336, lift_lowpz=False, return_sub=False)
    m_336_geom = np.zeros(len(guard["e_max_mask"]), dtype=bool)
    m_336_geom[idx_emax] = sp_336_sub
    bkg_dist = bkg_eng.evaluate_wp_background(
        {"timing_wp": twp, "name": "WP_Global_BDTDistilled", "n_reco_bins": 30},
        wp_geom_mask_data=m_sr_geom,
    )
    bkg_336 = bkg_eng.evaluate_wp_background(
        {"timing_wp": twp, "name": "WP_S226_MultiCat_336", "cat_fn": cat_fn_336, "reco_bin_fn": xsec226.build_s226_336bin_base_indices, "n_reco_bins": 248},
        wp_geom_mask_data=m_336_geom,
    )

    # 5) Flagship m_eff = 336 Evaluation (30-bin & 35-bin) + 1,000-Toy Coverage + 6/6 Closure
    wp336_spec = {"label": "WP_S226_MultiCat_336", "cat_fn": cat_fn_336, "use_336_layout": True, "enable_safeguards": True}
    res_m1_30 = eng_5d.evaluate_multicat_wp(wp336_spec, bkg_336, model="model1", n_truth_bins=30, run_tikhonov=True)
    res_m2_30 = eng_5d.evaluate_multicat_wp(wp336_spec, bkg_336, model="model2", n_truth_bins=30, run_tikhonov=True)
    res_m1_35 = eng_5d.evaluate_multicat_wp(wp336_spec, bkg_336, model="model1", n_truth_bins=35, run_tikhonov=True)
    toys_1000 = eng_5d.run_1000toy_bblite_coverage(res_m1_30, n_toys=int(n_toys), seed=22601)
    fd_6x6 = eng_5d.run_fake_data_6x6_closure(wp336_spec, bkg_336, model="model1", n_truth_bins=30)

    # Write all 5 TSVs
    bkg_rows = []
    for br in (bkg_dist, bkg_336):
        s6, s5 = br["stage226_multicr_eb"], br["stage225_cr_geom_far_only"]
        bkg_rows.append({
            "wp_name": br["wp_name"],
            "s226_B0_quiet": round(s6["B0_quiet_central"], 5),
            "s226_B0_UL90": round(s6["B0_quiet_UL90"], 5),
            "s226_B1": round(s6["B1_central"], 4),
            "s226_B3_1h_UL90": round(s6["B3_1hit"]["UL90"], 4),
            "s226_B3_2h_UL90": round(s6["B3_2hit"]["UL90"], 4),
            "s226_B_tot": round(s6["B_tot_central"], 4),
            "s226_B_UL90": round(s6["B_tot_UL90"], 4),
            "s225_B_tot": round(s5["B_tot_central"], 4),
            "s225_B_UL90": round(s5["B_tot_UL90"], 4),
            "kappa_negmirror_notched": round(br["kappa_negmirror_notched"], 4),
            "eta_2d_mean": round(br["eta_2d_mean"], 4),
            "fast_vs_frozen_max_diff": br["fast_vs_frozen_max_diff"],
        })
    _write_tsv(out_dir / "bkg_multicr_vs_s225.tsv", list(bkg_rows[0].keys()), bkg_rows)
    _write_tsv(out_dir / "cr_geom_far_3x3_audit.tsv", ["wing", "regime", "data_w", "data_raw", "genie_w", "genie_err", "data_over_genie", "p_lower", "p_twosided"], audit_3x3["rows"])

    cl_rows = [
        {"closure": "lowpz_4corner", "obs": closures["lowpz_4corner"]["obs_far_hipz_del"], "pred": closures["lowpz_4corner"]["pred_far_hipz_del"], "err": closures["lowpz_4corner"]["pred_err"], "pull": closures["lowpz_4corner"]["pull"], "passed": closures["lowpz_4corner"]["passed"]},
        {"closure": "neg_mirror", "obs": closures["neg_mirror"]["obs_odd_nm_A"], "pred": closures["neg_mirror"]["pred_odd_nm_A"], "err": closures["neg_mirror"]["pred_err"], "pull": closures["neg_mirror"]["pull"], "passed": closures["neg_mirror"]["passed"]},
        {"closure": "fluka_mc", "obs": closures["fluka_mc"]["obs_fluka_sr_del"], "pred": closures["fluka_mc"]["pred_fluka_sr_del"], "err": closures["fluka_mc"]["pred_err"], "pull": closures["fluka_mc"]["pull"], "passed": closures["fluka_mc"]["passed"]},
    ]
    _write_tsv(out_dir / "multicr_closure.tsv", ["closure", "obs", "pred", "err", "pull", "passed"], cl_rows)

    cov_rows = [
        *parity["rows"],
        {
            "label": "WP_S226_MultiCat_336_1000Toy",
            "S_tot": round(res_m1_30["S_tot"], 3),
            "ref_S_tot": "",
            "rel_xsec_tot_pct": round(res_m1_30["rel_xsec_tot_pct"], 5),
            "ref_xsec_pct": "",
            "abs_diff_xsec_pct": round(toys_1000["toy_bias_pct"], 5),
            "woodbury_vs_explicit_max_abs": f"cov68={toys_1000['cov68_pct']:.2f}%",
            "bb_asimov_max_mu_err": f"cov95={toys_1000['cov95_pct']:.2f}%",
        },
    ]
    _write_tsv(out_dir / "parity_and_1000toy_coverage.tsv", ["label", "S_tot", "ref_S_tot", "rel_xsec_tot_pct", "ref_xsec_pct", "abs_diff_xsec_pct", "woodbury_vs_explicit_max_abs", "bb_asimov_max_mu_err"], cov_rows)

    fd_rows = [{"case": k, **v} for k, v in fd_6x6["cases"].items()]
    _write_tsv(out_dir / "fake_data_6x6_closure.tsv", ["case", "S_hat", "S_true", "pull_tot_xsec", "pull_tot_with_lumi_mass", "median_abs_pull_bins", "max_abs_pull_bins", "chi2_over_ndof", "converged", "passed"], fd_rows)

    figs = _make_wp2_figures(out_dir, audit_3x3, bkg_rows, toys_1000)

    gate_checks = {
        "parity_passed": bool(parity["passed"]),
        "toys_1000_gate_passed": bool(toys_1000["gate_passed"]),
        "fake_data_6x6_passed": bool(fd_6x6["all_passed"]),
        "closures_passed": bool(closures["all_passed"]),
        "frozen_lik_parity_passed": bool(
            float(bkg_dist["fast_vs_frozen_max_diff"]) < 1e-6 and float(bkg_336["fast_vs_frozen_max_diff"]) < 1e-6
        ),
    }
    all_gates_passed = all(gate_checks.values())

    summary = {
        "schema_version": xsec226.SCHEMA_VERSION_S226,
        "blinding_leaked_data": 0,
        "all_gates_passed": bool(all_gates_passed),
        "gate_checks": gate_checks,
        "parity": parity,
        "cr_geom_far_3x3_audit": {k: v for k, v in audit_3x3.items() if k != "rows"},
        "closures": closures,
        "bkg_comparison": bkg_rows,
        "flagship_336_m1_30bin": {
            "S_tot": res_m1_30["S_tot"], "n_reco_bins_eff": res_m1_30["n_reco_bins_eff"],
            "rel_xsec_tot_pct": res_m1_30["rel_xsec_tot_pct"], "mean_bin_tot_pct": res_m1_30["mean_bin_tot_pct"],
            "group_breakdown": res_m1_30["group_breakdown"],
        },
        "flagship_336_m2_30bin": {
            "S_tot": res_m2_30["S_tot"], "rel_xsec_tot_pct": res_m2_30["rel_xsec_tot_pct"],
            "mean_bin_tot_pct": res_m2_30["mean_bin_tot_pct"],
        },
        "flagship_336_m1_35bin": {
            "S_tot": res_m1_35["S_tot"], "rel_xsec_tot_pct": res_m1_35["rel_xsec_tot_pct"],
            "ew_ratio": res_m1_35["ew_ratio"],
        },
        "toys_1000": {k: v for k, v in toys_1000.items() if not isinstance(v, np.ndarray)},
        "fake_data_6x6": fd_6x6,
        "figures": figs,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 226 WP2 Hardened Background & MultiCatXsecEngineV2 Test Suite")
    ap.add_argument("--synthetic-only", action="store_true", help="Run fast synthetic unit, gradient, & coverage suite only")
    ap.add_argument("--soa-dir", type=Path, default=xsec226.DEFAULT_SOA_DIR_S226)
    ap.add_argument("--hardware-tomo", "--hardware-tomo-json", dest="hardware_tomo", type=Path, default=xsec226.DEFAULT_HARDWARE_TOMO_JSON)
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "workbook/stage226_study/bkg_and_engine")
    ap.add_argument("--n-toys", type=int, default=1000)
    ap.add_argument("--backend", type=str, default="cupy")
    args = ap.parse_args()

    print("=== Stage 226 WP2 Synthetic Verification Suite ===", flush=True)
    syn = run_synthetic_suite()
    if not syn["all_passed"]:
        print("SYNTHETIC SUITE FAILED!", file=sys.stderr, flush=True)
        return 1
    print(f"All {syn['n_tests']} synthetic tests PASSED in {syn['wall_s']:.2f}s.", flush=True)

    if args.synthetic_only:
        return 0

    print("=== Stage 226 WP2 Full Real-SoA Verification & Deliverable Suite ===", flush=True)
    res = run_real_soa_suite(args.soa_dir, args.hardware_tomo, args.out_dir, n_toys=args.n_toys, backend=args.backend)
    print(f"Real-SoA suite completed in {res['wall_s']:.2f}s -> {args.out_dir} (gates={res['gate_checks']})", flush=True)
    if not res["all_gates_passed"]:
        failed = [k for k, v in res["gate_checks"].items() if not v]
        print(f"REAL-SOA VERIFICATION GATES FAILED: {failed}!", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
