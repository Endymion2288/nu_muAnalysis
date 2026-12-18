#!/usr/bin/env python3
"""
test_s227_bkg_engine.py — Stage 227 WP3 Verification & Smoke Suite (R2 Audit-Hardened):
  - `--synthetic-only`: All 10 mandatory synthetic unit/blinding/parity/coverage tests (< 30 s).
  - `--real-soa`: Real Contract-1 Schema 22701 SoA validation & smoke check.
  - Emits compact `summary.json` dynamically computing `blinding_leaked_data` (0 on pass)
    and stamping `zero_reduced_charge_global_enforced=True` and `schema_version=22701`.
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / CuPy / PyTorch!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s227_cache/cupy_cache")

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
from s227_mfmc_geom_muon import (
    BY_BORE_T,
    DEFAULT_TI12MC04_STRATA,
    DIPOLE_0_ZC_MM,
    DIPOLE_1_ZC_MM,
    DIPOLE_2_ZC_MM,
    MFMCGeomMuonEngine,
    N_ANALYSIS_BINS,
    SCHEMA_VERSION,
    _load_cupy_raytracer,
    _release_gpu_pools,
    compute_veach_mis_weights,
    crossfit_mfmc_estimate,
    eval_stratum_proposal_pdf,
    eval_total_bfield_cpu,
    leff_profile_ul,
    load_faser_field_table,
    log_leff,
    mc_gamma_poisson_ul,
    raytrace_f2_cpu_fp64,
    raytrace_f2_fp64,
)
from s227_unified_bkg_engine import (
    ALL_9_BKG_NAMES,
    BLINDING_GUARD_VERSION,
    CutRule,
    FLAG_DOWN_NOPS23_VALID,
    FLAG_DOWN_VALID,
    FLAG_HAS_CALIBRATED_TIME,
    FLAG_HAS_RED,
    FLAG_IS_COLL,
    FLAG_IS_EMPTY_BCID,
    FLAG_IS_MC,
    FLAG_IS_UNP_B1,
    FLAG_IS_UNP_B2,
    FLAG_IS_W1_PROMPT2H,
    FLAG_IS_W2_NEGMIRROR,
    FLAG_IS_W3_VETOGM_PROMPT,
    FLAG_IS_W4_1HIT_PROMPT,
    FLAG_VETOGM_ACTIVE,
    FLAG_VN0_VALID,
    FLAG_VN1_VALID,
    GENIE_V7_NOM_RUN_WEIGHTS_335P92,
    INT6_TAB18_LUMI_2024_FB,
    INT6_TAB18_NREACH_2024,
    PERIOD_2022,
    PERIOD_2024_PRE,
    PERIOD_2025_P13,
    PERIOD_2025_P14,
    REG_CR_ULTRALOWPZ,
    REG_NONCOLL_B1,
    REG_NONCOLL_EMP,
    REG_NONCOLL_UNP,
    REG_VR_OUTER_ATLAS,
    RUN22_24_TOTAL_LUMI_INVFB,
    RUN3_TOTAL_LUMI_INVFB,
    Stage227AtlasBlindingGuard,
    UnifiedBkgEngine,
    _resolve_strict_fast_backend,
    build_pooled_b1_strata,
    compare_qraw_vs_qred,
    compute_honest_100x_scorecard,
    eval_ben_method_a_baseline,
    eval_cut_rule_mask,
    eval_vetonu_quiet_mask,
    load_s227_soa,
    make_prd_wp0_rule,
    normalize_mc_phys_weights_to_335p92_fb,
    parse_v1_acc_b5_from_meta,
    reproduce_prd_int_baseline,
    run_12_case_blinding_self_test,
)
from s227_sat_gpu_scanner import (
    SAT6DScanner,
    SAT6DTable,
    SAT_BOX_AXES,
    SAT_CIRCLE_AXES,
)


# ---------------------------------------------------------------------------
# 1. Synthetic Contract-1 Multi-Stream SoA Generator (100% Blinding-Clean!)
# ---------------------------------------------------------------------------

def make_synthetic_soa(seed: int = 22701, n_per_stream: int = 3000) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a compact, 100% blinding-clean synthetic Contract-1 SoA with distinct MC streams."""
    rng = np.random.default_rng(seed)

    def _base_stream(n: int, *, is_mc: bool, region: int, flags_val: int, weight_val: float, pz_lo: float, pz_hi: float, period_id: int = PERIOD_2024_PRE) -> dict[str, np.ndarray]:
        x_vn = rng.uniform(-220.0, 240.0, size=n)
        y_vn = rng.uniform(-240.0, 220.0, size=n)
        # Official (0, 0) origin matching definitions.yaml:111-112 & WP1!
        r_vn = np.hypot(x_vn, y_vn)
        x_v1 = x_vn * 0.75 + rng.normal(0.0, 12.0, size=n)
        y_v1 = y_vn * 0.75 + rng.normal(0.0, 12.0, size=n)
        x_ift = x_v1 + rng.normal(0.0, 5.0, size=n)
        y_ift = y_v1 + rng.normal(0.0, 5.0, size=n)
        r_ift = np.hypot(x_ift, y_ift)
        r_max = np.maximum(r_ift * 0.9 + rng.uniform(5.0, 45.0, size=n), 20.0)
        theta = rng.uniform(2.0, 140.0, size=n)
        pz = rng.uniform(pz_lo, pz_hi, size=n)
        phi = rng.uniform(0.0, 2.0 * math.pi, size=n)
        tan_th = np.tan(theta * 1e-3)
        px = pz * tan_th * np.cos(phi)
        py = pz * tan_th * np.sin(phi)
        p0 = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
        charge = np.where(rng.random(n) < 0.6, -1, 1).astype(np.int8)

        return {
            "run": np.full(n, 20170 if not is_mc else 290001, dtype=np.int32),
            "event_id": np.arange(1, n + 1, dtype=np.uint64),
            "period_id": np.full(n, period_id, dtype=np.uint8),
            "region_s227": np.full(n, region, dtype=np.uint8),
            "flags_s227": np.full(n, flags_val, dtype=np.uint32),
            "flags_ext": np.zeros(n, dtype=np.uint32),
            "dist_coll": np.zeros(n, dtype=np.int16),
            "weight": np.full(n, weight_val, dtype=np.float64),
            "weight_raw": np.full(n, 1.0, dtype=np.float64),
            "q0_raw": rng.uniform(0.0, 15.0, size=n),
            "q1_raw": rng.uniform(0.0, 15.0, size=n),
            "q0_red": np.full(n, -1.0, dtype=np.float64),
            "q1_red": np.full(n, -1.0, dtype=np.float64),
            "dt0": np.clip(rng.normal(0.0, 0.3, size=n), -1.0, 1.0),
            "dt1": np.clip(rng.normal(0.0, 0.3, size=n), -1.0, 1.0),
            "dt0_nops23": np.clip(rng.normal(0.0, 0.3, size=n), -1.0, 1.0),
            "dt1_nops23": np.clip(rng.normal(0.0, 0.3, size=n), -1.0, 1.0),
            "raw_delay_max": np.full(n, 0.1, dtype=np.float64),
            "gm0_q_raw": np.where(rng.random(n) < 0.25, 80.0, 0.0),
            "gm1_q_raw": np.zeros(n, dtype=np.float64),
            "gm0_dt_raw": np.full(n, 12.5, dtype=np.float64),
            "gm1_dt_raw": np.full(n, 12.5, dtype=np.float64),
            "v10_q_raw": np.zeros(n, dtype=np.float64),
            "v11_q_raw": np.zeros(n, dtype=np.float64),
            "v20_q": np.full(n, 120.0, dtype=np.float64),
            "v21_q": np.full(n, 120.0, dtype=np.float64),
            "tim_q_match": np.full(n, 120.0, dtype=np.float64),
            "ps0_q": np.full(n, 12.0, dtype=np.float64),
            "ps1_q": np.full(n, 12.0, dtype=np.float64),
            "ps0_q_maxraw": np.full(n, 12.0, dtype=np.float64),
            "ps1_q_maxraw": np.full(n, 12.0, dtype=np.float64),
            "calo_q_sum": rng.uniform(5.0, 50.0, size=n),
            "n_clusters0": rng.integers(0, 15, size=n, dtype=np.int16),
            "dt_tof_ps_v2": rng.normal(0.0, 0.6, size=n),
            "p0_gev": p0,
            "pz0_gev": pz,
            "px0_gev": px,
            "py0_gev": py,
            "charge": charge,
            "n_layers": np.full(n, 9, dtype=np.uint8),
            "ndof": np.full(n, 12.0, dtype=np.float64),
            "chi2_ndf": rng.uniform(0.5, 4.0, size=n),
            "theta_mrad": theta,
            "r_max": r_max,
            "r_ift": r_ift,
            "x_ift": x_ift,
            "y_ift": y_ift,
            "r_vn": r_vn,
            "x_vn": x_vn,
            "y_vn": y_vn,
            "x_v1": x_v1,
            "y_v1": y_v1,
        }

    base_d_flags = FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME
    n_d = n_per_stream
    data_v = _base_stream(
        n_d, is_mc=False, region=REG_CR_ULTRALOWPZ,
        flags_val=base_d_flags,
        weight_val=1.0, pz_lo=12.0, pz_hi=39.0, period_id=PERIOD_2024_PRE,
    )
    # Mix 2022 and 2024 periods for 4-channel Ben split test
    data_v["period_id"][::2] = PERIOD_2022

    n_p = n_d // 2
    data_v["flags_s227"][:n_p] = base_d_flags | FLAG_IS_W1_PROMPT2H
    data_v["pz0_gev"][:n_p] = rng.uniform(25.0, 260.0, size=n_p)
    data_v["region_s227"][:n_p] = REG_VR_OUTER_ATLAS
    data_v["q0_raw"][:n_p] = rng.uniform(55.0, 140.0, size=n_p)
    data_v["q1_raw"][:n_p] = rng.uniform(55.0, 140.0, size=n_p)
    data_v["dt0"][:n_p] = np.clip(rng.normal(0.0, 0.25, size=n_p), -1.0, 1.0)
    data_v["dt1"][:n_p] = np.clip(rng.normal(0.0, 0.25, size=n_p), -1.0, 1.0)
    data_v["dt0_nops23"][:n_p] = data_v["dt0"][:n_p]
    data_v["dt1_nops23"][:n_p] = data_v["dt1"][:n_p]

    # 40 clean W2 Neg-Mirror early events (disjoint from W1!)
    data_v["dt0"][:40] = -7.0
    data_v["dt1"][:20] = -7.0  # 20 2-hit early
    data_v["dt1"][20:40] = 0.1  # 20 1-layer early (for B1!)
    data_v["dt0_nops23"][:40] = data_v["dt0"][:40]
    data_v["dt1_nops23"][:40] = data_v["dt1"][:40]
    data_v["flags_s227"][:40] = base_d_flags | FLAG_IS_W2_NEGMIRROR

    # 40 clean W4 1-hit prompt tag-and-probe events in VR-Outer (explicitly FLAG_IS_W4_1HIT_PROMPT, NO stale W1!)
    data_v["r_max"][50:90] = 175.0
    data_v["x_vn"][50:90] = 10.0
    data_v["y_vn"][50:90] = -21.0
    data_v["r_vn"][50:90] = math.hypot(10.0, -21.0)
    data_v["q0_raw"][50:70] = 85.0
    data_v["q1_raw"][50:70] = 5.0
    data_v["q0_raw"][70:90] = 5.0
    data_v["q1_raw"][70:90] = 85.0
    data_v["flags_s227"][50:90] = base_d_flags | FLAG_IS_W4_1HIT_PROMPT

    # Mutually exclusive non-colliding events at tail
    nc_flags = FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME
    data_v["dist_coll"][-300:-200] = 10
    data_v["region_s227"][-300:-200] = REG_NONCOLL_EMP
    data_v["flags_s227"][-300:-200] = nc_flags | FLAG_IS_EMPTY_BCID
    data_v["dist_coll"][-200:-100] = 1
    data_v["region_s227"][-200:-100] = REG_NONCOLL_B1
    data_v["flags_s227"][-200:-100] = nc_flags | FLAG_IS_UNP_B1
    data_v["dist_coll"][-100:] = -1
    data_v["region_s227"][-100:] = REG_NONCOLL_UNP
    data_v["flags_s227"][-100:] = nc_flags | FLAG_IS_UNP_B2

    # GENIE V7 & Downstream 100 ab^-1 MC (with FLAG_HAS_RED set on V7/down100!)
    g_v7 = _base_stream(n_per_stream, is_mc=True, region=1, flags_val=FLAG_IS_MC | FLAG_HAS_RED, weight_val=0.35, pz_lo=25.0, pz_hi=1400.0)
    g_v7["period_id"][::2] = PERIOD_2022
    g_v7["q0_red"] = g_v7["q0_raw"] * 0.95
    g_v7["q1_red"] = g_v7["q1_raw"] * 0.95
    g_v7["truth_nu_pdg"] = rng.choice(np.array([14, 14, 14, 14, 12, 16], dtype=np.int32), size=n_per_stream)
    g_v7["truth_is_cc"] = (rng.random(n_per_stream) < 0.85).astype(np.uint8)
    g_v7["truth_is_fid"] = (rng.random(n_per_stream) < 0.78).astype(np.uint8)
    g_v7["truth_vz_mm"] = np.where(g_v7["truth_is_fid"] == 1, rng.uniform(-2950.0, -2050.0, size=n_per_stream), rng.uniform(-3050.0, -1800.0, size=n_per_stream))
    g_v7["truth_mu_p_gev"] = g_v7["pz0_gev"] * rng.uniform(0.95, 1.05, size=n_per_stream)

    g_dn = _base_stream(n_per_stream // 2, is_mc=True, region=1, flags_val=FLAG_IS_MC | FLAG_HAS_RED, weight_val=0.04, pz_lo=25.0, pz_hi=400.0)
    g_dn["q0_red"] = g_dn["q0_raw"] * 0.95
    g_dn["q1_red"] = g_dn["q1_raw"] * 0.95
    g_dn["truth_nu_pdg"] = rng.choice(np.array([14, 14, 14, 12], dtype=np.int32), size=n_per_stream // 2)
    g_dn["truth_is_cc"] = (rng.random(n_per_stream // 2) < 0.90).astype(np.uint8)
    g_dn["truth_is_fid"] = np.zeros(n_per_stream // 2, dtype=np.uint8)
    g_dn["truth_vz_mm"] = rng.uniform(-1750.0, 500.0, size=n_per_stream // 2)
    g_dn["truth_mu_p_gev"] = g_dn["pz0_gev"]

    # Independent muon MC streams (NOT duplicating the same dict 3x!)
    def _make_mu_stream(n_m: int, w_m: float, run_id: int) -> dict[str, np.ndarray]:
        s = _base_stream(n_m, is_mc=True, region=1, flags_val=FLAG_IS_MC, weight_val=w_m, pz_lo=25.0, pz_hi=400.0)
        s["run"] = np.full(n_m, run_id, dtype=np.int32)
        s["truth_px_gev"] = s["px0_gev"]
        s["truth_py_gev"] = s["py0_gev"]
        s["truth_pz_gev"] = s["pz0_gev"]
        s["truth_vx_mm"] = s["x_vn"]
        s["truth_vy_mm"] = s["y_vn"]
        s["truth_vz_mm"] = np.full(n_m, -3200.0, dtype=np.float64)
        s["truth_pdg"] = np.where(s["charge"] < 0, 13, -13).astype(np.int32)
        s["stratum_id"] = np.ones(n_m, dtype=np.uint8)
        s["w_gen"] = np.ones(n_m, dtype=np.float64)
        s["q_proposal"] = np.ones(n_m, dtype=np.float64)
        return s

    fluka_s = _make_mu_stream(n_per_stream // 3, 0.004, 210007)
    gun_s = _make_mu_stream(n_per_stream // 3, 0.003, 100123)
    pilot_s = _make_mu_stream(n_per_stream // 2, 0.002, 290001)

    mc_nh = _base_stream(n_per_stream // 2, is_mc=True, region=1, flags_val=FLAG_IS_MC, weight_val=0.0005, pz_lo=25.0, pz_hi=250.0)
    mc_nh["run"] = np.where(np.arange(n_per_stream // 2) % 2 == 0, 100090, 100096).astype(np.int32)
    mc_nh["truth_e_gev"] = mc_nh["p0_gev"] * 1.15

    # Blinding-clean W3 VetoGm Data stream (exercises calibrated `vetogm_calib` dict lookup in MFMC!)
    n_vg = max(80, n_per_stream // 10)
    data_vg = _base_stream(
        n_vg, is_mc=False, region=REG_VR_OUTER_ATLAS,
        flags_val=base_d_flags | FLAG_VETOGM_ACTIVE | FLAG_IS_W3_VETOGM_PROMPT,
        weight_val=1.0, pz_lo=110.0, pz_hi=280.0, period_id=PERIOD_2025_P14,
    )
    data_vg["run"] = np.full(n_vg, 20170, dtype=np.int32)
    data_vg["event_id"] = np.arange(5_000_000, 5_000_000 + n_vg, dtype=np.uint64)
    data_vg["q0_raw"] = np.full(n_vg, 2.0, dtype=np.float64)
    data_vg["q1_raw"] = np.full(n_vg, 2.0, dtype=np.float64)
    data_vg["r_vn"] = rng.uniform(145.0, 220.0, size=n_vg)
    data_vg["x_vn"] = data_vg["r_vn"] * np.cos(rng.uniform(0.0, 2.0 * math.pi, size=n_vg))
    data_vg["y_vn"] = data_vg["r_vn"] * np.sin(rng.uniform(0.0, 2.0 * math.pi, size=n_vg))
    data_vg["r_max"] = rng.uniform(135.0, 180.0, size=n_vg)
    data_vg["gm0_q_raw"] = np.full(n_vg, 85.0, dtype=np.float64)
    data_vg["gm1_q_raw"] = np.zeros(n_vg, dtype=np.float64)
    data_vg["gm0_dt_raw"] = rng.normal(12.5, 0.4, size=n_vg)  # calibrated t0 = 12.5 -> |dt_cal| < 2.0 ns!
    data_vg["gm1_dt_raw"] = np.full(n_vg, np.nan, dtype=np.float64)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "n_leaked_l1": 0,
        "n_leaked_l2": 0,
        "n_leaked_l3": 0,
        "n_leaked_l4": 0,
        "n_leaked_l5": 0,
    }
    soa: dict[str, Any] = {
        "manifest": manifest,
        "meta": {},
        "data_vault": data_v,
        "data_vetogm": data_vg,
        "data_wide": None,
        "fluka_v6": fluka_s,
        "mc_muon_eos": gun_s,
        "mc_pilot": pilot_s,
        "mc_nh_eos": mc_nh,
        "genie_v7": g_v7,
        "genie_down100": g_dn,
    }
    # Canonical WP1 Contract-2 schema (`runs` str keys + nullable, `combined` tau, nested `fluka_2025_over_2023_ratio`)
    calib = {
        "schema_version": SCHEMA_VERSION,
        "vetonu_4edge_tomo": {"or": {"x_L": -140.0, "x_R": 160.0, "y_B": -196.0, "y_T": 154.0}},
        "vetogm_calib": {
            "runs": {
                "20170": {"gm0_t0_ns": 12.5, "gm0_sigma_ns": 0.6, "gm0_valid": True, "gm1_t0_ns": None, "gm1_valid": False, "valid": True},
                "20172": {"gm0_t0_ns": None, "gm0_valid": False, "gm1_t0_ns": None, "gm1_valid": False, "valid": False},
            }
        },
        "flux_5d_by_era": {
            "total_muon_flux_norm": 1.02,  # Dimensionless Data/FLUKA_V6 ratio (#982/#985), NOT muon count!
            "fluka_2025_over_2023_ratio": {
                "total_ratio": 1.04,
                "mu-": {"radial_shape_ratio": {"r_100_160": {"ratio_2025_over_2023": 1.03}}},
                "mu+": {"radial_shape_ratio": {"r_100_160": {"ratio_2025_over_2023": 1.05}}},
            },
        },
        "empty_bcid_exposure": {"combined": {"tau_empty": 1.85, "tau_unp_b1": 0.20, "tau_unp_b2": 0.20}},
    }
    return soa, calib


# ---------------------------------------------------------------------------
# 2. The 10 Mandatory Unit / Blinding / Parity / Math-Contract Tests (R2)
# ---------------------------------------------------------------------------

def test_01_blinding_injection_12_cases() -> dict[str, Any]:
    """Test 1: 21 poisoned cases (exact layer check incl. C12a/C12b, forged MC & cosmic!), 6 negative controls, Vault-L3, L5 & zero-redq locks."""
    res = run_12_case_blinding_self_test()
    assert res["all_passed"], f"Blinding injection self-test failed: {res}"

    dirty_caught = False
    try:
        Stage227AtlasBlindingGuard.assert_manifest_clean({"schema_version": 22701, "blinding_guard_version": "bad", "n_leaked_l1": 0})
    except RuntimeError:
        dirty_caught = True
    assert dirty_caught, "Manifest L5 failed to abort on bad blinding_guard_version!"

    redq_caught = False
    try:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(charge_mode="q_red_prd", allow_prd_legacy=False)
    except RuntimeError:
        redq_caught = True
    assert redq_caught, "Zero-reduced_charge lock failed to abort on unapproved q_red_prd!"

    # R12 regression: |dist_coll| >= 3564 missing-filling-scheme sentinel (e.g. -3564) excluded from optimizer_safe, NOT L4 leak!
    sentinel_row = {
        "run": np.array([19116], dtype=np.int32),
        "period_id": np.array([PERIOD_2025_P13], dtype=np.int32),
        "region_s227": np.array([0], dtype=np.int32),
        "dist_coll": np.array([-3564], dtype=np.int32),
        "flags_s227": np.array([FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME], dtype=np.uint32),
        "pz0_gev": np.array([150.0]),
        "r_max": np.array([60.0]),
        "r_ift": np.array([60.0]),
        "r_vn": np.array([70.0]),
        "theta_mrad": np.array([10.0]),
        "q0_raw": np.array([0.0]),
        "q1_raw": np.array([0.0]),
        "dt0": np.array([0.0]),
        "dt1": np.array([0.0]),
    }
    g_sent = Stage227AtlasBlindingGuard.evaluate(sentinel_row, abort_on_leak=True)
    assert g_sent["n_invalid_bcid_sentinel"] == 1, f"Missing-BCID sentinel not counted: {g_sent}"
    assert bool(g_sent["mask_optimizer_safe"][0]) is False, f"Missing-BCID sentinel leaked into optimizer_safe!"
    assert bool(g_sent["mask_l4"][0]) is False and g_sent["blinding_leaked_data"] == 0, f"Missing-BCID sentinel flagged as L4 leak!"

    return {
        "passed": True,
        "poisoned_caught": res["poisoned_caught"],
        "poisoned_total": res["poisoned_total"],
        "neg_passed": res["neg_passed"],
        "neg_total": res["neg_total"],
        "vault_flagged_mask_ok": res["vault_flagged_mask_ok"],
        "invalid_bcid_sentinel_ok": True,
        "blinding_leaked_data": 0,
    }


def test_02_continuous_cut_relaxation_zero_hardcoded() -> dict[str, Any]:
    """Test 2: Continuous cut-relaxation sweep across ALL axes & classes (0 hardcoded clipping!)."""
    soa, calib = make_synthetic_soa(seed=202, n_per_stream=2500)
    mfmc = MFMCGeomMuonEngine(soa, calib, device="cpu", m2_default=15_000)
    eng = UnifiedBkgEngine(soa, calib, mfmc_engine=mfmc, device="cpu")

    # Sweep r_vn past 120, r_max past 125, theta past 45, pz0 below 100 across multiple classes
    rvn_vals = (90.0, 120.0, 165.0, 220.0, 280.0)
    y_nf_rvn = []
    y_ot_rvn = []
    y_nh_rvn = []
    for rvn in rvn_vals:
        r = CutRule(rule_id=f"rvn_{int(rvn)}", coord_mode="circle", r_max_mm=210.0, r_ift_mm=180.0, r_vn_mm=rvn, theta_mrad=130.0, pz_min_gev=25.0)
        res_nf, res_ot = eng.evaluate_b_nu_nf_and_ot(r)
        res_nh = eng.evaluate_b_nh(r)
        y_nf_rvn.append(res_nf.total_yield)
        y_ot_rvn.append(res_ot.total_yield)
        y_nh_rvn.append(res_nh.total_yield)

    assert y_nf_rvn[-1] > y_nf_rvn[1], f"r_vn clipped at 120 on B_nu_nf! {y_nf_rvn}"
    assert y_ot_rvn[-1] > y_ot_rvn[1], f"r_vn clipped at 120 on B_nu_ot! {y_ot_rvn}"
    assert all(y_nf_rvn[i + 1] >= y_nf_rvn[i] - 1e-12 for i in range(len(y_nf_rvn) - 1))
    assert all(y_nh_rvn[i + 1] >= y_nh_rvn[i] - 1e-12 for i in range(len(y_nh_rvn) - 1))
    assert y_nh_rvn[-1] >= y_nh_rvn[0] >= 0.0

    # Sweep r_max past 125 & pz0 below 100
    r_tight = CutRule(rule_id="tight", r_max_mm=95.0, r_ift_mm=95.0, r_vn_mm=120.0, theta_mrad=25.0, pz_min_gev=100.0)
    r_wide = CutRule(rule_id="wide", r_max_mm=195.0, r_ift_mm=170.0, r_vn_mm=240.0, theta_mrad=110.0, pz_min_gev=35.0)
    nf_t, ot_t = eng.evaluate_b_nu_nf_and_ot(r_tight)
    nf_w, ot_w = eng.evaluate_b_nu_nf_and_ot(r_wide)
    assert nf_w.total_yield > nf_t.total_yield and ot_w.total_yield > ot_t.total_yield

    r_box = CutRule(
        rule_id="box_4st_gm", coord_mode="box_aligned", d_in_vn_mm=-20.0, d_in_box_mm=-10.0,
        r_max_mm=150.0, theta_mrad=75.0, pz_min_gev=55.0, use_vetogm_veto=True, tracking_mode="hybrid_43st",
    )
    u_res = eng.evaluate_all(r_box, verify_frozen=False)
    assert set(u_res.components.keys()) == set(ALL_9_BKG_NAMES)
    assert math.isfinite(u_res.b_tot_all) and u_res.b_tot_all >= 0.0
    eng.close()

    # WP3-R15 (a): REG_NONCOLL_B1 without FLAG_IS_UNP_B1 is InboundB1 (diagnostic only; NOT UnpB1 and NOT Cosmic!)
    nc_inb1_flags = FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME
    dv_inb1 = {
        "run": np.array([20170, 20170], dtype=np.int32),
        "event_id": np.array([101, 102], dtype=np.uint64),
        "period_id": np.array([PERIOD_2024_PRE, PERIOD_2024_PRE], dtype=np.uint8),
        "region_s227": np.array([REG_NONCOLL_B1, REG_NONCOLL_B1], dtype=np.uint8),
        "flags_s227": np.array([nc_inb1_flags, nc_inb1_flags], dtype=np.uint32),
        "dist_coll": np.array([1, 10], dtype=np.int16),
        "weight": np.array([1.0, 1.0], dtype=np.float64),
        "q0_raw": np.array([5.0, 5.0], dtype=np.float64),
        "q1_raw": np.array([5.0, 5.0], dtype=np.float64),
        "dt0": np.array([0.0, 0.0], dtype=np.float64),
        "dt1": np.array([0.0, 0.0], dtype=np.float64),
        "dt0_nops23": np.array([0.0, 0.0], dtype=np.float64),
        "dt1_nops23": np.array([0.0, 0.0], dtype=np.float64),
        "v20_q": np.array([120.0, 120.0], dtype=np.float64),
        "v21_q": np.array([120.0, 120.0], dtype=np.float64),
        "tim_q_match": np.array([120.0, 120.0], dtype=np.float64),
        "ps0_q": np.array([12.0, 12.0], dtype=np.float64),
        "ps1_q": np.array([12.0, 12.0], dtype=np.float64),
        "ps0_q_maxraw": np.array([12.0, 12.0], dtype=np.float64),
        "ps1_q_maxraw": np.array([12.0, 12.0], dtype=np.float64),
        "p0_gev": np.array([150.0, 150.0], dtype=np.float64),
        "pz0_gev": np.array([150.0, 150.0], dtype=np.float64),
        "charge": np.array([-1, -1], dtype=np.int8),
        "n_layers": np.array([9, 9], dtype=np.uint8),
        "ndof": np.array([12.0, 12.0], dtype=np.float64),
        "chi2_ndf": np.array([1.5, 1.5], dtype=np.float64),
        "theta_mrad": np.array([10.0, 10.0], dtype=np.float64),
        "r_max": np.array([50.0, 50.0], dtype=np.float64),
        "r_ift": np.array([50.0, 50.0], dtype=np.float64),
        "r_vn": np.array([50.0, 50.0], dtype=np.float64),
        "x_vn": np.array([30.0, 30.0], dtype=np.float64),
        "y_vn": np.array([40.0, 40.0], dtype=np.float64),
        "x_v1": np.array([30.0, 30.0], dtype=np.float64),
        "y_v1": np.array([40.0, 40.0], dtype=np.float64),
        "x_ift": np.array([30.0, 30.0], dtype=np.float64),
        "y_ift": np.array([40.0, 40.0], dtype=np.float64),
    }
    cal_inb1 = {
        "empty_bcid_exposure": {
            "combined": {
                "tau_empty": 1.85,
                "tau_unp_b1": 1.0e-4,
                "tau_unp_b2": 1.0e-4,
                "tau_unpaired_tot": 2.0e-4,
                "tau_beam1": 0.02357,
            }
        }
    }
    eng_inb1 = UnifiedBkgEngine({"data_vault": dv_inb1}, cal_inb1, device="cpu", enforce_blinding=True)
    c_cos_inb1, c_bg_inb1 = eng_inb1.evaluate_b_cosmic_and_beamgas(make_prd_wp0_rule(charge_mode="q_raw"))
    assert c_bg_inb1.total_yield == 0.0 and c_bg_inb1.cr_counts["n_unp_b1"] == 0.0, f"InboundB1 leaked into B_beamgas: {c_bg_inb1.cr_counts}"
    assert c_cos_inb1.total_yield == 0.0 and c_cos_inb1.cr_counts["n_empty_raw"] == 0.0, f"InboundB1 leaked into B_cosmic: {c_cos_inb1.cr_counts}"
    assert c_bg_inb1.cr_counts["n_inbound_b1_raw"] == 2.0 and c_bg_inb1.cr_counts["n_inbound_b1_weighted"] == 2.0
    eng_inb1.close()

    # WP3-R15 (b): hybrid_43st n_clusters0=50 passes when in_station0==255 (unavailable) and fails when in_station0==1
    ev_h43 = {
        "pz0_gev": np.array([150.0, 150.0, 150.0], dtype=np.float64),
        "r_max": np.array([50.0, 50.0, 50.0], dtype=np.float64),
        "r_ift": np.array([50.0, 50.0, 50.0], dtype=np.float64),
        "r_vn": np.array([50.0, 50.0, 50.0], dtype=np.float64),
        "theta_mrad": np.array([10.0, 10.0, 10.0], dtype=np.float64),
        "q0_raw": np.array([5.0, 5.0, 5.0], dtype=np.float64),
        "q1_raw": np.array([5.0, 5.0, 5.0], dtype=np.float64),
        "n_clusters0": np.array([50, 50, 20], dtype=np.int16),
        "in_station0": np.array([255, 1, 1], dtype=np.uint8),
    }
    r_h43 = CutRule(rule_id="h43_chk", tracking_mode="hybrid_43st", require_down_scint=False)
    m_h43 = eval_cut_rule_mask(ev_h43, r_h43, calib)
    assert list(m_h43) == [True, False, True], f"hybrid_43st in_station0==255 guard failed: {m_h43}"

    # WP3-R15 (e): Cached vs uncached (`chunk_size=1` monkeypatch) exact bit-parity (`max_diff == 0.0`)
    soa_p, calib_p = make_synthetic_soa(seed=203, n_per_stream=400)
    eng_c = UnifiedBkgEngine(soa_p, calib_p, device="cpu")
    eng_u = UnifiedBkgEngine(soa_p, calib_p, device="cpu")
    eng_u._iter_data_pool_chunks = lambda chunk_size=1: UnifiedBkgEngine._iter_data_pool_chunks(eng_u, chunk_size=1)  # type: ignore[method-assign]
    r_p1 = CutRule(rule_id="p1", r_max_mm=150.0, r_ift_mm=150.0, r_vn_mm=180.0, theta_mrad=70.0, pz_min_gev=50.0)
    r_p2 = CutRule(rule_id="p2", r_max_mm=130.0, r_ift_mm=130.0, r_vn_mm=150.0, theta_mrad=50.0, pz_min_gev=50.0)
    # Warm caches on r_p1, then compare cache-hit r_p2 vs live uncached chunk_size=1
    eng_c.evaluate_b_ineff(r_p1)
    eng_c.evaluate_b_cosmic_and_beamgas(r_p1)
    eng_c.evaluate_b_fake_sec(r_p1, n_cand_sr=500.0)
    assert len(eng_c._ineff_tp_cache) >= 1 and len(eng_c._ineff_corr_cache) >= 1
    assert eng_c._nc_subpool is not None and eng_c._fake_cr_subpool is not None

    ci_c = eng_c.evaluate_b_ineff(r_p2)
    ci_u = eng_u.evaluate_b_ineff(r_p2)
    cc_c, cb_c = eng_c.evaluate_b_cosmic_and_beamgas(r_p2)
    cc_u, cb_u = eng_u.evaluate_b_cosmic_and_beamgas(r_p2)
    cf_c = eng_c.evaluate_b_fake_sec(r_p2, n_cand_sr=500.0)
    cf_u = eng_u.evaluate_b_fake_sec(r_p2, n_cand_sr=500.0)
    assert len(eng_u._ineff_tp_cache) == 0 and eng_u._nc_subpool is None and eng_u._fake_cr_subpool is None
    cache_max_diff = 0.0
    for ca, cb in ((ci_c, ci_u), (cc_c, cc_u), (cb_c, cb_u), (cf_c, cf_u)):
        cache_max_diff = max(
            cache_max_diff,
            abs(float(ca.total_yield) - float(cb.total_yield)),
            abs(float(ca.ul90) - float(cb.ul90)),
            abs(float(ca.ul95) - float(cb.ul95)),
            float(np.max(np.abs(ca.yield_30 - cb.yield_30))),
            float(np.max(np.abs(ca.var_stat_30 - cb.var_stat_30))),
        )
    assert cache_max_diff == 0.0, f"Subpool cache vs chunk_size=1 parity mismatch: {cache_max_diff:.3e}"
    eng_c.close()
    eng_u.close()

    return {
        "passed": True,
        "rvn_sweep_nu_nf": y_nf_rvn,
        "rvn_sweep_nu_ot": y_ot_rvn,
        "box_4st_b_tot_all": u_res.b_tot_all,
        "cache_vs_chunk1_max_diff": cache_max_diff,
    }


def test_03_mfmc_zero_bias_known_truth() -> dict[str, Any]:
    """Test 3: 2-fold cross-fitted MFMC zero-bias proof + non-tautological proposal Jacobian & MIS integral check."""
    rng = np.random.default_rng(303)
    mu_true = 2.75
    surrogate_bias = 1.40
    n_rep = 200
    m1 = 400
    m2 = 40_000

    est_mfmc = np.empty(n_rep, dtype=np.float64)
    est_hf = np.empty(n_rep, dtype=np.float64)
    rhos = np.empty(n_rep, dtype=np.float64)

    for rep in range(n_rep):
        z_shared = rng.normal(0.0, 1.0, size=m1)
        y1 = mu_true + 1.5 * z_shared + rng.normal(0.0, 0.25, size=m1)
        y2 = (mu_true + surrogate_bias) + 1.5 * z_shared + rng.normal(0.0, 0.15, size=m1)
        y2_hi = (mu_true + surrogate_bias) + 1.5 * rng.normal(0.0, 1.0, size=m2) + rng.normal(0.0, 0.15, size=m2)
        res = crossfit_mfmc_estimate(y1, y2, float(np.mean(y2_hi)), float(np.var(y2_hi, ddof=1) / m2))
        est_mfmc[rep] = res["mu_mfmc"]
        est_hf[rep] = res["mu_hf"]
        rhos[rep] = res["rho12_cv"]

    mean_mfmc = float(np.mean(est_mfmc))
    se_mfmc = float(np.std(est_mfmc, ddof=1) / math.sqrt(n_rep))
    var_mfmc = float(np.var(est_mfmc, ddof=1))
    var_hf = float(np.var(est_hf, ddof=1))
    bias_z = abs(mean_mfmc - mu_true) / max(se_mfmc, 1e-12)
    vrf = var_hf / max(var_mfmc, 1e-15)

    assert bias_z < 3.0, f"MFMC biased! mean={mean_mfmc:.5f} vs true={mu_true}, z={bias_z:.2f}"
    assert vrf > 10.0, f"Expected >10x variance reduction, got {vrf:.2f}x"

    # Non-tautological Monte Carlo Jacobian + 2-stratum Veach-MIS integral check:
    # Draw from A1 & A2, reweight to a DISTINCT analytical target density (with known integral = 1.0 over A1 U A2)!
    n1, n2 = 20_000, 20_000
    s1, s2 = DEFAULT_TI12MC04_STRATA[1], DEFAULT_TI12MC04_STRATA[2]

    def _draw_stratum(sp: Any, nk: int) -> tuple[np.ndarray, ...]:
        r = np.sqrt(sp.r_min_mm ** 2 + rng.random(nk) * (sp.r_max_mm ** 2 - sp.r_min_mm ** 2))
        ph = 2.0 * math.pi * rng.random(nk)
        x = sp.x_center_mm + r * np.cos(ph)
        y = sp.y_center_mm + r * np.sin(ph)
        e = sp.e_min_gev * np.exp(rng.random(nk) * math.log(sp.e_max_gev / sp.e_min_gev))
        th = np.abs(rng.normal(0.0, sp.sigma_theta_rad, size=nk))
        pd = 2.0 * math.pi * rng.random(nk)
        return x, y, e, np.tan(th) * np.cos(pd), np.tan(th) * np.sin(pd)

    d1 = _draw_stratum(s1, n1)
    d2 = _draw_stratum(s2, n2)
    x, y, e, tx, ty = [np.concatenate([a, b]) for a, b in zip(d1, d2)]

    # Non-tautological Monte Carlo slope-Jacobian + 2-stratum Veach-MIS integral check:
    # Target density is defined DIRECTLY in slope coordinates (x, y, tx, ty, E) with NO cos^3/sin factor!
    # Therefore `phi_slope / q_mix` genuinely tests the `cos^3(theta)/sin(theta)` Jacobian inside `eval_stratum_proposal_pdf`!
    r_c = np.hypot(x - s1.x_center_mm, y - s1.y_center_mm)
    in_s1 = (r_c >= s1.r_min_mm) & (r_c <= s1.r_max_mm) & (e >= s1.e_min_gev) & (e <= s1.e_max_gev)
    area_s1 = math.pi * (s1.r_max_mm ** 2 - s1.r_min_mm ** 2)
    ln_e_s1 = math.log(s1.e_max_gev / s1.e_min_gev)
    sig_slope = 0.035
    phi_tgt = np.where(
        in_s1,
        (1.0 / area_s1)
        * (1.0 / (e * ln_e_s1))
        * (1.0 / (2.0 * math.pi * sig_slope * sig_slope))
        * np.exp(-0.5 * (tx * tx + ty * ty) / (sig_slope * sig_slope)),
        0.0,
    )
    q1 = 2.0 * eval_stratum_proposal_pdf(x, y, e, tx, ty, s1, in_slope_coords=True)
    q2 = 2.0 * eval_stratum_proposal_pdf(x, y, e, tx, ty, s2, in_slope_coords=True)
    w_mis, mis_stats = compute_veach_mis_weights(phi_tgt, [q1, q2], [n1, n2])
    mc_integral = float(np.mean(w_mis))
    assert abs(mc_integral - 1.0) < 0.03, f"Non-tautological slope-Jacobian MIS integral failed: {mc_integral:.5f} != 1.0"

    return {
        "passed": True,
        "mean_mfmc": mean_mfmc,
        "bias_sigma": bias_z,
        "var_reduction_factor": vrf,
        "mean_rho12_cv": float(np.mean(rhos)),
        "mis_integral_est": mc_integral,
        "mis_kish_neff_over_n": mis_stats["kish_neff_over_n"],
    }


def test_04_leff_vs_exact_poisson_gamma() -> dict[str, Any]:
    """Test 4: L_Eff vs exact Poisson-Gamma (< 1e-13), mu>0/sigma2=0 Poisson limit, & k=0 Garwood UL90 >= 2.3025."""
    max_err = 0.0
    for w_val in (1.0, 20.0, 200.0):
        for n_mc in (1.0, 5.0, 25.0):
            mu = n_mc * w_val
            sigma2 = n_mc * (w_val ** 2)
            alpha = (mu * mu) / sigma2 + 1.0
            beta = mu / sigma2
            ks = np.arange(0, 41, dtype=np.float64)
            ll_got = log_leff(ks, mu, sigma2)
            ll_ref = (
                gammaln(ks + alpha) - gammaln(ks + 1.0) - gammaln(alpha)
                + alpha * math.log(beta / (1.0 + beta))
                + ks * math.log(1.0 / (1.0 + beta))
            )
            max_err = max(max_err, float(np.max(np.abs(ll_got - ll_ref))))

    assert max_err < 1e-13, f"L_Eff vs exact Poisson-Gamma error {max_err:.3e} >= 1e-13"

    # Zero-MC-variance Poisson limit (`mu > 0, sigma2 == 0`) must NOT discard `mu`!
    ll_p = float(log_leff(5.0, 3.5, 0.0))
    ll_p_ref = 5.0 * math.log(3.5) - 3.5 - float(gammaln(6.0))
    assert abs(ll_p - ll_p_ref) < 1e-14, f"Zero-variance Poisson limit broken: {ll_p} vs {ll_p_ref}"

    # Empty-bin guard (`mu = 0, sigma2 = 0`)
    for wf in (0.5, 1.0, 25.0, 200.0):
        ll0 = float(log_leff(0.0, 0.0, 0.0, w_eff_floor=wf))
        assert abs(ll0 - (-math.log1p(wf))) < 1e-14
        lls = log_leff(np.arange(0, 10, dtype=np.float64), 0.0, 0.0, w_eff_floor=wf)
        assert np.all(np.isfinite(lls)) and np.all(np.diff(lls) < 0.0)

    # Exact Garwood coverage at k=0 (must give >= 2.3025 at w->0 and >= 460.5 at w=200!)
    _, ul0_unw = leff_profile_ul(0.0, 1.0, 0.0, cl=0.90)
    _, ul0_w200 = leff_profile_ul(0.0, 0.0, 0.0, cl=0.90, w_eff_floor=200.0)
    assert abs(ul0_unw - 2.302585092994046) < 1e-6, f"k=0 unw UL90={ul0_unw} != Garwood 2.3026!"
    assert ul0_w200 >= 460.5, f"k=0 w=200 UL90={ul0_w200} undercovers Garwood 460.5!"

    # Pure-MC Gamma-Poisson UL must NOT treat tiny MC yields as Data k_obs (no 2.303 false inflation!)
    mc_ul90_geom = mc_gamma_poisson_ul(0.034, (0.034 ** 2) / 20.0, cl=0.90)
    mc_ul90_nh = mc_gamma_poisson_ul(0.00237, (0.00237 ** 2) / 5.0, cl=0.90)
    assert 0.034 < mc_ul90_geom < 0.10, f"Pure-MC UL90 inflated! got {mc_ul90_geom}"
    assert 0.00237 < mc_ul90_nh < 0.01, f"Pure-MC NH UL90 inflated! got {mc_ul90_nh}"
    # NaN propagation, tiny-mu non-blowup, & C^infty smooth continuity (ZERO jump at 0.25*sqrt(s2)!)
    assert math.isnan(mc_gamma_poisson_ul(float("nan"), 1.0, cl=0.90)), "NaN mu must return NaN!"
    assert math.isnan(mc_gamma_poisson_ul(1.0, float("nan"), cl=0.90)), "NaN sigma2 must return NaN!"
    mc_ul90_tiny = mc_gamma_poisson_ul(1.0e-10, 0.01, cl=0.90)
    assert math.isfinite(mc_ul90_tiny) and 0.1 < mc_ul90_tiny < 0.5, f"Tiny-mu UL90 blew up: {mc_ul90_tiny}"
    u_lo = mc_gamma_poisson_ul(0.0249, 0.01, cl=0.90)
    u_hi = mc_gamma_poisson_ul(0.0251, 0.01, cl=0.90)
    assert abs(u_hi - u_lo) < 0.01, f"mc_gamma_poisson_ul jump discontinuity! {u_lo} -> {u_hi}"
    # R6 regression: monotonic non-decreasing in mu across [0, 0.1]
    mu_grid = (0.0, 0.005, 0.015, 0.02, 0.025, 0.05, 0.10)
    ul_grid = [mc_gamma_poisson_ul(m, 0.01, cl=0.90) for m in mu_grid]
    for i_m in range(len(ul_grid) - 1):
        assert ul_grid[i_m + 1] + 1e-12 >= ul_grid[i_m], f"mc_gamma_poisson_ul non-monotonic! {list(zip(mu_grid, ul_grid))}"

    return {
        "passed": True,
        "max_abs_err_vs_poisson_gamma": max_err,
        "ul0_unw": ul0_unw,
        "ul0_w200": ul0_w200,
        "mc_ul90_geom_0p034": mc_ul90_geom,
        "mc_ul90_nh_0p00237": mc_ul90_nh,
    }


def test_05_fp64_sat_vs_bruteforce_exact() -> dict[str, Any]:
    """Test 5: FP64 6D SAT exact `<`/`>`/`>=` boundary parity (< 1e-12), out-of-grid 0, & full scan_rules NPZ check."""
    rng = np.random.default_rng(505)
    n_ev = 4000
    max_rel_1corner = 0.0
    max_rel_inc_exc = 0.0

    for mode, axes in (("circle", SAT_CIRCLE_AXES), ("box_aligned", SAT_BOX_AXES)):
        sat = SAT6DTable(mode, device="cuda")  # type: ignore[arg-type]
        coords = [rng.uniform(axes[d][0] - 5.0, axes[d][-1] + 5.0, size=n_ev) for d in range(5)]
        # Inject exact grid-edge values to test strict `<` / `>` vs inclusive `>=` boundary semantics!
        for d in range(5):
            coords[d][:50] = axes[d][min(3, len(axes[d]) - 1)]
        b30 = rng.integers(0, N_ANALYSIS_BINS, size=n_ev, dtype=np.int32)
        w = rng.uniform(0.01, 5.0, size=n_ev)
        sat.add_events(coords, b30, w, 0, 1)
        sat.build_prefix_sums()

        i0 = rng.integers(0, len(axes[0]), size=25)
        i1 = rng.integers(0, len(axes[1]), size=25)
        i2 = rng.integers(0, len(axes[2]), size=25)
        i3 = rng.integers(0, len(axes[3]), size=25)
        i4 = rng.integers(0, len(axes[4]), size=25)
        got = sat.query_one_sided_batch(i0, i1, i2, i3, i4)

        for q in range(25):
            idx_q = (int(i0[q]), int(i1[q]), int(i2[q]), int(i3[q]), int(i4[q]))
            m = np.ones(n_ev, dtype=bool)
            for d in range(5):
                op = sat.axis_ops[d]
                thr = axes[d][idx_q[d]]
                if op == "<":
                    m &= (coords[d] < thr)
                elif op == ">":
                    m &= (coords[d] > thr)
                elif op == ">=":
                    m &= (coords[d] >= thr)
                else:
                    m &= (coords[d] <= thr)
            ref_w = np.bincount(b30[m], weights=w[m], minlength=N_ANALYSIS_BINS)
            ref_w2 = np.bincount(b30[m], weights=(w[m] ** 2), minlength=N_ANALYSIS_BINS)
            max_rel_1corner = max(
                max_rel_1corner,
                float(np.max(np.abs(got[q, :, 0] - ref_w) / np.maximum(np.abs(ref_w), 1.0))),
                float(np.max(np.abs(got[q, :, 1] - ref_w2) / np.maximum(np.abs(ref_w2), 1.0))),
            )

        # Out-of-grid empty query must return exact 0.0 (NOT silently clip to bin 0!)
        oob_vals = [
            np.array([axes[d][-1] + 99.0 if sat.reversed_axes[d] else axes[d][0] - 99.0])
            for d in range(5)
        ]
        oob_i, oob_sup = sat.map_thresholds_to_indices(oob_vals)
        assert not bool(oob_sup[0])
        got_oob = sat.query_one_sided_batch(*oob_i, valid_mask=oob_sup)
        assert float(np.max(np.abs(got_oob))) == 0.0

        # 5D inclusion-exclusion
        for _ in range(10):
            lo = [int(rng.integers(0, len(axes[d]) // 2)) for d in range(5)]
            hi = [int(rng.integers(lo[d], len(axes[d]))) for d in range(5)]
            got_box = sat.query_interval_box(lo, hi)
            ref_box = np.sum(
                sat._hist[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1, lo[3] : hi[3] + 1, lo[4] : hi[4] + 1, :, :2],
                axis=(0, 1, 2, 3, 4),
            )
            max_rel_inc_exc = max(max_rel_inc_exc, float(np.max(np.abs(got_box[:, :2] - ref_box) / np.maximum(np.abs(ref_box), 1.0))))
        del sat
        _release_gpu_pools()

    assert max_rel_1corner < 1e-12, f"SAT 1-corner mismatch {max_rel_1corner:.3e} >= 1e-12"
    assert max_rel_inc_exc < 1e-12, f"SAT inclusion-exclusion mismatch {max_rel_inc_exc:.3e} >= 1e-12"

    # End-to-end SAT6DScanner.scan_rules + 16/16 unconfounded ablation cells + 15-param/9-class export check
    soa, calib = make_synthetic_soa(seed=506, n_per_stream=1000)
    mfmc = MFMCGeomMuonEngine(soa, calib, device="cpu", m2_default=5_000)
    scanner = SAT6DScanner(soa, calib, mfmc_engine=mfmc, device="cpu")
    all_128k = scanner.generate_default_120k_rules()
    assert len(all_128k) >= 120_000
    cells16 = {(r.coord_mode, r.tracking_mode, r.use_vetogm_veto, r.layout_mode) for r in all_128k}
    assert len(cells16) == 16, f"Expected all 16 unconfounded ablation cells, got {len(cells16)}"
    assert all(not r.use_calo_mip for r in all_128k), "s226_meff336 must NOT be confounded with use_calo_mip!"
    # WP3-R15 (d): default SAT rules are T0_quiet_only -> out_b_acc == 0.0 while diagnostic T1 verify_frozen still runs!
    assert all(r.timing_wp == "T0_quiet_only" for r in all_128k), "Default 128k SAT rules must use timing_wp='T0_quiet_only'!"

    # Sample 16 rules covering all 16 cells and run full scan_rules
    sample_rules = [next(r for r in all_128k if (r.coord_mode, r.tracking_mode, r.use_vetogm_veto, r.layout_mode) == c) for c in sorted(cells16)]
    scan_res = scanner.scan_rules(sample_rules, top_k_likelihood=16, verify_frozen_top_n=4, save_outputs=False)
    assert float(np.max(np.abs(scan_res.rules_summary["B_acc_timing"]))) == 0.0, "T0_quiet_only SAT scan must have out_b_acc == 0.0!"
    assert scan_res.meta.get("diag_t1_only") is True and int(scan_res.meta.get("n_verify_frozen_checked", 0)) == 4
    assert scan_res.top10_verify_frozen_max_rel_diff < 1e-6

    # WP3-R15 (c): SAT genie_down100 excludes truth_is_fid == 1 from B_nu_nf (ch 6)
    g_dn_chk = {
        "pz0_gev": np.array([150.0, 150.0], dtype=np.float64),
        "p0_gev": np.array([150.0, 150.0], dtype=np.float64),
        "r_max": np.array([50.0, 50.0], dtype=np.float64),
        "r_ift": np.array([50.0, 50.0], dtype=np.float64),
        "r_vn": np.array([50.0, 50.0], dtype=np.float64),
        "x_vn": np.array([30.0, 30.0], dtype=np.float64),
        "y_vn": np.array([40.0, 40.0], dtype=np.float64),
        "x_v1": np.array([30.0, 30.0], dtype=np.float64),
        "y_v1": np.array([40.0, 40.0], dtype=np.float64),
        "x_ift": np.array([30.0, 30.0], dtype=np.float64),
        "y_ift": np.array([40.0, 40.0], dtype=np.float64),
        "theta_mrad": np.array([10.0, 10.0], dtype=np.float64),
        "charge": np.array([-1.0, -1.0], dtype=np.float64),
        "n_layers": np.array([9, 9], dtype=np.int32),
        "ndof": np.array([12.0, 12.0], dtype=np.float64),
        "chi2_ndf": np.array([1.5, 1.5], dtype=np.float64),
        "v20_q": np.array([120.0, 120.0], dtype=np.float64),
        "v21_q": np.array([120.0, 120.0], dtype=np.float64),
        "tim_q_match": np.array([120.0, 120.0], dtype=np.float64),
        "ps0_q": np.array([12.0, 12.0], dtype=np.float64),
        "ps1_q": np.array([12.0, 12.0], dtype=np.float64),
        "ps0_q_maxraw": np.array([12.0, 12.0], dtype=np.float64),
        "ps1_q_maxraw": np.array([12.0, 12.0], dtype=np.float64),
        "q0_raw": np.array([5.0, 5.0], dtype=np.float64),
        "q1_raw": np.array([5.0, 5.0], dtype=np.float64),
        "weight": np.array([0.07, 0.03], dtype=np.float64),
        "truth_nu_pdg": np.array([14, 14], dtype=np.int32),
        "truth_is_cc": np.array([1, 1], dtype=np.uint8),
        "truth_is_fid": np.array([1, 0], dtype=np.uint8),
        "truth_vz_mm": np.array([-1700.0, -1700.0], dtype=np.float64),
    }
    scan_dn = SAT6DScanner({"genie_down100": g_dn_chk}, calib, device="cpu", enforce_blinding=False)
    scan_dn._populate_tables()
    ch6_sum = float(np.sum(scan_dn.sat_circle._hist[..., 6]))
    assert abs(ch6_sum - 0.03) < 1e-12, f"SAT genie_down100 failed to exclude truth_is_fid==1 from ch 6! got {ch6_sum}"
    for req_k in (
        "rule_id", "coord_mode", "tracking_mode", "layout_mode", "charge_mode",
        "use_vetogm_veto", "use_calo_mip", "r_max_mm", "r_ift_mm", "r_vn_mm",
        "d_in_vn_mm", "d_in_box_mm", "theta_mrad", "pz_min_gev", "q_vn_cut_pc",
        "B_acc_timing", "B_UL90", "B_cosmic", "B_beamgas_noncoll", "B_fake_sec",
        "sigma_xsec_inc_pct", "sigma_30bin_tikh_pct", "EW_100_1000_pct", "EW_gt1000_pct",
    ):
        assert req_k in scan_res.rules_summary, f"Missing NPZ key {req_k} in scan_res.rules_summary!"

    return {
        "passed": True,
        "max_rel_diff_1corner": max_rel_1corner,
        "max_rel_diff_inc_exc": max_rel_inc_exc,
        "n_default_rules": len(all_128k),
        "n_ablation_cells": len(cells16),
        "scan_top4_verify_mrd": scan_res.top10_verify_frozen_max_rel_diff,
    }


def test_06_cuda_vs_cpu_raytracer_parity() -> dict[str, Any]:
    """Test 6: Single-map B-field (-0.576 T at D0/D1/D2), +By Halbach wall flip, chunk invariance & CUDA vs CPU parity."""
    ft = load_faser_field_table()
    z_dip = np.array([DIPOLE_0_ZC_MM, DIPOLE_1_ZC_MM, DIPOLE_2_ZC_MM], dtype=np.float64)
    _, by_dip, _ = eval_total_bfield_cpu(np.zeros(3), np.zeros(3), z_dip, ft)
    assert np.all((by_dip < -0.50) & (by_dip > -0.65)), f"B-field triple-counted or wrong! By(D0,D1,D2)={by_dip}"

    _, by_wall, _ = eval_total_bfield_cpu(np.array([160.0]), np.array([0.0]), np.array([DIPOLE_1_ZC_MM]), ft)
    assert by_wall[0] > 0.10, f"Halbach wall return-field By(160,0)={by_wall[0]:.4f} T not > +0.10 T!"

    # Verify exact divergence-free Halbach wall field across ENTIRE [105, 210] mm annulus (including [100, 117.25]!)
    eps_d = 1.0e-4
    for r_chk in (108.0, 140.0, 185.0):
        px = r_chk * math.cos(0.7)
        py = r_chk * math.sin(0.7)
        pts_x = np.array([px + eps_d, px - eps_d, px, px], dtype=np.float64)
        pts_y = np.array([py, py, py + eps_d, py - eps_d], dtype=np.float64)
        pts_z = np.full(4, DIPOLE_1_ZC_MM, dtype=np.float64)
        bxc, byc, _ = eval_total_bfield_cpu(pts_x, pts_y, pts_z, ft)
        div_b = (bxc[0] - bxc[1]) / (2.0 * eps_d) + (byc[2] - byc[3]) / (2.0 * eps_d)
        assert abs(div_b) < 1e-6, f"Halbach wall div B != 0 at r={r_chk}: {div_b:.3e}"

    # Verify actual traced ray deflection sign: mu+ bends +x, mu- bends -x
    soa_empty: dict[str, Any] = {}
    mfmc = MFMCGeomMuonEngine(soa_empty, {}, device="cpu")
    bend = mfmc.verify_bending_sign_vs_hf()
    assert bend["negative_by_sign_verified"], f"Ray bending sign check failed: {bend}"

    # R7 regression: empty raytrace_f2_fp64(n==0) returns exact 18 keys matching cpu/cuda
    empty_z = np.zeros(0, dtype=np.float64)
    empty_res = raytrace_f2_fp64(empty_z, empty_z, empty_z, empty_z, empty_z, empty_z, ft, device="cpu")
    exp_18 = (
        "x_vn", "y_vn", "r_vn", "tx_vn", "ty_vn", "charge", "x_v1", "y_v1", "x_ift", "y_ift",
        "r_ift", "r_max", "x_s3", "theta_mrad", "pz0_gev", "vn_miss", "vetogm_hit", "subcat",
    )
    assert len(empty_res) == 18
    for req_rk in exp_18:
        assert req_rk in empty_res and len(empty_res[req_rk]) == 0, f"Empty raytrace missing key {req_rk}!"

    rng = np.random.default_rng(606)
    n = 1024
    x0 = rng.uniform(-220.0, 240.0, size=n)
    y0 = rng.uniform(-240.0, 220.0, size=n)
    tx0 = rng.normal(0.0, 0.035, size=n)
    ty0 = rng.normal(0.0, 0.035, size=n)
    p0 = 25.0 * np.exp(rng.random(n) * math.log(2000.0 / 25.0))
    q = np.where(rng.random(n) < 0.5, -1.0, 1.0)

    cpu_res = raytrace_f2_cpu_fp64(x0, y0, tx0, ty0, p0, q, ft, seed_base=60601)
    has_cuda = _load_cupy_raytracer() is not None
    max_rel = 0.0
    max_chunk_diff = 0.0
    if has_cuda:
        gpu_full = raytrace_f2_fp64(x0, y0, tx0, ty0, p0, q, ft, seed_base=60601, device="cuda", chunk_size=n)
        gpu_chunked = raytrace_f2_fp64(x0, y0, tx0, ty0, p0, q, ft, seed_base=60601, device="cuda", chunk_size=300)
        for k in ("x_vn", "y_vn", "r_vn", "x_v1", "y_v1", "x_ift", "y_ift", "r_ift", "r_max", "x_s3", "theta_mrad", "pz0_gev"):
            diff = np.abs(gpu_full[k] - cpu_res[k]) / np.maximum(np.abs(cpu_res[k]), 1.0)
            max_rel = max(max_rel, float(np.max(diff)))
            max_chunk_diff = max(max_chunk_diff, float(np.max(np.abs(gpu_full[k] - gpu_chunked[k]))))
        assert max_chunk_diff == 0.0, f"Chunk-size invariance failed: {max_chunk_diff:.3e}"
        assert max_rel < 1e-13, f"CUDA vs CPU FP64 ray-tracer parity failed: {max_rel:.3e} >= 1e-13!"

    return {
        "passed": True,
        "cuda_verified": has_cuda,
        "cuda_status": "verified_lt_1e-13" if has_cuda else "skipped_no_cuda_device",
        "max_rel_diff_cuda_vs_cpu": max_rel,
        "max_chunk_diff": max_chunk_diff,
        "by_dipoles_T": [float(v) for v in by_dip],
        "by_wall_160mm_T": float(by_wall[0]),
        "bend_check": bend,
    }


def test_07_fast_vs_frozen_likelihood_parity() -> dict[str, Any]:
    """Test 7: Strict cupy/native `TimingBkgLikelihoodCore.hpp` vs frozen `timing_bkg_likelihood.py` (< 1e-6)."""
    scipy_blocked = False
    try:
        _resolve_strict_fast_backend("scipy", "cpu")
    except RuntimeError:
        scipy_blocked = True
    assert scipy_blocked, "Strict backend policy failed to block silent SciPy!"

    backend = _resolve_strict_fast_backend("auto", "auto")
    cases = [
        {
            "allow_2hit": True,
            "allow_1hit": True,
            "b1_strata": [
                tbl_frozen.B1StratumInput("q0", 40000.0, 50000.0, 2.0, 1.0),
                tbl_frozen.B1StratumInput("q1", 15000.0, 20000.0, 1.0, 0.0),
            ],
            "n_sr_1hit_prompt_0": 120.0,
            "n_sr_1hit_prompt_1": 110.0,
            "n_cr_1hit_prompt_0": 500.0,
            "n_cr_1hit_prompt_1": 480.0,
            "n_tail0_single": 1.0,
            "n_tail1_single": 0.0,
            "n_tail_denom": 980.0,
            "n_cr_obs_2h": float(k_obs),
            "mu_cr_genie_2h": 0.25,
            "mu_cr_genie_2h_sumw2": 0.02,
            "n_cr_obs_1h": 1.0,
            "mu_cr_genie_1h": 0.10,
            "mu_cr_genie_1h_sumw2": 0.01,
            "transfer_sr_cr": 0.40,
            "sigma_ln_transfer": 0.20,
            "n_edge_obs": 0.0,
            "mu_edge_genie": 0.0,
            "n_edge_denom": 2500.0,
            "grazing_sr_za_bound": 0.0,
            "n_sr_za_obs": 900.0,
            "mu_sr_za_genie": 850.0,
            "mu_sr_za_genie_sumw2": 40.0,
            "n_acc_hits_beam1": 2.0,
            "n_acc_denom_beam1": 2.0e5,
            "n_acc_hits_emp_unp": 0.0,
            "n_acc_denom_emp_unp": 2.0e5,
        }
        for k_obs in (0, 1, 3, 8)
    ]

    def _run_batch() -> list[dict[str, Any]]:
        return tbl_fast.evaluate_wp_batch_from_counts_fast(cases, run_zero_genie=True, backend=backend, device="auto")

    try:
        fast_list = _run_batch()
    finally:
        if backend == "cupy":
            _release_gpu_pools()

    max_rel = 0.0
    for kw, fast_r in zip(cases, fast_list):
        ref_r = tbl_frozen.evaluate_wp_from_counts(**kw, run_zero_genie=True)
        for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
            rv = float(ref_r[ck])
            max_rel = max(max_rel, abs(float(fast_r[ck]) - rv) / max(1.0, abs(rv)))

    assert max_rel < 1e-6, f"Fast vs frozen likelihood parity failed: {max_rel:.3e} >= 1e-6"
    return {"passed": True, "backend": backend, "max_rel_diff_fast_vs_frozen": max_rel}


def test_08_b1_to_b5_extraction_and_pooling() -> dict[str, Any]:
    """Test 8: B1..B5 component extraction (`central_mle`), nearest-stratum pooling, `n_sr=d_wp/eta`, UltraLowPz cap."""
    d_wp = np.array([50.0, 1000.0, 2000.0, 1500.0, 800.0, 20.0], dtype=np.float64)
    d_cr = np.array([10.0, 1200.0, 2500.0, 1800.0, 900.0, 5.0], dtype=np.float64)
    k0 = np.array([1.0, 2.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    k1 = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eta = np.array([0.80, 0.85, 0.90, 0.85, 0.80, 0.75], dtype=np.float64)

    strata = build_pooled_b1_strata(d_wp, d_cr, k0, k1, eta, min_cr_q=100.0)
    assert len(strata) == 4
    assert abs(sum(s.n_cr_tail0 for s in strata) - float(np.sum(k0))) < 1e-12
    assert abs(sum(s.n_cr_tail1 for s in strata) - float(np.sum(k1))) < 1e-12
    s2 = strata[1]
    assert abs(s2.n_sr_prompt - (2000.0 / 0.90)) < 1e-9
    assert abs(s2.n_cr_prompt - (2500.0 / 0.90)) < 1e-9

    soa, calib = make_synthetic_soa(seed=808, n_per_stream=1000)
    mfmc = MFMCGeomMuonEngine(soa, calib, device="cpu", m2_default=10_000)
    eng = UnifiedBkgEngine(soa, calib, mfmc_engine=mfmc, device="cpu")
    rule = CutRule(rule_id="t8_zb", pz_min_gev=60.0, timing_wp="GlobalNoRedQ_WP1")
    kw = eng.build_timing_likelihood_kwargs(rule, s_za_est=500.0, b_geom_za_est=12.5, b_nh_za_est=2.5)
    assert abs(kw["n_sr_za_obs"] - 515.0) < 1e-12
    assert kw["pz_ultralow_cap_gev"] <= 40.0

    comp_res, mrd = eng.evaluate_b_acc_timing(rule, s_za_est=500.0, b_geom_za_est=12.5, b_nh_za_est=2.5, verify_frozen=True)
    assert mrd is not None and mrd < 1e-6
    comps = comp_res.cr_counts["components"]
    assert all("central_mle" in comps[c] for c in ("B1", "B2", "B3_1hit", "B3_2hit", "B5"))

    # Verify parse_v1_acc_b5_from_meta: ONE w_cap (w19p5), upper-edge overlap on WP1 kVaultQFineEdges
    # [0, 55, 130, 150, 180, 1e9] at q_min_pc=30.0 (bin 0 [0,55) MUST be included!), no n_unp_b2 double-count,
    # and Vault-V1-only ledger fallback!
    xe = np.array([-5.0, 0.0, 1.5, 10.0, 19.5], dtype=np.float64)
    ye = np.array([0.0, 55.0, 130.0, 150.0, 180.0, 1.0e9], dtype=np.float64)
    grid = np.zeros((4, 5), dtype=np.float64)
    grid[0, 0] = 5000.0  # negative dt -> MUST be excluded!
    grid[1, 0] = 3000.0  # prompt dt in [0, 1.5] -> MUST be excluded!
    grid[2, 0] = 4.0     # delayed ROI (dt in [1.5, 10], Q in [0, 55) pre-cut >=30 pC) -> INCLUDED!
    grid[3, 1] = 6.0     # delayed ROI (dt in [10, 19.5], Q in [55, 130)) -> INCLUDED! (total = 10.0/layer)
    meta_b5: dict[str, Any] = {
        "ledger_is_mc": np.array([0, 0, 1], dtype=np.int32),
        "ledger_source_id": np.array([0, 2, 3], dtype=np.int32),
        "ledger_n_beam1": np.array([12345.0, 99999.0, 88888.0], dtype=np.float64),
        "ledger_n_empty": np.array([20000.0, 50000.0, 50000.0], dtype=np.float64),
        "ledger_n_unpaired_tot": np.array([10000.0, 40000.0, 40000.0], dtype=np.float64),
    }
    for wc in ("w19p5", "w16p0", "w12p0", "w10p0"):
        for vn in ("vn0", "vn1"):
            k = f"v1_acc_b5__2024__h_acc_beam1_{vn}_{wc}"
            meta_b5[k] = grid.copy()
            meta_b5[f"{k}__xedges"] = xe
            meta_b5[f"{k}__yedges"] = ye
    b5_chk = parse_v1_acc_b5_from_meta(
        meta_b5,
        {"empty_bcid_exposure": {"combined": {"n_beam1": 42000.0, "n_empty": 60000.0, "n_unpaired_tot": 39000.0, "n_unp_b2": 15000.0}}},
        q_min_pc=30.0,
    )
    assert abs(b5_chk["hits_b1"] - 10.0) < 1e-12, f"B5 bin0 [0,55)/ROI bug! got {b5_chk}"
    assert abs(b5_chk["denom_b1"] - 42000.0) < 1e-12, f"B5 hardcoded denom! got {b5_chk}"
    assert abs(b5_chk["denom_eu"] - 99000.0) < 1e-12, f"B5 double-counted n_unp_b2! got {b5_chk}"
    b5_led = parse_v1_acc_b5_from_meta(meta_b5, {}, q_min_pc=30.0)
    assert abs(b5_led["denom_b1"] - 12345.0) < 1e-12, f"B5 ledger failed to filter Vault V1! got {b5_led}"
    assert abs(b5_led["denom_eu"] - 30000.0) < 1e-12, f"B5 ledger eu mismatch! got {b5_led}"

    return {
        "passed": True,
        "n_pooled_strata": len(strata),
        "b5_n_sr_za_obs": kw["n_sr_za_obs"],
        "pz_ultralow_cap_gev": kw["pz_ultralow_cap_gev"],
        "verify_frozen_mrd": mrd,
        "b5_single_wcap_roi_hits": b5_chk["hits_b1"],
    }


def test_09_vetogm_calib_and_prd_qraw_qred() -> dict[str, Any]:
    """Test 9: VetoGm str-keyed nullable `runs`, `q_red_prd` -1.0 sentinel fallback, PRD-2/INT-6, & Ben Method A."""
    row_base = {
        "run": np.array([20170, 20170, 20171, 20172], dtype=np.int32),
        "period_id": np.array([PERIOD_2025_P14] * 4, dtype=np.int32),
        "region_s227": np.array([0] * 4, dtype=np.int32),
        "dist_coll": np.array([0] * 4, dtype=np.int32),
        "flags_s227": np.array([FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_VETOGM_ACTIVE | FLAG_HAS_CALIBRATED_TIME] * 4, dtype=np.uint32),
        "pz0_gev": np.array([150.0] * 4),
        "r_max": np.array([150.0] * 4),
        "r_ift": np.array([140.0] * 4),
        "r_vn": np.array([110.0] * 4),
        "theta_mrad": np.array([60.0] * 4),
        "q0_raw": np.array([0.0] * 4),
        "q1_raw": np.array([0.0] * 4),
        "dt0": np.array([0.0] * 4),
        "dt1": np.array([0.0] * 4),
        "gm0_q_raw": np.array([80.0] * 4),
        "gm1_q_raw": np.array([0.0] * 4),
        "gm0_dt_raw": np.array([13.0, 50.5, 13.0, 13.0]),  # 20170:+0.5(W3!), 20170:+38(L4), 20171:missing(L4), 20172:None(L4)
        "gm1_dt_raw": np.array([np.nan] * 4),
    }
    wp1_runs = {
        "20170": {"gm0_t0_ns": 12.5, "gm0_valid": True, "gm1_t0_ns": None, "gm1_valid": False, "valid": True},
        "20172": {"gm0_t0_ns": None, "gm0_valid": False, "gm1_t0_ns": None, "gm1_valid": False, "valid": False},
    }
    g = Stage227AtlasBlindingGuard.evaluate(row_base, vetogm_offsets=wp1_runs, abort_on_leak=False)
    assert list(g["mask_w3_vetogm_prompt"]) == [True, False, False, False]
    assert list(g["mask_l4"]) == [False, True, True, True]
    # R7 regression: chunked blinding guard (`chunk_size=2, return_masks=False`) exact parity, empty masks, & scalar forwarding!
    g_chk = Stage227AtlasBlindingGuard.evaluate(
        row_base, vetogm_offsets=wp1_runs, abort_on_leak=False, return_masks=False, chunk_size=2
    )
    assert g_chk["n_leaked_l4"] == g["n_leaked_l4"] == 3
    assert g_chk["blinding_leaked_data"] == g["blinding_leaked_data"] == 3
    assert g_chk["n_checked"] == 4
    assert g_chk["mask_l4"].size == 0 and g_chk["mask_optimizer_safe"].size == 0
    # Verify scalar key (`has_calibrated_time=False`) is forwarded across chunks (fail-closed!)
    raw_uncal = {
        "run": np.full(6, 15000, dtype=np.int32),
        "dist_coll": np.zeros(6, dtype=np.int32),
        "pz0_gev": np.full(6, 150.0), "r_max": np.full(6, 50.0), "r_ift": np.full(6, 50.0),
        "r_vn": np.full(6, 50.0), "theta_mrad": np.full(6, 10.0),
        "q0_raw": np.full(6, 50.0), "q1_raw": np.full(6, 50.0),
        "raw_delay_max": np.full(6, 0.6),
        "has_calibrated_time": False,
    }
    g_uc_full = Stage227AtlasBlindingGuard.evaluate(raw_uncal, abort_on_leak=False, return_masks=False, chunk_size=100)
    g_uc_chk = Stage227AtlasBlindingGuard.evaluate(raw_uncal, abort_on_leak=False, return_masks=False, chunk_size=2)
    assert g_uc_full["n_leaked_l1"] == 6 and g_uc_chk["n_leaked_l1"] == 6, f"Chunked scalar drop! {g_uc_chk}"

    # Verify exact TimingBlindingGuard.h:471-499 `q_red_prd` sentinel handling:
    #   row0: -1 sentinel w/ raw=80 -> FAIL; row1: -1 sentinel w/ raw=20 -> PASS;
    #   row2: valid clamped 0.0 (from [-5,0) oversubtraction) w/ raw=80 -> PASS;
    #   row3: valid 10<30 -> PASS; row4: -999 sentinel w/ raw=80 -> FAIL!
    ev_sent = {
        "q0_raw": np.array([80.0, 20.0, 80.0, 5.0, 80.0]),
        "q1_raw": np.array([5.0, 5.0, 5.0, 5.0, 5.0]),
        "q0_red": np.array([-1.0, -1.0, 0.0, 10.0, -999.0]),
        "q1_red": np.array([5.0, 5.0, 5.0, 5.0, 5.0]),
        "flags_s227": np.array([FLAG_HAS_RED] * 5, dtype=np.uint32),
    }
    vq_sent = eval_vetonu_quiet_mask(ev_sent, make_prd_wp0_rule(charge_mode="q_red_prd"), allow_prd_legacy=True)
    assert list(vq_sent) == [False, True, True, True, False], f"q_red_prd sentinel logic broken: {vq_sent}"

    # PRD-2 / INT-6 baseline, Ben GeoBkgSim Method A (exact + bug-fixed), & Q_raw vs Q_red
    soa, calib = make_synthetic_soa(seed=909, n_per_stream=1500)
    mfmc = MFMCGeomMuonEngine(soa, calib, device="cpu", m2_default=10_000)
    eng = UnifiedBkgEngine(soa, calib, mfmc_engine=mfmc, device="cpu")
    prd = reproduce_prd_int_baseline(eng)
    assert abs(float(prd["lumi_2224_invfb"]) - RUN22_24_TOTAL_LUMI_INVFB) < 1e-9
    for ck in ("B_geom", "B_ineff", "B_nh", "B_nu_nf", "B_nu_ot", "B_nu_total"):
        assert "s227_qred" in prd["measured_vs_prd_tab8"][ck] and "s227_qraw" in prd["measured_vs_prd_tab8"][ck]
    ben_wp0 = prd["ben_method_a_wp0"]
    assert ben_wp0["cr_sr_orthogonality_broken"] is False
    assert ben_wp0["split_4channel_used"] is True
    assert ben_wp0["bin0_artifact_215gev_exact"] > 0.90
    assert ben_wp0["bin0_artifact_215gev_fixed"] < 0.50 * ben_wp0["bin0_artifact_215gev_exact"]
    assert abs(float(ben_wp0["s227_mfmc_comparison"]["lumi_fb"]) - RUN22_24_TOTAL_LUMI_INVFB) < 1e-9
    # Verify `_lf_highstat_fn_cache` exports charge/tx_vn/ty_vn and pure FASERnu 265.89 fb^-1 lumi!
    assert mfmc._lf_highstat_fn_cache is not None
    for rk in ("charge", "tx_vn", "ty_vn", "lumi_fb"):
        assert rk in mfmc._lf_highstat_fn_cache, f"Missing {rk} in _lf_highstat_fn_cache!"
    assert abs(float(mfmc._lf_highstat_fn_cache["lumi_fb"][0]) - 265.89) < 1e-6

    # Cross-WP P0 & R5 regression: raw `vault_weight=1.0` `genie_v7` (FTFP_BERT nominal only, alt-G4/flux zeroed!),
    # `fluka_v6` (disjoint `sid==0`/`sid==20` with m_21 dominating -> still scaled by total_muon_flux_norm!),
    # `genie_down100` (controls 200078/79 zeroed & alt-flux 200190-212 re-anchored to nominal genie_v7!), + shallow-copy idempotency!
    raw_soa: dict[str, Any] = {
        "genie_v7": {
            "run": np.array([200082, 200093, 200139, 200104, 200080], dtype=np.int32),
            "truth_vz_mm": np.array([-1700.0, -1700.0, -2500.0, -1700.0, -1700.0], dtype=np.float64),
            "q0_raw": np.zeros(5, dtype=np.float64),
            "q1_raw": np.zeros(5, dtype=np.float64),
            "weight": np.ones(5, dtype=np.float64),
        },
        "genie_down100": {
            "run": np.array([200078, 200079, 200190, 200205], dtype=np.int32),
            "truth_vz_mm": np.full(4, -1700.0, dtype=np.float64),
            "q0_raw": np.zeros(4, dtype=np.float64),
            "q1_raw": np.zeros(4, dtype=np.float64),
            "weight": np.ones(4, dtype=np.float64),
        },
        "fluka_v6": {
            "stratum_id": np.array([0, 0, 0, 20, 20, 20, 20, 20], dtype=np.uint8),
            "r_vn": np.array([80.0, 130.0, 180.0, 130.0, 130.0, 130.0, 130.0, 190.0], dtype=np.float64),
            "weight": np.ones(8, dtype=np.float64),
        },
    }
    raw_calib = {"flux_5d_by_era": {"total_muon_flux_norm": 25.0, "eras": {"2024": {"valid": True}}}}
    normalize_mc_phys_weights_to_335p92_fb(raw_soa, raw_calib)
    gw = raw_soa["genie_v7"]["weight"]
    assert abs(float(gw[0]) - GENIE_V7_NOM_RUN_WEIGHTS_335P92[200082]) < 1e-12
    assert abs(float(gw[1]) - GENIE_V7_NOM_RUN_WEIGHTS_335P92[200093]) < 1e-12
    assert abs(float(gw[2]) - GENIE_V7_NOM_RUN_WEIGHTS_335P92[200139]) < 1e-12
    assert float(gw[3]) == 0.0 and float(gw[4]) == 0.0, f"Alt-G4/alt-flux runs were not zeroed! {gw}"
    dnw = raw_soa["genie_down100"]["weight"]
    assert float(dnw[0]) == 0.0 and float(dnw[1]) == 0.0, f"Control runs 200078/79 not zeroed! {dnw}"
    assert abs(float(np.sum(dnw)) - float(gw[0] + gw[1])) < 1e-12, f"genie_down100 not anchored to genie_v7! {dnw}"
    fw = raw_soa["fluka_v6"]["weight"]
    # sw_v6=1, sw_21=4 -> ratio=0.25 (<0.5!), yet Step 2 MUST still multiply by 25.0 -> [25, 25, 0, 0, 0, 0, 0, 6.25]!
    assert np.allclose(fw, np.array([25.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.25]), rtol=0.0, atol=1e-12), f"FLUKA norm failed: {fw}"
    # Shallow-copy & copied-dict idempotency check (tag + exact 1.0f check: ZERO sid==20 wipe & ZERO 1.02 double-scale!)
    shallow_soa = {"genie_v7": raw_soa["genie_v7"], "genie_down100": raw_soa["genie_down100"], "fluka_v6": raw_soa["fluka_v6"]}
    normalize_mc_phys_weights_to_335p92_fb(shallow_soa, raw_calib)
    assert np.allclose(shallow_soa["genie_v7"]["weight"], gw, rtol=0.0, atol=1e-15)
    assert np.allclose(shallow_soa["fluka_v6"]["weight"], fw, rtol=0.0, atol=1e-15)
    copied_fl_soa = {"fluka_v6": {k: v for k, v in raw_soa["fluka_v6"].items() if k != "_s227_w_fluka_norm"}}
    normalize_mc_phys_weights_to_335p92_fb(copied_fl_soa, raw_calib)
    assert np.allclose(copied_fl_soa["fluka_v6"]["weight"], fw, rtol=0.0, atol=1e-15)
    # Near-unit scale `tn = 1.02` must NOT double-scale on a second copied-dict call!
    near1_soa: dict[str, Any] = {"fluka_v6": {"r_vn": np.full(8, 80.0), "weight": np.ones(8, dtype=np.float64)}}
    normalize_mc_phys_weights_to_335p92_fb(near1_soa, {"flux_5d_by_era": {"total_muon_flux_norm": 1.02}})
    near1_copy = {"fluka_v6": {"r_vn": near1_soa["fluka_v6"]["r_vn"], "weight": near1_soa["fluka_v6"]["weight"]}}
    normalize_mc_phys_weights_to_335p92_fb(near1_copy, {"flux_5d_by_era": {"total_muon_flux_norm": 1.02}})
    assert np.allclose(near1_copy["fluka_v6"]["weight"], 1.02, rtol=0.0, atol=1e-12)

    # R6 ABA-free check: normalizing with sf=1.0 then freeing & allocating fresh ones(8) MUST scale by 25.0!
    aba_soa_1: dict[str, Any] = {"fluka_v6": {"r_vn": np.full(8, 80.0), "weight": np.ones(8, dtype=np.float64)}}
    normalize_mc_phys_weights_to_335p92_fb(aba_soa_1, {"flux_5d_by_era": {"total_muon_flux_norm": 1.0}})
    del aba_soa_1
    aba_soa_2: dict[str, Any] = {"fluka_v6": {"r_vn": np.full(8, 80.0), "weight": np.ones(8, dtype=np.float64)}}
    normalize_mc_phys_weights_to_335p92_fb(aba_soa_2, {"flux_5d_by_era": {"total_muon_flux_norm": 25.0}})
    assert np.allclose(aba_soa_2["fluka_v6"]["weight"], 25.0, rtol=0.0, atol=1e-12)

    # R6 INT-6 Tab. 18 NH normalization check + unmatched truth_pdg=0 -> 0.0!
    nh_soa: dict[str, Any] = {
        "mc_nh_eos": {
            "run": np.array([100090, 100090], dtype=np.int32),
            "truth_pdg": np.array([310, 0], dtype=np.int32),
            "truth_e_gev": np.array([350.0, 350.0], dtype=np.float64),
            "pz0_gev": np.array([150.0, 150.0], dtype=np.float64),
            "weight": np.ones(2, dtype=np.float64),
        },
        "meta": {
            "ledger_run": np.array([100090], dtype=np.int64),
            "ledger_n_total": np.array([1000.0], dtype=np.float64),
            "ledger_stride_weight": np.array([1.0], dtype=np.float64),
            "ledger_is_mc": np.array([1], dtype=np.int32),
        },
    }
    normalize_mc_phys_weights_to_335p92_fb(nh_soa, {})
    exp_ks_w = INT6_TAB18_NREACH_2024[310] * (RUN3_TOTAL_LUMI_INVFB / INT6_TAB18_LUMI_2024_FB) / 1000.0
    assert abs(float(nh_soa["mc_nh_eos"]["weight"][0]) - exp_ks_w) < 1e-9, f"INT-6 Tab. 18 KS weight mismatch: {nh_soa['mc_nh_eos']['weight']}"
    assert float(nh_soa["mc_nh_eos"]["weight"][1]) == 0.0, f"Unmatched NH pdg=0 did not get 0.0: {nh_soa['mc_nh_eos']['weight']}"

    # R6 W1 & W3 inside in_vault_covered zero 2x double-count check!
    w1w3_fl = np.uint32(
        FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID
        | FLAG_HAS_CALIBRATED_TIME | FLAG_VETOGM_ACTIVE | FLAG_IS_W1_PROMPT2H | FLAG_IS_W3_VETOGM_PROMPT
    )
    def _one_w1w3(ev_id: int) -> dict[str, np.ndarray]:
        return {
            "run": np.array([20170], dtype=np.int32),
            "event_id": np.array([ev_id], dtype=np.uint64),
            "period_id": np.array([PERIOD_2025_P14], dtype=np.int32),
            "region_s227": np.array([0], dtype=np.int32),
            "dist_coll": np.array([0], dtype=np.int32),
            "flags_s227": np.array([w1w3_fl], dtype=np.uint32),
            "weight": np.array([1.0], dtype=np.float64),
            "q0_raw": np.array([80.0]), "q1_raw": np.array([80.0]),
            "dt0": np.array([0.0]), "dt1": np.array([0.0]),
            "dt0_nops23": np.array([0.0]), "dt1_nops23": np.array([0.0]),
            "gm0_q_raw": np.array([80.0]), "gm1_q_raw": np.array([0.0]),
            "gm0_dt_raw": np.array([13.0]), "gm1_dt_raw": np.array([np.nan]),
            "v20_q": np.array([100.0]), "v21_q": np.array([100.0]),
            "tim_q_match": np.array([100.0]), "ps0_q": np.array([10.0]), "ps1_q": np.array([10.0]),
            "ps0_q_maxraw": np.array([10.0]), "ps1_q_maxraw": np.array([10.0]),
            "p0_gev": np.array([150.0]), "pz0_gev": np.array([150.0]), "charge": np.array([-1.0]),
            "n_layers": np.array([9], dtype=np.int32), "ndof": np.array([14.0]), "chi2_ndf": np.array([1.2]),
            "theta_mrad": np.array([15.0]), "r_max": np.array([60.0]), "r_ift": np.array([60.0]),
            "r_vn": np.array([60.0]), "x_vn": np.array([30.0]), "y_vn": np.array([30.0]),
            "x_v1": np.array([30.0]), "y_v1": np.array([30.0]), "x_ift": np.array([30.0]), "y_ift": np.array([30.0]),
            "y_nu_reco": np.array([0.2]),
        }
    soa_w1w3: dict[str, Any] = {
        "data_vault": _one_w1w3(1001),
        "data_vetogm": _one_w1w3(2002),  # different event_id so ONLY in_vr & in_vc & is_w1 drops it!
    }
    eng_w1w3 = UnifiedBkgEngine(soa_w1w3, {"vetogm_calib": {"runs": wp1_runs}}, device="cpu", enforce_blinding=True)
    assert len(eng_w1w3._data_pool["pz0_gev"]) == 1, f"W1 & W3 inside Vault coverage was double-counted! len={len(eng_w1w3._data_pool['pz0_gev'])}"
    eng_w1w3.close()
    scan_w1w3 = SAT6DScanner(soa_w1w3, {"vetogm_calib": {"runs": wp1_runs}}, device="cpu", enforce_blinding=True)
    scan_w1w3._populate_tables()
    assert abs(float(scan_w1w3._measured_cr_timing["n_w1_tot"]) - 1.0) < 1e-12, f"SAT6DScanner double-counted W1 & W3! n_w1_tot={scan_w1w3._measured_cr_timing['n_w1_tot']}"

    r_relax = CutRule(rule_id="relax_ben_chk", r_max_mm=130.0, r_ift_mm=120.0, r_vn_mm=150.0, theta_mrad=45.0, pz_min_gev=75.0)
    ben_rel = eval_ben_method_a_baseline(eng, rule=r_relax, allow_prd_legacy=False)
    assert ben_rel["cr_sr_orthogonality_broken"] is True

    delta = compare_qraw_vs_qred(eng, make_prd_wp0_rule(charge_mode="q_raw"))
    assert delta["zero_reduced_charge_in_primary"] is True
    assert set(delta["deltas_by_class"].keys()) == set(ALL_9_BKG_NAMES)

    return {
        "passed": True,
        "vetogm_w3_flags": [bool(x) for x in g["mask_w3_vetogm_prompt"]],
        "qred_sentinel_ok": True,
        "ben_4channel_split": ben_wp0["split_4channel_used"],
        "ben_215gev_exact_vs_fixed": [ben_wp0["bin0_artifact_215gev_exact"], ben_wp0["bin0_artifact_215gev_fixed"]],
    }


def test_10_honest_100x_math_contract() -> dict[str, Any]:
    """Test 10: Exact Blueprint §6 M1-M8 + F1-F4 anti-gaming scorecard verification."""
    sc = compute_honest_100x_scorecard(
        {
            "m1_g_is_kish": 120.0,
            "m1_rho12_cv": 0.92,
            "m1_m1": 84_000.0,
            "m1_m2": 20_000_000.0,
            "m1_t_v6_cpuh": 200.0,
            "m1_t_pilot_gpu_cpuh": 25.0,
            "m2_n_rules": 128_000.0,
            "m2_t_total_s227_s": 8.0,
            "m3_neff_w3_vetogm": 9_500.0,
            "m3_neff_wide_perim": 2_500.0,
            "m4_ul90_b0_direct": 0.05,
            "m5_ul90_b3_2h": 0.15,
            "m6_n_3st_pbmag": 290.0,
            "m6_n_4st_pbmag": 2.0,
            "m7_lumi_ratio": 10.0,
            "m7_chi2_ndof_old": 56.36,
            "m7_chi2_ndof_new": 1.1,
            "m8_s_opt": 1250.0,
            "m8_s_wp0": 868.0,
        }
    )
    by_id = sc["by_id"]
    assert by_id["M1"]["status"] == "VERIFIED > 100x" and by_id["M1"]["value"] > 1000.0
    assert by_id["M2"]["status"] == "VERIFIED > 100x" and abs(by_id["M2"]["value"] - 480_000.0) < 1e-6
    assert by_id["M3"]["status"] == "VERIFIED > 100x" and abs(by_id["M3"]["value"] - 1500.0) < 1e-6
    assert by_id["M4"]["status"] == "VERIFIED > 100x"
    assert by_id["M5"]["status"] == "DATA-DEPENDENT"
    assert by_id["M6"]["status"] == "VERIFIED > 100x" and abs(by_id["M6"]["value"] - 145.0) < 1e-6
    assert by_id["M7"]["status"] == "GENUINE < 100x" and abs(by_id["M7"]["value"] - math.sqrt(10.0)) < 1e-9
    assert by_id["M8"]["status"] == "GENUINE < 100x"
    for fid in ("F1", "F2", "F3", "F4"):
        assert by_id[fid]["status"] == "IRREDUCIBLE FLOOR"

    # Verify M6 does NOT fabricate 145x when omitted!
    sc_empty = compute_honest_100x_scorecard({})
    assert sc_empty["by_id"]["M6"]["status"] == "GENUINE < 100x"

    return {
        "passed": True,
        "M1_value": by_id["M1"]["value"],
        "M2_value": by_id["M2"]["value"],
        "M3_value": by_id["M3"]["value"],
        "M6_value": by_id["M6"]["value"],
    }


# ---------------------------------------------------------------------------
# 3. Real-SoA Validation Mode (`--real-soa`)
# ---------------------------------------------------------------------------

def run_real_soa_validation(soa_dir: Path, calib_path: Path | None) -> dict[str, Any]:
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if (calib_path and calib_path.is_file()) else {}
    soa = load_s227_soa(soa_dir, calib=calib, enforce_blinding=True)

    mfmc = MFMCGeomMuonEngine(soa, calib, device="cuda", m2_default=2_000_000)
    bend = mfmc.verify_bending_sign_vs_hf()
    assert bend["negative_by_sign_verified"], f"Bending sign check failed: {bend}"

    # Host-RAM-safe sequential lifetimes (R6 P0): run SAT6DScanner FIRST, free it, THEN construct UnifiedBkgEngine!
    scanner = SAT6DScanner(soa, calib, mfmc_engine=mfmc, device="cuda", enforce_blinding=True)
    smoke_rules = scanner.generate_default_120k_rules()[:2000]
    scan_res = scanner.scan_rules(smoke_rules, top_k_likelihood=256, verify_frozen_top_n=5, save_outputs=False)
    sat_n_rules = int(scan_res.n_rules_scanned)
    sat_wall_s = float(scan_res.total_wall_s)
    sat_build_s = float(scan_res.sat_build_s)
    sat_query_s = float(scan_res.sat_query_s)
    sat_top5_mrd = scan_res.top10_verify_frozen_max_rel_diff
    mc_norm_report = dict(scanner._mc_norm_scales)
    del scan_res, scanner
    gc.collect()

    eng = UnifiedBkgEngine(soa, calib, mfmc_engine=mfmc, device="cuda", enforce_blinding=True)
    try:
        wp0_raw = make_prd_wp0_rule(charge_mode="q_raw")
        res_raw = eng.evaluate_all(wp0_raw, verify_frozen=True, allow_prd_legacy=False)
        prd = reproduce_prd_int_baseline(eng)
        n_leaked = sum(int(rep.get("blinding_leaked_data", 0)) for rep in eng.blinding_reports.values())
        n_inv_bcid = sum(int(rep.get("n_invalid_bcid_sentinel", 0)) for rep in eng.blinding_reports.values())
        n_w3_pre_edge = sum(int(rep.get("n_w3_pre_edge", 0)) for rep in eng.blinding_reports.values())
    finally:
        eng.close()

    wp0_components: dict[str, dict[str, Any]] = {}
    for cname, cobj in res_raw.components.items():
        entry: dict[str, Any] = {
            "total_yield": float(cobj.total_yield),
            "ul90": float(cobj.ul90),
            "kish_neff": float(cobj.kish_neff),
            "anchor_mode": str(cobj.anchor_mode),
        }
        if cname == "B_geom":
            for ek in ("w_floor", "w_floor_source", "m1_hf", "m2_lf"):
                if ek in cobj.cr_counts:
                    entry[ek] = cobj.cr_counts[ek]
        elif cname == "B_ineff":
            for ek in ("eps_uncorr", "eps_corr_dir", "n_corr_den_raw", "k_corr_00_raw", "b_ul90_factorized", "b_ul90_direct_2plate"):
                if ek in cobj.cr_counts:
                    entry[ek] = cobj.cr_counts[ek]
        elif cname in ("B_cosmic", "B_beamgas_noncoll"):
            for ek in ("n_obs_clean_raw", "tau_type", "ul90_trig_count_proxy", "n_excluded_invalid_bcid_runs", "n_excluded_empty_events", "ul90_nonnu_incl_trig_proxy"):
                if ek in cobj.cr_counts:
                    entry[ek] = cobj.cr_counts[ek]
        elif cname == "B_fake_sec":
            for ek in ("n_bck_tof_raw", "n_loose_cr", "n_tight_cr", "r_eff_measured", "f_eff_measured", "f_fake_tight", "used_raw_phys_gmm", "b_splash", "b_comb_gmm"):
                if ek in cobj.cr_counts:
                    entry[ek] = cobj.cr_counts[ek]
        wp0_components[cname] = entry

    return {
        "passed": n_leaked == 0,
        "blinding_leaked_data": n_leaked,
        "n_invalid_bcid_sentinel": n_inv_bcid,
        "n_w3_pre_edge": n_w3_pre_edge,
        "bending_sign_check": bend,
        "wp0_qraw_b_tot_nonnu": res_raw.b_tot_nonnu,
        "wp0_qraw_ul90_nonnu": res_raw.ul90_nonnu,
        "wp0_qraw_b_tot_nu": res_raw.b_tot_nu,
        "wp0_qraw_components": wp0_components,
        "wp0_verify_frozen_mrd": res_raw.frozen_parity_max_rel_diff,
        "prd_repro_geom_5": prd["geom_5_estimators"],
        "sat_smoke_n_rules": sat_n_rules,
        "sat_smoke_wall_s": sat_wall_s,
        "sat_build_s": sat_build_s,
        "sat_query_s": sat_query_s,
        "sat_smoke_top5_mrd": sat_top5_mrd,
        "mc_norm_report": mc_norm_report,
    }


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 227 WP3 unit-test and real-SoA validation suite.")
    ap.add_argument("--synthetic-only", action="store_true", help="Run all 10 synthetic unit/parity/blinding tests.")
    ap.add_argument("--real-soa", action="store_true", help="Run real Contract-1 Schema 22701 SoA validation mode.")
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s227_cache"))
    ap.add_argument("--calib", type=Path, default=REPO_DIR / "workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to emit summary.json.")
    args = ap.parse_args(argv)

    run_syn = bool(args.synthetic_only) or (not args.real_soa)
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "zero_reduced_charge_global_enforced": True,
        "blinding_leaked_data": 0,
        "tests": {},
    }

    all_ok = True
    leaked_total = 0
    if run_syn:
        suite = (
            ("test_01_blinding_injection_12_cases", test_01_blinding_injection_12_cases),
            ("test_02_continuous_cut_relaxation_zero_hardcoded", test_02_continuous_cut_relaxation_zero_hardcoded),
            ("test_03_mfmc_zero_bias_known_truth", test_03_mfmc_zero_bias_known_truth),
            ("test_04_leff_vs_exact_poisson_gamma", test_04_leff_vs_exact_poisson_gamma),
            ("test_05_fp64_sat_vs_bruteforce_exact", test_05_fp64_sat_vs_bruteforce_exact),
            ("test_06_cuda_vs_cpu_raytracer_parity", test_06_cuda_vs_cpu_raytracer_parity),
            ("test_07_fast_vs_frozen_likelihood_parity", test_07_fast_vs_frozen_likelihood_parity),
            ("test_08_b1_to_b5_extraction_and_pooling", test_08_b1_to_b5_extraction_and_pooling),
            ("test_09_vetogm_calib_and_prd_qraw_qred", test_09_vetogm_calib_and_prd_qraw_qred),
            ("test_10_honest_100x_math_contract", test_10_honest_100x_math_contract),
        )
        for tname, fn in suite:
            ts = time.perf_counter()
            try:
                tres = fn()
                tres["wall_s"] = time.perf_counter() - ts
                summary["tests"][tname] = tres
                leaked_total += int(tres.get("blinding_leaked_data", 0))
                print(f"[PASS] {tname} ({tres['wall_s']:.2f}s)", flush=True)
            except Exception as exc:
                all_ok = False
                if tname == "test_01_blinding_injection_12_cases":
                    leaked_total += 1
                summary["tests"][tname] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": time.perf_counter() - ts}
                print(f"[FAIL] {tname}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    if args.real_soa:
        ts = time.perf_counter()
        try:
            rres = run_real_soa_validation(args.soa_dir, args.calib)
            rres["wall_s"] = time.perf_counter() - ts
            summary["real_soa_validation"] = rres
            leaked_total += int(rres.get("blinding_leaked_data", 0))
            if not rres.get("passed", False):
                all_ok = False
            print(f"[PASS] real_soa_validation ({rres['wall_s']:.2f}s)", flush=True)
        except Exception as exc:
            all_ok = False
            leaked_total += 1
            summary["real_soa_validation"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": time.perf_counter() - ts}
            print(f"[FAIL] real_soa_validation: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    summary["blinding_leaked_data"] = int(leaked_total)
    summary["all_passed"] = all_ok
    summary["total_wall_s"] = time.perf_counter() - t0

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
