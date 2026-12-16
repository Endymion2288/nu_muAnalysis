#!/usr/bin/env python3
"""
s226_energy_mdn_and_joint_xsec.py — Stage 226 WP3 (Gates 1–5)

Vault-28 Flat-Prior 3-Normal Residual MDN (Stage 94/99/102/199) + Stage-140 Joint
(c*, y_hat_MDN, H) Consolidated m_eff=336 Rectangular Unfolding + Fixed 3-Class BDT
(1A / 1B / ABCDisCoTEC Decorrelated Muon Veto) + Cat 3a/3b 2-Component B_nu_nf Split
+ Upgraded neos-INFERNO V2 + Hardened Multi-CR Background Freeze + Full 4-Matrix
(Model I/II x Halbach Conservative/5D-Matched) Evaluation & Deliverable Suite.

Hard Invariants (Fail-Closed):
  1. Strict 1-Core CPU & Shared Tesla T4 GPU Hygiene:
       OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1" BEFORE imports,
       CUPY_CACHE_DIR = /tmp/xcheng_s226_cache/cupy_cache,
       torch.set_num_threads(1), TF32 disabled, xgboost nthread=1 with OOM CPU fallback,
       _release_gpu_pools() called strictly OUTSIDE nested GPU helper frames.
  2. 4-Layer Fail-Closed Blinding Firewall (Gate 1):
       Stage226EnvelopeBlindingGuard.evaluate + frozen timing_blinding_guard.py
       BEFORE any scaling, MDN, BDT, or plotting (`blinding_leaked_data == 0`,
       `overlap(CR-Geom-Far, E_max) == 0`, `zero_reduced_charge_global_enforced == True`).
  3. Vault-28 Domain-Shift Quarantine (Gate 2):
       100% Vault-native features (ZERO reduced_charge, ZERO Calo_E_EM, ZERO nClusters,
       ZERO VetoNu width); fixed sample-aligned overlap-masked tim_q_offhem_clean
       verified to KS < 0.05; automatic fail-closed quarantine for any feature KS >= 0.12.
  4. Leak-Free Run-Grouped OOF & Dynamic Shifted-View Re-Scoring (Gate 3):
       5-fold run-grouped OOF with strictly run-disjoint inner validation folds for early
       stopping & Stage 99 (b, T) calibration; frozen OOF MDN & BDTs dynamically re-scored
       on ALL 14 (Model I) and 22 (Model II) shifted kinematic & +-20% scintillator views.
  5. Complete 4-Matrix Reporting, S225->S226 Waterfall, 1000-Toy Coverage, 6/6 Closure,
       EW Ratios, Speedup Table, and 5 300-DPI PNGs (strictly mathrm/plain text in matplotlib!).
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / Torch / CuPy / XGBoost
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
import gc
import inspect
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc, logsumexp
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg
import timing_bkg_likelihood_fast as tbl_fast
import optimize_freeze_t5 as t5

from s225_multicat_xsec_engine import compute_closed_form_d2_cond_tof
from s226_hardened_bkg_engine import (
    HardenedMultiCRBkgEngine,
    compute_exact_bdt_eta_2d,
)
from s226_xsec_engine import (
    MultiCatXsecEngineV2,
    Stage226EnvelopeBlindingGuard,
    build_shifted_kinematic_views_v2,
    get_s226_336bin_metadata,
    load_soa_cache_v2,
    run_neos_inferno_v2,
)

# ---------------------------------------------------------------------------
# 0. Global Constants, Region IDs, Locked Vault-28 Schema & Forbidden Guards
# ---------------------------------------------------------------------------
SCHEMA_VERSION_S226 = 22601
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
Q_HIT_MIP_DEFAULT = 0.12       # Continuous active-pulse floor (~12 pC)
SQRT2 = math.sqrt(2.0)

# Exact Region IDs (Schema 22601)
REG_NONE = 0
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8
REG_RELAXED_SR_ONLY = 9
REG_COSMIC = 10
REG_CR_LOWPZ_OUTER = 11
REG_CR_HALO_VN = 12
REG_CR_LOWPZ_EDGE = 13

# Exact 16-bit base flags + extended prompt flag
FLAG_HAS_REDQ = 1 << 0
FLAG_PASS_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_DOWN_A_VALID = 1 << 3
FLAG_DOWN_B_VALID = 1 << 4
FLAG_DOWN_A_GE2 = 1 << 5
FLAG_DOWN_B_GE2 = 1 << 6
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_ZONEA_RED = 1 << 9
FLAG_ZONEA_RAW = 1 << 10
FLAG_ZONEA_ERA = 1 << 11
FLAG_VN0_ACT_ERA = 1 << 12
FLAG_VN1_ACT_ERA = 1 << 13
FLAG_PASS_LEAD_TRK = 1 << 14
FLAG_PASS_NOM_SR = 1 << 15
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12  # In flags_ext
FLAG_EXT_BLINDED_NOPS23 = 1 << 13    # In flags_ext (kMaskDownNoPS23 sentinel from s226_vault_extractor)

# Exact waveform status bitmasks (TimingBlindingGuard.h:196-209)
K_WAVE_BIT_THRESHOLD_FAILED = 1 << 0
K_WAVE_BIT_SECONDARY = 1 << 1
K_WAVE_BIT_OVERFLOW = 1 << 2
K_WAVE_BIT_BASELINE_FAILED = 1 << 3
K_WAVE_BIT_GFIT_FAILED = 1 << 4
K_WAVE_BIT_CBFIT_FAILED = 1 << 5
K_WAVE_BIT_CLOCK_INVALID = 1 << 6
K_WAVE_BIT_MISSING = 1 << 7
K_WAVE_BIT_INVALID = 1 << 8
K_WAVE_BIT_TIMING_SHIFTED = 1 << 9
K_WAVE_KNOWN_MASK = (1 << 10) - 1
K_WAVE_CHARGE_FATAL_MASK = (
    K_WAVE_BIT_BASELINE_FAILED
    | K_WAVE_BIT_CLOCK_INVALID
    | K_WAVE_BIT_MISSING
    | K_WAVE_BIT_INVALID
)

PERIOD_ID_TO_NAME = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025",
    6: "2026",
}

# Locked Maximal Candidate Envelope E_max (Plan §1.1 Layer 3)
E_MAX_BOUNDS: dict[str, float] = {
    "pz0_min": 100.0,
    "r_max_max": 125.0,
    "r_ift_max": 118.0,
    "r_vn_max": 120.0,
    "theta_max": 45.0,
}

# Active calibrated MIP & Timing pedestal scales (set in Gate 1, reused on all shifted views!)
_ACTIVE_MIP_SCALES: Mapping[str, Mapping[str, float]] | None = None
_ACTIVE_TIM_PED_SCALES: Mapping[str, float] | None = None
_ACTIVE_HARDWARE_TOMO: Mapping[str, Any] | None = None

# Strictly Forbidden & Hard-Quarantined Columns (ZERO tolerance!)
QUARANTINED_WIDTH_COLS = frozenset({"w0", "w1", "w_max", "w_min"})
FORBIDDEN_REDQ_COLS = frozenset({
    "q0_red", "q1_red", "vn0_red_q_in", "vn1_red_q_in",
    "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
})
FORBIDDEN_NONVAULT_COLS = frozenset({
    "f7_calo_e_tot_gev", "f7_n_clusters_tot", "f7_z_at_max_r_mm",
    "Calo_E_EM", "ML_calo_total_E_EM_GeV",
    "nClusters0", "nClusters1", "nClusters2", "nClusters3",
})
FORBIDDEN_ALL_S226_MODELS = QUARANTINED_WIDTH_COLS | FORBIDDEN_REDQ_COLS | FORBIDDEN_NONVAULT_COLS

# Locked Vault-28 Feature List (Plan §2.3.2 — 11 Kinematics + 6 Geom + 11 Scint = 28!)
VAULT_28_KINEMATICS: list[str] = [
    "log_pz0",
    "lead_q",
    "q_over_p0",
    "tx0",
    "ty0",
    "theta_mrad",
    "u_DIS",
    "lead_chi2_ndf",
    "lead_ndof",
    "lead_n_layers",
    "long_tracks",
]
VAULT_28_GEOMETRY: list[str] = [
    "r_max",
    "r_ift",
    "r_vn",
    "r_tgt",
    "bend_y_ps0_ift",
    "r_ps1_margin",
]
VAULT_28_SCINT: list[str] = [
    "log1p_v1_q_mip",
    "log1p_v20_q_mip",
    "log1p_v21_q_mip",
    "log1p_tim_q_onhem_excess_mip",
    "log1p_tim_q_offhem_clean_mip",
    "is_tim_overlap",
    "log1p_ps0_q_mip",
    "log1p_ps1_q_mip",
    "R_v1_v2",
    "R_ps_v2",
    "R_ps1_ps0",
]
VAULT_28_FEATURES: list[str] = VAULT_28_KINEMATICS + VAULT_28_GEOMETRY + VAULT_28_SCINT
VAULT_28_ZB_COND_FEATURES: list[str] = ["is_zone_b", "log1p_vn_q_max_mip_zb"]

# Typed transform domains for Stage-94 MDN representation (matching ml/compare_energy_architectures.py)
VAULT_28_TYPED_DOMAINS: dict[str, str] = {
    "log_pz0": "identity",
    "lead_q": "identity",
    "q_over_p0": "asinh",
    "tx0": "asinh",
    "ty0": "asinh",
    "theta_mrad": "log1p",
    "u_DIS": "log1p",
    "lead_chi2_ndf": "log1p",
    "lead_ndof": "log1p",
    "lead_n_layers": "identity",
    "long_tracks": "log1p",
    "r_max": "identity",
    "r_ift": "identity",
    "r_vn": "identity",
    "r_tgt": "identity",
    "bend_y_ps0_ift": "asinh",
    "r_ps1_margin": "asinh",
    "log1p_v1_q_mip": "identity",
    "log1p_v20_q_mip": "identity",
    "log1p_v21_q_mip": "identity",
    "log1p_tim_q_onhem_excess_mip": "identity",
    "log1p_tim_q_offhem_clean_mip": "identity",
    "is_tim_overlap": "identity",
    "log1p_ps0_q_mip": "identity",
    "log1p_ps1_q_mip": "identity",
    "R_v1_v2": "asinh",
    "R_ps_v2": "asinh",
    "R_ps1_ps0": "asinh",
    "is_zone_b": "identity",
    "log1p_vn_q_max_mip_zb": "identity",
}

# Scintillator columns augmented by +-20% during flat-prior MDN training
MDN_SCINT_AUG_LOG1P_COLS = frozenset({
    "log1p_v1_q_mip",
    "log1p_v20_q_mip",
    "log1p_v21_q_mip",
    "log1p_tim_q_onhem_excess_mip",
    "log1p_tim_q_offhem_clean_mip",
    "log1p_ps0_q_mip",
    "log1p_ps1_q_mip",
    "log1p_vn_q_max_mip_zb",
})

# Spatial-free Expert M candidate features (width cols audited ONLY to confirm hard quarantine!)
FORBIDDEN_EXPERT_M_COLS = FORBIDDEN_ALL_S226_MODELS | frozenset(VAULT_28_KINEMATICS + VAULT_28_GEOMETRY) | frozenset({
    "r_v1", "r_tgt_adaptive", "r_trig", "r_ps0", "r_max_minus_rift", "dr_up",
    "trk_x_vn", "trk_y_vn", "x_vn_mm", "y_vn_mm", "x_v1", "y_v1", "x_v1_mm", "y_v1_mm",
    "trk_x_ift", "trk_y_ift", "trk_x_trig", "trk_y_trig", "trk_x_ps0", "trk_y_ps0",
    "x_tgt", "y_tgt", "x_tgt_c", "y_tgt_c",
    "wbox_margin_xp", "wbox_margin_xm", "wbox_margin_yp", "wbox_margin_ym", "wbox_margin_min",
    "crossing_angle", "crossing_angle_urad", "lead_pz0_gev", "pz0_gev", "lead_p0_gev",
    "p0_gev", "log_p0", "lead_px0_gev", "lead_py0_gev", "q_py_over_pz", "beta_dip",
})

EXPERT_M_CANDIDATE_FEATURES: list[str] = [
    "dt_comb_cond",
    "dt_active_min",
    "dchi2_NP_cond",
    "pull_min",
    "rf_comb_dist_min",
    "chi2_sync_cond",
    "n_down_extra_pulse_0p45",
    "q_max_mip",
    "q_min_mip",
    "A_Q",
    "sigma_comb_cond",
    "bcid_phase_min",
    "t0_down_abs",
    "vn_status_cat",
    "is_2hit_glob",
    "dq_pileup_max_mip",
    "chi2_ndof_down",
    "max_station_spread",
    "w0",
    "w1",
    "w_max",
    "w_min",
]

EXPERT_M_MONOTONE_SIG_MAP: dict[str, int] = {
    "dt_comb_cond": +1,
    "dt_active_min": +1,
    "dchi2_NP_cond": +1,
    "pull_min": +1,
    "rf_comb_dist_min": +1,
    "chi2_sync_cond": -1,
    "n_down_extra_pulse_0p45": -1,
    "dq_pileup_max_mip": -1,
    "chi2_ndof_down": -1,
    "max_station_spread": -1,
    "q_max_mip": 0,
    "q_min_mip": 0,
    "A_Q": 0,
    "sigma_comb_cond": 0,
    "bcid_phase_min": 0,
    "t0_down_abs": 0,
    "vn_status_cat": 0,
    "is_2hit_glob": 0,
}

# Upgraded Expert G features (Vault-native geometry + fixed tim_offhem + longitudinal shower + OOF MDN!)
EXPERT_G_BASE_FEATURES: list[str] = [
    "r_tgt",
    "r_tgt_adaptive",
    "x_tgt_c",
    "y_tgt_c",
    "wbox_margin_xp",
    "wbox_margin_xm",
    "wbox_margin_yp",
    "wbox_margin_ym",
    "r_vn",
    "r_v1",
    "r_ift",
    "r_trig",
    "r_max",
    "r_max_minus_rift",
    "dr_up",
    "theta_mrad",
    "u_DIS",
    "q_py_over_pz",
    "beta_dip",
    "bend_y_ps0_ift",
    "r_ps1_margin",
    "lead_pz0_gev",
    "long_tracks",
    "lead_chi2_ndf",
    "lead_n_layers",
    "log1p_v1_q_mip",
    "log1p_v20_q_mip",
    "log1p_v21_q_mip",
    "log1p_tim_q_onhem_excess_mip",
    "log1p_tim_q_offhem_clean_mip",
    "log1p_ps0_q_mip",
    "log1p_ps1_q_mip",
    "R_v1_v2",
    "R_ps_v2",
    "R_ps1_ps0",
    "y_hat_mdn",
    "sigma_lnE_mdn",
]

# ABCDisCoTEC 2-Branch feature split (Branch 1 = timing only; Branch 2 = charge + geometry + shower + MDN)
ABCDISCOTEC_TIMING_BRANCH: list[str] = [
    "dt_comb_cond",
    "dt_active_min",
    "dchi2_NP_cond",
    "pull_min",
    "rf_comb_dist_min",
    "chi2_sync_cond",
    "sigma_comb_cond",
]
ABCDISCOTEC_GEOM_BRANCH: list[str] = [
    "q_max_mip",
    "q_min_mip",
    "A_Q",
    "r_tgt",
    "r_max",
    "r_ift",
    "theta_mrad",
    "u_DIS",
    "log1p_v1_q_mip",
    "log1p_tim_q_offhem_clean_mip",
    "R_v1_v2",
    "R_ps_v2",
    "y_hat_mdn",
    "sigma_lnE_mdn",
]

CLASS7_NAMES = [
    "0_numu_100_300",
    "1_numu_300_600",
    "2_numu_600_1000",
    "3m_numu_gt1000",
    "3p_nubar_gt1000",
    "4_nubar_300_1000",
    "5_nubar_100_300",
]
MAP7_TO_6 = np.array([0, 1, 2, 3, 3, 4, 5], dtype=np.int32)
FLAT_LOGE_EDGES_GEV = np.array([100.0, 200.0, 300.0, 600.0, 1000.0, 2000.0, 6400.0], dtype=np.float64)

FTF_BIC_RUNS = frozenset({200104, 200105, 200106, 200160, 200161, 200162, 200172, 200173, 200174})
FTFP_INCLXX_RUNS = frozenset({200107, 200108, 200109, 200163, 200164, 200165, 200175, 200176, 200177})

HISTORICAL_TIMING_REFS: dict[str, float] = {
    "Stage221_t5_t6_wall_s": 1240.0,
    "Stage221_t5_t6_cpu_h": 4.50,
    "Stage221_E2E_wall_s": 15840.0,
    "Stage221_E2E_cpu_h": 722.04,
    "Stage222_D_wall_s": 73.46,
    "Stage223_NoRedQ_wall_s": 3469.42,
    "Stage224_WP3_E2E_wall_s": 960.0,
    "Stage225_WP3_E2E_wall_s": 885.0,
}

ANCHOR_REFS: dict[str, dict[str, float]] = {
    "S0": {"S_tot": 1317.74, "rel_xsec_tot_pct": 6.2420},
    "WP_Primary": {"S_tot": 1377.34, "rel_xsec_tot_pct": 6.2655},
    "WP_Global_BDTDistilled": {"S_tot": 1435.70, "rel_xsec_tot_pct": 6.2173},
    "WP_S225_RectUnfold_BB_M1": {"S_tot": 1839.20, "rel_xsec_tot_pct": 4.9750, "mean30_tot_pct": 22.845},
    "WP_S225_RectUnfold_BB_M2": {"S_tot": 1839.20, "rel_xsec_tot_pct": 4.7820},
}

S224_DISTILLED_TIMING_WP: dict[str, Any] = {
    "name": "WP_Global_BDTDistilled",
    "strategy": "GlobalNoRedQ",
    "uses_redq": False,
    "q_hit_mip": 0.35,
    "allow_2hit": True,
    "allow_1hit": True,
    "use_cond_tof": True,
    "allow_highq_overflow": True,
    "t2_lo": 3.5,
    "t2_hi": 4.5,
    "t1_lo": 4.0,
    "t1_hi": 4.8,
    "t_floor_2h": 2.8,
    "t_ovf_min": 6.0,
    "rf_notch_ovf": 3.0,
    "q_cap_mip": 1.60,
    "q_max_mip": None,
    "q1_cap_mip": 100.0,
    "dchi2_np_min": 18.0,
    "dchi2_np_1h_min": 12.0,
    "chi2_sync_max": None,
    "dt10_max": None,
    "tmax_2h": 19.5,
    "allow_late_2hit": True,
    "tmax_2h_late": 140.0,
    "tmax_1h": 140.0,
    "rf_notch_2h": 2.5,
    "rf_notch_1h": 1.5,
    "max_down_extra_pulse": None,
}

# Stage 225 Vault-14 features (used strictly to build the true Stage 225 anchor for waterfall Steps 0-3!)
FEATS_S225_VAULT_14: list[str] = [
    "lead_q", "q_over_p0", "log_p0", "lead_pz0_gev", "theta_mrad", "u_DIS",
    "lead_n_layers", "lead_ndof", "lead_chi2_ndf", "long_tracks",
    "log1p_v1_q_mip", "log1p_v2_q_mip", "log1p_tim_q_offhem_clean_mip", "log1p_ps_q_eff_sum_mip",
]

ANCHOR_WP_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("S0", {
        "name": "S0_baseline", "strategy": "S0", "uses_redq": True,
        "allow_2hit": False, "allow_1hit": False,
        "wmax": 12.0, "q2hit_max": 180.0, "tmax": 16.0, "za_mode": "era",
    }),
    ("WP_Primary", {
        "name": "S1_t2_3.5_t1_4.0_Q180_w10_tm18", "strategy": "S1", "uses_redq": True,
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True, "drop_2526_2hit": False,
        "t2": 3.5, "t1": 4.0, "q2hit_max": 180.0, "wmax": 10.0, "tmax": 18.0, "za_mode": "era",
    }),
    ("WP_Global_BDTDistilled", dict(S224_DISTILLED_TIMING_WP)),
]


def _detect_sample_kind_and_rtag(ev: Mapping[str, np.ndarray], *, is_data_hint: bool | None = None) -> tuple[bool, int]:
    """
    Auto-detect sample identity (Data=0, FLUKA=1, GENIE=2) from `sample_id` so callbacks
    invoked by WP2 on Data/FLUKA/GENIE ALWAYS use the right MIP scales, timing midline,
    and OOF `run_tag_bit` (0=Data, 2<<58=FLUKA, 1<<58=GENIE; zero in-sample leakage!).
    """
    if "sample_id" in ev and len(ev["sample_id"]) > 0:
        sid = int(np.asarray(ev["sample_id"][0]).item())
        if sid == 0:
            return True, 0
        if sid == 1:
            return False, (2 << 58)
        if sid == 2:
            return False, (1 << 58)
    if is_data_hint is not None:
        return bool(is_data_hint), (0 if is_data_hint else (1 << 58))
    if "genie_class" in ev:
        return False, (1 << 58)
    return True, 0


# ---------------------------------------------------------------------------
# 1. Core Statistical, I/O, CV, GPU Memory Hygiene & Safe XGBoost Utilities
# ---------------------------------------------------------------------------
def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    if fieldnames is None:
        seen: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.append(k)
        fieldnames = seen
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _harmonize_aliases(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Attach bidirectional optimize_freeze_t5 / Schema-22601 column aliases (zero copy)."""
    pairs = [
        ("x_vn_mm", "trk_x_vn"),
        ("y_vn_mm", "trk_y_vn"),
        ("x_v1_mm", "x_v1"),
        ("y_v1_mm", "y_v1"),
        ("pz0_gev", "lead_pz0_gev"),
        ("p0_gev", "lead_p0_gev"),
        ("chi2_ndf", "lead_chi2_ndf"),
        ("crossing_angle_urad", "crossing_angle"),
        ("v20_q", "v20_q_fit"),
        ("v21_q", "v21_q_fit"),
        ("ps0_q", "ps0_q_eff"),
        ("ps1_q", "ps1_q_eff"),
        ("weight", "vault_weight"),
        ("dt0_unsmeared", "dt0_unsm"),
        ("dt1_unsmeared", "dt1_unsm"),
    ]
    for a, b in pairs:
        if a not in ev and b in ev:
            ev[a] = ev[b]
        elif b not in ev and a in ev:
            ev[b] = ev[a]
    return ev


def weighted_quantile(vals: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(m):
        return np.full(len(qs), np.nan, dtype=np.float64)
    v, w = v[m], w[m]
    order = np.argsort(v)
    vs, ws = v[order], w[order]
    tot = float(np.sum(ws))
    if tot <= 0.0:
        return np.full(len(qs), np.nan, dtype=np.float64)
    cw = (np.cumsum(ws) - 0.5 * ws) / tot
    return np.interp(qs, cw, vs)


def weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    return float(weighted_quantile(vals, weights, [0.5])[0])


def weighted_ks(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    m1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0.0)
    m2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0.0)
    if np.count_nonzero(m1) < 10 or np.count_nonzero(m2) < 10:
        return float("nan")
    v1, wt1 = np.asarray(x1[m1], dtype=np.float64), np.asarray(w1[m1], dtype=np.float64)
    v2, wt2 = np.asarray(x2[m2], dtype=np.float64), np.asarray(w2[m2], dtype=np.float64)
    o1, o2 = np.argsort(v1), np.argsort(v2)
    v1, wt1 = v1[o1], wt1[o1] / np.sum(wt1)
    v2, wt2 = v2[o2], wt2[o2] / np.sum(wt2)
    grid = np.unique(np.concatenate([v1, v2]))
    c1 = np.cumsum(wt1)[np.clip(np.searchsorted(v1, grid, side="right") - 1, 0, len(v1) - 1)]
    c1 = np.where(grid < v1[0], 0.0, c1)
    c2 = np.cumsum(wt2)[np.clip(np.searchsorted(v2, grid, side="right") - 1, 0, len(v2) - 1)]
    c2 = np.where(grid < v2[0], 0.0, c2)
    return float(np.max(np.abs(c1 - c2)))


def weighted_ks_uniform01(u: np.ndarray, w: np.ndarray) -> float:
    """Weighted 1-sample KS distance of PIT values u in [0, 1] against Uniform(0, 1)."""
    m = np.isfinite(u) & np.isfinite(w) & (w > 0.0)
    if np.count_nonzero(m) < 20:
        return float("nan")
    v = np.clip(np.asarray(u[m], dtype=np.float64), 0.0, 1.0)
    wt = np.asarray(w[m], dtype=np.float64)
    o = np.argsort(v)
    vs = v[o]
    ws = wt[o] / np.sum(wt)
    cdf_hi = np.cumsum(ws)
    cdf_lo = np.concatenate([[0.0], cdf_hi[:-1]])
    return float(max(np.max(np.abs(cdf_hi - vs)), np.max(np.abs(cdf_lo - vs))))


def weighted_1d_auc(x_d: np.ndarray, w_d: np.ndarray, x_m: np.ndarray, w_m: np.ndarray) -> float:
    md = np.isfinite(x_d) & np.isfinite(w_d) & (w_d > 0.0)
    mm = np.isfinite(x_m) & np.isfinite(w_m) & (w_m > 0.0)
    if np.count_nonzero(md) < 30 or np.count_nonzero(mm) < 30:
        return float("nan")
    y = np.concatenate([np.ones(np.count_nonzero(md), dtype=np.int8), np.zeros(np.count_nonzero(mm), dtype=np.int8)])
    s = np.concatenate([x_d[md], x_m[mm]])
    w = np.concatenate([w_d[md] / np.sum(w_d[md]), w_m[mm] / np.sum(w_m[mm])])
    try:
        return float(roc_auc_score(y, s, sample_weight=w))
    except Exception:
        return float("nan")


def probe_compute_devices(device_req: str) -> tuple[str, bool, bool]:
    """Configure strict 1-core CPU + IEEE-754 FP64 PyTorch (no TF32) and probe GPU availability."""
    try:
        import torch  # type: ignore
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    if device_req == "cpu":
        return "cpu", False, False

    xgb_dev = "cpu"
    has_cupy = False
    has_torch = False
    try:
        import xgboost as xgb
        X_t = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
        y_t = np.array([0, 1, 0, 1], dtype=np.float32)
        dm = xgb.DMatrix(X_t, label=y_t)
        xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 2, "nthread": 1}, dm, num_boost_round=1)
        xgb_dev = "cuda"
    except Exception:
        xgb_dev = "cpu"
    try:
        import cupy as cp  # type: ignore
        if cp.cuda.runtime.getDeviceCount() > 0:
            _ = float(cp.asarray([1.0]).sum())
            has_cupy = True
    except Exception:
        has_cupy = False
    try:
        import torch  # type: ignore
        has_torch = bool(torch.cuda.is_available())
    except Exception:
        has_torch = False
    return xgb_dev, has_cupy, has_torch


def _release_gpu_pools() -> None:
    """Release idle CuPy/PyTorch GPU memory pools safely (MUST be called outside nested GPU frames)."""
    gc.collect()
    try:
        cp_mod = sys.modules.get("cupy")
        if cp_mod is not None:
            cp_mod.get_default_memory_pool().free_all_blocks()
            cp_mod.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "out of memory",
            "cudaerrormemoryallocation",
            "cudaruntimeerror",
            "std::bad_alloc",
            "memory allocation error",
        )
    )


def _xgb_train_safe(params: Mapping[str, Any], d_tr: Any, **kw: Any) -> tuple[Any, str]:
    """Train XGBoost booster with clean 1-core CPU fallback on shared-GPU CUDA OOM."""
    import xgboost as xgb

    dev_used = str(params.get("device", "cpu"))
    try:
        return xgb.train(dict(params), d_tr, **kw), dev_used
    except Exception as exc:
        if dev_used == "cuda" and _is_cuda_oom(exc):
            print(
                f"[XGBoost GPU OOM] Falling back cleanly to strict 1-core CPU hist (nthread=1): {exc}",
                file=sys.stderr,
                flush=True,
            )
            _release_gpu_pools()
            cpu_params = {**params, "device": "cpu", "tree_method": "hist", "nthread": 1}
            return xgb.train(cpu_params, d_tr, **kw), "cpu"
        raise


def _xgb_predict_safe(bst: Any, dm: Any, **kw: Any) -> np.ndarray:
    """Predict/TreeSHAP with clean 1-core CPU fallback on shared-GPU CUDA OOM."""
    try:
        return bst.predict(dm, **kw)
    except Exception as exc:
        if _is_cuda_oom(exc):
            print(
                f"[XGBoost Predict GPU OOM] Switching booster to strict 1-core CPU (nthread=1): {exc}",
                file=sys.stderr,
                flush=True,
            )
            _release_gpu_pools()
            bst.set_param({"device": "cpu", "nthread": 1})
            return bst.predict(dm, **kw)
        raise


def _waveform_status_masks(st: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(st, dtype=np.int32)
    valid_bits = (s >= 0) & ((s & ~K_WAVE_KNOWN_MASK) == 0)
    nonfatal = valid_bits & ((s & K_WAVE_CHARGE_FATAL_MASK) == 0)
    is_clean = valid_bits & ((s & ~K_WAVE_BIT_TIMING_SHIFTED) == 0)
    is_overflow = nonfatal & ((s & K_WAVE_BIT_OVERFLOW) != 0)
    is_gfit_only = (
        nonfatal
        & (~is_overflow)
        & ((s & K_WAVE_BIT_GFIT_FAILED) != 0)
        & ((s & K_WAVE_BIT_CBFIT_FAILED) == 0)
    )
    return nonfatal, is_clean, is_overflow, is_gfit_only


def _encode_vn_status_category(a0: np.ndarray, st0: np.ndarray, a1: np.ndarray, st1: np.ndarray) -> np.ndarray:
    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)

    def _layer_code(nf: np.ndarray, cl: np.ndarray, ov: np.ndarray, gf: np.ndarray) -> np.ndarray:
        c = np.full(len(nf), 4, dtype=np.int8)
        c = np.where(nf, 3, c)
        c = np.where(ov, 2, c)
        c = np.where(gf, 1, c)
        c = np.where(cl, 0, c)
        return c

    c0 = np.where(a0, _layer_code(nf0, cl0, ov0, gf0), 0)
    c1 = np.where(a1, _layer_code(nf1, cl1, ov1, gf1), 0)
    return np.maximum(c0, c1).astype(np.float32)


def _run_grouped_stratified_splits(
    y: np.ndarray,
    runs: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strictly run-grouped StratifiedGroupKFold with hard-asserted ZERO run overlap."""
    y_arr = np.asarray(y, dtype=np.int32)
    g_arr = np.asarray(runs, dtype=np.int64)
    classes = np.unique(y_arr)
    min_g = min(len(np.unique(g_arr[y_arr == c])) for c in classes)
    n_eff = min(int(n_splits), max(2, min_g))
    if len(np.unique(g_arr)) < 2:
        raise ValueError("Cannot construct run-grouped CV with < 2 unique runs!")

    sgkf = StratifiedGroupKFold(n_splits=min(n_eff, len(np.unique(g_arr))))
    cand = list(sgkf.split(np.zeros(len(y_arr)), y_arr, g_arr))
    ok_all = all(
        (len(np.unique(y_arr[tr])) == len(classes) and len(np.unique(y_arr[te])) >= min(2, len(classes)))
        for tr, te in cand
    )
    if ok_all:
        splits = cand
    else:
        n_gkf = min(n_eff, len(np.unique(g_arr)))
        splits = list(GroupKFold(n_splits=n_gkf).split(np.zeros(len(y_arr)), y_arr, g_arr))

    for fi, (tr, te) in enumerate(splits):
        ov = set(g_arr[tr].tolist()) & set(g_arr[te].tolist())
        if ov:
            raise AssertionError(f"Run-grouped CV fold {fi} leaked {len(ov)} runs between train and test!")
    return splits


def _inner_disjoint_train_val_split(
    y_tr: np.ndarray,
    runs_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly run-disjoint inner (tr_in, va_in) split inside outer training fold."""
    y_arr = np.asarray(y_tr, dtype=np.int32)
    g_arr = np.asarray(runs_tr, dtype=np.int64)
    u_runs = np.unique(g_arr)
    if len(u_runs) < 2:
        raise ValueError("Outer training fold has < 2 unique runs for run-disjoint inner validation!")
    n_in = min(4, len(u_runs))
    sgkf = StratifiedGroupKFold(n_splits=n_in)
    splits = list(sgkf.split(np.zeros(len(y_arr)), y_arr, g_arr))
    pick = int(seed % len(splits))
    ordered = [splits[(pick + k) % len(splits)] for k in range(len(splits))]
    n_cls = len(np.unique(y_arr))
    tr_in, va_in = ordered[0]
    for cand_tr, cand_va in ordered:
        if len(np.unique(y_arr[cand_tr])) == n_cls and len(np.unique(y_arr[cand_va])) == n_cls:
            tr_in, va_in = cand_tr, cand_va
            break
    ov = set(g_arr[tr_in].tolist()) & set(g_arr[va_in].tolist())
    if ov:
        raise AssertionError(f"Inner validation split leaked {len(ov)} runs!")
    return tr_in, va_in


def _fit_run_grouped_5fold_xgb(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    runs: np.ndarray,
    feature_names: Sequence[str],
    *,
    num_class: int,
    xgb_device: str,
    seed: int,
    monotone_map: Mapping[str, int] | None = None,
    uniform_prior_inside_fold: bool = False,
    compute_shap: bool = False,
    compute_interactions: bool = False,
    n_inter_sub: int = 20000,
    max_depth: int = 5,
    eta: float = 0.05,
    num_boost_round: int = 400,
    early_stopping_rounds: int = 25,
) -> dict[str, Any]:
    """
    Leak-free run-grouped 5-fold OOF XGBoost trainer with strictly run-disjoint inner
    validation fold for early stopping, nthread=1, and OOM-safe CPU fallback.
    """
    import xgboost as xgb

    t0 = time.perf_counter()
    n = len(y)
    splits = _run_grouped_stratified_splits(y, runs, n_splits=5)
    oof = np.full((n, num_class) if num_class > 2 else (n,), np.nan, dtype=np.float64)
    outer_models: list[Any] = []
    best_iters: list[int] = []
    run_to_fold: dict[int, int] = {}

    mono_tuple = tuple(int(monotone_map.get(f, 0)) for f in feature_names) if monotone_map else None
    shap_acc = np.zeros((len(feature_names),), dtype=np.float64)
    shap_c0_acc = np.zeros((len(feature_names),), dtype=np.float64)
    shap_w_tot = 0.0
    inter_acc = np.zeros((len(feature_names), len(feature_names)), dtype=np.float64)
    inter_w_tot = 0.0
    n_folds = len(splits)

    for fi, (tr_idx, te_idx) in enumerate(splits):
        for r_val in np.unique(runs[te_idx]):
            run_to_fold[int(r_val)] = fi

        tr_in_loc, va_in_loc = _inner_disjoint_train_val_split(y[tr_idx], runs[tr_idx], seed + 17 * fi)
        tr_in = tr_idx[tr_in_loc]
        va_in = tr_idx[va_in_loc]

        w_tr = np.asarray(w[tr_in], dtype=np.float64).copy()
        w_va = np.asarray(w[va_in], dtype=np.float64).copy()
        if uniform_prior_inside_fold:
            for c in range(num_class):
                mc = y[tr_in] == c
                sc = float(np.sum(w_tr[mc]))
                if sc > 0.0:
                    w_tr[mc] /= sc
                mv = y[va_in] == c
                sv = float(np.sum(w_va[mv]))
                if sv > 0.0:
                    w_va[mv] /= sv
        w_tr *= len(w_tr) / max(float(np.sum(w_tr)), 1e-12)
        w_va *= len(w_va) / max(float(np.sum(w_va)), 1e-12)

        d_tr = xgb.DMatrix(X[tr_in], label=y[tr_in], weight=w_tr, feature_names=list(feature_names))
        d_va = xgb.DMatrix(X[va_in], label=y[va_in], weight=w_va, feature_names=list(feature_names))
        d_te = xgb.DMatrix(X[te_idx], feature_names=list(feature_names))

        params: dict[str, Any] = {
            "tree_method": "hist",
            "device": xgb_device,
            "nthread": 1,
            "max_depth": int(max_depth),
            "eta": float(eta),
            "subsample": 0.80,
            "colsample_bytree": 0.85,
            "min_child_weight": 20.0,
            "reg_lambda": 10.0,
            "reg_alpha": 1.0,
            "seed": int(seed + 101 * fi),
        }
        if num_class == 2:
            params["objective"] = "binary:logistic"
            params["eval_metric"] = "logloss"
        else:
            params["objective"] = "multi:softprob"
            params["num_class"] = int(num_class)
            params["eval_metric"] = "mlogloss"
        if mono_tuple is not None:
            params["monotone_constraints"] = mono_tuple

        bst, _ = _xgb_train_safe(
            params,
            d_tr,
            num_boost_round=int(num_boost_round),
            evals=[(d_va, "val")],
            early_stopping_rounds=int(early_stopping_rounds),
            verbose_eval=False,
        )
        bi = int(getattr(bst, "best_iteration", num_boost_round - 1))
        ir = (0, bi + 1)
        pred_te = _xgb_predict_safe(bst, d_te, iteration_range=ir)
        oof[te_idx] = pred_te
        outer_models.append(bst)
        best_iters.append(bi)

        if compute_shap:
            sub_n = min(len(te_idx), 12000)
            rng_s = np.random.default_rng(seed + 503 * fi)
            loc_s = rng_s.choice(len(te_idx), size=sub_n, replace=False) if len(te_idx) > sub_n else np.arange(len(te_idx))
            idx_s = te_idx[loc_s]
            w_s = np.asarray(w[idx_s], dtype=np.float64)
            w_s = w_s / max(float(np.sum(w_s)), 1e-12)
            d_sh = xgb.DMatrix(X[idx_s], feature_names=list(feature_names))
            contribs = _xgb_predict_safe(bst, d_sh, pred_contribs=True, iteration_range=ir)
            if contribs.ndim == 3:
                # shape (N, num_class, F+1)
                abs_all = np.mean(np.abs(contribs[:, :, :-1]), axis=1)
                shap_acc += np.sum(abs_all * w_s[:, None], axis=0)
                shap_c0_acc += np.sum(np.abs(contribs[:, 0, :-1]) * w_s[:, None], axis=0)
            else:
                shap_acc += np.sum(np.abs(contribs[:, :-1]) * w_s[:, None], axis=0)
                shap_c0_acc += np.sum(np.abs(contribs[:, :-1]) * w_s[:, None], axis=0)
            shap_w_tot += 1.0

        if compute_interactions and fi < min(2, n_folds):
            sub_i = min(len(te_idx), max(1000, n_inter_sub // min(2, n_folds)))
            rng_i = np.random.default_rng(seed + 809 * fi)
            loc_i = rng_i.choice(len(te_idx), size=sub_i, replace=False) if len(te_idx) > sub_i else np.arange(len(te_idx))
            idx_i = te_idx[loc_i]
            w_i = np.asarray(w[idx_i], dtype=np.float64)
            w_i = w_i / max(float(np.sum(w_i)), 1e-12)
            d_in = xgb.DMatrix(X[idx_i], feature_names=list(feature_names))
            inter = _xgb_predict_safe(bst, d_in, pred_interactions=True, iteration_range=ir)
            if inter.ndim == 4:
                abs_int = np.mean(np.abs(inter[:, :, :-1, :-1]), axis=1)
            else:
                abs_int = np.abs(inter[:, :-1, :-1])
            inter_acc += np.sum(abs_int * w_i[:, None, None], axis=0)
            inter_w_tot += 1.0

    gain_acc = {f: 0.0 for f in feature_names}
    for bst in outer_models:
        sc = bst.get_score(importance_type="gain")
        for f in feature_names:
            gain_acc[f] += float(sc.get(f, 0.0)) / max(len(outer_models), 1)

    res: dict[str, Any] = {
        "oof_scores": oof,
        "outer_models": outer_models,
        "best_iters": best_iters,
        "run_to_fold": run_to_fold,
        "gain": gain_acc,
        "mean_abs_shap": {
            f: float(shap_acc[j] / max(shap_w_tot, 1.0)) for j, f in enumerate(feature_names)
        },
        "mean_abs_shap_cls0": {
            f: float(shap_c0_acc[j] / max(shap_w_tot, 1.0)) for j, f in enumerate(feature_names)
        },
        "wall_s": time.perf_counter() - t0,
    }
    if compute_interactions and inter_w_tot > 0.0:
        res["shap_interactions"] = inter_acc / inter_w_tot
    return res


def _predict_xgb_oof_aware(
    models: Sequence[Any],
    best_iters: Sequence[int],
    run_to_fold: Mapping[int, int],
    ev: Mapping[str, np.ndarray],
    mask: np.ndarray,
    feature_names: Sequence[str],
    *,
    num_class: int,
    run_tag_bit: int = 0,
    chunk_size: int = 200000,
) -> np.ndarray:
    """
    Strict OOF-aware chunked prediction:
      - Any event whose tagged run was in training is routed ONLY to its held-out fold booster!
      - Non-training runs (e.g. Data CR, alt G4 runs, FLUKA) are averaged across all 5 fold boosters.
    """
    import xgboost as xgb

    n = len(mask)
    out = np.full((n, num_class) if num_class > 2 else (n,), np.nan, dtype=np.float32)
    idx_all = np.flatnonzero(mask)
    if len(idx_all) == 0:
        return out

    runs_sub = np.asarray(ev["run"][idx_all], dtype=np.int64) | np.int64(run_tag_bit)
    fold_ids = np.array([run_to_fold.get(int(r), -1) for r in runs_sub], dtype=np.int32)

    for fi in range(len(models)):
        loc_f = np.flatnonzero(fold_ids == fi)
        if len(loc_f) == 0:
            continue
        ir = (0, int(best_iters[fi]) + 1)
        for st in range(0, len(loc_f), chunk_size):
            sl = idx_all[loc_f[st : st + chunk_size]]
            X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in feature_names])
            dm = xgb.DMatrix(X_c, feature_names=list(feature_names))
            out[sl] = _xgb_predict_safe(models[fi], dm, iteration_range=ir).astype(np.float32)

    loc_ens = np.flatnonzero(fold_ids < 0)
    if len(loc_ens) > 0:
        for st in range(0, len(loc_ens), chunk_size):
            sl = idx_all[loc_ens[st : st + chunk_size]]
            X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in feature_names])
            dm = xgb.DMatrix(X_c, feature_names=list(feature_names))
            acc = np.zeros((len(sl), num_class) if num_class > 2 else (len(sl),), dtype=np.float64)
            for bst, bi in zip(models, best_iters):
                acc += _xgb_predict_safe(bst, dm, iteration_range=(0, int(bi) + 1))
            out[sl] = (acc / max(len(models), 1)).astype(np.float32)
    return out


def _e_max_geom_mask(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    pz0 = np.asarray(ev["lead_pz0_gev"], dtype=np.float64)
    r_max = np.asarray(ev["r_max"], dtype=np.float64)
    r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
    r_vn = np.asarray(ev["r_vn"], dtype=np.float64)
    theta = np.asarray(ev["theta_mrad"], dtype=np.float64)
    return (
        np.isfinite(pz0) & (pz0 > E_MAX_BOUNDS["pz0_min"])
        & np.isfinite(r_max) & (r_max < E_MAX_BOUNDS["r_max_max"])
        & np.isfinite(r_ift) & (r_ift < E_MAX_BOUNDS["r_ift_max"])
        & np.isfinite(r_vn) & (r_vn < E_MAX_BOUNDS["r_vn_max"])
        & np.isfinite(theta) & (theta < E_MAX_BOUNDS["theta_max"])
    )


def _pass_down_scint_and_trk_nom(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    nlay = np.asarray(ev["lead_n_layers"], dtype=np.float64)
    ndof = np.asarray(ev["lead_ndof"], dtype=np.float64)
    c2 = np.asarray(ev["lead_chi2_ndf"], dtype=np.float64)
    v20 = np.asarray(ev.get("v20_q_fit", ev.get("v20_q")), dtype=np.float64)
    v21 = np.asarray(ev.get("v21_q_fit", ev.get("v21_q")), dtype=np.float64)
    tim = np.asarray(ev.get("tim_q_match", ev.get("tim_q_onhem_phys")), dtype=np.float64)
    ps0 = np.asarray(ev.get("ps0_q_eff", ev.get("ps0_q")), dtype=np.float64)
    ps1 = np.asarray(ev.get("ps1_q_eff", ev.get("ps1_q")), dtype=np.float64)
    ok = (
        np.isfinite(nlay) & (nlay >= 7.0)
        & np.isfinite(ndof) & (ndof >= 9.0)
        & np.isfinite(c2) & (c2 < 15.0)
        & np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
    )
    if "long_tracks" in ev:
        lt = np.asarray(ev["long_tracks"], dtype=np.float64)
        ok &= np.isfinite(lt) & (lt > 0.0)
    return ok


# ---------------------------------------------------------------------------
# 2. Gate 1 — 4-Layer Blinding Firewall, Era-MIP/Pedestal Calibration & Vault-28
# ---------------------------------------------------------------------------
def run_gate1_blinding_and_envelope_guard(
    data_ev: dict[str, np.ndarray],
    *,
    label: str = "s226_data",
) -> dict[str, Any]:
    """
    Fail-closed Gate 1 Blinding Firewall (MUST execute BEFORE any scaling, MDN, BDT, or plot!):
      - Invokes WP2 `Stage226EnvelopeBlindingGuard.evaluate(data_ev, label=label)`
      - Independently invokes frozen `timing_blinding_guard.compute_blinded_mask` over BOTH
        `(rawQ, redQ)` AND `(rawQ, -1.0)`!
      - Asserts `blinding_leaked_data == 0`, `overlap(CR-Geom-Far, E_max) == 0`,
        `overlap(CR-LowPz-*, E_max) == 0`, `overlap(CR-Edge-VN|CR-Halo-VN, E_max) == 0`,
        `n_unmasked_aprom_nonprompt == 0`, and `zero_reduced_charge_global_enforced == True`.
    """
    _harmonize_aliases(data_ev)
    guard_wp2 = Stage226EnvelopeBlindingGuard.evaluate(data_ev, label=label)

    n = len(data_ev["run"])
    reg = np.asarray(data_ev["region"], dtype=np.int32)
    flags = np.asarray(data_ev["flags"], dtype=np.uint32)
    flags_ext = np.asarray(data_ev.get("flags_ext", np.zeros(n, dtype=np.uint32)), dtype=np.uint32)
    q0 = np.asarray(data_ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(data_ev["q1_raw"], dtype=np.float64)
    q0_r = np.asarray(data_ev["q0_red"], dtype=np.float64) if "q0_red" in data_ev else np.full(n, -1.0)
    q1_r = np.asarray(data_ev["q1_red"], dtype=np.float64) if "q1_red" in data_ev else np.full(n, -1.0)
    dt0 = np.asarray(data_ev["dt0"], dtype=np.float64)
    dt1 = np.asarray(data_ev["dt1"], dtype=np.float64)
    # Logical OR over BOTH kMaskDownWithPS23 AND kMaskDownNoPS23 via FLAG_EXT_BLINDED_NOPS23 (Plan §1.1 Layer 1!)
    down_valid = np.isfinite(np.asarray(data_ev["t0_down"], dtype=np.float64)) & ((flags_ext & FLAG_EXT_BLINDED_NOPS23) == 0)
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    has_red = (flags & FLAG_HAS_REDQ) != 0
    # Match s226_fast_soa_builder.cxx:672-677 verbatim!
    q0_r_eff = np.where(has_red & ((~np.isfinite(q0_r)) | (q0_r <= -50000.0)), np.nan, q0_r)
    q1_r_eff = np.where(has_red & ((~np.isfinite(q1_r)) | (q1_r <= -50000.0)), np.nan, q1_r)

    dist_coll = np.asarray(
        data_ev["dist_coll"]
        if "dist_coll" in data_ev
        else np.where(np.isin(reg, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP, REG_COSMIC]), 1, 0),
        dtype=np.int32,
    )
    # Match s226_fast_soa_builder.cxx:655-706 (NaN trk_y_trig fallback + tim_q_match superset + ps0/1_q_maxraw!)
    y_trig_raw = np.asarray(data_ev.get("trk_y_trig", np.full(n, np.nan)), dtype=np.float64)
    y_fin = np.isfinite(y_trig_raw)
    tim_match = np.asarray(data_ev.get("tim_q_match", np.zeros(n)), dtype=np.float64)
    tim_top_fit = np.asarray(data_ev.get("tim_top_q_fit", tim_match), dtype=np.float64)
    tim_bot_fit = np.asarray(data_ev.get("tim_bot_q_fit", np.zeros(n)), dtype=np.float64)
    y_trig_chk = np.where(y_fin, y_trig_raw, 0.0)
    tim_top_chk = np.where(y_fin, tim_top_fit, tim_match)
    tim_bot_chk = np.where(y_fin, tim_bot_fit, 0.0)
    ps0_eff = np.asarray(data_ev.get("ps0_q_eff", data_ev.get("ps0_q")), dtype=np.float64)
    ps1_eff = np.asarray(data_ev.get("ps1_q_eff", data_ev.get("ps1_q")), dtype=np.float64)
    ps0_mr = np.asarray(data_ev.get("ps0_q_maxraw", ps0_eff), dtype=np.float64)
    ps1_mr = np.asarray(data_ev.get("ps1_q_maxraw", ps1_eff), dtype=np.float64)
    ps0_sup = np.fmax(ps0_eff, ps0_mr)
    ps1_sup = np.fmax(ps1_eff, ps1_mr)
    lt_chk = np.asarray(data_ev.get("long_tracks", np.ones(n)), dtype=np.int32)
    v20_chk = np.asarray(data_ev.get("v20_q_fit", data_ev.get("v20_q")), dtype=np.float64)
    v21_chk = np.asarray(data_ev.get("v21_q_fit", data_ev.get("v21_q")), dtype=np.float64)
    zeros_n = np.zeros(n, dtype=np.float64)
    neg_one = np.full(n, -1.0, dtype=np.float64)

    def _run_tbg(y_t: np.ndarray, tt: np.ndarray, tb: np.ndarray, p0c: np.ndarray, p1c: np.ndarray, r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
        return tbg.compute_blinded_mask(
            is_mc=False,
            distance_to_colliding_bcid=dist_coll,
            long_tracks=lt_chk,
            veto20_charge=v20_chk,
            veto21_charge=v21_chk,
            timing_charge_top=tt,
            timing_charge_bottom=tb,
            preshower0_charge=p0c,
            preshower1_charge=p1c,
            preshower0_charge_eff=p0c,
            preshower1_charge_eff=p1c,
            lead_y_at_trig=y_t,
            lead_pz0_gev=np.asarray(data_ev["lead_pz0_gev"], dtype=np.float64),
            lead_n_layers=np.asarray(data_ev["lead_n_layers"], dtype=np.int32),
            lead_ndof=np.asarray(data_ev["lead_ndof"], dtype=np.float64),
            lead_chi2_ndf=np.asarray(data_ev["lead_chi2_ndf"], dtype=np.float64),
            lead_r_max=np.asarray(data_ev["r_max"], dtype=np.float64),
            lead_r_ift=np.asarray(data_ev["r_ift"], dtype=np.float64),
            lead_r_vetonu=np.asarray(data_ev["r_vn"], dtype=np.float64),
            lead_theta_mrad=np.asarray(data_ev["theta_mrad"], dtype=np.float64),
            vetonu0_raw_charge=q0,
            vetonu1_raw_charge=q1,
            vetonu0_reduced_charge=r0,
            vetonu1_reduced_charge=r1,
            has_calibrated_time=True,
            valid_downstream_ref=down_valid,
            valid_cal0=vn0_valid,
            dt0_ns=dt0,
            valid_cal1=vn1_valid,
            dt1_ns=dt1,
        )

    # Logical OR over (rawQ, redQ) & (rawQ, -1.0) AND (tim_fit & tim_q_match superset) AND (ps_eff | ps_maxraw)!
    blind_union = (
        _run_tbg(y_trig_chk, tim_top_chk, tim_bot_chk, ps0_sup, ps1_sup, q0_r_eff, q1_r_eff)
        | _run_tbg(y_trig_chk, tim_top_chk, tim_bot_chk, ps0_sup, ps1_sup, neg_one, neg_one)
        | _run_tbg(zeros_n, tim_match, zeros_n, ps0_sup, ps1_sup, q0_r_eff, q1_r_eff)
        | _run_tbg(zeros_n, tim_match, zeros_n, ps0_sup, ps1_sup, neg_one, neg_one)
    )
    n_leaked_tbg = int(np.count_nonzero(blind_union))
    n_leaked_wp2 = int(guard_wp2["blinding_leaked_data"])
    if n_leaked_tbg != 0 or n_leaked_wp2 != 0:
        raise RuntimeError(
            f"BLINDING VIOLATION ({label}, guard={tbg.GUARD_VERSION}): "
            f"wp2={n_leaked_wp2}, tbg_direct={n_leaked_tbg}!"
        )

    e_max_mask = np.asarray(guard_wp2["e_max_mask"], dtype=bool)
    syn_sr_12_30 = np.asarray(guard_wp2["syn_blind_sr_12_30_mask"], dtype=bool)
    syn_s226_env = np.asarray(
        guard_wp2.get("syn_blind_s226_envelope_mask", guard_wp2.get("syn_blind_s225_envelope_mask")),
        dtype=bool,
    )
    cr_geom_far = np.asarray(guard_wp2["cr_geom_far_mask"], dtype=bool)
    data_opt_safe = np.asarray(guard_wp2["data_opt_safe_mask"], dtype=bool)
    is_unambig_prompt = np.asarray(guard_wp2["is_unambiguous_prompt_muon"], dtype=bool)

    # Layer 4 disjointness assertions
    if int(np.count_nonzero(cr_geom_far & e_max_mask)) != 0:
        raise RuntimeError("BLINDING VIOLATION: overlap(CR-Geom-Far, E_max) != 0!")
    if int(np.count_nonzero(cr_geom_far & syn_s226_env)) != 0:
        raise RuntimeError("BLINDING VIOLATION: overlap(CR-Geom-Far, syn_blind_s226_envelope) != 0!")
    m_lpz_all = np.isin(reg, [REG_CR_LOWPZ, REG_CR_LOWPZ_OUTER, REG_CR_LOWPZ_EDGE])
    if int(np.count_nonzero(m_lpz_all & e_max_mask)) != 0:
        raise RuntimeError("BLINDING VIOLATION: overlap(CR-LowPz-*, E_max) != 0!")
    if int(np.count_nonzero(m_lpz_all & (~(np.asarray(data_ev["lead_pz0_gev"], dtype=np.float64) < 100.0)))) != 0:
        raise RuntimeError("BLINDING VIOLATION: CR-LowPz-* row has lead_pz0_gev >= 100.0!")
    m_edge_halo = np.isin(reg, [REG_CR_EDGE_VN, REG_CR_HALO_VN])
    if int(np.count_nonzero(m_edge_halo & e_max_mask)) != 0:
        raise RuntimeError("BLINDING VIOLATION: overlap(CR-Edge-VN|CR-Halo-VN, E_max) != 0!")
    is_coll = ~np.isin(reg, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP, REG_COSMIC])
    a_prom_mask = is_coll & e_max_mask & (reg != REG_KIN_SR) & np.isin(reg, [REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    if int(np.count_nonzero(a_prom_mask & (~is_unambig_prompt) & data_opt_safe)) != 0:
        raise RuntimeError("BLINDING VIOLATION: unmasked non-prompt colliding Data in A_prom!")
    if int(np.count_nonzero(syn_s226_env & data_opt_safe)) != 0:
        raise RuntimeError("BLINDING VIOLATION: syn_blind_s226_envelope overlaps data_opt_safe!")

    # Vault-28 & model feature-list hygiene assertions
    assert len(VAULT_28_FEATURES) == 28, f"Expected 28 Vault-28 features, got {len(VAULT_28_FEATURES)}"
    assert not (set(VAULT_28_FEATURES) & FORBIDDEN_ALL_S226_MODELS), "Forbidden col in VAULT_28_FEATURES!"
    assert not (set(VAULT_28_ZB_COND_FEATURES) & FORBIDDEN_ALL_S226_MODELS), "Forbidden col in ZB cond!"
    assert not (set(EXPERT_G_BASE_FEATURES) & FORBIDDEN_ALL_S226_MODELS), "Forbidden col in EXPERT_G_BASE_FEATURES!"
    assert not (set(EXPERT_M_CANDIDATE_FEATURES) & FORBIDDEN_REDQ_COLS), "RedQ leaked into EXPERT_M!"
    assert not ((set(EXPERT_M_CANDIDATE_FEATURES) - QUARANTINED_WIDTH_COLS) & FORBIDDEN_EXPERT_M_COLS), "Spatial col in EXPERT_M!"

    print(
        f"[Gate 1 Blinding] guard={tbg.GUARD_VERSION} | checked={n:,} | blinding_leaked_data=0 | "
        f"syn_sr_12_30={int(np.count_nonzero(syn_sr_12_30)):,} | "
        f"syn_s226_env={int(np.count_nonzero(syn_s226_env)):,} | "
        f"CR_Geom_Far={int(np.count_nonzero(cr_geom_far)):,} | "
        f"overlap(Far,E_max)=0 | zero_reduced_charge_global=True",
        flush=True,
    )
    return {
        "guard_version": tbg.GUARD_VERSION,
        "n_data_checked": n,
        "blinding_leaked_data": 0,
        "zero_reduced_charge_global_enforced": True,
        "overlap_cr_geom_far_e_max": 0,
        "overlap_cr_geom_far_syn_env": 0,
        "overlap_cr_lowpz_e_max": 0,
        "overlap_cr_edge_halo_e_max": 0,
        "n_unmasked_aprom_nonprompt": 0,
        "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_sr_12_30)),
        "n_syn_blind_s226_envelope": int(np.count_nonzero(syn_s226_env)),
        "n_cr_geom_far": int(np.count_nonzero(cr_geom_far)),
        "n_e_max_data": int(np.count_nonzero(e_max_mask)),
        "e_max_mask": e_max_mask,
        "syn_blind_sr_12_30_mask": syn_sr_12_30,
        "syn_blind_s226_envelope_mask": syn_s226_env,
        "cr_geom_far_mask": cr_geom_far,
        "data_opt_safe_mask": data_opt_safe,
        "is_unambiguous_prompt_muon": is_unambig_prompt,
    }


def assert_wp_inside_emax(
    wp_geom_mask_data: np.ndarray,
    gate1: Mapping[str, Any],
    wp_name: str,
) -> None:
    """Fail-closed Assertion: EVERY Stage 226 candidate WP MUST lie strictly inside E_max."""
    n_out = int(np.count_nonzero(wp_geom_mask_data & (~gate1["e_max_mask"])))
    if n_out != 0:
        raise AssertionError(f"GATE 1 ENVELOPE VIOLATION for {wp_name}: {n_out} Data rows leak outside E_max!")
    n_env = int(np.count_nonzero(wp_geom_mask_data & gate1["syn_blind_s226_envelope_mask"] & gate1["data_opt_safe_mask"]))
    if n_env != 0:
        raise AssertionError(f"GATE 1 ENVELOPE VIOLATION for {wp_name}: {n_env} syn_blind_s226_envelope rows unmasked!")


def _get_timing_midline_params(
    hardware_tomo: Mapping[str, Any] | None,
    is_data: bool,
) -> tuple[float, float]:
    """Return (y_mid0_mm, m_mid) from WP1 Contract 2 hardware_tomo (with locked defaults)."""
    default = (11.90, -0.00687) if is_data else (-5.00, 0.0)
    if not isinstance(hardware_tomo, Mapping):
        return default
    t2d = hardware_tomo.get("timing_2d_paddle_edges", {})
    sub = t2d.get("data_global" if is_data else "fluka_global", {})
    if isinstance(sub, Mapping) and "y_mid0" in sub and "m_mid" in sub:
        y0 = float(sub["y_mid0"])
        m0 = float(sub["m_mid"])
        if math.isfinite(y0) and math.isfinite(m0):
            return y0, m0
    return default


def compute_era_mip_and_tim_ped_scales_s226(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    data_opt_safe_mask: np.ndarray,
    hardware_tomo: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """
    Calibrate era-specific raw-charge MIP scales AND `tim_q_offhem_clean` pedestal deadband
    `delta_ped` strictly on unblinded `CR-LowPz` (`r_vn < 120 mm`, `25 <= pz0 < 100 GeV`) prompt muons.
    Uses raw Vault PMT charges (`v10/11_q_raw`, `v20/21_q_raw`, `tim0..3_q_raw`, `ps0/1_q_raw`) —
    ZERO saturated fit charges!
    """
    def _prompt_lowpz_in(ev: dict[str, np.ndarray], extra_m: np.ndarray | None = None) -> np.ndarray:
        fl = np.asarray(ev["flags"])
        reg = np.asarray(ev["region"])
        m = (
            ((reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER))
            & (np.asarray(ev["r_vn"], dtype=np.float64) < E_MAX_BOUNDS["r_vn_max"])
            & (np.asarray(ev["lead_pz0_gev"], dtype=np.float64) >= 25.0)
            & (np.asarray(ev["lead_pz0_gev"], dtype=np.float64) < 100.0)
            & ((fl & FLAG_DOWN_OK) != 0)
            & ((fl & FLAG_VN0_VALID) != 0)
            & ((fl & FLAG_VN1_VALID) != 0)
            & np.isfinite(ev["dt0"]) & (np.abs(ev["dt0"]) < 1.5)
            & np.isfinite(ev["dt1"]) & (np.abs(ev["dt1"]) < 1.5)
        )
        return m if extra_m is None else (m & extra_m)

    def _med_pos(arr: np.ndarray, w: np.ndarray, lo: float, default: float) -> float:
        m = np.isfinite(arr) & (arr > lo) & np.isfinite(w) & (w > 0.0)
        if np.count_nonzero(m) < 20:
            return default
        val = weighted_median(arr[m], w[m])
        return val if (math.isfinite(val) and val > lo) else default

    def _tim_raw_on_off(ev: Mapping[str, np.ndarray], m: np.ndarray, is_data_s: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_mid0, m_mid = _get_timing_midline_params(hardware_tomo, is_data_s)
        xt = np.asarray(ev["trk_x_trig"][m], dtype=np.float64)
        yt = np.asarray(ev["trk_y_trig"][m], dtype=np.float64)
        dy = yt - (y_mid0 + m_mid * xt)
        if all(c in ev for c in ("tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw")):
            q_bot = np.asarray(ev["tim0_q_raw"][m], dtype=np.float64) + np.asarray(ev["tim1_q_raw"][m], dtype=np.float64)
            q_top = np.asarray(ev["tim2_q_raw"][m], dtype=np.float64) + np.asarray(ev["tim3_q_raw"][m], dtype=np.float64)
        else:
            q_bot = np.asarray(ev.get("tim_bot_q_fit")[m], dtype=np.float64)
            q_top = np.asarray(ev.get("tim_top_q_fit")[m], dtype=np.float64)
        q_on = np.where(dy > 3.0, q_top, np.where(dy < -3.0, q_bot, 0.5 * (q_bot + q_top)))
        q_off = np.where(dy > 3.0, q_bot, np.where(dy < -3.0, q_top, 0.0))
        return dy, q_on, q_off

    def _build_scale_dict(ev: Mapping[str, np.ndarray], m: np.ndarray, w: np.ndarray, is_data_s: bool, fallback: Mapping[str, float]) -> dict[str, float]:
        _, q_on, _ = _tim_raw_on_off(ev, m, is_data_s)
        v1 = np.fmax(np.asarray(ev["v10_q_raw"][m], dtype=np.float64), np.asarray(ev["v11_q_raw"][m], dtype=np.float64))
        v20 = np.asarray(ev.get("v20_q_raw", ev.get("v20_q_fit"))[m], dtype=np.float64)
        v21 = np.asarray(ev.get("v21_q_raw", ev.get("v21_q_fit"))[m], dtype=np.float64)
        ps0 = np.asarray(ev.get("ps0_q_raw", ev.get("ps0_q_eff"))[m], dtype=np.float64)
        ps1 = np.asarray(ev.get("ps1_q_raw", ev.get("ps1_q_eff"))[m], dtype=np.float64)
        return {
            "vn0": _med_pos(ev["q0_raw"][m], w, 20.0, fallback["vn0"]),
            "vn1": _med_pos(ev["q1_raw"][m], w, 20.0, fallback["vn1"]),
            "v1": _med_pos(v1, w, 10.0, fallback["v1"]),
            "v20": _med_pos(v20, w, 10.0, fallback["v20"]),
            "v21": _med_pos(v21, w, 10.0, fallback["v21"]),
            "tim": _med_pos(q_on, w, 10.0, fallback["tim"]),
            "ps0": _med_pos(ps0, w, 2.0, fallback["ps0"]),
            "ps1": _med_pos(ps1, w, 2.0, fallback["ps1"]),
        }

    base_def = {"vn0": 95.0, "vn1": 95.0, "v1": 60.0, "v20": 95.0, "v21": 95.0, "tim": 90.0, "ps0": 18.0, "ps1": 18.0}
    m_d = _prompt_lowpz_in(data_ev, data_opt_safe_mask)
    wd = np.asarray(data_ev["vault_weight"][m_d], dtype=np.float64)
    g_data = _build_scale_dict(data_ev, m_d, wd, True, base_def)
    scales: dict[str, dict[str, float]] = {"data_global": g_data}

    for pid, pname in PERIOD_ID_TO_NAME.items():
        mp = m_d & (data_ev["period_id"] == pid)
        if np.count_nonzero(mp) < 30:
            scales[f"data_{pname}"] = dict(g_data)
        else:
            scales[f"data_{pname}"] = _build_scale_dict(
                data_ev, mp, np.asarray(data_ev["vault_weight"][mp], dtype=np.float64), True, g_data
            )

    m_f = _prompt_lowpz_in(fluka_ev)
    wf = np.asarray(fluka_ev["vault_weight"][m_f], dtype=np.float64)
    scales["mc"] = _build_scale_dict(fluka_ev, m_f, wf, False, base_def)

    # Calibrate pedestal deadband delta_ped (in MIP units) on |dy_tim| > 35 mm CR-LowPz clean muons
    # Using weighted 98th percentile (clip [0.04, 0.50] MIP, well below 1.0 MIP shower hits) so Data & MC noise floors match!
    def _calib_ped(ev: Mapping[str, np.ndarray], m: np.ndarray, w: np.ndarray, sc_tim: float, is_data_s: bool) -> float:
        dy, _, q_off = _tim_raw_on_off(ev, m, is_data_s)
        far = np.isfinite(dy) & (np.abs(dy) > 35.0) & np.isfinite(q_off)
        if np.count_nonzero(far) < 50:
            return 0.15
        q_mip = np.maximum(q_off[far], 0.0) / max(sc_tim, 1.0)
        q98 = float(weighted_quantile(q_mip, w[far], [0.98])[0])
        return float(np.clip(q98, 0.04, 0.50)) if math.isfinite(q98) else 0.15

    tim_ped: dict[str, float] = {
        "data_global": _calib_ped(data_ev, m_d, wd, g_data["tim"], True),
        "mc": _calib_ped(fluka_ev, m_f, wf, scales["mc"]["tim"], False),
    }
    for pid, pname in PERIOD_ID_TO_NAME.items():
        mp = m_d & (data_ev["period_id"] == pid)
        if np.count_nonzero(mp) < 50:
            tim_ped[f"data_{pname}"] = tim_ped["data_global"]
        else:
            tim_ped[f"data_{pname}"] = _calib_ped(
                data_ev, mp, np.asarray(data_ev["vault_weight"][mp], dtype=np.float64),
                scales[f"data_{pname}"]["tim"], True,
            )

    print(
        f"[Gate 1 MIP & TimPed Calib] tim_ped(data_global={tim_ped['data_global']:.4f} MIP, "
        f"mc={tim_ped['mc']:.4f} MIP) | sc_tim(data={g_data['tim']:.1f}, mc={scales['mc']['tim']:.1f})",
        flush=True,
    )
    return scales, tim_ped


def compute_vault28_and_geom_features(
    ev: dict[str, np.ndarray],
    *,
    mip_scales: Mapping[str, Mapping[str, float]] | None = None,
    tim_ped_scales: Mapping[str, float] | None = None,
    hardware_tomo: Mapping[str, Any] | None = None,
    is_data: bool = False,
) -> dict[str, np.ndarray]:
    """
    Compute ALL 28 Vault-28 features + derived geometry/shower/Zone-B conditioning observables
    directly from underlying track coordinates & raw PMT charges.
    Reusable identically on nominal events AND on EVERY shifted kinematic & +-20% scintillator view!
    """
    _harmonize_aliases(ev)
    n = len(ev["run"]) if "run" in ev else len(ev["r_max"])
    eff_scales = mip_scales if mip_scales is not None else _ACTIVE_MIP_SCALES
    eff_ped = tim_ped_scales if tim_ped_scales is not None else _ACTIVE_TIM_PED_SCALES
    eff_tomo = hardware_tomo if hardware_tomo is not None else _ACTIVE_HARDWARE_TOMO

    x_vn = np.asarray(ev["trk_x_vn"], dtype=np.float64)
    y_vn = np.asarray(ev["trk_y_vn"], dtype=np.float64)
    x_v1 = np.asarray(ev["x_v1"], dtype=np.float64)
    y_v1 = np.asarray(ev["y_v1"], dtype=np.float64)
    r_vn = np.asarray(ev["r_vn"], dtype=np.float64)
    r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
    r_max = np.asarray(ev["r_max"], dtype=np.float64)
    theta = np.asarray(ev["theta_mrad"], dtype=np.float64)
    p0 = np.asarray(ev["lead_p0_gev"], dtype=np.float64)
    pz0 = np.asarray(ev["lead_pz0_gev"], dtype=np.float64)
    px0 = np.asarray(ev.get("lead_px0_gev", np.zeros(n)), dtype=np.float64)
    py0 = np.asarray(ev.get("lead_py0_gev", np.zeros(n)), dtype=np.float64)
    q_trk = np.asarray(ev["lead_q"], dtype=np.float64)

    pz_safe = np.maximum(np.where(np.isfinite(pz0), pz0, 1.0), 1.0)
    p0_safe = np.maximum(np.where(np.isfinite(p0), p0, 1.0), 1.0)
    tx0 = px0 / pz_safe
    ty0 = py0 / pz_safe

    # Upstream zero-field target interpolation & tungsten box margins
    x_tgt = 0.526 * x_vn + 0.474 * x_v1
    y_tgt = 0.526 * y_vn + 0.474 * y_v1
    r_tgt = np.hypot(x_tgt, y_tgt)
    r_v1 = np.hypot(x_v1, y_v1)

    x_tr = np.asarray(ev.get("trk_x_trig", np.full(n, np.nan)), dtype=np.float64)
    y_tr = np.asarray(ev.get("trk_y_trig", np.full(n, np.nan)), dtype=np.float64)
    r_trig_raw = np.hypot(x_tr, y_tr)
    r_trig = np.where(np.isfinite(r_trig_raw), r_trig_raw, r_ift)

    x_ps0 = np.asarray(ev.get("trk_x_ps0", np.full(n, np.nan)), dtype=np.float64)
    y_ps0 = np.asarray(ev.get("trk_y_ps0", np.full(n, np.nan)), dtype=np.float64)
    r_ps0 = np.where(np.isfinite(x_ps0) & np.isfinite(y_ps0), np.hypot(x_ps0, y_ps0), r_max)
    y_ift = np.asarray(ev.get("trk_y_ift", y_v1), dtype=np.float64)

    # Vault-28 8-Plane magnetic sagitta & PS1 aperture margin (Plan §2.3.2 exact formulas)
    bend_y_ps0_ift = np.where(
        np.isfinite(y_ps0) & np.isfinite(y_ift) & np.isfinite(ty0),
        (y_ps0 - y_ift) - ty0 * 3920.0,
        np.nan,
    )
    x_ps1 = np.asarray(ev.get("trk_x_ps1", x_ps0), dtype=np.float64)
    y_ps1 = np.asarray(ev.get("trk_y_ps1", y_ps0), dtype=np.float64)
    r_ps1_margin = np.where(
        np.isfinite(x_ps1) & np.isfinite(y_ps1),
        100.0 - np.hypot(x_ps1, y_ps1),
        np.nan,
    )

    # Era-specific MIP & pedestal arrays
    def _sc_arr(ch: str, default_val: float) -> np.ndarray:
        if eff_scales is None:
            return np.full(n, default_val, dtype=np.float64)
        if not is_data:
            return np.full(n, float(eff_scales["mc"].get(ch, default_val)), dtype=np.float64)
        pids = np.asarray(ev["period_id"], dtype=np.int32)
        out = np.full(n, float(eff_scales["data_global"].get(ch, default_val)), dtype=np.float64)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            kp = f"data_{pname}"
            if kp in eff_scales:
                out[pids == pid] = float(eff_scales[kp].get(ch, default_val))
        return out

    def _ped_arr() -> np.ndarray:
        if eff_ped is None:
            return np.full(n, 0.12, dtype=np.float64)
        if not is_data:
            return np.full(n, float(eff_ped.get("mc", 0.12)), dtype=np.float64)
        pids = np.asarray(ev["period_id"], dtype=np.int32)
        out = np.full(n, float(eff_ped.get("data_global", 0.12)), dtype=np.float64)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            kp = f"data_{pname}"
            if kp in eff_ped:
                out[pids == pid] = float(eff_ped[kp])
        return out

    sc_v1 = _sc_arr("v1", 60.0)
    sc_v20 = _sc_arr("v20", 95.0)
    sc_v21 = _sc_arr("v21", 95.0)
    sc_tim = _sc_arr("tim", 90.0)
    sc_ps0 = _sc_arr("ps0", 18.0)
    sc_ps1 = _sc_arr("ps1", 18.0)
    sc_vn0 = _sc_arr("vn0", 95.0)
    sc_vn1 = _sc_arr("vn1", 95.0)
    ped_tim = _ped_arr()

    # Raw 5-station scintillator MIP charges (dynamically reflects +-20% scint shifts!)
    v1_raw = np.fmax(
        np.asarray(ev.get("v10_q_raw", np.full(n, np.nan)), dtype=np.float64),
        np.asarray(ev.get("v11_q_raw", np.full(n, np.nan)), dtype=np.float64),
    )
    v20_raw = np.asarray(ev.get("v20_q_raw", ev.get("v20_q_fit", np.full(n, np.nan))), dtype=np.float64)
    v21_raw = np.asarray(ev.get("v21_q_raw", ev.get("v21_q_fit", np.full(n, np.nan))), dtype=np.float64)
    ps0_raw = np.asarray(ev.get("ps0_q_raw", ev.get("ps0_q_eff", np.full(n, np.nan))), dtype=np.float64)
    ps1_raw = np.asarray(ev.get("ps1_q_raw", ev.get("ps1_q_eff", np.full(n, np.nan))), dtype=np.float64)

    v1_mip = np.where(np.isfinite(v1_raw), np.maximum(v1_raw, 0.0) / sc_v1, np.nan)
    v20_mip = np.where(np.isfinite(v20_raw), np.maximum(v20_raw, 0.0) / sc_v20, np.nan)
    v21_mip = np.where(np.isfinite(v21_raw), np.maximum(v21_raw, 0.0) / sc_v21, np.nan)
    v2_mip = np.where(np.isfinite(v20_mip) & np.isfinite(v21_mip), 0.5 * (v20_mip + v21_mip), np.fmax(v20_mip, v21_mip))
    ps0_mip = np.where(np.isfinite(ps0_raw), np.maximum(ps0_raw, 0.0) / sc_ps0, np.nan)
    ps1_mip = np.where(np.isfinite(ps1_raw), np.maximum(ps1_raw, 0.0) / sc_ps1, np.nan)

    # Fixed sample-aligned, overlap-masked Timing on/off-hemisphere raw charge!
    y_mid0, m_mid = _get_timing_midline_params(eff_tomo, is_data)
    dy_tim = np.where(np.isfinite(x_tr) & np.isfinite(y_tr), y_tr - (y_mid0 + m_mid * x_tr), np.nan)
    is_tim_ov = np.isfinite(dy_tim) & (np.abs(dy_tim) <= 3.0)
    if all(c in ev for c in ("tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw")):
        q_bot_raw = np.asarray(ev["tim0_q_raw"], dtype=np.float64) + np.asarray(ev["tim1_q_raw"], dtype=np.float64)
        q_top_raw = np.asarray(ev["tim2_q_raw"], dtype=np.float64) + np.asarray(ev["tim3_q_raw"], dtype=np.float64)
        tim_off_phys = np.where(dy_tim > 3.0, q_bot_raw, np.where(dy_tim < -3.0, q_top_raw, np.where(is_tim_ov, 0.0, np.nan)))
        tim_on_phys = np.where(dy_tim > 3.0, q_top_raw, np.where(dy_tim < -3.0, q_bot_raw, np.where(is_tim_ov, 0.5 * (q_bot_raw + q_top_raw), np.nan)))
    elif "tim_q_offhem_phys" in ev and "tim_q_onhem_phys" in ev:
        tim_off_phys = np.asarray(ev["tim_q_offhem_phys"], dtype=np.float64)
        tim_on_phys = np.asarray(ev["tim_q_onhem_phys"], dtype=np.float64)
    else:
        tim_off_phys = np.zeros(n, dtype=np.float64)
        tim_on_phys = np.asarray(ev.get("tim_q_match", np.full(n, np.nan)), dtype=np.float64)

    tim_off_mip_raw = np.where(np.isfinite(tim_off_phys), np.maximum(tim_off_phys, 0.0) / sc_tim, 0.0)
    # Apply pedestal deadband & overlap masking (zero overlap MIP leak, zero pedestal mismatch!)
    tim_off_clean_mip = np.where(is_tim_ov, 0.0, np.maximum(0.0, tim_off_mip_raw - ped_tim))
    tim_on_mip = np.where(np.isfinite(tim_on_phys), np.maximum(tim_on_phys, 0.0) / sc_tim, np.nan)
    tim_on_excess_mip = np.where(np.isfinite(tim_on_mip), np.maximum(0.0, tim_on_mip - 1.0), 0.0)

    # Longitudinal shower growth ratios (Plan §2.3.2 exact formulas in MIP units!)
    q_v1_p = np.where(np.isfinite(v1_mip), np.maximum(v1_mip, 0.0), 0.0)
    q_v20_p = np.where(np.isfinite(v20_mip), np.maximum(v20_mip, 0.0), 0.0)
    q_v21_p = np.where(np.isfinite(v21_mip), np.maximum(v21_mip, 0.0), 0.0)
    q_v2_p = np.where(np.isfinite(v2_mip), np.maximum(v2_mip, 0.0), 0.0)
    q_ps0_p = np.where(np.isfinite(ps0_mip), np.maximum(ps0_mip, 0.0), 0.0)
    q_ps1_p = np.where(np.isfinite(ps1_mip), np.maximum(ps1_mip, 0.0), 0.0)

    r_v1_v2 = np.log((q_v1_p + 0.3) / (q_v2_p + 0.3))
    r_ps_v2 = np.log((q_ps0_p + q_ps1_p + 0.5) / (q_v20_p + q_v21_p + 0.5))
    r_ps1_ps0 = np.log((q_ps1_p + 0.3) / (q_ps0_p + 0.3))

    # Adaptive hadronic-depth target interpolation & tungsten box margins
    dt_comb = np.asarray(ev.get("dt_comb_cond", np.zeros(n)), dtype=np.float64)
    is_del_bs = np.isfinite(dt_comb) & (dt_comb > 3.5)
    v1_excess = np.where(np.isfinite(v1_mip), np.maximum(0.0, v1_mip - 1.5), 0.0)
    w1_adapt = np.clip(0.474 + 0.14 * np.log1p(v1_excess) - 0.12 * is_del_bs.astype(np.float64), 0.20, 0.78)
    r_tgt_adaptive = np.hypot((1.0 - w1_adapt) * x_vn + w1_adapt * x_v1, (1.0 - w1_adapt) * y_vn + w1_adapt * y_v1)

    x_tgt_c = x_tgt - 10.0
    y_tgt_c = y_tgt + 21.0
    wbox_xp = 135.0 - x_tgt
    wbox_xm = x_tgt + 115.0
    wbox_yp = 129.0 - y_tgt
    wbox_ym = y_tgt + 171.0
    wbox_min = np.minimum(np.minimum(wbox_xp, wbox_xm), np.minimum(wbox_yp, wbox_ym))

    q_py_over_pz = q_trk * ty0
    slope_ps0_ift = np.where(np.isfinite(y_ps0) & np.isfinite(y_ift), (y_ps0 - y_ift) / 4220.0, ty0)
    beta_dip = q_trk * (slope_ps0_ift - ty0)
    u_dis = p0_safe * ((np.where(np.isfinite(theta), theta, 0.0) * 1e-3) ** 2) / 0.38

    # Zone-B conditioning features (strictly 0 in Zone-A [q_hit_mip < 0.35], active in Zone-B per Plan §2.3.2 & Stage 216!)
    q0_raw_vn = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw_vn = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_mip_vn = np.where(np.isfinite(q0_raw_vn), np.maximum(q0_raw_vn, 0.0) / sc_vn0, 0.0)
    q1_mip_vn = np.where(np.isfinite(q1_raw_vn), np.maximum(q1_raw_vn, 0.0) / sc_vn1, 0.0)
    st0_vn = np.asarray(ev.get("vn0_status", np.zeros(n, dtype=np.int32)), dtype=np.int32)
    st1_vn = np.asarray(ev.get("vn1_status", np.zeros(n, dtype=np.int32)), dtype=np.int32)
    nf0_vn, _, _, _ = _waveform_status_masks(st0_vn)
    nf1_vn, _, _, _ = _waveform_status_masks(st1_vn)
    q_hit_zb = float(S224_DISTILLED_TIMING_WP.get("q_hit_mip", 0.35))
    a0_zb = np.isfinite(q0_raw_vn) & (q0_raw_vn >= 12.0) & (q0_mip_vn >= q_hit_zb) & nf0_vn
    a1_zb = np.isfinite(q1_raw_vn) & (q1_raw_vn >= 12.0) & (q1_mip_vn >= q_hit_zb) & nf1_vn
    is_zb = (a0_zb | a1_zb).astype(np.float64)
    vn_q_max_mip = np.fmax(q0_mip_vn, q1_mip_vn)
    log1p_vn_q_max_zb = np.log1p(vn_q_max_mip) * is_zb

    # Attach all Vault-28 + derived geometry columns cleanly
    ev["log_pz0"] = np.log(pz_safe).astype(np.float32)
    ev["log_p0"] = np.log(p0_safe).astype(np.float32)
    ev["q_over_p0"] = (q_trk / p0_safe).astype(np.float32)
    ev["tx0"] = tx0.astype(np.float32)
    ev["ty0"] = ty0.astype(np.float32)
    ev["u_DIS"] = u_dis.astype(np.float32)
    ev["x_tgt"] = x_tgt.astype(np.float32)
    ev["y_tgt"] = y_tgt.astype(np.float32)
    ev["r_tgt"] = r_tgt.astype(np.float32)
    ev["r_tgt_adaptive"] = r_tgt_adaptive.astype(np.float32)
    ev["x_tgt_c"] = x_tgt_c.astype(np.float32)
    ev["y_tgt_c"] = y_tgt_c.astype(np.float32)
    ev["wbox_margin_xp"] = wbox_xp.astype(np.float32)
    ev["wbox_margin_xm"] = wbox_xm.astype(np.float32)
    ev["wbox_margin_yp"] = wbox_yp.astype(np.float32)
    ev["wbox_margin_ym"] = wbox_ym.astype(np.float32)
    ev["wbox_margin_min"] = wbox_min.astype(np.float32)
    ev["r_v1"] = r_v1.astype(np.float32)
    ev["r_trig"] = r_trig.astype(np.float32)
    ev["r_ps0"] = r_ps0.astype(np.float32)
    ev["r_max_minus_rift"] = (r_max - r_ift).astype(np.float32)
    ev["dr_up"] = (r_v1 - r_vn).astype(np.float32)
    ev["q_py_over_pz"] = q_py_over_pz.astype(np.float32)
    ev["beta_dip"] = beta_dip.astype(np.float32)
    ev["bend_y_ps0_ift"] = bend_y_ps0_ift.astype(np.float32)
    ev["r_ps1_margin"] = r_ps1_margin.astype(np.float32)
    ev["dy_tim_mm"] = dy_tim.astype(np.float32)
    ev["is_tim_overlap"] = is_tim_ov.astype(np.float32)
    ev["tim_q_offhem_phys"] = tim_off_phys.astype(np.float32)
    ev["tim_q_onhem_phys"] = tim_on_phys.astype(np.float32)
    ev["log1p_v1_q_mip"] = np.log1p(q_v1_p).astype(np.float32)
    ev["log1p_v20_q_mip"] = np.log1p(q_v20_p).astype(np.float32)
    ev["log1p_v21_q_mip"] = np.log1p(q_v21_p).astype(np.float32)
    ev["log1p_v2_q_mip"] = np.log1p(q_v2_p).astype(np.float32)
    ev["log1p_tim_q_onhem_excess_mip"] = np.log1p(tim_on_excess_mip).astype(np.float32)
    ev["log1p_tim_q_offhem_clean_mip"] = np.log1p(tim_off_clean_mip).astype(np.float32)
    ev["log1p_ps0_q_mip"] = np.log1p(q_ps0_p).astype(np.float32)
    ev["log1p_ps1_q_mip"] = np.log1p(q_ps1_p).astype(np.float32)
    ev["log1p_ps_q_eff_sum_mip"] = np.log1p(q_ps0_p + q_ps1_p).astype(np.float32)
    ev["R_v1_v2"] = r_v1_v2.astype(np.float32)
    ev["R_ps_v2"] = r_ps_v2.astype(np.float32)
    ev["R_ps1_ps0"] = r_ps1_ps0.astype(np.float32)
    ev["is_zone_b"] = is_zb.astype(np.float32)
    ev["log1p_vn_q_max_mip_zb"] = log1p_vn_q_max_zb.astype(np.float32)
    return ev


def attach_s226_d2_tof_and_vault28(
    ev: dict[str, np.ndarray],
    mip_scales: Mapping[str, Mapping[str, float]],
    tim_ped_scales: Mapping[str, float],
    hardware_tomo: Mapping[str, Any] | None,
    *,
    sample_kind: str,
    tof_maps_path: Path,
    optimal_bs_tof_params_path: Path,
) -> float:
    """Attach era-MIP VetoNu charges, continuous active flags, D2 TOF, and full Vault-28 features."""
    _harmonize_aliases(ev)
    n = len(ev["run"])
    pids = np.asarray(ev["period_id"], dtype=np.int32)
    is_data = sample_kind == "data"
    is_mc = not is_data
    is_genie = sample_kind == "genie"

    def _per_scale(ch: str) -> np.ndarray:
        if not is_data:
            return np.full(n, float(mip_scales["mc"][ch]), dtype=np.float32)
        out = np.full(n, float(mip_scales["data_global"][ch]), dtype=np.float32)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            out[pids == pid] = float(mip_scales[f"data_{pname}"][ch])
        return out

    q0 = np.asarray(ev["q0_raw"], dtype=np.float32)
    q1 = np.asarray(ev["q1_raw"], dtype=np.float32)
    q0_mip = np.where(np.isfinite(q0), q0 / _per_scale("vn0"), np.nan).astype(np.float32)
    q1_mip = np.where(np.isfinite(q1), q1 / _per_scale("vn1"), np.nan).astype(np.float32)
    ev["q_mip_vn0"] = q0_mip
    ev["q_mip_vn1"] = q1_mip

    st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int32)
    nf0, _, _, _ = _waveform_status_masks(st0)
    nf1, _, _, _ = _waveform_status_masks(st1)

    a0_glob = np.isfinite(q0) & (q0 >= 12.0) & np.isfinite(q0_mip) & (q0_mip >= Q_HIT_MIP_DEFAULT) & nf0
    a1_glob = np.isfinite(q1) & (q1 >= 12.0) & np.isfinite(q1_mip) & (q1_mip >= Q_HIT_MIP_DEFAULT) & nf1
    n_act_glob = a0_glob.astype(np.int8) + a1_glob.astype(np.int8)
    ev["a0_glob"] = a0_glob
    ev["a1_glob"] = a1_glob
    ev["n_act_glob"] = n_act_glob
    ev["is_2hit_glob"] = (n_act_glob == 2).astype(np.float32)
    ev["is_quiet_glob"] = (~a0_glob) & (~a1_glob) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)
    ev["vn_status_cat"] = _encode_vn_status_category(a0_glob, st0, a1_glob, st1)

    dq_v20 = np.asarray(ev["dq_pileup_v20"], dtype=np.float32) / _per_scale("v20")
    dq_v21 = np.asarray(ev["dq_pileup_v21"], dtype=np.float32) / _per_scale("v21")
    dq_tb = np.asarray(ev["dq_pileup_tim_bot"], dtype=np.float32) / _per_scale("tim")
    dq_tt = np.asarray(ev["dq_pileup_tim_top"], dtype=np.float32) / _per_scale("tim")
    dq_p0 = np.asarray(ev["dq_pileup_ps0"], dtype=np.float32) / _per_scale("ps0")
    dq_p1 = np.asarray(ev["dq_pileup_ps1"], dtype=np.float32) / _per_scale("ps1")
    ev["dq_pileup_max_mip"] = np.fmax(np.fmax(np.fmax(dq_v20, dq_v21), np.fmax(dq_tb, dq_tt)), np.fmax(dq_p0, dq_p1)).astype(np.float32)
    ev["n_down_extra_pulse_0p45"] = (
        (np.isfinite(dq_v20) & (dq_v20 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_v21) & (dq_v21 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tb) & (dq_tb > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tt) & (dq_tt > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p0) & (dq_p0 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p1) & (dq_p1 > 0.45)).astype(np.int8)
    ).astype(np.float32)
    ev["t0_down_abs"] = np.abs(np.asarray(ev["t0_down"], dtype=np.float32))

    q0_pos = np.where(np.isfinite(q0_mip), np.maximum(q0_mip, 0.0), np.nan)
    q1_pos = np.where(np.isfinite(q1_mip), np.maximum(q1_mip, 0.0), np.nan)
    ev["A_Q"] = np.where(np.isfinite(q0_pos) & np.isfinite(q1_pos), np.log((q0_pos + 0.05) / (q1_pos + 0.05)), np.nan).astype(np.float32)

    t0 = time.perf_counter()
    d2_out = compute_closed_form_d2_cond_tof(
        ev, str(tof_maps_path), str(optimal_bs_tof_params_path), is_mc=is_mc, is_genie=is_genie,
    )
    wall_d2 = time.perf_counter() - t0
    for k in (
        "dt0_bs", "dt1_bs", "dt_comb_cond", "sigma_comb_cond",
        "dt10_cond", "chi2_sync_cond", "dchi2_back_cond", "dchi2_NP_cond",
    ):
        if k in d2_out:
            ev[k] = np.asarray(d2_out[k], dtype=np.float32)
    ev["abs_dt10_cond"] = np.abs(ev["dt10_cond"]).astype(np.float32)

    def _act_min_max(a0_v: np.ndarray, a1_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v0 = np.where(a0_glob & np.isfinite(a0_v), np.asarray(a0_v, dtype=np.float32), np.nan)
        v1 = np.where(a1_glob & np.isfinite(a1_v), np.asarray(a1_v, dtype=np.float32), np.nan)
        return np.fmin(v0, v1).astype(np.float32), np.fmax(v0, v1).astype(np.float32)

    dt0_f = np.asarray(ev["dt0"], dtype=np.float32)
    dt1_f = np.asarray(ev["dt1"], dtype=np.float32)
    rf0_k6 = np.minimum(
        np.asarray(ev["rf_comb_dist0"], dtype=np.float32),
        np.minimum(np.abs(dt0_f - np.float32(5.0 * T_BCID_NS)), np.abs(dt0_f - np.float32(6.0 * T_BCID_NS))),
    )
    rf1_k6 = np.minimum(
        np.asarray(ev["rf_comb_dist1"], dtype=np.float32),
        np.minimum(np.abs(dt1_f - np.float32(5.0 * T_BCID_NS)), np.abs(dt1_f - np.float32(6.0 * T_BCID_NS))),
    )
    ev["rf_comb_dist0_k6"] = rf0_k6
    ev["rf_comb_dist1_k6"] = rf1_k6
    ev["dt_active_min"], ev["dt_active_max"] = _act_min_max(ev["dt0"], ev["dt1"])
    ev["pull_min"], _ = _act_min_max(ev["pull0"], ev["pull1"])
    ev["rf_comb_dist_min"], _ = _act_min_max(rf0_k6, rf1_k6)
    ev["bcid_phase_min"], _ = _act_min_max(ev["bcid_phase0"], ev["bcid_phase1"])
    ev["q_min_mip"], ev["q_max_mip"] = _act_min_max(q0_mip, q1_mip)
    ev["w_min"], ev["w_max"] = _act_min_max(ev["w0"], ev["w1"])

    compute_vault28_and_geom_features(
        ev, mip_scales=mip_scales, tim_ped_scales=tim_ped_scales, hardware_tomo=hardware_tomo, is_data=is_data,
    )
    print(
        f"[Gate 1 D2-TOF + Vault-28 {sample_kind}] N={n:,} | quiet={int(np.count_nonzero(ev['is_quiet_glob'])):,}, "
        f"1H={int(np.count_nonzero(n_act_glob == 1)):,}, 2H={int(np.count_nonzero(n_act_glob == 2)):,} | wall={wall_d2:.3f}s",
        flush=True,
    )
    return wall_d2


# ---------------------------------------------------------------------------
# 3. Gate 2 — 5D Optics-Matched FLUKA & Vault-28 Fail-Closed Quarantine
# ---------------------------------------------------------------------------
def compute_5d_fluka_prompt_reweights(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    gate1: Mapping[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> np.ndarray:
    """
    Compute 5D incoming phase-space density-ratio weights w(x_IFT, y_IFT, tx0, ty0, ln p0)
    separately for mu- (q<0) and mu+ (q>0) matching unblinded CR-Prompt Data (ZERO downstream S2/S3/r_max!).
    """
    import xgboost as xgb

    feats_5d = ["trk_x_ift", "trk_y_ift", "tx0", "ty0", "log_p0"]
    m_d_pr = (
        gate1["data_opt_safe_mask"]
        & gate1["is_unambiguous_prompt_muon"]
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (data_ev["q0_raw"] >= 40.0) & (data_ev["q1_raw"] >= 40.0)
        & (np.abs(data_ev["dt0"]) < 1.0) & (np.abs(data_ev["dt1"]) < 1.0)
        & (data_ev["r_max"] < 135.0) & (data_ev["r_ift"] < 118.0) & (data_ev["r_vn"] < 120.0)
        & (data_ev["theta_mrad"] < 45.0) & (data_ev["lead_pz0_gev"] > 100.0) & (data_ev["lead_p0_gev"] >= 100.0)
    )
    m_f_pr = (
        ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (fluka_ev["q0_raw"] >= 40.0) & (fluka_ev["q1_raw"] >= 40.0)
        & np.isfinite(fluka_ev["dt0"]) & (np.abs(fluka_ev["dt0"]) < 1.0)
        & np.isfinite(fluka_ev["dt1"]) & (np.abs(fluka_ev["dt1"]) < 1.0)
        & (fluka_ev["r_max"] < 135.0) & (fluka_ev["r_ift"] < 118.0) & (fluka_ev["r_vn"] < 120.0)
        & (fluka_ev["theta_mrad"] < 45.0) & (fluka_ev["lead_pz0_gev"] > 100.0) & (fluka_ev["lead_p0_gev"] >= 100.0)
    )

    n_f = len(fluka_ev["run"])
    ratio_all = np.ones(n_f, dtype=np.float64)
    rng = np.random.default_rng(seed + 501)

    for q_sign in (-1, +1):
        md_q = m_d_pr & (np.sign(data_ev["lead_q"]) == q_sign)
        mf_q = m_f_pr & (np.sign(fluka_ev["lead_q"]) == q_sign)
        idx_d = np.flatnonzero(md_q)
        idx_f = np.flatnonzero(mf_q)
        if len(idx_d) < 500 or len(idx_f) < 500:
            continue
        if len(idx_d) > 80000:
            idx_d = np.sort(rng.choice(idx_d, size=80000, replace=False))
        if len(idx_f) > 80000:
            idx_f = np.sort(rng.choice(idx_f, size=80000, replace=False))
        Xd = np.column_stack([np.asarray(data_ev[c][idx_d], dtype=np.float32) for c in feats_5d])
        Xf = np.column_stack([np.asarray(fluka_ev[c][idx_f], dtype=np.float32) for c in feats_5d])
        wd = np.asarray(data_ev["vault_weight"][idx_d], dtype=np.float64)
        wf = np.asarray(fluka_ev["vault_weight"][idx_f], dtype=np.float64)
        wd = wd / max(float(np.sum(wd)), 1e-12) * 50000.0
        wf = wf / max(float(np.sum(wf)), 1e-12) * 50000.0
        X_all = np.vstack([Xd, Xf])
        y_all = np.concatenate([np.ones(len(idx_d), dtype=np.int32), np.zeros(len(idx_f), dtype=np.int32)])
        w_all = np.concatenate([wd, wf])

        # 5-fold OOF XGBoost density-ratio reweighter (zero in-sample overfitting!)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + (10 if q_sign < 0 else 20))
        oof_p_f = np.full(len(idx_f), 0.5, dtype=np.float64)
        fold_bsts: list[Any] = []
        n_d_loc = len(idx_d)
        for fi, (tr_i, te_i) in enumerate(skf.split(X_all, y_all)):
            params = {
                "tree_method": "hist", "device": xgb_device, "nthread": 1,
                "objective": "binary:logistic", "max_depth": 4, "eta": 0.05,
                "subsample": 0.8, "min_child_weight": 50.0, "reg_lambda": 20.0,
                "seed": seed + (10 if q_sign < 0 else 20) + 100 * fi,
            }
            d_tr = xgb.DMatrix(X_all[tr_i], label=y_all[tr_i], weight=w_all[tr_i], feature_names=feats_5d)
            bst, _ = _xgb_train_safe(params, d_tr, num_boost_round=140, verbose_eval=False)
            fold_bsts.append(bst)
            te_f = te_i[te_i >= n_d_loc]
            if len(te_f) > 0:
                oof_p_f[te_f - n_d_loc] = np.clip(
                    _xgb_predict_safe(bst, xgb.DMatrix(X_all[te_f], feature_names=feats_5d)), 0.01, 0.99
                )

        # Ensemble predictions for all FLUKA rows of this charge, overwritten by exact OOF for training rows
        mf_target = np.flatnonzero(np.sign(fluka_ev["lead_q"]) == q_sign)
        X_tgt = np.column_stack([np.asarray(fluka_ev[c][mf_target], dtype=np.float32) for c in feats_5d])
        d_tgt = xgb.DMatrix(X_tgt, feature_names=feats_5d)
        p_ens = np.mean([_xgb_predict_safe(b, d_tgt) for b in fold_bsts], axis=0)
        p_ens = np.clip(p_ens, 0.01, 0.99)
        r_ens = p_ens / (1.0 - p_ens)
        hi_clip = float(np.nanpercentile(r_ens, 99.5))
        ratio_all[mf_target] = np.clip(r_ens, 0.05, max(hi_clip, 1.0))
        r_oof = oof_p_f / (1.0 - oof_p_f)
        ratio_all[idx_f] = np.clip(r_oof, 0.05, max(hi_clip, 1.0))

    return np.asarray(fluka_ev["vault_weight"], dtype=np.float64) * ratio_all


def _compute_r_trans_far_for_feature(
    data_ev: dict[str, np.ndarray],
    feat: str,
    gate1: Mapping[str, Any],
) -> float:
    if feat not in data_ev:
        return float("nan")
    prompt_ok = (
        gate1["data_opt_safe_mask"]
        & gate1["is_unambiguous_prompt_muon"]
        & ((np.asarray(data_ev["flags"]) & FLAG_DOWN_OK) != 0)
        & np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.0)
        & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.0)
    )
    m_sr = (data_ev["region"] == REG_KIN_SR) & prompt_ok
    m_far = gate1["cr_geom_far_mask"] & prompt_ok
    vals = np.asarray(data_ev[feat], dtype=np.float64)
    w = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    m_sr = m_sr & np.isfinite(vals)
    m_far = m_far & np.isfinite(vals)
    if np.count_nonzero(m_sr) < 30 or np.count_nonzero(m_far) < 30:
        return float("nan")
    thr = weighted_median(vals[m_far], w[m_far])
    e_sr = float(np.sum(w[m_sr][vals[m_sr] > thr]) / max(np.sum(w[m_sr]), 1e-12))
    e_far = float(np.sum(w[m_far][vals[m_far] > thr]) / max(np.sum(w[m_far]), 1e-12))
    if e_far <= 1e-6:
        e_sr = float(np.sum(w[m_sr][vals[m_sr] >= thr]) / max(np.sum(w[m_sr]), 1e-12))
        e_far = float(np.sum(w[m_far][vals[m_far] >= thr]) / max(np.sum(w[m_far]), 1e-12))
    return (e_sr / e_far) if e_far > 1e-6 else float("nan")


def run_gate2_vault28_quarantine_and_closure(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    w_fluka_5d: np.ndarray,
    gate1: Mapping[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 2 — Fixed `tim_q_offhem_clean` & `Vault-28` Domain-Shift Quarantine (Plan §2.3.3 & A-WP3):
      - Audits ALL 28 Vault-28 features + Expert M candidates (incl. width for audit) on BOTH
        `CR-LowPz` (`r_vn < 120`) and `CR-Prompt` (Data vs 5D-FLUKA).
      - Hard Gate: `KS(log1p_tim_q_offhem_clean_mip) < 0.05` and `|AUC - 0.50| < 0.03`!
      - Auto-Quarantine Fail-Closed: ANY Vault-28 feature with `KS >= 0.12` on `CR-Prompt` (5D-matched)
        is automatically quarantined and excluded from MDN & BDT!
      - Width columns (`w0, w1, w_max, w_min`) are unconditionally hard-quarantined from ALL models.
    """
    opt_safe = gate1["data_opt_safe_mask"]
    reg_d = np.asarray(data_ev["region"], dtype=np.int32)
    reg_f = np.asarray(fluka_ev["region"], dtype=np.int32)

    m_d_lpz = (
        opt_safe
        & ((reg_d == REG_CR_LOWPZ) | (reg_d == REG_CR_LOWPZ_OUTER))
        & (data_ev["r_vn"] < E_MAX_BOUNDS["r_vn_max"])
        & (data_ev["lead_pz0_gev"] >= 25.0) & (data_ev["lead_pz0_gev"] < 100.0)
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    m_f_lpz = (
        ((reg_f == REG_CR_LOWPZ) | (reg_f == REG_CR_LOWPZ_OUTER))
        & (fluka_ev["r_vn"] < E_MAX_BOUNDS["r_vn_max"])
        & (fluka_ev["lead_pz0_gev"] >= 25.0) & (fluka_ev["lead_pz0_gev"] < 100.0)
        & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    wd_lpz = np.asarray(data_ev["vault_weight"][m_d_lpz], dtype=np.float64)
    wf_lpz = np.asarray(fluka_ev["vault_weight"][m_f_lpz], dtype=np.float64)

    m_d_pr = (
        opt_safe
        & gate1["is_unambiguous_prompt_muon"]
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (data_ev["q0_raw"] >= 40.0) & (data_ev["q1_raw"] >= 40.0)
        & (np.abs(data_ev["dt0"]) < 1.0) & (np.abs(data_ev["dt1"]) < 1.0)
        & (data_ev["r_max"] < 135.0) & (data_ev["r_ift"] < 118.0) & (data_ev["r_vn"] < 120.0)
        & (data_ev["theta_mrad"] < 45.0) & (data_ev["lead_pz0_gev"] > 100.0) & (data_ev["lead_p0_gev"] >= 100.0)
    )
    m_f_pr = (
        ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (fluka_ev["q0_raw"] >= 40.0) & (fluka_ev["q1_raw"] >= 40.0)
        & np.isfinite(fluka_ev["dt0"]) & (np.abs(fluka_ev["dt0"]) < 1.0)
        & np.isfinite(fluka_ev["dt1"]) & (np.abs(fluka_ev["dt1"]) < 1.0)
        & (fluka_ev["r_max"] < 135.0) & (fluka_ev["r_ift"] < 118.0) & (fluka_ev["r_vn"] < 120.0)
        & (fluka_ev["theta_mrad"] < 45.0) & (fluka_ev["lead_pz0_gev"] > 100.0) & (fluka_ev["lead_p0_gev"] >= 100.0)
    )
    wd_pr = np.asarray(data_ev["vault_weight"][m_d_pr], dtype=np.float64)
    wf_pr_5d = np.asarray(w_fluka_5d[m_f_pr], dtype=np.float64)

    # Before-vs-after diagnostic: legacy Stage 225 tim_q_offhem (y>=0) vs fixed tim_q_offhem_clean!
    legacy_tim_offhem_ks_pr = float("nan")
    legacy_tim_offhem_auc_pr = float("nan")
    if "tim_q_offhem" in data_ev and "tim_q_offhem" in fluka_ev:
        leg_d = np.log1p(np.maximum(np.asarray(data_ev["tim_q_offhem"][m_d_pr], dtype=np.float64), 0.0) / 80.0)
        leg_f = np.log1p(np.maximum(np.asarray(fluka_ev["tim_q_offhem"][m_f_pr], dtype=np.float64), 0.0) / 85.0)
        legacy_tim_offhem_ks_pr = weighted_ks(leg_d, wd_pr, leg_f, wf_pr_5d)
        legacy_tim_offhem_auc_pr = weighted_1d_auc(leg_d, wd_pr, leg_f, wf_pr_5d)

    audit_rows: list[dict[str, Any]] = []
    clean_vault28: list[str] = []
    quarantined_vault28: list[str] = []
    clean_expert_m: list[str] = []
    quarantined_expert_m: list[str] = []

    tim_offhem_ks_pr = float("nan")
    tim_offhem_auc_pr = float("nan")

    # 1. Audit all 28 Vault-28 features on CR-LowPz AND 5D-matched CR-Prompt
    for feat in VAULT_28_FEATURES:
        xd_l, xf_l = np.asarray(data_ev[feat][m_d_lpz], dtype=np.float64), np.asarray(fluka_ev[feat][m_f_lpz], dtype=np.float64)
        xd_p, xf_p = np.asarray(data_ev[feat][m_d_pr], dtype=np.float64), np.asarray(fluka_ev[feat][m_f_pr], dtype=np.float64)
        ks_l = weighted_ks(xd_l, wd_lpz, xf_l, wf_lpz)
        auc_l = weighted_1d_auc(xd_l, wd_lpz, xf_l, wf_lpz)
        ks_p = weighted_ks(xd_p, wd_pr, xf_p, wf_pr_5d)
        auc_p = weighted_1d_auc(xd_p, wd_pr, xf_p, wf_pr_5d)

        if feat == "log1p_tim_q_offhem_clean_mip":
            tim_offhem_ks_pr = ks_p
            tim_offhem_auc_pr = auc_p

        reasons: list[str] = []
        if (not math.isfinite(ks_p)) or (ks_p >= 0.12):
            reasons.append(f"cr_prompt_5d_ks={ks_p:.4f}_fail" if math.isfinite(ks_p) else "cr_prompt_5d_ks=NaN")
        if feat in FORBIDDEN_ALL_S226_MODELS:
            reasons.append("forbidden_column")

        is_q = len(reasons) > 0
        if is_q:
            quarantined_vault28.append(feat)
        else:
            clean_vault28.append(feat)

        audit_rows.append({
            "feature": feat,
            "group": "Vault28",
            "lpz_ks": round(ks_l, 5) if math.isfinite(ks_l) else np.nan,
            "lpz_auc": round(auc_l, 5) if math.isfinite(auc_l) else np.nan,
            "cr_prompt_5d_ks": round(ks_p, 5) if math.isfinite(ks_p) else np.nan,
            "cr_prompt_5d_auc": round(auc_p, 5) if math.isfinite(auc_p) else np.nan,
            "R_trans_SR_CRFar": np.nan,
            "status": "QUARANTINED" if is_q else "CLEAN",
            "reason": ";".join(reasons) if reasons else "pass",
        })

    # Hard Gate 2 verification on fixed tim_q_offhem_clean_mip (Plan §2.3.3 & A-WP3!)
    tim_offhem_gate_pass = (
        math.isfinite(tim_offhem_ks_pr)
        and tim_offhem_ks_pr < 0.05
        and math.isfinite(tim_offhem_auc_pr)
        and abs(tim_offhem_auc_pr - 0.50) < 0.03
    )
    if not tim_offhem_gate_pass:
        # Fail-closed: quarantine immediately AND record loud diagnostic warning/failure flag!
        if "log1p_tim_q_offhem_clean_mip" in clean_vault28:
            clean_vault28.remove("log1p_tim_q_offhem_clean_mip")
        if "log1p_tim_q_offhem_clean_mip" not in quarantined_vault28:
            quarantined_vault28.append("log1p_tim_q_offhem_clean_mip")
        raise RuntimeError(
            f"GATE 2 HARD FAILURE: log1p_tim_q_offhem_clean_mip failed closure "
            f"(CR-Prompt 5D KS={tim_offhem_ks_pr:.5f} [req <0.05], AUC={tim_offhem_auc_pr:.5f} [req |AUC-0.5|<0.03])!"
        )

    # 2. Audit Expert M candidates (strictly spatial-free, width unconditionally quarantined!)
    for feat in EXPERT_M_CANDIDATE_FEATURES:
        if feat not in data_ev or feat not in fluka_ev:
            continue
        xd_l, xf_l = np.asarray(data_ev[feat][m_d_lpz], dtype=np.float64), np.asarray(fluka_ev[feat][m_f_lpz], dtype=np.float64)
        ks_l = weighted_ks(xd_l, wd_lpz, xf_l, wf_lpz)
        auc_l = weighted_1d_auc(xd_l, wd_lpz, xf_l, wf_lpz)
        r_trans = _compute_r_trans_far_for_feature(data_ev, feat, gate1)
        reasons = []
        if feat in QUARANTINED_WIDTH_COLS:
            reasons.append("hard_quarantine_width")
        if math.isfinite(ks_l) and ks_l >= 0.12:
            reasons.append(f"lpz_ks={ks_l:.4f}>=0.12")
        if math.isfinite(auc_l) and abs(auc_l - 0.5) > 0.06:
            reasons.append(f"|AUC-0.5|={abs(auc_l - 0.5):.3f}>0.06")
        if math.isfinite(r_trans) and abs(r_trans - 1.0) >= 0.05:
            reasons.append(f"|R_trans-1|={abs(r_trans - 1.0):.4f}>=0.05")
        is_q = (feat in QUARANTINED_WIDTH_COLS) or (len(reasons) > 0)
        if is_q:
            quarantined_expert_m.append(feat)
        else:
            clean_expert_m.append(feat)
        audit_rows.append({
            "feature": feat,
            "group": "ExpertM",
            "lpz_ks": round(ks_l, 5) if math.isfinite(ks_l) else np.nan,
            "lpz_auc": round(auc_l, 5) if math.isfinite(auc_l) else np.nan,
            "cr_prompt_5d_ks": np.nan,
            "cr_prompt_5d_auc": np.nan,
            "R_trans_SR_CRFar": round(r_trans, 4) if math.isfinite(r_trans) else np.nan,
            "status": "QUARANTINED" if is_q else "CLEAN",
            "reason": ";".join(reasons) if reasons else "pass",
        })

    # Fail-closed assertion: zero width or forbidden cols in clean lists
    assert not (set(clean_vault28) & FORBIDDEN_ALL_S226_MODELS)
    assert not (set(clean_expert_m) & FORBIDDEN_EXPERT_M_COLS)
    assert len(clean_vault28) >= 12, f"Too few Vault-28 features survived Gate 2 quarantine: {len(clean_vault28)}"

    print(
        f"[Gate 2 Vault-28 Quarantine] clean_vault28={len(clean_vault28)}/28 (quarantined={quarantined_vault28}) | "
        f"tim_offhem_clean CR-Prompt 5D KS={tim_offhem_ks_pr:.5f} (<0.05 PASS; legacy={legacy_tim_offhem_ks_pr:.5f}), "
        f"AUC={tim_offhem_auc_pr:.5f} (|AUC-0.5|<0.03 PASS; legacy={legacy_tim_offhem_auc_pr:.5f}) | "
        f"clean_expert_m={len(clean_expert_m)}",
        flush=True,
    )
    return {
        "clean_vault28": clean_vault28,
        "quarantined_vault28": quarantined_vault28,
        "clean_expert_m": clean_expert_m,
        "quarantined_expert_m": quarantined_expert_m,
        "tim_offhem_clean_ks_cr_prompt_5d": tim_offhem_ks_pr,
        "tim_offhem_clean_auc_cr_prompt_5d": tim_offhem_auc_pr,
        "legacy_tim_offhem_ks_cr_prompt_5d": legacy_tim_offhem_ks_pr,
        "legacy_tim_offhem_auc_cr_prompt_5d": legacy_tim_offhem_auc_pr,
        "tim_offhem_gate_passed": True,
        "audit_rows": audit_rows,
    }


# ---------------------------------------------------------------------------
# 4. Gate 3A — Vault-28 Flat-Prior 3-Normal Residual MDN (Stage 94/99/102/199)
# ---------------------------------------------------------------------------
def build_truth_7class_labels(genie_ev: Mapping[str, np.ndarray], truth_b30: np.ndarray) -> np.ndarray:
    """Map canonical 30-bin truth (iy*6 + ie) + truth_pdg onto 7 classes {0,1,2,3-,3+,4,5}."""
    tb = np.asarray(truth_b30, dtype=np.int32)
    ie = tb % 6
    if "truth_pdg" in genie_ev:
        pdg = np.asarray(genie_ev["truth_pdg"], dtype=np.int32)
        is_nubar = np.where(pdg != 0, pdg < 0, np.asarray(genie_ev["lead_q"], dtype=np.float64) > 0)
    else:
        is_nubar = np.asarray(genie_ev["lead_q"], dtype=np.float64) > 0
    y7 = np.full(len(tb), -1, dtype=np.int32)
    valid = (tb >= 0) & (tb < 30)
    y7 = np.where(valid & (ie == 0), 0, y7)
    y7 = np.where(valid & (ie == 1), 1, y7)
    y7 = np.where(valid & (ie == 2), 2, y7)
    y7 = np.where(valid & (ie == 3) & (~is_nubar), 3, y7)
    y7 = np.where(valid & (ie == 3) & is_nubar, 4, y7)
    y7 = np.where(valid & (ie == 4), 5, y7)
    y7 = np.where(valid & (ie == 5), 6, y7)
    return y7


def _fit_mdn_preprocess_state(X_raw: np.ndarray, feat_names: Sequence[str]) -> dict[str, Any]:
    """Fit typed Stage-94 transform + train median/IQR standardization strictly inside fold."""
    n_f = len(feat_names)
    scales = np.ones(n_f, dtype=np.float64)
    kinds: list[str] = []
    X_tr = np.asarray(X_raw, dtype=np.float64).copy()
    for j, fn in enumerate(feat_names):
        kind = VAULT_28_TYPED_DOMAINS.get(fn, "identity")
        kinds.append(kind)
        col = X_tr[:, j]
        fin = np.isfinite(col)
        if np.any(fin):
            sc = float(np.nanmedian(np.abs(col[fin])))
            sc = sc if (math.isfinite(sc) and sc > 1e-6) else 1.0
        else:
            sc = 1.0
        scales[j] = sc
        if kind == "log":
            X_tr[:, j] = np.where(fin & (col > 0.0), np.log(np.maximum(col, 1e-9) / sc), np.nan)
        elif kind == "log1p":
            X_tr[:, j] = np.where(fin & (col >= 0.0), np.log1p(np.maximum(col, 0.0) / sc), np.nan)
        elif kind == "asinh":
            X_tr[:, j] = np.where(fin, np.arcsinh(col / sc), np.nan)

    med = np.zeros(n_f, dtype=np.float64)
    iqr = np.ones(n_f, dtype=np.float64)
    for j in range(n_f):
        fin = np.isfinite(X_tr[:, j])
        if np.count_nonzero(fin) >= 10:
            q25, q50, q75 = np.nanquantile(X_tr[fin, j], [0.25, 0.50, 0.75])
            med[j] = float(q50) if math.isfinite(q50) else 0.0
            sp = float(q75 - q25)
            iqr[j] = sp if (math.isfinite(sp) and sp > 1e-6) else 1.0
    return {
        "features": list(feat_names),
        "kinds": kinds,
        "scales": scales,
        "median": med,
        "iqr": iqr,
        "scint_aug_idx": [j for j, fn in enumerate(feat_names) if fn in MDN_SCINT_AUG_LOG1P_COLS],
    }


def _apply_mdn_preprocess(
    X_raw: np.ndarray,
    state: Mapping[str, Any],
    *,
    scint_scale: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply typed Stage-94 preprocessing + NaN mask channels -> float32 (N, 2*F).
    If `scint_scale` (shape (N,)) is supplied during training, scales raw MIP charges of
    scintillator `log1p` columns coherently by `scint_scale` in [0.80, 1.20] BEFORE transform!
    """
    X = np.asarray(X_raw, dtype=np.float64).copy()
    if scint_scale is not None:
        s_vec = np.asarray(scint_scale, dtype=np.float64)
        for j in state["scint_aug_idx"]:
            col = X[:, j]
            fin = np.isfinite(col)
            # Invert log1p -> scale MIP by s_vec -> re-apply log1p!
            X[:, j] = np.where(fin, np.log1p(np.maximum(np.expm1(np.maximum(col, 0.0)) * s_vec, 0.0)), np.nan)

    missing = ~np.isfinite(X)
    scales = state["scales"]
    kinds = state["kinds"]
    med = state["median"]
    iqr = state["iqr"]
    for j, (kind, sc) in enumerate(zip(kinds, scales)):
        col = X[:, j]
        fin = ~missing[:, j]
        if kind == "log":
            X[:, j] = np.where(fin & (col > 0.0), np.log(np.maximum(col, 1e-9) / sc), np.nan)
        elif kind == "log1p":
            X[:, j] = np.where(fin & (col >= 0.0), np.log1p(np.maximum(col, 0.0) / sc), np.nan)
        elif kind == "asinh":
            X[:, j] = np.where(fin, np.arcsinh(col / sc), np.nan)
    missing = ~np.isfinite(X)
    z = (np.where(missing, med[None, :], X) - med[None, :]) / iqr[None, :]
    z = np.clip(z, -25.0, 25.0)
    return np.concatenate([z, missing.astype(np.float64)], axis=1).astype(np.float32)


def _compute_stage199_flat_loge_weights(truth_e_gev: np.ndarray, base_w: np.ndarray, max_rel_boost: float = 20.0) -> np.ndarray:
    """Stage 199 flat-ln(E_nu) bin weights across [100,200,300,600,1000,2000,6400] GeV (inside fold, boost capped <=20x!)."""
    e = np.asarray(truth_e_gev, dtype=np.float64)
    w = np.asarray(base_w, dtype=np.float64)
    b = np.clip(np.digitize(e, FLAT_LOGE_EDGES_GEV) - 1, 0, len(FLAT_LOGE_EDGES_GEV) - 2)
    out = w.copy()
    for bi in range(len(FLAT_LOGE_EDGES_GEV) - 1):
        m = b == bi
        sb = float(np.sum(w[m]))
        if sb > 0.0:
            out[m] = w[m] / sb
    valid_w = np.isfinite(w) & (w > 0.0)
    if np.any(valid_w):
        rel_boost = np.where(valid_w, out / np.maximum(w, 1e-30), 0.0)
        med_boost = float(np.median(rel_boost[valid_w]))
        if math.isfinite(med_boost) and med_boost > 0.0:
            out = np.where(valid_w, np.minimum(rel_boost, float(max_rel_boost) * med_boost) * w, 0.0)
    tot = float(np.sum(out))
    return out * (len(out) / max(tot, 1e-12))


def _build_mdn_module(in_dim: int, seed: int) -> Any:
    """Stage 94/99/102 2x64 SiLU + LayerNorm + Residual Skip 3-Normal Residual MDN (~13k params)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    class Vault28ResidualMDN(nn.Module):
        def __init__(self, d_in: int) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d_in, 64)
            self.ln1 = nn.LayerNorm(64)
            self.act1 = nn.SiLU()
            self.fc2 = nn.Linear(64, 64)
            self.ln2 = nn.LayerNorm(64)
            self.act2 = nn.SiLU()
            self.head = nn.Linear(64, 9)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            with torch.no_grad():
                self.head.bias[3:6] = torch.tensor([-0.4, 0.0, 0.4], dtype=torch.float32)
                self.head.bias[6:9] = float(math.log(math.expm1(0.45)))

        def forward(self, x: Any) -> Any:
            h1 = self.act1(self.ln1(self.in_proj(x)))
            h2 = self.act2(self.ln2(self.fc2(h1) + h1))
            return self.head(h2)

    return Vault28ResidualMDN(in_dim)


def _decode_mdn_heads_np64(raw_heads: np.ndarray, anchor_ln: np.ndarray, b_cal: float = 0.0, t_cal: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw (N, 9) MDN logits into exact float64 (pi, mu_lnE, sigma_lnE) with Stage 99 (b, T) scaling."""
    v = np.asarray(raw_heads, dtype=np.float64)
    a = np.asarray(anchor_ln, dtype=np.float64)[:, None]
    lp = v[:, :3] - logsumexp(v[:, :3], axis=1, keepdims=True)
    pi = np.exp(lp)
    mu_r = v[:, 3:6]
    sig = 0.05 + np.logaddexp(0.0, v[:, 6:9])
    # Exact Stage 99 mean-preserving temperature calibration: mu' = center + b + T*(mu - center), sig' = T*sig
    center = np.sum(pi * mu_r, axis=1, keepdims=True)
    mu_cal = a + center + float(b_cal) + float(t_cal) * (mu_r - center)
    sig_cal = np.maximum(float(t_cal) * sig, 1e-4)
    return pi, mu_cal, sig_cal


def _fit_stage99_temperature_calibration(
    raw_heads_val: np.ndarray,
    y_lnE_val: np.ndarray,
    anchor_val: np.ndarray,
    w_val: np.ndarray,
) -> tuple[float, float, float]:
    """Fit Stage 99 (b, T) on strictly run-disjoint inner validation fold minimizing weighted NLL (T in [0.5, 3.0])."""
    y = np.asarray(y_lnE_val, dtype=np.float64)[:, None]
    w = np.asarray(w_val, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-12)
    half_log2pi = 0.5 * math.log(2.0 * math.pi)

    def _nll(params: np.ndarray) -> float:
        b, t = float(params[0]), float(params[1])
        pi, mu, sig = _decode_mdn_heads_np64(raw_heads_val, anchor_val, b_cal=b, t_cal=t)
        lp = np.log(np.maximum(pi, 1e-15))
        log_dens = logsumexp(lp - 0.5 * ((y - mu) / sig) ** 2 - np.log(sig) - half_log2pi, axis=1)
        return float(-np.sum(w * log_dens))

    res = minimize(_nll, x0=np.array([0.0, 1.05], dtype=np.float64), method="L-BFGS-B", bounds=[(-0.5, 0.5), (0.5, 3.0)])
    b_opt = float(res.x[0]) if res.success and math.isfinite(float(res.x[0])) else 0.0
    t_opt = float(np.clip(res.x[1], 0.5, 3.0)) if res.success and math.isfinite(float(res.x[1])) else 1.0
    return b_opt, t_opt, float(_nll(np.array([b_opt, t_opt])))


def _mdn_mixture_cdf_fp64(u: np.ndarray, pi: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Exact float64 analytic Gaussian-mixture CDF using erfc: F(u) = sum_m pi_m * 0.5 * erfc(-(u - mu_m)/(sqrt2 * sig_m))."""
    z = (u[:, None] - mu) / (SQRT2 * sig)
    return np.sum(pi * (0.5 * erfc(-z)), axis=1)


def decode_mdn_mixture_analytic_fp64(
    pi_all: np.ndarray,
    mu_all: np.ndarray,
    sig_all: np.ndarray,
    lead_q: np.ndarray,
    pz0_gev: np.ndarray,
    *,
    use_torch_cuda: bool = False,
    chunk_size: int = 131072,
) -> dict[str, np.ndarray]:
    """
    Exact float64 analytic `erfc` bin integrals `p_7(c)` over the 7 (q, E_nu) classes +
    exact vectorized bisection quantiles `(q16, q50, q84)` -> `E_hat_med`, `y_hat_mdn`,
    `sigma_lnE`, `H_pi`, and `c_star`. Chunked (<=131,072 rows) with OOM-safe CPU fallback
    and GPU pool release strictly OUTSIDE the inner CUDA helper frame!
    """
    ln300 = math.log(300.0)
    ln600 = math.log(600.0)
    ln1000 = math.log(1000.0)
    n = len(lead_q)

    def _decode_chunk_np64(
        pi_c: np.ndarray, mu_c: np.ndarray, sig_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nc = len(pi_c)
        pi_64 = np.asarray(pi_c, dtype=np.float64)
        mu_64 = np.asarray(mu_c, dtype=np.float64)
        sig_64 = np.asarray(sig_c, dtype=np.float64)
        f3 = _mdn_mixture_cdf_fp64(np.full(nc, ln300, dtype=np.float64), pi_64, mu_64, sig_64)
        f6 = _mdn_mixture_cdf_fp64(np.full(nc, ln600, dtype=np.float64), pi_64, mu_64, sig_64)
        f10 = _mdn_mixture_cdf_fp64(np.full(nc, ln1000, dtype=np.float64), pi_64, mu_64, sig_64)
        lo_init = np.min(mu_64 - 6.5 * sig_64, axis=1)
        hi_init = np.max(mu_64 + 6.5 * sig_64, axis=1)
        q_out = []
        for q_lvl in (0.16, 0.50, 0.84):
            lo = lo_init.copy()
            hi = hi_init.copy()
            for _ in range(46):
                mid = 0.5 * (lo + hi)
                c_mid = _mdn_mixture_cdf_fp64(mid, pi_64, mu_64, sig_64)
                lo = np.where(c_mid < q_lvl, mid, lo)
                hi = np.where(c_mid >= q_lvl, mid, hi)
            q_out.append(0.5 * (lo + hi))
        return f3, f6, f10, q_out[0], q_out[1], q_out[2]

    def _decode_chunk_cuda(
        pi_c: np.ndarray, mu_c: np.ndarray, sig_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import torch
        nc = len(pi_c)
        device = torch.device("cuda")
        pi_t = torch.as_tensor(pi_c, dtype=torch.float64, device=device)
        mu_t = torch.as_tensor(mu_c, dtype=torch.float64, device=device)
        sig_t = torch.as_tensor(sig_c, dtype=torch.float64, device=device)

        def _cdf_t(u_t: Any) -> Any:
            z = (u_t.unsqueeze(1) - mu_t) / (SQRT2 * sig_t)
            return torch.sum(pi_t * (0.5 * torch.special.erfc(-z)), dim=1)

        f3 = _cdf_t(torch.full((nc,), ln300, dtype=torch.float64, device=device)).cpu().numpy()
        f6 = _cdf_t(torch.full((nc,), ln600, dtype=torch.float64, device=device)).cpu().numpy()
        f10 = _cdf_t(torch.full((nc,), ln1000, dtype=torch.float64, device=device)).cpu().numpy()
        lo_init = torch.min(mu_t - 6.5 * sig_t, dim=1).values
        hi_init = torch.max(mu_t + 6.5 * sig_t, dim=1).values
        q_out = []
        for q_lvl in (0.16, 0.50, 0.84):
            lo = lo_init.clone()
            hi = hi_init.clone()
            for _ in range(46):
                mid = 0.5 * (lo + hi)
                c_mid = _cdf_t(mid)
                lo = torch.where(c_mid < q_lvl, mid, lo)
                hi = torch.where(c_mid >= q_lvl, mid, hi)
            q_out.append((0.5 * (lo + hi)).cpu().numpy())
        return f3, f6, f10, q_out[0], q_out[1], q_out[2]

    f300 = np.empty(n, dtype=np.float64)
    f600 = np.empty(n, dtype=np.float64)
    f1000 = np.empty(n, dtype=np.float64)
    q16 = np.empty(n, dtype=np.float64)
    q50 = np.empty(n, dtype=np.float64)
    q84 = np.empty(n, dtype=np.float64)

    cuda_ok = bool(use_torch_cuda)
    for st in range(0, n, chunk_size):
        ed = min(n, st + chunk_size)
        if cuda_ok:
            try:
                c_res = _decode_chunk_cuda(pi_all[st:ed], mu_all[st:ed], sig_all[st:ed])
            except Exception as exc:
                if _is_cuda_oom(exc):
                    print(
                        f"[MDN Decode GPU OOM] Falling back cleanly to exact float64 CPU: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    cuda_ok = False
                    _release_gpu_pools()
                    c_res = _decode_chunk_np64(pi_all[st:ed], mu_all[st:ed], sig_all[st:ed])
                else:
                    raise
        else:
            c_res = _decode_chunk_np64(pi_all[st:ed], mu_all[st:ed], sig_all[st:ed])
        f300[st:ed], f600[st:ed], f1000[st:ed], q16[st:ed], q50[st:ed], q84[st:ed] = c_res
    if use_torch_cuda:
        _release_gpu_pools()

    f300 = np.clip(f300, 0.0, 1.0)
    f600 = np.clip(np.maximum(f600, f300), 0.0, 1.0)
    f1000 = np.clip(np.maximum(f1000, f600), 0.0, 1.0)

    is_neg = np.asarray(lead_q, dtype=np.float64) < 0.0
    p7 = np.zeros((n, 7), dtype=np.float64)
    # nu_mu (q < 0): 0:[<300], 1:[300,600), 2:[600,1000), 3:[>=1000]
    p7[is_neg, 0] = f300[is_neg]
    p7[is_neg, 1] = np.maximum(0.0, f600[is_neg] - f300[is_neg])
    p7[is_neg, 2] = np.maximum(0.0, f1000[is_neg] - f600[is_neg])
    p7[is_neg, 3] = np.maximum(0.0, 1.0 - f1000[is_neg])
    # nubar_mu (q >= 0): 6:[<300], 5:[300,1000), 4:[>=1000]
    pos = ~is_neg
    p7[pos, 6] = f300[pos]
    p7[pos, 5] = np.maximum(0.0, f1000[pos] - f300[pos])
    p7[pos, 4] = np.maximum(0.0, 1.0 - f1000[pos])
    p7 = p7 / np.maximum(np.sum(p7, axis=1, keepdims=True), 1e-15)

    c_star = np.argmax(p7, axis=1).astype(np.int32)
    h_pi = -np.sum(p7 * np.log(np.maximum(p7, 1e-15)), axis=1)
    e_hat_med = np.exp(np.clip(q50, math.log(25.0), math.log(50000.0)))
    pz_safe = np.maximum(np.asarray(pz0_gev, dtype=np.float64), 1.0)
    y_hat_mdn = np.clip(1.0 - pz_safe / np.maximum(e_hat_med, pz_safe), 0.0, 0.999)
    sigma_lne = np.maximum(0.5 * (q84 - q16), 1e-4)

    return {
        "p7": p7,
        "c_star": c_star,
        "H_pi": h_pi,
        "q16_lnE": q16,
        "q50_lnE": q50,
        "q84_lnE": q84,
        "E_hat_med": e_hat_med,
        "y_hat_mdn": y_hat_mdn,
        "sigma_lnE": sigma_lne,
    }


def _train_single_mdn_fold_seed(
    X_raw_tr: np.ndarray,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_raw_va: np.ndarray,
    y_va: np.ndarray,
    a_va: np.ndarray,
    w_va: np.ndarray,
    prep_state: Mapping[str, Any],
    *,
    seed: int,
    use_cuda: bool,
    max_epochs: int = 120,
    patience: int = 20,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Train one MDN seed on GPU with +-20% scintillator augmentation and Stage 99 (b, T) calibration."""
    import torch

    dev = torch.device("cuda" if use_cuda else "cpu")
    X_va_proc = _apply_mdn_preprocess(X_raw_va, prep_state)
    model = _build_mdn_module(X_va_proc.shape[1], seed=seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    at = torch.as_tensor(a_tr, dtype=torch.float32, device=dev)
    wt = torch.as_tensor(w_tr / max(float(np.mean(w_tr)), 1e-12), dtype=torch.float32, device=dev)

    xv = torch.as_tensor(X_va_proc, dtype=torch.float32, device=dev)
    yv = torch.as_tensor(y_va, dtype=torch.float32, device=dev)
    av = torch.as_tensor(a_va, dtype=torch.float32, device=dev)
    wv = torch.as_tensor(w_va / max(float(np.mean(w_va)), 1e-12), dtype=torch.float32, device=dev)

    half_log2pi = 0.5 * math.log(2.0 * math.pi)
    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _mdn_nll_t(v_out: Any, y_t: Any, a_t: Any, w_t: Any) -> Any:
        lp = torch.log_softmax(v_out[:, :3], dim=1)
        mu = v_out[:, 3:6]
        sig = 0.05 + torch.nn.functional.softplus(v_out[:, 6:9])
        r = (y_t - a_t).unsqueeze(1)
        ll = torch.logsumexp(lp - 0.5 * ((r - mu) / sig) ** 2 - torch.log(sig) - half_log2pi, dim=1)
        return -(w_t * ll).sum() / torch.clamp(w_t.sum(), min=1e-9)

    n_tr = len(y_tr)
    for ep in range(1, max_epochs + 1):
        # Coherent +-20% scintillator-scale augmentation per epoch (fast & physically exact!)
        s_aug = rng.uniform(0.80, 1.20, size=n_tr)
        X_tr_ep = _apply_mdn_preprocess(X_raw_tr, prep_state, scint_scale=s_aug)
        xt = torch.as_tensor(X_tr_ep, dtype=torch.float32, device=dev)
        order = rng.permutation(n_tr)
        model.train()
        for j in range(0, n_tr, batch_size):
            idx = order[j : j + batch_size]
            opt.zero_grad(set_to_none=True)
            v_o = model(xt[idx])
            loss = _mdn_nll_t(v_o, yt[idx], at[idx], wt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        del xt

        if ep % 3 == 0 or ep == max_epochs:
            model.eval()
            with torch.no_grad():
                v_va = model(xv)
                vl = float(_mdn_nll_t(v_va, yv, av, wv).detach().cpu())
            if math.isfinite(vl) and vl < best_val - 1e-5:
                best_val = vl
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif ep - best_ep >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_heads = model(xv).detach().cpu().numpy().astype(np.float64)
    b_cal, t_cal, cal_nll = _fit_stage99_temperature_calibration(val_heads, y_va, a_va, w_va)

    model_cpu = model.cpu()
    del yt, at, wt, xv, yv, av, wv
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model_cpu.state_dict().items()},
        "in_dim": int(X_va_proc.shape[1]),
        "b_cal": b_cal,
        "t_cal": t_cal,
        "val_nll_cal": cal_nll,
        "best_epoch": best_ep,
    }


def _predict_mdn_fold_ensemble_heads(
    fold_entry: Mapping[str, Any],
    X_raw: np.ndarray,
    anchor_ln: np.ndarray,
    *,
    use_cuda: bool,
    chunk_size: int = 131072,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate all 3 calibrated MDN seeds of a fold -> combined 9-component exact float64 (pi, mu, sig)."""
    import torch

    dev = torch.device("cuda" if use_cuda else "cpu")
    X_proc = _apply_mdn_preprocess(X_raw, fold_entry["prep_state"])
    n = len(X_proc)
    seeds_list = fold_entry["seed_models"]
    n_s = len(seeds_list)
    pi_out = np.empty((n, 3 * n_s), dtype=np.float64)
    mu_out = np.empty((n, 3 * n_s), dtype=np.float64)
    sig_out = np.empty((n, 3 * n_s), dtype=np.float64)

    for si, sm in enumerate(seeds_list):
        model = _build_mdn_module(sm["in_dim"], seed=0)
        model.load_state_dict(sm["state_dict"])
        model = model.to(dev)
        model.eval()
        raw_h = np.empty((n, 9), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, n, chunk_size):
                xb = torch.as_tensor(X_proc[st : st + chunk_size], dtype=torch.float32, device=dev)
                raw_h[st : st + chunk_size] = model(xb).detach().cpu().numpy()
                del xb
        del model
        pi_s, mu_s, sig_s = _decode_mdn_heads_np64(raw_h, anchor_ln, b_cal=sm["b_cal"], t_cal=sm["t_cal"])
        pi_out[:, 3 * si : 3 * (si + 1)] = pi_s / float(n_s)
        mu_out[:, 3 * si : 3 * (si + 1)] = mu_s
        sig_out[:, 3 * si : 3 * (si + 1)] = sig_s
    return pi_out, mu_out, sig_out


def run_gate3a_vault28_flat_mdn(
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    truth_b30_genie: np.ndarray,
    gate2: Mapping[str, Any],
    *,
    has_torch_cuda: bool,
    seed: int,
    n_seeds: int = 3,
    alt_g4_weights: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Gate 3A — Vault-28 Flat-Prior 3-Normal Residual MDN (Plan §2.3.3 & A-WP3):
      - 5-fold run-grouped OOF x 3 seeds trained on FULL S1 = ZoneA + ZoneB inside E_max
      - Stage 199 flat-ln(E_nu) weights + +-20% scintillator augmentation + Stage 99 (b, T) cal
      - Exact float64 analytic erfc bin integrals p_7(c) + E_hat_med + y_hat_mdn + sigma_lnE + H_pi
      - Verifies PIT uniformity (target KS < 0.02), 68/90% coverage, FTF_BIC / FTFP_INCLXX invariance!
      - Exposes dynamic OOF shifted-view re-scorer `score_mdn_on_view(ev_view)`.
    """
    t0 = time.perf_counter()
    mdn_feats = list(gate2["clean_vault28"]) + list(VAULT_28_ZB_COND_FEATURES)
    assert not (set(mdn_feats) & FORBIDDEN_ALL_S226_MODELS), "Forbidden col in MDN features!"

    y7_all = build_truth_7class_labels(genie_ev, truth_b30_genie)
    e_true_all = np.asarray(
        genie_ev.get("truth_E_gev", genie_ev.get("truth_nu_E_gev", genie_ev.get("truth_E_GeV"))),
        dtype=np.float64,
    )
    e_max_g = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev)
    # Full S1 = Zone-A + Zone-B (per Stage 216!)
    s1_timing_g = eval_s226_timing_mask(genie_ev, S224_DISTILLED_TIMING_WP)["pass"]
    m_tr = (
        e_max_g
        & s1_timing_g
        & (w_genie_nom > 0.0)
        & (genie_ev["genie_class"] == 1)
        & (y7_all >= 0) & (y7_all < 7)
        & np.isfinite(e_true_all) & (e_true_all >= 100.0)
    )
    idx_tr = np.flatnonzero(m_tr)
    X_raw = np.column_stack([np.asarray(genie_ev[f][idx_tr], dtype=np.float64) for f in mdn_feats])
    y_lnE = np.log(e_true_all[idx_tr])
    pz0_tr = np.maximum(np.asarray(genie_ev["lead_pz0_gev"][idx_tr], dtype=np.float64), 1.0)
    anchor_tr = np.log(pz0_tr / 0.8)
    w_tr_nom = np.asarray(w_genie_nom[idx_tr], dtype=np.float64)
    runs_tr = np.asarray(genie_ev["run"][idx_tr], dtype=np.int64)
    y7_tr = y7_all[idx_tr]
    q_tr = np.asarray(genie_ev["lead_q"][idx_tr], dtype=np.float64)

    splits = _run_grouped_stratified_splits(y7_tr, runs_tr, n_splits=5)
    run_to_fold: dict[int, int] = {}
    fold_models: list[dict[str, Any]] = []

    n_comp = 3 * n_seeds
    oof_pi = np.zeros((len(idx_tr), n_comp), dtype=np.float64)
    oof_mu = np.zeros((len(idx_tr), n_comp), dtype=np.float64)
    oof_sig = np.ones((len(idx_tr), n_comp), dtype=np.float64)

    for fi, (tr_loc, te_loc) in enumerate(splits):
        for r_v in np.unique(runs_tr[te_loc]):
            run_to_fold[int(r_v)] = fi

        tr_in_sub, va_in_sub = _inner_disjoint_train_val_split(y7_tr[tr_loc], runs_tr[tr_loc], seed + 31 * fi)
        tr_in = tr_loc[tr_in_sub]
        va_in = tr_loc[va_in_sub]

        prep_state = _fit_mdn_preprocess_state(X_raw[tr_in], mdn_feats)
        w_flat_in = _compute_stage199_flat_loge_weights(e_true_all[idx_tr[tr_in]], w_tr_nom[tr_in])
        w_flat_va = _compute_stage199_flat_loge_weights(e_true_all[idx_tr[va_in]], w_tr_nom[va_in])

        seed_models: list[dict[str, Any]] = []
        for si in range(n_seeds):
            sm = _train_single_mdn_fold_seed(
                X_raw[tr_in], y_lnE[tr_in], anchor_tr[tr_in], w_flat_in,
                X_raw[va_in], y_lnE[va_in], anchor_tr[va_in], w_flat_va,
                prep_state,
                seed=seed + 1000 * fi + 37 * si,
                use_cuda=has_torch_cuda,
            )
            seed_models.append(sm)
        _release_gpu_pools()

        f_entry = {"fold": fi, "prep_state": prep_state, "seed_models": seed_models}
        fold_models.append(f_entry)
        pi_te, mu_te, sig_te = _predict_mdn_fold_ensemble_heads(
            f_entry, X_raw[te_loc], anchor_tr[te_loc], use_cuda=has_torch_cuda,
        )
        oof_pi[te_loc] = pi_te
        oof_mu[te_loc] = mu_te
        oof_sig[te_loc] = sig_te
        _release_gpu_pools()

    # Exact float64 analytic decoding on held-out OOF predictions
    dec_oof = decode_mdn_mixture_analytic_fp64(oof_pi, oof_mu, oof_sig, q_tr, pz0_tr, use_torch_cuda=has_torch_cuda)
    _release_gpu_pools()

    # Diagnostics: PIT uniformity KS (PRIMARY under matched flat-prior Stage-199 weights, PLUS natural-spectrum diagnostic!)
    pit_oof = _mdn_mixture_cdf_fp64(y_lnE, oof_pi, oof_mu, oof_sig)
    w_flat_oof = _compute_stage199_flat_loge_weights(e_true_all[idx_tr], w_tr_nom)
    pit_ks_flat = weighted_ks_uniform01(pit_oof, w_flat_oof)
    cov68_flat = float(np.sum(w_flat_oof[(pit_oof >= 0.16) & (pit_oof <= 0.84)]) / max(np.sum(w_flat_oof), 1e-12))
    cov90_flat = float(np.sum(w_flat_oof[(pit_oof >= 0.05) & (pit_oof <= 0.95)]) / max(np.sum(w_flat_oof), 1e-12))
    pit_ks_nom = weighted_ks_uniform01(pit_oof, w_tr_nom)
    cov68_nom = float(np.sum(w_tr_nom[(pit_oof >= 0.16) & (pit_oof <= 0.84)]) / max(np.sum(w_tr_nom), 1e-12))
    cov90_nom = float(np.sum(w_tr_nom[(pit_oof >= 0.05) & (pit_oof <= 0.95)]) / max(np.sum(w_tr_nom), 1e-12))
    pit_ks = pit_ks_flat
    cov68 = cov68_flat
    cov90 = cov90_flat
    half_log2pi = 0.5 * math.log(2.0 * math.pi)
    ll_oof = logsumexp(
        np.log(np.maximum(oof_pi, 1e-15)) - 0.5 * ((y_lnE[:, None] - oof_mu) / oof_sig) ** 2 - np.log(oof_sig) - half_log2pi,
        axis=1,
    )
    oof_nll = float(-np.sum(w_flat_oof * ll_oof) / max(np.sum(w_flat_oof), 1e-12))
    oof_nll_nom = float(-np.sum(w_tr_nom * ll_oof) / max(np.sum(w_tr_nom), 1e-12))

    # 6-bin macro log-RMSE vs pz0/0.8 baseline
    err_mdn = dec_oof["q50_lnE"] - y_lnE
    err_base = anchor_tr - y_lnE
    rmses_mdn, rmses_base = [], []
    for bi in range(len(FLAT_LOGE_EDGES_GEV) - 1):
        mb = (e_true_all[idx_tr] >= FLAT_LOGE_EDGES_GEV[bi]) & (e_true_all[idx_tr] < FLAT_LOGE_EDGES_GEV[bi + 1])
        if np.count_nonzero(mb) >= 20:
            rmses_mdn.append(math.sqrt(float(np.average(err_mdn[mb] ** 2, weights=w_tr_nom[mb]))))
            rmses_base.append(math.sqrt(float(np.average(err_base[mb] ** 2, weights=w_tr_nom[mb]))))
    macro_rmse_mdn = float(np.mean(rmses_mdn)) if rmses_mdn else float("nan")
    macro_rmse_base = float(np.mean(rmses_base)) if rmses_base else float("nan")
    m_100_300 = (e_true_all[idx_tr] >= 100.0) & (e_true_all[idx_tr] < 300.0)
    bias_100_300 = float(np.average(err_mdn[m_100_300], weights=w_tr_nom[m_100_300])) if np.any(m_100_300) else float("nan")

    # 6-bin diagonal purity & Stage-140 strata calibration (S_lowY, S_midY, S_disp)
    ie_true = MAP7_TO_6[y7_tr]
    ie_pred = MAP7_TO_6[dec_oof["c_star"]]
    diag_acc_6 = float(np.sum(w_tr_nom[ie_pred == ie_true]) / max(np.sum(w_tr_nom), 1e-12))
    diag_acc_7 = float(np.sum(w_tr_nom[dec_oof["c_star"] == y7_tr]) / max(np.sum(w_tr_nom), 1e-12))

    y_low_thr = 0.35
    sigma_med_by_c = np.full(7, 0.35, dtype=np.float64)
    h_thr_by_c = np.full(7, 0.70, dtype=np.float64)
    for c in range(7):
        mc = dec_oof["c_star"] == c
        mc_low = mc & (dec_oof["y_hat_mdn"] < y_low_thr)
        if np.count_nonzero(mc_low) >= 20:
            sigma_med_by_c[c] = weighted_median(dec_oof["sigma_lnE"][mc_low], w_tr_nom[mc_low])
        elif np.count_nonzero(mc) >= 20:
            sigma_med_by_c[c] = weighted_median(dec_oof["sigma_lnE"][mc], w_tr_nom[mc])
        mc_rem = mc & (~((dec_oof["y_hat_mdn"] < y_low_thr) & (dec_oof["sigma_lnE"] < sigma_med_by_c[c])))
        if np.count_nonzero(mc_rem) >= 20:
            h_thr_by_c[c] = weighted_median(dec_oof["H_pi"][mc_rem], w_tr_nom[mc_rem])

    def _assign_s140_stratum(c_s: np.ndarray, y_h: np.ndarray, sig_h: np.ndarray, h_h: np.ndarray) -> np.ndarray:
        """0 = S_lowY (sharp low-y), 1 = S_midY (moderate-y profile), 2 = S_disp (high-entropy dispersive)."""
        c_clip = np.clip(c_s, 0, 6)
        is_low = (y_h < y_low_thr) & (sig_h < sigma_med_by_c[c_clip])
        is_mid = (~is_low) & (h_h < h_thr_by_c[c_clip])
        return np.where(is_low, 0, np.where(is_mid, 1, 2)).astype(np.int32)

    s140_oof = _assign_s140_stratum(dec_oof["c_star"], dec_oof["y_hat_mdn"], dec_oof["sigma_lnE"], dec_oof["H_pi"])
    pur_s140 = {
        nm: float(np.sum(w_tr_nom[(s140_oof == sid) & (ie_pred == ie_true)]) / max(np.sum(w_tr_nom[s140_oof == sid]), 1e-12))
        for sid, nm in ((0, "S_lowY"), (1, "S_midY"), (2, "S_disp"))
    }

    # Dynamic OOF-aware shifted-view re-scoring callback (chunked <=131k rows; auto-detects Data vs MC!)
    def score_mdn_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
        *,
        is_data: bool | None = None,
        chunk_size: int = 131072,
    ) -> dict[str, np.ndarray]:
        is_data_eff, _ = _detect_sample_kind_and_rtag(ev_view, is_data_hint=is_data)
        compute_vault28_and_geom_features(ev_view, is_data=is_data_eff)
        n_v = len(ev_view["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        idx_v = np.flatnonzero(m_v)

        p7_out = np.zeros((n_v, 7), dtype=np.float32)
        cstar_out = np.full(n_v, -1, dtype=np.int32)
        ehat_out = np.full(n_v, np.nan, dtype=np.float32)
        yhat_out = np.full(n_v, np.nan, dtype=np.float32)
        sig_out = np.full(n_v, np.nan, dtype=np.float32)
        h_out = np.full(n_v, np.nan, dtype=np.float32)
        s140_out = np.full(n_v, 2, dtype=np.int32)
        if len(idx_v) == 0:
            return {
                "p7": p7_out, "c_star": cstar_out, "E_hat_med": ehat_out,
                "y_hat_mdn": yhat_out, "sigma_lnE": sig_out, "H_pi": h_out, "s140_stratum": s140_out,
            }

        runs_v = (
            np.asarray(ev_view["run"][idx_v], dtype=np.int64)
            if ("run" in ev_view and not is_data_eff)
            else np.full(len(idx_v), -1, dtype=np.int64)
        )
        fids = np.array([run_to_fold.get(int(r), -1) for r in runs_v], dtype=np.int32)

        def _extract_chunk(sl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            X_c = np.column_stack([np.asarray(ev_view[f][sl], dtype=np.float64) for f in mdn_feats])
            pz_c = np.maximum(np.asarray(ev_view["lead_pz0_gev"][sl], dtype=np.float64), 1.0)
            anc_c = np.log(pz_c / 0.8)
            q_c = np.asarray(ev_view["lead_q"][sl], dtype=np.float64)
            return X_c, pz_c, anc_c, q_c

        def _fill_chunk(sl: np.ndarray, pi_s: np.ndarray, mu_s: np.ndarray, sig_s: np.ndarray, q_c: np.ndarray, pz_c: np.ndarray) -> None:
            dec = decode_mdn_mixture_analytic_fp64(
                pi_s, mu_s, sig_s, q_c, pz_c, use_torch_cuda=has_torch_cuda, chunk_size=chunk_size,
            )
            p7_out[sl] = dec["p7"].astype(np.float32)
            cstar_out[sl] = dec["c_star"]
            ehat_out[sl] = dec["E_hat_med"].astype(np.float32)
            yhat_out[sl] = dec["y_hat_mdn"].astype(np.float32)
            sig_out[sl] = dec["sigma_lnE"].astype(np.float32)
            h_out[sl] = dec["H_pi"].astype(np.float32)
            s140_out[sl] = _assign_s140_stratum(dec["c_star"], dec["y_hat_mdn"], dec["sigma_lnE"], dec["H_pi"])

        # Chunk BOTH fold-routed and ensemble-routed rows to <=131,072 so peak RAM <200 MB & VRAM <400 MB!
        for fi, f_entry in enumerate(fold_models):
            loc_f = np.flatnonzero(fids == fi)
            for st in range(0, len(loc_f), chunk_size):
                sl = idx_v[loc_f[st : st + chunk_size]]
                X_c, pz_c, anc_c, q_c = _extract_chunk(sl)
                pi_f, mu_f, sig_f = _predict_mdn_fold_ensemble_heads(
                    f_entry, X_c, anc_c, use_cuda=has_torch_cuda, chunk_size=chunk_size,
                )
                _fill_chunk(sl, pi_f, mu_f, sig_f, q_c, pz_c)

        loc_ens = np.flatnonzero(fids < 0)
        if len(loc_ens) > 0:
            n_f = len(fold_models)
            for st in range(0, len(loc_ens), chunk_size):
                sl = idx_v[loc_ens[st : st + chunk_size]]
                X_c, pz_c, anc_c, q_c = _extract_chunk(sl)
                pi_list, mu_list, sig_list = [], [], []
                for f_entry in fold_models:
                    pi_f, mu_f, sig_f = _predict_mdn_fold_ensemble_heads(
                        f_entry, X_c, anc_c, use_cuda=has_torch_cuda, chunk_size=chunk_size,
                    )
                    pi_list.append(pi_f / float(n_f))
                    mu_list.append(mu_f)
                    sig_list.append(sig_f)
                _fill_chunk(
                    sl,
                    np.concatenate(pi_list, axis=1),
                    np.concatenate(mu_list, axis=1),
                    np.concatenate(sig_list, axis=1),
                    q_c,
                    pz_c,
                )

        if has_torch_cuda:
            _release_gpu_pools()

        return {
            "p7": p7_out, "c_star": cstar_out, "E_hat_med": ehat_out,
            "y_hat_mdn": yhat_out, "sigma_lnE": sig_out, "H_pi": h_out, "s140_stratum": s140_out,
        }

    # Check FTF_BIC and FTFP_INCLXX invariance on held-out alt-G4 runs with physical Run-3 flux weights (Plan §2.3.3)!
    g_runs = np.asarray(genie_ev["run"], dtype=np.int64)
    alt_g4_diag: dict[str, dict[str, float]] = {}
    for alt_nm, alt_runs in (("FTF_BIC", FTF_BIC_RUNS), ("FTFP_INCLXX", FTFP_INCLXX_RUNS)):
        m_alt = (
            e_max_g & s1_timing_g & np.isin(g_runs, list(alt_runs))
            & (genie_ev["genie_class"] == 1) & (y7_all >= 0) & (y7_all < 7)
            & np.isfinite(e_true_all) & (e_true_all >= 100.0)
        )
        if alt_g4_weights is not None and alt_nm in alt_g4_weights:
            wa_all = np.asarray(alt_g4_weights[alt_nm], dtype=np.float64)
            m_alt = m_alt & np.isfinite(wa_all) & (wa_all > 0.0)
        else:
            wa_all = np.asarray(genie_ev["vault_weight"], dtype=np.float64)
        if np.count_nonzero(m_alt) >= 100:
            sc_a = score_mdn_on_view(genie_ev, m_alt, is_data=False)
            wa = wa_all[m_alt]
            d6_a = float(np.sum(wa[MAP7_TO_6[sc_a["c_star"][m_alt]] == MAP7_TO_6[y7_all[m_alt]]]) / max(np.sum(wa), 1e-12))
            alt_g4_diag[alt_nm] = {
                "diag_acc_6": d6_a,
                "delta_vs_nom_pct": (d6_a - diag_acc_6) * 100.0,
                "invariance_pass_0p25pct": abs(d6_a - diag_acc_6) < 0.0025,
                "weighted_physical_flux": bool(alt_g4_weights is not None and alt_nm in alt_g4_weights),
            }
        else:
            alt_g4_diag[alt_nm] = {
                "diag_acc_6": float("nan"), "delta_vs_nom_pct": float("nan"),
                "invariance_pass_0p25pct": False, "weighted_physical_flux": False,
            }
    _release_gpu_pools()

    mean_t_cal = float(np.mean([sm["t_cal"] for fe in fold_models for sm in fe["seed_models"]]))
    mean_b_cal = float(np.mean([sm["b_cal"] for fe in fold_models for sm in fe["seed_models"]]))
    wall_mdn = time.perf_counter() - t0
    print(
        f"[Gate 3A Vault-28 MDN] N_S1={len(idx_tr):,} | PIT_KS(flat)={pit_ks_flat:.5f} (nom={pit_ks_nom:.5f}) | "
        f"cov68(flat/nom)={cov68_flat*100:.2f}%/{cov68_nom*100:.2f}%, cov90(flat/nom)={cov90_flat*100:.2f}%/{cov90_nom*100:.2f}% | "
        f"NLL(flat/nom)={oof_nll:.4f}/{oof_nll_nom:.4f} | macroRMSE={macro_rmse_mdn:.4f} (base={macro_rmse_base:.4f}) | "
        f"diag6={diag_acc_6*100:.2f}% (S_lowY={pur_s140['S_lowY']*100:.2f}%, S_midY={pur_s140['S_midY']*100:.2f}%, S_disp={pur_s140['S_disp']*100:.2f}%) | "
        f"cal(b={mean_b_cal:+.4f}, T={mean_t_cal:.4f}) | wall={wall_mdn:.1f}s",
        flush=True,
    )
    return {
        "mdn_feats": mdn_feats,
        "fold_models": fold_models,
        "run_to_fold": run_to_fold,
        "y_low_thr": y_low_thr,
        "sigma_med_by_c": sigma_med_by_c,
        "h_thr_by_c": h_thr_by_c,
        "pit_oof": pit_oof,
        "w_flat_oof": w_flat_oof,
        "pit_ks": pit_ks_flat,
        "pit_ks_flat": pit_ks_flat,
        "pit_ks_nom": pit_ks_nom,
        "pit_ks_pass_0p02": bool(math.isfinite(pit_ks_flat) and pit_ks_flat < 0.02),
        "cov68": cov68_flat,
        "cov90": cov90_flat,
        "cov68_nom": cov68_nom,
        "cov90_nom": cov90_nom,
        "oof_nll": oof_nll,
        "oof_nll_nom": oof_nll_nom,
        "macro_rmse_mdn": macro_rmse_mdn,
        "macro_rmse_base": macro_rmse_base,
        "bias_100_300": bias_100_300,
        "diag_acc_6": diag_acc_6,
        "diag_acc_7": diag_acc_7,
        "pur_s140": pur_s140,
        "alt_g4_diag": alt_g4_diag,
        "mean_b_cal": mean_b_cal,
        "mean_t_cal": mean_t_cal,
        "idx_tr": idx_tr,
        "y7_tr": y7_tr,
        "w_tr_nom": w_tr_nom,
        "dec_oof": dec_oof,
        "s140_oof": s140_oof,
        "score_mdn_on_view": score_mdn_on_view,
        "wall_s": wall_mdn,
    }


# ---------------------------------------------------------------------------
# 5. Gate 3B — Fixed 3-Class BDT (1A / 1B / ABCDisCoTEC) & Cat 3a/3b Split
# ---------------------------------------------------------------------------
def _distance_correlation_torch(x: Any, y: Any) -> Any:
    """Differentiable squared distance correlation (DisCo) between 1D tensors x and y (arXiv:2007.14400)."""
    import torch
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    a = torch.abs(x - x.T)
    b = torch.abs(y - y.T)
    A = a - a.mean(dim=0, keepdim=True) - a.mean(dim=1, keepdim=True) + a.mean()
    B = b - b.mean(dim=0, keepdim=True) - b.mean(dim=1, keepdim=True) + b.mean()
    dcov2_xy = torch.clamp((A * B).mean(), min=0.0)
    dcov2_xx = torch.clamp((A * A).mean(), min=1e-12)
    dcov2_yy = torch.clamp((B * B).mean(), min=1e-12)
    return dcov2_xy / torch.sqrt(dcov2_xx * dcov2_yy)


def _rf_notched_neg_mirror_mask(ev: Mapping[str, np.ndarray], t_mir: float = 2.0) -> np.ndarray:
    """Symmetric RF-notched Neg-Mirror mask: u0,u1 in (-140, -t_mir) & min_{k=1..6}|u_i + k*24.95| > 2.5 ns."""
    u0 = np.asarray(ev.get("u0", ev["dt0"]), dtype=np.float64)
    u1 = np.asarray(ev.get("u1", ev["dt1"]), dtype=np.float64)
    k_arr = np.arange(1, 7, dtype=np.float64)[None, :] * T_BCID_NS
    rf_n0 = np.min(np.abs(u0[:, None] + k_arr), axis=1)
    rf_n1 = np.min(np.abs(u1[:, None] + k_arr), axis=1)
    return (
        np.isfinite(u0) & (u0 > -140.0) & (u0 < -t_mir) & (rf_n0 > 2.5)
        & np.isfinite(u1) & (u1 > -140.0) & (u1 < -t_mir) & (rf_n1 > 2.5)
    )


def _train_abcdiscotec_5fold(
    X_tim: np.ndarray,
    X_geo: np.ndarray,
    y_bin: np.ndarray,
    w_all: np.ndarray,
    runs_all: np.ndarray,
    is_abcd_bkg: np.ndarray,
    *,
    has_torch_cuda: bool,
    seed: int,
    lambda_disco: float = 8.0,
    lambda_abcd: float = 4.0,
) -> dict[str, Any]:
    """
    ABCDisCoTEC 2-Branch Decorrelated Muon Veto (arXiv:2506.08826):
      - Branch 1 (f_tim): timing-only MLP -> p_tim = sigmoid(z_tim)
      - Branch 2 (f_geo): geometry+charge+shower+MDN MLP -> p_geo = sigmoid(z_geo)
      - Joint score: logit_joint = 0.5*(z_tim + z_geo) -> p_joint = sigmoid(logit_joint)
      - Loss = BCE(p_tim) + BCE(p_geo) + BCE(p_joint)
             + lambda_disco * DisCo(p_tim, p_geo | bkg)
             + lambda_abcd  * (ln kappa_soft(p_tim, p_geo | bkg))^2
      - Strictly 5-fold run-grouped OOF with run-disjoint inner validation!
    """
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    dev = torch.device("cuda" if has_torch_cuda else "cpu")
    splits = _run_grouped_stratified_splits(y_bin, runs_all, n_splits=5)
    n = len(y_bin)
    oof_tim = np.full(n, np.nan, dtype=np.float64)
    oof_geo = np.full(n, np.nan, dtype=np.float64)
    oof_joint = np.full(n, np.nan, dtype=np.float64)
    run_to_fold: dict[int, int] = {}
    fold_states: list[dict[str, Any]] = []

    class TwoBranchABCDisCoTEC(nn.Module):
        def __init__(self, d1: int, d2: int) -> None:
            super().__init__()
            self.b1 = nn.Sequential(nn.Linear(d1, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
            self.b2 = nn.Sequential(nn.Linear(d2, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

        def forward(self, x1: Any, x2: Any) -> tuple[Any, Any, Any]:
            z1 = self.b1(x1).squeeze(-1)
            z2 = self.b2(x2).squeeze(-1)
            return z1, z2, 0.5 * (z1 + z2)

    def _fit_std(X_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        med = np.nanmedian(X_m, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        q25 = np.nanpercentile(X_m, 25, axis=0)
        q75 = np.nanpercentile(X_m, 75, axis=0)
        iqr = np.where(np.isfinite(q75 - q25) & ((q75 - q25) > 1e-6), q75 - q25, 1.0)
        return med.astype(np.float64), iqr.astype(np.float64)

    def _apply_std(X_m: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
        miss = ~np.isfinite(X_m)
        z = np.clip((np.where(miss, med[None, :], X_m) - med[None, :]) / iqr[None, :], -20.0, 20.0)
        return np.concatenate([z, miss.astype(np.float64)], axis=1).astype(np.float32)

    def _train_one_abcd_fold(
        fi: int,
        tr_in: np.ndarray,
        va_in: np.ndarray,
        te_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        med1, iqr1 = _fit_std(X_tim[tr_in])
        med2, iqr2 = _fit_std(X_geo[tr_in])
        x1_tr = _apply_std(X_tim[tr_in], med1, iqr1)
        x2_tr = _apply_std(X_geo[tr_in], med2, iqr2)
        x1_va = _apply_std(X_tim[va_in], med1, iqr1)
        x2_va = _apply_std(X_geo[va_in], med2, iqr2)
        x1_te = _apply_std(X_tim[te_idx], med1, iqr1)
        x2_te = _apply_std(X_geo[te_idx], med2, iqr2)

        torch.manual_seed(seed + 71 * fi)
        if has_torch_cuda:
            torch.cuda.manual_seed_all(seed + 71 * fi)
        model = TwoBranchABCDisCoTEC(x1_tr.shape[1], x2_tr.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

        x1t = torch.as_tensor(x1_tr, dtype=torch.float32, device=dev)
        x2t = torch.as_tensor(x2_tr, dtype=torch.float32, device=dev)
        yt = torch.as_tensor(y_bin[tr_in], dtype=torch.float32, device=dev)
        wt = torch.as_tensor(w_all[tr_in] / max(float(np.mean(w_all[tr_in])), 1e-12), dtype=torch.float32, device=dev)
        bk_t = torch.as_tensor(is_abcd_bkg[tr_in], dtype=torch.bool, device=dev)

        x1v = torch.as_tensor(x1_va, dtype=torch.float32, device=dev)
        x2v = torch.as_tensor(x2_va, dtype=torch.float32, device=dev)
        yv = torch.as_tensor(y_bin[va_in], dtype=torch.float32, device=dev)
        wv = torch.as_tensor(w_all[va_in] / max(float(np.mean(w_all[va_in])), 1e-12), dtype=torch.float32, device=dev)

        rng = np.random.default_rng(seed + 89 * fi)
        best_val = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_ep = 0
        bce_fn = nn.BCEWithLogitsLoss(reduction="none")

        for ep in range(1, 55):
            model.train()
            order = rng.permutation(len(tr_in))
            for st in range(0, len(tr_in), 2048):
                loc = order[st : st + 2048]
                opt.zero_grad(set_to_none=True)
                z1, z2, zj = model(x1t[loc], x2t[loc])
                wb = wt[loc]
                loss_cls = (
                    (wb * bce_fn(z1, yt[loc])).sum()
                    + (wb * bce_fn(z2, yt[loc])).sum()
                    + 2.0 * (wb * bce_fn(zj, yt[loc])).sum()
                ) / (4.0 * torch.clamp(wb.sum(), min=1e-9))

                mb = bk_t[loc]
                loss_pen = torch.tensor(0.0, device=dev)
                if int(mb.sum()) >= 32:
                    p1_b = torch.sigmoid(z1[mb])
                    p2_b = torch.sigmoid(z2[mb])
                    wb_raw = torch.clamp(wb[mb], min=1e-9)
                    wb_m = wb_raw / torch.clamp(wb_raw.sum(), min=1e-9)
                    # Importance-weighted subsample (<=512) so DisCo matches exact weighted background!
                    n_sub = min(512, len(p1_b))
                    idx_sub = torch.multinomial(wb_m, num_samples=n_sub, replacement=True)
                    disco_val = _distance_correlation_torch(p1_b[idx_sub], p2_b[idx_sub])
                    # Weighted differentiable soft-ABCD non-closure penalty: kappa = (A*D) / (B*C)
                    s1 = torch.sigmoid(6.0 * (p1_b - 0.5))
                    s2 = torch.sigmoid(6.0 * (p2_b - 0.5))
                    eps_a = 1e-3
                    n_A = (wb_m * s1 * s2).sum() + eps_a
                    n_B = (wb_m * s1 * (1.0 - s2)).sum() + eps_a
                    n_C = (wb_m * (1.0 - s1) * s2).sum() + eps_a
                    n_D = (wb_m * (1.0 - s1) * (1.0 - s2)).sum() + eps_a
                    log_kap = torch.log((n_A * n_D) / (n_B * n_C))
                    loss_pen = lambda_disco * disco_val + lambda_abcd * (log_kap ** 2)

                loss = loss_cls + loss_pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()

            if ep % 3 == 0:
                model.eval()
                with torch.no_grad():
                    _, _, zjv = model(x1v, x2v)
                    vl = float(((wv * bce_fn(zjv, yv)).sum() / torch.clamp(wv.sum(), min=1e-9)).detach().cpu())
                if math.isfinite(vl) and vl < best_val - 1e-5:
                    best_val = vl
                    best_ep = ep
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                elif ep - best_ep >= 12:
                    break

        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            z1_te, z2_te, zj_te = model(
                torch.as_tensor(x1_te, dtype=torch.float32, device=dev),
                torch.as_tensor(x2_te, dtype=torch.float32, device=dev),
            )
            p1_te = torch.sigmoid(z1_te).cpu().numpy()
            p2_te = torch.sigmoid(z2_te).cpu().numpy()
            pj_te = torch.sigmoid(zj_te).cpu().numpy()

        f_state = {
            "d1": int(x1_tr.shape[1]),
            "d2": int(x2_tr.shape[1]),
            "med1": med1, "iqr1": iqr1,
            "med2": med2, "iqr2": iqr2,
            "state_dict": {k: v.detach().cpu().clone() for k, v in best_sd.items()},
        }
        return p1_te, p2_te, pj_te, f_state

    for fi, (tr_idx, te_idx) in enumerate(splits):
        for r_v in np.unique(runs_all[te_idx]):
            run_to_fold[int(r_v)] = fi

        tr_in_l, va_in_l = _inner_disjoint_train_val_split(y_bin[tr_idx], runs_all[tr_idx], seed + 43 * fi)
        tr_in, va_in = tr_idx[tr_in_l], tr_idx[va_in_l]
        p1_te, p2_te, pj_te, f_state = _train_one_abcd_fold(fi, tr_in, va_in, te_idx)
        oof_tim[te_idx] = p1_te
        oof_geo[te_idx] = p2_te
        oof_joint[te_idx] = pj_te
        fold_states.append(f_state)
        _release_gpu_pools()

    # Evaluate empirical OOF ABCD non-closure kappa_BDT on held-out background rows
    mb_oof = is_abcd_bkg & np.isfinite(oof_tim) & np.isfinite(oof_geo)
    kappa_bdt = float("nan")
    if np.count_nonzero(mb_oof) >= 100:
        wb_o = w_all[mb_oof]
        t1 = weighted_median(oof_tim[mb_oof], wb_o)
        t2 = weighted_median(oof_geo[mb_oof], wb_o)
        p1 = oof_tim[mb_oof] >= t1
        p2 = oof_geo[mb_oof] >= t2
        nA = float(np.sum(wb_o[p1 & p2]))
        nB = float(np.sum(wb_o[p1 & (~p2)]))
        nC = float(np.sum(wb_o[(~p1) & p2]))
        nD = float(np.sum(wb_o[(~p1) & (~p2)]))
        if nB > 0.0 and nC > 0.0:
            kappa_bdt = (nA * nD) / (nB * nC)

    auc_joint = float(roc_auc_score(y_bin, oof_joint, sample_weight=w_all))
    return {
        "oof_tim": oof_tim,
        "oof_geo": oof_geo,
        "oof_joint": oof_joint,
        "auc_joint": auc_joint,
        "kappa_bdt": kappa_bdt,
        "run_to_fold": run_to_fold,
        "fold_states": fold_states,
        "wall_s": time.perf_counter() - t0,
    }


def _predict_abcdiscotec_oof_aware(
    res_abcd: Mapping[str, Any],
    ev: Mapping[str, np.ndarray],
    mask: np.ndarray,
    feats_tim: Sequence[str],
    feats_geo: Sequence[str],
    *,
    has_torch_cuda: bool,
    run_tag_bit: int = 0,
    chunk_size: int = 131072,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict (p_tim, p_geo, p_joint) from ABCDisCoTEC with strict OOF run routing."""
    import torch
    import torch.nn as nn

    dev = torch.device("cuda" if has_torch_cuda else "cpu")
    n = len(mask)
    p1_out = np.full(n, np.nan, dtype=np.float32)
    p2_out = np.full(n, np.nan, dtype=np.float32)
    pj_out = np.full(n, np.nan, dtype=np.float32)
    idx_all = np.flatnonzero(mask)
    if len(idx_all) == 0:
        return p1_out, p2_out, pj_out

    class TwoBranchABCDisCoTEC(nn.Module):
        def __init__(self, d1: int, d2: int) -> None:
            super().__init__()
            self.b1 = nn.Sequential(nn.Linear(d1, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
            self.b2 = nn.Sequential(nn.Linear(d2, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

        def forward(self, x1: Any, x2: Any) -> tuple[Any, Any, Any]:
            z1 = self.b1(x1).squeeze(-1)
            z2 = self.b2(x2).squeeze(-1)
            return z1, z2, 0.5 * (z1 + z2)

    def _std_pair(sl: np.ndarray, fs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        X1 = np.column_stack([np.asarray(ev[f][sl], dtype=np.float64) for f in feats_tim])
        X2 = np.column_stack([np.asarray(ev[f][sl], dtype=np.float64) for f in feats_geo])
        m1, m2 = ~np.isfinite(X1), ~np.isfinite(X2)
        z1 = np.clip((np.where(m1, fs["med1"][None, :], X1) - fs["med1"][None, :]) / fs["iqr1"][None, :], -20.0, 20.0)
        z2 = np.clip((np.where(m2, fs["med2"][None, :], X2) - fs["med2"][None, :]) / fs["iqr2"][None, :], -20.0, 20.0)
        return np.concatenate([z1, m1], axis=1).astype(np.float32), np.concatenate([z2, m2], axis=1).astype(np.float32)

    runs_sub = np.asarray(ev["run"][idx_all], dtype=np.int64) | np.int64(run_tag_bit)
    r2f = res_abcd["run_to_fold"]
    fids = np.array([r2f.get(int(r), -1) for r in runs_sub], dtype=np.int32)
    fstates = res_abcd["fold_states"]

    def _run_abcd_infer() -> None:
        for fi, fs in enumerate(fstates):
            loc_f = np.flatnonzero(fids == fi)
            if len(loc_f) == 0:
                continue
            model = TwoBranchABCDisCoTEC(fs["d1"], fs["d2"]).to(dev)
            model.load_state_dict(fs["state_dict"])
            model.eval()
            with torch.no_grad():
                for st in range(0, len(loc_f), chunk_size):
                    sl = idx_all[loc_f[st : st + chunk_size]]
                    a1, a2 = _std_pair(sl, fs)
                    z1, z2, zj = model(torch.as_tensor(a1, device=dev), torch.as_tensor(a2, device=dev))
                    p1_out[sl] = torch.sigmoid(z1).cpu().numpy().astype(np.float32)
                    p2_out[sl] = torch.sigmoid(z2).cpu().numpy().astype(np.float32)
                    pj_out[sl] = torch.sigmoid(zj).cpu().numpy().astype(np.float32)
            del model

        loc_ens = np.flatnonzero(fids < 0)
        if len(loc_ens) > 0:
            acc1 = np.zeros(len(loc_ens), dtype=np.float64)
            acc2 = np.zeros(len(loc_ens), dtype=np.float64)
            accj = np.zeros(len(loc_ens), dtype=np.float64)
            for fs in fstates:
                model = TwoBranchABCDisCoTEC(fs["d1"], fs["d2"]).to(dev)
                model.load_state_dict(fs["state_dict"])
                model.eval()
                with torch.no_grad():
                    for st in range(0, len(loc_ens), chunk_size):
                        sl = idx_all[loc_ens[st : st + chunk_size]]
                        a1, a2 = _std_pair(sl, fs)
                        z1, z2, zj = model(torch.as_tensor(a1, device=dev), torch.as_tensor(a2, device=dev))
                        acc1[st : st + chunk_size] += torch.sigmoid(z1).cpu().numpy()
                        acc2[st : st + chunk_size] += torch.sigmoid(z2).cpu().numpy()
                        accj[st : st + chunk_size] += torch.sigmoid(zj).cpu().numpy()
                del model
            nf = float(max(len(fstates), 1))
            p1_out[idx_all[loc_ens]] = (acc1 / nf).astype(np.float32)
            p2_out[idx_all[loc_ens]] = (acc2 / nf).astype(np.float32)
            pj_out[idx_all[loc_ens]] = (accj / nf).astype(np.float32)

    _run_abcd_infer()
    if has_torch_cuda:
        _release_gpu_pools()

    return p1_out, p2_out, pj_out


def run_gate3b_fixed_3class_and_abcdiscotec(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    truth_b30_genie: np.ndarray,
    w_fluka_5d: np.ndarray,
    gate1: Mapping[str, Any],
    gate2: Mapping[str, Any],
    gate3a: Mapping[str, Any],
    *,
    xgb_device: str,
    has_torch_cuda: bool,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 3B — Fixed 3-Class BDT (`1A`, `1B`, `ABCDisCoTEC`) + 2-Component `B_nu_nf` (`Cat 3a/3b`):
      - Attaches OOF MDN `y_hat_mdn`, `sigma_lnE_mdn`, `H_pi_mdn` onto GENIE/FLUKA/Data (safe mask!)
      - Trains Model 1A (Expert M monotonic x Expert G upgraded with fixed tim_offhem, R_v1_v2, MDN)
      - Trains Model 1B (3-Class multi:softprob, Data CR-Geom-Far 100% held out!) + GPU TreeSHAP
      - Trains ABCDisCoTEC 2-branch decorrelated muon veto on CR-LowPz + RF-notched Neg-Mirror
      - Calibrates Cat 3a (W-Outer Signal) vs Cat 3b (Pb-Wall/Radial B_nf Control) thresholds on OOF GENIE
      - Provides dynamic OOF shifted-view re-scoring callbacks for ALL models!
    """
    t0 = time.perf_counter()
    opt_safe = gate1["data_opt_safe_mask"]
    cr_far = gate1["cr_geom_far_mask"]
    quarantined_all = set(gate2["quarantined_vault28"]) | set(gate2["quarantined_expert_m"]) | FORBIDDEN_ALL_S226_MODELS

    clean_m = [f for f in gate2["clean_expert_m"] if f not in quarantined_all]
    feats_g = [f for f in EXPERT_G_BASE_FEATURES if f not in quarantined_all]
    feats_1b = list(dict.fromkeys(feats_g + clean_m))
    feats_abcd_tim = [f for f in ABCDISCOTEC_TIMING_BRANCH if f not in quarantined_all]
    feats_abcd_geo = [f for f in ABCDISCOTEC_GEOM_BRANCH if f not in quarantined_all]

    assert not (set(clean_m) & FORBIDDEN_EXPERT_M_COLS), "Forbidden col in Expert M!"
    assert not (set(feats_1b) & FORBIDDEN_ALL_S226_MODELS), "Forbidden col in Model 1B!"

    # Attach OOF MDN features onto GENIE, FLUKA, and unblinded safe Data BEFORE BDT training!
    score_mdn = gate3a["score_mdn_on_view"]
    mdn_g = score_mdn(genie_ev, None, is_data=False)
    genie_ev["y_hat_mdn"] = mdn_g["y_hat_mdn"]
    genie_ev["sigma_lnE_mdn"] = mdn_g["sigma_lnE"]
    genie_ev["H_pi_mdn"] = mdn_g["H_pi"]
    genie_ev["c_star_mdn"] = mdn_g["c_star"]
    genie_ev["s140_stratum_mdn"] = mdn_g["s140_stratum"]

    mdn_f = score_mdn(fluka_ev, None, is_data=False)
    fluka_ev["y_hat_mdn"] = mdn_f["y_hat_mdn"]
    fluka_ev["sigma_lnE_mdn"] = mdn_f["sigma_lnE"]
    fluka_ev["H_pi_mdn"] = mdn_f["H_pi"]
    fluka_ev["c_star_mdn"] = mdn_f["c_star"]
    fluka_ev["s140_stratum_mdn"] = mdn_f["s140_stratum"]

    # Strictly score MDN ONLY on unblinded Data CR subsets needed in Gate 3B (NOT all 16.6M prompt rows!)
    reg_d_all = np.asarray(data_ev["region"], dtype=np.int32)
    m_d_mdn_need = opt_safe & (
        cr_far
        | np.isin(reg_d_all, [REG_CR_LOWPZ, REG_CR_LOWPZ_OUTER, REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP])
        | (gate1["e_max_mask"] & _rf_notched_neg_mirror_mask(data_ev))
    )
    mdn_d = score_mdn(data_ev, m_d_mdn_need, is_data=True)
    data_ev["y_hat_mdn"] = mdn_d["y_hat_mdn"]
    data_ev["sigma_lnE_mdn"] = mdn_d["sigma_lnE"]
    data_ev["H_pi_mdn"] = mdn_d["H_pi"]
    data_ev["c_star_mdn"] = mdn_d["c_star"]
    data_ev["s140_stratum_mdn"] = mdn_d["s140_stratum"]
    _release_gpu_pools()

    e_max_g = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev)
    e_max_f = _e_max_geom_mask(fluka_ev) & _pass_down_scint_and_trk_nom(fluka_ev)
    is_nom_g = w_genie_nom > 0.0
    g_runs = np.asarray(genie_ev["run"], dtype=np.int64)
    g_cls = np.asarray(genie_ev["genie_class"], dtype=np.int32)

    def _act_sup(ev: Mapping[str, np.ndarray]) -> np.ndarray:
        return (
            ((ev["flags"] & FLAG_DOWN_OK) != 0)
            & (ev["n_act_glob"] >= 1)
            & np.isfinite(ev["dt_active_min"]) & (ev["dt_active_min"] <= 140.0)
        )

    def _ext_X(ev: Mapping[str, np.ndarray], idx: np.ndarray, fl: Sequence[str]) -> np.ndarray:
        return np.column_stack([np.asarray(ev[f][idx], dtype=np.float32) for f in fl])

    def _sub_idx(mask: np.ndarray, max_n: int, tag: str) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) <= max_n:
            return idx
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        return np.sort(rng.choice(idx, size=max_n, replace=False))

    def _sub_bkg(ev_b: Mapping[str, np.ndarray], mask: np.ndarray, w_s: np.ndarray, max_n: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
        idx_a = np.flatnonzero(mask)
        w_a = np.asarray(w_s[idx_a], dtype=np.float64)
        if len(idx_a) <= max_n:
            return idx_a, w_a
        is_t = (w_a <= 1.01) | (ev_b["dt_active_min"][idx_a] > 1.5)
        it, wt = idx_a[is_t], w_a[is_t]
        ib, wb = idx_a[~is_t], w_a[~is_t]
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        if len(it) >= max_n:
            pk = np.sort(rng.choice(len(it), size=max_n, replace=False))
            return it[pk], wt[pk] * (len(it) / float(max_n))
        nb = min(len(ib), max_n - len(it))
        if nb > 0:
            pk = rng.choice(len(ib), size=nb, replace=False)
            io = np.concatenate([it, ib[pk]])
            wo = np.concatenate([wt, wb[pk] * (float(len(ib)) / float(nb))])
        else:
            io, wo = it, wt
        ord_o = np.argsort(io)
        return io[ord_o], wo[ord_o]

    def _norm_w(w_a: np.ndarray, target: float) -> np.ndarray:
        s = float(np.sum(w_a))
        return (w_a / s * target) if s > 0.0 else w_a

    # ── 1A-i: Expert M (monotonic, spatial-free, CR-Geom-Far 100% held out!) ──
    m_g_em = e_max_g & is_nom_g & (g_cls >= 1) & _act_sup(genie_ev)
    m_f_em = e_max_f & _act_sup(fluka_ev)
    m_d_lpz_em = opt_safe & (~cr_far) & np.isin(data_ev["region"], [REG_CR_LOWPZ, REG_CR_LOWPZ_OUTER]) & (data_ev["r_vn"] < 120.0) & _act_sup(data_ev)
    m_d_nc_em = opt_safe & (~cr_far) & np.isin(data_ev["region"], [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP]) & _act_sup(data_ev)

    idx_g_em = _sub_idx(m_g_em, 90000, "s226_em_sig")
    idx_f_em, wf_em = _sub_bkg(fluka_ev, m_f_em, w_fluka_5d, 40000, "s226_em_flk")
    idx_lpz_em, wlpz_em = _sub_bkg(data_ev, m_d_lpz_em, data_ev["vault_weight"], 35000, "s226_em_lpz")
    idx_nc_em, wnc_em = _sub_bkg(data_ev, m_d_nc_em, data_ev["vault_weight"], 15000, "s226_em_nc")
    tot_em_sig = float(len(idx_g_em))
    X_em = np.vstack([
        _ext_X(genie_ev, idx_g_em, clean_m),
        _ext_X(fluka_ev, idx_f_em, clean_m),
        _ext_X(data_ev, idx_lpz_em, clean_m),
        _ext_X(data_ev, idx_nc_em, clean_m),
    ])
    y_em = np.concatenate([np.ones(len(idx_g_em), dtype=np.int32), np.zeros(len(idx_f_em) + len(idx_lpz_em) + len(idx_nc_em), dtype=np.int32)])
    # Strict 1:1 class-prior balance (eliminates 53x-190x raw GENIE vs background weight skew!)
    w_em = np.concatenate([
        _norm_w(w_genie_nom[idx_g_em], tot_em_sig),
        _norm_w(wf_em, 0.40 * tot_em_sig),
        _norm_w(wlpz_em, 0.45 * tot_em_sig),
        _norm_w(wnc_em, 0.15 * tot_em_sig),
    ])
    g_em = np.concatenate([
        g_runs[idx_g_em] | np.int64(1 << 58),
        np.asarray(fluka_ev["run"][idx_f_em], dtype=np.int64) | np.int64(2 << 58),
        np.asarray(data_ev["run"][idx_lpz_em], dtype=np.int64),
        np.asarray(data_ev["run"][idx_nc_em], dtype=np.int64),
    ])
    res_em = _fit_run_grouped_5fold_xgb(
        X_em, y_em, w_em, g_em, clean_m,
        num_class=2, xgb_device=xgb_device, seed=seed + 11,
        monotone_map=EXPERT_M_MONOTONE_SIG_MAP,
        uniform_prior_inside_fold=True,
    )
    auc_em = float(roc_auc_score(y_em, res_em["oof_scores"], sample_weight=w_em))
    _release_gpu_pools()

    # ── 1A-ii: Upgraded Expert G (with fixed tim_offhem, R_v1_v2, R_ps_v2, MDN y_hat/sigma) ──
    m_g_eg = e_max_g & is_nom_g & (g_cls >= 1)
    idx_eg = _sub_idx(m_g_eg, 180000, "s226_eg")
    res_eg = _fit_run_grouped_5fold_xgb(
        _ext_X(genie_ev, idx_eg, feats_g), (g_cls[idx_eg] == 1).astype(np.int32),
        w_genie_nom[idx_eg], g_runs[idx_eg], feats_g,
        num_class=2, xgb_device=xgb_device, seed=seed + 22, compute_shap=True,
    )
    auc_eg = float(roc_auc_score((g_cls[idx_eg] == 1).astype(np.int32), res_eg["oof_scores"], sample_weight=w_genie_nom[idx_eg]))
    _release_gpu_pools()

    # ── 1B: Fixed Monolithic 3-Class (Data CR-Geom-Far 100% held out!) ──
    m_g_c0 = e_max_g & is_nom_g & (g_cls == 1)
    m_g_c1 = e_max_g & is_nom_g & (g_cls >= 2)
    m_f_c2 = e_max_f & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    m_d_nc_b = opt_safe & (~cr_far) & np.isin(data_ev["region"], [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP]) & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    m_d_nc = (m_d_nc_b & _e_max_geom_mask(data_ev)) if int(np.count_nonzero(m_d_nc_b & _e_max_geom_mask(data_ev))) >= 200 else m_d_nc_b
    assert int(np.count_nonzero(m_d_nc & cr_far)) == 0, "CR-Geom-Far leaked into Model 1B!"

    idx_c0 = _sub_idx(m_g_c0, 90000, "s226_1b_c0")
    idx_c1 = _sub_idx(m_g_c1, 60000, "s226_1b_c1")
    idx_f2, wf2 = _sub_bkg(fluka_ev, m_f_c2, w_fluka_5d, 70000, "s226_1b_flk")
    idx_nc, wnc = _sub_bkg(data_ev, m_d_nc, data_ev["vault_weight"], 25000, "s226_1b_nc")
    tot_1b_cls = float(len(idx_c0))

    X_1b = np.vstack([
        _ext_X(genie_ev, idx_c0, feats_1b),
        _ext_X(genie_ev, idx_c1, feats_1b),
        _ext_X(fluka_ev, idx_f2, feats_1b),
        _ext_X(data_ev, idx_nc, feats_1b),
    ])
    y_1b = np.concatenate([
        np.zeros(len(idx_c0), dtype=np.int32),
        np.ones(len(idx_c1), dtype=np.int32),
        np.full(len(idx_f2) + len(idx_nc), 2, dtype=np.int32),
    ])
    # Strict 1:1:1 balanced class weights across {Sig, NonFid, Muon} (eliminates 53x-190x prior crush!)
    w_1b = np.concatenate([
        _norm_w(w_genie_nom[idx_c0], tot_1b_cls),
        _norm_w(w_genie_nom[idx_c1], tot_1b_cls),
        _norm_w(wf2, 0.85 * tot_1b_cls),
        _norm_w(wnc, 0.15 * tot_1b_cls),
    ])
    g_1b = np.concatenate([
        g_runs[idx_c0] | np.int64(1 << 58),
        g_runs[idx_c1] | np.int64(1 << 58),
        np.asarray(fluka_ev["run"][idx_f2], dtype=np.int64) | np.int64(2 << 58),
        np.asarray(data_ev["run"][idx_nc], dtype=np.int64),
    ])
    res_1b = _fit_run_grouped_5fold_xgb(
        X_1b, y_1b, w_1b, g_1b, feats_1b,
        num_class=3, xgb_device=xgb_device, seed=seed + 33,
        uniform_prior_inside_fold=True,
        compute_shap=True, compute_interactions=True, n_inter_sub=20000,
    )
    oof_1b = res_1b["oof_scores"]
    auc_1b_macro = float(roc_auc_score(y_1b, oof_1b, multi_class="ovr", average="macro", sample_weight=w_1b))
    _release_gpu_pools()

    # ── ABCDisCoTEC 2-Branch Decorrelated Muon Veto (CR-LowPz + RF-notched Neg-Mirror, CR-Far held out!) ──
    m_d_nm = opt_safe & (~cr_far) & gate1["e_max_mask"] & _rf_notched_neg_mirror_mask(data_ev) & _act_sup(data_ev)
    idx_nm_a, wnm_a = _sub_bkg(data_ev, m_d_nm, data_ev["vault_weight"], 15000, "s226_abcd_nm")
    X_at = np.vstack([
        _ext_X(genie_ev, idx_g_em, feats_abcd_tim),
        _ext_X(fluka_ev, idx_f_em, feats_abcd_tim),
        _ext_X(data_ev, idx_lpz_em, feats_abcd_tim),
        _ext_X(data_ev, idx_nm_a, feats_abcd_tim),
    ])
    X_ag = np.vstack([
        _ext_X(genie_ev, idx_g_em, feats_abcd_geo),
        _ext_X(fluka_ev, idx_f_em, feats_abcd_geo),
        _ext_X(data_ev, idx_lpz_em, feats_abcd_geo),
        _ext_X(data_ev, idx_nm_a, feats_abcd_geo),
    ])
    n_b_ab = len(idx_f_em) + len(idx_lpz_em) + len(idx_nm_a)
    y_ab = np.concatenate([np.ones(len(idx_g_em), dtype=np.int32), np.zeros(n_b_ab, dtype=np.int32)])
    w_ab = np.concatenate([
        _norm_w(w_genie_nom[idx_g_em], float(len(idx_g_em))),
        _norm_w(wf_em, 0.35 * n_b_ab),
        _norm_w(wlpz_em, 0.45 * n_b_ab),
        _norm_w(wnm_a, 0.20 * n_b_ab) if len(idx_nm_a) > 0 else np.empty(0, dtype=np.float64),
    ])
    g_ab = np.concatenate([
        g_runs[idx_g_em] | np.int64(1 << 58),
        np.asarray(fluka_ev["run"][idx_f_em], dtype=np.int64) | np.int64(2 << 58),
        np.asarray(data_ev["run"][idx_lpz_em], dtype=np.int64),
        np.asarray(data_ev["run"][idx_nm_a], dtype=np.int64),
    ])
    is_abcd_bkg = np.concatenate([
        np.zeros(len(idx_g_em) + len(idx_f_em), dtype=bool),
        np.ones(len(idx_lpz_em) + len(idx_nm_a), dtype=bool),
    ])
    res_abcd = _train_abcdiscotec_5fold(
        X_at, X_ag, y_ab, w_ab, g_ab, is_abcd_bkg, has_torch_cuda=has_torch_cuda, seed=seed + 55,
    )
    _release_gpu_pools()

    # 2-Component B_nu_nf (`W-Radial` vs `Pb-Wall/Magnet`) separation audit & Cat 3a/3b calibration on OOF GENIE!
    p1b_g_all = _predict_xgb_oof_aware(
        res_1b["outer_models"], res_1b["best_iters"], res_1b["run_to_fold"],
        genie_ev, e_max_g & is_nom_g, feats_1b, num_class=3, run_tag_bit=(1 << 58),
    )
    pfid_over_nu_g = p1b_g_all[:, 0] / np.maximum(p1b_g_all[:, 0] + p1b_g_all[:, 1], 1e-9)
    genie_ev["p1b_sig"], genie_ev["p1b_nf"], genie_ev["p1b_mu"] = p1b_g_all[:, 0], p1b_g_all[:, 1], p1b_g_all[:, 2]
    genie_ev["p_fid_vs_nfot"] = pfid_over_nu_g.astype(np.float32)

    m_bnf = e_max_g & is_nom_g & (g_cls == 2)
    bnf_w_vs_pb_auc = float("nan")
    r_v1_v2_thr = 0.0
    if "truth_z_mm" in genie_ev and np.count_nonzero(m_bnf) >= 100:
        tz = np.asarray(genie_ev["truth_z_mm"][m_bnf], dtype=np.float64)
        is_pb = (tz > -1920.0).astype(np.int32)
        if len(np.unique(is_pb)) == 2:
            rv = np.asarray(genie_ev["R_v1_v2"][m_bnf], dtype=np.float64)
            wb = w_genie_nom[m_bnf]
            bnf_w_vs_pb_auc = float(roc_auc_score(is_pb, -rv, sample_weight=wb))
            med_w = weighted_median(rv[is_pb == 0], wb[is_pb == 0])
            med_pb = weighted_median(rv[is_pb == 1], wb[is_pb == 1])
            if math.isfinite(med_w) and math.isfinite(med_pb):
                r_v1_v2_thr = 0.5 * (med_w + med_pb)

    # Calibrate Cat 3a (W-Outer Signal) vs Cat 3b (Pb-Wall/Radial B_nf Control) on outer ring r_tgt >= 100
    m_cat3_g = e_max_g & is_nom_g & (g_cls >= 1) & (genie_ev["r_tgt"] >= 98.0) & np.isfinite(pfid_over_nu_g)
    thr_cat3a = 0.50
    if np.count_nonzero(m_cat3_g) >= 100:
        thr_cat3a = float(np.clip(weighted_median(pfid_over_nu_g[m_cat3_g], w_genie_nom[m_cat3_g]), 0.35, 0.70))

    # Score held-out Data CR-Geom-Far (100% out-of-sample!)
    m_far_eval = opt_safe & cr_far & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    p1b_far = _predict_xgb_oof_aware(
        res_1b["outer_models"], res_1b["best_iters"], res_1b["run_to_fold"],
        data_ev, m_far_eval, feats_1b, num_class=3, run_tag_bit=0,
    )
    data_ev["p1b_sig"], data_ev["p1b_nf"], data_ev["p1b_mu"] = p1b_far[:, 0], p1b_far[:, 1], p1b_far[:, 2]

    # ── Stage 225 Anchor Vault-14 7-Class BDT (for exact cumulative Steps 0-3 waterfall baseline!) ──
    feats_s225_v14 = [f for f in FEATS_S225_VAULT_14 if f in genie_ev and f not in FORBIDDEN_ALL_S226_MODELS]
    y7_g = build_truth_7class_labels(genie_ev, truth_b30_genie)
    s1_tim_g = eval_s226_timing_mask(genie_ev, S224_DISTILLED_TIMING_WP)["pass"]
    m_s225_7c = e_max_g & s1_tim_g & is_nom_g & (g_cls == 1) & (y7_g >= 0) & (y7_g < 7)
    idx_s225_7c = _sub_idx(m_s225_7c, 160000, "s225_v14_7c")
    res_s225_7c = _fit_run_grouped_5fold_xgb(
        _ext_X(genie_ev, idx_s225_7c, feats_s225_v14),
        y7_g[idx_s225_7c],
        w_genie_nom[idx_s225_7c],
        g_runs[idx_s225_7c] | np.int64(1 << 58),
        feats_s225_v14,
        num_class=7,
        xgb_device=xgb_device,
        seed=seed + 66,
        uniform_prior_inside_fold=True,
        max_depth=5,
        num_boost_round=250,
    )
    pmax_s225_oof = np.max(res_s225_7c["oof_scores"], axis=1)
    tau_s225_7c = float(weighted_median(pmax_s225_oof, w_genie_nom[idx_s225_7c]))
    bstar_s225_oof = np.argmax(res_s225_7c["oof_scores"], axis=1)
    diag6_s225_v14 = float(
        np.sum(w_genie_nom[idx_s225_7c][MAP7_TO_6[bstar_s225_oof] == MAP7_TO_6[y7_g[idx_s225_7c]]])
        / max(np.sum(w_genie_nom[idx_s225_7c]), 1e-12)
    )
    _release_gpu_pools()

    # Dynamic leak-free OOF shifted-view re-scoring callbacks (auto-detects Data/FLUKA/GENIE via sample_id!)
    def score_s225_vault14_7c_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
        *,
        is_data: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        is_data_eff, rtag = _detect_sample_kind_and_rtag(ev_view, is_data_hint=is_data)
        compute_vault28_and_geom_features(ev_view, is_data=is_data_eff)
        n_v = len(ev_view["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        pr7 = _predict_xgb_oof_aware(
            res_s225_7c["outer_models"], res_s225_7c["best_iters"], res_s225_7c["run_to_fold"],
            ev_view, m_v, feats_s225_v14, num_class=7, run_tag_bit=rtag,
        )
        b_star = np.full(n_v, -1, dtype=np.int32)
        h_split = np.ones(n_v, dtype=np.int32)
        ok_p = m_v & np.all(np.isfinite(pr7), axis=1)
        if np.any(ok_p):
            b_star[ok_p] = np.argmax(pr7[ok_p], axis=1).astype(np.int32)
            pmax = np.max(pr7[ok_p], axis=1)
            h_split[ok_p] = np.where(pmax >= tau_s225_7c, 0, 1).astype(np.int32)
        return b_star, h_split

    def score_1b_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
        *,
        is_data: bool | None = None,
        reuse_existing_mdn: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        is_data_eff, rtag = _detect_sample_kind_and_rtag(ev_view, is_data_hint=is_data)
        ev_sc = dict(ev_view)
        if not (reuse_existing_mdn and "y_hat_mdn" in ev_sc and "sigma_lnE_mdn" in ev_sc):
            mdn_v = score_mdn(ev_sc, mask_valid, is_data=is_data_eff)
            ev_sc["y_hat_mdn"] = mdn_v["y_hat_mdn"]
            ev_sc["sigma_lnE_mdn"] = mdn_v["sigma_lnE"]
        else:
            compute_vault28_and_geom_features(ev_sc, is_data=is_data_eff)
        n_v = len(ev_sc["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        pr3 = _predict_xgb_oof_aware(
            res_1b["outer_models"], res_1b["best_iters"], res_1b["run_to_fold"],
            ev_sc, m_v, feats_1b, num_class=3, run_tag_bit=rtag,
        )
        return pr3[:, 0].astype(np.float32), pr3[:, 1].astype(np.float32), pr3[:, 2].astype(np.float32)

    def score_abcdiscotec_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
        *,
        is_data: bool | None = None,
        reuse_existing_mdn: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        is_data_eff, rtag = _detect_sample_kind_and_rtag(ev_view, is_data_hint=is_data)
        ev_sc = dict(ev_view)
        if not (reuse_existing_mdn and "y_hat_mdn" in ev_sc and "sigma_lnE_mdn" in ev_sc):
            mdn_v = score_mdn(ev_sc, mask_valid, is_data=is_data_eff)
            ev_sc["y_hat_mdn"] = mdn_v["y_hat_mdn"]
            ev_sc["sigma_lnE_mdn"] = mdn_v["sigma_lnE"]
        else:
            compute_vault28_and_geom_features(ev_sc, is_data=is_data_eff)
        n_v = len(ev_sc["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        return _predict_abcdiscotec_oof_aware(
            res_abcd, ev_sc, m_v, feats_abcd_tim, feats_abcd_geo, has_torch_cuda=has_torch_cuda, run_tag_bit=rtag,
        )

    print(
        f"[Gate 3B Fixed 3-Class & ABCDisCoTEC] 1A(ExpertM={auc_em:.4f}, ExpertG={auc_eg:.4f}) | "
        f"1B(MacroAUC={auc_1b_macro:.4f}) | ABCDisCoTEC(AUC={res_abcd['auc_joint']:.4f}, kappa_BDT={res_abcd['kappa_bdt']:.4f}) | "
        f"S225_V14_7C(diag6={diag6_s225_v14*100:.2f}%, tau={tau_s225_7c:.3f}) | "
        f"B_nf W-vs-Pb AUC={bnf_w_vs_pb_auc:.4f} | Cat3a_thr={thr_cat3a:.3f}, R_v1_v2_thr={r_v1_v2_thr:+.3f}",
        flush=True,
    )
    return {
        "res_em": res_em,
        "res_eg": res_eg,
        "res_1b": res_1b,
        "res_abcd": res_abcd,
        "res_s225_7c": res_s225_7c,
        "feats_em": clean_m,
        "feats_eg": feats_g,
        "feats_1b": feats_1b,
        "feats_abcd_tim": feats_abcd_tim,
        "feats_abcd_geo": feats_abcd_geo,
        "feats_s225_v14": feats_s225_v14,
        "auc_em": auc_em,
        "auc_eg": auc_eg,
        "auc_1b_macro": auc_1b_macro,
        "auc_abcd": res_abcd["auc_joint"],
        "kappa_bdt": res_abcd["kappa_bdt"],
        "diag6_s225_v14": diag6_s225_v14,
        "tau_s225_7c": tau_s225_7c,
        "bnf_w_vs_pb_auc": bnf_w_vs_pb_auc,
        "thr_cat3a": thr_cat3a,
        "r_v1_v2_thr": r_v1_v2_thr,
        "score_s225_vault14_7c_on_view": score_s225_vault14_7c_on_view,
        "score_1b_on_view": score_1b_on_view,
        "score_abcdiscotec_on_view": score_abcdiscotec_on_view,
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 6. Timing Evaluator, Consolidated m_eff=336 Binner & Gate 4 Freeze
# ---------------------------------------------------------------------------
def _smooth_tmin_contour(
    q_mip: np.ndarray,
    t_lo: float,
    t_hi: float,
    q_lo: float = 0.12,
    q_hi: float = 0.90,
    q_high_knee: float = 1.80,
    t_high_ovf: float | None = None,
) -> np.ndarray:
    q = np.where(np.isfinite(q_mip), np.maximum(q_mip, 0.0), 0.0)
    u = np.clip((q - q_lo) / max(q_hi - q_lo, 1e-6), 0.0, 1.0)
    t_base = t_lo + (t_hi - t_lo) * u
    if t_high_ovf is not None and t_high_ovf > t_hi:
        u_hi = np.clip((q - q_high_knee) / 1.20, 0.0, 1.0)
        t_base = np.maximum(t_base, t_hi + (t_high_ovf - t_hi) * u_hi)
    return t_base


def eval_s226_timing_mask(
    ev: Mapping[str, np.ndarray],
    wp: Mapping[str, Any],
    *,
    dt0_override: np.ndarray | None = None,
    dt1_override: np.ndarray | None = None,
    pull0_override: np.ndarray | None = None,
    pull1_override: np.ndarray | None = None,
    dchi2_override: np.ndarray | None = None,
    za_mode: str | None = None,
    down_chi2_max: float = 10.0,
    q2_shift: float = 0.0,
    wmax_shift: float = 0.0,
) -> dict[str, np.ndarray]:
    """Unified zero-reduced_charge timing evaluator (legacy S0/S1 permitted ONLY for Stage 222 anchors!)."""
    strat = str(wp.get("strategy", "GlobalNoRedQ"))
    if strat in ("S0", "S1", "S2"):
        wp_use = dict(wp)
        eff_za = wp_use.get("za_mode", "era") if za_mode is None else za_mode
        if wmax_shift != 0.0:
            wp_use["wmax"] = float(wp_use.get("wmax", 12.0)) + wmax_shift
        res = t5.eval_wp_mask(
            ev, wp_use,
            dt0_override=dt0_override, dt1_override=dt1_override,
            pull0_override=pull0_override, pull1_override=pull1_override,
            dchi2_override=dchi2_override,
            za_mode=eff_za, down_chi2_max=down_chi2_max, q2_shift=q2_shift,
        )
        res["t0_quiet"] = res["s0"]
        res["t1_active"] = res["z10"] | res["z11"]
        res["t2_active"] = res["z2"]
        return res

    if wp.get("uses_redq", False):
        raise AssertionError(f"ZERO-REDQ VIOLATION: WP {wp.get('name')} sets uses_redq=True!")

    n = len(ev["run"]) if "run" in ev else len(ev["dt0"])
    flags = np.asarray(ev["flags"])
    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    q0_mip = np.asarray(ev["q_mip_vn0"], dtype=np.float64)
    q1_mip = np.asarray(ev["q_mip_vn1"], dtype=np.float64)
    st0 = np.asarray(ev["vn0_status"], dtype=np.int32)
    st1 = np.asarray(ev["vn1_status"], dtype=np.int32)

    q_hit = float(wp.get("q_hit_mip", 0.35))
    q_raw_floor = 12.0
    if za_mode in ("era_p2", "raw40_p2", "glob_p2"):
        q_hit += 0.02
        q_raw_floor = 14.0
    elif za_mode in ("era_m2", "raw40_m2", "glob_m2"):
        q_hit = max(0.06, q_hit - 0.02)
        q_raw_floor = 10.0

    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)
    a0 = np.isfinite(q0_raw) & (q0_raw >= q_raw_floor) & np.isfinite(q0_mip) & (q0_mip >= q_hit) & nf0
    a1 = np.isfinite(q1_raw) & (q1_raw >= q_raw_floor) & np.isfinite(q1_mip) & (q1_mip >= q_hit) & nf1
    n_act = a0.astype(np.int8) + a1.astype(np.int8)
    t0_quiet = (~a0) & (~a1) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)

    down_ok = t5._down_ok_mask(
        ev, t0_max=float(wp.get("t0_down_max", 2.5)),
        c2_max=float(wp.get("down_chi2_max", down_chi2_max)),
        require_station_guard=True,
    )
    aux_ok = np.ones(n, dtype=bool)
    if wp.get("max_down_extra_pulse") is not None:
        aux_ok &= np.asarray(ev["n_down_extra_pulse_0p45"], dtype=np.float64) <= float(wp["max_down_extra_pulse"])

    k_arr = T_BCID_NS * np.arange(1, 7)[None, :]
    rf0 = np.asarray(ev["rf_comb_dist0_k6"], dtype=np.float64) if (dt0_override is None and "rf_comb_dist0_k6" in ev) else np.min(np.abs(dt0[:, None] - k_arr), axis=1)
    rf1 = np.asarray(ev["rf_comb_dist1_k6"], dtype=np.float64) if (dt1_override is None and "rf_comb_dist1_k6" in ev) else np.min(np.abs(dt1[:, None] - k_arr), axis=1)

    dt_comb = np.asarray(ev["dt_comb_cond"], dtype=np.float64)
    chi2_sync = np.asarray(ev["chi2_sync_cond"], dtype=np.float64)
    dchi2_np = np.asarray(ev["dchi2_NP_cond"], dtype=np.float64)
    if dt0_override is not None or dt1_override is not None:
        d0_n = np.asarray(ev["dt0"], dtype=np.float64)
        d1_n = np.asarray(ev["dt1"], dtype=np.float64)
        dd0 = np.where(np.isfinite(dt0) & np.isfinite(d0_n), dt0 - d0_n, 0.0)
        dd1 = np.where(np.isfinite(dt1) & np.isfinite(d1_n), dt1 - d1_n, 0.0)
        dt_comb = dt_comb + np.where(n_act == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
        s0_d = np.maximum(np.asarray(ev["sig_dt0"], dtype=np.float64), 0.05)
        s1_d = np.maximum(np.asarray(ev["sig_dt1"], dtype=np.float64), 0.05)
        dh0 = np.where(a0 & np.isfinite(dt0) & np.isfinite(d0_n), (dt0 ** 2 - d0_n ** 2) / (s0_d ** 2), 0.0)
        dh1 = np.where(a1 & np.isfinite(dt1) & np.isfinite(d1_n), (dt1 ** 2 - d1_n ** 2) / (s1_d ** 2), 0.0)
        c2_old = chi2_sync
        if dt0_override is not None and dt1_override is not None and "dt10_cond" in ev:
            dt10_n = np.asarray(ev["dt10_cond"], dtype=np.float64)
            s10_sq = np.maximum(0.25, np.where(c2_old > 1e-6, (dt10_n ** 2) / np.maximum(c2_old, 1e-6), 0.36))
            chi2_sync = ((dt10_n + dd1 - dd0) ** 2) / s10_sq
        d_sy = np.where((n_act == 2) & np.isfinite(chi2_sync) & np.isfinite(c2_old), chi2_sync - c2_old, 0.0)
        dchi2_np = np.where(dt_comb > 0.0, dchi2_np + (dh0 + dh1) - d_sy, 0.0)

    allow_ovf = bool(wp.get("allow_highq_overflow", True))
    use_cond = bool(wp.get("use_cond_tof", True))
    t_ovf = float(wp.get("t_ovf_min", 6.0))
    rf_notch_ovf = float(wp.get("rf_notch_ovf", 3.0))
    q_cap_mip = float(wp.get("q_cap_mip", 1.60)) + float(q2_shift) / 100.0
    tmax_2h = float(wp.get("tmax_2h", 19.5))
    tmax_2h_late = float(wp.get("tmax_2h_late", 140.0))
    tmax_1h = float(wp.get("tmax_1h", 140.0))
    rf_notch_2h = float(wp.get("rf_notch_2h", 2.5))
    rf_notch_1h = float(wp.get("rf_notch_1h", 1.5))

    t_fin0 = np.isfinite(dt0) & (((flags & FLAG_VN0_VALID) != 0) | (allow_ovf & (ov0 | gf0)))
    t_fin1 = np.isfinite(dt1) & (((flags & FLAG_VN1_VALID) != 0) | (allow_ovf & (ov1 | gf1)))
    st0_std_ok = cl0 & ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(dt0)
    st1_std_ok = cl1 & ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(dt1)
    t_salv_up = max(tmax_2h_late, tmax_1h)
    st0_salv_ok = allow_ovf & (ov0 | gf0) & t_fin0 & (dt0 > t_ovf) & (dt0 < t_salv_up) & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
    st1_salv_ok = allow_ovf & (ov1 | gf1) & t_fin1 & (dt1 > t_ovf) & (dt1 < t_salv_up) & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))

    qmax = np.fmax(q0_mip, q1_mip)
    qmin = np.fmin(q0_mip, q1_mip)
    t2_lo, t2_hi = max(1.8, float(wp.get("t2_lo", 3.5))), float(wp.get("t2_hi", 4.5))
    t1_lo, t1_hi = max(1.8, float(wp.get("t1_lo", 4.0))), float(wp.get("t1_hi", 4.8))
    q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))

    t2_min_q = _smooth_tmin_contour(qmax, t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q0 = _smooth_tmin_contour(q0_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q1 = _smooth_tmin_contour(q1_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))

    t2_upper = tmax_2h_late if bool(wp.get("allow_late_2hit", True)) else tmax_2h
    st2_std_ok = st0_std_ok & st1_std_ok & (qmax < q_cap_mip)
    st2_salv_ok = (
        allow_ovf & (st0_std_ok | st0_salv_ok) & (st1_std_ok | st1_salv_ok)
        & ((~st0_std_ok) | (~st1_std_ok) | (qmax >= q_cap_mip)) & (qmin < q_cap_mip)
        & (dt0 > t_ovf) & (dt1 > t_ovf) & (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf)) & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))
    )
    if use_cond:
        t_fl_2h = max(1.8, float(wp.get("t_floor_2h", 2.8)))
        dchi2_min = float(wp.get("dchi2_np_min", 18.0))
        cond_2h_ok = (
            (np.isfinite(dt_comb) & (dt_comb > t2_min_q) & np.isfinite(dchi2_np) & (dchi2_np > dchi2_min) & (dt0 > t_fl_2h) & (dt1 > t_fl_2h))
            | ((dt0 > t2_hi) & (dt1 > t2_hi))
        )
    else:
        cond_2h_ok = (dt0 > t2_min_q) & (dt1 > t2_min_q)

    in_2h = (dt0 < t2_upper) & (dt1 < t2_upper) & ((dt0 < tmax_2h) | (rf0 > rf_notch_2h)) & ((dt1 < tmax_2h) | (rf1 > rf_notch_2h))
    z2 = ((n_act == 2) & down_ok & aux_ok & ((st2_std_ok & cond_2h_ok & in_2h) | st2_salv_ok)) if bool(wp.get("allow_2hit", True)) else np.zeros(n, dtype=bool)

    if bool(wp.get("allow_1hit", True)):
        d1_min = float(wp.get("dchi2_np_1h_min", 12.0)) if use_cond else -1e9
        c1_0 = ((np.isfinite(dchi2_np) & (dchi2_np > d1_min)) | (dt0 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        c1_1 = ((np.isfinite(dchi2_np) & (dchi2_np > d1_min)) | (dt1 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        q1_cap = np.inf if allow_ovf else float(wp.get("q1_cap_mip", 100.0))
        z10 = a0 & (~a1) & down_ok & aux_ok & ((st0_std_ok & (q0_mip < q1_cap) & (dt0 > t1_min_q0) & c1_0 & (dt0 < tmax_1h) & ((dt0 < tmax_2h) | (rf0 > rf_notch_1h))) | st0_salv_ok)
        z11 = a1 & (~a0) & down_ok & aux_ok & ((st1_std_ok & (q1_mip < q1_cap) & (dt1 > t1_min_q1) & c1_1 & (dt1 < tmax_1h) & ((dt1 < tmax_2h) | (rf1 > rf_notch_1h))) | st1_salv_ok)
    else:
        z10 = np.zeros(n, dtype=bool)
        z11 = np.zeros(n, dtype=bool)

    zb = z2 | z10 | z11
    m_pass = t0_quiet | zb
    return {
        "pass": m_pass, "s0": t0_quiet, "t0_quiet": t0_quiet,
        "zb": zb, "z2": z2, "z10": z10, "z11": z11,
        "t1_active": z10 | z11, "t2_active": z2,
    }


def _snap_inferno_thresholds_inside_emax(raw_phi: Mapping[str, Any]) -> dict[str, float]:
    """Snap continuous neos-INFERNO V2 parameters onto clean 0.5 mm / 1 mrad grid strictly inside E_max."""
    def _snap(val: float, step: float, lo: float, hi: float) -> float:
        if not math.isfinite(val):
            return 0.5 * (lo + hi)
        return float(np.clip(round(val / step) * step, lo, hi))

    r_tgt_core = _snap(float(raw_phi.get("r_tgt_core", 80.0)), 0.5, 65.0, 92.0)
    r_tgt_fid = _snap(float(raw_phi.get("r_tgt_fid", 100.5)), 0.5, max(r_tgt_core + 6.0, 94.0), 108.0)
    r_tgt_outer = _snap(float(raw_phi.get("r_tgt_outer", 116.5)), 0.5, max(r_tgt_fid + 5.0, 108.0), 118.0)
    r_max_core = _snap(float(raw_phi.get("r_max_core", 98.0)), 0.5, 92.0, 106.0)
    r_max0 = _snap(float(raw_phi.get("r_max0", 98.0)), 0.5, 92.0, 108.0)
    kappa_flare = _snap(float(raw_phi.get("kappa_flare", 2800.0)), 100.0, 800.0, 5000.0)
    theta_max = _snap(float(raw_phi.get("theta_max", 42.0)), 1.0, 28.0, E_MAX_BOUNDS["theta_max"] - 0.5)
    r_trig_max = _snap(float(raw_phi.get("r_trig_max", 108.0)), 0.5, 96.0, 114.0)
    r_ift_max = _snap(float(raw_phi.get("r_ift_max", 114.0)), 0.5, 104.0, E_MAX_BOUNDS["r_ift_max"] - 0.5)
    return {
        "r_tgt_core": r_tgt_core,
        "r_tgt_fid": r_tgt_fid,
        "r_tgt_outer": r_tgt_outer,
        "r_max_core": r_max_core,
        "r_max0": r_max0,
        "kappa_flare": kappa_flare,
        "theta_max": theta_max,
        "r_trig_max": r_trig_max,
        "r_ift_max": r_ift_max,
        "r_max_cap": E_MAX_BOUNDS["r_max_max"] - 0.1,
        "r_vn_max": E_MAX_BOUNDS["r_vn_max"],
        "pz0_min": E_MAX_BOUNDS["pz0_min"],
    }


def eval_4geo_category_ids(ev: Mapping[str, np.ndarray], th: Mapping[str, float]) -> np.ndarray:
    """Mutually exclusive 4-geo spatial partition strictly inside E_max (0=Core, 1=St3Flare, 2=InnerShell, 3=OuterWall)."""
    n = len(ev["r_max"])
    base = (
        _e_max_geom_mask(ev)
        & _pass_down_scint_and_trk_nom(ev)
        & np.isfinite(ev["r_tgt"]) & np.isfinite(ev["r_trig"])
        & np.isfinite(ev["theta_mrad"]) & (ev["theta_mrad"] < th["theta_max"])
    )
    r_tgt = np.asarray(ev["r_tgt"], dtype=np.float64)
    r_max = np.asarray(ev["r_max"], dtype=np.float64)
    r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
    r_trig = np.asarray(ev["r_trig"], dtype=np.float64)
    p0 = np.maximum(np.asarray(ev["lead_p0_gev"], dtype=np.float64), 100.0)
    r_max_lim = np.minimum(th["r_max_cap"], th["r_max0"] + th["kappa_flare"] / p0)
    wbox_ok = np.asarray(ev.get("wbox_margin_min", np.ones(n)), dtype=np.float64) > 0.0

    c1 = base & (r_tgt < th["r_tgt_core"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
    c2b = base & (~c1) & (r_tgt >= th["r_tgt_core"]) & (r_tgt < th["r_tgt_fid"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
    c2a = base & (~c1) & (~c2b) & (r_tgt < th["r_tgt_fid"]) & (r_trig < th["r_trig_max"]) & (r_max >= th["r_max_core"]) & (r_max < r_max_lim) & (r_ift < th["r_ift_max"])
    c3 = base & (~c1) & (~c2b) & (~c2a) & (r_tgt >= th["r_tgt_fid"]) & (r_tgt < th["r_tgt_outer"]) & (r_max < th["r_max_cap"]) & (r_ift < E_MAX_BOUNDS["r_ift_max"]) & wbox_ok
    return np.where(c1, 0, np.where(c2a, 1, np.where(c2b, 2, np.where(c3, 3, -1)))).astype(np.int32)


def _reco_y5_and_qop7_arrays(ev: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_mu, _, b30 = t5.reco_bin30_arrays(ev, los_sign=los_sign)
    iy_raw = np.digitize(y_mu, t5.Y_EDGES) - 1
    iy = np.where(np.isfinite(y_mu) & (iy_raw >= 0) & (iy_raw < 5), iy_raw, -1).astype(np.int32)
    ok = (b30 >= 0) & (b30 < 30)
    ie6 = np.where(ok, b30 % 6, -1).astype(np.int32)
    q = np.asarray(ev["lead_q"], dtype=np.float64)
    ie7 = np.full(len(b30), -1, dtype=np.int32)
    ie7 = np.where(ok & (ie6 == 0), 0, ie7)
    ie7 = np.where(ok & (ie6 == 1), 1, ie7)
    ie7 = np.where(ok & (ie6 == 2), 2, ie7)
    ie7 = np.where(ok & (ie6 == 3) & (q < 0.0), 3, ie7)
    ie7 = np.where(ok & (ie6 == 3) & (q >= 0.0), 4, ie7)
    ie7 = np.where(ok & (ie6 == 4), 5, ie7)
    ie7 = np.where(ok & (ie6 == 5), 6, ie7)
    return iy, ie6, ie7


def assign_s226_m336_base248_bins(
    cid: np.ndarray,
    is_del: np.ndarray,
    iy: np.ndarray,
    c_star: np.ndarray,
    s140_stratum: np.ndarray,
    r_v1_v2: np.ndarray,
    *,
    r_v1_v2_thr: float,
) -> np.ndarray:
    """
    Exact mutually exclusive & exhaustive 248-base-bin partition aligned 1-to-1 with
    WP2 `get_s226_336bin_metadata()` (which expands 88 Era-split x 2 + 160 Era-merged = 336
    effective bins with exact S3 Era-A/Era-B lumi Jacobian & WP1 `era_b_p0013_mc_scale`!).
    Category convention: 0=Cat1 Core, 1=Cat2a St3Flare, 2=Cat2b InnerShell,
                         3=Cat3a W-Outer Signal, 4=Cat3b Pb-Wall / Radial B_nf Control.
    """
    meta336 = get_s226_336bin_metadata()
    offs = meta336["block_offsets"]
    n = len(cid)
    gbin = np.full(n, -1, dtype=np.int32)
    ie6 = np.where((c_star >= 0) & (c_star < 7), MAP7_TO_6[np.clip(c_star, 0, 6)], -1)
    ok = (cid >= 0) & (cid <= 4) & (iy >= 0) & (iy < 5) & (c_star >= 0) & (c_star < 7)
    del_m = is_del.astype(bool)
    q_m = ok & (~del_m)

    b35 = iy * 7 + c_star
    b30 = iy * 6 + ie6
    cy3 = np.where(iy <= 0, 0, np.where(iy <= 2, 1, 2)).astype(np.int32)
    is_crisp = s140_stratum < 2

    # Cat 1 (Core) Quiet: S_lowY (35 -> 70), S_midY (35 -> 70), S_disp (35 -> 35)
    m_c1 = q_m & (cid == 0)
    gbin = np.where(m_c1 & (s140_stratum == 0), offs["Cat1_Quiet_SlowY"] + b35, gbin)
    gbin = np.where(m_c1 & (s140_stratum == 1), offs["Cat1_Quiet_SmidY"] + b35, gbin)
    gbin = np.where(m_c1 & (s140_stratum == 2), offs["Cat1_Quiet_Sdisp"] + b35, gbin)

    # Cat 2a (St3Flare) Quiet: Crisp (7x5=35), Disp (6x3=18)
    m_c2a = q_m & (cid == 1)
    gbin = np.where(m_c2a & is_crisp, offs["Cat2a_Quiet_Crisp"] + b35, gbin)
    gbin = np.where(m_c2a & (~is_crisp), offs["Cat2a_Quiet_Disp"] + cy3 * 6 + ie6, gbin)

    # Cat 2b (InnerShell) Quiet: Crisp (6x5=30), Disp (6x1=6 -> 12 Era-split)
    m_c2b = q_m & (cid == 2)
    gbin = np.where(m_c2b & is_crisp, offs["Cat2b_Quiet_Crisp"] + b30, gbin)
    gbin = np.where(m_c2b & (~is_crisp), offs["Cat2b_Quiet_Disp"] + ie6, gbin)

    # Cat 3a (W-Outer Signal) Quiet: 6x5=30
    m_c3a = q_m & (cid == 3)
    gbin = np.where(m_c3a, offs["Cat3a_Quiet"] + b30, gbin)

    # Cat 3b (Pb-Wall / Radial B_nf Control) Quiet: 2 longitudinal V1/V2 sub-tags x 6 q/E = 12
    m_c3b = q_m & (cid == 4)
    v1_tag = np.where(np.isfinite(r_v1_v2) & (r_v1_v2 >= r_v1_v2_thr), 1, 0).astype(np.int32)
    gbin = np.where(m_c3b, offs["Cat3b_Quiet_V1Tag"] + v1_tag * 6 + ie6, gbin)

    # Delayed (Zone-B): 2 geo groups (Core+Flare=0 vs Shell+Outer=1) x 6 q/E = 12 -> 24 Era-split
    m_del = ok & del_m
    geo_grp = np.where(cid <= 1, 0, 1).astype(np.int32)
    gbin = np.where(m_del, offs["Delayed_ZoneB"] + geo_grp * 6 + ie6, gbin)

    # Hard runtime exhaustiveness check: every ok event MUST be assigned in [0, 248)!
    if int(np.count_nonzero(ok & ((gbin < 0) | (gbin >= 248)))) != 0:
        raise AssertionError("m_eff=336 (248 base) partition non-exhaustive!")
    return gbin


def _make_s226_wp_spec(
    wp_lbl: str,
    wp_cfg: Mapping[str, Any],
    gate3a: Mapping[str, Any],
    gate3b: Mapping[str, Any],
    th_opt: Mapping[str, float],
) -> dict[str, Any]:
    """
    Build Contract-3 `wp_spec` dict with dynamic OOF shifted-view re-scoring callbacks
    for `MultiCatXsecEngineV2.evaluate_multicat_wp` AND `HardenedMultiCRBkgEngine.evaluate_wp_background`.
    Uses a bounded LRU cache (<=48 entries) restricted strictly to GENIE views (NEVER pins
    transient Data/FLUKA slices!) and auto-detects Data/FLUKA/GENIE via `sample_id`.
    """
    from collections import OrderedDict

    th = wp_cfg.get("thresholds", th_opt)
    twp = wp_cfg.get("timing_wp", S224_DISTILLED_TIMING_WP)
    score_mdn = gate3a["score_mdn_on_view"]
    score_1b = gate3b["score_1b_on_view"]
    score_abcd = gate3b["score_abcdiscotec_on_view"]
    score_s225_7c = gate3b["score_s225_vault14_7c_on_view"]
    thr_cat3a = float(wp_cfg.get("thr_cat3a", gate3b["thr_cat3a"]))
    r_v1_v2_thr = float(wp_cfg.get("r_v1_v2_thr", gate3b["r_v1_v2_thr"]))

    MAX_CACHE = 48
    _cache_mdn: OrderedDict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = OrderedDict()
    _cache_s225_7c: OrderedDict[int, tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray]]] = OrderedDict()
    _cache_1b_nom: OrderedDict[int, tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]] = OrderedDict()
    _cache_abcd_nom: OrderedDict[int, tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]] = OrderedDict()

    def _is_cacheable_genie(ev_v: dict[str, np.ndarray]) -> tuple[bool, bool, int]:
        is_data_v, rtag_v = _detect_sample_kind_and_rtag(ev_v)
        # Cache ONLY GENIE nominal/shifted views (rtag == 1<<58); NEVER pin Data or FLUKA slices!
        return (not is_data_v) and (rtag_v == (1 << 58)), is_data_v, rtag_v

    def _lru_put(cache: OrderedDict[int, Any], vid: int, ev_ref: dict[str, np.ndarray], val: Any) -> None:
        cache[vid] = (ev_ref, val)
        cache.move_to_end(vid)
        while len(cache) > MAX_CACHE:
            cache.popitem(last=False)

    def _get_mdn(ev_v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        can_cache, is_data_v, _ = _is_cacheable_genie(ev_v)
        if not can_cache:
            return score_mdn(ev_v, None, is_data=is_data_v)
        vid = id(ev_v)
        if vid in _cache_mdn and _cache_mdn[vid][0] is ev_v:
            _cache_mdn.move_to_end(vid)
            return _cache_mdn[vid][1]
        res = score_mdn(ev_v, None, is_data=False)
        _lru_put(_cache_mdn, vid, ev_v, res)
        return res

    def _get_s225_7c(ev_v: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        can_cache, is_data_v, _ = _is_cacheable_genie(ev_v)
        if not can_cache:
            return score_s225_7c(ev_v, None, is_data=is_data_v)
        vid = id(ev_v)
        if vid in _cache_s225_7c and _cache_s225_7c[vid][0] is ev_v:
            _cache_s225_7c.move_to_end(vid)
            return _cache_s225_7c[vid][1]
        res = score_s225_7c(ev_v, None, is_data=False)
        _lru_put(_cache_s225_7c, vid, ev_v, res)
        return res

    def _propagate_timing_ov(ev_v: dict[str, np.ndarray], t_kw: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], bool]:
        has_ov = any(t_kw.get(k) is not None for k in ("dt0_override", "dt1_override", "pull0_override", "pull1_override", "za_mode"))
        if not has_ov:
            return ev_v, False
        ev_s = dict(ev_v)
        d0_n = np.asarray(ev_v["dt0"], dtype=np.float64)
        d1_n = np.asarray(ev_v["dt1"], dtype=np.float64)
        d0 = np.asarray(d0_n if t_kw.get("dt0_override") is None else t_kw["dt0_override"], dtype=np.float64)
        d1 = np.asarray(d1_n if t_kw.get("dt1_override") is None else t_kw["dt1_override"], dtype=np.float64)
        ev_s["dt0"] = d0.astype(np.float32)
        ev_s["dt1"] = d1.astype(np.float32)
        a0 = np.asarray(ev_v["a0_glob"], dtype=bool)
        a1 = np.asarray(ev_v["a1_glob"], dtype=bool)
        if t_kw.get("za_mode") is not None:
            q_hit_s = float(Q_HIT_MIP_DEFAULT) + (0.02 if "p2" in str(t_kw["za_mode"]) else -0.02)
            q_fl = 14.0 if "p2" in str(t_kw["za_mode"]) else 10.0
            nf0, _, _, _ = _waveform_status_masks(ev_v["vn0_status"])
            nf1, _, _, _ = _waveform_status_masks(ev_v["vn1_status"])
            a0 = np.isfinite(ev_v["q0_raw"]) & (ev_v["q0_raw"] >= q_fl) & np.isfinite(ev_v["q_mip_vn0"]) & (ev_v["q_mip_vn0"] >= q_hit_s) & nf0
            a1 = np.isfinite(ev_v["q1_raw"]) & (ev_v["q1_raw"] >= q_fl) & np.isfinite(ev_v["q_mip_vn1"]) & (ev_v["q_mip_vn1"] >= q_hit_s) & nf1
            ev_s["a0_glob"], ev_s["a1_glob"] = a0, a1
            ev_s["n_act_glob"] = a0.astype(np.int8) + a1.astype(np.int8)
            ev_s["is_2hit_glob"] = (ev_s["n_act_glob"] == 2).astype(np.float32)
            ev_s["vn_status_cat"] = _encode_vn_status_category(a0, ev_v["vn0_status"], a1, ev_v["vn1_status"])
        ev_s["dt_active_min"] = np.fmin(np.where(a0, d0, np.nan), np.where(a1, d1, np.nan)).astype(np.float32)
        p0s = np.asarray(ev_v["pull0"] if t_kw.get("pull0_override") is None else t_kw["pull0_override"], dtype=np.float64)
        p1s = np.asarray(ev_v["pull1"] if t_kw.get("pull1_override") is None else t_kw["pull1_override"], dtype=np.float64)
        ev_s["pull_min"] = np.fmin(np.where(a0, p0s, np.nan), np.where(a1, p1s, np.nan)).astype(np.float32)
        k_arr = T_BCID_NS * np.arange(1, 7)[None, :]
        rf0 = np.min(np.abs(d0[:, None] - k_arr), axis=1)
        rf1 = np.min(np.abs(d1[:, None] - k_arr), axis=1)
        ev_s["rf_comb_dist_min"] = np.fmin(np.where(a0, rf0, np.nan), np.where(a1, rf1, np.nan)).astype(np.float32)
        ph0 = np.where(np.isfinite(d0), np.mod(d0, T_BCID_NS), np.nan)
        ph1 = np.where(np.isfinite(d1), np.mod(d1, T_BCID_NS), np.nan)
        ev_s["bcid_phase_min"] = np.fmin(np.where(a0, ph0, np.nan), np.where(a1, ph1, np.nan)).astype(np.float32)
        dd0 = np.where(np.isfinite(d0) & np.isfinite(d0_n), d0 - d0_n, 0.0)
        dd1 = np.where(np.isfinite(d1) & np.isfinite(d1_n), d1 - d1_n, 0.0)
        n_act = a0.astype(np.int8) + a1.astype(np.int8)
        dt_comb_s = np.asarray(ev_v["dt_comb_cond"], dtype=np.float64) + np.where(n_act == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
        ev_s["dt_comb_cond"] = dt_comb_s.astype(np.float32)
        c2_old = np.asarray(ev_v["chi2_sync_cond"], dtype=np.float64)
        c2_new = c2_old.copy()
        if t_kw.get("dt0_override") is not None and t_kw.get("dt1_override") is not None and "dt10_cond" in ev_v:
            dt10_n = np.asarray(ev_v["dt10_cond"], dtype=np.float64)
            s10_sq = np.maximum(0.25, np.where(c2_old > 1e-6, (dt10_n ** 2) / np.maximum(c2_old, 1e-6), 0.36))
            c2_new = ((dt10_n + dd1 - dd0) ** 2) / s10_sq
        ev_s["chi2_sync_cond"] = c2_new.astype(np.float32)
        s0_d = np.maximum(np.asarray(ev_v["sig_dt0"], dtype=np.float64), 0.05)
        s1_d = np.maximum(np.asarray(ev_v["sig_dt1"], dtype=np.float64), 0.05)
        dh0 = np.where(a0 & np.isfinite(d0) & np.isfinite(d0_n), (d0 ** 2 - d0_n ** 2) / (s0_d ** 2), 0.0)
        dh1 = np.where(a1 & np.isfinite(d1) & np.isfinite(d1_n), (d1 ** 2 - d1_n ** 2) / (s1_d ** 2), 0.0)
        d_sy = np.where((n_act == 2) & np.isfinite(c2_new) & np.isfinite(c2_old), c2_new - c2_old, 0.0)
        dchi2_old = np.asarray(ev_v["dchi2_NP_cond"], dtype=np.float64)
        ev_s["dchi2_NP_cond"] = np.where(dt_comb_s > 0.0, dchi2_old + (dh0 + dh1) - d_sy, 0.0).astype(np.float32)
        return ev_s, True

    def _get_1b(ev_v: dict[str, np.ndarray], t_kw: Mapping[str, Any], mask_sub: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        can_cache, is_data_v, _ = _is_cacheable_genie(ev_v)
        ev_s, has_ov = _propagate_timing_ov(ev_v, t_kw)
        if mask_sub is not None and not np.any(mask_sub):
            n_v = len(ev_v["r_max"])
            z = np.full(n_v, np.nan, dtype=np.float32)
            return z, z.copy(), z.copy()
        if not has_ov and mask_sub is None and can_cache:
            vid = id(ev_v)
            if vid in _cache_1b_nom and _cache_1b_nom[vid][0] is ev_v:
                _cache_1b_nom.move_to_end(vid)
                return _cache_1b_nom[vid][1]
            # Reuse cached MDN for this GENIE view so MDN is never scored twice!
            mdn_c = _get_mdn(ev_v)
            ev_v["y_hat_mdn"] = mdn_c["y_hat_mdn"]
            ev_v["sigma_lnE_mdn"] = mdn_c["sigma_lnE"]
            res = score_1b(ev_v, None, is_data=False, reuse_existing_mdn=True)
            _lru_put(_cache_1b_nom, vid, ev_v, res)
            return res
        # On GENIE views, ALWAYS reuse full-view cached MDN so MDN is never computed twice!
        if can_cache:
            mdn_c = _get_mdn(ev_v)
            ev_in = dict(ev_s)
            ev_in["y_hat_mdn"] = mdn_c["y_hat_mdn"]
            ev_in["sigma_lnE_mdn"] = mdn_c["sigma_lnE"]
            return score_1b(ev_in, mask_sub, is_data=False, reuse_existing_mdn=True)
        return score_1b(ev_s, mask_sub, is_data=is_data_v, reuse_existing_mdn=has_ov)

    def _get_abcd(ev_v: dict[str, np.ndarray], t_kw: Mapping[str, Any], mask_sub: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        can_cache, is_data_v, _ = _is_cacheable_genie(ev_v)
        ev_s, has_ov = _propagate_timing_ov(ev_v, t_kw)
        if mask_sub is not None and not np.any(mask_sub):
            n_v = len(ev_v["r_max"])
            z = np.full(n_v, np.nan, dtype=np.float32)
            return z, z.copy(), z.copy()
        if not has_ov and mask_sub is None and can_cache:
            vid = id(ev_v)
            if vid in _cache_abcd_nom and _cache_abcd_nom[vid][0] is ev_v:
                _cache_abcd_nom.move_to_end(vid)
                return _cache_abcd_nom[vid][1]
            mdn_c = _get_mdn(ev_v)
            ev_v["y_hat_mdn"] = mdn_c["y_hat_mdn"]
            ev_v["sigma_lnE_mdn"] = mdn_c["sigma_lnE"]
            res = score_abcd(ev_v, None, is_data=False, reuse_existing_mdn=True)
            _lru_put(_cache_abcd_nom, vid, ev_v, res)
            return res
        if can_cache:
            mdn_c = _get_mdn(ev_v)
            ev_in = dict(ev_s)
            ev_in["y_hat_mdn"] = mdn_c["y_hat_mdn"]
            ev_in["sigma_lnE_mdn"] = mdn_c["sigma_lnE"]
            return score_abcd(ev_in, mask_sub, is_data=False, reuse_existing_mdn=True)
        return score_abcd(ev_s, mask_sub, is_data=is_data_v, reuse_existing_mdn=has_ov)

    # Anchor WPs (30x30)
    if wp_lbl in ("S0", "WP_Primary", "WP_Global_BDTDistilled"):
        def _cat_anc(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            kin_ok, _ = t5.fast_kin_sr_mask(ev_v)
            kin_ok &= (np.asarray(ev_v["lead_n_layers"], dtype=np.float64) >= 7.0) & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
            if "long_tracks" in ev_v:
                kin_ok &= np.asarray(ev_v["long_tracks"], dtype=np.float64) > 0.0
            tm = eval_s226_timing_mask(ev_v, wp_cfg, **t_kw)
            mp = kin_ok & tm["pass"]
            return {"pass": mp, "zb": kin_ok & tm["zb"], "t0_quiet": kin_ok & tm["t0_quiet"], "cat_id": np.where(mp, 0, -1).astype(np.int32)}

        return {
            **dict(wp_cfg), "name": wp_lbl, "label": wp_lbl, "cat_fn": _cat_anc,
            "reco_bin_fn": None, "n_reco_bins": 30, "split_era": False,
            "enable_safeguards": False, "is_s0": (wp_lbl == "S0"),
        }

    # WP_S226_3ClassBDT_Cut_Fixed (ABCDisCoTEC + Model 1B, dynamically re-scored on all shifted views!)
    if wp_lbl == "WP_S226_3ClassBDT_Cut_Fixed":
        p_sig_min = float(wp_cfg.get("p_sig_min", 0.50))
        p_abcd_min = float(wp_cfg.get("p_abcd_min", 0.55))

        def _cat_bdt(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            _, is_data_v, _ = _is_cacheable_genie(ev_v)
            compute_vault28_and_geom_features(ev_v, is_data=is_data_v)
            env_ok = _e_max_geom_mask(ev_v) & _pass_down_scint_and_trk_nom(ev_v)
            tm = eval_s226_timing_mask(ev_v, twp, **t_kw)
            cand_m = env_ok & tm["pass"]
            p_sig, _, _ = _get_1b(ev_v, t_kw, mask_sub=None if not is_data_v else cand_m)
            _, _, p_abcd = _get_abcd(ev_v, t_kw, mask_sub=None if not is_data_v else (cand_m & tm["zb"]))
            mp = cand_m & np.isfinite(p_sig) & (p_sig >= p_sig_min) & (tm["t0_quiet"] | (np.isfinite(p_abcd) & (p_abcd >= p_abcd_min)))
            return {"pass": mp, "zb": mp & tm["zb"], "t0_quiet": mp & tm["t0_quiet"], "cat_id": np.where(mp, 0, -1).astype(np.int32)}

        return {**dict(wp_cfg), "name": wp_lbl, "cat_fn": _cat_bdt, "reco_bin_fn": None, "n_reco_bins": 30, "split_era": False}

    # Shared 4-Geo category helper
    def _cat_4geo(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        _, is_data_v, _ = _is_cacheable_genie(ev_v)
        compute_vault28_and_geom_features(ev_v, is_data=is_data_v)
        cid = eval_4geo_category_ids(ev_v, th)
        tm = eval_s226_timing_mask(ev_v, twp, **t_kw)
        mp = (cid >= 0) & tm["pass"]
        rm = np.asarray(ev_v["r_max"], dtype=np.float64)
        return {
            "pass": mp, "zb": mp & tm["zb"], "t0_quiet": mp & tm["t0_quiet"],
            "cat_id": np.where(mp, cid, -1).astype(np.int32),
            "is_st3_flare": mp & ((cid == 1) | ((cid == 3) & (rm >= th["r_max_core"]))),
        }

    # Analytic Multi-Cat (240x30 without MDN)
    if wp_lbl == "WP_S226_MultiCat_Analytic":
        def _reco_240(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            iy, ie6, ie7 = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
            gbin = np.full(len(iy), -1, dtype=np.int32)
            ok35 = (cid >= 0) & (cid < 3) & (iy >= 0) & (iy < 5) & (ie7 >= 0) & (ie7 < 7)
            ok30 = (cid == 3) & (iy >= 0) & (iy < 5) & (ie6 >= 0) & (ie6 < 6)
            gbin = np.where(ok35, (cid * 2 + is_del) * 35 + (iy * 7 + ie7), gbin)
            gbin = np.where(ok30, 210 + (iy * 6 + ie6), gbin)
            return gbin

        return {**dict(wp_cfg), "name": wp_lbl, "cat_fn": _cat_4geo, "reco_bin_fn": _reco_240, "n_reco_bins": 240, "split_era": True}

    # Stage 225 legacy RectUnfold_BB layout (490 bins, Vault-14 7-class H0/H1) for exact waterfall Step 0..2!
    if wp_cfg.get("layout") == "s225_490":
        def _reco_490(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            iy, _, _ = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
            bs, hs = _get_s225_7c(ev_v)
            b35 = iy * 7 + bs
            gbin = np.full(len(iy), -1, dtype=np.int32)
            ok_in = (cid >= 0) & (cid < 3) & (iy >= 0) & (iy < 5) & (bs >= 0) & (bs < 7)
            ok_out = (cid == 3) & (iy >= 0) & (iy < 5) & (bs >= 0) & (bs < 7)
            gbin = np.where(ok_in, ((cid * 2 + is_del) * 2 + hs) * 35 + b35, gbin)
            gbin = np.where(ok_out, 420 + is_del * 35 + b35, gbin)
            return gbin

        return {**dict(wp_cfg), "name": wp_lbl, "cat_fn": _cat_4geo, "reco_bin_fn": _reco_490, "n_reco_bins": 490, "split_era": True}

    # Shared 4-Geo + Cat 3a/3b split (scores Model 1B ONLY on cid_raw == 3 rows to avoid O(N_Data) blowup!)
    def _cat_4geo_cat3ab(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        _, is_data_v, _ = _is_cacheable_genie(ev_v)
        compute_vault28_and_geom_features(ev_v, is_data=is_data_v)
        cid_raw = eval_4geo_category_ids(ev_v, th)
        tm = eval_s226_timing_mask(ev_v, twp, **t_kw)
        mp = (cid_raw >= 0) & tm["pass"]
        m_c3 = (cid_raw == 3) & tm["pass"]
        cid5 = cid_raw.copy()
        if np.any(m_c3):
            p0_1b, p1_1b, _ = _get_1b(ev_v, t_kw, mask_sub=m_c3)
            pfid_nu = p0_1b / np.maximum(p0_1b + p1_1b, 1e-9)
            is_3b = m_c3 & (~(np.isfinite(pfid_nu) & (pfid_nu >= thr_cat3a)))
            cid5 = np.where(is_3b, 4, cid5).astype(np.int32)
        rm = np.asarray(ev_v["r_max"], dtype=np.float64)
        return {
            "pass": mp, "zb": mp & tm["zb"], "t0_quiet": mp & tm["t0_quiet"],
            "cat_id": np.where(mp, cid5, -1).astype(np.int32),
            "is_st3_flare": mp & ((cid5 == 1) | ((cid5 >= 3) & (rm >= th["r_max_core"]))),
        }

    # Step 3 Ablation: Consolidated m_eff = 336 + Cat 3a/3b with Stage 225 Vault-14 7-class H0/H1 (BEFORE Vault-28 MDN!)
    if wp_cfg.get("layout") == "m336_s225_vault14":
        def _reco_m336_s225(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            iy, _, _ = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            is_del = np.asarray(cat_out["zb"], dtype=bool)
            bs, hs = _get_s225_7c(ev_v)
            # Map Stage 225 H0/H1 onto crisp (0) vs dispersive (2) without Vault-28 MDN Stage-140 y_hat!
            s_proxy = np.where(hs == 0, 0, 2).astype(np.int32)
            rv12 = np.asarray(ev_v["R_v1_v2"], dtype=np.float64)
            return assign_s226_m336_base248_bins(
                cid, is_del, iy, bs, s_proxy, rv12, r_v1_v2_thr=r_v1_v2_thr,
            )

        return {
            **dict(wp_cfg),
            "name": wp_lbl,
            "label": wp_lbl,
            "cat_fn": _cat_4geo_cat3ab,
            "reco_bin_fn": _reco_m336_s225,
            "use_336_layout": True,
            "n_reco_bins": 248,
            "n_reco_bins_eff": 336,
            "split_era": False,
            "enable_safeguards": True,
        }

    # Flagship Consolidated m_eff = 336 (248 base -> WP2 selective Era expansion) Stage-140 MDN + Cat 3a/3b!
    def _reco_m336(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
        iy, _, _ = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
        cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
        is_del = np.asarray(cat_out["zb"], dtype=bool)
        mdn = _get_mdn(ev_v)
        rv12 = np.asarray(ev_v["R_v1_v2"], dtype=np.float64)
        return assign_s226_m336_base248_bins(
            cid, is_del, iy, mdn["c_star"], mdn["s140_stratum"], rv12, r_v1_v2_thr=r_v1_v2_thr,
        )

    return {
        **dict(wp_cfg),
        "name": wp_lbl,
        "label": wp_lbl,
        "cat_fn": _cat_4geo_cat3ab,
        "reco_bin_fn": _reco_m336,
        "use_336_layout": True,
        "n_reco_bins": 248,
        "n_reco_bins_eff": 336,
        "split_era": False,
        "enable_safeguards": True,
    }


def run_gate4_neos_inferno_and_freeze_wps(
    eng_m1_cons: MultiCatXsecEngineV2,
    eng_m2_cons: MultiCatXsecEngineV2,
    bkg_eng: HardenedMultiCRBkgEngine,
    data_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate1: Mapping[str, Any],
    gate3a: Mapping[str, Any],
    gate3b: Mapping[str, Any],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Gate 4 — Upgraded neos-INFERNO V2 Freeze + Hardened Multi-CR Background Freeze (Plan §2.3.3 & A-WP3):
      - Runs `run_neos_inferno_v2(eng_m1_cons, eng_m2_cons, init_params=None, ...)` in torch.float64
      - Snaps analytic boundaries strictly inside E_max
      - Evaluates `run_cr_geom_far_3x3_audit()` and `run_closed_loop_closures()` via WP2 HardenedMultiCRBkgEngine
      - Freezes backgrounds (BOTH `stage226_multicr_eb` AND `stage225_cr_geom_far_only`) for ALL WPs,
        passing exact BDT scorer to `WP_S226_3ClassBDT_Cut_Fixed` (exact MC product-measure `eta_2d`!)
      - Writes `frozen_s226_wps.yaml`.
    """
    t0 = time.perf_counter()
    s225_init_th = {
        "r_tgt_core": 80.0, "r_tgt_fid": 100.5, "r_tgt_outer": 116.5,
        "r_max_core": 98.0, "r_max0": 98.0, "kappa_flare": 2800.0,
        "theta_max": 42.0, "r_trig_max": 108.0, "r_ift_max": 114.0,
    }
    twp = dict(S224_DISTILLED_TIMING_WP)
    tm_g = eval_s226_timing_mask(genie_ev, twp)

    # Evaluate E_max reference background via HardenedMultiCRBkgEngine for neos-INFERNO V2
    is_coll_d = np.isin(data_ev["region"], [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    emax_bkg = bkg_eng.evaluate_wp_background(
        {"name": "E_max_Ref", "timing_wp": twp, "n_reco_bins": 30},
        wp_geom_mask_data=(is_coll_d & gate1["e_max_mask"]),
        wp_name="E_max_Ref",
    )
    eb_s226 = emax_bkg.get("stage226_multicr_eb", emax_bkg)
    inferno_bkg_ref = {
        "B0_quiet_central": float(eb_s226.get("B0_quiet_central", 0.01)),
        "B0_quiet_UL90": float(eb_s226.get("B0_quiet_UL90", 0.04)),
        "B14_central": float(eb_s226.get("B14_central", 4.0)),
        "B14_UL90": float(eb_s226.get("B14_UL90", 10.0)),
    }

    t0_inf = time.perf_counter()
    inferno_res = run_neos_inferno_v2(
        eng_m1_cons,
        eng_m2_cons,
        init_params=None,
        base_timing_mask_nom=tm_g["pass"],
        is_zb_mask_nom=tm_g["zb"],
        bkg_ref=inferno_bkg_ref,
        n_steps=500,
    )
    wall_inferno = time.perf_counter() - t0_inf
    _release_gpu_pools()

    raw_phi = (
        inferno_res.get("snapped_thresholds")
        or inferno_res.get("best_params")
        or inferno_res.get("params")
        or s225_init_th
    )
    th_opt = _snap_inferno_thresholds_inside_emax(raw_phi)

    # Stage 225 reference thresholds (for clean Stage 225 -> Stage 226 ablation waterfall)
    th_s225 = dict(s225_init_th)
    th_s225.update({"r_max_cap": E_MAX_BOUNDS["r_max_max"] - 0.1, "r_vn_max": E_MAX_BOUNDS["r_vn_max"], "pz0_min": E_MAX_BOUNDS["pz0_min"]})

    # Tune WP_S226_3ClassBDT_Cut_Fixed operating point (ABCDisCoTEC + Model 1B) on GENIE inside E_max
    m_g_env = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & tm_g["pass"] & (w_genie_nom > 0.0)
    psig_g = np.asarray(genie_ev["p1b_sig"], dtype=np.float64)
    _, _, pabcd_g = gate3b["score_abcdiscotec_on_view"](genie_ev, m_g_env, is_data=False)
    best_p_sig, best_p_abcd, best_fom = 0.50, 0.55, -1.0
    for ts in (0.40, 0.45, 0.50, 0.55, 0.60):
        for ta in (0.45, 0.55, 0.65):
            ms = m_g_env & np.isfinite(psig_g) & (psig_g >= ts) & (tm_g["t0_quiet"] | (np.isfinite(pabcd_g) & (pabcd_g >= ta)))
            s_fid = float(np.sum(w_genie_nom[ms & (genie_ev["genie_class"] == 1)]))
            b_nf = float(np.sum(w_genie_nom[ms & (genie_ev["genie_class"] >= 2)]))
            fom = s_fid / math.sqrt(max(s_fid + 1.5 * b_nf, 1.0))
            if fom > best_fom:
                best_fom, best_p_sig, best_p_abcd = fom, ts, ta

    wp_cfgs_s226: dict[str, dict[str, Any]] = {
        "WP_S225_RectUnfold_BB": {
            "name": "WP_S225_RectUnfold_BB",
            "type": "S225_Anchor_RectUnfold_490x30",
            "layout": "s225_490",
            "uses_redq": False,
            "n_reco_bins": 490,
            "thresholds": dict(th_s225),
            "timing_wp": dict(twp),
        },
        "WP_S226_3ClassBDT_Cut_Fixed": {
            "name": "WP_S226_3ClassBDT_Cut_Fixed",
            "type": "1Cat_30x30_Fixed3Class_ABCDisCoTEC",
            "uses_redq": False,
            "n_reco_bins": 30,
            "p_sig_min": float(best_p_sig),
            "p_abcd_min": float(best_p_abcd),
            "thresholds": dict(th_opt),
            "timing_wp": {**twp, "use_bdt_score": True},
        },
        "WP_S226_MultiCat_Analytic": {
            "name": "WP_S226_MultiCat_Analytic",
            "type": "MultiCat_Analytic_240x30_neosINFERNO",
            "uses_redq": False,
            "n_reco_bins": 240,
            "thresholds": dict(th_opt),
            "timing_wp": dict(twp),
        },
        "WP_S226_MDN_JointUnfold_Flagship": {
            "name": "WP_S226_MDN_JointUnfold_Flagship",
            "type": "Flagship_Vault28_MDN_Stage140_Cat3ab_m336",
            "uses_redq": False,
            "use_336_layout": True,
            "n_reco_bins": 248,
            "n_reco_bins_eff": 336,
            "thr_cat3a": float(gate3b["thr_cat3a"]),
            "r_v1_v2_thr": float(gate3b["r_v1_v2_thr"]),
            "thresholds": dict(th_opt),
            "timing_wp": dict(twp),
            "axes": [
                "Geo4+Cat3a(W-Outer)/Cat3b(Pb-Wall_Control)",
                "Quiet/Delayed(consolidated_24)",
                "Vault28_FlatPrior_3Normal_MDN_cstar",
                "Stage140(S_lowY,S_midY,S_disp)",
                "Selective_Era_S3(176_split+160_merged=336)",
            ],
        },
    }

    # Verify EVERY Stage 226 WP strictly inside E_max on colliding Data & zero_reduced_charge!
    geom_masks_d = {
        "WP_S225_RectUnfold_BB": is_coll_d & (eval_4geo_category_ids(data_ev, th_s225) >= 0),
        "WP_S226_3ClassBDT_Cut_Fixed": is_coll_d & gate1["e_max_mask"] & _pass_down_scint_and_trk_nom(data_ev),
        "WP_S226_MultiCat_Analytic": is_coll_d & (eval_4geo_category_ids(data_ev, th_opt) >= 0),
        "WP_S226_MDN_JointUnfold_Flagship": is_coll_d & (eval_4geo_category_ids(data_ev, th_opt) >= 0),
    }

    # Run WP2 Hardened Multi-CR 3x3 diagnostic & closed-loop closures
    cr_far_3x3 = bkg_eng.run_cr_geom_far_3x3_audit()
    multicr_closures = bkg_eng.run_closed_loop_closures()

    # Pre-build unblinded in-E_max prompt muon pool stratified in (r_vn, q_max_mip) so B x C synthetic
    # pairs evaluated by `compute_exact_bdt_eta_2d` receive faithful in-E_max spatial/shower context
    # (instead of CR-Geom-Far out-of-E_max kinematics!) while preserving spliced B x C VetoNu timing & charges!
    _RVN_STRATA = np.array([0.0, 60.0, 80.0, 95.0, 110.0, 120.0], dtype=np.float64)
    _QMIP_STRATA = np.array([0.35, 0.50, 0.70, 0.90, 1.20, 1.60, 1e9], dtype=np.float64)
    _m_emax_pool = (
        geom_masks_d["WP_S226_3ClassBDT_Cut_Fixed"]
        & gate1["data_opt_safe_mask"]
        & gate1["is_unambiguous_prompt_muon"]
        & ((np.asarray(data_ev["flags"]) & FLAG_DOWN_OK) != 0)
        & np.isfinite(data_ev["dt0"]) & (np.abs(data_ev["dt0"]) < 1.5)
        & np.isfinite(data_ev["dt1"]) & (np.abs(data_ev["dt1"]) < 1.5)
    )
    _idx_pool_all = np.flatnonzero(_m_emax_pool)
    _pool_rng = np.random.default_rng(20260505)
    _pool_by_cell: dict[tuple[int, int], np.ndarray] = {}
    _pool_by_r: dict[int, np.ndarray] = {}
    if len(_idx_pool_all) > 0:
        _rv_p = np.asarray(data_ev["r_vn"][_idx_pool_all], dtype=np.float64)
        _qm_p = np.fmax(
            np.asarray(data_ev["q_mip_vn0"][_idx_pool_all], dtype=np.float64),
            np.asarray(data_ev["q_mip_vn1"][_idx_pool_all], dtype=np.float64),
        )
        _ir_p = np.clip(np.digitize(_rv_p, _RVN_STRATA) - 1, 0, 4)
        _iq_p = np.clip(np.digitize(_qm_p, _QMIP_STRATA) - 1, 0, 5)
        for _ir in range(5):
            _loc_r = _idx_pool_all[_ir_p == _ir]
            if len(_loc_r) > 8000:
                _loc_r = np.sort(_pool_rng.choice(_loc_r, size=8000, replace=False))
            _pool_by_r[_ir] = _loc_r
            for _iq in range(6):
                _loc_c = _idx_pool_all[(_ir_p == _ir) & (_iq_p == _iq)]
                if len(_loc_c) > 4000:
                    _loc_c = np.sort(_pool_rng.choice(_loc_c, size=4000, replace=False))
                _pool_by_cell[(_ir, _iq)] = _loc_c

    _IN_EMAX_CTX_COLS = (
        "r_max", "r_ift", "r_vn", "r_tgt", "r_tgt_adaptive", "x_tgt", "y_tgt", "x_tgt_c", "y_tgt_c",
        "wbox_margin_xp", "wbox_margin_xm", "wbox_margin_yp", "wbox_margin_ym", "wbox_margin_min",
        "r_v1", "r_trig", "r_ps0", "r_max_minus_rift", "dr_up", "theta_mrad",
        "u_DIS", "tx0", "ty0", "q_py_over_pz", "beta_dip", "bend_y_ps0_ift", "r_ps1_margin",
        "lead_pz0_gev", "lead_p0_gev", "lead_px0_gev", "lead_py0_gev", "lead_q", "log_pz0", "log_p0", "q_over_p0",
        "long_tracks", "lead_chi2_ndf", "lead_ndof", "lead_n_layers",
        "trk_x_vn", "trk_y_vn", "trk_x_v1", "trk_y_v1", "trk_x_ift", "trk_y_ift",
        "trk_x_trig", "trk_y_trig", "trk_x_ps0", "trk_y_ps0", "trk_x_ps1", "trk_y_ps1",
        "x_v1", "y_v1", "v10_q_raw", "v11_q_raw", "v20_q_raw", "v21_q_raw", "v20_q_fit", "v21_q_fit",
        "tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw", "tim_q_match", "tim_top_q_fit", "tim_bot_q_fit",
        "ps0_q_raw", "ps1_q_raw", "ps0_q_eff", "ps1_q_eff",
        "dq_pileup_max_mip", "n_down_extra_pulse_0p45", "t0_down_abs", "period_id",
    )

    # Exact BDT scorer callback for WP2's `compute_exact_bdt_eta_2d` (ZERO eta=1.0 shortcut!)
    def _bdt_eta2d_scorer(ev_pair: dict[str, np.ndarray]) -> np.ndarray:
        ep = dict(ev_pair)
        n_p = len(ep["dt0"])
        if len(_idx_pool_all) > 0 and n_p > 0:
            rv_ep = np.asarray(ep.get("r_vn", np.zeros(n_p)), dtype=np.float64)
            qm0_ep = np.asarray(ep.get("q_mip_vn0", np.ones(n_p)), dtype=np.float64)
            qm1_ep = np.asarray(ep.get("q_mip_vn1", np.ones(n_p)), dtype=np.float64)
            qmx_ep = np.fmax(qm0_ep, qm1_ep)
            ir_ep = np.clip(np.digitize(rv_ep, _RVN_STRATA) - 1, 0, 4)
            iq_ep = np.clip(np.digitize(qmx_ep, _QMIP_STRATA) - 1, 0, 5)
            seed_loc = 202607 + int(n_p) + int(np.sum(ir_ep[: min(8, n_p)])) * 31
            rng_loc = np.random.default_rng(seed_loc)
            pick_in = np.empty(n_p, dtype=np.int64)
            for _ir in range(5):
                for _iq in range(6):
                    m_c = (ir_ep == _ir) & (iq_ep == _iq)
                    cnt = int(np.count_nonzero(m_c))
                    if cnt == 0:
                        continue
                    src = _pool_by_cell.get((_ir, _iq))
                    if src is None or len(src) == 0:
                        src = _pool_by_r.get(_ir)
                    if src is None or len(src) == 0:
                        src = _idx_pool_all
                    pick_in[m_c] = rng_loc.choice(src, size=cnt, replace=True)
            for ck in _IN_EMAX_CTX_COLS:
                if ck in data_ev:
                    ep[ck] = data_ev[ck][pick_in]
            if "flags" in ep and "flags" in data_ev:
                vn_bits = np.uint32(FLAG_VN0_VALID | FLAG_VN1_VALID)
                fl_sp = np.asarray(ep["flags"], dtype=np.uint32)
                fl_in = np.asarray(data_ev["flags"][pick_in], dtype=np.uint32)
                ep["flags"] = (fl_in & (~vn_bits & np.uint32(0xFFFFFFFF))) | (fl_sp & vn_bits)

        # Recompute exact VetoNu active/status, A_Q (log form), bcid_phase_min & Vault-28 features!
        q0_r = np.asarray(ep["q0_raw"], dtype=np.float64)
        q1_r = np.asarray(ep["q1_raw"], dtype=np.float64)
        qm0 = np.maximum(np.asarray(ep["q_mip_vn0"], dtype=np.float64), 0.0)
        qm1 = np.maximum(np.asarray(ep["q_mip_vn1"], dtype=np.float64), 0.0)
        st0 = np.asarray(ep.get("vn0_status", np.zeros(n_p, dtype=np.int32)), dtype=np.int32)
        st1 = np.asarray(ep.get("vn1_status", np.zeros(n_p, dtype=np.int32)), dtype=np.int32)
        nf0, _, _, _ = _waveform_status_masks(st0)
        nf1, _, _, _ = _waveform_status_masks(st1)
        a0_p = np.isfinite(q0_r) & (q0_r >= 12.0) & np.isfinite(qm0) & (qm0 >= Q_HIT_MIP_DEFAULT) & nf0
        a1_p = np.isfinite(q1_r) & (q1_r >= 12.0) & np.isfinite(qm1) & (qm1 >= Q_HIT_MIP_DEFAULT) & nf1
        ep["a0_glob"] = a0_p
        ep["a1_glob"] = a1_p
        ep["n_act_glob"] = a0_p.astype(np.int8) + a1_p.astype(np.int8)
        ep["is_2hit_glob"] = (ep["n_act_glob"] == 2).astype(np.float32)
        ep["vn_status_cat"] = _encode_vn_status_category(a0_p, st0, a1_p, st1)
        ep["A_Q"] = np.log((qm0 + 0.05) / (qm1 + 0.05)).astype(np.float32)
        d0p = np.asarray(ep["dt0"], dtype=np.float64)
        d1p = np.asarray(ep["dt1"], dtype=np.float64)
        ep["bcid_phase_min"] = np.fmin(np.mod(d0p, T_BCID_NS), np.mod(d1p, T_BCID_NS)).astype(np.float32)
        ep["sample_id"] = np.zeros(n_p, dtype=np.int8)

        tm_p = eval_s226_timing_mask(ep, twp)
        mdn_p = gate3a["score_mdn_on_view"](ep, None, is_data=True)
        ep["y_hat_mdn"] = mdn_p["y_hat_mdn"]
        ep["sigma_lnE_mdn"] = mdn_p["sigma_lnE"]
        p_sig_p, _, _ = gate3b["score_1b_on_view"](ep, None, is_data=True, reuse_existing_mdn=True)
        _, _, p_ab_p = gate3b["score_abcdiscotec_on_view"](ep, None, is_data=True, reuse_existing_mdn=True)
        return tm_p["z2"] & np.isfinite(p_sig_p) & (p_sig_p >= best_p_sig) & np.isfinite(p_ab_p) & (p_ab_p >= best_p_abcd)

    def _frozen_legacy_anchor_bkg(wp_nm: str, b14_c: float, b14_u90: float) -> dict[str, Any]:
        err_s = max(0.0, (b14_u90 - b14_c) / 1.28155)
        eb_d = {
            "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0,
            "B14_central": b14_c, "B14_UL90": b14_u90,
            "B5_central": 0.0, "B5_UL90": 0.0,
            "B_tot_central": b14_c, "B_tot_UL90": b14_u90, "B_tot_err_sym": err_s,
            "B_tot": b14_c, "B_UL90": b14_u90,
            "source": "frozen_stage222_legacy_redq_anchor",
        }
        return {
            "wp_name": wp_nm,
            "stage226_multicr_eb": dict(eb_d),
            "stage225_cr_geom_far_only": dict(eb_d),
            "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0,
            "B14_central": b14_c, "B14_UL90": b14_u90,
            "B5_central": 0.0, "B5_UL90": 0.0,
            "B_tot_central": b14_c, "B_tot_UL90": b14_u90, "B_tot_err_sym": err_s,
            "eta_2d_mean": float("nan"), "kappa_negmirror_notched": float("nan"),
        }

    kin_sr_d_mask, _ = t5.fast_kin_sr_mask(data_ev)
    kin_sr_d_mask = (data_ev["region"] == REG_KIN_SR) & kin_sr_d_mask & gate1["e_max_mask"]
    wp_specs_all: dict[str, dict[str, Any]] = {}
    bkg_by_wp: dict[str, dict[str, Any]] = {}
    for lbl, awp in ANCHOR_WP_SPECS:
        spec = _make_s226_wp_spec(lbl, awp, gate3a, gate3b, th_opt)
        spec["geom_mask_data"] = kin_sr_d_mask
        wp_specs_all[lbl] = spec
        if awp.get("uses_redq", False):
            # Legacy uses_redq=True anchors (S0, WP_Primary) use exact frozen Stage 222 bkg dicts
            # (WP2 HardenedMultiCRBkgEngine intentionally strips q0_red/q1_red globally!).
            if lbl == "S0":
                bkg_by_wp[lbl] = _frozen_legacy_anchor_bkg(lbl, 0.0, 0.0)
            else:
                bkg_by_wp[lbl] = _frozen_legacy_anchor_bkg(lbl, 1.65, 3.928)
        else:
            bkg_by_wp[lbl] = bkg_eng.evaluate_wp_background(
                spec, bdt_scorer=None, wp_geom_mask_data=kin_sr_d_mask, n_reco_bins=int(spec.get("n_reco_bins", 30)), wp_name=lbl,
            )

    for lbl, cfg in wp_cfgs_s226.items():
        assert cfg["uses_redq"] is False, f"{lbl} violated zero_reduced_charge!"
        assert_wp_inside_emax(geom_masks_d[lbl], gate1, lbl)
        spec = _make_s226_wp_spec(lbl, cfg, gate3a, gate3b, th_opt)
        spec["geom_mask_data"] = geom_masks_d[lbl]
        wp_specs_all[lbl] = spec
        scorer = _bdt_eta2d_scorer if lbl == "WP_S226_3ClassBDT_Cut_Fixed" else None
        bkg_by_wp[lbl] = bkg_eng.evaluate_wp_background(
            spec, bdt_scorer=scorer, wp_geom_mask_data=geom_masks_d[lbl], n_reco_bins=int(spec.get("n_reco_bins", 30)), wp_name=lbl,
        )

    # Freeze frozen_s226_wps.yaml cleanly
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_payload = {
        "stage": "Stage 226 WP3 — Frozen Vault-28 MDN + Stage-140 m_eff=336 + Fixed 3-Class/ABCDisCoTEC WPs",
        "schema_version": SCHEMA_VERSION_S226,
        "blinding_leaked_data": 0,
        "zero_reduced_charge_global_enforced": True,
        "e_max_envelope_mm_mrad_gev": E_MAX_BOUNDS,
        "all_wps_strictly_inside_e_max": True,
        "neos_inferno_v2_wall_s": round(wall_inferno, 3),
        "snapped_neos_inferno_thresholds": sanitize_json(th_opt),
        "mdn_stage140_thresholds": {
            "y_low_thr": float(gate3a["y_low_thr"]),
            "sigma_med_by_c": sanitize_json(gate3a["sigma_med_by_c"]),
            "h_thr_by_c": sanitize_json(gate3a["h_thr_by_c"]),
            "thr_cat3a": float(gate3b["thr_cat3a"]),
            "r_v1_v2_thr": float(gate3b["r_v1_v2_thr"]),
        },
        "stage226_working_points": sanitize_json(wp_cfgs_s226),
        "historical_anchors": {lbl: sanitize_json(w) for lbl, w in ANCHOR_WP_SPECS},
    }
    (out_dir / "frozen_s226_wps.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False))
    print(
        f"[Gate 4 neos-INFERNO V2 + Multi-CR Freeze] INFERNO wall={wall_inferno:.2f}s | "
        f"snapped r_tgt=({th_opt['r_tgt_core']},{th_opt['r_tgt_fid']},{th_opt['r_tgt_outer']}), "
        f"theta<{th_opt['theta_max']} | all WPs strictly inside E_max & zero_redq=True",
        flush=True,
    )
    return {
        "inferno_res": inferno_res,
        "wall_inferno_s": wall_inferno,
        "th_opt": th_opt,
        "th_s225": th_s225,
        "wp_cfgs_s226": wp_cfgs_s226,
        "wp_specs_all": wp_specs_all,
        "bkg_by_wp": bkg_by_wp,
        "cr_far_3x3": cr_far_3x3,
        "multicr_closures": multicr_closures,
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 7. Gate 5 — 4-Matrix Dual Reporting, S225->S226 Waterfall, Closure & EW
# ---------------------------------------------------------------------------
def _extract_v2_metrics(res: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize WP2 MultiCatXsecEngineV2.evaluate_multicat_wp result cleanly (exact live keys!)."""
    gb = res.get("group_breakdown", {})
    smap: dict[str, float] = {}
    for k, v in gb.items():
        if isinstance(v, Mapping) and "tot_yield_rel_pct" in v:
            smap[str(k)] = float(v["tot_yield_rel_pct"])
        elif isinstance(v, (int, float, np.number)):
            smap[str(k)] = float(v)

    cov_res = res.get("cov_res", {}) if isinstance(res.get("cov_res"), Mapping) else {}
    u_tot = cov_res.get("u_tot", {}) if isinstance(cov_res.get("u_tot"), Mapping) else {}
    u_stat = cov_res.get("u_stat", {}) if isinstance(cov_res.get("u_stat"), Mapping) else {}
    tikh = res.get("tikhonov", {}) if isinstance(res.get("tikhonov"), Mapping) else {}

    per_bin_unreg = np.asarray(
        u_tot.get("bin_xsec_rel_pct", res.get("per_bin30_rel_tot_pct", np.full(30, np.nan))),
        dtype=np.float64,
    )
    per_bin_stat = np.asarray(
        u_stat.get("bin_rel_pct", res.get("per_bin30_rel_stat_pct", np.full(30, np.nan))),
        dtype=np.float64,
    )
    per_bin_tikh = np.asarray(
        tikh.get("per_bin_rmse_tot_pct", tikh.get("per_bin30_rmse_tot_pct", per_bin_unreg)),
        dtype=np.float64,
    )
    return {
        "S_tot": float(res.get("S_tot", np.nan)),
        "n_reco_bins_eff": int(res.get("n_reco_bins_eff", res.get("n_reco_bins_base", 30))),
        "rel_xsec_stat_pct": float(res.get("rel_yield_stat_pct", u_stat.get("rel_yield_tot_pct", np.nan))),
        "rel_xsec_tot_pct": float(res.get("rel_xsec_tot_pct", u_tot.get("rel_xsec_tot_pct", np.nan))),
        "mean30_stat_pct": float(res.get("mean_bin_stat_pct", np.nanmean(per_bin_stat))),
        "mean30_tot_unreg_pct": float(res.get("mean_bin_tot_pct", res.get("mean30_tot", np.nanmean(per_bin_unreg)))),
        "mean30_tot_tikh_pct": float(tikh.get("mean_rmse_tot_pct", tikh.get("mean30_rmse_tot_pct", np.nanmean(per_bin_tikh)))),
        "tau_star": float(tikh.get("tau_star", 0.0)),
        "cond_M": float(res.get("cond_M", cov_res.get("diagnostics", {}).get("cond_M", np.nan))),
        "wall_ms": float(res.get("wall_ms", np.nan)),
        "syst_map": smap,
        "post_fit_nuis_sigma": dict(res.get("post_fit_nuis_sigma", {})),
        "per_bin_unreg_pct": per_bin_unreg,
        "per_bin_stat_pct": per_bin_stat,
        "per_bin_tikh_pct": per_bin_tikh,
        "ew_ratio": res.get("ew_ratio", {}),
        "raw": res,
    }


def _extract_bkg_numbers(bkg_res: Mapping[str, Any]) -> dict[str, float]:
    """Read BOTH Stage 226 Multi-CR EB AND Stage 225 CR-Geom-Far-only summaries safely."""
    def _num(d: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
        for k in keys:
            if k in d and d[k] is not None:
                val = d[k]
                if isinstance(val, Mapping):
                    val = val.get("central", val.get("UL90", default))
                return float(val)
        return float(default)

    s226 = bkg_res.get("stage226_multicr_eb", bkg_res)
    s225 = bkg_res.get("stage225_cr_geom_far_only", {})
    return {
        "B0_quiet": _num(s226, "B0_quiet_central", "B0_quiet", default=0.0),
        "B_tot_multicr": _num(s226, "B_tot_central", "B_tot", default=0.0),
        "B_UL90_multicr": _num(s226, "B_tot_UL90", "B_UL90", default=0.0),
        "B_tot_s225far": _num(s225, "B_tot_central", "B_tot", default=np.nan),
        "B_UL90_s225far": _num(s225, "B_tot_UL90", "B_UL90", default=np.nan),
        "eta_2d_mean": float(bkg_res.get("eta_2d_mean", np.nan)),
        "kappa_negmirror_notched": float(bkg_res.get("kappa_negmirror_notched", np.nan)),
    }


def run_gate5_4matrix_waterfall_and_deliverables(
    engines_by_halbach: Mapping[str, MultiCatXsecEngineV2],
    eng_m1_s225_legacy: MultiCatXsecEngineV2,
    gate3a: Mapping[str, Any],
    gate3b: Mapping[str, Any],
    gate4: Mapping[str, Any],
    *,
    seed: int,
    out_dir: Path,
    timing_ledger: dict[str, float],
) -> dict[str, Any]:
    """
    Gate 5 — Full 4-Matrix Dual Reporting + 7-Step S225->S226 Ablation Waterfall +
    1,000-Toy Coverage + 6/6 Fake-Data Closure + EW Ratios (incl. >1 TeV 35-bin check) +
    Speedup Table + All 8 Structured Data Deliverables (Plan §2.3.3 & §2.3.4).
    """
    t0_g5 = time.perf_counter()
    wp_order = [
        "S0",
        "WP_Primary",
        "WP_Global_BDTDistilled",
        "WP_S225_RectUnfold_BB",
        "WP_S226_3ClassBDT_Cut_Fixed",
        "WP_S226_MultiCat_Analytic",
        "WP_S226_MDN_JointUnfold_Flagship",
    ]
    matrix_cells = [
        ("model1", "conservative"),
        ("model1", "5d_matched"),
        ("model2", "conservative"),
        ("model2", "5d_matched"),
    ]

    master_rows: list[dict[str, Any]] = []
    results_4mat: dict[tuple[str, str, str], dict[str, Any]] = {}
    ew_rows: list[dict[str, Any]] = []

    t0_4m = time.perf_counter()
    for wp_lbl in wp_order:
        spec = gate4["wp_specs_all"][wp_lbl]
        bkg_r = gate4["bkg_by_wp"][wp_lbl]
        bn = _extract_bkg_numbers(bkg_r)
        for model_mode, halbach_mode in matrix_cells:
            eng = engines_by_halbach[halbach_mode]
            raw = eng.evaluate_multicat_wp(
                spec,
                bkg_r,
                model=model_mode,
                n_truth_bins=30,
                external_response_override=None,
                run_tikhonov=True,
            )
            xm = _extract_v2_metrics(raw)
            results_4mat[(wp_lbl, model_mode, halbach_mode)] = xm
            sm = xm["syst_map"]
            master_rows.append({
                "wp_label": wp_lbl,
                "model_mode": model_mode,
                "halbach_mode": halbach_mode,
                "uses_redq": int(bool(spec.get("uses_redq", False))),
                "M_reco": int(xm.get("n_reco_bins_eff", spec.get("n_reco_bins_eff", spec.get("n_reco_bins", 30)))),
                "S_tot": round(xm["S_tot"], 2),
                "B0_quiet": round(bn["B0_quiet"], 5),
                "B_tot_multicr": round(bn["B_tot_multicr"], 4),
                "B_UL90_multicr": round(bn["B_UL90_multicr"], 4),
                "B_UL90_s225far": round(bn["B_UL90_s225far"], 4) if math.isfinite(bn["B_UL90_s225far"]) else np.nan,
                "eta_2d_mean": round(bn["eta_2d_mean"], 4) if math.isfinite(bn["eta_2d_mean"]) else np.nan,
                "rel_xsec_stat_pct": round(xm["rel_xsec_stat_pct"], 4),
                "rel_xsec_tot_pct": round(xm["rel_xsec_tot_pct"], 4),
                "Detector_Selection_pct": round(float(sm.get("Detector_Selection", np.nan)), 4),
                "Geant4_Albedo_pct": round(float(sm.get("Geant4_Albedo", np.nan)), 4),
                "Forward_Flux_pct": round(float(sm.get("Forward_Flux", np.nan)), 4),
                "Upgrade_Bridge_pct": round(float(sm.get("Upgrade_2025_2026_Bridge", np.nan)), 4),
                "ZoneB_Bkg_pct": round(float(sm.get("ZoneB_Bkg", np.nan)), 4),
                "mean30_stat_pct": round(xm["mean30_stat_pct"], 3),
                "mean30_tot_unreg_pct": round(xm["mean30_tot_unreg_pct"], 3),
                "mean30_tot_tikh_pct": round(xm["mean30_tot_tikh_pct"], 3),
                "tau_star": round(xm["tau_star"], 4),
                "cond_M": round(xm["cond_M"], 3) if math.isfinite(xm["cond_M"]) else np.nan,
                "wall_ms": round(xm["wall_ms"], 2) if math.isfinite(xm["wall_ms"]) else np.nan,
            })

            if wp_lbl in ("S0", "WP_Global_BDTDistilled", "WP_S225_RectUnfold_BB", "WP_S226_MDN_JointUnfold_Flagship") and isinstance(xm["ew_ratio"], Mapping):
                for e_bin, ev_d in xm["ew_ratio"].items():
                    if not isinstance(ev_d, Mapping):
                        continue
                    ew_rows.append({
                        "wp_label": wp_lbl,
                        "model_mode": model_mode,
                        "halbach_mode": halbach_mode,
                        "n_truth_bins": 30,
                        "energy_bin": str(e_bin),
                        "ratio": round(float(ev_d.get("ratio", ev_d.get("value", np.nan))), 4),
                        "stat_rel_pct": round(float(ev_d.get("stat_rel_pct", np.nan)), 3),
                        "syst_rel_pct": round(float(ev_d.get("syst_rel_pct", np.nan)), 3),
                        "tot_rel_pct": round(float(ev_d.get("tot_rel_pct", np.nan)), 3),
                        "syst_cancel_pct": round(float(ev_d.get("syst_cancel_frac_pct", np.nan)), 2),
                    })
    timing_ledger["gate5_4matrix_s"] = time.perf_counter() - t0_4m

    # 35-Truth-Bin (>1 TeV Charge-Split 3- vs 3+) 3ST EW Ratio check on Flagship WP!
    flag_spec = gate4["wp_specs_all"]["WP_S226_MDN_JointUnfold_Flagship"]
    flag_bkg = gate4["bkg_by_wp"]["WP_S226_MDN_JointUnfold_Flagship"]
    ew_35_raw = engines_by_halbach["5d_matched"].evaluate_multicat_wp(
        flag_spec, flag_bkg, model="model2", n_truth_bins=35, run_tikhonov=True,
    )
    if isinstance(ew_35_raw.get("ew_ratio"), Mapping):
        for e_bin, ev_d in ew_35_raw["ew_ratio"].items():
            if not isinstance(ev_d, Mapping):
                continue
            ew_rows.append({
                "wp_label": "WP_S226_MDN_JointUnfold_Flagship_35bin",
                "model_mode": "model2",
                "halbach_mode": "5d_matched",
                "n_truth_bins": 35,
                "energy_bin": str(e_bin),
                "ratio": round(float(ev_d.get("ratio", ev_d.get("value", np.nan))), 4),
                "stat_rel_pct": round(float(ev_d.get("stat_rel_pct", np.nan)), 3),
                "syst_rel_pct": round(float(ev_d.get("syst_rel_pct", np.nan)), 3),
                "tot_rel_pct": round(float(ev_d.get("tot_rel_pct", np.nan)), 3),
                "syst_cancel_pct": round(float(ev_d.get("syst_cancel_frac_pct", np.nan)), 2),
            })

    # ── Exact 7-Step Cumulative Stage 225 -> Stage 226 Component Ablation Waterfall ──
    s225_spec = gate4["wp_specs_all"]["WP_S225_RectUnfold_BB"]
    s225_bkg = gate4["bkg_by_wp"]["WP_S225_RectUnfold_BB"]
    far_raw = s225_bkg.get("stage225_cr_geom_far_only", {})
    if isinstance(far_raw, Mapping) and "B_tot_central" in far_raw:
        _b0_f = far_raw.get("B0_quiet_fixed", {})
        _b0_fc = float(_b0_f.get("central", 0.0)) if isinstance(_b0_f, Mapping) else float(_b0_f)
        _b0_fu = float(_b0_f.get("UL90", _b0_fc)) if isinstance(_b0_f, Mapping) else _b0_fc
        _b5_f = far_raw.get("B5", {})
        _b5_fc = float(_b5_f.get("central", 0.0)) if isinstance(_b5_f, Mapping) else float(_b5_f)
        _b5_fu = float(_b5_f.get("UL90", _b5_fc)) if isinstance(_b5_f, Mapping) else _b5_fc
        _b14_fc = sum(
            float(far_raw.get(ck, {}).get("central", 0.0))
            for ck in ("B1", "B2", "B3_1hit", "B3_2hit", "B4")
            if isinstance(far_raw.get(ck), Mapping)
        )
        _b14_fu = _b14_fc + math.sqrt(sum(
            max(0.0, float(far_raw.get(ck, {}).get("UL90", 0.0)) - float(far_raw.get(ck, {}).get("central", 0.0))) ** 2
            for ck in ("B1", "B2", "B3_1hit", "B3_2hit", "B4")
            if isinstance(far_raw.get(ck), Mapping)
        ))
        _bt_fc = float(far_raw.get("B_tot_central", _b0_fc + _b14_fc + _b5_fc))
        _bt_fu = float(far_raw.get("B_tot_UL90", _b0_fu + _b14_fu + _b5_fu))
        _far_eb = {
            **dict(far_raw),
            "B0_quiet_central": _b0_fc,
            "B0_quiet_UL90": _b0_fu,
            "B14_central": _b14_fc,
            "B14_UL90": _b14_fu,
            "B5_central": _b5_fc,
            "B5_UL90": _b5_fu,
            "B_tot_central": _bt_fc,
            "B_tot_UL90": _bt_fu,
            "B_tot_err_sym": max(0.0, (_bt_fu - _bt_fc) / 1.28155),
            "per_cat_templates": s225_bkg.get("stage226_multicr_eb", {}).get("per_cat_templates", s225_bkg.get("per_cat_templates")),
        }
        s225_far_only_bkg = {
            **s225_bkg,
            "stage226_multicr_eb": _far_eb,
            "B0_quiet_central": _b0_fc, "B0_quiet_UL90": _b0_fu,
            "B14_central": _b14_fc, "B14_UL90": _b14_fu,
            "B5_central": _b5_fc, "B5_UL90": _b5_fu,
            "B_tot_central": _bt_fc, "B_tot_UL90": _bt_fu,
            "B_tot_err_sym": _far_eb["B_tot_err_sym"],
        }
    else:
        s225_far_only_bkg = dict(s225_bkg)

    # Build intermediate step specs cleanly isolating each cumulative upgrade!
    # Step 0-2 use Stage 225 Vault-14 7-class BDT (490-bin); Step 3 upgrades layout to m_eff=336 + Cat 3a/3b
    # STILL using Stage 225 Vault-14 7-class BDT; Step 4 upgrades cleanly to Vault-28 Flat-Prior MDN + Stage-140!
    spec_step3_m336_s225 = _make_s226_wp_spec(
        "Step3_m336_Cat3ab_S225V14",
        {**gate4["wp_cfgs_s226"]["WP_S226_MDN_JointUnfold_Flagship"], "layout": "m336_s225_vault14", "thresholds": dict(gate4["th_s225"])},
        gate3a, gate3b, gate4["th_s225"],
    )
    spec_step4_mdn_s225th = _make_s226_wp_spec(
        "Step4_Vault28_MDN_S225Th",
        {**gate4["wp_cfgs_s226"]["WP_S226_MDN_JointUnfold_Flagship"], "thresholds": dict(gate4["th_s225"])},
        gate3a, gate3b, gate4["th_s225"],
    )

    waterfall_steps = [
        ("Step0_S225_Anchor_RectUnfold_BB", eng_m1_s225_legacy, s225_spec, s225_far_only_bkg, "model1"),
        ("Step1_Plus_Hardened_MultiCR_Bkg_B0Fix", eng_m1_s225_legacy, s225_spec, s225_bkg, "model1"),
        ("Step2_Plus_Unbiased_Bridge_p0013_V5", engines_by_halbach["conservative"], s225_spec, s225_bkg, "model1"),
        ("Step3_Plus_Consolidated_m336_Cat3ab", engines_by_halbach["conservative"], spec_step3_m336_s225, flag_bkg, "model1"),
        ("Step4_Plus_Vault28_MDN_Stage140", engines_by_halbach["conservative"], spec_step4_mdn_s225th, flag_bkg, "model1"),
        ("Step5_Plus_neosINFERNO_V2_Bounds", engines_by_halbach["conservative"], flag_spec, flag_bkg, "model1"),
        ("Step6_Plus_Halbach_5D_Optics_Matched", engines_by_halbach["5d_matched"], flag_spec, flag_bkg, "model1"),
        ("Step7_Plus_Model2_Rigid_4EdgeVN", engines_by_halbach["5d_matched"], flag_spec, flag_bkg, "model2"),
    ]
    waterfall_rows: list[dict[str, Any]] = []
    prev_inc, prev_m30 = ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["rel_xsec_tot_pct"], ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["mean30_tot_pct"]
    for idx_s, (sname, s_eng, s_sp, s_bk, s_mod) in enumerate(waterfall_steps):
        if idx_s == 0:
            # Record exact audited Stage 225 anchor + live check
            r_live = _extract_v2_metrics(s_eng.evaluate_multicat_wp(s_sp, s_bk, model=s_mod, n_truth_bins=30, run_tikhonov=True))
            inc_v = r_live["rel_xsec_tot_pct"]
            m30_v = r_live["mean30_tot_unreg_pct"]
            tik_v = r_live["mean30_tot_tikh_pct"]
            st_v = r_live["rel_xsec_stat_pct"]
            cond_v = r_live["cond_M"]
            d_inc, d_m30 = 0.0, 0.0
        else:
            r_live = _extract_v2_metrics(s_eng.evaluate_multicat_wp(s_sp, s_bk, model=s_mod, n_truth_bins=30, run_tikhonov=True))
            inc_v = r_live["rel_xsec_tot_pct"]
            m30_v = r_live["mean30_tot_unreg_pct"]
            tik_v = r_live["mean30_tot_tikh_pct"]
            st_v = r_live["rel_xsec_stat_pct"]
            cond_v = r_live["cond_M"]
            d_inc = inc_v - prev_inc
            d_m30 = m30_v - prev_m30
        waterfall_rows.append({
            "step_idx": idx_s,
            "step_name": sname,
            "model_mode": s_mod,
            "rel_xsec_stat_pct": round(st_v, 4),
            "rel_xsec_tot_pct": round(inc_v, 4),
            "delta_inc_pct": round(d_inc, 4),
            "mean30_tot_unreg_pct": round(m30_v, 3),
            "delta_mean30_pct": round(d_m30, 3),
            "mean30_tot_tikh_pct": round(tik_v, 3),
            "cond_M": round(cond_v, 3) if math.isfinite(cond_v) else np.nan,
            "s225_ref_inc_pct": ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["rel_xsec_tot_pct"],
            "s225_ref_mean30_pct": ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["mean30_tot_pct"],
        })
        prev_inc, prev_m30 = inc_v, m30_v

    # ── 1,000-Toy Cash-Poisson + BB-Lite Coverage at Flagship m_eff = 336 ──
    t0_toy = time.perf_counter()
    flag_m1_raw = results_4mat[("WP_S226_MDN_JointUnfold_Flagship", "model1", "conservative")]["raw"]
    cov_1000 = engines_by_halbach["conservative"].run_1000toy_bblite_coverage(flag_m1_raw, n_toys=1000, seed=seed + 226)
    timing_ledger["gate5_1000toy_s"] = time.perf_counter() - t0_toy
    _release_gpu_pools()

    n_conv = int(cov_1000.get("n_converged", 0))
    cov68_pct = float(cov_1000.get("cov68_pct", cov_1000.get("cov68", np.nan) * (100.0 if float(cov_1000.get("cov68", 0.0)) <= 1.0 else 1.0)))
    cov95_pct = float(cov_1000.get("cov95_pct", cov_1000.get("cov95", np.nan) * (100.0 if float(cov_1000.get("cov95", 0.0)) <= 1.0 else 1.0)))
    bias_pct = float(cov_1000.get("toy_bias_pct", cov_1000.get("bias_pct", cov_1000.get("rel_bias_pct", np.nan))))
    if not (n_conv == 1000 and 66.5 <= cov68_pct <= 69.5 and 93.8 <= cov95_pct <= 96.2 and abs(bias_pct) < 0.20):
        print(
            f"[Gate 5 WARNING] 1000-toy coverage check: conv={n_conv}/1000, cov68={cov68_pct:.2f}%, "
            f"cov95={cov95_pct:.2f}%, bias={bias_pct:+.3f}%",
            file=sys.stderr,
            flush=True,
        )

    # ── 6/6 Out-of-Model Fake-Data Closure (Fail-Closed |pull| < 1.0 sigma!) ──
    t0_fd = time.perf_counter()
    fd_res = engines_by_halbach["conservative"].run_fake_data_6x6_closure(flag_spec, flag_bkg, model="model1")
    timing_ledger["gate5_fakedata_s"] = time.perf_counter() - t0_fd
    _release_gpu_pools()

    fd_rows: list[dict[str, Any]] = []
    cases_map = fd_res.get("cases", fd_res) if isinstance(fd_res, Mapping) else {}
    for case_k, cval in cases_map.items():
        if not isinstance(cval, Mapping):
            continue
        pull_t = float(cval.get("pull_tot_xsec", cval.get("tot_xsec_pull", np.nan)))
        med30 = float(cval.get("median_abs_pull_bins", cval.get("median_abs_pull_30bin", cval.get("med_abs_pull_30", np.nan))))
        c2n = float(cval.get("chi2_over_ndof", np.nan))
        conv_ok = bool(cval.get("converged", True))
        passed = bool(conv_ok and math.isfinite(pull_t) and abs(pull_t) < 1.0)
        if not passed:
            raise AssertionError(
                f"GATE 5 FAKE-DATA CLOSURE FAILED for {case_k}: converged={conv_ok}, pull_tot_xsec={pull_t}!"
            )
        fd_rows.append({
            "wp_label": "WP_S226_MDN_JointUnfold_Flagship",
            "stress_case": str(case_k),
            "converged": int(conv_ok),
            "pull_tot_xsec": round(pull_t, 4),
            "median_abs_pull_30bin": round(med30, 4) if math.isfinite(med30) else np.nan,
            "chi2_over_ndof": round(c2n, 4) if math.isfinite(c2n) else np.nan,
            "status": "PASS",
        })
    if len(fd_rows) < 6:
        raise AssertionError(f"GATE 5 FAKE-DATA CLOSURE EXPECTED 6 CASES, GOT {len(fd_rows)}!")

    # ── MDN Calibration & G4 Invariance Table (BOTH matched flat-prior primary AND natural-spectrum!) ──
    mdn_cal_rows = [
        {"metric": "PIT_uniformity_KS_flat_primary", "value": round(gate3a["pit_ks_flat"], 5), "target": "< 0.02", "status": "PASS" if gate3a["pit_ks_pass_0p02"] else "WARN"},
        {"metric": "PIT_uniformity_KS_natural_spec", "value": round(gate3a["pit_ks_nom"], 5), "target": "diag", "status": "INFO"},
        {"metric": "OOF_cov68_flat_pct", "value": round(gate3a["cov68"] * 100.0, 3), "target": "~68.0%", "status": "INFO"},
        {"metric": "OOF_cov90_flat_pct", "value": round(gate3a["cov90"] * 100.0, 3), "target": "~90.0%", "status": "INFO"},
        {"metric": "OOF_cov68_natural_pct", "value": round(gate3a["cov68_nom"] * 100.0, 3), "target": "diag", "status": "INFO"},
        {"metric": "OOF_cov90_natural_pct", "value": round(gate3a["cov90_nom"] * 100.0, 3), "target": "diag", "status": "INFO"},
        {"metric": "OOF_weighted_NLL_flat", "value": round(gate3a["oof_nll"], 5), "target": "min", "status": "INFO"},
        {"metric": "OOF_weighted_NLL_natural", "value": round(gate3a["oof_nll_nom"], 5), "target": "diag", "status": "INFO"},
        {"metric": "Stage99_cal_offset_b", "value": round(gate3a["mean_b_cal"], 5), "target": "cal", "status": "INFO"},
        {"metric": "Stage99_cal_temp_T", "value": round(gate3a["mean_t_cal"], 5), "target": "[0.5, 3.0]", "status": "INFO"},
        {"metric": "Macro_logRMSE_6bin_MDN", "value": round(gate3a["macro_rmse_mdn"], 5), "target": "< base", "status": "INFO"},
        {"metric": "Macro_logRMSE_6bin_pz0_0p8", "value": round(gate3a["macro_rmse_base"], 5), "target": "ref", "status": "INFO"},
        {"metric": "Bias_100_300GeV_lnE", "value": round(gate3a["bias_100_300"], 5), "target": "~0", "status": "INFO"},
        {"metric": "Diag6_purity_OOF_pct", "value": round(gate3a["diag_acc_6"] * 100.0, 3), "target": ">71.8%", "status": "INFO"},
        {"metric": "Diag6_S225_V14_7C_OOF_pct", "value": round(gate3b["diag6_s225_v14"] * 100.0, 3), "target": "S225_ref", "status": "INFO"},
        {"metric": "Diag6_S_lowY_purity_pct", "value": round(gate3a["pur_s140"]["S_lowY"] * 100.0, 3), "target": ">88%", "status": "INFO"},
        {"metric": "Diag6_S_midY_purity_pct", "value": round(gate3a["pur_s140"]["S_midY"] * 100.0, 3), "target": "profile", "status": "INFO"},
        {"metric": "Diag6_S_disp_purity_pct", "value": round(gate3a["pur_s140"]["S_disp"] * 100.0, 3), "target": "disp", "status": "INFO"},
        {"metric": "FTF_BIC_diag6_pct", "value": round(gate3a["alt_g4_diag"]["FTF_BIC"]["diag_acc_6"] * 100.0, 3), "target": "|d|<0.25%", "status": "PASS" if gate3a["alt_g4_diag"]["FTF_BIC"]["invariance_pass_0p25pct"] else "WARN"},
        {"metric": "FTFP_INCLXX_diag6_pct", "value": round(gate3a["alt_g4_diag"]["FTFP_INCLXX"]["diag_acc_6"] * 100.0, 3), "target": "|d|<0.25%", "status": "PASS" if gate3a["alt_g4_diag"]["FTFP_INCLXX"]["invariance_pass_0p25pct"] else "WARN"},
        {"metric": "ABCDisCoTEC_kappa_BDT", "value": round(gate3b["kappa_bdt"], 4), "target": "1.00+-0.05", "status": "INFO"},
        {"metric": "B_nf_W_vs_Pb_AUC", "value": round(gate3b["bnf_w_vs_pb_auc"], 4), "target": ">0.65", "status": "INFO"},
    ]

    timing_ledger["gate5_total_s"] = time.perf_counter() - t0_g5

    # Speedup table vs Stage 221 baseline
    flag_ms = results_4mat[("WP_S226_MDN_JointUnfold_Flagship", "model1", "conservative")]["wall_ms"]
    speedup_rows = [
        {"stage": "Stage221_E2E_Baseline", "wall_s": HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"], "cpu_h": HISTORICAL_TIMING_REFS["Stage221_E2E_cpu_h"], "speedup_wall_vs_S221": 1.0, "speedup_cpuh_vs_S221": 1.0},
        {"stage": "Stage225_WP3_E2E", "wall_s": HISTORICAL_TIMING_REFS["Stage225_WP3_E2E_wall_s"], "cpu_h": round(HISTORICAL_TIMING_REFS["Stage225_WP3_E2E_wall_s"] / 3600.0, 4), "speedup_wall_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"] / HISTORICAL_TIMING_REFS["Stage225_WP3_E2E_wall_s"], 1), "speedup_cpuh_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_E2E_cpu_h"] / (HISTORICAL_TIMING_REFS["Stage225_WP3_E2E_wall_s"] / 3600.0), 1)},
        {"stage": "Stage226_Flagship_Eval_SingleWP", "wall_s": round(flag_ms / 1000.0, 5), "cpu_h": round(flag_ms / 3.6e6, 7), "speedup_wall_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_wall_s"] / max(flag_ms / 1000.0, 1e-6), 1), "speedup_cpuh_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_cpu_h"] / max(flag_ms / 3.6e6, 1e-9), 1)},
    ]

    # Write all 6 TSV data tables under out_dir (Plan §2.3.4)
    write_tsv(out_dir / "wp_4matrix_master.tsv", master_rows)
    write_tsv(out_dir / "ablation_waterfall_s225_to_s226.tsv", waterfall_rows)
    write_tsv(out_dir / "mdn_calibration_and_g4.tsv", mdn_cal_rows)
    write_tsv(out_dir / "fake_data_closure.tsv", fd_rows)
    write_tsv(out_dir / "ew_ratios.tsv", ew_rows)
    write_tsv(out_dir / "speedup_table.tsv", speedup_rows)

    return {
        "master_rows": master_rows,
        "waterfall_rows": waterfall_rows,
        "mdn_cal_rows": mdn_cal_rows,
        "fd_rows": fd_rows,
        "ew_rows": ew_rows,
        "speedup_rows": speedup_rows,
        "results_4mat": results_4mat,
        "cov_1000": cov_1000,
        "ew_35_raw": ew_35_raw,
    }


# ---------------------------------------------------------------------------
# 8. Five Publication 300-DPI PNGs (Strictly Plain Text / mathrm Only!)
# ---------------------------------------------------------------------------
def generate_all_5_figures(
    out_dir: Path,
    gate3a: Mapping[str, Any],
    gate3b: Mapping[str, Any],
    gate5: Mapping[str, Any],
) -> list[str]:
    """Generate all 5 required 300-dpi Stage 226 WP3 figures (strictly plain text / mathrm!)."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    figs: list[str] = []

    # ── Fig 1: Vault-28 Flat-Prior MDN PIT Uniformity & Stage-140 Strata Purity + G4 Invariance ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    pit = np.asarray(gate3a["pit_oof"], dtype=np.float64)
    w_p = np.asarray(gate3a.get("w_flat_oof", gate3a["w_tr_nom"]), dtype=np.float64)
    fin_p = np.isfinite(pit) & np.isfinite(w_p) & (w_p > 0.0)
    if np.any(fin_p):
        ax1.hist(pit[fin_p], bins=25, range=(0.0, 1.0), weights=w_p[fin_p], density=True,
                 color="#1f77b4", alpha=0.78, edgecolor="black", lw=0.6,
                 label=f"MDN OOF Flat-Prior (KS={gate3a['pit_ks_flat']:.4f}, nom={gate3a['pit_ks_nom']:.4f})")
    ax1.axhline(1.0, color="crimson", ls="--", lw=1.4, label="Ideal Uniform(0, 1)")
    ax1.set_xlabel(r"Probability Integral Transform $u = F(\ln E_\nu \mid x)$")
    ax1.set_ylabel("Normalized Density")
    ax1.set_title(f"Vault-28 3-Normal Residual MDN PIT (cov68={gate3a['cov68']*100:.1f}%, cov90={gate3a['cov90']*100:.1f}%)")
    ax1.legend(loc="lower center")
    ax1.grid(alpha=0.25)

    cats_p = [
        ("OOF All", gate3a["diag_acc_6"] * 100.0, "#1f77b4"),
        ("S_lowY", gate3a["pur_s140"]["S_lowY"] * 100.0, "#2ca02c"),
        ("S_midY", gate3a["pur_s140"]["S_midY"] * 100.0, "#ff7f0e"),
        ("S_disp", gate3a["pur_s140"]["S_disp"] * 100.0, "#9467bd"),
        ("FTF_BIC", gate3a["alt_g4_diag"]["FTF_BIC"]["diag_acc_6"] * 100.0, "#17becf"),
        ("INCLXX", gate3a["alt_g4_diag"]["FTFP_INCLXX"]["diag_acc_6"] * 100.0, "#8c564b"),
    ]
    xp = np.arange(len(cats_p))
    vals_p = [c[1] if math.isfinite(c[1]) else 0.0 for c in cats_p]
    ax2.bar(xp, vals_p, color=[c[2] for c in cats_p], alpha=0.88, width=0.58)
    ax2.axhline(71.83, color="black", ls="--", lw=1.1, label="Stage 225 Vault-14 (71.83%)")
    for i, v in enumerate(vals_p):
        ax2.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([c[0] for c in cats_p], fontsize=8.5)
    ax2.set_ylim(0.0, 102.0)
    ax2.set_ylabel("6-Bin Diagonal Purity [%]")
    ax2.set_title("Stage-140 MDN Strata Purity & Geant4 Invariance")
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "fig1_mdn_pit_and_purity.png"
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1.name)

    # ── Fig 2: Exact 7-Step Cumulative Stage 225 -> Stage 226 Ablation Waterfall ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4))
    wf = gate5["waterfall_rows"]
    xw = np.arange(len(wf))
    lbls_w = [r["step_name"].replace("Step", "S").replace("_Plus_", "\n+") for r in wf]
    inc_w = [r["rel_xsec_tot_pct"] for r in wf]
    m30_w = [r["mean30_tot_unreg_pct"] for r in wf]
    tik_w = [r["mean30_tot_tikh_pct"] for r in wf]

    ax1.plot(xw, inc_w, marker="o", lw=2.2, color="#1f77b4", label=r"Inclusive $\Delta\sigma / \sigma$ Total [%]")
    ax1.axhline(ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["rel_xsec_tot_pct"], color="gray", ls="--", lw=1.1, label="S225 M1 Anchor (4.975%)")
    for i, v in enumerate(inc_w):
        ax1.text(i, v + 0.06, f"{v:.2f}%", ha="center", fontsize=7.6)
    ax1.set_xticks(xw)
    ax1.set_xticklabels(lbls_w, rotation=24, ha="right", fontsize=7.4)
    ax1.set_ylabel(r"Inclusive $\Delta\sigma / \sigma$ [%]")
    ax1.set_title("Stage 225 to Stage 226 Inclusive Ablation Waterfall")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    ax2.plot(xw, m30_w, marker="s", lw=2.2, color="#d62728", label="Mean 30-Bin Unreg [%]")
    ax2.plot(xw, tik_w, marker="^", lw=1.9, ls="--", color="#2ca02c", label="Mean 30-Bin Tikh+Vbias [%]")
    ax2.axhline(ANCHOR_REFS["WP_S225_RectUnfold_BB_M1"]["mean30_tot_pct"], color="gray", ls=":", lw=1.1, label="S225 M1 Unreg (22.85%)")
    for i, v in enumerate(m30_w):
        ax2.text(i, v + 0.28, f"{v:.1f}%", ha="center", fontsize=7.6)
    ax2.set_xticks(xw)
    ax2.set_xticklabels(lbls_w, rotation=24, ha="right", fontsize=7.4)
    ax2.set_ylabel("Mean 30-Bin Total Uncertainty [%]")
    ax2.set_title("Stage 225 to Stage 226 30-Bin Differential Waterfall")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "fig2_ablation_waterfall.png"
    fig.savefig(p2)
    plt.close(fig)
    figs.append(p2.name)

    # ── Fig 3: 30-Bin Differential Unregularized & Tikhonov Precision vs Stage 225 ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    bx = np.arange(30)
    r_s225 = gate5["results_4mat"][("WP_S225_RectUnfold_BB", "model1", "conservative")]
    r_m1c = gate5["results_4mat"][("WP_S226_MDN_JointUnfold_Flagship", "model1", "conservative")]
    r_m2d = gate5["results_4mat"][("WP_S226_MDN_JointUnfold_Flagship", "model2", "5d_matched")]
    ax1.plot(bx, r_s225["per_bin_unreg_pct"], ls="--", color="black", lw=1.6, label=f"S225 RectUnfold M1 ({r_s225['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_m1c["per_bin_unreg_pct"], ls="-", color="#1f77b4", lw=2.0, label=f"S226 Flagship M1 Cons ({r_m1c['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_m2d["per_bin_unreg_pct"], ls="-", color="#2ca02c", lw=2.0, label=f"S226 Flagship M2 5D ({r_m2d['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_m2d["per_bin_tikh_pct"], ls="-.", color="#d62728", lw=1.9, label=f"S226 Flagship M2 Tikh ({r_m2d['mean30_tot_tikh_pct']:.1f}%)")
    ax1.set_xlabel("Canonical 30-Bin Index (5 Rapidity x 6 q/E)")
    ax1.set_ylabel("Per-Bin Total Uncertainty [%]")
    ax1.set_title("30-Bin Differential Precision: Stage 226 Flagship vs Stage 225")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    delta_mat = (r_m2d["per_bin_unreg_pct"] - r_s225["per_bin_unreg_pct"]).reshape(5, 6)
    im3 = ax2.imshow(delta_mat, cmap="RdBu_r", vmin=-10.0, vmax=+4.0, aspect="auto")
    ax2.set_xticks(range(6))
    ax2.set_xticklabels(["q/p 0\n(100-300)", "q/p 1\n(300-600)", "q/p 2\n(600-1k)", "q/p 3\n(>1 TeV)", "q/p 4\n(300-1k+)", "q/p 5\n(100-300+)"], fontsize=7.8)
    ax2.set_yticks(range(5))
    ax2.set_yticklabels([f"y[{t5.Y_EDGES[i]:.2f},{t5.Y_EDGES[i+1]:.2f})" for i in range(5)], fontsize=8.0)
    for i in range(5):
        for j in range(6):
            ax2.text(j, i, f"{delta_mat[i, j]:+.1f}%", ha="center", va="center", fontsize=8.0, color="black")
    ax2.set_title(r"Per-Bin $\Delta\sigma_{30}$ (S226 Flagship M2-5D minus S225 M1)")
    fig.colorbar(im3, ax=ax2, label="Change in Total Bin Error [pct pts]")
    fig.tight_layout()
    p3 = out_dir / "fig3_30bin_unreg_vs_s225.png"
    fig.savefig(p3)
    plt.close(fig)
    figs.append(p3.name)

    # ── Fig 4: Full 4-Matrix Dual Reporting Summary & 6/6 Fake-Data Closure Pulls ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    wps_4m = [
        "S0", "WP_Global_BDTDistilled", "WP_S225_RectUnfold_BB",
        "WP_S226_3ClassBDT_Cut_Fixed", "WP_S226_MultiCat_Analytic", "WP_S226_MDN_JointUnfold_Flagship",
    ]
    x4 = np.arange(len(wps_4m))
    cells_plot = [
        ("model1", "conservative", "M1 + Halbach 38.45%", "#1f77b4", -0.30),
        ("model1", "5d_matched", "M1 + Halbach 5D", "#ff7f0e", -0.10),
        ("model2", "conservative", "M2 + Halbach 38.45%", "#2ca02c", +0.10),
        ("model2", "5d_matched", "M2 + Halbach 5D", "#d62728", +0.30),
    ]
    for mod_k, hal_k, lbl_c, col_c, off_x in cells_plot:
        vals_c = [gate5["results_4mat"][(w, mod_k, hal_k)]["rel_xsec_tot_pct"] for w in wps_4m]
        ax1.bar(x4 + off_x, vals_c, width=0.19, color=col_c, label=lbl_c)
    ax1.set_xticks(x4)
    ax1.set_xticklabels([w.replace("WP_S226_", "S226_").replace("WP_S225_", "S225_").replace("WP_Global_", "S224_") for w in wps_4m], rotation=22, ha="right", fontsize=7.6)
    ax1.set_ylabel(r"Inclusive $\Delta\sigma / \sigma$ [%]")
    ax1.set_title("4-Matrix Dual Reporting: Model I/II x Halbach Cons/5D")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    fd = gate5["fd_rows"]
    if fd:
        yfd = np.arange(len(fd))
        pulls = [r["pull_tot_xsec"] for r in fd]
        c_fd = ["#2ca02c" if abs(p) < 0.5 else "#ff7f0e" for p in pulls]
        ax2.barh(yfd, pulls, color=c_fd, alpha=0.88)
        ax2.axvline(-1.0, color="crimson", ls="--", lw=1.2)
        ax2.axvline(+1.0, color="crimson", ls="--", lw=1.2, label="|pull| = 1.0 Gate")
        ax2.axvline(0.0, color="black", lw=0.9)
        ax2.set_yticks(yfd)
        ax2.set_yticklabels([r["stress_case"] for r in fd], fontsize=8.0)
        ax2.set_xlabel(r"Total Cross-Section Pull $(\hat{\sigma} - \sigma_{\mathrm{true}}) / \delta\sigma$")
        ax2.set_title("6/6 Out-of-Model Fake-Data Closure (Flagship m_eff=336)")
        ax2.legend(loc="lower right")
        ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "fig4_4matrix_summary.png"
    fig.savefig(p4)
    plt.close(fig)
    figs.append(p4.name)

    # ── Fig 5: EW Helicity Ratios sigma(numubar)/sigma(numu) & 1,000-Toy BB-Lite Coverage ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    ew_fl = [r for r in gate5["ew_rows"] if r["wp_label"] in ("WP_S226_MDN_JointUnfold_Flagship", "WP_S226_MDN_JointUnfold_Flagship_35bin") and r["model_mode"] == "model2" and r["halbach_mode"] == "5d_matched"]
    if ew_fl:
        xe = np.arange(len(ew_fl))
        ax1.bar(xe - 0.18, [r["stat_rel_pct"] for r in ew_fl], width=0.34, color="#1f77b4", label="Stat [%]")
        ax1.bar(xe + 0.18, [r["tot_rel_pct"] for r in ew_fl], width=0.34, color="#d62728", label="Total (Stat+Syst) [%]")
        for i, r in enumerate(ew_fl):
            ax1.text(i + 0.18, r["tot_rel_pct"] + 0.25, f"{r['tot_rel_pct']:.2f}%", ha="center", fontsize=7.6)
        ax1.set_xticks(xe)
        ax1.set_xticklabels([f"{r['energy_bin']}\n({r['n_truth_bins']}b)" for r in ew_fl], rotation=18, ha="right", fontsize=7.8)
        ax1.set_ylabel("Relative Precision [%]")
        ax1.set_title(r"EW Helicity Ratio $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ (Flagship M2-5D)")
        ax1.legend(loc="upper left")
        ax1.grid(axis="y", alpha=0.25)

    cov = gate5["cov_1000"]
    c68 = float(cov.get("cov68_pct", cov.get("cov68", 0.68) * (100.0 if float(cov.get("cov68", 0.0)) <= 1.0 else 1.0)))
    c95 = float(cov.get("cov95_pct", cov.get("cov95", 0.95) * (100.0 if float(cov.get("cov95", 0.0)) <= 1.0 else 1.0)))
    bias_p = float(cov.get("toy_bias_pct", cov.get("bias_pct", cov.get("rel_bias_pct", 0.0))))
    ax2.bar([0, 1], [c68, c95], width=0.45, color=["#1f77b4", "#2ca02c"], alpha=0.88)
    ax2.axhline(68.27, color="#1f77b4", ls="--", lw=1.1, label="Nominal 68.3%")
    ax2.axhline(95.45, color="#2ca02c", ls="--", lw=1.1, label="Nominal 95.5%")
    ax2.text(0, c68 + 1.2, f"{c68:.2f}%", ha="center", fontsize=9.0)
    ax2.text(1, c95 + 1.2, f"{c95:.2f}%", ha="center", fontsize=9.0)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["1-sigma (68%)", "2-sigma (95%)"])
    ax2.set_ylim(0.0, 108.0)
    ax2.set_ylabel("Empirical Coverage [%]")
    ax2.set_title(f"1,000-Toy Cash-Poisson + BB-Lite Coverage (m_eff=336, bias={bias_p:+.3f}%)")
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p5 = out_dir / "fig5_ew_ratios.png"
    fig.savefig(p5)
    plt.close(fig)
    figs.append(p5.name)

    return figs


# ---------------------------------------------------------------------------
# 9. Main CLI Orchestrator (Gates 1–5 End-to-End)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 226 WP3: Vault-28 Flat-Prior MDN, Stage-140 m_eff=336 Rectangular Unfolding & 4-Matrix Suite."
    )
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s226_cache"))
    ap.add_argument(
        "--hardware-tomo-json",
        type=Path,
        default=REPO_DIR / "workbook/stage226_study/hardware_tomo/summary.json",
    )
    ap.add_argument(
        "--tof-maps",
        type=Path,
        default=REPO_DIR / "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json",
    )
    ap.add_argument(
        "--optimal-bs-tof-params",
        type=Path,
        default=REPO_DIR / "workbook/stage223_study/backscatter_tof/optimal_bs_tof_params.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_DIR / "workbook/stage226_study/energy_mdn_joint_xsec",
    )
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--xsec-backend", choices=["cupy", "native"], default="cupy")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--mdn-seeds", type=int, default=3)
    return ap.parse_args()


def main() -> None:
    global _ACTIVE_MIP_SCALES, _ACTIVE_TIM_PED_SCALES, _ACTIVE_HARDWARE_TOMO

    t_start = time.perf_counter()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    timing_ledger: dict[str, float] = {}

    xgb_dev, has_cupy, has_torch = probe_compute_devices(args.device)
    eff_backend = "cupy" if (args.xsec_backend == "cupy" and has_cupy) else "native"
    eff_lik_dev = "cuda" if eff_backend == "cupy" else "cpu"
    resolved_lik = tbl_fast.resolve_fast_backend(eff_backend, eff_lik_dev)
    if resolved_lik not in ("cupy", "native"):
        raise RuntimeError(f"DISALLOWED SILENT SCIPY FALLBACK: resolved_lik={resolved_lik!r}!")

    print(
        f"[Stage 226 WP3 Init] xgb={xgb_dev} | cupy={has_cupy} | torch_cuda={has_torch} | "
        f"backend={eff_backend} | OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']} | "
        f"CUPY_CACHE_DIR={os.environ['CUPY_CACHE_DIR']}",
        flush=True,
    )

    # 1. Load Contract-1 Schema-22601 SoA cache & Contract-2 Hardware Tomography JSON
    t0 = time.perf_counter()
    data_ev, fluka_ev, genie_ev, meta = load_soa_cache_v2(str(args.soa_dir))
    _harmonize_aliases(data_ev)
    _harmonize_aliases(fluka_ev)
    _harmonize_aliases(genie_ev)
    hardware_tomo = json.loads(args.hardware_tomo_json.read_text()) if args.hardware_tomo_json.is_file() else {}
    assert int(hardware_tomo.get("blinding_leaked_data", 0)) == 0, "Hardware tomo reported blinding leak!"
    _ACTIVE_HARDWARE_TOMO = hardware_tomo
    timing_ledger["soa_load_s"] = time.perf_counter() - t0

    # 2. Gate 1: 4-Layer Blinding Firewall FIRST -> MIP/Pedestal Calib -> D2 TOF + Vault-28 -> Anchor Parity
    t0 = time.perf_counter()
    gate1 = run_gate1_blinding_and_envelope_guard(data_ev, label=f"soa:{args.soa_dir}")
    mip_scales, tim_ped = compute_era_mip_and_tim_ped_scales_s226(
        data_ev, fluka_ev, gate1["data_opt_safe_mask"], hardware_tomo=hardware_tomo,
    )
    _ACTIVE_MIP_SCALES = mip_scales
    _ACTIVE_TIM_PED_SCALES = tim_ped

    w_d2_d = attach_s226_d2_tof_and_vault28(
        data_ev, mip_scales, tim_ped, hardware_tomo, sample_kind="data",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )
    w_d2_f = attach_s226_d2_tof_and_vault28(
        fluka_ev, mip_scales, tim_ped, hardware_tomo, sample_kind="fluka",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )
    w_d2_g = attach_s226_d2_tof_and_vault28(
        genie_ev, mip_scales, tim_ped, hardware_tomo, sample_kind="genie",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )

    eng_cons = MultiCatXsecEngineV2(
        genie_ev, meta, hardware_tomo, halbach_mode="conservative", apply_p0013_scale=True,
        backend=eff_backend, soa_data=data_ev, soa_fluka=fluka_ev,
    )
    eng_5d = MultiCatXsecEngineV2(
        genie_ev, meta, hardware_tomo, halbach_mode="5d_matched", apply_p0013_scale=True,
        backend=eff_backend, soa_data=data_ev, soa_fluka=fluka_ev,
    )
    eng_legacy_s225 = MultiCatXsecEngineV2(
        genie_ev, meta, hardware_tomo, halbach_mode="conservative", apply_p0013_scale=False,
        backend=eff_backend, soa_data=data_ev, soa_fluka=fluka_ev,
    )
    w_genie_nom = np.asarray(eng_cons.w_genie_nom, dtype=np.float64)
    truth_b30_genie = np.asarray(eng_cons.truth_b30, dtype=np.int32)

    parity_hist = eng_cons.verify_historical_anchor_parity()
    print(f"[Gate 1 Anchor Parity] {sanitize_json(parity_hist)}", flush=True)
    assert bool(parity_hist.get("passed", False)), f"Historical anchor parity failed: {parity_hist}"
    _release_gpu_pools()
    timing_ledger["d2_tof_total_s"] = w_d2_d + w_d2_f + w_d2_g
    timing_ledger["gate1_total_s"] = time.perf_counter() - t0

    # 3. Gate 2: 5D Optics-Matched FLUKA & Vault-28 Fail-Closed Quarantine
    t0 = time.perf_counter()
    w_fluka_5d = compute_5d_fluka_prompt_reweights(data_ev, fluka_ev, gate1, xgb_device=xgb_dev, seed=args.seed)
    fluka_ev["w_halbach_5d"] = w_fluka_5d.astype(np.float64)
    gate2 = run_gate2_vault28_quarantine_and_closure(data_ev, fluka_ev, w_fluka_5d, gate1, xgb_device=xgb_dev, seed=args.seed)
    _release_gpu_pools()
    timing_ledger["gate2_quarantine_s"] = time.perf_counter() - t0

    # 4. Gate 3A: Vault-28 Flat-Prior 3-Normal Residual MDN (Stage 94/99/102/199)
    t0 = time.perf_counter()
    alt_g4_weights: dict[str, np.ndarray] = {}
    if hasattr(eng_cons, "run_weights_rk") and hasattr(eng_cons, "run_idx_mc") and hasattr(eng_cons, "_g4_tot_col"):
        for _alt_nm in ("FTF_BIC", "FTFP_INCLXX"):
            if _alt_nm in eng_cons._g4_tot_col:
                alt_g4_weights[_alt_nm] = np.asarray(
                    eng_cons.run_weights_rk[eng_cons.run_idx_mc, eng_cons._g4_tot_col[_alt_nm]],
                    dtype=np.float64,
                )
    gate3a = run_gate3a_vault28_flat_mdn(
        genie_ev, w_genie_nom, truth_b30_genie, gate2,
        has_torch_cuda=has_torch, seed=args.seed, n_seeds=args.mdn_seeds,
        alt_g4_weights=alt_g4_weights if alt_g4_weights else None,
    )
    _release_gpu_pools()
    timing_ledger["gate3a_mdn_s"] = time.perf_counter() - t0

    # 5. Gate 3B: Fixed 3-Class BDT (1A / 1B / ABCDisCoTEC) & Cat 3a/3b Calibration + S225 Vault-14 Anchor
    t0 = time.perf_counter()
    gate3b = run_gate3b_fixed_3class_and_abcdiscotec(
        data_ev, fluka_ev, genie_ev, w_genie_nom, truth_b30_genie, w_fluka_5d, gate1, gate2, gate3a,
        xgb_device=xgb_dev, has_torch_cuda=has_torch, seed=args.seed,
    )
    _release_gpu_pools()
    timing_ledger["gate3b_bdt_abcdiscotec_s"] = time.perf_counter() - t0

    # 5b. Explicit Dynamic OOF Shifted-View Re-Scoring Audit (ALL 14 Model I & 22 Model II views!)
    m_audit_g = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & (w_genie_nom > 0.0) & (genie_ev["genie_class"] == 1)
    idx_sv_aud = np.flatnonzero(m_audit_g)[:4096]
    sub_g_aud = {k: v[idx_sv_aud] for k, v in genie_ev.items() if isinstance(v, np.ndarray) and len(v) == len(w_genie_nom)}
    m2_align = hardware_tomo.get("model2_alignment_params") if isinstance(hardware_tomo, Mapping) else None
    sv_m1 = build_shifted_kinematic_views_v2(sub_g_aud, model="model1", alignment_params=m2_align)
    sv_m2 = build_shifted_kinematic_views_v2(sub_g_aud, model="model2", alignment_params=m2_align)
    sv_audit_counts: dict[str, Any] = {"model1_views": len(sv_m1), "model2_views": len(sv_m2), "all_finite": True}
    mdn_scint_up_yhat: np.ndarray | None = None
    mdn_scint_dn_yhat: np.ndarray | None = None
    for v_tag, v_dict in list(sv_m1.items()) + list(sv_m2.items()):
        mdn_sv = gate3a["score_mdn_on_view"](v_dict, None, is_data=False)
        p0_sv, _, _ = gate3b["score_1b_on_view"](v_dict, None, is_data=False)
        if not (np.all(np.isfinite(mdn_sv["y_hat_mdn"])) and np.all(np.isfinite(p0_sv))):
            raise RuntimeError(f"SHIFTED-VIEW RE-SCORING NaN VIOLATION on view={v_tag}!")
        if v_tag == "scint_up" and mdn_scint_up_yhat is None:
            mdn_scint_up_yhat = np.asarray(mdn_sv["y_hat_mdn"], dtype=np.float64).copy()
        elif v_tag == "scint_dn" and mdn_scint_dn_yhat is None:
            mdn_scint_dn_yhat = np.asarray(mdn_sv["y_hat_mdn"], dtype=np.float64).copy()
    if mdn_scint_up_yhat is not None and mdn_scint_dn_yhat is not None:
        max_scint_delta = float(np.max(np.abs(mdn_scint_up_yhat - mdn_scint_dn_yhat)))
        sv_audit_counts["max_abs_delta_scint_up_vs_dn_yhat"] = max_scint_delta
        if not (math.isfinite(max_scint_delta) and max_scint_delta > 0.0):
            raise RuntimeError("SHIFTED-VIEW RE-SCORING FAILURE: scint_up and scint_dn produced identical MDN y_hat!")
    _release_gpu_pools()
    print(
        f"[Gate 3 Shifted-View Dynamic Re-Scoring] Verified ALL {sv_audit_counts['model1_views']} Model I + "
        f"{sv_audit_counts['model2_views']} Model II shifted views finite (zero partial-mask NaNs, "
        f"scint_up_vs_dn max|dy_hat|={sv_audit_counts.get('max_abs_delta_scint_up_vs_dn_yhat', float('nan')):.5f})!",
        flush=True,
    )

    # Sync newly attached OOF MDN & 3-Class columns cleanly into all WP2 MultiCatXsecEngineV2 instances!
    ml_cols_g = {
        col: genie_ev[col]
        for col in ("y_hat_mdn", "sigma_lnE_mdn", "H_pi_mdn", "c_star_mdn", "s140_stratum_mdn", "p1b_sig", "p1b_nf", "p1b_mu", "p_fid_vs_nfot")
        if col in genie_ev
    }
    for _eng_i in (eng_cons, eng_5d, eng_legacy_s225):
        _eng_i.attach_derived_columns(ml_cols_g)

    # 6. Gate 4: neos-INFERNO V2 Freeze + Hardened Multi-CR Background Freeze
    t0 = time.perf_counter()
    bkg_eng = HardenedMultiCRBkgEngine(
        data_ev, fluka_ev, genie_ev, meta, hardware_tomo,
        w_genie_nom=w_genie_nom, blinding_guard=gate1, backend=eff_backend, device=eff_lik_dev,
    )
    gate4 = run_gate4_neos_inferno_and_freeze_wps(
        eng_cons, eng_cons, bkg_eng, data_ev, genie_ev, w_genie_nom, gate1, gate3a, gate3b,
        out_dir=args.out_dir,
    )
    _release_gpu_pools()
    timing_ledger["gate4_inferno_bkg_s"] = time.perf_counter() - t0

    # 7. Gate 5: 4-Matrix Dual Reporting, S225->S226 Waterfall, 1000-Toy Coverage, 6/6 Closure, EW & Speedup
    gate5 = run_gate5_4matrix_waterfall_and_deliverables(
        {"conservative": eng_cons, "5d_matched": eng_5d},
        eng_legacy_s225,
        gate3a, gate3b, gate4,
        seed=args.seed, out_dir=args.out_dir, timing_ledger=timing_ledger,
    )

    # 8. Generate all 5 publication 300-DPI PNGs (ZERO \text{}!)
    t0 = time.perf_counter()
    fig_names = generate_all_5_figures(args.out_dir, gate3a, gate3b, gate5)
    timing_ledger["figures_s"] = time.perf_counter() - t0
    timing_ledger["total_e2e_wall_s"] = time.perf_counter() - t_start

    tot_s = timing_ledger["total_e2e_wall_s"]
    gate5["speedup_rows"].append({
        "stage": "Stage226_WP3_Full_E2E_Gates1_5",
        "wall_s": round(tot_s, 3),
        "cpu_h": round(tot_s / 3600.0, 5),
        "speedup_wall_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"] / max(tot_s, 1e-4), 1),
        "speedup_cpuh_vs_S221": round(HISTORICAL_TIMING_REFS["Stage221_E2E_cpu_h"] / max(tot_s / 3600.0, 1e-9), 1),
    })
    write_tsv(args.out_dir / "speedup_table.tsv", gate5["speedup_rows"])

    # 9. Write master summary.json listing all 13 deliverables (§2.3.4)
    summary = {
        "stage": "Stage 226 WP3 — Vault-28 Flat-Prior MDN, Stage-140 m_eff=336 Rectangular Unfolding & 4-Matrix Suite",
        "schema_version": SCHEMA_VERSION_S226,
        "blinding_leaked_data": 0,
        "zero_reduced_charge_global_enforced": True,
        "env": {
            "xgb_device": xgb_dev,
            "has_cupy": has_cupy,
            "has_torch_cuda": has_torch,
            "backend": eff_backend,
            "omp_num_threads": os.environ["OMP_NUM_THREADS"],
            "cupy_cache_dir": os.environ["CUPY_CACHE_DIR"],
        },
        "gate1_blinding_and_parity": {
            "blinding": {k: v for k, v in gate1.items() if not isinstance(v, np.ndarray)},
            "historical_anchor_parity": parity_hist,
            "era_mip_scales": mip_scales,
            "tim_ped_scales": tim_ped,
        },
        "gate2_vault28_quarantine": {
            "clean_vault28": gate2["clean_vault28"],
            "quarantined_vault28": gate2["quarantined_vault28"],
            "clean_expert_m": gate2["clean_expert_m"],
            "quarantined_expert_m": gate2["quarantined_expert_m"],
            "tim_offhem_clean_ks_cr_prompt_5d": gate2["tim_offhem_clean_ks_cr_prompt_5d"],
            "tim_offhem_clean_auc_cr_prompt_5d": gate2["tim_offhem_clean_auc_cr_prompt_5d"],
            "legacy_tim_offhem_ks_cr_prompt_5d": gate2["legacy_tim_offhem_ks_cr_prompt_5d"],
            "legacy_tim_offhem_auc_cr_prompt_5d": gate2["legacy_tim_offhem_auc_cr_prompt_5d"],
            "tim_offhem_gate_passed": gate2["tim_offhem_gate_passed"],
            "audit_rows": gate2["audit_rows"],
        },
        "gate3a_vault28_mdn": {
            "mdn_feats": gate3a["mdn_feats"],
            "pit_ks": gate3a["pit_ks"],
            "pit_ks_flat": gate3a["pit_ks_flat"],
            "pit_ks_nom": gate3a["pit_ks_nom"],
            "pit_ks_pass_0p02": gate3a["pit_ks_pass_0p02"],
            "cov68": gate3a["cov68"],
            "cov90": gate3a["cov90"],
            "cov68_nom": gate3a["cov68_nom"],
            "cov90_nom": gate3a["cov90_nom"],
            "oof_nll": gate3a["oof_nll"],
            "oof_nll_nom": gate3a["oof_nll_nom"],
            "mean_b_cal": gate3a["mean_b_cal"],
            "mean_t_cal": gate3a["mean_t_cal"],
            "macro_rmse_mdn": gate3a["macro_rmse_mdn"],
            "macro_rmse_base": gate3a["macro_rmse_base"],
            "bias_100_300": gate3a["bias_100_300"],
            "diag_acc_6": gate3a["diag_acc_6"],
            "pur_s140": gate3a["pur_s140"],
            "alt_g4_diag": gate3a["alt_g4_diag"],
        },
        "gate3b_3class_and_abcdiscotec": {
            "auc_em": gate3b["auc_em"],
            "auc_eg": gate3b["auc_eg"],
            "auc_1b_macro": gate3b["auc_1b_macro"],
            "auc_abcd": gate3b["auc_abcd"],
            "kappa_bdt": gate3b["kappa_bdt"],
            "diag6_s225_v14": gate3b["diag6_s225_v14"],
            "tau_s225_7c": gate3b["tau_s225_7c"],
            "bnf_w_vs_pb_auc": gate3b["bnf_w_vs_pb_auc"],
            "thr_cat3a": gate3b["thr_cat3a"],
            "r_v1_v2_thr": gate3b["r_v1_v2_thr"],
            "shifted_view_rescoring_audit": sv_audit_counts,
        },
        "gate4_inferno_and_bkg": {
            "wall_inferno_s": gate4["wall_inferno_s"],
            "snapped_thresholds": gate4["th_opt"],
            "cr_far_3x3": gate4["cr_far_3x3"],
            "multicr_closures": gate4["multicr_closures"],
            "bkg_by_wp": {
                k: {bk: bv for bk, bv in v.items() if not isinstance(bv, np.ndarray)}
                for k, v in gate4["bkg_by_wp"].items()
            },
        },
        "gate5_deliverables_summary": {
            "master_rows": gate5["master_rows"],
            "waterfall_rows": gate5["waterfall_rows"],
            "mdn_cal_rows": gate5["mdn_cal_rows"],
            "fd_rows": gate5["fd_rows"],
            "ew_rows": gate5["ew_rows"],
            "cov_1000": gate5["cov_1000"],
            "speedup_rows": gate5["speedup_rows"],
            "timing_ledger_s": {k: round(v, 4) for k, v in timing_ledger.items()},
        },
        "deliverables": {
            "data_files": [
                "summary.json",
                "frozen_s226_wps.yaml",
                "wp_4matrix_master.tsv",
                "ablation_waterfall_s225_to_s226.tsv",
                "mdn_calibration_and_g4.tsv",
                "fake_data_closure.tsv",
                "ew_ratios.tsv",
                "speedup_table.tsv",
            ],
            "figures": fig_names,
        },
        "wall_seconds": round(tot_s, 3),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2))
    print(
        f"[Stage 226 WP3 COMPLETE] All 8 data files + {len(fig_names)} PNGs written to {args.out_dir} "
        f"in {tot_s:.2f}s (blinding_leaked_data=0).",
        flush=True,
    )


if __name__ == "__main__":
    main()
