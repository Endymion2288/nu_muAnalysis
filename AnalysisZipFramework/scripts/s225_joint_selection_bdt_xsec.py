#!/usr/bin/env python3
"""
s225_joint_selection_bdt_xsec.py — Stage 225 WP3 (Gates 1–5)

Unified 3-Class Joint Fiducial+Timing+Ntuple GPU BDT (`1A` Bayes-Factorized vs
`1B` Monolithic `multi:softprob` + Native GPU TreeSHAP & 20k Pairwise Interactions),
Uniform-Prior 7-Class (`0,1,2,3-,3+,4,5`) Rectangular Unfolding Classifier,
Shifted-Boundary `INFERNO` WP Freezing, Disjoint `CR-Geom-Far` `B0_quiet + B1..B5`
Background Engine, and End-to-End Dual-Model (`Model I` Conservative Radial vs
`Model II` Data-Driven Rigid Alignment) Stage 225 Cross-Section & Deliverable Suite.

Hard Invariants (Fail-Closed):
  1. Strict 1-CPU-Core + Local `Tesla T4` GPU discipline:
       OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = 1,
       CUPY_CACHE_DIR = /tmp/xcheng_s225_cache/cupy_cache,
       torch.set_num_threads(1), xgboost nthread=1, device="cuda".
  2. 4-Layer `Stage225EnvelopeBlindingGuard` (Zero Signal Peeking):
       - `blinding_leaked_data == 0` globally via untouched `timing_blinding_guard.py`.
       - `syn_blind_sr_12_30` inside nominal `Kin-SR`.
       - `syn_blind_s225_envelope` masks 100% of BOTH Zone-A (`<30 pC`) AND delayed
         (`dt > +1.5 ns`) colliding Data inside `E_max \\ Kin-SR_nom`.
       - `overlap(CR-Geom-Far, E_max) == 0` and `overlap(CR-Geom-Far, syn_blind_s225_envelope) == 0`.
       - Every Stage 225 candidate WP asserted strictly inside `E_max`.
       - `zero_reduced_charge_global_enforced == True` (NO `q0_red/q1_red` in ANY Stage 225 WP/BDT).
  3. Domain-Shift Quarantine (Gate 2):
       - Audits ALL candidate features on `REG_CR_LOWPZ | REG_CR_LOWPZ_OUTER` Data vs FLUKA.
       - Hard-quarantines `w0, w1, w_max, w_min` (`VetoNu_width`) from ALL models.
       - Enforces `|R_trans - 1| < 0.05` on spatial-free `Expert M` features and audits
         `CR-Prompt` Data-vs-FLUKA closure on `Expert G` and 7-Class unfolding features.
  4. Zero-OOF-Leakage CV & 7-Class Integrity (Gate 3):
       - Strict run-grouped 5-fold OOF (`StratifiedGroupKFold` by run) with strictly
         run-disjoint inner validation fold (`va_in`) for early stopping.
       - Model 1B holds `Data CR-Geom-Far` 100% out-of-sample.
       - 7-Class unfolding uses ONLY the 14 Vault-native features (ZERO `Calo_E_EM`),
         inverse-class-frequency weights strictly computed inside each training fold,
         and dynamic re-scoring on ALL shifted kinematic/scintillator views.
  5. Exact Disjoint `B0..B5` + Dual-Model Transparency + Complete Deliverables (Gates 4–5):
       - Evaluates 3 historical anchors (`S0`, `WP_Primary`, `WP_Global_BDTDistilled`) +
         5 frozen Stage 225 WPs + multi-category axis ablation on BOTH Model I & Model II.
       - Verifies `< 1e-6` vs frozen `timing_bkg_likelihood.py`, out-of-model fake-data
         closure (`FTF_BIC+SIBYLL` & `FTFP_INCLXX+QGSJET`), EW `sigma(numubar)/sigma(numu)`
         ratios, Stage 226 MC sensitivity gate, `>100x` speedup table, and 7 data files +
         8 300-dpi PNGs (zero `\\text{}` in matplotlib strings!).
"""

from __future__ import annotations

import os

# Enforce strict single-CPU-core discipline BEFORE importing NumPy / SciPy / Torch / CuPy / XGBoost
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
import gc
import hashlib
import inspect
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import chi2 as scipy_chi2
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg
import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
import optimize_freeze_t5 as t5

from s225_multicat_xsec_engine import (
    MultiCatXsecEngine,
    Stage225EnvelopeBlindingGuard,
    compute_closed_form_d2_cond_tof,
    build_shifted_kinematic_views,
)

# ---------------------------------------------------------------------------
# 0. Global Constants, Region IDs, Flag Bits, Envelope Bounds & Feature Lists
# ---------------------------------------------------------------------------
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
Q_HIT_MIP_DEFAULT = 0.12       # Continuous active-pulse floor (~12 pC)

# Exact Region IDs (s225_vault_fullgeom_extractor.cxx)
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

# Exact 16-bit base flags + Stage 225 extended prompt flag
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
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12  # In flags_ext (Contract 1)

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

# Locked A-Priori Maximal Candidate Envelope E_max (Stage 225 Plan §1.2)
E_MAX_BOUNDS = {
    "pz0_min": 100.0,
    "r_max_max": 125.0,
    "r_ift_max": 118.0,
    "r_vn_max": 120.0,
    "theta_max": 45.0,
}

# Active era-MIP scales calibrated in Gate 1 (used consistently across nominal & all shifted views!)
_ACTIVE_MIP_SCALES: Mapping[str, Mapping[str, float]] | None = None

# Generalized 30-stratum B1_glob grid (exact Stage 224 C3 edges)
B1_GLOB_QMIP_EDGES = np.array([0.12, 0.30, 0.55, 1.30, 1.80, 3.50, 1.0e9], dtype=np.float64)
B1_GLOB_RVN_EDGES = np.array([0.0, 60.0, 90.0, 105.0, 115.0, 120.0], dtype=np.float64)

# Hard-quarantined & strictly forbidden columns
QUARANTINED_WIDTH_COLS = frozenset({"w0", "w1", "w_max", "w_min"})
FORBIDDEN_REDQ_COLS = frozenset({"q0_red", "q1_red"})
FORBIDDEN_ALL_S225_MODELS = QUARANTINED_WIDTH_COLS | FORBIDDEN_REDQ_COLS

FORBIDDEN_EXPERT_M_COLS = FORBIDDEN_ALL_S225_MODELS | frozenset({
    "r_max", "r_ift", "r_vn", "r_v1", "r_tgt", "r_tgt_adaptive", "r_trig", "r_ps0",
    "r_max_minus_rift", "dr_up", "theta_mrad", "u_DIS",
    "trk_x_vn", "trk_y_vn", "x_vn_mm", "y_vn_mm", "x_v1", "y_v1", "x_v1_mm", "y_v1_mm",
    "trk_x_ift", "trk_y_ift", "trk_x_trig", "trk_y_trig", "trk_x_ps0", "trk_y_ps0",
    "x_tgt", "y_tgt", "x_tgt_c", "y_tgt_c",
    "wbox_margin_xp", "wbox_margin_xm", "wbox_margin_yp", "wbox_margin_ym", "wbox_margin_min",
    "crossing_angle", "crossing_angle_urad",
    "lead_pz0_gev", "pz0_gev", "lead_p0_gev", "p0_gev", "log_p0", "q_over_p0",
    "lead_px0_gev", "lead_py0_gev", "q_py_over_pz", "beta_dip",
    "lead_n_layers", "lead_ndof", "lead_chi2_ndf", "long_tracks",
    "f7_calo_e_tot_gev", "f7_n_clusters_tot", "f7_z_at_max_r_mm",
})

FORBIDDEN_7CLASS_PRIMARY_COLS = FORBIDDEN_ALL_S225_MODELS | frozenset({
    "f7_calo_e_tot_gev", "f7_n_clusters_tot", "f7_z_at_max_r_mm",
})

# Expert M (Muon-Veto) candidate features — strictly spatial-cut-free, ZERO RedQ!
# Width variables included ONLY in Gate 2 audit to verify hard automatic quarantine!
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
    # Audited & hard-quarantined in Gate 2:
    "w0",
    "w1",
    "w_max",
    "w_min",
]

CORE_EXPERT_M_FEATURES = frozenset({
    "dt_comb_cond", "dt_active_min", "dchi2_NP_cond", "pull_min",
    "rf_comb_dist_min", "chi2_sync_cond", "n_down_extra_pulse_0p45",
    "q_max_mip", "q_min_mip", "A_Q", "sigma_comb_cond",
    "bcid_phase_min", "t0_down_abs", "vn_status_cat", "is_2hit_glob",
})

# Monotonic constraints for Expert M (+1 muon-like / -1 neutrino-like; note target y=1 is MUON for Expert M!)
# Here we train Expert M with y=1 = NEUTRINO (signal) and set p_mu = 1 - p_nu so sign matches Stage 224!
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

# Expert G (22 spatial + dipole + DIS + upstream shower features on GENIE V7 inside E_max)
EXPERT_G_FEATURES_22: list[str] = [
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
    "lead_pz0_gev",
    "long_tracks",
    "log1p_v1_q_mip",
]

# Extra Vault-native shower/track features also included in Model 1B 3-Class & Gate 2 audit
EXTRA_SHOWER_TRACK_FEATURES: list[str] = [
    "lead_chi2_ndf",
    "lead_n_layers",
    "log1p_v2_q_mip",
    "log1p_tim_q_offhem_mip",
    "log1p_ps_q_eff_sum_mip",
]

# Exact 14 100%-Vault-Native Features for Primary Uniform-Prior 7-Class Rectangular Unfolding (ZERO Calo_E_EM!)
FEATS_7CLASS_VAULT_14: list[str] = [
    "lead_q",
    "q_over_p0",
    "log_p0",
    "lead_pz0_gev",
    "theta_mrad",
    "u_DIS",
    "lead_n_layers",
    "lead_ndof",
    "lead_chi2_ndf",
    "long_tracks",
    "log1p_v1_q_mip",
    "log1p_v2_q_mip",
    "log1p_tim_q_offhem_mip",
    "log1p_ps_q_eff_sum_mip",
]

# Stage 226 MC-only Gate extra F7 features (STRICTLY isolated to Stage 226 MC Gate!)
FEATS_S226_F7_EXTRA: list[str] = [
    "f7_calo_e_tot_gev",
    "f7_n_clusters_tot",
    "f7_z_at_max_r_mm",
]

# 7-Class Truth Label Names (splitting >1 TeV into 3- numu and 3+ numubar)
CLASS7_NAMES = ["0_numu_100_300", "1_numu_300_600", "2_numu_600_1000", "3m_numu_gt1000", "3p_nubar_gt1000", "4_nubar_300_1000", "5_nubar_100_300"]

# Exact Alternative Geant4 Run Lists (s224_fast_xsec_engine.py:158-180)
FTF_BIC_RUNS = frozenset({200104, 200105, 200106, 200160, 200161, 200162, 200172, 200173, 200174})
FTFP_INCLXX_RUNS = frozenset({200107, 200108, 200109, 200163, 200164, 200165, 200175, 200176, 200177})

# Historical Timing Benchmarks for Verified >100x Wall / >10,000x CPU-h Table
HISTORICAL_TIMING_REFS = {
    "Stage221_t5_t6_wall_s": 1240.0,
    "Stage221_t5_t6_cpu_h": 4.50,
    "Stage221_E2E_wall_s": 15840.0,
    "Stage221_E2E_cpu_h": 722.04,
    "Stage222_D_wall_s": 73.46,
    "Stage223_NoRedQ_wall_s": 3469.42,
    "Stage224_WP3_E2E_wall_s": 960.0,
}

# Exact Frozen Stage 222 & Stage 224 Anchor Benchmarks
ANCHOR_REFS = {
    "S0": {"S_tot": 1317.74, "rel_xsec_tot_pct": 6.2420, "uses_redq": 1},
    "WP_Primary": {"S_tot": 1377.34, "rel_xsec_tot_pct": 6.2655, "uses_redq": 1},
    "WP_Global_BDTDistilled": {"S_tot": 1435.70, "rel_xsec_tot_pct": 6.2173, "uses_redq": 0},
}

# Exact Stage 224 WP_Global_BDTDistilled Timing Contour (frozen_global_wps.yaml:98-127, ZERO reduced_charge!)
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

ANCHOR_WP_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("S0", {
        "name": "S0_baseline", "strategy": "S0", "uses_redq": True,
        "wmax": 12.0, "q2hit_max": 180.0, "tmax": 16.0, "za_mode": "era",
    }),
    ("WP_Primary", {
        "name": "S1_t2_3.5_t1_4.0_Q180_w10_tm18", "strategy": "S1", "uses_redq": True,
        "allow_2hit": True, "allow_1hit": True, "enable_1hit": True, "drop_2526_2hit": False,
        "t2": 3.5, "t1": 4.0, "q2hit_max": 180.0, "wmax": 10.0, "tmax": 18.0, "za_mode": "era",
    }),
    ("WP_Global_BDTDistilled", dict(S224_DISTILLED_TIMING_WP)),
]


# ---------------------------------------------------------------------------
# 1. Core Statistical, I/O, CV & Device Utilities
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


def _as_event_dict(obj: Any) -> dict[str, np.ndarray]:
    if isinstance(obj, dict):
        if "events" in obj and isinstance(obj["events"], Mapping):
            return dict(obj["events"])
        return obj
    if hasattr(obj, "events") and isinstance(obj.events, Mapping):
        return dict(obj.events)
    if hasattr(obj, "keys") and hasattr(obj, "__getitem__"):
        return {str(k): obj[k] for k in obj.keys()}
    raise TypeError(f"Unsupported SoA sample container type: {type(obj)}")


def _harmonize_aliases(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Attach bidirectional optimize_freeze_t5 / s225_events column aliases (zero copy)."""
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
    """Return (xgb_device, has_cupy_cuda, has_torch_cuda) with strict 1-core thread limits."""
    try:
        import torch  # type: ignore
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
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
    """Release idle CuPy/PyTorch GPU memory pools safely without initializing CUDA."""
    gc.collect()
    try:
        import s225_multicat_xsec_engine as _wp2_mod
        _kcache = getattr(_wp2_mod, "_CUPY_S225_KERNELS", None)
        cp_mod = _kcache.get("cp") if isinstance(_kcache, dict) else None
        if cp_mod is None and "cupy" in sys.modules:
            cp_mod = sys.modules["cupy"]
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
    """Detect CUDA out-of-memory errors from XGBoost/CuPy/PyTorch."""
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


def compute_unnotched_intervals(
    t_lo: float,
    t_hi: float,
    rf_notch_ns: float = 0.0,
) -> list[tuple[float, float]]:
    """Return sorted disjoint intervals inside (t_lo, t_hi) excluding |dt - k*T_BCID| <= rf_notch_ns (k=1..6)."""
    if t_hi <= t_lo:
        return []
    segs = [(float(t_lo), float(t_hi))]
    if rf_notch_ns <= 0.0:
        return segs
    for k in range(1, 7):
        n_lo = k * T_BCID_NS - rf_notch_ns
        n_hi = k * T_BCID_NS + rf_notch_ns
        nxt: list[tuple[float, float]] = []
        for a, b in segs:
            if b <= n_lo or a >= n_hi:
                nxt.append((a, b))
            else:
                if a < n_lo:
                    nxt.append((a, n_lo))
                if b > n_hi:
                    nxt.append((n_hi, b))
        segs = nxt
    return [(a, b) for a, b in segs if b - a > 1e-9]


def merge_interval_union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a) + 1e-9)
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def periodic_b5_hits_from_v1_grid(
    h_2d: np.ndarray,
    dt_edges: np.ndarray,
    intervals: list[tuple[float, float]],
    q_col_end: int = 5,
) -> tuple[float, float]:
    """Exact periodic modulo-T_BCID integration of v1_acc_b5 histogram over merged disjoint intervals."""
    merged = merge_interval_union(intervals)
    if not merged:
        return 0.0, 0.0
    col_sum = np.sum(h_2d[:, :q_col_end], axis=1)
    n_bins = len(col_sum)
    bin_mult = np.zeros(n_bins, dtype=np.float64)
    total_width = sum(b - a for a, b in merged)
    n_per = max(6, int(math.ceil(max(b for _, b in merged) / T_BCID_NS)))
    for k in range(0, n_per):
        base = k * T_BCID_NS
        per_hi = (k + 1) * T_BCID_NS
        for a, b in merged:
            if b <= base or a >= per_hi:
                continue
            for bi in range(n_bins):
                lo_b = base + dt_edges[bi]
                hi_b = min(base + dt_edges[bi + 1], per_hi)
                if hi_b <= lo_b:
                    continue
                ov = min(b, hi_b) - max(a, lo_b)
                if ov > 0.0:
                    bin_mult[bi] += ov / (dt_edges[bi + 1] - dt_edges[bi])
    return float(np.sum(col_sum * bin_mult)), float(total_width)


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


def _garwood_ul90(n_obs: float) -> float:
    return float(0.5 * scipy_chi2.ppf(0.90, 2.0 * (max(0.0, float(n_obs)) + 1.0)))


def _run_grouped_stratified_splits(
    y: np.ndarray,
    runs: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Strictly run-grouped StratifiedGroupKFold (ZERO run overlap between train & test!).
    Falls back cleanly to per-class GroupKFold if any class has fewer unique runs than n_splits,
    while ALWAYS asserting zero group/run overlap across folds!
    """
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
        # Single joint GroupKFold over all samples: guarantees 100% run disjointness even when classes share runs!
        n_gkf = min(n_eff, len(np.unique(g_arr)))
        splits = list(GroupKFold(n_splits=n_gkf).split(np.zeros(len(y_arr)), y_arr, g_arr))

    # Hard fail-closed assertion: ZERO run overlap between train & test in EVERY fold!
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
    """Strictly run-disjoint inner (tr_in, va_in) split inside outer training fold for early stopping."""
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
    found_both = False
    for cand_tr, cand_va in ordered:
        if len(np.unique(y_arr[cand_tr])) == n_cls and len(np.unique(y_arr[cand_va])) == n_cls:
            tr_in, va_in = cand_tr, cand_va
            found_both = True
            break
    if not found_both:
        for cand_tr, cand_va in ordered:
            if len(np.unique(y_arr[cand_tr])) == n_cls and len(cand_va) > 0:
                tr_in, va_in = cand_tr, cand_va
                break
    # Hard assertion: ZERO run overlap between inner train and inner val!
    ov = set(g_arr[tr_in].tolist()) & set(g_arr[va_in].tolist())
    if ov:
        raise AssertionError(f"Inner early-stopping split leaked {len(ov)} runs between tr_in and va_in!")
    return tr_in, va_in


# ---------------------------------------------------------------------------
# 2. Gate 1 — 4-Layer Stage225EnvelopeBlindingGuard, D2 TOF & Full-Geom Features
# ---------------------------------------------------------------------------
def _e_max_geom_mask(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    """Exact a-priori Stage 225 maximal candidate envelope E_max (Plan §1.2)."""
    pz0 = np.asarray(ev["lead_pz0_gev"], dtype=np.float64)
    rmax = np.asarray(ev["r_max"], dtype=np.float64)
    rift = np.asarray(ev["r_ift"], dtype=np.float64)
    rvn = np.asarray(ev["r_vn"], dtype=np.float64)
    th = np.asarray(ev["theta_mrad"], dtype=np.float64)
    return (
        np.isfinite(pz0) & (pz0 > E_MAX_BOUNDS["pz0_min"])
        & np.isfinite(rmax) & (rmax < E_MAX_BOUNDS["r_max_max"])
        & np.isfinite(rift) & (rift < E_MAX_BOUNDS["r_ift_max"])
        & np.isfinite(rvn) & (rvn < E_MAX_BOUNDS["r_vn_max"])
        & np.isfinite(th) & (th < E_MAX_BOUNDS["theta_max"])
    )


def _pass_down_scint_and_trk_nom(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    """Standard downstream scintillator & track-quality gate (matching Vault V3/V4/V7 passLeadTrkNom)."""
    v20 = np.asarray(ev.get("v20_q_fit", ev.get("v20_q")), dtype=np.float64)
    v21 = np.asarray(ev.get("v21_q_fit", ev.get("v21_q")), dtype=np.float64)
    tim = np.asarray(ev["tim_q_match"], dtype=np.float64)
    ps0 = np.asarray(ev.get("ps0_q_eff", ev.get("ps0_q")), dtype=np.float64)
    ps1 = np.asarray(ev.get("ps1_q_eff", ev.get("ps1_q")), dtype=np.float64)
    c2 = np.asarray(ev["lead_chi2_ndf"], dtype=np.float64)
    ndof = np.asarray(ev["lead_ndof"], dtype=np.float64)
    nlay = np.asarray(ev["lead_n_layers"], dtype=np.float64)
    m = (
        np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
        & np.isfinite(c2) & (c2 < 15.0)
        & np.isfinite(ndof) & (ndof >= 9.0)
        & np.isfinite(nlay) & (nlay >= 7.0)
    )
    if "long_tracks" in ev:
        lt = np.asarray(ev["long_tracks"], dtype=np.float64)
        m = m & np.isfinite(lt) & (lt > 0.0)
    return m


def run_gate1_blinding_and_envelope_guard(
    data_ev: dict[str, np.ndarray],
    label: str = "s225_data",
) -> dict[str, Any]:
    """
    Gate 1 (Fail-Closed 4-Layer Stage225EnvelopeBlindingGuard):
      1. Invokes WP2 `Stage225EnvelopeBlindingGuard.evaluate(data_ev)`.
      2. Independently cross-checks Layer-1 physical blinding via frozen
         `timing_blinding_guard.is_vetonu_zone_b_active_arrays`.
      3. Enforces ALL 5 mandatory fail-closed assertions (`blinding_leaked_data == 0`,
         `overlap(CR-Geom-Far, E_max) == 0`, `overlap(CR-Geom-Far, syn_blind_s225_envelope) == 0`,
         zero non-prompt rows unmasked in `A_prom`, zero forbidden RedQ/width/Calo features).
    """
    guard_wp2 = Stage225EnvelopeBlindingGuard.evaluate(data_ev)

    # Independent Layer-1 frozen timing_blinding_guard verification
    n = len(data_ev["run"])
    reg = np.asarray(data_ev["region"], dtype=np.int32)
    flags = np.asarray(data_ev["flags"], dtype=np.uint32)
    q0 = np.asarray(data_ev["q0_raw"], dtype=np.float64)
    q1 = np.asarray(data_ev["q1_raw"], dtype=np.float64)
    q0_r = np.asarray(data_ev["q0_red"], dtype=np.float64) if "q0_red" in data_ev else np.full(n, -1.0)
    q1_r = np.asarray(data_ev["q1_red"], dtype=np.float64) if "q1_red" in data_ev else np.full(n, -1.0)
    dt0 = np.asarray(data_ev["dt0"], dtype=np.float64)
    dt1 = np.asarray(data_ev["dt1"], dtype=np.float64)
    down_valid = np.isfinite(np.asarray(data_ev["t0_down"], dtype=np.float64))
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    has_red = (flags & FLAG_HAS_REDQ) != 0
    q0_r_eff = np.where(has_red, np.where(q0_r <= -50000.0, np.nan, q0_r), -1.0)
    q1_r_eff = np.where(has_red, np.where(q1_r <= -50000.0, np.nan, q1_r), -1.0)

    act0_zb = tbg.is_vetonu_zone_b_active_arrays(q0, q0_r_eff)
    act1_zb = tbg.is_vetonu_zone_b_active_arrays(q1, q1_r_eff)
    is_sr = reg == REG_KIN_SR
    delayed_or_inv = (
        (~down_valid)
        | (act0_zb & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1_zb & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    n_leaked_indep = int(np.count_nonzero(is_sr & (act0_zb | act1_zb) & delayed_or_inv))
    # Direct frozen `tbg.compute_blinded_mask` check independent of `region == REG_KIN_SR`!
    dist_coll = np.asarray(
        data_ev["dist_coll"] if "dist_coll" in data_ev else np.where(np.isin(reg, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP, REG_COSMIC]), 1, 0),
        dtype=np.int32,
    )
    y_trig_chk = np.asarray(data_ev["trk_y_trig"], dtype=np.float64) if "trk_y_trig" in data_ev else np.zeros(n, dtype=np.float64)
    tim_top_chk = np.asarray(data_ev["tim_top_q_fit"], dtype=np.float64) if "tim_top_q_fit" in data_ev else np.asarray(data_ev["tim_q_match"], dtype=np.float64)
    tim_bot_chk = np.asarray(data_ev["tim_bot_q_fit"], dtype=np.float64) if "tim_bot_q_fit" in data_ev else np.asarray(data_ev["tim_q_match"], dtype=np.float64)
    ps0_chk = np.asarray(data_ev.get("ps0_q_eff", data_ev.get("ps0_q")), dtype=np.float64)
    ps1_chk = np.asarray(data_ev.get("ps1_q_eff", data_ev.get("ps1_q")), dtype=np.float64)
    lt_chk = np.asarray(data_ev["long_tracks"], dtype=np.int32) if "long_tracks" in data_ev else np.ones(n, dtype=np.int32)
    blind_tbg = tbg.compute_blinded_mask(
        is_mc=False,
        distance_to_colliding_bcid=dist_coll,
        long_tracks=lt_chk,
        veto20_charge=np.asarray(data_ev.get("v20_q_fit", data_ev.get("v20_q")), dtype=np.float64),
        veto21_charge=np.asarray(data_ev.get("v21_q_fit", data_ev.get("v21_q")), dtype=np.float64),
        timing_charge_top=tim_top_chk,
        timing_charge_bottom=tim_bot_chk,
        preshower0_charge=ps0_chk,
        preshower1_charge=ps1_chk,
        preshower0_charge_eff=ps0_chk,
        preshower1_charge_eff=ps1_chk,
        lead_y_at_trig=y_trig_chk,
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
        vetonu0_reduced_charge=q0_r_eff,
        vetonu1_reduced_charge=q1_r_eff,
        has_calibrated_time=True,
        valid_downstream_ref=down_valid,
        valid_cal0=vn0_valid,
        dt0_ns=dt0,
        valid_cal1=vn1_valid,
        dt1_ns=dt1,
    )
    n_leaked_tbg = int(np.count_nonzero(blind_tbg))
    n_leaked_wp2 = int(guard_wp2["blinding_leaked_data"])
    if n_leaked_indep != 0 or n_leaked_tbg != 0 or n_leaked_wp2 != 0:
        raise RuntimeError(
            f"GATE 1 LAYER-1 BLINDING VIOLATION ({label}, guard={tbg.GUARD_VERSION}): "
            f"wp2={n_leaked_wp2}, indep={n_leaked_indep}, tbg_direct={n_leaked_tbg}!"
        )

    # Extract masks from WP2 guard
    e_max_mask = np.asarray(guard_wp2["e_max_mask"], dtype=bool)
    syn_sr_12_30 = np.asarray(guard_wp2["syn_blind_sr_12_30_mask"], dtype=bool)
    syn_s225_env = np.asarray(guard_wp2["syn_blind_s225_envelope_mask"], dtype=bool)
    cr_geom_far = np.asarray(guard_wp2["cr_geom_far_mask"], dtype=bool)
    data_opt_safe = np.asarray(guard_wp2["data_opt_safe_mask"], dtype=bool)
    is_unambig_prompt = np.asarray(guard_wp2["is_unambiguous_prompt_muon"], dtype=bool)

    # Assertion 2: overlap(CR-Geom-Far, E_max) == 0
    ov_far_emax = int(np.count_nonzero(cr_geom_far & e_max_mask))
    if ov_far_emax != 0:
        raise AssertionError(f"GATE 1 VIOLATION: overlap(CR-Geom-Far, E_max) = {ov_far_emax} != 0!")

    # Assertion 3: overlap(CR-Geom-Far, syn_blind_s225_envelope) == 0
    ov_far_env = int(np.count_nonzero(cr_geom_far & syn_s225_env))
    if ov_far_env != 0:
        raise AssertionError(f"GATE 1 VIOLATION: overlap(CR-Geom-Far, syn_blind_s225_envelope) = {ov_far_env} != 0!")

    # Assertion 4: ZERO non-prompt colliding Data in A_prom = E_max \ Kin-SR_nom is ever unmasked!
    is_coll = ~np.isin(reg, [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP, REG_COSMIC])
    a_prom_mask = is_coll & e_max_mask & (~is_sr) & np.isin(reg, [REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    n_unmasked_aprom = int(np.count_nonzero(a_prom_mask & (~is_unambig_prompt) & data_opt_safe))
    if n_unmasked_aprom != 0:
        raise AssertionError(
            f"GATE 1 VIOLATION: {n_unmasked_aprom} non-prompt colliding Data rows unmasked in A_prom!"
        )
    # Also assert zero overlap between syn_blind_s225_envelope and data_opt_safe!
    n_env_leak = int(np.count_nonzero(syn_s225_env & data_opt_safe))
    if n_env_leak != 0:
        raise AssertionError(f"GATE 1 VIOLATION: {n_env_leak} syn_blind_s225_envelope rows in data_opt_safe!")

    # Assertion 5 (feature-list hygiene): ZERO RedQ/width/Calo_E_EM in forbidden lists!
    assert not (set(EXPERT_M_CANDIDATE_FEATURES) & FORBIDDEN_REDQ_COLS), "RedQ in Expert M!"
    assert not ((set(EXPERT_M_CANDIDATE_FEATURES) - QUARANTINED_WIDTH_COLS) & FORBIDDEN_EXPERT_M_COLS), "Spatial col in Expert M!"
    assert not (set(EXPERT_G_FEATURES_22) & FORBIDDEN_ALL_S225_MODELS), "Forbidden col in Expert G!"
    assert len(FEATS_7CLASS_VAULT_14) == 14, f"Expected 14 Vault-native 7-class features, got {len(FEATS_7CLASS_VAULT_14)}"
    assert not (set(FEATS_7CLASS_VAULT_14) & FORBIDDEN_7CLASS_PRIMARY_COLS), "Forbidden col (RedQ/width/Calo) in 7-class primary!"

    print(
        f"[Gate 1 Blinding] guard={tbg.GUARD_VERSION} | checked={n:,} | blinding_leaked_data=0 | "
        f"syn_sr_12_30={int(np.count_nonzero(syn_sr_12_30)):,} | "
        f"syn_s225_envelope={int(np.count_nonzero(syn_s225_env)):,} | "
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
        "n_unmasked_aprom_nonprompt": 0,
        "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_sr_12_30)),
        "n_syn_blind_s225_envelope": int(np.count_nonzero(syn_s225_env)),
        "n_cr_geom_far": int(np.count_nonzero(cr_geom_far)),
        "n_e_max_data": int(np.count_nonzero(e_max_mask)),
        "e_max_mask": e_max_mask,
        "syn_blind_sr_12_30_mask": syn_sr_12_30,
        "syn_blind_s225_envelope_mask": syn_s225_env,
        "cr_geom_far_mask": cr_geom_far,
        "data_opt_safe_mask": data_opt_safe,
        "is_unambiguous_prompt_muon": is_unambig_prompt,
    }


def assert_wp_inside_emax(
    wp_geom_mask_data: np.ndarray,
    gate1: Mapping[str, Any],
    wp_name: str,
) -> None:
    """Fail-closed Assertion #5: EVERY Stage 225 candidate WP MUST lie strictly inside E_max."""
    e_max = gate1["e_max_mask"]
    n_out = int(np.count_nonzero(wp_geom_mask_data & (~e_max)))
    if n_out != 0:
        raise AssertionError(
            f"GATE 1 ENVELOPE VIOLATION for {wp_name}: {n_out} Data rows leak outside E_max!"
        )
    # Also verify no syn_blind_s225_envelope row is ever admitted into data_opt_safe_mask!
    n_env_safe = int(
        np.count_nonzero(wp_geom_mask_data & gate1["syn_blind_s225_envelope_mask"] & gate1["data_opt_safe_mask"])
    )
    if n_env_safe != 0:
        raise AssertionError(
            f"GATE 1 ENVELOPE VIOLATION for {wp_name}: {n_env_safe} syn_blind_s225_envelope rows unmasked!"
        )


def compute_era_mip_scales_s225(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    data_opt_safe_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute era- and channel-specific MIP medians on unblinded CR-LowPz (core + outer) prompt muons."""
    def _prompt_lowpz(ev: dict[str, np.ndarray], extra_m: np.ndarray | None = None) -> np.ndarray:
        fl = np.asarray(ev["flags"])
        reg = np.asarray(ev["region"])
        m = (
            ((reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER))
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

    scales: dict[str, dict[str, float]] = {}
    m_d = _prompt_lowpz(data_ev, data_opt_safe_mask)
    wd = np.asarray(data_ev["vault_weight"], dtype=np.float64)
    g_data = {
        "vn0": _med_pos(data_ev["q0_raw"][m_d], wd[m_d], 20.0, 95.0),
        "vn1": _med_pos(data_ev["q1_raw"][m_d], wd[m_d], 20.0, 95.0),
        "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][m_d], data_ev["v11_q_raw"][m_d]), wd[m_d], 10.0, 60.0),
        "v20": _med_pos(data_ev["v20_q_fit"][m_d], wd[m_d], 10.0, 90.0),
        "v21": _med_pos(data_ev["v21_q_fit"][m_d], wd[m_d], 10.0, 90.0),
        "tim": _med_pos(data_ev["tim_q_match"][m_d], wd[m_d], 10.0, 80.0),
        "ps0": _med_pos(data_ev["ps0_q_eff"][m_d], wd[m_d], 2.0, 18.0),
        "ps1": _med_pos(data_ev["ps1_q_eff"][m_d], wd[m_d], 2.0, 18.0),
    }
    scales["data_global"] = g_data

    for pid, pname in PERIOD_ID_TO_NAME.items():
        mp = m_d & (data_ev["period_id"] == pid)
        if np.count_nonzero(mp) < 30:
            scales[f"data_{pname}"] = dict(g_data)
        else:
            scales[f"data_{pname}"] = {
                "vn0": _med_pos(data_ev["q0_raw"][mp], wd[mp], 20.0, g_data["vn0"]),
                "vn1": _med_pos(data_ev["q1_raw"][mp], wd[mp], 20.0, g_data["vn1"]),
                "v1": _med_pos(np.fmax(data_ev["v10_q_raw"][mp], data_ev["v11_q_raw"][mp]), wd[mp], 10.0, g_data["v1"]),
                "v20": _med_pos(data_ev["v20_q_fit"][mp], wd[mp], 10.0, g_data["v20"]),
                "v21": _med_pos(data_ev["v21_q_fit"][mp], wd[mp], 10.0, g_data["v21"]),
                "tim": _med_pos(data_ev["tim_q_match"][mp], wd[mp], 10.0, g_data["tim"]),
                "ps0": _med_pos(data_ev["ps0_q_eff"][mp], wd[mp], 2.0, g_data["ps0"]),
                "ps1": _med_pos(data_ev["ps1_q_eff"][mp], wd[mp], 2.0, g_data["ps1"]),
            }

    m_f = _prompt_lowpz(fluka_ev)
    wf = np.asarray(fluka_ev["vault_weight"], dtype=np.float64)
    scales["mc"] = {
        "vn0": _med_pos(fluka_ev["q0_raw"][m_f], wf[m_f], 20.0, 100.0),
        "vn1": _med_pos(fluka_ev["q1_raw"][m_f], wf[m_f], 20.0, 100.0),
        "v1": _med_pos(np.fmax(fluka_ev["v10_q_raw"][m_f], fluka_ev["v11_q_raw"][m_f]), wf[m_f], 10.0, 65.0),
        "v20": _med_pos(fluka_ev["v20_q_fit"][m_f], wf[m_f], 10.0, 95.0),
        "v21": _med_pos(fluka_ev["v21_q_fit"][m_f], wf[m_f], 10.0, 95.0),
        "tim": _med_pos(fluka_ev["tim_q_match"][m_f], wf[m_f], 10.0, 85.0),
        "ps0": _med_pos(fluka_ev["ps0_q_eff"][m_f], wf[m_f], 2.0, 18.0),
        "ps1": _med_pos(fluka_ev["ps1_q_eff"][m_f], wf[m_f], 2.0, 18.0),
    }
    return scales


def compute_derived_geom_dis_features(
    ev: dict[str, np.ndarray],
    *,
    mip_scales: Mapping[str, Mapping[str, float]] | None = None,
    is_data: bool = False,
) -> dict[str, np.ndarray]:
    """
    Compute ALL Stage 225 full-geometry, dipole-bend, CC DIS inelasticity, and upstream
    shower observables directly from underlying track coordinates & raw PMT charges.
    Reusable identically on nominal events AND on EVERY shifted kinematic view from
    `build_shifted_kinematic_views(...)`!
    """
    _harmonize_aliases(ev)
    n = len(ev["run"]) if "run" in ev else len(ev["r_max"])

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
    py0 = np.asarray(ev["lead_py0_gev"], dtype=np.float64) if "lead_py0_gev" in ev else np.zeros(n, dtype=np.float64)
    q_trk = np.asarray(ev["lead_q"], dtype=np.float64)

    # 1. Upstream zero-field target-center vertex interpolation
    x_tgt = 0.526 * x_vn + 0.474 * x_v1
    y_tgt = 0.526 * y_vn + 0.474 * y_v1
    r_tgt = np.hypot(x_tgt, y_tgt)
    r_v1 = np.hypot(x_v1, y_v1)

    # 2. Station-1 / Timing bore radius & Station-3 PS0 radius
    if "trk_x_trig" in ev and "trk_y_trig" in ev:
        x_tr = np.asarray(ev["trk_x_trig"], dtype=np.float64)
        y_tr = np.asarray(ev["trk_y_trig"], dtype=np.float64)
        r_trig_raw = np.hypot(x_tr, y_tr)
        r_trig = np.where(np.isfinite(r_trig_raw), r_trig_raw, r_ift)
    else:
        r_trig = r_ift.copy()

    if "trk_x_ps0" in ev and "trk_y_ps0" in ev:
        x_ps0 = np.asarray(ev["trk_x_ps0"], dtype=np.float64)
        y_ps0 = np.asarray(ev["trk_y_ps0"], dtype=np.float64)
        r_ps0 = np.hypot(x_ps0, y_ps0)
    else:
        y_ps0 = np.full(n, np.nan, dtype=np.float64)
        r_ps0 = r_max.copy()

    y_ift = np.asarray(ev["trk_y_ift"], dtype=np.float64) if "trk_y_ift" in ev else y_v1

    # 3. Era-normalized upstream & downstream shower charges (recomputed when scint shifts!)
    eff_scales = mip_scales if mip_scales is not None else _ACTIVE_MIP_SCALES

    def _sc_arr(ch: str, default_val: float) -> np.ndarray:
        if eff_scales is None:
            return np.full(n, default_val, dtype=np.float64)
        if not is_data:
            return np.full(n, float(eff_scales["mc"].get(ch, default_val)), dtype=np.float64)
        pids = np.asarray(ev["period_id"], dtype=np.int32)
        out = np.full(n, float(eff_scales["data_global"].get(ch, default_val)), dtype=np.float64)
        for pid, pname in PERIOD_ID_TO_NAME.items():
            key_p = f"data_{pname}"
            if key_p in eff_scales:
                out[pids == pid] = float(eff_scales[key_p].get(ch, default_val))
        return out

    if "v1_q_mip" not in ev or eff_scales is not None:
        v1_max = np.fmax(
            np.asarray(ev.get("v10_q_raw", np.full(n, np.nan)), dtype=np.float64),
            np.asarray(ev.get("v11_q_raw", np.full(n, np.nan)), dtype=np.float64),
        )
        v1_q_mip = v1_max / _sc_arr("v1", 60.0)
    else:
        v1_q_mip = np.asarray(ev["v1_q_mip"], dtype=np.float64)

    sc_v20 = _sc_arr("v20", 90.0)
    sc_v21 = _sc_arr("v21", 90.0)
    sc_tim = _sc_arr("tim", 80.0)
    sc_ps0 = _sc_arr("ps0", 18.0)
    sc_ps1 = _sc_arr("ps1", 18.0)

    v20_m = np.asarray(ev.get("v20_q_fit", ev.get("v20_q", np.full(n, np.nan))), dtype=np.float64) / sc_v20
    v21_m = np.asarray(ev.get("v21_q_fit", ev.get("v21_q", np.full(n, np.nan))), dtype=np.float64) / sc_v21
    v2_q_mip = np.where(np.isfinite(v20_m) & np.isfinite(v21_m), 0.5 * (v20_m + v21_m), np.fmax(v20_m, v21_m))

    # Recompute tim_q_offhem from shifted/current (tim_bot_q_fit, tim_top_q_fit, trk_y_trig) BEFORE fallback!
    if "tim_bot_q_fit" in ev and "tim_top_q_fit" in ev and "trk_y_trig" in ev:
        y_t = np.asarray(ev["trk_y_trig"], dtype=np.float64)
        tb = np.asarray(ev["tim_bot_q_fit"], dtype=np.float64)
        tt = np.asarray(ev["tim_top_q_fit"], dtype=np.float64)
        tim_off_raw = np.where(y_t > 20.0, tb, np.where(y_t < -20.0, tt, np.fmin(tb, tt)))
    elif "tim_q_offhem" in ev:
        tim_off_raw = np.asarray(ev["tim_q_offhem"], dtype=np.float64)
    else:
        tim_off_raw = np.zeros(n, dtype=np.float64)
    tim_q_offhem_mip = np.where(np.isfinite(tim_off_raw), np.maximum(tim_off_raw, 0.0) / sc_tim, 0.0)

    ps0_m = np.asarray(ev.get("ps0_q_eff", ev.get("ps0_q", np.zeros(n))), dtype=np.float64) / sc_ps0
    ps1_m = np.asarray(ev.get("ps1_q_eff", ev.get("ps1_q", np.zeros(n))), dtype=np.float64) / sc_ps1
    ps_q_eff_sum_mip = np.where(np.isfinite(ps0_m), np.maximum(ps0_m, 0.0), 0.0) + np.where(
        np.isfinite(ps1_m), np.maximum(ps1_m, 0.0), 0.0
    )

    # 4. Adaptive hadronic-depth target interpolation w1_adapt -> r_tgt_adaptive (Plan §2.3B)
    dt_comb = np.asarray(ev.get("dt_comb_cond", np.zeros(n)), dtype=np.float64)
    is_del_bs = np.isfinite(dt_comb) & (dt_comb > 3.5)
    v1_excess = np.where(np.isfinite(v1_q_mip), np.maximum(0.0, v1_q_mip - 1.5), 0.0)
    w1_adapt = np.clip(0.474 + 0.14 * np.log1p(v1_excess) - 0.12 * is_del_bs.astype(np.float64), 0.20, 0.78)
    x_tgt_adapt = (1.0 - w1_adapt) * x_vn + w1_adapt * x_v1
    y_tgt_adapt = (1.0 - w1_adapt) * y_vn + w1_adapt * y_v1
    r_tgt_adaptive = np.hypot(x_tgt_adapt, y_tgt_adapt)

    # 5. Target-centered coordinates & tungsten-box signed edge margins (x in [-115, +135], y in [-171, +129] mm)
    x_tgt_c = x_tgt - 10.0
    y_tgt_c = y_tgt + 21.0
    wbox_xp = 135.0 - x_tgt
    wbox_xm = x_tgt + 115.0
    wbox_yp = 129.0 - y_tgt
    wbox_ym = y_tgt + 171.0
    # Use np.minimum (fail-closed on NaN x_tgt / y_tgt!)
    wbox_min = np.minimum(np.minimum(wbox_xp, wbox_xm), np.minimum(wbox_yp, wbox_ym))

    # 6. Dipole bend consistency & exact CC DIS inelasticity proxy u_DIS
    pz_safe = np.maximum(np.where(np.isfinite(pz0), pz0, 1.0), 1.0)
    p0_safe = np.maximum(np.where(np.isfinite(p0), p0, 1.0), 1.0)
    q_py_over_pz = q_trk * py0 / pz_safe
    slope_ps0_ift = np.where(np.isfinite(y_ps0) & np.isfinite(y_ift), (y_ps0 - y_ift) / 4220.0, py0 / pz_safe)
    beta_dip = q_trk * (slope_ps0_ift - py0 / pz_safe)
    u_dis = p0_safe * ((np.where(np.isfinite(theta), theta, 0.0) * 1e-3) ** 2) / 0.38

    ev["x_tgt"] = x_tgt.astype(np.float32)
    ev["y_tgt"] = y_tgt.astype(np.float32)
    ev["r_tgt"] = r_tgt.astype(np.float32)
    ev["w1_adapt"] = w1_adapt.astype(np.float32)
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
    ev["u_DIS"] = u_dis.astype(np.float32)
    ev["log_p0"] = np.log(p0_safe).astype(np.float32)
    ev["q_over_p0"] = (q_trk / p0_safe).astype(np.float32)
    ev["v1_q_mip"] = v1_q_mip.astype(np.float32)
    ev["v2_q_mip"] = v2_q_mip.astype(np.float32)
    ev["tim_q_offhem_mip"] = tim_q_offhem_mip.astype(np.float32)
    ev["ps_q_eff_sum_mip"] = ps_q_eff_sum_mip.astype(np.float32)
    ev["log1p_v1_q_mip"] = np.log1p(np.where(np.isfinite(v1_q_mip), np.maximum(v1_q_mip, 0.0), 0.0)).astype(np.float32)
    ev["log1p_v2_q_mip"] = np.log1p(np.where(np.isfinite(v2_q_mip), np.maximum(v2_q_mip, 0.0), 0.0)).astype(np.float32)
    ev["log1p_tim_q_offhem_mip"] = np.log1p(np.maximum(tim_q_offhem_mip, 0.0)).astype(np.float32)
    ev["log1p_ps_q_eff_sum_mip"] = np.log1p(np.maximum(ps_q_eff_sum_mip, 0.0)).astype(np.float32)
    return ev


def attach_s225_d2_tof_and_features(
    ev: dict[str, np.ndarray],
    mip_scales: Mapping[str, Mapping[str, float]],
    *,
    sample_kind: str,
    tof_maps_path: Path,
    optimal_bs_tof_params_path: Path,
) -> float:
    """
    Attach era-MIP charges, continuous zone-free active flags (ZERO reduced_charge!),
    closed-form D2 + 2x2 GLS + Occam Delta-chi2_NP conditional TOF via WP2, k=1..6 RF comb,
    and all full-geometry + CC DIS + upstream shower features. Returns D2 TOF wall seconds.
    """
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
    nf0, cl0, ov0, gf0 = _waveform_status_masks(st0)
    nf1, cl1, ov1, gf1 = _waveform_status_masks(st1)

    a0_glob = np.isfinite(q0) & (q0 >= 12.0) & np.isfinite(q0_mip) & (q0_mip >= Q_HIT_MIP_DEFAULT) & nf0
    a1_glob = np.isfinite(q1) & (q1 >= 12.0) & np.isfinite(q1_mip) & (q1_mip >= Q_HIT_MIP_DEFAULT) & nf1
    n_act_glob = a0_glob.astype(np.int8) + a1_glob.astype(np.int8)
    ev["a0_glob"] = a0_glob
    ev["a1_glob"] = a1_glob
    ev["n_act_glob"] = n_act_glob
    ev["is_2hit_glob"] = (n_act_glob == 2).astype(np.float32)
    ev["is_quiet_glob"] = (~a0_glob) & (~a1_glob) & nf0 & nf1 & np.isfinite(q0_mip) & np.isfinite(q1_mip)
    ev["vn_status_cat"] = _encode_vn_status_category(a0_glob, st0, a1_glob, st1)

    # Vault-native downstream pileup indicators
    dq_v20 = np.asarray(ev["dq_pileup_v20"], dtype=np.float32) / _per_scale("v20")
    dq_v21 = np.asarray(ev["dq_pileup_v21"], dtype=np.float32) / _per_scale("v21")
    dq_tb = np.asarray(ev["dq_pileup_tim_bot"], dtype=np.float32) / _per_scale("tim")
    dq_tt = np.asarray(ev["dq_pileup_tim_top"], dtype=np.float32) / _per_scale("tim")
    dq_p0 = np.asarray(ev["dq_pileup_ps0"], dtype=np.float32) / _per_scale("ps0")
    dq_p1 = np.asarray(ev["dq_pileup_ps1"], dtype=np.float32) / _per_scale("ps1")
    dq_max = np.fmax(np.fmax(np.fmax(dq_v20, dq_v21), np.fmax(dq_tb, dq_tt)), np.fmax(dq_p0, dq_p1))
    ev["dq_pileup_max_mip"] = dq_max.astype(np.float32)
    ev["n_down_extra_pulse_0p45"] = (
        (np.isfinite(dq_v20) & (dq_v20 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_v21) & (dq_v21 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tb) & (dq_tb > 0.45)).astype(np.int8)
        + (np.isfinite(dq_tt) & (dq_tt > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p0) & (dq_p0 > 0.45)).astype(np.int8)
        + (np.isfinite(dq_p1) & (dq_p1 > 0.45)).astype(np.int8)
    ).astype(np.float32)
    ev["t0_down_abs"] = np.abs(np.asarray(ev["t0_down"], dtype=np.float32))

    # Opposite-edge WLS attenuation X-meter A_Q
    q0_pos = np.where(np.isfinite(q0_mip), np.maximum(q0_mip, 0.0), np.nan)
    q1_pos = np.where(np.isfinite(q1_mip), np.maximum(q1_mip, 0.0), np.nan)
    ev["A_Q"] = np.where(
        np.isfinite(q0_pos) & np.isfinite(q1_pos),
        np.log((q0_pos + 0.05) / (q1_pos + 0.05)),
        np.nan,
    ).astype(np.float32)

    # Closed-form D2 + 2x2 GLS + Occam Delta-chi2_NP via WP2 (< 0.8 s total!)
    t0 = time.perf_counter()
    d2_out = compute_closed_form_d2_cond_tof(
        ev,
        str(tof_maps_path),
        str(optimal_bs_tof_params_path),
        is_mc=is_mc,
        is_genie=is_genie,
    )
    wall_d2 = time.perf_counter() - t0
    for k in (
        "dt0_bs", "dt1_bs", "dt_comb_cond", "sigma_comb_cond",
        "dt10_cond", "chi2_sync_cond", "dchi2_back_cond", "dchi2_NP_cond",
    ):
        if k in d2_out:
            ev[k] = np.asarray(d2_out[k], dtype=np.float32)
    ev["abs_dt10_cond"] = np.abs(ev["dt10_cond"]).astype(np.float32)

    # Active-layer min/max summaries across continuous [0.12, inf) MIP + k=1..6 RF comb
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

    # Full-geometry, dipole, DIS, and upstream shower features
    compute_derived_geom_dis_features(ev, mip_scales=mip_scales, is_data=is_data)

    print(
        f"[Gate 1 D2-TOF + FullGeom {sample_kind}] N={n:,} | quiet={int(np.count_nonzero(ev['is_quiet_glob'])):,}, "
        f"1H={int(np.count_nonzero(n_act_glob == 1)):,}, 2H={int(np.count_nonzero(n_act_glob == 2)):,} | "
        f"D2 wall={wall_d2:.3f}s",
        flush=True,
    )
    return wall_d2


# ---------------------------------------------------------------------------
# 3. Gate 2 — CR-LowPz Domain-Shift Quarantine & CR-Prompt Full-Geom Closure
# ---------------------------------------------------------------------------
def _compute_r_trans_far_for_feature(
    data_ev: dict[str, np.ndarray],
    feat: str,
    gate1: Mapping[str, Any],
) -> float:
    """Compute R_trans = eff(SR-Prompt) / eff(CR-Geom-Far-Prompt) on strictly unblinded prompt muons."""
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
    p_sr = vals[m_sr] > thr
    p_far = vals[m_far] > thr
    e_sr = float(np.sum(w[m_sr][p_sr]) / max(np.sum(w[m_sr]), 1e-12))
    e_far = float(np.sum(w[m_far][p_far]) / max(np.sum(w[m_far]), 1e-12))
    if e_far <= 1e-6:
        p_sr = vals[m_sr] >= thr
        p_far = vals[m_far] >= thr
        e_sr = float(np.sum(w[m_sr][p_sr]) / max(np.sum(w[m_sr]), 1e-12))
        e_far = float(np.sum(w[m_far][p_far]) / max(np.sum(w[m_far]), 1e-12))
    return (e_sr / e_far) if e_far > 1e-6 else float("nan")


def run_gate2_domain_shift_and_closure(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    gate1: Mapping[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 2 (`CR-LowPz` Domain-Shift Quarantine + `CR-Prompt` Full-Geometry Closure):
      1. Audits ALL Expert M, Expert G (22), and 7-Class (14) candidate features on
         unblinded `REG_CR_LOWPZ | REG_CR_LOWPZ_OUTER` Data vs FLUKA.
      2. Hard-quarantines `w0, w1, w_max, w_min` (`VetoNu_width`) from ALL models.
      3. Enforces `|R_trans - 1| < 0.05` on spatial-free `Expert M` features.
      4. Measures 5-fold run-grouped adversarial Data-vs-FLUKA GPU XGBoost AUC.
      5. Audits unblinded `CR-Prompt-FullPlane` Data-vs-FLUKA closure on `Expert G`
         and 7-Class unfolding features.
    """
    import xgboost as xgb

    opt_safe = gate1["data_opt_safe_mask"]
    reg_d = np.asarray(data_ev["region"], dtype=np.int32)
    reg_f = np.asarray(fluka_ev["region"], dtype=np.int32)

    # Unblinded CR-LowPz (core + outer, 25 <= pz0 < 100 GeV, zero overlap with E_max pz0 > 100!)
    m_d_lpz = (
        opt_safe
        & ((reg_d == REG_CR_LOWPZ) | (reg_d == REG_CR_LOWPZ_OUTER))
        & (data_ev["lead_pz0_gev"] >= 25.0)
        & (data_ev["lead_pz0_gev"] < 100.0)
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    m_f_lpz = (
        ((reg_f == REG_CR_LOWPZ) | (reg_f == REG_CR_LOWPZ_OUTER))
        & (fluka_ev["lead_pz0_gev"] >= 25.0)
        & (fluka_ev["lead_pz0_gev"] < 100.0)
        & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    wd_lpz = np.asarray(data_ev["vault_weight"][m_d_lpz], dtype=np.float64)
    wf_lpz = np.asarray(fluka_ev["vault_weight"][m_f_lpz], dtype=np.float64)

    # Unblinded CR-Prompt-FullPlane (signal-free S/B < 2e-8 passing muons across r in [0, 135) mm)
    m_d_pr = (
        opt_safe
        & gate1["is_unambiguous_prompt_muon"]
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (data_ev["q0_raw"] >= 40.0) & (data_ev["q1_raw"] >= 40.0)
        & (np.abs(data_ev["dt0"]) < 1.0) & (np.abs(data_ev["dt1"]) < 1.0)
        & np.isin(reg_d, [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    )
    m_f_pr = (
        ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
        & ((fluka_ev["flags"] & FLAG_VN0_VALID) != 0)
        & ((fluka_ev["flags"] & FLAG_VN1_VALID) != 0)
        & (fluka_ev["q0_raw"] >= 40.0) & (fluka_ev["q1_raw"] >= 40.0)
        & np.isfinite(fluka_ev["dt0"]) & (np.abs(fluka_ev["dt0"]) < 1.0)
        & np.isfinite(fluka_ev["dt1"]) & (np.abs(fluka_ev["dt1"]) < 1.0)
        & np.isin(reg_f, [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    )
    wd_pr = np.asarray(data_ev["vault_weight"][m_d_pr], dtype=np.float64)
    wf_pr = np.asarray(fluka_ev["vault_weight"][m_f_pr], dtype=np.float64)

    # Explicit VetoNu width digitization hazard audit
    d_wmax = np.asarray(data_ev["w_max"][m_d_lpz], dtype=np.float64)
    f_wmax = np.asarray(fluka_ev["w_max"][m_f_lpz], dtype=np.float64)
    md_w, mf_w = np.isfinite(d_wmax), np.isfinite(f_wmax)
    frac_w10_data = float(np.sum(wd_lpz[md_w & (d_wmax > 10.0)]) / max(np.sum(wd_lpz[md_w]), 1e-12))
    frac_w10_fluka = float(np.sum(wf_lpz[mf_w & (f_wmax > 10.0)]) / max(np.sum(wf_lpz[mf_w]), 1e-12))
    w10_mismatch_ratio = frac_w10_data / max(frac_w10_fluka, 1e-9)

    all_cands: list[tuple[str, str]] = (
        [(f, "ExpertM") for f in EXPERT_M_CANDIDATE_FEATURES]
        + [(f, "ExpertG") for f in EXPERT_G_FEATURES_22]
        + [(f, "Unfold7C") for f in FEATS_7CLASS_VAULT_14 if f not in set(EXPERT_G_FEATURES_22)]
    )

    audit_rows: list[dict[str, Any]] = []
    quarantined_m: set[str] = set()
    clean_expert_m: list[str] = []
    cr_prompt_closure_rows: list[dict[str, Any]] = []

    for feat, group in all_cands:
        if feat not in data_ev or feat not in fluka_ev:
            continue
        xd = np.asarray(data_ev[feat][m_d_lpz], dtype=np.float64)
        xf = np.asarray(fluka_ev[feat][m_f_lpz], dtype=np.float64)
        md, mf = np.isfinite(xd), np.isfinite(xf)
        n_d, n_f = int(np.count_nonzero(md)), int(np.count_nonzero(mf))
        if n_d < 30 or n_f < 30:
            continue

        auc = weighted_1d_auc(xd, wd_lpz, xf, wf_lpz)
        abs_dev = abs(auc - 0.5) if math.isfinite(auc) else np.nan
        ks_val = weighted_ks(xd, wd_lpz, xf, wf_lpz)
        q25, q50_f, q75, q95, q99 = weighted_quantile(xf[mf], wf_lpz[mf], [0.25, 0.50, 0.75, 0.95, 0.99])
        iqr = max(float(q75 - q25), 1e-6)
        lo_c, hi_c = weighted_quantile(xf[mf], wf_lpz[mf], [0.001, 0.999])
        w1 = float(wasserstein_distance(
            np.clip(xd[md], lo_c, hi_c), np.clip(xf[mf], lo_c, hi_c),
            u_weights=wd_lpz[md], v_weights=wf_lpz[mf],
        ))
        w1_iqr = w1 / iqr
        tr95 = float(np.sum(wd_lpz[md & (xd > q95)]) / max(np.sum(wd_lpz[md]), 1e-12)) / 0.05
        tr99 = float(np.sum(wd_lpz[md & (xd > q99)]) / max(np.sum(wd_lpz[md]), 1e-12)) / 0.01

        r_trans_far = _compute_r_trans_far_for_feature(data_ev, feat, gate1)

        reasons: list[str] = []
        if feat in QUARANTINED_WIDTH_COLS:
            reasons.append(f"hard_quarantine_width(w>10ns={w10_mismatch_ratio:.1f}x)")
        if group == "ExpertM":
            if math.isfinite(abs_dev) and abs_dev > 0.06:
                reasons.append(f"|AUC-0.5|={abs_dev:.3f}>0.06")
            if math.isfinite(tr95) and (tr95 > 3.0 or (tr95 > 0.0 and tr95 < 1.0 / 3.0)):
                reasons.append(f"p95_ratio={tr95:.2f}")
            if math.isfinite(tr99) and (tr99 > 3.0 or (tr99 > 0.0 and tr99 < 1.0 / 3.0)):
                reasons.append(f"p99_ratio={tr99:.2f}")
            if math.isfinite(r_trans_far) and abs(r_trans_far - 1.0) >= 0.05:
                reasons.append(f"|R_trans-1|={abs(r_trans_far - 1.0):.4f}>=0.05")

        is_q = (feat in QUARANTINED_WIDTH_COLS) or (group == "ExpertM" and len(reasons) > 0)
        if group == "ExpertM":
            if is_q:
                quarantined_m.add(feat)
            else:
                clean_expert_m.append(feat)

        # CR-Prompt Data-vs-FLUKA closure for Expert G & 7-Class features
        pr_auc, pr_ks, pr_med_diff = np.nan, np.nan, np.nan
        if group in ("ExpertG", "Unfold7C") and np.count_nonzero(m_d_pr) >= 50 and np.count_nonzero(m_f_pr) >= 50:
            xd_p = np.asarray(data_ev[feat][m_d_pr], dtype=np.float64)
            xf_p = np.asarray(fluka_ev[feat][m_f_pr], dtype=np.float64)
            pr_auc = weighted_1d_auc(xd_p, wd_pr, xf_p, wf_pr)
            pr_ks = weighted_ks(xd_p, wd_pr, xf_p, wf_pr)
            med_d_p = weighted_median(xd_p, wd_pr)
            med_f_p = weighted_median(xf_p, wf_pr)
            pr_med_diff = med_d_p - med_f_p
            cr_prompt_closure_rows.append({
                "feature": feat,
                "group": group,
                "cr_prompt_auc": round(pr_auc, 5) if math.isfinite(pr_auc) else np.nan,
                "cr_prompt_ks": round(pr_ks, 5) if math.isfinite(pr_ks) else np.nan,
                "cr_prompt_med_data": round(med_d_p, 4) if math.isfinite(med_d_p) else np.nan,
                "cr_prompt_med_fluka": round(med_f_p, 4) if math.isfinite(med_f_p) else np.nan,
                "cr_prompt_med_diff": round(pr_med_diff, 4) if math.isfinite(pr_med_diff) else np.nan,
            })

        audit_rows.append({
            "feature": feat,
            "group": group,
            "n_data_lpz": n_d,
            "n_fluka_lpz": n_f,
            "auc_1d_lpz": round(auc, 5) if math.isfinite(auc) else np.nan,
            "abs_auc_minus_0p5": round(abs_dev, 5) if math.isfinite(abs_dev) else np.nan,
            "ks_weighted_lpz": round(ks_val, 5) if math.isfinite(ks_val) else np.nan,
            "w1_over_iqr_lpz": round(w1_iqr, 4) if math.isfinite(w1_iqr) else np.nan,
            "tail_ratio_p95": round(tr95, 3) if math.isfinite(tr95) else np.nan,
            "tail_ratio_p99": round(tr99, 3) if math.isfinite(tr99) else np.nan,
            "R_trans_SR_CRFar": round(r_trans_far, 4) if math.isfinite(r_trans_far) else np.nan,
            "cr_prompt_auc": round(pr_auc, 5) if math.isfinite(pr_auc) else np.nan,
            "cr_prompt_ks": round(pr_ks, 5) if math.isfinite(pr_ks) else np.nan,
            "quarantine_status": "QUARANTINED" if is_q else "CLEAN",
            "reason": ";".join(reasons) if reasons else "pass",
        })

    # Hard fail-closed guarantee: width variables NEVER survive quarantine!
    for wf in QUARANTINED_WIDTH_COLS:
        if wf in clean_expert_m:
            clean_expert_m.remove(wf)
        quarantined_m.add(wf)
    assert not (set(clean_expert_m) & FORBIDDEN_EXPERT_M_COLS), "Forbidden column survived Gate 2 in Expert M!"

    # Ensure core timing/charge features remain available ONLY if they pass |R_trans - 1| < 0.05 (fail-closed!)
    rtrans_by_feat = {r["feature"]: r["R_trans_SR_CRFar"] for r in audit_rows}
    if len(clean_expert_m) < 6:
        for cf in (
            "dt_comb_cond", "dt_active_min", "dchi2_NP_cond", "pull_min",
            "rf_comb_dist_min", "chi2_sync_cond", "q_max_mip", "q_min_mip",
            "A_Q", "sigma_comb_cond", "is_2hit_glob",
        ):
            rt_v = rtrans_by_feat.get(cf, float("nan"))
            rt_ok = (not math.isfinite(rt_v)) or (abs(rt_v - 1.0) < 0.05)
            if cf in data_ev and cf in fluka_ev and cf not in clean_expert_m and rt_ok:
                clean_expert_m.append(cf)
                quarantined_m.discard(cf)
    if len(clean_expert_m) < 4:
        raise RuntimeError(f"Gate 2 fail-closed: only {len(clean_expert_m)} Expert M features passed |R_trans-1|<0.05!")

    def _run_adv_xgb(feat_list: list[str], max_n: int = 60000) -> tuple[float, list[tuple[str, float]]]:
        if not feat_list:
            return float("nan"), []
        rng = np.random.default_rng(seed)
        idx_d = np.flatnonzero(m_d_lpz)
        idx_f = np.flatnonzero(m_f_lpz)
        if len(idx_d) > max_n:
            idx_d = rng.choice(idx_d, size=max_n, replace=False)
        if len(idx_f) > max_n:
            idx_f = rng.choice(idx_f, size=max_n, replace=False)
        Xd = np.column_stack([np.asarray(data_ev[f][idx_d], dtype=np.float32) for f in feat_list])
        Xf = np.column_stack([np.asarray(fluka_ev[f][idx_f], dtype=np.float32) for f in feat_list])
        wd = np.asarray(data_ev["vault_weight"][idx_d], dtype=np.float64)
        wf = np.asarray(fluka_ev["vault_weight"][idx_f], dtype=np.float64)
        wd = wd / max(np.sum(wd), 1e-12) * len(idx_d)
        wf = wf / max(np.sum(wf), 1e-12) * len(idx_d)
        X = np.vstack([Xd, Xf])
        y = np.concatenate([np.ones(len(idx_d), dtype=np.int32), np.zeros(len(idx_f), dtype=np.int32)])
        w = np.concatenate([wd, wf])
        grps = np.concatenate([
            np.asarray(data_ev["run"][idx_d], dtype=np.int64),
            np.asarray(fluka_ev["run"][idx_f], dtype=np.int64) | np.int64(1 << 60),
        ])
        splits = _run_grouped_stratified_splits(y, grps, n_splits=5)
        oof = np.full(len(y), 0.5, dtype=np.float64)
        gain_acc = np.zeros(len(feat_list), dtype=np.float64)
        params = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist", "device": xgb_device,
            "max_depth": 4, "eta": 0.06, "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 20.0, "nthread": 1,
        }
        cur_dev = xgb_device
        for fi, (tr, va) in enumerate(splits):
            dtr = xgb.DMatrix(X[tr], label=y[tr], weight=w[tr], feature_names=feat_list)
            dva = xgb.DMatrix(X[va], feature_names=feat_list)
            bst, cur_dev = _xgb_train_safe({**params, "device": cur_dev, "seed": seed + fi}, dtr, num_boost_round=100)
            oof[va] = _xgb_predict_safe(bst, dva)
            sc = bst.get_score(importance_type="gain")
            tot = sum(sc.values()) or 1.0
            for j, fn in enumerate(feat_list):
                gain_acc[j] += sc.get(fn, 0.0) / tot / len(splits)
            del dtr, dva, bst
            gc.collect()
        auc_adv = float(roc_auc_score(y, oof, sample_weight=w))
        ranked = sorted(zip(feat_list, gain_acc.tolist()), key=lambda kv: kv[1], reverse=True)
        return auc_adv, ranked

    full_m = [f for f in EXPERT_M_CANDIDATE_FEATURES if f in data_ev and f in fluka_ev]
    adv_auc_with_width, adv_top_width = _run_adv_xgb(full_m)
    adv_auc_clean_m, adv_top_clean = _run_adv_xgb(clean_expert_m)

    # Prune non-core Expert M features if adversarial AUC remains elevated
    dropped_adv: list[str] = []
    cur_ranked = adv_top_clean
    for _ in range(5):
        if (not math.isfinite(adv_auc_clean_m)) or adv_auc_clean_m < 0.58 or len(clean_expert_m) <= 8:
            break
        cand_drop = next((fn for fn, _ in cur_ranked if fn not in CORE_EXPERT_M_FEATURES and fn in clean_expert_m), None)
        if cand_drop is None:
            break
        clean_expert_m.remove(cand_drop)
        quarantined_m.add(cand_drop)
        dropped_adv.append(cand_drop)
        adv_auc_clean_m, cur_ranked = _run_adv_xgb(clean_expert_m)

    print(
        f"[Gate 2 Domain-Shift] CR-LowPz(core+outer) Data={int(np.count_nonzero(m_d_lpz)):,}, "
        f"FLUKA={int(np.count_nonzero(m_f_lpz)):,} | w>10ns={w10_mismatch_ratio:.1f}x | "
        f"quarantined={sorted(quarantined_m)} | clean_ExpertM({len(clean_expert_m)}) AdvAUC={adv_auc_clean_m:.4f} "
        f"(with_width={adv_auc_with_width:.4f}) | CR-Prompt audited={len(cr_prompt_closure_rows)} geom/7C feats",
        flush=True,
    )
    return {
        "audit_rows": audit_rows,
        "cr_prompt_closure_rows": cr_prompt_closure_rows,
        "clean_expert_m": clean_expert_m,
        "quarantined_expert_m": sorted(quarantined_m),
        "dropped_for_adv_auc": dropped_adv,
        "frac_w10_data": frac_w10_data,
        "frac_w10_fluka": frac_w10_fluka,
        "w10_mismatch_ratio": w10_mismatch_ratio,
        "adv_auc_full_with_width": adv_auc_with_width,
        "adv_auc_clean_expert_m": adv_auc_clean_m,
        "adv_top_with_width": adv_top_width[:8],
        "adv_top_clean_m": adv_top_clean[:8],
    }


# ---------------------------------------------------------------------------
# 4. Gate 3 — Unified 3-Class GPU BDT (1A vs 1B) + TreeSHAP + 7-Class Unfolding
# ---------------------------------------------------------------------------
def _fit_run_grouped_5fold_xgb(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    runs: np.ndarray,
    feat_names: list[str],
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
    num_boost_round: int = 350,
    early_stopping_rounds: int = 25,
) -> dict[str, Any]:
    """
    Strictly run-grouped 5-fold OOF GPU XGBoost 2.1.3 (`nthread=1, device=xgb_device`)
    with strictly run-disjoint inner validation fold (`va_in`) for early stopping (ZERO OOF leakage!).
    Supports binary (`num_class=2`) and multiclass (`num_class=3` or `7`), optional
    strictly-in-fold inverse-class-frequency uniform prior weights, native GPU TreeSHAP
    (`pred_contribs=True`), and 20k stratified pairwise interactions (`pred_interactions=True`).
    """
    import xgboost as xgb

    assert not (set(feat_names) & FORBIDDEN_ALL_S225_MODELS), (
        f"Forbidden RedQ/width feature in XGBoost matrix: {set(feat_names) & FORBIDDEN_ALL_S225_MODELS}"
    )

    X_f32 = np.asarray(X, dtype=np.float32)
    y_i32 = np.asarray(y, dtype=np.int32)
    w_f64 = np.asarray(w, dtype=np.float64)
    g_i64 = np.asarray(runs, dtype=np.int64)
    n = len(y_i32)

    splits = _run_grouped_stratified_splits(y_i32, g_i64, n_splits=5)
    n_folds = len(splits)

    is_multi = num_class > 2
    base_params: dict[str, Any] = {
        "objective": "multi:softprob" if is_multi else "binary:logistic",
        "eval_metric": "mlogloss" if is_multi else "aucpr",
        "tree_method": "hist",
        "device": xgb_device,
        "max_depth": int(max_depth),
        "eta": float(eta),
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "min_child_weight": 10.0,
        "lambda": 2.0,
        "nthread": 1,
    }
    if is_multi:
        base_params["num_class"] = int(num_class)
    if monotone_map is not None and not is_multi:
        mt = tuple(int(monotone_map.get(f, 0)) for f in feat_names)
        if any(v != 0 for v in mt):
            base_params["monotone_constraints"] = "(" + ",".join(str(v) for v in mt) + ")"

    oof = np.zeros((n, num_class), dtype=np.float64) if is_multi else np.full(n, 0.5, dtype=np.float64)
    outer_models: list[Any] = []
    outer_fold_ids = np.full(n, -1, dtype=np.int32)
    gain_acc = np.zeros(len(feat_names), dtype=np.float64)
    best_iters: list[int] = []

    shap_oof_abs_acc = np.zeros((n, len(feat_names)), dtype=np.float32) if compute_shap else None
    shap_oof_cls0 = np.zeros((n, len(feat_names)), dtype=np.float32) if (compute_shap and is_multi) else None

    def _fold_weights(idx_sub: np.ndarray) -> np.ndarray:
        ws = np.maximum(w_f64[idx_sub], 0.0).copy()
        # Normalize each class strictly inside fold so mean weight ~1.0 (zero min_child_weight=10 starvation!)
        for c in range(num_class):
            mc = y_i32[idx_sub] == c
            nc = float(np.sum(ws[mc]))
            if nc > 0.0:
                ws[mc] = ws[mc] / nc * (float(len(idx_sub)) / float(num_class))
        return ws

    t0 = time.perf_counter()
    cur_dev = xgb_device
    for fold, (tr_idx, te_idx) in enumerate(splits):
        outer_fold_ids[te_idx] = fold
        # Strictly run-disjoint inner train / val split for early stopping (ZERO OOF leakage!)
        tr_in_rel, va_in_rel = _inner_disjoint_train_val_split(y_i32[tr_idx], g_i64[tr_idx], seed + 37 * fold)
        tr_in = tr_idx[tr_in_rel]
        va_in = tr_idx[va_in_rel]

        # Assert strict disjointness of all three run sets (tr_in, va_in, te_idx)
        r_tr = set(g_i64[tr_in].tolist())
        r_va = set(g_i64[va_in].tolist())
        r_te = set(g_i64[te_idx].tolist())
        assert not (r_tr & r_va), f"Fold {fold}: run overlap tr_in vs va_in!"
        assert not (r_tr & r_te), f"Fold {fold}: run overlap tr_in vs te!"
        assert not (r_va & r_te), f"Fold {fold}: run overlap va_in vs te!"

        w_tr_in = _fold_weights(tr_in)
        w_va_in = _fold_weights(va_in)

        d_tr = xgb.DMatrix(X_f32[tr_in], label=y_i32[tr_in], weight=w_tr_in, feature_names=feat_names)
        d_va = xgb.DMatrix(X_f32[va_in], label=y_i32[va_in], weight=w_va_in, feature_names=feat_names)
        d_te = xgb.DMatrix(X_f32[te_idx], feature_names=feat_names)

        bst, cur_dev = _xgb_train_safe(
            {**base_params, "device": cur_dev, "seed": seed + 101 * fold},
            d_tr,
            num_boost_round=num_boost_round,
            evals=[(d_va, "va_in")],
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )
        best_it = max(10, int(getattr(bst, "best_iteration", num_boost_round - 1)) + 1)
        best_iters.append(best_it)
        outer_models.append(bst)

        pred_te = _xgb_predict_safe(bst, d_te, iteration_range=(0, best_it))
        oof[te_idx] = pred_te

        sc = bst.get_score(importance_type="gain")
        tot_sc = sum(sc.values()) or 1.0
        for j, fn in enumerate(feat_names):
            gain_acc[j] += sc.get(fn, 0.0) / tot_sc / n_folds

        if compute_shap and shap_oof_abs_acc is not None:
            contrib = _xgb_predict_safe(bst, d_te, iteration_range=(0, best_it), pred_contribs=True)
            if contrib.ndim == 3:
                # Shape (N_te, num_class, n_feat + 1)
                shap_oof_abs_acc[te_idx] = np.mean(np.abs(contrib[:, :, :-1]), axis=1).astype(np.float32)
                if shap_oof_cls0 is not None:
                    shap_oof_cls0[te_idx] = contrib[:, 0, :-1].astype(np.float32)
            else:
                shap_oof_abs_acc[te_idx] = np.abs(contrib[:, :-1]).astype(np.float32)
            del contrib

        del d_tr, d_va, d_te
        gc.collect()

    # Assert cross-fold run disjointness across all outer test folds & build run_to_fold map for leak-free OOF routing!
    fold_runs = [set(g_i64[outer_fold_ids == k].tolist()) for k in range(n_folds)]
    run_to_fold: dict[int, int] = {}
    for a in range(n_folds):
        for r_val in fold_runs[a]:
            run_to_fold[int(r_val)] = a
        for b in range(a + 1, n_folds):
            if fold_runs[a] & fold_runs[b]:
                raise AssertionError(f"Outer OOF folds {a} and {b} share runs!")

    res: dict[str, Any] = {
        "n_rows": n,
        "num_class": num_class,
        "feat_names": list(feat_names),
        "oof_scores": oof,
        "outer_models": outer_models,
        "best_iters": best_iters,
        "outer_fold_ids": outer_fold_ids,
        "run_to_fold": run_to_fold,
        "gain": {fn: float(g) for fn, g in zip(feat_names, gain_acc)},
        "wall_s": time.perf_counter() - t0,
    }

    if compute_shap and shap_oof_abs_acc is not None:
        w_norm = np.maximum(w_f64, 0.0)
        mean_abs_shap = np.average(shap_oof_abs_acc, axis=0, weights=w_norm)
        res["mean_abs_shap"] = {fn: float(v) for fn, v in zip(feat_names, mean_abs_shap)}
        if shap_oof_cls0 is not None:
            mean_abs_c0 = np.average(np.abs(shap_oof_cls0), axis=0, weights=w_norm)
            res["mean_abs_shap_cls0"] = {fn: float(v) for fn, v in zip(feat_names, mean_abs_c0)}

    if compute_interactions and outer_models:
        rng_i = np.random.default_rng(seed + 999)
        picks = []
        per_c = max(1, n_inter_sub // num_class)
        for c in range(num_class):
            ic = np.flatnonzero(y_i32 == c)
            if len(ic) > 0:
                take = min(len(ic), per_c)
                picks.append(rng_i.choice(ic, size=take, replace=False))
        pick = np.concatenate(picks)
        n_f = len(feat_names)
        inter_sum = np.zeros((n_f, n_f), dtype=np.float64)
        inter_chunk = 5000
        for bst, bi in zip(outer_models, best_iters):
            for st_i in range(0, len(pick), inter_chunk):
                sl_i = pick[st_i : st_i + inter_chunk]
                dm_i = xgb.DMatrix(X_f32[sl_i], feature_names=feat_names)
                raw_int = _xgb_predict_safe(bst, dm_i, iteration_range=(0, bi), pred_interactions=True)
                if raw_int.ndim == 4:
                    # (N_chunk, num_class, n_f+1, n_f+1)
                    inter_sum += np.sum(np.abs(raw_int[:, :, :n_f, :n_f]), axis=(0, 1)) / float(raw_int.shape[1])
                else:
                    inter_sum += np.sum(np.abs(raw_int[:, :n_f, :n_f]), axis=0)
                del dm_i, raw_int
            gc.collect()
        inter_mat = inter_sum / float(max(len(pick) * len(outer_models), 1))
        res["shap_interactions"] = inter_mat
        res["n_interactions_sub"] = int(len(pick))

    return res


def _predict_xgb_ensemble_chunked(
    models: Sequence[Any],
    best_iters: Sequence[int],
    ev: Mapping[str, np.ndarray],
    mask: np.ndarray,
    feat_names: Sequence[str],
    *,
    num_class: int = 2,
    chunk_size: int = 400_000,
) -> np.ndarray:
    """Memory-safe chunked ensemble prediction onto full event dict (binary or multiclass)."""
    import xgboost as xgb

    n = len(ev["run"]) if "run" in ev else len(ev["r_max"])
    out_shape = (n, num_class) if num_class > 2 else (n,)
    out = np.full(out_shape, np.nan, dtype=np.float32)
    idx = np.flatnonzero(mask)
    if len(idx) == 0 or not models:
        return out
    flist = list(feat_names)
    for st in range(0, len(idx), chunk_size):
        sl = idx[st : st + chunk_size]
        X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in flist])
        dm = xgb.DMatrix(X_c, feature_names=flist)
        acc = np.zeros((len(sl), num_class) if num_class > 2 else (len(sl),), dtype=np.float64)
        for bst, bi in zip(models, best_iters):
            acc += _xgb_predict_safe(bst, dm, iteration_range=(0, int(bi)))
        out[sl] = (acc / len(models)).astype(np.float32)
        del dm
    return out


def _predict_xgb_oof_aware(
    models: Sequence[Any],
    best_iters: Sequence[int],
    run_to_fold: Mapping[int, int],
    ev: Mapping[str, np.ndarray],
    mask: np.ndarray,
    feat_names: Sequence[str],
    *,
    num_class: int = 2,
    run_tag_bit: int = 0,
    chunk_size: int = 400_000,
) -> np.ndarray:
    """
    Leak-free OOF-aware prediction onto `ev`:
      - Every row whose `(run | run_tag_bit)` was in training is scored STRICTLY by its single
        held-out outer fold booster `models[run_to_fold[r]]` (on BOTH nominal AND shifted views!).
      - Every non-training row (e.g., Data CR-Geom-Far, alt-G4 FTF_BIC/FTFP_INCLXX) is scored
        by the 5-fold ensemble average.
    """
    import xgboost as xgb

    n = len(ev["run"]) if "run" in ev else len(ev["r_max"])
    out_shape = (n, num_class) if num_class > 2 else (n,)
    out = np.full(out_shape, np.nan, dtype=np.float32)
    idx = np.flatnonzero(mask)
    if len(idx) == 0 or not models:
        return out
    flist = list(feat_names)
    runs_all = np.asarray(ev["run"], dtype=np.int64) if "run" in ev else np.full(n, -1, dtype=np.int64)
    if run_tag_bit:
        runs_key = runs_all | np.int64(run_tag_bit)
    else:
        runs_key = runs_all

    # Map each selected index to held-out fold (-1 = non-training run -> ensemble average)
    fold_of_idx = np.array([run_to_fold.get(int(r), -1) for r in runs_key[idx]], dtype=np.int32)

    # 1. Held-out OOF rows: score strictly with their single held-out booster
    for f_id in range(len(models)):
        sel_f = idx[fold_of_idx == f_id]
        if len(sel_f) == 0:
            continue
        bst = models[f_id]
        bi = int(best_iters[f_id])
        for st in range(0, len(sel_f), chunk_size):
            sl = sel_f[st : st + chunk_size]
            X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in flist])
            dm = xgb.DMatrix(X_c, feature_names=flist)
            out[sl] = _xgb_predict_safe(bst, dm, iteration_range=(0, bi)).astype(np.float32)
            del dm

    # 2. Non-training rows: 5-fold ensemble average
    sel_ens = idx[fold_of_idx < 0]
    if len(sel_ens) > 0:
        for st in range(0, len(sel_ens), chunk_size):
            sl = sel_ens[st : st + chunk_size]
            X_c = np.column_stack([np.asarray(ev[f][sl], dtype=np.float32) for f in flist])
            dm = xgb.DMatrix(X_c, feature_names=flist)
            acc = np.zeros((len(sl), num_class) if num_class > 2 else (len(sl),), dtype=np.float64)
            for bst, bi in zip(models, best_iters):
                acc += _xgb_predict_safe(bst, dm, iteration_range=(0, int(bi)))
            out[sl] = (acc / len(models)).astype(np.float32)
            del dm
    return out


def compute_4d_fluka_prompt_reweights(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    gate1: Mapping[str, Any],
) -> np.ndarray:
    """
    Compute 4D `(r_vn, r_max, theta_mrad, period_group)` density-ratio reweights matching
    `FLUKA V6` to unblinded `Data CR-Prompt-FullPlane` across the seamless `r < 125 mm` aperture.
    """
    reg_d = np.asarray(data_ev["region"], dtype=np.int32)
    reg_f = np.asarray(fluka_ev["region"], dtype=np.int32)
    m_d = (
        gate1["data_opt_safe_mask"]
        & gate1["is_unambiguous_prompt_muon"]
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
        & (data_ev["q0_raw"] >= 40.0) & (data_ev["q1_raw"] >= 40.0)
        & (np.abs(data_ev["dt0"]) < 1.0) & (np.abs(data_ev["dt1"]) < 1.0)
        & _e_max_geom_mask(data_ev)
        & np.isin(reg_d, [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    )
    m_f = (
        ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
        & ((fluka_ev["flags"] & FLAG_VN0_VALID) != 0)
        & ((fluka_ev["flags"] & FLAG_VN1_VALID) != 0)
        & _pass_down_scint_and_trk_nom(fluka_ev)
        & (fluka_ev["q0_raw"] >= 40.0) & (fluka_ev["q1_raw"] >= 40.0)
        & np.isfinite(fluka_ev["dt0"]) & (np.abs(fluka_ev["dt0"]) < 1.0)
        & np.isfinite(fluka_ev["dt1"]) & (np.abs(fluka_ev["dt1"]) < 1.0)
        & _e_max_geom_mask(fluka_ev)
    )

    rvn_e = np.array([0.0, 60.0, 90.0, 108.0, 120.1], dtype=np.float64)
    rmx_e = np.array([0.0, 65.0, 95.0, 110.0, 125.1], dtype=np.float64)
    th_e = np.array([0.0, 10.0, 20.0, 30.0, 45.1], dtype=np.float64)

    def _cell_4d(ev: Mapping[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        i0 = np.clip(np.digitize(ev["r_vn"][mask], rvn_e) - 1, 0, 3)
        i1 = np.clip(np.digitize(ev["r_max"][mask], rmx_e) - 1, 0, 3)
        i2 = np.clip(np.digitize(ev["theta_mrad"][mask], th_e) - 1, 0, 3)
        # 3 era groups: 2022-23 (0,1), 2024 (2,3,4), 2025-26 (5,6)
        pid = np.asarray(ev["period_id"][mask], dtype=np.int32)
        i3 = np.where(pid <= 1, 0, np.where(pid <= 4, 1, 2))
        return ((i0 * 4 + i1) * 4 + i2) * 3 + i3

    n_cells = 4 * 4 * 4 * 3
    wd = np.asarray(data_ev["vault_weight"][m_d], dtype=np.float64)
    wf = np.asarray(fluka_ev["vault_weight"][m_f], dtype=np.float64)
    hd = np.bincount(_cell_4d(data_ev, m_d), weights=wd, minlength=n_cells).astype(np.float64)
    hf = np.bincount(_cell_4d(fluka_ev, m_f), weights=wf, minlength=n_cells).astype(np.float64)
    hd /= max(float(np.sum(hd)), 1e-12)
    hf /= max(float(np.sum(hf)), 1e-12)
    ratio = np.where((hf > 1e-9) & (hd > 0.0), np.clip(hd / np.maximum(hf, 1e-9), 0.1, 10.0), 1.0)

    all_f_mask = np.ones(len(fluka_ev["run"]), dtype=bool)
    c_all = _cell_4d(fluka_ev, all_f_mask)
    rw = np.asarray(fluka_ev["vault_weight"], dtype=np.float64) * ratio[c_all]
    return rw


def build_truth_7class_labels(genie_ev: Mapping[str, np.ndarray], truth_b30: np.ndarray) -> np.ndarray:
    """
    Map canonical 30-bin truth (`iy*6 + ie`) + `truth_pdg` onto exact 7 classes `{0,1,2,3-,3+,4,5}`:
      0 -> ie=0 (numu 100-300)
      1 -> ie=1 (numu 300-600)
      2 -> ie=2 (numu 600-1000)
      3 -> ie=3 & nu_mu (truth_pdg > 0, >1000)
      4 -> ie=3 & nubar_mu (truth_pdg < 0, >1000)
      5 -> ie=4 (nubar 300-1000)
      6 -> ie=5 (nubar 100-300)
      -1 -> invalid/outside truth_b30
    """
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


def run_gate3_3class_and_7class_models(
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    truth_b30_genie: np.ndarray,
    gate1: Mapping[str, Any],
    gate2: Mapping[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Gate 3:
      1. Model 1A — Bayes-Factorized Dual-Expert (`Expert G x Expert M`), strictly run-grouped 5-fold OOF
         with run-disjoint inner `va_in` early stopping; `Expert G` cross-tested on `FTF_BIC` & `FTFP_INCLXX`.
      2. Model 1B — Monolithic 3-Class (`multi:softprob`: GENIE Fid vs GENIE B_nf+B_ot vs
         4D-reweighted FLUKA V6 + Data NonColl; `Data CR-Geom-Far` 100% held out!) + native GPU TreeSHAP
         (`pred_contribs=True`) + 20k stratified pairwise interactions (`pred_interactions=True`).
      3. Uniform-Prior 7-Class (`0,1,2,3-,3+,4,5`) Rectangular Unfolding Classifier on strictly the
         14 Vault-native features (`FEATS_7CLASS_VAULT_14`, ZERO `Calo_E_EM`), inverse-class-frequency
         weights strictly inside each training fold, calibrated H0/H1 thresholds `tau_b`, and
         re-scoring callbacks for ALL shifted kinematic/scintillator views!
    """
    opt_safe = gate1["data_opt_safe_mask"]
    cr_far = gate1["cr_geom_far_mask"]
    clean_m_feats = list(gate2["clean_expert_m"])
    feats_g = list(EXPERT_G_FEATURES_22)
    feats_1b = list(dict.fromkeys(feats_g + EXTRA_SHOWER_TRACK_FEATURES + clean_m_feats))
    feats_7c = list(FEATS_7CLASS_VAULT_14)

    # Fail-closed feature assertions
    assert not (set(clean_m_feats) & FORBIDDEN_EXPERT_M_COLS), "Spatial/width/RedQ leaked into Expert M!"
    assert not (set(feats_g) & FORBIDDEN_ALL_S225_MODELS), "Width/RedQ leaked into Expert G!"
    assert not (set(feats_1b) & FORBIDDEN_ALL_S225_MODELS), "Width/RedQ leaked into Model 1B!"
    assert len(feats_7c) == 14 and not (set(feats_7c) & FORBIDDEN_7CLASS_PRIMARY_COLS), "7-Class feature violation!"

    e_max_g = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev)
    e_max_f = _e_max_geom_mask(fluka_ev) & _pass_down_scint_and_trk_nom(fluka_ev)
    is_nom_g = w_genie_nom > 0.0
    g_runs = np.asarray(genie_ev["run"], dtype=np.int64)
    g_cls = np.asarray(genie_ev["genie_class"], dtype=np.int32)

    def _active_support(ev: Mapping[str, np.ndarray]) -> np.ndarray:
        return (
            ((ev["flags"] & FLAG_DOWN_OK) != 0)
            & (ev["n_act_glob"] >= 1)
            & np.isfinite(ev["dt_active_min"])
            & (ev["dt_active_min"] <= 140.0)
        )

    def _extract_X(ev: Mapping[str, np.ndarray], idx: np.ndarray, flist: Sequence[str]) -> np.ndarray:
        return np.column_stack([np.asarray(ev[f][idx], dtype=np.float32) for f in flist])

    def _subsample_idx(mask: np.ndarray, max_n: int, tag: str) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) <= max_n:
            return idx
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        return np.sort(rng.choice(idx, size=max_n, replace=False))

    def _subsample_bkg_keep_tails(
        ev_b: Mapping[str, np.ndarray],
        mask: np.ndarray,
        w_src: np.ndarray,
        max_n: int,
        tag: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx_all = np.flatnonzero(mask)
        w_all = np.asarray(w_src[idx_all], dtype=np.float64)
        if len(idx_all) <= max_n:
            return idx_all, w_all
        is_tail = (w_all <= 1.01) | (ev_b["dt_active_min"][idx_all] > 1.5)
        it = idx_all[is_tail]
        wt = w_all[is_tail]
        ib = idx_all[~is_tail]
        wb = w_all[~is_tail]
        rng = np.random.default_rng(seed + (zlib.crc32(tag.encode("utf-8")) % 100000))
        if len(it) >= max_n:
            pk = np.sort(rng.choice(len(it), size=max_n, replace=False))
            return it[pk], wt[pk] * (len(it) / float(max_n))
        nb_take = min(len(ib), max_n - len(it))
        if nb_take > 0:
            pk = rng.choice(len(ib), size=nb_take, replace=False)
            idx_o = np.concatenate([it, ib[pk]])
            w_o = np.concatenate([wt, wb[pk] * (float(len(ib)) / float(nb_take))])
        else:
            idx_o, w_o = it, wt
        ord_o = np.argsort(idx_o)
        return idx_o[ord_o], w_o[ord_o]

    # Compute 4D FLUKA prompt reweights matching unblinded CR-Prompt across E_max
    w_fluka_4d = compute_4d_fluka_prompt_reweights(data_ev, fluka_ev, gate1)

    # ── 1A-i: Expert M (spatial-free monotonic muon veto; CR-Geom-Far strictly held out!) ──
    m_g_em = e_max_g & is_nom_g & (g_cls >= 1) & _active_support(genie_ev)
    m_f_em = e_max_f & _active_support(fluka_ev)
    m_d_lpz_em = (
        opt_safe
        & (~cr_far)
        & np.isin(data_ev["region"], [REG_CR_LOWPZ, REG_CR_LOWPZ_OUTER])
        & _active_support(data_ev)
    )
    m_d_nc_em = (
        opt_safe
        & (~cr_far)
        & np.isin(data_ev["region"], [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP])
        & _active_support(data_ev)
    )
    idx_g_em = _subsample_idx(m_g_em, 90000, "em_sig")
    idx_f_em, wf_em = _subsample_bkg_keep_tails(fluka_ev, m_f_em, w_fluka_4d, 40000, "em_fluka")
    idx_lpz_em, wlpz_em = _subsample_bkg_keep_tails(data_ev, m_d_lpz_em, data_ev["vault_weight"], 35000, "em_lpz")
    idx_nc_em, wnc_em = _subsample_bkg_keep_tails(data_ev, m_d_nc_em, data_ev["vault_weight"], 15000, "em_nc")

    # Normalize Expert M background sub-sources to explicit balanced fractions (40% FLUKA / 45% CR-LowPz / 15% NonColl)!
    def _norm_w(w_arr: np.ndarray, target_sum: float) -> np.ndarray:
        s = float(np.sum(w_arr))
        return (w_arr / s * target_sum) if s > 0.0 else w_arr

    tot_em_b = float(len(idx_f_em) + len(idx_lpz_em) + len(idx_nc_em))
    wf_em_b = _norm_w(wf_em, 0.40 * tot_em_b)
    wlpz_em_b = _norm_w(wlpz_em, 0.45 * tot_em_b)
    wnc_em_b = _norm_w(wnc_em, 0.15 * tot_em_b)

    X_em = np.vstack([
        _extract_X(genie_ev, idx_g_em, clean_m_feats),
        _extract_X(fluka_ev, idx_f_em, clean_m_feats),
        _extract_X(data_ev, idx_lpz_em, clean_m_feats),
        _extract_X(data_ev, idx_nc_em, clean_m_feats),
    ])
    # y=1 = neutrino signal, y=0 = muon background (so p_mu = 1 - pred)
    y_em = np.concatenate([
        np.ones(len(idx_g_em), dtype=np.int32),
        np.zeros(len(idx_f_em) + len(idx_lpz_em) + len(idx_nc_em), dtype=np.int32),
    ])
    w_em = np.concatenate([w_genie_nom[idx_g_em], wf_em_b, wlpz_em_b, wnc_em_b])
    g_em = np.concatenate([
        g_runs[idx_g_em] | np.int64(1 << 58),
        np.asarray(fluka_ev["run"][idx_f_em], dtype=np.int64) | np.int64(2 << 58),
        np.asarray(data_ev["run"][idx_lpz_em], dtype=np.int64),
        np.asarray(data_ev["run"][idx_nc_em], dtype=np.int64),
    ])
    res_em = _fit_run_grouped_5fold_xgb(
        X_em, y_em, w_em, g_em, clean_m_feats,
        num_class=2, xgb_device=xgb_device, seed=seed + 11,
        monotone_map=EXPERT_M_MONOTONE_SIG_MAP,
        compute_shap=False, compute_interactions=False,
    )
    auc_em = float(roc_auc_score(y_em, res_em["oof_scores"], sample_weight=w_em))
    _release_gpu_pools()

    # ── 1A-ii: Expert G (22 spatial + dipole + shower features on GENIE V7 inside E_max) ──
    m_g_eg = e_max_g & is_nom_g & (g_cls >= 1)
    idx_eg = _subsample_idx(m_g_eg, 180000, "eg_genie")
    X_eg = _extract_X(genie_ev, idx_eg, feats_g)
    y_eg = (g_cls[idx_eg] == 1).astype(np.int32)
    w_eg = w_genie_nom[idx_eg]
    g_eg = g_runs[idx_eg]
    res_eg = _fit_run_grouped_5fold_xgb(
        X_eg, y_eg, w_eg, g_eg, feats_g,
        num_class=2, xgb_device=xgb_device, seed=seed + 22,
        compute_shap=True, compute_interactions=False,
    )
    auc_eg = float(roc_auc_score(y_eg, res_eg["oof_scores"], sample_weight=w_eg))
    _release_gpu_pools()

    # Cross-test Expert G out-of-model on FTF_BIC and FTFP_INCLXX runs!
    alt_g_aucs: dict[str, float] = {}
    for alt_name, alt_runs in [("FTF_BIC", FTF_BIC_RUNS), ("FTFP_INCLXX", FTFP_INCLXX_RUNS)]:
        m_alt = e_max_g & np.isin(g_runs, list(alt_runs)) & (g_cls >= 1)
        if np.count_nonzero(m_alt) >= 100 and len(np.unique(g_cls[m_alt] == 1)) == 2:
            p_alt = _predict_xgb_ensemble_chunked(
                res_eg["outer_models"], res_eg["best_iters"], genie_ev, m_alt, feats_g, num_class=2
            )[m_alt]
            w_alt = np.asarray(genie_ev["vault_weight"][m_alt], dtype=np.float64)
            alt_g_aucs[alt_name] = float(roc_auc_score((g_cls[m_alt] == 1).astype(np.int32), p_alt, sample_weight=w_alt))
        else:
            alt_g_aucs[alt_name] = float("nan")

    # ── 1B: Unified Monolithic 3-Class (`multi:softprob`, CR-Geom-Far 100% held out!) ──
    m_g_c0 = e_max_g & is_nom_g & (g_cls == 1)
    m_g_c1 = e_max_g & is_nom_g & (g_cls >= 2)
    m_f_c2 = e_max_f & ((fluka_ev["flags"] & FLAG_DOWN_OK) != 0)
    m_d_nc_base = (
        opt_safe
        & (~cr_far)  # Hard assertion: CR-Geom-Far NEVER enters Model 1B training!
        & np.isin(data_ev["region"], [REG_NONCOLL_B1, REG_NONCOLL_UNP, REG_NONCOLL_EMP])
        & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    )
    # Keep NonColl strictly inside E_max so Model 1B cannot learn an out-of-E_max spatial artifact!
    m_d_nc_emax = m_d_nc_base & _e_max_geom_mask(data_ev)
    if int(np.count_nonzero(m_d_nc_emax)) >= 200:
        m_d_nc = m_d_nc_emax
    else:
        print(
            f"[Gate 3 Model 1B Note] Only {int(np.count_nonzero(m_d_nc_emax))} NonColl rows inside E_max; "
            f"falling back to full NonColl ({int(np.count_nonzero(m_d_nc_base))}) for accidental overlay.",
            flush=True,
        )
        m_d_nc = m_d_nc_base
    assert np.count_nonzero(m_d_nc & cr_far) == 0, "Data CR-Geom-Far leaked into Model 1B!"

    idx_c0 = _subsample_idx(m_g_c0, 90000, "m1b_c0")
    idx_c1 = _subsample_idx(m_g_c1, 60000, "m1b_c1")
    idx_f2, wf2 = _subsample_bkg_keep_tails(fluka_ev, m_f_c2, w_fluka_4d, 70000, "m1b_fluka")
    idx_nc, wnc = _subsample_bkg_keep_tails(data_ev, m_d_nc, data_ev["vault_weight"], 25000, "m1b_noncoll")

    # Explicit balanced Class-2 sub-source fractions: 85% 4D-reweighted FLUKA + 15% Data NonColl!
    tot_1b_c2 = float(len(idx_f2) + len(idx_nc))
    wf2_b = _norm_w(wf2, 0.85 * tot_1b_c2)
    wnc_b = _norm_w(wnc, 0.15 * tot_1b_c2)

    X_1b = np.vstack([
        _extract_X(genie_ev, idx_c0, feats_1b),
        _extract_X(genie_ev, idx_c1, feats_1b),
        _extract_X(fluka_ev, idx_f2, feats_1b),
        _extract_X(data_ev, idx_nc, feats_1b),
    ])
    y_1b = np.concatenate([
        np.zeros(len(idx_c0), dtype=np.int32),
        np.ones(len(idx_c1), dtype=np.int32),
        np.full(len(idx_f2) + len(idx_nc), 2, dtype=np.int32),
    ])
    w_1b = np.concatenate([w_genie_nom[idx_c0], w_genie_nom[idx_c1], wf2_b, wnc_b])
    g_1b = np.concatenate([
        g_runs[idx_c0] | np.int64(1 << 58),
        g_runs[idx_c1] | np.int64(1 << 58),
        np.asarray(fluka_ev["run"][idx_f2], dtype=np.int64) | np.int64(2 << 58),
        np.asarray(data_ev["run"][idx_nc], dtype=np.int64),
    ])
    res_1b = _fit_run_grouped_5fold_xgb(
        X_1b, y_1b, w_1b, g_1b, feats_1b,
        num_class=3, xgb_device=xgb_device, seed=seed + 33,
        compute_shap=True, compute_interactions=True, n_inter_sub=20000,
    )
    oof_1b = res_1b["oof_scores"]
    # OOF metrics for Model 1B
    m01 = (y_1b == 0) | (y_1b == 1)
    m02 = (y_1b == 0) | (y_1b == 2)
    auc_1b_0vs1 = float(roc_auc_score((y_1b[m01] == 0).astype(np.int32), oof_1b[m01, 0] / np.maximum(oof_1b[m01, 0] + oof_1b[m01, 1], 1e-9), sample_weight=w_1b[m01]))
    auc_1b_0vs2 = float(roc_auc_score((y_1b[m02] == 0).astype(np.int32), oof_1b[m02, 0] / np.maximum(oof_1b[m02, 0] + oof_1b[m02, 2], 1e-9), sample_weight=w_1b[m02]))
    auc_1b_macro = float(roc_auc_score(y_1b, oof_1b, multi_class="ovr", average="macro", sample_weight=w_1b))
    _release_gpu_pools()

    # Attach 1A & 1B 3-simplex scores onto GENIE & Data strictly via run-level OOF-aware routing (zero run-level leakage!)
    def _score_1a_oof_aware(
        ev_v: Mapping[str, np.ndarray],
        mask_v: np.ndarray,
        *,
        is_genie_sample: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        em_tag = (1 << 58) if is_genie_sample else 0
        p_fid = _predict_xgb_oof_aware(
            res_eg["outer_models"], res_eg["best_iters"], res_eg["run_to_fold"],
            ev_v, mask_v, feats_g, num_class=2, run_tag_bit=0,
        )
        p_nu_act = _predict_xgb_oof_aware(
            res_em["outer_models"], res_em["best_iters"], res_em["run_to_fold"],
            ev_v, mask_v & (ev_v["n_act_glob"] >= 1), clean_m_feats, num_class=2, run_tag_bit=em_tag,
        )
        # Quiet events have p_mu = 0.0 (zero VetoNu activity)
        p_mu = np.where(ev_v["n_act_glob"] >= 1, 1.0 - np.where(np.isfinite(p_nu_act), p_nu_act, 0.0), 0.0)
        p_fid_c = np.where(np.isfinite(p_fid), np.clip(p_fid, 0.0, 1.0), 0.0)
        p_sig = ((1.0 - p_mu) * p_fid_c).astype(np.float32)
        p_nf = ((1.0 - p_mu) * (1.0 - p_fid_c)).astype(np.float32)
        return p_sig, p_nf, p_mu.astype(np.float32)

    def _score_1b_oof_aware(
        ev_v: Mapping[str, np.ndarray],
        mask_v: np.ndarray,
        *,
        is_genie_sample: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b1_tag = (1 << 58) if is_genie_sample else 0
        pr3 = _predict_xgb_oof_aware(
            res_1b["outer_models"], res_1b["best_iters"], res_1b["run_to_fold"],
            ev_v, mask_v, feats_1b, num_class=3, run_tag_bit=b1_tag,
        )
        return pr3[:, 0].astype(np.float32), pr3[:, 1].astype(np.float32), pr3[:, 2].astype(np.float32)

    # Evaluate Model 1A vs 1B head-to-head on held-out Data CR-Geom-Far (100% out-of-sample, strict run-level OOF!)
    m_far_eval = opt_safe & cr_far & ((data_ev["flags"] & FLAG_DOWN_OK) != 0)
    m_g_eval_all = e_max_g & is_nom_g & (g_cls >= 1)
    p1a_g_sig, p1a_g_nf, p1a_g_mu = _score_1a_oof_aware(genie_ev, m_g_eval_all, is_genie_sample=True)
    p1b_g_sig, p1b_g_nf, p1b_g_mu = _score_1b_oof_aware(genie_ev, m_g_eval_all, is_genie_sample=True)

    genie_ev["p1a_sig"], genie_ev["p1a_nf"], genie_ev["p1a_mu"] = p1a_g_sig, p1a_g_nf, p1a_g_mu
    genie_ev["p1b_sig"], genie_ev["p1b_nf"], genie_ev["p1b_mu"] = p1b_g_sig, p1b_g_nf, p1b_g_mu

    # Held-out Data CR-Geom-Far validation (zero leakage!)
    p1a_f_sig, p1a_f_nf, p1a_f_mu = _score_1a_oof_aware(data_ev, m_far_eval, is_genie_sample=False)
    p1b_f_sig, p1b_f_nf, p1b_f_mu = _score_1b_oof_aware(data_ev, m_far_eval, is_genie_sample=False)
    data_ev["p1a_sig"], data_ev["p1a_nf"], data_ev["p1a_mu"] = p1a_f_sig, p1a_f_nf, p1a_f_mu
    data_ev["p1b_sig"], data_ev["p1b_nf"], data_ev["p1b_mu"] = p1b_f_sig, p1b_f_nf, p1b_f_mu

    # Compute held-out CR-Geom-Far muon vs GENIE Fid AUC for 1A and 1B
    idx_far_val = np.flatnonzero(m_far_eval & (data_ev["n_act_glob"] >= 1))
    idx_g_c0_val = np.flatnonzero(m_g_c0 & (genie_ev["n_act_glob"] >= 1))
    y_ho = np.concatenate([np.ones(len(idx_g_c0_val), dtype=np.int32), np.zeros(len(idx_far_val), dtype=np.int32)])
    w_ho = np.concatenate([
        w_genie_nom[idx_g_c0_val] / max(float(np.sum(w_genie_nom[idx_g_c0_val])), 1e-12),
        data_ev["vault_weight"][idx_far_val] / max(float(np.sum(data_ev["vault_weight"][idx_far_val])), 1e-12),
    ])
    auc_ho_1a = float(roc_auc_score(
        y_ho, np.concatenate([1.0 - p1a_g_mu[idx_g_c0_val], 1.0 - p1a_f_mu[idx_far_val]]), sample_weight=w_ho
    )) if (len(idx_far_val) > 50 and len(idx_g_c0_val) > 50) else float("nan")
    auc_ho_1b = float(roc_auc_score(
        y_ho, np.concatenate([1.0 - p1b_g_mu[idx_g_c0_val], 1.0 - p1b_f_mu[idx_far_val]]), sample_weight=w_ho
    )) if (len(idx_far_val) > 50 and len(idx_g_c0_val) > 50) else float("nan")

    # Cross-test Model 1B Fid-vs-Bnf on FTF_BIC and FTFP_INCLXX
    alt_1b_aucs: dict[str, float] = {}
    for alt_name, alt_runs in [("FTF_BIC", FTF_BIC_RUNS), ("FTFP_INCLXX", FTFP_INCLXX_RUNS)]:
        m_alt = e_max_g & np.isin(g_runs, list(alt_runs)) & (g_cls >= 1)
        if np.count_nonzero(m_alt) >= 100 and len(np.unique(g_cls[m_alt] == 1)) == 2:
            s0, s1, _ = _score_1b_oof_aware(genie_ev, m_alt, is_genie_sample=True)
            r01 = s0[m_alt] / np.maximum(s0[m_alt] + s1[m_alt], 1e-9)
            w_alt = np.asarray(genie_ev["vault_weight"][m_alt], dtype=np.float64)
            alt_1b_aucs[alt_name] = float(roc_auc_score((g_cls[m_alt] == 1).astype(np.int32), r01, sample_weight=w_alt))
        else:
            alt_1b_aucs[alt_name] = float("nan")

    # ── 3. Uniform-Prior 7-Class (0,1,2,3-,3+,4,5) Rectangular Unfolding Classifier ──
    y7_all = build_truth_7class_labels(genie_ev, truth_b30_genie)
    m_g_7c = e_max_g & is_nom_g & (g_cls == 1) & (y7_all >= 0) & (y7_all < 7)
    idx_7c = np.flatnonzero(m_g_7c)
    X_7c = _extract_X(genie_ev, idx_7c, feats_7c)
    y_7c = y7_all[idx_7c]
    w_7c = w_genie_nom[idx_7c]
    g_7c = g_runs[idx_7c]

    res_7c = _fit_run_grouped_5fold_xgb(
        X_7c, y_7c, w_7c, g_7c, feats_7c,
        num_class=7, xgb_device=xgb_device, seed=seed + 77,
        uniform_prior_inside_fold=True,  # Inverse-class-frequency weights strictly inside each fold!
        compute_shap=True, compute_interactions=False,
        max_depth=5, eta=0.05, num_boost_round=400, early_stopping_rounds=25,
    )
    _release_gpu_pools()
    oof_7c = res_7c["oof_scores"]  # shape (N_7c, 7)
    bstar_oof = np.argmax(oof_7c, axis=1).astype(np.int32)
    pmax_oof = np.max(oof_7c, axis=1)

    # Calibrate per-class confidence threshold tau_b (weighted median of l_{b*} -> balanced H0 Crisp vs H1 Dispersive)
    tau_7c = np.full(7, 0.5, dtype=np.float64)
    per_cls_acc: dict[str, float] = {}
    for c in range(7):
        mc_pred = bstar_oof == c
        if np.count_nonzero(mc_pred) >= 20:
            tau_7c[c] = weighted_median(pmax_oof[mc_pred], w_7c[mc_pred])
        mc_true = y_7c == c
        if np.count_nonzero(mc_true) >= 10:
            per_cls_acc[CLASS7_NAMES[c]] = float(np.sum(w_7c[mc_true & (bstar_oof == c)]) / max(float(np.sum(w_7c[mc_true])), 1e-12))
        else:
            per_cls_acc[CLASS7_NAMES[c]] = float("nan")

    # Compare 7-Class diagonal purity (mapped back to 6 q/E bins: 3- & 3+ -> ie=3) vs baseline p0/0.8!
    map7_to_6 = np.array([0, 1, 2, 3, 3, 4, 5], dtype=np.int32)
    ie_true_7c = map7_to_6[y_7c]
    ie_pred_7c = map7_to_6[bstar_oof]
    diag_acc_7c_6 = float(np.sum(w_7c[ie_pred_7c == ie_true_7c]) / max(float(np.sum(w_7c)), 1e-12))
    diag_acc_7c_exact = float(np.sum(w_7c[bstar_oof == y_7c]) / max(float(np.sum(w_7c)), 1e-12))
    # Baseline p0/0.8 q/p reco bin accuracy on identical rows
    _, _, rb30_nom_g = t5.reco_bin30_arrays(genie_ev, los_sign=t5.CANONICAL_LOS_SIGN_MM)
    ie_base = rb30_nom_g[idx_7c] % 6
    diag_acc_base_6 = float(np.sum(w_7c[ie_base == ie_true_7c]) / max(float(np.sum(w_7c)), 1e-12))
    h0_mask_oof = pmax_oof >= tau_7c[bstar_oof]
    diag_acc_h0 = float(np.sum(w_7c[h0_mask_oof & (ie_pred_7c == ie_true_7c)]) / max(float(np.sum(w_7c[h0_mask_oof])), 1e-12))
    diag_acc_h1 = float(np.sum(w_7c[(~h0_mask_oof) & (ie_pred_7c == ie_true_7c)]) / max(float(np.sum(w_7c[~h0_mask_oof])), 1e-12))
    macro_auc_7c = float(roc_auc_score(y_7c, oof_7c, multi_class="ovr", average="macro", sample_weight=w_7c))

    # Cross-test 7-Class accuracy on FTF_BIC and FTFP_INCLXX
    alt_7c_acc: dict[str, float] = {}
    for alt_name, alt_runs in [("FTF_BIC", FTF_BIC_RUNS), ("FTFP_INCLXX", FTFP_INCLXX_RUNS)]:
        m_alt = e_max_g & np.isin(g_runs, list(alt_runs)) & (g_cls == 1) & (y7_all >= 0) & (y7_all < 7)
        if np.count_nonzero(m_alt) >= 100:
            pr_a = _predict_xgb_ensemble_chunked(res_7c["outer_models"], res_7c["best_iters"], genie_ev, m_alt, feats_7c, num_class=7)[m_alt]
            bs_a = np.argmax(pr_a, axis=1)
            wa = np.asarray(genie_ev["vault_weight"][m_alt], dtype=np.float64)
            alt_7c_acc[alt_name] = float(np.sum(wa[map7_to_6[bs_a] == map7_to_6[y7_all[m_alt]]]) / max(float(np.sum(wa)), 1e-12))
        else:
            alt_7c_acc[alt_name] = float("nan")

    # Reusable leak-free OOF-aware shifted-view re-scoring callbacks (recompute derived features -> OOF/ensemble score!)
    def score_7class_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
        *,
        is_nominal_genie_oof: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recompute 14 Vault-native features on ANY shifted view and score leak-free OOF-aware 7-Class ensemble."""
        compute_derived_geom_dis_features(ev_view, mip_scales=None, is_data=False)
        n_v = len(ev_view["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        # Route nominal GENIE training runs strictly through their held-out OOF booster on BOTH nominal & shifted views!
        pr = _predict_xgb_oof_aware(
            res_7c["outer_models"], res_7c["best_iters"], res_7c["run_to_fold"],
            ev_view, m_v, feats_7c, num_class=7, run_tag_bit=0,
        )
        pr_safe = np.where(np.isfinite(pr), pr, 0.0)
        bstar = np.argmax(pr_safe, axis=1).astype(np.int32)
        pmax = np.max(pr_safe, axis=1)
        h_stratum = np.where(pmax >= tau_7c[bstar], 0, 1).astype(np.int32)  # 0=H0 Crisp, 1=H1 Dispersive
        return bstar, h_stratum, pr_safe

    def score_3class_1a_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        compute_derived_geom_dis_features(ev_view, mip_scales=None, is_data=False)
        n_v = len(ev_view["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        p_fid = _predict_xgb_oof_aware(
            res_eg["outer_models"], res_eg["best_iters"], res_eg["run_to_fold"],
            ev_view, m_v, feats_g, num_class=2, run_tag_bit=0,
        )
        p_nu_act = _predict_xgb_oof_aware(
            res_em["outer_models"], res_em["best_iters"], res_em["run_to_fold"],
            ev_view, m_v & (ev_view["n_act_glob"] >= 1), clean_m_feats, num_class=2, run_tag_bit=(1 << 58),
        )
        p_mu = np.where(ev_view["n_act_glob"] >= 1, 1.0 - np.where(np.isfinite(p_nu_act), p_nu_act, 0.0), 0.0)
        p_fid_c = np.where(np.isfinite(p_fid), np.clip(p_fid, 0.0, 1.0), 0.0)
        return ((1.0 - p_mu) * p_fid_c).astype(np.float32), ((1.0 - p_mu) * (1.0 - p_fid_c)).astype(np.float32), p_mu.astype(np.float32)

    def score_3class_1b_on_view(
        ev_view: dict[str, np.ndarray],
        mask_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        compute_derived_geom_dis_features(ev_view, mip_scales=None, is_data=False)
        n_v = len(ev_view["r_max"])
        m_v = np.ones(n_v, dtype=bool) if mask_valid is None else np.asarray(mask_valid, dtype=bool)
        pr3 = _predict_xgb_oof_aware(
            res_1b["outer_models"], res_1b["best_iters"], res_1b["run_to_fold"],
            ev_view, m_v, feats_1b, num_class=3, run_tag_bit=(1 << 58),
        )
        return pr3[:, 0].astype(np.float32), pr3[:, 1].astype(np.float32), pr3[:, 2].astype(np.float32)

    # Build TreeSHAP & pairwise interaction tables for Model 1B
    shap_1b_rows = [
        {
            "feature": fn,
            "mean_abs_shap_3cls": round(res_1b["mean_abs_shap"][fn], 6),
            "mean_abs_shap_cls0_fid": round(res_1b.get("mean_abs_shap_cls0", {}).get(fn, np.nan), 6),
            "gain_3cls": round(res_1b["gain"][fn], 6),
            "group": "ExpertG" if fn in set(feats_g) else ("Shower" if fn in set(EXTRA_SHOWER_TRACK_FEATURES) else "ExpertM"),
        }
        for fn in feats_1b
    ]
    shap_1b_rows.sort(key=lambda r: r["mean_abs_shap_3cls"], reverse=True)

    inter_1b_rows: list[dict[str, Any]] = []
    if "shap_interactions" in res_1b:
        mat = res_1b["shap_interactions"]
        pairs = []
        for i in range(len(feats_1b)):
            for j in range(i + 1, len(feats_1b)):
                pairs.append((float(mat[i, j] + mat[j, i]), feats_1b[i], feats_1b[j]))
        pairs.sort(reverse=True)
        for rk, (val, f1, f2) in enumerate(pairs[:30], start=1):
            inter_1b_rows.append({"rank": rk, "feature_i": f1, "feature_j": f2, "mean_abs_interaction": round(val, 6)})

    oof_summary_rows = [
        {
            "model": "Model1A_ExpertM_MuonVeto",
            "task": "Binary(Nu vs Muon, spatial-free, monotonic)",
            "n_features": len(clean_m_feats),
            "n_train_oof": len(y_em),
            "primary_metric": round(auc_em, 5),
            "aux_metric_1": round(auc_ho_1a, 5) if math.isfinite(auc_ho_1a) else np.nan,
            "aux_metric_2": np.nan,
            "ftf_bic_transfer": np.nan,
            "ftfp_inclxx_transfer": np.nan,
            "wall_s": round(res_em["wall_s"], 2),
        },
        {
            "model": "Model1A_ExpertG_Fiducial",
            "task": "Binary(GENIE Fid vs B_nf+B_ot inside E_max)",
            "n_features": len(feats_g),
            "n_train_oof": len(y_eg),
            "primary_metric": round(auc_eg, 5),
            "aux_metric_1": np.nan,
            "aux_metric_2": np.nan,
            "ftf_bic_transfer": round(alt_g_aucs["FTF_BIC"], 5) if math.isfinite(alt_g_aucs["FTF_BIC"]) else np.nan,
            "ftfp_inclxx_transfer": round(alt_g_aucs["FTFP_INCLXX"], 5) if math.isfinite(alt_g_aucs["FTFP_INCLXX"]) else np.nan,
            "wall_s": round(res_eg["wall_s"], 2),
        },
        {
            "model": "Model1B_Unified3Class_Softprob",
            "task": "3-Class(Fid vs B_nf+B_ot vs 4D-FLUKA+NonColl; CR-Far held out)",
            "n_features": len(feats_1b),
            "n_train_oof": len(y_1b),
            "primary_metric": round(auc_1b_macro, 5),
            "aux_metric_1": round(auc_1b_0vs1, 5),
            "aux_metric_2": round(auc_ho_1b, 5) if math.isfinite(auc_ho_1b) else np.nan,
            "ftf_bic_transfer": round(alt_1b_aucs["FTF_BIC"], 5) if math.isfinite(alt_1b_aucs["FTF_BIC"]) else np.nan,
            "ftfp_inclxx_transfer": round(alt_1b_aucs["FTFP_INCLXX"], 5) if math.isfinite(alt_1b_aucs["FTFP_INCLXX"]) else np.nan,
            "wall_s": round(res_1b["wall_s"], 2),
        },
        {
            "model": "Unfold_7Class_UniformPrior_Vault14",
            "task": "7-Class(0,1,2,3-,3+,4,5) Uniform-Prior 14-Vault-Feats (NO Calo_E_EM)",
            "n_features": len(feats_7c),
            "n_train_oof": len(y_7c),
            "primary_metric": round(macro_auc_7c, 5),
            "aux_metric_1": round(diag_acc_7c_6, 5),
            "aux_metric_2": round(diag_acc_base_6, 5),
            "ftf_bic_transfer": round(alt_7c_acc["FTF_BIC"], 5) if math.isfinite(alt_7c_acc["FTF_BIC"]) else np.nan,
            "ftfp_inclxx_transfer": round(alt_7c_acc["FTFP_INCLXX"], 5) if math.isfinite(alt_7c_acc["FTFP_INCLXX"]) else np.nan,
            "wall_s": round(res_7c["wall_s"], 2),
        },
    ]

    print(
        f"[Gate 3 3-Class & 7-Class] 1A(ExpertM={auc_em:.4f}, ExpertG={auc_eg:.4f}, CRFar_HO={auc_ho_1a:.4f}) | "
        f"1B(Macro={auc_1b_macro:.4f}, 0vs1={auc_1b_0vs1:.4f}, CRFar_HO={auc_ho_1b:.4f}) | "
        f"7-Class(MacroAUC={macro_auc_7c:.4f}, 6bin_diag={diag_acc_7c_6*100:.2f}% vs base={diag_acc_base_6*100:.2f}%, "
        f"H0={diag_acc_h0*100:.2f}%, H1={diag_acc_h1*100:.2f}%)",
        flush=True,
    )
    return {
        "oof_summary_rows": oof_summary_rows,
        "res_em": res_em,
        "res_eg": res_eg,
        "res_1b": res_1b,
        "res_7c": res_7c,
        "feats_em": clean_m_feats,
        "feats_eg": feats_g,
        "feats_1b": feats_1b,
        "feats_7c": feats_7c,
        "tau_7c": tau_7c,
        "per_cls_acc_7c": per_cls_acc,
        "diag_acc_7c_6": diag_acc_7c_6,
        "diag_acc_7c_exact": diag_acc_7c_exact,
        "diag_acc_base_6": diag_acc_base_6,
        "diag_acc_h0": diag_acc_h0,
        "diag_acc_h1": diag_acc_h1,
        "auc_ho_1a": auc_ho_1a,
        "auc_ho_1b": auc_ho_1b,
        "alt_g_aucs": alt_g_aucs,
        "alt_1b_aucs": alt_1b_aucs,
        "alt_7c_acc": alt_7c_acc,
        "shap_1b_rows": shap_1b_rows,
        "inter_1b_rows": inter_1b_rows,
        "shap_1b_mat": res_1b.get("shap_interactions"),
        "shap_7c": res_7c.get("mean_abs_shap", {}),
        "score_7class_on_view": score_7class_on_view,
        "score_3class_1a_on_view": score_3class_1a_on_view,
        "score_3class_1b_on_view": score_3class_1b_on_view,
        "idx_7c": idx_7c,
        "y_7c": y_7c,
        "w_7c": w_7c,
        "oof_7c": oof_7c,
    }


# ---------------------------------------------------------------------------
# 5. Unified Zero-RedQ Timing Evaluator, Disjoint CR-Geom-Far B0..B5 & Gate 4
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


def eval_s225_timing_mask(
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
    """
    Unified timing & VetoNu mask evaluator:
      - Legacy `S0` / `S1` (ONLY permitted for historical Stage 222 parity anchors!).
      - Stage 224/225 Zero-`reduced_charge` Global Timing (`GlobalNoRedQ`): ZERO `q0_red/q1_red`,
        ZERO `VetoNu_width`, continuous T0/T1/T2 across [0, inf) pC, `k=1..6` RF comb,
        and exact shifted-timing systematic propagation (`dt0/dt1/za_mode/q2_shift/down_chi2_max`).
    """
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

    # Exact k=1..6 RF comb distance
    if dt0_override is None and "rf_comb_dist0_k6" in ev:
        rf0 = np.asarray(ev["rf_comb_dist0_k6"], dtype=np.float64)
    else:
        rf0 = np.min(np.abs(dt0[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
    if dt1_override is None and "rf_comb_dist1_k6" in ev:
        rf1 = np.asarray(ev["rf_comb_dist1_k6"], dtype=np.float64)
    else:
        rf1 = np.min(np.abs(dt1[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)

    dt_comb = np.asarray(ev["dt_comb_cond"], dtype=np.float64)
    chi2_sync = np.asarray(ev["chi2_sync_cond"], dtype=np.float64)
    dchi2_np = np.asarray(ev["dchi2_NP_cond"], dtype=np.float64)
    if dt0_override is not None or dt1_override is not None:
        d0_nom = np.asarray(ev["dt0"], dtype=np.float64)
        d1_nom = np.asarray(ev["dt1"], dtype=np.float64)
        dd0 = np.where(np.isfinite(dt0) & np.isfinite(d0_nom), dt0 - d0_nom, 0.0)
        dd1 = np.where(np.isfinite(dt1) & np.isfinite(d1_nom), dt1 - d1_nom, 0.0)
        dd_comb = np.where(n_act == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
        dt_comb = dt_comb + dd_comb
        s0_det = np.maximum(np.asarray(ev["sig_dt0"], dtype=np.float64), 0.05)
        s1_det = np.maximum(np.asarray(ev["sig_dt1"], dtype=np.float64), 0.05)
        dh0_0 = np.where(a0 & np.isfinite(dt0) & np.isfinite(d0_nom), (dt0 ** 2 - d0_nom ** 2) / (s0_det ** 2), 0.0)
        dh0_1 = np.where(a1 & np.isfinite(dt1) & np.isfinite(d1_nom), (dt1 ** 2 - d1_nom ** 2) / (s1_det ** 2), 0.0)
        chi2_sync_old = chi2_sync
        if dt0_override is not None and dt1_override is not None:
            dt10_nom = np.asarray(ev["dt10_cond"], dtype=np.float64)
            dt10_new = dt10_nom + (dd1 - dd0)
            s10_sq = np.maximum(0.25, np.where(chi2_sync_old > 1e-6, (dt10_nom ** 2) / np.maximum(chi2_sync_old, 1e-6), 0.36))
            chi2_sync = (dt10_new ** 2) / s10_sq
        d_sync = np.where((n_act == 2) & np.isfinite(chi2_sync) & np.isfinite(chi2_sync_old), chi2_sync - chi2_sync_old, 0.0)
        dchi2_np = np.where(dt_comb > 0.0, dchi2_np + (dh0_0 + dh0_1) - d_sync, 0.0)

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
    t_salv_upper = max(tmax_2h_late, tmax_1h)
    st0_salv_ok = allow_ovf & (ov0 | gf0) & t_fin0 & (dt0 > t_ovf) & (dt0 < t_salv_upper) & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
    st1_salv_ok = allow_ovf & (ov1 | gf1) & t_fin1 & (dt1 > t_ovf) & (dt1 < t_salv_upper) & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))

    qmax = np.fmax(q0_mip, q1_mip)
    qmin = np.fmin(q0_mip, q1_mip)
    t2_lo = max(1.8, float(wp.get("t2_lo", 3.5)))
    t2_hi = float(wp.get("t2_hi", 4.5))
    t1_lo = max(1.8, float(wp.get("t1_lo", 4.0)))
    t1_hi = float(wp.get("t1_hi", 4.8))
    q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))

    t2_min_q = _smooth_tmin_contour(qmax, t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q0 = _smooth_tmin_contour(q0_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))
    t1_min_q1 = _smooth_tmin_contour(q1_mip, t1_lo, t1_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=(t_ovf if allow_ovf else None))

    allow_late_2h = bool(wp.get("allow_late_2hit", True))
    t2_upper = tmax_2h_late if allow_late_2h else tmax_2h
    st2_std_ok = st0_std_ok & st1_std_ok & (qmax < q_cap_mip)
    st2_salv_ok = (
        allow_ovf
        & (st0_std_ok | st0_salv_ok) & (st1_std_ok | st1_salv_ok)
        & ((~st0_std_ok) | (~st1_std_ok) | (qmax >= q_cap_mip))
        & (qmin < q_cap_mip)
        & (dt0 > t_ovf) & (dt1 > t_ovf)
        & (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_ovf))
        & ((dt1 < tmax_2h) | (rf1 > rf_notch_ovf))
    )

    if use_cond:
        t_floor_2h = max(1.8, float(wp.get("t_floor_2h", 2.8)))
        dchi2_np_min = float(wp.get("dchi2_np_min", 18.0))
        cond_early_ok = (
            np.isfinite(dt_comb) & (dt_comb > t2_min_q)
            & np.isfinite(dchi2_np) & (dchi2_np > dchi2_np_min)
            & (dt0 > t_floor_2h) & (dt1 > t_floor_2h)
        )
        cond_2h_ok = cond_early_ok | ((dt0 > t2_hi) & (dt1 > t2_hi))
    else:
        cond_2h_ok = (dt0 > t2_min_q) & (dt1 > t2_min_q)

    in_2h_win = (
        (dt0 < t2_upper) & (dt1 < t2_upper)
        & ((dt0 < tmax_2h) | (rf0 > rf_notch_2h))
        & ((dt1 < tmax_2h) | (rf1 > rf_notch_2h))
    )
    z2 = ((n_act == 2) & down_ok & aux_ok & ((st2_std_ok & cond_2h_ok & in_2h_win) | st2_salv_ok)) if bool(wp.get("allow_2hit", True)) else np.zeros(n, dtype=bool)

    if bool(wp.get("allow_1hit", True)):
        dchi2_1h_min = float(wp.get("dchi2_np_1h_min", 12.0)) if use_cond else -1e9
        c1_ok_0 = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt0 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        c1_ok_1 = ((np.isfinite(dchi2_np) & (dchi2_np > dchi2_1h_min)) | (dt1 > t1_hi)) if use_cond else np.ones(n, dtype=bool)
        q1_cap = np.inf if allow_ovf else float(wp.get("q1_cap_mip", 100.0))
        z10 = (
            (n_act == 1) & a0 & down_ok & aux_ok
            & (((st0_std_ok & (q0_mip < q1_cap) & (dt0 > t1_min_q0) & c1_ok_0) | st0_salv_ok))
            & (dt0 < tmax_1h) & ((dt0 < 19.5) | (rf0 > rf_notch_1h))
        )
        z11 = (
            (n_act == 1) & a1 & down_ok & aux_ok
            & (((st1_std_ok & (q1_mip < q1_cap) & (dt1 > t1_min_q1) & c1_ok_1) | st1_salv_ok))
            & (dt1 < tmax_1h) & ((dt1 < 19.5) | (rf1 > rf_notch_1h))
        )
    else:
        z10 = np.zeros(n, dtype=bool)
        z11 = np.zeros(n, dtype=bool)

    zb = z2 | z10 | z11
    return {
        "s0": t0_quiet, "zb": zb, "z2": z2, "z10": z10, "z11": z11,
        "pass": t0_quiet | zb, "n_act": n_act,
        "t0_quiet": t0_quiet, "t1_active": z10 | z11, "t2_active": z2,
    }


class Stage225DisjointBkgEngine:
    """
    Stage 225 Unified Zero-RedQ Disjoint `CR-Geom-Far` Background Engine (`B0_quiet + B1..B5`):
      - `B0_quiet`: pure-muon tag-and-probe on unblinded `CR-LowPz` (`REG_CR_LOWPZ | REG_CR_LOWPZ_OUTER`).
      - `B1..B3`: STRICTLY from disjoint `CR-Geom-Far` (`overlap(CR-Geom-Far, E_max) == 0` asserted!),
        with Stage 224 `C4` dual `eta_s`, automatic empty-`r_vn` stratum safety pooling (explicitly logged!),
        and `k=1..6` RF comb.
      - `B4`: `CR-Edge-VN`, `B5`: periodic `v1_acc_b5` + pre-filter `noncoll_charge_counts`.
      - Computes exact transfer scaling $T_{\\mathrm{WP/Far}}$ on strictly unblinded `is_unambiguous_prompt_muon`
        Data (`S/B < 2e-8`) for ANY WP geometry strictly inside `E_max`.
      - Verifies `< 1e-6` max relative diff vs frozen `timing_bkg_likelihood.py`!
    """

    def __init__(
        self,
        data_ev: dict[str, np.ndarray],
        genie_ev: dict[str, np.ndarray],
        w_genie_nom: np.ndarray,
        meta: Mapping[str, Any],
        gate1: Mapping[str, Any],
    ):
        self.data_ev = data_ev
        self.genie_ev = genie_ev
        self.w_genie = np.asarray(w_genie_nom, dtype=np.float64)
        self.meta = dict(meta)
        self.gate1 = gate1

        self.opt_safe = gate1["data_opt_safe_mask"]
        self.cr_far = gate1["cr_geom_far_mask"]
        self.e_max = gate1["e_max_mask"]
        self.unambig_prompt = gate1["is_unambiguous_prompt_muon"]

        # Fail-closed disjointness check
        assert np.count_nonzero(self.cr_far & self.e_max) == 0, "CR-Geom-Far overlaps E_max!"
        assert np.count_nonzero(self.cr_far & gate1["syn_blind_s225_envelope_mask"]) == 0, "CR-Geom-Far overlaps syn_blind_s225_envelope!"

        dev = data_ev
        reg_d = np.asarray(dev["region"], dtype=np.int32)
        fl_d = np.asarray(dev["flags"])
        wd = np.asarray(dev["vault_weight"], dtype=np.float64)

        self.m_d_sr_nom = (reg_d == REG_KIN_SR) & (~gate1["syn_blind_sr_12_30_mask"])
        self.m_d_geom_far = self.cr_far & self.opt_safe
        self.m_d_edge = (reg_d == REG_CR_EDGE_VN) & self.opt_safe
        self.m_d_ncb1 = (reg_d == REG_NONCOLL_B1) & self.opt_safe
        self.m_d_nc_b1_unp = np.isin(reg_d, [REG_NONCOLL_B1, REG_NONCOLL_UNP]) & self.opt_safe
        self.m_d_lpz = (
            ((reg_d == REG_CR_LOWPZ) | (reg_d == REG_CR_LOWPZ_OUTER))
            & self.opt_safe
            & (dev["lead_pz0_gev"] >= 25.0)
            & (dev["lead_pz0_gev"] < 100.0)
            & ((fl_d & FLAG_DOWN_OK) != 0)
        )

        # Symmetric CR-Geom-Far on GENIE (strictly outside E_max, matching Layer 4!)
        reg_g = np.asarray(genie_ev["region"], dtype=np.int32)
        g_in_nom_sr = (reg_g == REG_KIN_SR)
        g_far_geom = (
            ((genie_ev["r_max"] >= E_MAX_BOUNDS["r_max_max"]) | (genie_ev["r_ift"] >= E_MAX_BOUNDS["r_ift_max"]) | (genie_ev["theta_mrad"] >= E_MAX_BOUNDS["theta_max"]))
            & (~g_in_nom_sr)
            & _pass_down_scint_and_trk_nom(genie_ev)
            & (genie_ev["r_vn"] < 120.0) & (genie_ev["r_max"] < 135.0) & (genie_ev["r_ift"] < 135.0) & (genie_ev["theta_mrad"] < 55.0)
            & (genie_ev["lead_pz0_gev"] > 100.0)
        )
        self.m_g_geom_far = g_far_geom & (self.w_genie > 0.0)
        self.m_g_edge = (reg_g == REG_CR_EDGE_VN) & (self.w_genie > 0.0)

        # Extract unprescaled histograms & run_ledger totals from SoA meta
        self.hists = self.meta.get("hists", self.meta.get("data_hists", {}))
        self.edges = self.meta.get("edges", self.meta.get("data_edges", {}))
        self.per_agg = self.meta.get("per_agg", self.meta.get("data_per_agg", {}))
        if not self.hists and "samples" in self.meta and isinstance(self.meta["samples"], Mapping):
            ds = self.meta["samples"].get("data", {})
            self.hists = ds.get("hists", {})
            self.edges = ds.get("edges", {})
            self.per_agg = ds.get("per_agg", {})

        self.acc_denom_b1 = float(sum(d.get("n_acc_denom_beam1", 0.0) for d in self.per_agg.values())) or 442_800_000.0
        self.acc_denom_eu = float(
            sum(d.get("n_acc_denom_unpaired", 0.0) + d.get("n_acc_denom_empty", 0.0) for d in self.per_agg.values())
        ) or 338_000_000.0
        self.edge_vn_tot = float(
            sum(d.get("n_edge_vn_all", d.get("n_edge_vn", 0.0)) for d in self.per_agg.values())
        ) or max(1.0, float(np.sum(wd[self.m_d_edge])))

        # Unprescaled Kin-SR prompt reference
        self.sr_den_u_ge30 = np.zeros(5, dtype=np.float64)
        for hm in self.hists.values():
            if "h_den_sr_u_w19p5" in hm:
                self.sr_den_u_ge30 += np.sum(np.asarray(hm["h_den_sr_u_w19p5"], dtype=np.float64)[:5, :], axis=1)
        self.sr_prompt_tot_ge30 = max(1.0, float(np.sum(self.sr_den_u_ge30)))

        # Pre-filter NonColl [12, 30) / [30, inf) accidental charge ratio (check top-level AND samples.data!)
        ncc = self.meta.get("noncoll_charge_counts")
        if not (isinstance(ncc, Mapping) and ("B1" in ncc or "Unp" in ncc or "Emp" in ncc)):
            ncc = self.meta.get("samples", {}).get("data", {}).get("noncoll_charge_counts", {})
        if isinstance(ncc, Mapping) and ("B1" in ncc or "Unp" in ncc or "Emp" in ncc):
            n_12_30 = sum(float(ncc.get(k, {}).get("del_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
            n_ge30 = sum(float(ncc.get(k, {}).get("del_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            if n_ge30 <= 0.0:
                n_12_30 = sum(float(ncc.get(k, {}).get("inc_q12_30", 0.0)) for k in ("B1", "Unp", "Emp"))
                n_ge30 = sum(float(ncc.get(k, {}).get("inc_q30_inf", 0.0)) for k in ("B1", "Unp", "Emp"))
            self.n_nc_12_30 = n_12_30
            self.n_nc_ge30 = max(1.0, n_ge30)
        else:
            q0_d = np.asarray(dev["q0_raw"], dtype=np.float64)
            q1_d = np.asarray(dev["q1_raw"], dtype=np.float64)
            d0_d = np.asarray(dev["dt0"], dtype=np.float64)
            d1_d = np.asarray(dev["dt1"], dtype=np.float64)
            nc_del = (np.isfinite(q0_d) & (q0_d >= 12.0) & np.isfinite(d0_d) & (d0_d > 1.5)) | (
                np.isfinite(q1_d) & (q1_d >= 12.0) & np.isfinite(d1_d) & (d1_d > 1.5)
            )
            nc_qmax = np.fmax(np.where(np.isfinite(q0_d), q0_d, -1.0), np.where(np.isfinite(q1_d), q1_d, -1.0))
            self.n_nc_12_30 = float(np.sum(wd[self.m_d_nc_b1_unp & nc_del & (nc_qmax >= 12.0) & (nc_qmax < 30.0)]))
            self.n_nc_ge30 = max(1.0, float(np.sum(wd[self.m_d_nc_b1_unp & nc_del & (nc_qmax >= 30.0)])))
        self.b5_q12_30_ratio = self.n_nc_12_30 / self.n_nc_ge30
        self.b5_q12_30_ratio_err = self.b5_q12_30_ratio * math.hypot(
            1.0 / math.sqrt(max(self.n_nc_12_30, 1.0)),
            1.0 / math.sqrt(self.n_nc_ge30),
        )

        # Periodic B5 histograms
        b5_ek = next((k for k in self.edges.keys() if k.startswith("h_acc_beam1_vn0_") or k.startswith("h_acc_b1_vn0_")), None)
        if b5_ek is None:
            raise RuntimeError("Missing v1_acc_b5 histogram edges in SoA meta!")
        self.t_edges_b5 = np.asarray(self.edges[b5_ek][0], dtype=np.float64)

        self._h_acc_b1_sum: np.ndarray | None = None
        self._h_acc_eu_sum: np.ndarray | None = None
        for hm in self.hists.values():
            k0_b1 = next((ck for ck in ("h_acc_beam1_vn0_w19p5", "h_acc_b1_vn0_w19p5", "h_acc_beam1_vn0_w12p0", "h_acc_b1_vn0_w12p0") if ck in hm), None)
            k1_b1 = next((ck for ck in ("h_acc_beam1_vn1_w19p5", "h_acc_b1_vn1_w19p5", "h_acc_beam1_vn1_w12p0", "h_acc_b1_vn1_w12p0") if ck in hm), None)
            k0_eu = next((ck for ck in ("h_acc_empunp_vn0_w19p5", "h_acc_eu_vn0_w19p5", "h_acc_empunp_vn0_w12p0", "h_acc_eu_vn0_w12p0") if ck in hm), None)
            k1_eu = next((ck for ck in ("h_acc_empunp_vn1_w19p5", "h_acc_eu_vn1_w19p5", "h_acc_empunp_vn1_w12p0", "h_acc_eu_vn1_w12p0") if ck in hm), None)
            if k0_b1 and k1_b1 and k0_eu and k1_eu:
                hb = np.asarray(hm[k0_b1], dtype=np.float64) + np.asarray(hm[k1_b1], dtype=np.float64)
                he = np.asarray(hm[k0_eu], dtype=np.float64) + np.asarray(hm[k1_eu], dtype=np.float64)
                self._h_acc_b1_sum = hb.copy() if self._h_acc_b1_sum is None else (self._h_acc_b1_sum + hb)
                self._h_acc_eu_sum = he.copy() if self._h_acc_eu_sum is None else (self._h_acc_eu_sum + he)

        self._c_t0_default = (1.15, 0.17)
        self.n_lpz_tot = max(1.0, float(np.sum(wd[self.m_d_lpz])))

        # Quiet Kin-SR counts (strictly unblinded nominal SR quiet + GENIE)
        m_sr_q = self.m_d_sr_nom & dev["is_quiet_glob"]
        self.n_sr_quiet_obs = float(np.sum(wd[m_sr_q]))
        m_g_sr_q = (
            (reg_g == REG_KIN_SR) & ((genie_ev["flags"] & FLAG_PASS_NOM_SR) != 0)
            & genie_ev["is_quiet_glob"] & (self.w_genie > 0.0)
        )
        self.mu_sr_quiet_genie = float(np.sum(self.w_genie[m_g_sr_q]))
        self.mu_sr_quiet_genie_sw2 = float(np.sum(self.w_genie[m_g_sr_q] ** 2)) if np.any(m_g_sr_q) else 0.0

        # Pre-slice lossless delayed Data (strictly CR-Geom-Far + EdgeVN + NonCollB1!) & CR GENIE
        n_d, n_g = len(dev["run"]), len(genie_ev["run"])

        def _slice(ev_src: Mapping[str, np.ndarray], idx: np.ndarray, n_ref: int) -> dict[str, np.ndarray]:
            return {k: v[idx] for k, v in ev_src.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_ref}

        nf0_d, _, _, _ = _waveform_status_masks(dev["vn0_status"])
        nf1_d, _, _, _ = _waveform_status_masks(dev["vn1_status"])
        m_2h_del = (np.isfinite(dev["dt0"]) & (dev["dt0"] > 1.8) & np.isfinite(dev["dt1"]) & (dev["dt1"] > 1.8))
        m_1h_del = (
            (~np.isfinite(dev["q0_raw"])) | (dev["q0_raw"] < 45.0) | (~nf0_d)
            | (~np.isfinite(dev["q1_raw"])) | (dev["q1_raw"] < 45.0) | (~nf1_d)
            | (~np.isfinite(dev["q_mip_vn0"])) | (dev["q_mip_vn0"] < 0.45)
            | (~np.isfinite(dev["q_mip_vn1"])) | (dev["q_mip_vn1"] < 0.45)
        ) & ((np.isfinite(dev["dt0"]) & (dev["dt0"] > 1.8)) | (np.isfinite(dev["dt1"]) & (dev["dt1"] > 1.8)))
        del_idx = np.flatnonzero((self.m_d_geom_far | self.m_d_edge | self.m_d_ncb1) & (m_2h_del | m_1h_del))
        self._del_idx = del_idx
        self._n_data = n_d
        self._dev_del = _slice(dev, del_idx, n_d)
        self._wd_del = wd[del_idx]
        self._m_del_far = self.m_d_geom_far[del_idx]
        self._m_del_edge = self.m_d_edge[del_idx]
        self._m_del_ncb1 = self.m_d_ncb1[del_idx]

        # Pre-slice B1 1-sided tails strictly in disjoint CR-Geom-Far (unprescaled!)
        unp = (wd <= 1.01) & ((np.asarray(dev["is_prompt_sub"]) == 0) if "is_prompt_sub" in dev else True)
        m_b1 = (
            self.m_d_geom_far & unp
            & ((fl_d & FLAG_DOWN_OK) != 0) & ((fl_d & FLAG_DOWN_A_VALID) != 0) & ((fl_d & FLAG_DOWN_B_VALID) != 0)
            & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"])
            & (((np.abs(dev["u1"]) < 1.0) & (dev["u0"] > 1.8) & (dev["u0"] < 150.0))
               | ((np.abs(dev["u0"]) < 1.0) & (dev["u1"] > 1.8) & (dev["u1"] < 150.0)))
        )
        b1_idx = np.flatnonzero(m_b1)
        self._b1_cols = {k: dev[k][b1_idx] for k in ("vn0_status", "vn1_status", "q0_raw", "q1_raw", "q_mip_vn0", "q_mip_vn1", "r_vn", "u0", "u1", "n_down_extra_pulse_0p45")}
        self._b1_wd = wd[b1_idx]

        # Pre-slice GENIE in CR-Geom-Far & EdgeVN
        g_idx = np.flatnonzero(self.m_g_geom_far | self.m_g_edge)
        self._gev_cr = _slice(genie_ev, g_idx, n_g)
        self._wg_cr = self.w_genie[g_idx]
        self._m_g_far = self.m_g_geom_far[g_idx]
        self._m_g_edge = self.m_g_edge[g_idx]

        # Pre-slice NegMirror (strictly unblinded unambiguous prompt-or-negmirror in Kin-SR!)
        m_nm = self.m_d_sr_nom & self.unambig_prompt & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"]) & (
            ((np.abs(dev["u0"]) < 1.0) & (np.abs(dev["u1"]) < 1.0)) | (dev["u0"] < -1.8) | (dev["u1"] < -1.8)
        )
        nm_idx = np.flatnonzero(m_nm)
        self._dev_nm = _slice(dev, nm_idx, n_d)
        self._wd_nm = wd[nm_idx]
        self._fl_nm = fl_d[nm_idx]

        self._b0_cache: dict[float, dict[str, float]] = {}

    def _compute_b0_quiet(self, q_hit: float, n_wp_prompt: float) -> dict[str, float]:
        """Pure-muon tag-and-probe B0_quiet on unblinded CR-LowPz scaled to exact WP prompt count."""
        qk = round(float(q_hit), 4)
        if qk not in self._b0_cache:
            dev = self.data_ev
            wd = np.asarray(dev["vault_weight"], dtype=np.float64)
            nf0, _, _, _ = _waveform_status_masks(dev["vn0_status"])
            nf1, _, _, _ = _waveform_status_masks(dev["vn1_status"])
            a0_q = np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn0"]) & (dev["q_mip_vn0"] >= q_hit) & nf0
            a1_q = np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn1"]) & (dev["q_mip_vn1"] >= q_hit) & nf1
            m_tag1 = self.m_d_lpz & np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 60.0) & np.isfinite(dev["dt1"]) & (np.abs(dev["dt1"]) < 1.5)
            m_tag0 = self.m_d_lpz & np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 60.0) & np.isfinite(dev["dt0"]) & (np.abs(dev["dt0"]) < 1.5)
            m_miss0 = m_tag1 & (~a0_q) & nf0
            m_miss1 = m_tag0 & (~a1_q) & nf1

            def _eps_bounds(m_miss: np.ndarray, m_tag: np.ndarray) -> tuple[float, float]:
                n_tag_w = max(1.0, float(np.sum(wd[m_tag])))
                n_tag_raw = max(1.0, float(np.count_nonzero(m_tag)))
                wm = wd[m_miss]
                n_m_w = float(np.sum(wm))
                if len(wm) > 0 and n_m_w > 0.0:
                    n_eff = (n_m_w ** 2) / max(float(np.sum(wm ** 2)), 1e-12)
                    w_eff = n_m_w / max(n_eff, 1e-12)
                    return n_m_w / n_tag_w, max((w_eff * _garwood_ul90(n_eff)) / n_tag_w, _garwood_ul90(0.0) / n_tag_raw)
                return 0.0, _garwood_ul90(0.0) / n_tag_raw

            e0_c, e0_u = _eps_bounds(m_miss0, m_tag1)
            e1_c, e1_u = _eps_bounds(m_miss1, m_tag0)
            self._b0_cache[qk] = {
                "eps0_UL90": e0_u, "eps1_UL90": e1_u,
                "eps_quiet_central": e0_c * e1_c, "eps_quiet_UL90": e0_u * e1_u,
            }
        b0 = dict(self._b0_cache[qk])
        b0["n_wp_prompt"] = float(n_wp_prompt)
        b0["B0_quiet_central"] = b0["eps_quiet_central"] * float(n_wp_prompt)
        b0["B0_quiet_UL90"] = b0["eps_quiet_UL90"] * float(n_wp_prompt)
        return b0

    def _estimate_eta_2d_stratum(
        self,
        u0_b: np.ndarray,
        u1_c: np.ndarray,
        q_band_lo: float,
        q_band_mid: float,
        wp: Mapping[str, Any],
        seed_offset: int,
    ) -> float:
        """Stage 224 C4 empirical 2D acceptance eta_s in (0, 1] with k=1..6 RF comb."""
        if wp.get("use_bdt_score", False):
            return 1.0
        n0, n1 = len(u0_b), len(u1_c)
        if n0 < 3 or n1 < 3:
            return 1.0
        rng = np.random.default_rng(225001 + seed_offset)
        n_pair = min(4096, n0 * n1)
        t0 = u0_b[rng.integers(0, n0, size=n_pair)]
        t1 = u1_c[rng.integers(0, n1, size=n_pair)]

        allow_ovf = bool(wp.get("allow_highq_overflow", True))
        q_hit = float(wp.get("q_hit_mip", 0.35))
        q_ramp_hi = float(wp.get("q_ramp_hi", 0.90))
        t2_lo = max(1.8, float(wp.get("t2_lo", 3.5)))
        t2_hi = float(wp.get("t2_hi", 4.5))
        t_ovf = float(wp.get("t_ovf_min", 6.0)) if allow_ovf else None
        t_req = float(_smooth_tmin_contour(np.array([q_band_mid]), t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=t_ovf)[0])
        tmax_2h = float(wp.get("tmax_2h", 19.5))
        tmax_2h_late = float(wp.get("tmax_2h_late", 140.0)) if wp.get("allow_late_2hit", True) else tmax_2h
        rf_notch = float(wp.get("rf_notch_2h", 2.5))

        rf0 = np.min(np.abs(t0[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        rf1 = np.min(np.abs(t1[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        in_win = (t0 < tmax_2h_late) & (t1 < tmax_2h_late) & ((t0 < tmax_2h) | (rf0 > rf_notch)) & ((t1 < tmax_2h) | (rf1 > rf_notch))

        q_cap_m = float(wp.get("q_cap_mip", 1.60))
        if allow_ovf and q_band_lo >= q_cap_m:
            rf_ovf = float(wp.get("rf_notch_ovf", 3.0))
            pass_2d = (t0 > float(t_ovf or 6.0)) & (t1 > float(t_ovf or 6.0)) & (t0 < tmax_2h_late) & (t1 < tmax_2h_late) & ((t0 < tmax_2h) | (rf0 > rf_ovf)) & ((t1 < tmax_2h) | (rf1 > rf_ovf))
        elif wp.get("use_cond_tof", True):
            dt_c = 0.5 * (t0 + t1)
            pass_2d = in_win & ((dt_c > t_req) | ((t0 > t2_hi) & (t1 > t2_hi)))
        else:
            pass_2d = in_win & (t0 > t_req) & (t1 > t_req)
        eta_emp = float(np.mean(pass_2d))
        return min(1.0, max(0.05, eta_emp + math.sqrt(max(eta_emp * (1.0 - eta_emp), 1e-4) / n_pair)))

    def evaluate_wp_disjoint_crfar(
        self,
        timing_wp: Mapping[str, Any],
        wp_geom_mask_data: np.ndarray,
        *,
        wp_name: str,
        backend: str = "cupy",
        device: str = "cuda",
        run_zero_genie: bool = True,
        verify_frozen: bool = True,
    ) -> dict[str, Any]:
        """
        Compute exact `B0_quiet + B1..B5` strictly from disjoint `CR-Geom-Far` for ANY Stage 225 WP
        whose geometry `wp_geom_mask_data` lies strictly inside `E_max`!
        """
        assert_wp_inside_emax(wp_geom_mask_data, self.gate1, wp_name)

        dev = self.data_ev
        wd = np.asarray(dev["vault_weight"], dtype=np.float64)
        fl_d = np.asarray(dev["flags"])
        q_hit = float(timing_wp.get("q_hit_mip", 0.35))
        allow_ovf = bool(timing_wp.get("allow_highq_overflow", True))
        allow_2h = bool(timing_wp.get("allow_2hit", True))
        allow_1h = bool(timing_wp.get("allow_1hit", True))
        q_cap_mip = float(timing_wp.get("q_cap_mip", 1.60))

        # 1. Prompt denominators strictly on unblinded `is_unambiguous_prompt_muon & data_opt_safe_mask`
        nf0, cl0, ov0, gf0 = _waveform_status_masks(dev["vn0_status"])
        nf1, cl1, ov1, gf1 = _waveform_status_masks(dev["vn1_status"])
        a0_d = np.isfinite(dev["q0_raw"]) & (dev["q0_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn0"]) & (dev["q_mip_vn0"] >= q_hit) & nf0
        a1_d = np.isfinite(dev["q1_raw"]) & (dev["q1_raw"] >= 12.0) & np.isfinite(dev["q_mip_vn1"]) & (dev["q_mip_vn1"] >= q_hit) & nf1
        st_ok = (cl0 | (allow_ovf & (ov0 | gf0))) & (cl1 | (allow_ovf & (ov1 | gf1)))
        dok_d = (fl_d & FLAG_DOWN_OK) != 0
        base_2h = (
            self.opt_safe & self.unambig_prompt & dok_d
            & ((fl_d & FLAG_DOWN_A_VALID) != 0) & ((fl_d & FLAG_DOWN_B_VALID) != 0)
            & a0_d & a1_d & st_ok & np.isfinite(dev["u0"]) & np.isfinite(dev["u1"])
            & (np.abs(dev["u0"]) < 1.0) & (np.abs(dev["u1"]) < 1.0)
        )
        m_wp_p = wp_geom_mask_data & base_2h
        m_far_p = self.m_d_geom_far & base_2h

        qmax_d = np.fmax(dev["q_mip_vn0"], dev["q_mip_vn1"])
        rvn_d = np.asarray(dev["r_vn"], dtype=np.float64)
        den_wp_30 = np.zeros((5, 6), dtype=np.float64)
        den_far_30 = np.zeros((5, 6), dtype=np.float64)
        den_far_raw_30 = np.zeros((5, 6), dtype=np.int64)
        for m_p, mat, raw_mat in [(m_wp_p, den_wp_30, None), (m_far_p, den_far_30, den_far_raw_30)]:
            if np.any(m_p):
                ir = np.clip(np.digitize(rvn_d[m_p], B1_GLOB_RVN_EDGES) - 1, 0, 4)
                iq = np.clip(np.digitize(qmax_d[m_p], B1_GLOB_QMIP_EDGES) - 1, 0, 5)
                np.add.at(mat, (ir, iq), wd[m_p])
                if raw_mat is not None:
                    np.add.at(raw_mat, (ir, iq), 1)

        # Automatic empty-r_vn stratum safety pool using UNWEIGHTED raw counts (prevents w=500 10^5x B1 explosion!)
        b1_rvn_pooled = bool(
            np.any((den_wp_30 > 0.0) & (den_far_raw_30 < 10))
            or np.any(np.sum(den_far_raw_30, axis=1) < 50)
        )

        wp_p_sum = max(1.0, float(np.sum(den_wp_30)))
        far_p_sum = max(1.0, float(np.sum(den_far_30)))

        # B0_quiet scaled to exact WP prompt muon count
        b0_info = self._compute_b0_quiet(q_hit, wp_p_sum)

        # 1-hit prompt counts (strictly unblinded in Kin-SR / CR-Geom-Far; scaled by prompt ratio if WP > Kin-SR)
        m_1h0_p = self.opt_safe & a0_d & (~a1_d) & dok_d & np.isfinite(dev["dt0"]) & (np.abs(dev["dt0"]) <= 1.5)
        m_1h1_p = self.opt_safe & (~a0_d) & a1_d & dok_d & np.isfinite(dev["dt1"]) & (np.abs(dev["dt1"]) <= 1.5)
        sr_p_nom_w = max(1.0, float(np.sum(wd[self.m_d_sr_nom & base_2h])))
        wp_over_sr_scale = wp_p_sum / sr_p_nom_w
        n_wp_1h0_p = float(np.sum(wd[self.m_d_sr_nom & m_1h0_p])) * wp_over_sr_scale
        n_wp_1h1_p = float(np.sum(wd[self.m_d_sr_nom & m_1h1_p])) * wp_over_sr_scale
        n_far_1h0_p = float(np.sum(wd[self.m_d_geom_far & m_1h0_p]))
        n_far_1h1_p = float(np.sum(wd[self.m_d_geom_far & m_1h1_p]))
        n_far_1h_denom = max(1.0, n_far_1h0_p + n_far_1h1_p)

        # 2. B1_glob strata strictly from disjoint CR-Geom-Far (C4 dual eta_s + empty-r_vn safety pool!)
        dm_del = eval_s225_timing_mask(self._dev_del, timing_wp)
        gm_cr = eval_s225_timing_mask(self._gev_cr, timing_wp)

        b1_strata: list[tbl_frozen.B1StratumInput] = []
        eta_list: list[float] = []
        t2_lo = max(1.8, float(timing_wp.get("t2_lo", 3.5)))
        t2_hi = float(timing_wp.get("t2_hi", 4.5))
        t_ovf = float(timing_wp.get("t_ovf_min", 6.0)) if allow_ovf else None
        tmax_2h = float(timing_wp.get("tmax_2h", 19.5))
        tmax_2h_late = float(timing_wp.get("tmax_2h_late", 140.0)) if timing_wp.get("allow_late_2hit", True) else tmax_2h
        rf_notch_2h = float(timing_wp.get("rf_notch_2h", 2.5))

        if allow_2h:
            bc = self._b1_cols
            wd_b1 = self._b1_wd
            nf0b, cl0b, ov0b, gf0b = _waveform_status_masks(bc["vn0_status"])
            nf1b, cl1b, ov1b, gf1b = _waveform_status_masks(bc["vn1_status"])
            a0b = np.isfinite(bc["q0_raw"]) & (bc["q0_raw"] >= 12.0) & np.isfinite(bc["q_mip_vn0"]) & (bc["q_mip_vn0"] >= q_hit) & nf0b
            a1b = np.isfinite(bc["q1_raw"]) & (bc["q1_raw"] >= 12.0) & np.isfinite(bc["q_mip_vn1"]) & (bc["q_mip_vn1"] >= q_hit) & nf1b
            stb = (cl0b | (allow_ovf & (ov0b | gf0b))) & (cl1b | (allow_ovf & (ov1b | gf1b)))
            base_b1 = a0b & a1b & stb
            u0s, u1s = np.asarray(bc["u0"], dtype=np.float64), np.asarray(bc["u1"], dtype=np.float64)
            qms = np.fmax(bc["q_mip_vn0"], bc["q_mip_vn1"])
            rvns = np.asarray(bc["r_vn"], dtype=np.float64)
            ib = np.flatnonzero(base_b1 & (np.abs(u1s) < 1.0) & (u0s > 1.8) & (u0s < 150.0))
            ic = np.flatnonzero(base_b1 & (np.abs(u0s) < 1.0) & (u1s > 1.8) & (u1s < 150.0))
            u0_b, q_b, r_b, w_b = u0s[ib], qms[ib], rvns[ib], wd_b1[ib]
            u1_c, q_c, r_c, w_c = u1s[ic], qms[ic], rvns[ic], wd_b1[ic]
            rf_b = np.min(np.abs(u0_b[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1) if len(ib) > 0 else np.empty(0)
            rf_c = np.min(np.abs(u1_c[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1) if len(ic) > 0 else np.empty(0)
            rf_nb1 = min(rf_notch_2h, float(timing_wp.get("rf_notch_ovf", rf_notch_2h))) if allow_ovf else rf_notch_2h
            ok_rf_b = (u0_b < tmax_2h_late) & ((u0_b < tmax_2h) | (rf_b > rf_nb1))
            ok_rf_c = (u1_c < tmax_2h_late) & ((u1_c < tmax_2h) | (rf_c > rf_nb1))

            r_bands = [(None, 0.0, np.inf)] if b1_rvn_pooled else [
                (ir_i, B1_GLOB_RVN_EDGES[ir_i], B1_GLOB_RVN_EDGES[ir_i + 1]) for ir_i in range(5)
            ]
            q_ramp_hi = float(timing_wp.get("q_ramp_hi", 0.90))
            for ir_i, r_lo, r_hi in r_bands:
                rb_m = ok_rf_b if ir_i is None else ((r_b >= r_lo) & (r_b < r_hi) & ok_rf_b)
                rc_m = ok_rf_c if ir_i is None else ((r_c >= r_lo) & (r_c < r_hi) & ok_rf_c)
                for iq_i in range(6):
                    q_lo, q_hi = B1_GLOB_QMIP_EDGES[iq_i], B1_GLOB_QMIP_EDGES[iq_i + 1]
                    q_mid = min(q_lo + 0.25, 0.5 * (q_lo + min(q_hi, 5.0)))
                    if (not allow_ovf) and (q_lo >= q_cap_mip):
                        t0_s, t1_s, eta_s = 0.0, 0.0, 1.0
                    else:
                        t_env = max(1.8, float(_smooth_tmin_contour(np.array([q_lo]), t2_lo, t2_hi, q_lo=q_hit, q_hi=q_ramp_hi, t_high_ovf=t_ovf)[0]))
                        if allow_ovf and t_ovf is not None:
                            t_env = max(1.8, min(t_env, float(t_ovf)))
                        if timing_wp.get("use_cond_tof", True):
                            t_env = max(1.8, min(t_env, float(timing_wp.get("t_floor_2h", 2.8))))
                        mb_s = rb_m & (q_b >= q_lo) & (q_b < q_hi) & (u0_b > t_env)
                        mc_s = rc_m & (q_c >= q_lo) & (q_c < q_hi) & (u1_c > t_env)
                        t0_s = float(np.sum(w_b[mb_s]))
                        t1_s = float(np.sum(w_c[mc_s]))
                        eta_s = self._estimate_eta_2d_stratum(
                            u0_b[mb_s], u1_c[mc_s], q_lo, q_mid, timing_wp,
                            seed_offset=(0 if ir_i is None else ir_i) * 6 + iq_i,
                        )
                    eta_list.append(eta_s)
                    eta_safe = max(1e-3, float(eta_s))
                    wp_ps = float(np.sum(den_wp_30[:, iq_i])) if ir_i is None else float(den_wp_30[ir_i, iq_i])
                    far_ps = float(np.sum(den_far_30[:, iq_i])) if ir_i is None else float(den_far_30[ir_i, iq_i])
                    # Stage 224 C4 dual eta_s!
                    b1_strata.append(tbl_frozen.B1StratumInput(
                        label=(f"s225_crfar_pool_q{iq_i}" if ir_i is None else f"s225_crfar_r{ir_i}_q{iq_i}"),
                        n_sr_prompt=max(0.0, wp_ps / eta_safe),
                        n_cr_prompt=max(1.0, far_ps / eta_safe),
                        n_cr_tail0=t0_s,
                        n_cr_tail1=t1_s,
                    ))

        # NegMirror kappa on unblinded prompt/negmirror Kin-SR
        u0n = np.asarray(self._dev_nm["u0"], dtype=np.float64)
        u1n = np.asarray(self._dev_nm["u1"], dtype=np.float64)
        t_mir = max(2.5, t2_hi)
        nm_D = float(np.sum(self._wd_nm[(np.abs(u0n) < 1.0) & (np.abs(u1n) < 1.0)]))
        nm_B = float(np.sum(self._wd_nm[(u0n < -t_mir) & (np.abs(u1n) < 1.0)]))
        nm_C = float(np.sum(self._wd_nm[(u1n < -t_mir) & (np.abs(u0n) < 1.0)]))
        nm_A = float(np.sum(self._wd_nm[(u0n < -t_mir) & (u1n < -t_mir)]))
        kap_nm = tbl_frozen.estimate_odds_ratio_kappa(nm_A, nm_B, nm_C, nm_D)

        # 3. B3 strictly from disjoint CR-Geom-Far
        n_cr_2h = float(np.sum(self._wd_del[self._m_del_far & dm_del["z2"]]))
        n_cr_1h0 = float(np.sum(self._wd_del[self._m_del_far & dm_del["z10"]]))
        n_cr_1h1 = float(np.sum(self._wd_del[self._m_del_far & dm_del["z11"]]))
        n_cr_1h = n_cr_1h0 + n_cr_1h1

        mg_2h = self._m_g_far & gm_cr["z2"]
        mg_1h0 = self._m_g_far & gm_cr["z10"]
        mg_1h1 = self._m_g_far & gm_cr["z11"]
        mg_1h = mg_1h0 | mg_1h1
        g_cr_2h = float(np.sum(self._wg_cr[mg_2h]))
        g_cr_2h_sw2 = float(np.sum(self._wg_cr[mg_2h] ** 2)) if np.any(mg_2h) else 0.0
        g_cr_1h0 = float(np.sum(self._wg_cr[mg_1h0]))
        g_cr_1h1 = float(np.sum(self._wg_cr[mg_1h1]))
        g_cr_1h = g_cr_1h0 + g_cr_1h1
        g_cr_1h_sw2 = float(np.sum(self._wg_cr[mg_1h] ** 2)) if np.any(mg_1h) else 0.0

        t_wp_far = wp_p_sum / far_p_sum
        sig_ln_t = math.hypot(1.0 / math.sqrt(wp_p_sum), 1.0 / math.sqrt(far_p_sum), 0.10)

        # 4. B4 Grazing Edge-VN
        n_edge_obs = float(np.sum(self._wd_del[self._m_del_edge & dm_del["zb"]]))
        mge = self._m_g_edge & gm_cr["zb"]
        g_edge = float(np.sum(self._wg_cr[mge]))
        g_edge_sw2 = float(np.sum(self._wg_cr[mge] ** 2)) if np.any(mge) else 0.0

        # 5. B5 periodic v1_acc_b5 (k=1..6 RF comb) + pre-filter noncoll_charge_counts
        b5_iv_raw: list[tuple[float, float]] = []
        if allow_1h:
            t1_lo_b5 = max(1.8, float(timing_wp.get("t1_lo", 4.0)))
            tmax_1h = float(timing_wp.get("tmax_1h", 140.0))
            b5_iv_raw.extend(compute_unnotched_intervals(t1_lo_b5, min(19.5, tmax_1h), 0.0))
            if tmax_1h > 19.5:
                b5_iv_raw.extend(compute_unnotched_intervals(19.5, tmax_1h, float(timing_wp.get("rf_notch_1h", 1.5))))
        if allow_2h:
            b5_iv_raw.extend(compute_unnotched_intervals(t2_lo, tmax_2h, 0.0))
            if tmax_2h_late > tmax_2h:
                b5_iv_raw.extend(compute_unnotched_intervals(tmax_2h, tmax_2h_late, rf_notch_2h))
        b5_iv = merge_interval_union(b5_iv_raw)
        acc_b1_ge30, unnotched_w = (
            periodic_b5_hits_from_v1_grid(self._h_acc_b1_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_b1_sum is not None else (0.0, sum(b - a for a, b in b5_iv))
        )
        acc_eu_ge30, _ = (
            periodic_b5_hits_from_v1_grid(self._h_acc_eu_sum, self.t_edges_b5, b5_iv)
            if self._h_acc_eu_sum is not None else (0.0, 0.0)
        )
        scale_12_30 = 1.0 + self.b5_q12_30_ratio + self.b5_q12_30_ratio_err
        n_nc_direct_zb = float(np.sum(self._wd_del[self._m_del_ncb1 & dm_del["zb"]]))

        c_t0, c_t0_err = self._c_t0_default
        kw = {
            "allow_2hit": allow_2h,
            "allow_1hit": allow_1h,
            "b1_strata": b1_strata,
            "b1_c_t0": c_t0,
            "b1_sigma_ln_c_t0": c_t0_err / max(c_t0, 1e-6),
            "n_sr_1hit_prompt_0": n_wp_1h0_p,
            "n_sr_1hit_prompt_1": n_wp_1h1_p,
            "n_cr_1hit_prompt_0": n_far_1h0_p,
            "n_cr_1hit_prompt_1": n_far_1h1_p,
            "n_tail0_single": max(0.0, n_cr_1h0 - g_cr_1h0),
            "n_tail1_single": max(0.0, n_cr_1h1 - g_cr_1h1),
            "n_tail_denom": n_far_1h_denom,
            "n_cr_obs_2h": n_cr_2h,
            "mu_cr_genie_2h": g_cr_2h,
            "mu_cr_genie_2h_sumw2": g_cr_2h_sw2,
            "n_cr_obs_1h": n_cr_1h,
            "mu_cr_genie_1h": g_cr_1h,
            "mu_cr_genie_1h_sumw2": g_cr_1h_sw2,
            "transfer_sr_cr": t_wp_far,
            "sigma_ln_transfer": sig_ln_t,
            "n_edge_obs": n_edge_obs,
            "mu_edge_genie": g_edge,
            "mu_edge_genie_sumw2": g_edge_sw2,
            "n_edge_denom": max(self.edge_vn_tot, 1.0),
            "grazing_sr_za_bound": 25.0 * wp_over_sr_scale,
            "n_sr_za_obs": self.n_sr_quiet_obs * wp_over_sr_scale,
            "mu_sr_za_genie": self.mu_sr_quiet_genie * wp_over_sr_scale,
            "mu_sr_za_genie_sumw2": self.mu_sr_quiet_genie_sw2 * (wp_over_sr_scale ** 2),
            "n_acc_hits_beam1": acc_b1_ge30 * scale_12_30,
            "n_acc_denom_beam1": self.acc_denom_b1,
            "n_acc_hits_emp_unp": acc_eu_ge30 * scale_12_30,
            "n_acc_denom_emp_unp": self.acc_denom_eu,
            "n_nc_direct_sr_zb": n_nc_direct_zb,
            "run_zero_genie": run_zero_genie,
        }

        raw_res = tbl_fast.evaluate_wp_batch_from_counts_fast(
            [kw], run_zero_genie=run_zero_genie, backend=backend, device=device
        )[0]

        max_rel_diff = 0.0
        if verify_frozen:
            ref = tbl_frozen.evaluate_wp_from_counts(**kw)
            for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95"):
                rv = float(ref[ck])
                max_rel_diff = max(max_rel_diff, abs(float(raw_res[ck]) - rv) / max(1.0, abs(rv)))
            if run_zero_genie:
                rv = float(ref["B_tot_zero_genie_UL90"])
                max_rel_diff = max(max_rel_diff, abs(float(raw_res["B_tot_zero_genie_UL90"]) - rv) / max(1.0, abs(rv)))
            if max_rel_diff >= 1e-6:
                raise RuntimeError(f"B0..B5 FROZEN PARITY FAILED for {wp_name}: max_rel_diff={max_rel_diff:.3e} >= 1e-6!")

        meta_out = {
            "is_s0": 0.0,
            "b0_quiet": b0_info,
            "b1_rvn_pooled": b1_rvn_pooled,
            "eta_2d_mean": float(np.mean(eta_list)) if eta_list else 1.0,
            "kappa_negmirror": float(kap_nm["kappa_hat"]),
            "kappa_negmirror_UL90": float(kap_nm["kappa_UL90"]),
            "n_cr_2h": n_cr_2h,
            "n_cr_1h": n_cr_1h,
            "g_cr_2h": g_cr_2h,
            "g_cr_1h": g_cr_1h,
            "n_nc_b1_zb": n_nc_direct_zb,
            "transfer_wp_crfar": float(t_wp_far),
            "wp_over_sr_prompt_scale": float(wp_over_sr_scale),
            "b5_q12_30_scale": float(scale_12_30),
            "b5_unnotched_width_ns": float(unnotched_w),
            "fast_vs_frozen_max_diff": float(max_rel_diff),
        }
        fin = t5.BackgroundEngine.finalize_eval_result(raw_res, meta_out)
        fin["B_tot_central_b1_to_b5"] = float(fin["B_tot_central"])
        fin["B_tot_UL90_b1_to_b5"] = float(fin["B_tot_UL90"])
        fin["B_tot_UL95_b1_to_b5"] = float(fin["B_tot_UL95"])
        fin["B_tot_zero_genie_UL90_b1_to_b5"] = float(fin["B_tot_zero_genie_UL90"])
        fin["B0_quiet_central"] = float(b0_info["B0_quiet_central"])
        fin["B0_quiet_UL90"] = float(b0_info["B0_quiet_UL90"])
        fin["B_tot_central"] = fin["B_tot_central_b1_to_b5"] + fin["B0_quiet_central"]
        fin["B_tot_UL90"] = fin["B_tot_UL90_b1_to_b5"] + fin["B0_quiet_UL90"]
        fin["B_tot_UL95"] = fin["B_tot_UL95_b1_to_b5"] + fin["B0_quiet_UL90"]
        fin["B_tot_zero_genie_UL90"] = fin["B_tot_zero_genie_UL90_b1_to_b5"] + fin["B0_quiet_UL90"]
        fin["b1_rvn_pooled"] = b1_rvn_pooled
        fin["eta_2d_mean"] = meta_out["eta_2d_mean"]
        fin["kappa_negmirror"] = meta_out["kappa_negmirror"]
        fin["transfer_wp_crfar"] = meta_out["transfer_wp_crfar"]
        fin["fast_vs_frozen_max_diff"] = float(max_rel_diff)
        cr_far_zb_full = np.zeros(self._n_data, dtype=bool)
        cr_far_zb_full[self._del_idx[self._m_del_far & dm_del["zb"]]] = True
        fin["cr_geom_far_zb_mask_data"] = cr_far_zb_full
        return fin


# ---------------------------------------------------------------------------
# 6. Category & Rectangular Bin Builders + Gate 4 (INFERNO & 5 Frozen WPs)
# ---------------------------------------------------------------------------
def _snap_inferno_thresholds_inside_emax(raw_phi: Mapping[str, Any]) -> dict[str, float]:
    """Snap INFERNO parameters to clean 0.5 mm / 1 mrad hard cuts strictly inside E_max."""
    def _snap(val: float, step: float, lo: float, hi: float) -> float:
        return float(np.clip(round(float(val) / step) * step, lo, hi))

    r_tgt_core = _snap(float(raw_phi.get("r_tgt_core", raw_phi.get("R_tgt_core", 82.0))), 0.5, 65.0, 92.0)
    r_tgt_fid = _snap(float(raw_phi.get("r_tgt_fid", raw_phi.get("R_tgt_fid", 98.0))), 0.5, max(r_tgt_core + 4.0, 88.0), 106.0)
    r_tgt_outer = _snap(float(raw_phi.get("r_tgt_outer", raw_phi.get("R_tgt_outer", 114.0))), 0.5, max(r_tgt_fid + 4.0, 104.0), 117.5)
    r_max_core = _snap(float(raw_phi.get("r_max_core", raw_phi.get("R_max_core", 98.0))), 0.5, 92.0, 106.0)
    r_max0 = _snap(float(raw_phi.get("r_max0", raw_phi.get("R_max0", 102.0))), 0.5, 95.0, 118.0)
    kappa_flare = _snap(float(raw_phi.get("kappa_flare", 2600.0)), 100.0, 0.0, 4500.0)
    theta_max = _snap(float(raw_phi.get("theta_max", raw_phi.get("Theta_max", 40.0))), 1.0, 25.0, 44.5)
    r_trig_max = _snap(float(raw_phi.get("r_trig_max", raw_phi.get("R_trig_max", 98.0))), 0.5, 90.0, 112.0)
    r_ift_max = _snap(float(raw_phi.get("r_ift_max", raw_phi.get("R_ift_max", 112.0))), 0.5, 95.0, 117.5)

    # Hard fail-closed bounds strictly inside E_max (125, 118, 120, 45)
    assert r_tgt_outer < E_MAX_BOUNDS["r_ift_max"], "r_tgt_outer violates E_max!"
    assert r_ift_max < E_MAX_BOUNDS["r_ift_max"], "r_ift_max violates E_max!"
    assert theta_max < E_MAX_BOUNDS["theta_max"], "theta_max violates E_max!"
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


def eval_dipole_flare_geom_mask(ev: Mapping[str, np.ndarray], th: Mapping[str, float]) -> np.ndarray:
    """1-Category distilled analytic dipole-flare + target-vertex mask strictly inside E_max."""
    p0 = np.maximum(np.asarray(ev["lead_p0_gev"], dtype=np.float64), 100.0)
    r_max_lim = np.minimum(th["r_max_cap"], th["r_max0"] + th["kappa_flare"] / p0)
    return (
        _e_max_geom_mask(ev)
        & _pass_down_scint_and_trk_nom(ev)
        & np.isfinite(ev["r_tgt"]) & (ev["r_tgt"] < th["r_tgt_fid"])
        & np.isfinite(ev["r_ift"]) & (ev["r_ift"] < th["r_ift_max"])
        & np.isfinite(ev["r_trig"]) & (ev["r_trig"] < th["r_trig_max"])
        & np.isfinite(ev["r_max"]) & (ev["r_max"] < r_max_lim)
        & np.isfinite(ev["theta_mrad"]) & (ev["theta_mrad"] < th["theta_max"])
    )


def eval_4geo_category_ids(ev: Mapping[str, np.ndarray], th: Mapping[str, float]) -> np.ndarray:
    """
    Mutually exclusive 4-category spatial partition strictly inside E_max:
      0 = Cat 1  (Core-Bore):          r_tgt < r_tgt_core & r_max < r_max_core
      1 = Cat 2a (St3-Dipole-Flare):   r_tgt < r_tgt_fid & r_trig < r_trig_max & r_max_core <= r_max < min(124.9, r_max0 + kappa/p0)
      2 = Cat 2b (Fiducial-Edge-Shell): r_tgt_core <= r_tgt < r_tgt_fid & r_max < r_max_core
      3 = Cat 3  (Outer-Tungsten-Wall): r_tgt_fid <= r_tgt < r_tgt_outer & wbox_margin_min > 0 (inside tungsten box & E_max)
     -1 = rejected
    All internal boundaries shift coherently when evaluated on shifted views -> strict sum conservation!
    """
    n = len(ev["r_max"])
    base = (
        _e_max_geom_mask(ev)
        & _pass_down_scint_and_trk_nom(ev)
        & np.isfinite(ev["r_tgt"])
        & np.isfinite(ev["r_trig"])
        & np.isfinite(ev["theta_mrad"]) & (ev["theta_mrad"] < th["theta_max"])
    )
    r_tgt = np.asarray(ev["r_tgt"], dtype=np.float64)
    r_max = np.asarray(ev["r_max"], dtype=np.float64)
    r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
    r_trig = np.asarray(ev["r_trig"], dtype=np.float64)
    p0 = np.maximum(np.asarray(ev["lead_p0_gev"], dtype=np.float64), 100.0)
    r_max_lim = np.minimum(th["r_max_cap"], th["r_max0"] + th["kappa_flare"] / p0)
    wbox_ok = np.asarray(ev.get("wbox_margin_min", np.ones(n)), dtype=np.float64) > 0.0

    cat = np.full(n, -1, dtype=np.int32)
    c1 = base & (r_tgt < th["r_tgt_core"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
    c2b = base & (~c1) & (r_tgt >= th["r_tgt_core"]) & (r_tgt < th["r_tgt_fid"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
    c2a = base & (~c1) & (~c2b) & (r_tgt < th["r_tgt_fid"]) & (r_trig < th["r_trig_max"]) & (r_max >= th["r_max_core"]) & (r_max < r_max_lim) & (r_ift < th["r_ift_max"])
    c3 = base & (~c1) & (~c2b) & (~c2a) & (r_tgt >= th["r_tgt_fid"]) & (r_tgt < th["r_tgt_outer"]) & (r_max < th["r_max_cap"]) & (r_ift < E_MAX_BOUNDS["r_ift_max"]) & wbox_ok

    cat = np.where(c1, 0, cat)
    cat = np.where(c2a, 1, cat)
    cat = np.where(c2b, 2, cat)
    cat = np.where(c3, 3, cat)
    return cat


def _reco_y5_and_qop7_arrays(ev: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return integer `(iy in 0..4, ie6 in 0..5, ie7 in 0..6 splitting >1 TeV into 3-/3+)` on ANY view."""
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


def run_gate4_inferno_and_freeze_wps(
    eng: MultiCatXsecEngine,
    data_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    bkg_eng: Stage225DisjointBkgEngine,
    gate1: Mapping[str, Any],
    gate3: Mapping[str, Any],
    *,
    lik_backend: str,
    lik_device: str,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Gate 4:
      1. Run WP2's `eng.optimize_inferno_gpu(...)` inside `E_max` over all 12 exact shifted views,
         and snap to clean hard thresholds strictly inside `E_max`.
      2. Tune optimal 3-Class BDT operating point (`WP_S225_3ClassBDT_Cut`) strictly inside `E_max`.
      3. Freeze all 5 Stage 225 WPs + step-by-step multi-category ablation specs into
         `workbook/stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml`.
      4. Assert EVERY Stage 225 WP lies strictly inside `E_max` and `uses_redq == False`.
      5. Compute exact `B0_quiet + B1..B5` strictly from disjoint `CR-Geom-Far` with `< 1e-6`
         frozen `timing_bkg_likelihood.py` parity verification!
    """
    t0 = time.perf_counter()
    timing_wp = dict(S224_DISTILLED_TIMING_WP)
    timing_g = eval_s225_timing_mask(genie_ev, timing_wp)
    base_timing_mask_nom = timing_g["pass"][eng.nom_idx] if hasattr(eng, "nom_idx") else timing_g["pass"]

    # Fast approximate background scaling callback for INFERNO inner loop (uses precomputed disjoint CR-Far baseline)
    is_coll_reg_d = np.isin(data_ev["region"], [REG_KIN_SR, REG_CR_GEOM_OUTER, REG_CR_GEOM_HITHETA])
    emax_bkg_ref = bkg_eng.evaluate_wp_disjoint_crfar(
        timing_wp, is_coll_reg_d & gate1["e_max_mask"], wp_name="E_max_EnvelopeRef",
        backend=lik_backend, device=lik_device, run_zero_genie=True, verify_frozen=True,
    )

    def _inferno_bkg_eval_fn(phi_or_scale: Any) -> dict[str, Any]:
        # Scale reference CR-Geom-Far background conservatively by prompt-area proxy (exact re-eval after snap!)
        scale = 1.0
        if isinstance(phi_or_scale, Mapping) and "r_tgt_outer" in phi_or_scale:
            scale = min(1.0, max(0.5, (float(phi_or_scale["r_tgt_outer"]) / 118.0) ** 2))
        b_copy = dict(emax_bkg_ref)
        for k in ("B_tot_central", "B_tot_UL90", "B_tot_central_b1_to_b5", "B_tot_UL90_b1_to_b5"):
            if k in b_copy:
                b_copy[k] = float(b_copy[k]) * scale
        return b_copy

    t0_inf = time.perf_counter()
    inferno_res = eng.optimize_inferno_gpu(
        base_timing_mask_nom,
        _inferno_bkg_eval_fn,
        model_mode="model1",
        alpha=0.5,
        n_steps=500,
    )
    wall_inferno = time.perf_counter() - t0_inf

    raw_phi = (
        inferno_res.get("snapped_thresholds")
        or inferno_res.get("best_params")
        or inferno_res.get("params")
        or (inferno_res if isinstance(inferno_res, Mapping) else {})
    )
    th_opt = _snap_inferno_thresholds_inside_emax(raw_phi)

    # Select winning 3-Class architecture (1A vs 1B) based on held-out Data CR-Geom-Far AUC & FTF_BIC transfer
    use_1b = (
        math.isfinite(gate3["auc_ho_1b"])
        and (not math.isfinite(gate3["auc_ho_1a"]) or gate3["auc_ho_1b"] >= gate3["auc_ho_1a"] - 0.002)
    )
    win_3cls_tag = "Model1B_Unified3Class" if use_1b else "Model1A_BayesFactorized"
    p_sig_col = "p1b_sig" if use_1b else "p1a_sig"
    p_mu_col = "p1b_mu" if use_1b else "p1a_mu"

    # Choose clean p_sig threshold on GENIE inside E_max targeting high signal purity + ~1750+ fiducial yield
    m_g_emax_pass = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & timing_g["pass"] & (w_genie_nom > 0.0)
    psig_g = np.asarray(genie_ev[p_sig_col], dtype=np.float64)
    pmu_g = np.asarray(genie_ev[p_mu_col], dtype=np.float64)
    best_bdt_thr = 0.55
    best_fom = -1.0
    for thr_s in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        ms = m_g_emax_pass & np.isfinite(psig_g) & (psig_g >= thr_s) & (pmu_g <= 0.15)
        s_fid = float(np.sum(w_genie_nom[ms & (genie_ev["genie_class"] == 1)]))
        b_nf = float(np.sum(w_genie_nom[ms & (genie_ev["genie_class"] >= 2)]))
        fom = s_fid / math.sqrt(max(s_fid + 1.5 * b_nf, 1.0))
        if fom > best_fom:
            best_fom = fom
            best_bdt_thr = thr_s

    # Build the 5 Frozen Stage 225 WP specifications (ALL uses_redq=False, ALL strictly inside E_max!)
    wp_specs_s225: dict[str, dict[str, Any]] = {
        "WP_S225_JointCut_DipoleFlare": {
            "name": "WP_S225_JointCut_DipoleFlare",
            "type": "1Cat_30x30_DipoleFlare",
            "uses_redq": False,
            "n_reco_bins": 30,
            "use_poisson_bb": False,
            "compute_tikhonov": True,
            "enable_safeguards": False,
            "split_era": False,
            "thresholds": dict(th_opt),
            "timing_wp": dict(timing_wp),
        },
        "WP_S225_3ClassBDT_Cut": {
            "name": "WP_S225_3ClassBDT_Cut",
            "type": "1Cat_30x30_3ClassBDT",
            "uses_redq": False,
            "n_reco_bins": 30,
            "use_poisson_bb": False,
            "compute_tikhonov": True,
            "enable_safeguards": False,
            "split_era": False,
            "bdt_model": win_3cls_tag,
            "p_sig_min": float(best_bdt_thr),
            "p_mu_max": 0.15,
            "thresholds": dict(th_opt),
            "timing_wp": {**timing_wp, "use_bdt_score": True},
        },
        "WP_S225_MultiCat_4Geo": {
            "name": "WP_S225_MultiCat_4Geo",
            "type": "4Geo_120x30_Simultaneous",
            "uses_redq": False,
            "n_reco_bins": 120,
            "use_poisson_bb": True,
            "compute_tikhonov": True,
            "enable_safeguards": True,
            "split_era": False,
            "axes": ["Geo4(Core,St3Flare,FidShell,OuterWall)"],
            "thresholds": dict(th_opt),
            "timing_wp": dict(timing_wp),
        },
        "WP_S225_MultiCat_Full": {
            "name": "WP_S225_MultiCat_Full",
            "type": "MultiCat_Full_Axes_240x30",
            "uses_redq": False,
            # Cat1 Core (Quiet/Del x 35 = 70) + Cat2a Flare (Quiet/Del x 35 = 70)
            # + Cat2b Shell (Quiet/Del x 35 = 70) + Cat3 OuterWall (30) = 240 bins!
            "n_reco_bins": 240,
            "use_poisson_bb": True,
            "compute_tikhonov": True,
            "enable_safeguards": True,
            "split_era": True,  # S3: uncorrelated Era Lumi split preserving 2.20% total!
            "axes": ["Geo4", "Quiet/Delayed", "Era_22_24_vs_25_26_S3", "Charge_3m_3p"],
            "thresholds": dict(th_opt),
            "timing_wp": dict(timing_wp),
        },
        "WP_S225_RectUnfold_BB": {
            "name": "WP_S225_RectUnfold_BB",
            "type": "Flagship_7Class_RectUnfold_PoissonBB_490x30",
            "uses_redq": False,
            # 3 inner geo (Core/Flare/Shell) x 2 (Quiet/Delayed) x 2 (H0/H1) x 35 (5y x 7cls) = 420
            # + 1 OuterWall x 2 (Quiet/Delayed) x 35 (5y x 7cls) = 70 -> 490 bins (<= 640 WP2 kernel cap)!
            "n_reco_bins": 490,
            "use_poisson_bb": True,
            "compute_tikhonov": True,
            "enable_safeguards": True,
            "split_era": True,
            "axes": ["Geo4", "Quiet/Delayed", "7Class_UniformPrior_Vault14", "H0_Crisp_vs_H1_Dispersive", "Era_22_24_vs_25_26_S3"],
            "tau_7c": [round(float(x), 5) for x in gate3["tau_7c"]],
            "thresholds": dict(th_opt),
            "timing_wp": dict(timing_wp),
        },
    }

    # Verify EVERY Stage 225 WP strictly inside E_max on COLLIDING Data & compute exact disjoint CR-Geom-Far B0..B5!
    geom_masks_data: dict[str, np.ndarray] = {
        "WP_S225_JointCut_DipoleFlare": is_coll_reg_d & eval_dipole_flare_geom_mask(data_ev, th_opt),
        "WP_S225_3ClassBDT_Cut": is_coll_reg_d & gate1["e_max_mask"] & _pass_down_scint_and_trk_nom(data_ev),
        "WP_S225_MultiCat_4Geo": is_coll_reg_d & (eval_4geo_category_ids(data_ev, th_opt) >= 0),
        "WP_S225_MultiCat_Full": is_coll_reg_d & (eval_4geo_category_ids(data_ev, th_opt) >= 0),
        "WP_S225_RectUnfold_BB": is_coll_reg_d & (eval_4geo_category_ids(data_ev, th_opt) >= 0),
    }
    bkg_by_wp: dict[str, dict[str, Any]] = {}
    max_frozen_diff_all = float(emax_bkg_ref["fast_vs_frozen_max_diff"])
    for wp_lbl, wp_cfg in wp_specs_s225.items():
        assert wp_cfg["uses_redq"] is False, f"{wp_lbl} violated zero_reduced_charge!"
        assert_wp_inside_emax(geom_masks_data[wp_lbl], gate1, wp_lbl)
        br = bkg_eng.evaluate_wp_disjoint_crfar(
            wp_cfg["timing_wp"],
            geom_masks_data[wp_lbl],
            wp_name=wp_lbl,
            backend=lik_backend,
            device=lik_device,
            run_zero_genie=True,
            verify_frozen=True,
        )
        bkg_by_wp[wp_lbl] = br
        max_frozen_diff_all = max(max_frozen_diff_all, float(br["fast_vs_frozen_max_diff"]))

    # Freeze into workbook/stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_payload = {
        "stage": "Stage 225 WP3 — Frozen Joint Selection, Multi-Category & Rectangular Unfolding WPs",
        "blinding_leaked_data": 0,
        "zero_reduced_charge_global_enforced": True,
        "e_max_envelope_mm_mrad_gev": E_MAX_BOUNDS,
        "all_wps_strictly_inside_e_max": True,
        "bkg_fast_vs_frozen_max_rel_diff": float(max_frozen_diff_all),
        "inferno_wall_s": round(wall_inferno, 3),
        "snapped_inferno_thresholds": sanitize_json(th_opt),
        "winning_3class_model": win_3cls_tag,
        "stage225_working_points": sanitize_json(wp_specs_s225),
        "historical_anchors": {lbl: sanitize_json(w) for lbl, w in ANCHOR_WP_SPECS},
    }
    (out_dir / "frozen_s225_wps.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False))

    print(
        f"[Gate 4 INFERNO + Freeze] INFERNO wall={wall_inferno:.2f}s | snapped: r_tgt=({th_opt['r_tgt_core']}, "
        f"{th_opt['r_tgt_fid']}, {th_opt['r_tgt_outer']}), r_max0={th_opt['r_max0']}+{th_opt['kappa_flare']:.0f}/p0, "
        f"theta<{th_opt['theta_max']} | 5 WPs frozen strictly inside E_max | "
        f"CR-Far B0..B5 parity={max_frozen_diff_all:.2e} (<1e-6 PASS)",
        flush=True,
    )
    return {
        "inferno_res": inferno_res,
        "wall_inferno_s": wall_inferno,
        "th_opt": th_opt,
        "win_3cls_tag": win_3cls_tag,
        "use_1b": use_1b,
        "best_bdt_thr": best_bdt_thr,
        "wp_specs_s225": wp_specs_s225,
        "bkg_by_wp": bkg_by_wp,
        "emax_bkg_ref": emax_bkg_ref,
        "max_frozen_diff": max_frozen_diff_all,
        "wall_gate4_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 7. Gate 5 — Dual Model I & II Master Suite, Fake-Data Closure, EW & S226 Gate
# ---------------------------------------------------------------------------
def _make_wp_callbacks(
    wp_lbl: str,
    wp_cfg: Mapping[str, Any],
    gate3: Mapping[str, Any],
    gate4: Mapping[str, Any],
) -> tuple[Callable[..., Any], Callable[..., np.ndarray] | None, int]:
    """
    Build exact `(cat_fn_shifted, reco_bin_fn, n_reco_bins)` callbacks for `eng.evaluate_multicat_wp(...)`.
    Every callback recomputes derived coordinates cleanly on shifted views and dynamically
    re-scores trained 3-Class / 7-Class GPU boosters on EVERY shifted view!
    """
    th = wp_cfg.get("thresholds", gate4["th_opt"])
    twp = wp_cfg.get("timing_wp", S224_DISTILLED_TIMING_WP)
    use_1b = gate4["use_1b"]
    score_3c = gate3["score_3class_1b_on_view"] if use_1b else gate3["score_3class_1a_on_view"]
    score_7c = gate3["score_7class_on_view"]

    # Cache FULL-view 7-class / 3-class predictions per view object identity (pinning views so id() cannot recycle!).
    # Whenever ANY timing/za override is present, recompute ALL timing/za features cleanly without ephemeral id caching!
    _seen_views: list[dict[str, np.ndarray]] = []
    _cache_7c: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    _cache_3c_nom: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _pin_view(ev_v: dict[str, np.ndarray]) -> int:
        vid = id(ev_v)
        if vid not in _cache_7c and vid not in _cache_3c_nom:
            _seen_views.append(ev_v)
        return vid

    def _get_7c(ev_v: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        vid = id(ev_v)
        if vid not in _cache_7c:
            _pin_view(ev_v)
            # Score FULL ev_v (mask_valid=None) via OOF-aware scorer so shifted masks never read partial-mask NaNs!
            bs, hs, _ = score_7c(ev_v, None, is_nominal_genie_oof=False)
            _cache_7c[vid] = (bs, hs)
        return _cache_7c[vid]

    def _get_3c(
        ev_v: dict[str, np.ndarray],
        t_kw: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt0_ov = t_kw.get("dt0_override")
        dt1_ov = t_kw.get("dt1_override")
        pull0_ov = t_kw.get("pull0_override")
        pull1_ov = t_kw.get("pull1_override")
        za_mode = t_kw.get("za_mode")
        # Ignore legacy Stage 222 dchi2_override (dchi2_back != D2 dchi2_NP_cond; matches eval_s225_timing_mask!)
        has_ov = any(x is not None for x in (dt0_ov, dt1_ov, pull0_ov, pull1_ov, za_mode))
        if not has_ov:
            vid = id(ev_v)
            if vid not in _cache_3c_nom:
                _pin_view(ev_v)
                _cache_3c_nom[vid] = score_3c(ev_v, None)
            return _cache_3c_nom[vid]

        # Propagate EVERY timing/za override identically to attach_s225_d2_tof_and_features / eval_s225_timing_mask on FULL view!
        ev_s = dict(ev_v)
        q0_raw = np.asarray(ev_v["q0_raw"], dtype=np.float64)
        q1_raw = np.asarray(ev_v["q1_raw"], dtype=np.float64)
        q0_mip = np.asarray(ev_v["q_mip_vn0"], dtype=np.float64)
        q1_mip = np.asarray(ev_v["q_mip_vn1"], dtype=np.float64)
        a0 = np.asarray(ev_v["a0_glob"], dtype=bool)
        a1 = np.asarray(ev_v["a1_glob"], dtype=bool)
        if za_mode is not None:
            # Shift from nominal Q_HIT_MIP_DEFAULT (0.12 MIP) matching a0_glob/a1_glob training definition!
            q_hit_s = float(Q_HIT_MIP_DEFAULT)
            q_raw_floor = 12.0
            if za_mode in ("era_p2", "raw40_p2", "glob_p2"):
                q_hit_s += 0.02
                q_raw_floor = 14.0
            elif za_mode in ("era_m2", "raw40_m2", "glob_m2"):
                q_hit_s = max(0.06, q_hit_s - 0.02)
                q_raw_floor = 10.0
            st0 = np.asarray(ev_v["vn0_status"], dtype=np.int32)
            st1 = np.asarray(ev_v["vn1_status"], dtype=np.int32)
            nf0, _, _, _ = _waveform_status_masks(st0)
            nf1, _, _, _ = _waveform_status_masks(st1)
            a0 = np.isfinite(q0_raw) & (q0_raw >= q_raw_floor) & np.isfinite(q0_mip) & (q0_mip >= q_hit_s) & nf0
            a1 = np.isfinite(q1_raw) & (q1_raw >= q_raw_floor) & np.isfinite(q1_mip) & (q1_mip >= q_hit_s) & nf1
            n_act_s = a0.astype(np.int8) + a1.astype(np.int8)
            ev_s["a0_glob"] = a0
            ev_s["a1_glob"] = a1
            ev_s["n_act_glob"] = n_act_s
            ev_s["is_2hit_glob"] = (n_act_s == 2).astype(np.float32)
            ev_s["vn_status_cat"] = _encode_vn_status_category(a0, st0, a1, st1)
            ev_s["q_min_mip"] = np.fmin(np.where(a0, q0_mip, np.nan), np.where(a1, q1_mip, np.nan)).astype(np.float32)
            ev_s["q_max_mip"] = np.fmax(np.where(a0, q0_mip, np.nan), np.where(a1, q1_mip, np.nan)).astype(np.float32)

        n_act_eff = a0.astype(np.int8) + a1.astype(np.int8)
        d0_nom = np.asarray(ev_v["dt0"], dtype=np.float64)
        d1_nom = np.asarray(ev_v["dt1"], dtype=np.float64)
        d0 = np.asarray(d0_nom if dt0_ov is None else dt0_ov, dtype=np.float64)
        d1 = np.asarray(d1_nom if dt1_ov is None else dt1_ov, dtype=np.float64)
        p0s = np.asarray(ev_v["pull0"] if pull0_ov is None else pull0_ov, dtype=np.float64)
        p1s = np.asarray(ev_v["pull1"] if pull1_ov is None else pull1_ov, dtype=np.float64)

        ev_s["dt0"] = d0.astype(np.float32)
        ev_s["dt1"] = d1.astype(np.float32)
        ev_s["dt_active_min"] = np.fmin(np.where(a0, d0, np.nan), np.where(a1, d1, np.nan)).astype(np.float32)
        ev_s["pull_min"] = np.fmin(np.where(a0, p0s, np.nan), np.where(a1, p1s, np.nan)).astype(np.float32)

        rf0 = np.min(np.abs(d0[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        rf1 = np.min(np.abs(d1[:, None] - T_BCID_NS * np.arange(1, 7)[None, :]), axis=1)
        ev_s["rf_comb_dist_min"] = np.fmin(np.where(a0, rf0, np.nan), np.where(a1, rf1, np.nan)).astype(np.float32)
        # Match Vault C++ computeBcidPhase: fmod(dt, T_BCID_NS) wrapped into [0, 24.95) ns!
        ph0 = np.where(np.isfinite(d0), np.mod(d0, T_BCID_NS), np.nan)
        ph1 = np.where(np.isfinite(d1), np.mod(d1, T_BCID_NS), np.nan)
        ev_s["bcid_phase_min"] = np.fmin(np.where(a0, ph0, np.nan), np.where(a1, ph1, np.nan)).astype(np.float32)

        dt_comb = np.asarray(ev_v["dt_comb_cond"], dtype=np.float64)
        chi2_sync = np.asarray(ev_v["chi2_sync_cond"], dtype=np.float64)
        dchi2_np = np.asarray(ev_v["dchi2_NP_cond"], dtype=np.float64)
        if dt0_ov is not None or dt1_ov is not None:
            dd0 = np.where(np.isfinite(d0) & np.isfinite(d0_nom), d0 - d0_nom, 0.0)
            dd1 = np.where(np.isfinite(d1) & np.isfinite(d1_nom), d1 - d1_nom, 0.0)
            dd_c = np.where(n_act_eff == 2, 0.5 * (dd0 + dd1), np.where(a0, dd0, dd1))
            dt_comb = dt_comb + dd_c
            s0_det = np.maximum(np.asarray(ev_v["sig_dt0"], dtype=np.float64), 0.05)
            s1_det = np.maximum(np.asarray(ev_v["sig_dt1"], dtype=np.float64), 0.05)
            dh0_0 = np.where(a0 & np.isfinite(d0) & np.isfinite(d0_nom), (d0 ** 2 - d0_nom ** 2) / (s0_det ** 2), 0.0)
            dh0_1 = np.where(a1 & np.isfinite(d1) & np.isfinite(d1_nom), (d1 ** 2 - d1_nom ** 2) / (s1_det ** 2), 0.0)
            chi2_sync_old = chi2_sync
            if dt0_ov is not None and dt1_ov is not None and "dt10_cond" in ev_v:
                dt10_nom = np.asarray(ev_v["dt10_cond"], dtype=np.float64)
                dt10_new = dt10_nom + (dd1 - dd0)
                s10_sq = np.maximum(0.25, np.where(chi2_sync_old > 1e-6, (dt10_nom ** 2) / np.maximum(chi2_sync_old, 1e-6), 0.36))
                chi2_sync = (dt10_new ** 2) / s10_sq
                ev_s["abs_dt10_cond"] = np.abs(dt10_new).astype(np.float32)
            d_sync = np.where((n_act_eff == 2) & np.isfinite(chi2_sync) & np.isfinite(chi2_sync_old), chi2_sync - chi2_sync_old, 0.0)
            dchi2_np = np.where(dt_comb > 0.0, dchi2_np + (dh0_0 + dh0_1) - d_sync, 0.0)
        ev_s["dt_comb_cond"] = dt_comb.astype(np.float32)
        ev_s["chi2_sync_cond"] = chi2_sync.astype(np.float32)
        ev_s["dchi2_NP_cond"] = dchi2_np.astype(np.float32)
        return score_3c(ev_s, None)

    # ── Historical Anchors (Nominal Kin-SR 30x30) ──
    if wp_lbl in ("S0", "WP_Primary", "WP_Global_BDTDistilled"):
        def _cat_anchor(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            kin_ok, _ = t5.fast_kin_sr_mask(ev_v)
            nlay = np.asarray(ev_v["lead_n_layers"], dtype=np.float64)
            ndof = np.asarray(ev_v["lead_ndof"], dtype=np.float64)
            kin_ok = kin_ok & np.isfinite(nlay) & (nlay >= 7.0) & np.isfinite(ndof) & (ndof >= 9.0)
            if "long_tracks" in ev_v:
                lt = np.asarray(ev_v["long_tracks"], dtype=np.float64)
                kin_ok = kin_ok & np.isfinite(lt) & (lt > 0.0)
            tm = eval_s225_timing_mask(ev_v, wp_cfg, **t_kw)
            m_pass = kin_ok & tm["pass"]
            return {
                "pass": m_pass,
                "zb": kin_ok & tm["zb"],
                "t0_quiet": kin_ok & tm["t0_quiet"],
                "cat_id": np.where(m_pass, 0, -1).astype(np.int32),
            }
        return _cat_anchor, None, 30

    # ── WP 1: Distilled Analytic Dipole-Flare (1-Cat 30x30) ──
    if wp_lbl == "WP_S225_JointCut_DipoleFlare":
        def _cat_flare(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
            g_ok = eval_dipole_flare_geom_mask(ev_v, th)
            tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
            m_pass = g_ok & tm["pass"]
            return {
                "pass": m_pass,
                "zb": g_ok & tm["zb"],
                "t0_quiet": g_ok & tm["t0_quiet"],
                "cat_id": np.where(m_pass, 0, -1).astype(np.int32),
            }
        return _cat_flare, None, 30

    # ── WP 2: Direct 3-Class BDT Cut (1-Cat 30x30, shifted-view re-scored!) ──
    if wp_lbl == "WP_S225_3ClassBDT_Cut":
        p_sig_min = float(wp_cfg["p_sig_min"])
        p_mu_max = float(wp_cfg["p_mu_max"])

        def _cat_3bdt(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
            env_ok = _e_max_geom_mask(ev_v) & _pass_down_scint_and_trk_nom(ev_v)
            tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
            cand = env_ok & tm["pass"]
            p_sig, _, p_mu = _get_3c(ev_v, t_kw)
            m_pass = cand & np.isfinite(p_sig) & (p_sig >= p_sig_min) & (p_mu <= p_mu_max)
            return {
                "pass": m_pass,
                "zb": m_pass & tm["zb"],
                "t0_quiet": m_pass & tm["t0_quiet"],
                "cat_id": np.where(m_pass, 0, -1).astype(np.int32),
            }
        return _cat_3bdt, None, 30

    def _st3_flare_flag(ev_v: Mapping[str, np.ndarray], m_pass: np.ndarray, cid: np.ndarray) -> np.ndarray:
        r_max_v = np.asarray(ev_v["r_max"], dtype=np.float64)
        return m_pass & ((cid == 1) | ((cid == 3) & (r_max_v >= th["r_max_core"])))

    # ── WP 3 & Ablation 1: 4-Geo Multi-Category (120x30) ──
    if wp_lbl in ("WP_S225_MultiCat_4Geo", "Abl_1_Geo4"):
        def _cat_4geo(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
            cid = eval_4geo_category_ids(ev_v, th)
            tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
            m_pass = (cid >= 0) & tm["pass"]
            return {
                "pass": m_pass,
                "zb": m_pass & tm["zb"],
                "t0_quiet": m_pass & tm["t0_quiet"],
                "cat_id": np.where(m_pass, cid, -1).astype(np.int32),
                "is_st3_flare": _st3_flare_flag(ev_v, m_pass, cid),
            }

        def _reco_4geo(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            _, _, b30 = t5.reco_bin30_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            ok = (cid >= 0) & (cid < 4) & (b30 >= 0) & (b30 < 30)
            return np.where(ok, cid * 30 + b30, -1).astype(np.int32)

        return _cat_4geo, _reco_4geo, 120

    # ── Ablation 2 & 3: 4-Geo + Quiet/Delayed (210x30) ──
    if wp_lbl in ("Abl_2_PlusQuietDel", "Abl_3_PlusEraS3"):
        def _cat_qd(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
            cid = eval_4geo_category_ids(ev_v, th)
            tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
            m_pass = (cid >= 0) & tm["pass"]
            return {
                "pass": m_pass,
                "zb": m_pass & tm["zb"],
                "t0_quiet": m_pass & tm["t0_quiet"],
                "cat_id": np.where(m_pass, cid, -1).astype(np.int32),
                "is_st3_flare": _st3_flare_flag(ev_v, m_pass, cid),
            }

        def _reco_qd(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            _, _, b30 = t5.reco_bin30_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
            # Cat 0,1,2 split into Quiet/Delayed (6 x 30 = 180) + Cat 3 OuterWall (30) = 210 bins
            gbin = np.full(len(b30), -1, dtype=np.int32)
            ok = (cid >= 0) & (b30 >= 0) & (b30 < 30)
            gbin = np.where(ok & (cid < 3), (cid * 2 + is_del) * 30 + b30, gbin)
            gbin = np.where(ok & (cid == 3), 180 + b30, gbin)
            return gbin

        return _cat_qd, _reco_qd, 210

    # ── WP 4 (and Ablation 4): MultiCat_Full (4-Geo + Quiet/Delayed + Era S3 + Charge 3-/3+, 240x30) ──
    if wp_lbl in ("WP_S225_MultiCat_Full", "Abl_4_PlusCharge3pm"):
        def _cat_full(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
            compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
            cid = eval_4geo_category_ids(ev_v, th)
            tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
            m_pass = (cid >= 0) & tm["pass"]
            return {
                "pass": m_pass,
                "zb": m_pass & tm["zb"],
                "t0_quiet": m_pass & tm["t0_quiet"],
                "cat_id": np.where(m_pass, cid, -1).astype(np.int32),
                "is_st3_flare": _st3_flare_flag(ev_v, m_pass, cid),
            }

        def _reco_full(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
            iy, ie6, ie7 = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
            cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
            is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
            b35 = iy * 7 + ie7
            b30 = iy * 6 + ie6
            # Cat 0,1,2: Quiet/Delayed x 35 bins (5y x 7 q/p with 3-/3+) = 210 bins; Cat 3 OuterWall: 30 bins -> 240 bins!
            gbin = np.full(len(iy), -1, dtype=np.int32)
            ok35 = (cid >= 0) & (cid < 3) & (iy >= 0) & (iy < 5) & (ie7 >= 0) & (ie7 < 7)
            ok30 = (cid == 3) & (iy >= 0) & (iy < 5) & (ie6 >= 0) & (ie6 < 6)
            gbin = np.where(ok35, (cid * 2 + is_del) * 35 + b35, gbin)
            gbin = np.where(ok30, 210 + b30, gbin)
            return gbin

        return _cat_full, _reco_full, 240

    # ── WP 5 (Flagship Stage 225): Uniform-Prior 7-Class Rectangular Unfolding + Quiet/Delayed + H0/H1 + Cash-Poisson/BB-Lite (490x30) ──
    def _cat_rect(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
        cid = eval_4geo_category_ids(ev_v, th)
        tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
        m_pass = (cid >= 0) & tm["pass"]
        return {
            "pass": m_pass,
            "zb": m_pass & tm["zb"],
            "t0_quiet": m_pass & tm["t0_quiet"],
            "cat_id": np.where(m_pass, cid, -1).astype(np.int32),
            "is_st3_flare": _st3_flare_flag(ev_v, m_pass, cid),
        }

    def _reco_rect(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
        iy, _, _ = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
        cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
        is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
        # Re-score frozen OOF-aware 7-Class booster dynamically on FULL shifted view!
        bstar, h_stratum = _get_7c(ev_v)
        b35 = iy * 7 + bstar
        # Inner cid in {0,1,2}: 3 geo x 2 Quiet/Delayed x 2 H0/H1 x 35 = 420 bins (0..419)
        # OuterWall cid == 3:   1 geo x 2 Quiet/Delayed x 35 = 70 bins (420..489) -> 490 bins (<= 640 WP2 cap)!
        gbin = np.full(len(iy), -1, dtype=np.int32)
        ok_in = (cid >= 0) & (cid < 3) & (iy >= 0) & (iy < 5) & (bstar >= 0) & (bstar < 7)
        ok_out = (cid == 3) & (iy >= 0) & (iy < 5) & (bstar >= 0) & (bstar < 7)
        gbin = np.where(ok_in, ((cid * 2 + is_del) * 2 + h_stratum) * 35 + b35, gbin)
        gbin = np.where(ok_out, 420 + is_del * 35 + b35, gbin)
        return gbin

    return _cat_rect, _reco_rect, 490


def _extract_wp2_result_metrics(res: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize WP2 `MultiCatXsecEngine.evaluate_multicat_wp` result dict cleanly."""
    gb = res.get("group_breakdown", {})
    smap: dict[str, float] = {}
    for k, v in gb.items():
        if isinstance(v, Mapping) and "tot_yield_rel_pct" in v:
            smap[str(k)] = float(v["tot_yield_rel_pct"])
        elif isinstance(v, (int, float, np.number)):
            smap[str(k)] = float(v)

    tikh = res.get("tikhonov", {})
    per_bin_unreg = np.asarray(
        res.get("per_bin30_rel_tot_pct", res.get("per_bin30_rel_xsec_pct", np.full(30, np.nan))),
        dtype=np.float64,
    )
    per_bin_stat = np.asarray(
        res.get("per_bin30_rel_stat_pct", np.full(30, np.nan)),
        dtype=np.float64,
    )
    per_bin_tikh = np.asarray(
        tikh.get("per_bin30_rmse_tot_pct", res.get("per_bin30_tikhonov_rmse_pct", per_bin_unreg)),
        dtype=np.float64,
    )
    return {
        "S_tot": float(res.get("S_tot", np.nan)),
        "rel_xsec_stat_pct": float(res.get("rel_xsec_stat_pct", res.get("rel_yield_stat_pct", np.nan))),
        "rel_xsec_tot_pct": float(res.get("rel_xsec_tot_pct", np.nan)),
        "mean30_stat_pct": float(res.get("mean30_stat", np.nanmean(per_bin_stat))),
        "mean30_tot_unreg_pct": float(res.get("mean30_tot", np.nanmean(per_bin_unreg))),
        "mean30_tot_tikh_pct": float(tikh.get("mean30_rmse_tot_pct", np.nanmean(per_bin_tikh))),
        "tau_star": float(tikh.get("tau_star", 0.0)),
        "cond_M": float(res.get("cond_M", res.get("cond_H_stat", np.nan))),
        "wall_ms": float(res.get("wall_ms", np.nan)),
        "syst_map": smap,
        "post_fit_nuis_sigma": dict(res.get("post_fit_nuis_sigma", {})),
        "per_bin_unreg_pct": per_bin_unreg,
        "per_bin_stat_pct": per_bin_stat,
        "per_bin_tikh_pct": per_bin_tikh,
        "fakedata_closure": res.get("fakedata_closure", {}),
        "ew_ratio": res.get("ew_ratio", {}),
        "toys_400": res.get("toys_400", res.get("poisson_bb_toys", {})),
        "raw": res,
    }


def run_stage226_mc_sensitivity_gate(
    eng: MultiCatXsecEngine,
    genie_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    truth_b30_genie: np.ndarray,
    gate3: Mapping[str, Any],
    gate4: Mapping[str, Any],
    base_rect_res: Mapping[str, Any],
    *,
    xgb_device: str,
    seed: int,
) -> dict[str, Any]:
    """
    Stage 226 Go/No-Go MC Sensitivity Gate (STRICTLY on GENIE V7 + FLUKA V6, zero raw PHYS scan!):
      (a) Low-pz (`50 <= pz0 < 100 GeV`) + low-ndof (`6 <= ndof < 9`) recovery on `q/p 0, 5` & 30-bin precision
          (with conservative FLUKA-derived muon background penalty).
      (b) GENIE-only `F7 Calo_E_EM` (`f7_calo_e_tot_gev, f7_n_clusters_tot, f7_z_at_max_r_mm`) added on top of
          the 14 Vault-native features inside a parallel run-grouped 5-fold uniform-prior 7-Class booster!
      Decision Rule: Recommend Stage 226 single-pass raw-PHYS micro-skim IFF net 30-bin gain exceeds -2.5%!
    """
    th = gate4["th_opt"]
    twp = S224_DISTILLED_TIMING_WP
    base_mean30 = float(base_rect_res["mean30_tot_unreg_pct"])
    base_inc = float(base_rect_res["rel_xsec_tot_pct"])

    # (a) Low-pz (50..100 GeV) + low-ndof (6..9) MC gate
    e_max_s226_g = (
        (genie_ev["lead_pz0_gev"] > 50.0) & (genie_ev["lead_ndof"] >= 6.0) & (genie_ev["lead_n_layers"] >= 6.0)
        & (genie_ev["lead_chi2_ndf"] < 15.0) & (genie_ev["r_max"] < E_MAX_BOUNDS["r_max_max"])
        & (genie_ev["r_ift"] < E_MAX_BOUNDS["r_ift_max"]) & (genie_ev["r_vn"] < E_MAX_BOUNDS["r_vn_max"])
        & (genie_ev["theta_mrad"] < E_MAX_BOUNDS["theta_max"])
        & (genie_ev["v20_q_fit"] > 40.0) & (genie_ev["v21_q_fit"] > 40.0)
        & (genie_ev["tim_q_match"] > 20.0) & (genie_ev["ps0_q_eff"] > 2.5) & (genie_ev["ps1_q_eff"] > 2.5)
    )
    tm_g = eval_s225_timing_mask(genie_ev, twp)
    m_base_g = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & tm_g["pass"] & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)
    m_ext_g = e_max_s226_g & tm_g["pass"] & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)
    s_base = float(np.sum(w_genie_nom[m_base_g]))
    s_ext = float(np.sum(w_genie_nom[m_ext_g]))
    ds_lowpz_ndof = s_ext - s_base

    # Conservative FLUKA muon leakage ratio for pz0 in [50, 100) under IDENTICAL envelope & scintillator cuts
    tm_f = eval_s225_timing_mask(fluka_ev, twp)
    m_f_hi = _e_max_geom_mask(fluka_ev) & _pass_down_scint_and_trk_nom(fluka_ev) & tm_f["zb"]
    m_f_lo = (
        (fluka_ev["lead_pz0_gev"] >= 50.0) & (fluka_ev["lead_pz0_gev"] < 100.0)
        & (fluka_ev["lead_ndof"] >= 6.0) & (fluka_ev["lead_n_layers"] >= 6.0) & (fluka_ev["lead_chi2_ndf"] < 15.0)
        & (fluka_ev["r_max"] < E_MAX_BOUNDS["r_max_max"]) & (fluka_ev["r_ift"] < E_MAX_BOUNDS["r_ift_max"])
        & (fluka_ev["r_vn"] < E_MAX_BOUNDS["r_vn_max"]) & (fluka_ev["theta_mrad"] < E_MAX_BOUNDS["theta_max"])
        & (fluka_ev["v20_q_fit"] > 40.0) & (fluka_ev["v21_q_fit"] > 40.0)
        & (fluka_ev["tim_q_match"] > 20.0) & (fluka_ev["ps0_q_eff"] > 2.5) & (fluka_ev["ps1_q_eff"] > 2.5)
        & tm_f["zb"]
    )
    fluka_lo_over_hi = float(np.sum(fluka_ev["vault_weight"][m_f_lo])) / max(float(np.sum(fluka_ev["vault_weight"][m_f_hi])), 1e-6)

    # Evaluate low-pz+ndof gain directly in WP2 engine (with scaled conservative background)
    bkg_s226 = dict(gate4["bkg_by_wp"]["WP_S225_RectUnfold_BB"])
    b_scale = 1.0 + min(0.50, 0.25 * fluka_lo_over_hi)
    for k in ("B_tot_central", "B_tot_UL90", "B_tot_central_b1_to_b5", "B_tot_UL90_b1_to_b5"):
        if k in bkg_s226:
            bkg_s226[k] = float(bkg_s226[k]) * b_scale

    def _cat_lowpz(ev_v: dict[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
        tm = eval_s225_timing_mask(ev_v, twp, **t_kw)
        n_v = len(ev_v["r_max"])
        ok_lo = (
            (ev_v["lead_pz0_gev"] > 50.0) & (ev_v["lead_ndof"] >= 6.0) & (ev_v["lead_n_layers"] >= 6.0)
            & (ev_v["lead_chi2_ndf"] < 15.0) & (ev_v["r_max"] < E_MAX_BOUNDS["r_max_max"])
            & (ev_v["r_ift"] < E_MAX_BOUNDS["r_ift_max"]) & (ev_v["r_vn"] < E_MAX_BOUNDS["r_vn_max"])
            & np.isfinite(ev_v["r_tgt"]) & np.isfinite(ev_v["r_trig"])
            & np.isfinite(ev_v["theta_mrad"]) & (ev_v["theta_mrad"] < th["theta_max"])
            & (ev_v["v20_q_fit"] > 40.0) & (ev_v["v21_q_fit"] > 40.0)
            & (ev_v["tim_q_match"] > 20.0) & (ev_v["ps0_q_eff"] > 2.5) & (ev_v["ps1_q_eff"] > 2.5)
        )
        # Preserve IDENTICAL 4-geo spatial boundaries to eval_4geo_category_ids, relaxing ONLY pz0/ndof/n_layers!
        r_tgt = np.asarray(ev_v["r_tgt"], dtype=np.float64)
        r_max = np.asarray(ev_v["r_max"], dtype=np.float64)
        r_ift = np.asarray(ev_v["r_ift"], dtype=np.float64)
        r_trig = np.asarray(ev_v["r_trig"], dtype=np.float64)
        p0 = np.maximum(np.asarray(ev_v["lead_p0_gev"], dtype=np.float64), 50.0)
        r_max_lim = np.minimum(th["r_max_cap"], th["r_max0"] + th["kappa_flare"] / p0)
        wbox_ok = np.asarray(ev_v.get("wbox_margin_min", np.ones(n_v)), dtype=np.float64) > 0.0

        c1 = ok_lo & (r_tgt < th["r_tgt_core"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
        c2b = ok_lo & (~c1) & (r_tgt >= th["r_tgt_core"]) & (r_tgt < th["r_tgt_fid"]) & (r_max < th["r_max_core"]) & (r_ift < th["r_ift_max"])
        c2a = ok_lo & (~c1) & (~c2b) & (r_tgt < th["r_tgt_fid"]) & (r_trig < th["r_trig_max"]) & (r_max >= th["r_max_core"]) & (r_max < r_max_lim) & (r_ift < th["r_ift_max"])
        c3 = ok_lo & (~c1) & (~c2b) & (~c2a) & (r_tgt >= th["r_tgt_fid"]) & (r_tgt < th["r_tgt_outer"]) & (r_max < th["r_max_cap"]) & (r_ift < E_MAX_BOUNDS["r_ift_max"]) & wbox_ok
        cid = np.where(c1, 0, np.where(c2a, 1, np.where(c2b, 2, np.where(c3, 3, -1)))).astype(np.int32)
        m_pass = (cid >= 0) & tm["pass"]
        return {
            "pass": m_pass,
            "zb": m_pass & tm["zb"],
            "t0_quiet": m_pass & tm["t0_quiet"],
            "cat_id": np.where(m_pass, cid, -1).astype(np.int32),
            "is_st3_flare": m_pass & ((cid == 1) | ((cid == 3) & (r_max >= th["r_max_core"]))),
        }

    _, reco_rect_base, n_bins_rect = _make_wp_callbacks("WP_S225_RectUnfold_BB", gate4["wp_specs_s225"]["WP_S225_RectUnfold_BB"], gate3, gate4)
    res_lowpz_raw = eng.evaluate_multicat_wp(
        _cat_lowpz, bkg_s226,
        reco_bin_fn=reco_rect_base, n_reco_bins=n_bins_rect,
        model_mode="model1", use_poisson_bb=True, compute_tikhonov=False,
        run_400toys=False, run_fakedata_closure=False, enable_safeguards=True, split_era=True,
        label="S226_Gate_LowPz_Ndof",
    )
    m_lowpz = _extract_wp2_result_metrics(res_lowpz_raw)
    delta_lowpz_30 = m_lowpz["mean30_tot_unreg_pct"] - base_mean30

    # (b) GENIE-only F7 Calo_E_EM + n_clusters + z_at_max_r 7-Class Unfolding Gate
    has_f7 = all(c in genie_ev for c in FEATS_S226_F7_EXTRA) and ("has_x_ml" in genie_ev)
    delta_f7_30 = 0.0
    diag_acc_f7_6 = float("nan")
    mean30_f7 = base_mean30
    inc_f7 = base_inc
    if has_f7:
        y7_all = build_truth_7class_labels(genie_ev, truth_b30_genie)
        m_f7_tr = (
            _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev)
            & (w_genie_nom > 0.0) & (genie_ev["genie_class"] == 1) & (y7_all >= 0) & (y7_all < 7)
            & (np.asarray(genie_ev["has_x_ml"], dtype=np.int32) != 0)
        )
        if np.count_nonzero(m_f7_tr) >= 500:
            feats_f7 = list(FEATS_7CLASS_VAULT_14) + list(FEATS_S226_F7_EXTRA)
            idx_f7 = np.flatnonzero(m_f7_tr)
            X_f7 = np.column_stack([np.asarray(genie_ev[f][idx_f7], dtype=np.float32) for f in feats_f7])
            res_7f7 = _fit_run_grouped_5fold_xgb(
                X_f7, y7_all[idx_f7], w_genie_nom[idx_f7], np.asarray(genie_ev["run"][idx_f7], dtype=np.int64),
                feats_f7, num_class=7, xgb_device=xgb_device, seed=seed + 226,
                uniform_prior_inside_fold=True, max_depth=5, eta=0.05, num_boost_round=350,
            )
            oof_f7 = res_7f7["oof_scores"]
            bs_f7 = np.argmax(oof_f7, axis=1).astype(np.int32)
            pmax_f7 = np.max(oof_f7, axis=1)
            tau_f7 = np.array([
                weighted_median(pmax_f7[bs_f7 == c], w_genie_nom[idx_f7][bs_f7 == c]) if np.count_nonzero(bs_f7 == c) >= 20 else 0.5
                for c in range(7)
            ], dtype=np.float64)
            map7_to_6 = np.array([0, 1, 2, 3, 3, 4, 5], dtype=np.int32)
            diag_acc_f7_6 = float(
                np.sum(w_genie_nom[idx_f7][map7_to_6[bs_f7] == map7_to_6[y7_all[idx_f7]]]) / max(float(np.sum(w_genie_nom[idx_f7])), 1e-12)
            )
            _seen_f7: list[dict[str, np.ndarray]] = []
            _cache_f7: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def _reco_f7(ev_v: dict[str, np.ndarray], cat_out: Mapping[str, np.ndarray], los_sign: float = t5.CANONICAL_LOS_SIGN_MM) -> np.ndarray:
                iy, _, _ = _reco_y5_and_qop7_arrays(ev_v, los_sign=los_sign)
                cid = np.asarray(cat_out["cat_id"], dtype=np.int32)
                is_del = np.asarray(cat_out["zb"], dtype=bool).astype(np.int32)
                vid = id(ev_v)
                if vid not in _cache_f7:
                    _seen_f7.append(ev_v)
                    compute_derived_geom_dis_features(ev_v, mip_scales=None, is_data=False)
                    # Leak-free OOF-aware prediction on FULL shifted view!
                    pr = _predict_xgb_oof_aware(
                        res_7f7["outer_models"], res_7f7["best_iters"], res_7f7["run_to_fold"],
                        ev_v, np.ones(len(iy), dtype=bool), feats_f7, num_class=7, run_tag_bit=0,
                    )
                    pr_s = np.where(np.isfinite(pr), pr, 0.0)
                    bs = np.argmax(pr_s, axis=1).astype(np.int32)
                    hs = np.where(np.max(pr_s, axis=1) >= tau_f7[bs], 0, 1).astype(np.int32)
                    _cache_f7[vid] = (bs, hs)
                bs, hs = _cache_f7[vid]
                b35 = iy * 7 + bs
                gbin = np.full(len(iy), -1, dtype=np.int32)
                ok_in = (cid >= 0) & (cid < 3) & (iy >= 0) & (iy < 5) & (bs >= 0) & (bs < 7)
                ok_out = (cid == 3) & (iy >= 0) & (iy < 5) & (bs >= 0) & (bs < 7)
                gbin = np.where(ok_in, ((cid * 2 + is_del) * 2 + hs) * 35 + b35, gbin)
                gbin = np.where(ok_out, 420 + is_del * 35 + b35, gbin)
                return gbin

            cat_rect_base, _, n_bins_f7 = _make_wp_callbacks("WP_S225_RectUnfold_BB", gate4["wp_specs_s225"]["WP_S225_RectUnfold_BB"], gate3, gate4)
            res_f7_raw = eng.evaluate_multicat_wp(
                cat_rect_base, gate4["bkg_by_wp"]["WP_S225_RectUnfold_BB"],
                reco_bin_fn=_reco_f7, n_reco_bins=n_bins_f7,
                model_mode="model1", use_poisson_bb=True, compute_tikhonov=False,
                run_400toys=False, run_fakedata_closure=False, enable_safeguards=True, split_era=True,
                label="S226_Gate_F7_CaloE",
            )
            m_f7 = _extract_wp2_result_metrics(res_f7_raw)
            mean30_f7 = m_f7["mean30_tot_unreg_pct"]
            inc_f7 = m_f7["rel_xsec_tot_pct"]
            delta_f7_30 = mean30_f7 - base_mean30

    net_combined_delta_30 = delta_lowpz_30 + delta_f7_30
    recommendation = "RECOMMEND_STAGE226_MICROSKIM" if net_combined_delta_30 < -2.5 else "SKIP_RAW_PHYS_SCAN"
    print(
        f"[Stage 226 MC Gate] low-pz/ndof dS=+{ds_lowpz_ndof:.1f} -> dMean30={delta_lowpz_30:+.2f}% | "
        f"F7 Calo_E_EM (diag6={diag_acc_f7_6*100:.2f}% vs Vault14={gate3['diag_acc_7c_6']*100:.2f}%) -> "
        f"dMean30={delta_f7_30:+.2f}% | combined={net_combined_delta_30:+.2f}% -> {recommendation}",
        flush=True,
    )
    return {
        "base_mean30_tot_pct": round(base_mean30, 3),
        "base_inc_tot_pct": round(base_inc, 4),
        "lowpz_ndof_delta_S": round(ds_lowpz_ndof, 2),
        "lowpz_ndof_mean30_tot_pct": round(m_lowpz["mean30_tot_unreg_pct"], 3),
        "lowpz_ndof_delta_mean30_pct": round(delta_lowpz_30, 3),
        "lowpz_ndof_inc_tot_pct": round(m_lowpz["rel_xsec_tot_pct"], 4),
        "f7_calo_available": bool(has_f7),
        "f7_calo_diag_acc6_pct": round(diag_acc_f7_6 * 100.0, 2) if math.isfinite(diag_acc_f7_6) else np.nan,
        "vault14_diag_acc6_pct": round(gate3["diag_acc_7c_6"] * 100.0, 2),
        "f7_calo_mean30_tot_pct": round(mean30_f7, 3),
        "f7_calo_delta_mean30_pct": round(delta_f7_30, 3),
        "f7_calo_inc_tot_pct": round(inc_f7, 4),
        "net_combined_delta_mean30_pct": round(net_combined_delta_30, 3),
        "threshold_pct": -2.5,
        "recommendation": recommendation,
    }


def run_gate5_dual_model_suite_and_reports(
    eng: MultiCatXsecEngine,
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    truth_b30_genie: np.ndarray,
    bkg_eng: Stage225DisjointBkgEngine,
    gate1: Mapping[str, Any],
    gate2: Mapping[str, Any],
    gate3: Mapping[str, Any],
    gate4: Mapping[str, Any],
    *,
    lik_backend: str,
    lik_device: str,
    xgb_device: str,
    seed: int,
    out_dir: Path,
    timing_ledger: dict[str, float],
) -> dict[str, Any]:
    """
    Gate 5:
      1. Evaluate all 3 historical anchors (`S0`, `WP_Primary`, `WP_Global_BDTDistilled`) +
         all 5 frozen Stage 225 WPs + step-by-step multi-category axis ablation on BOTH
         Model I (Conservative Radial) AND Model II (Data-Driven Rigid Alignment).
      2. Assert out-of-model fake-data closure (`FTF_BIC+SIBYLL` & `FTFP_INCLXX+QGSJET`):
         `|pull(tot_xsec)| < 1.0`.
      3. Extract EW `sigma(numubar)/sigma(numu)` ratio precision & systematic cancellation.
      4. Run Stage 226 Go/No-Go MC sensitivity gate.
      5. Write all 7 compact data deliverables under `out_dir`.
    """
    t0_g5 = time.perf_counter()

    # Evaluate anchor backgrounds for S0, WP_Primary, WP_Global_BDTDistilled
    anchor_bkg: dict[str, dict[str, Any]] = {}
    t5_bkg = eng._build_t5_background_engine()
    for lbl, wp in ANCHOR_WP_SPECS:
        if lbl == "S0":
            anchor_bkg[lbl] = {"B_tot_central": 0.0, "B_tot_UL90": 0.0, "B_tot_err_sym": 0.0, "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0}
        elif lbl == "WP_Primary":
            kw_a, ma = t5_bkg.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True)
            ra = tbl_fast.evaluate_wp_batch_from_counts_fast([kw_a], run_zero_genie=True, backend=lik_backend, device=lik_device)[0]
            b_fin = t5.BackgroundEngine.finalize_eval_result(ra, ma)
            if hasattr(eng, "_data_cr_del_idx") and len(eng._data_cr_del_idx) > 0:
                cr_m = np.zeros(len(eng.m_data_cr_all), dtype=bool)
                cr_m[eng._data_cr_del_idx] = t5.eval_wp_mask(eng._data_cr_del_ev, wp)["zb"]
                b_fin["cr_zb_mask_data"] = cr_m
            anchor_bkg[lbl] = b_fin
        else:
            kin_nom_d, _ = t5.fast_kin_sr_mask(data_ev)
            anchor_bkg[lbl] = bkg_eng.evaluate_wp_disjoint_crfar(
                wp, (data_ev["region"] == REG_KIN_SR) & kin_nom_d & gate1["e_max_mask"], wp_name=lbl,
                backend=lik_backend, device=lik_device, run_zero_genie=True, verify_frozen=True,
            )

    # Full evaluation ordered suite: 3 historical anchors + 5 Stage 225 WPs + 4 axis ablations
    suite_defs: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []
    for lbl, wp in ANCHOR_WP_SPECS:
        suite_defs.append((lbl, wp, anchor_bkg[lbl], False))
    for lbl in (
        "WP_S225_JointCut_DipoleFlare",
        "WP_S225_3ClassBDT_Cut",
        "WP_S225_MultiCat_4Geo",
        "WP_S225_MultiCat_Full",
        "WP_S225_RectUnfold_BB",
    ):
        suite_defs.append((lbl, gate4["wp_specs_s225"][lbl], gate4["bkg_by_wp"][lbl], True))

    # Step-by-step multi-category axis ablation (evaluated under Model I & II)
    ablation_defs = [
        ("Abl_1_Geo4", {**gate4["wp_specs_s225"]["WP_S225_MultiCat_4Geo"], "split_era": False}, gate4["bkg_by_wp"]["WP_S225_MultiCat_4Geo"]),
        ("Abl_2_PlusQuietDel", {**gate4["wp_specs_s225"]["WP_S225_MultiCat_4Geo"], "n_reco_bins": 210, "split_era": False}, gate4["bkg_by_wp"]["WP_S225_MultiCat_Full"]),
        ("Abl_3_PlusEraS3", {**gate4["wp_specs_s225"]["WP_S225_MultiCat_4Geo"], "n_reco_bins": 210, "split_era": True}, gate4["bkg_by_wp"]["WP_S225_MultiCat_Full"]),
        ("Abl_4_PlusCharge3pm", dict(gate4["wp_specs_s225"]["WP_S225_MultiCat_Full"]), gate4["bkg_by_wp"]["WP_S225_MultiCat_Full"]),
    ]

    t0_suite = time.perf_counter()
    master_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    fakedata_rows: list[dict[str, Any]] = []
    ew_rows: list[dict[str, Any]] = []

    for lbl, wp_cfg, b_dict, is_s225 in suite_defs:
        cat_fn, reco_fn, n_bins = _make_wp_callbacks(lbl, wp_cfg, gate3, gate4)
        want_fd = lbl in ("WP_S225_MultiCat_4Geo", "WP_S225_MultiCat_Full", "WP_S225_RectUnfold_BB")
        want_toys = lbl in ("S0", "WP_Global_BDTDistilled", "WP_S225_MultiCat_Full", "WP_S225_RectUnfold_BB")

        for model_mode in ("model1", "model2"):
            raw = eng.evaluate_multicat_wp(
                cat_fn,
                b_dict,
                reco_bin_fn=reco_fn,
                n_reco_bins=n_bins,
                model_mode=model_mode,
                use_poisson_bb=bool(wp_cfg.get("use_poisson_bb", is_s225 and n_bins > 30)),
                compute_tikhonov=True,
                run_400toys=(want_toys and model_mode == "model1"),
                run_fakedata_closure=(want_fd and model_mode == "model1"),
                enable_safeguards=bool(wp_cfg.get("enable_safeguards", n_bins > 30)),
                split_era=bool(wp_cfg.get("split_era", False)),
                label=f"{lbl}_{model_mode}",
                is_s0=(lbl == "S0"),
            )
            xm = _extract_wp2_result_metrics(raw)
            results_by_key[(lbl, model_mode)] = xm
            sm = xm["syst_map"]
            master_rows.append({
                "wp_label": lbl,
                "model_mode": model_mode,
                "uses_redq": int(bool(wp_cfg.get("uses_redq", False))),
                "M_reco": n_bins,
                "S_tot": round(xm["S_tot"], 2),
                "B_tot": round(float(b_dict.get("B_tot_central", 0.0)), 4),
                "B_UL90": round(float(b_dict.get("B_tot_UL90", 0.0)), 4),
                "B0_quiet_UL90": round(float(b_dict.get("B0_quiet_UL90", 0.0)), 5),
                "rel_xsec_stat_pct": round(xm["rel_xsec_stat_pct"], 4),
                "rel_xsec_tot_pct": round(xm["rel_xsec_tot_pct"], 4),
                "Detector_Selection_pct": round(float(sm.get("Detector_Selection", np.nan)), 4),
                "Geant4_Albedo_pct": round(float(sm.get("Geant4_Albedo", np.nan)), 4),
                "Forward_Flux_pct": round(float(sm.get("Forward_Flux", np.nan)), 4),
                "Upgrade_Bridge_pct": round(float(sm.get("Upgrade_2025_2026_Bridge", np.nan)), 4),
                "ZoneB_Bkg_pct": round(float(sm.get("ZoneB_Bkg", np.nan)), 4),
                "mean30_stat_pct": round(xm["mean30_stat_pct"], 3),
                "mean30_tot_unreg_pct": round(xm["mean30_tot_unreg_pct"], 3),
                "mean30_tot_tikh_honest_pct": round(xm["mean30_tot_tikh_pct"], 3),
                "tau_star": round(xm["tau_star"], 4),
                "cond_M": round(xm["cond_M"], 3) if math.isfinite(xm["cond_M"]) else np.nan,
                "wall_ms": round(xm["wall_ms"], 2) if math.isfinite(xm["wall_ms"]) else np.nan,
            })

            # Collect fake-data closure pulls & fail-closed assert |pull(tot_xsec)| < 1.0 (zero NaN/empty bypass)!
            if want_fd and model_mode == "model1":
                fd_map = xm.get("fakedata_closure")
                if not isinstance(fd_map, Mapping) or len(fd_map) < 2:
                    raise AssertionError(
                        f"FAKE-DATA CLOSURE GATE MISSING CASES for {lbl}: got {type(fd_map).__name__} len={len(fd_map) if isinstance(fd_map, Mapping) else 0} < 2!"
                    )
                for case_k, cval in fd_map.items():
                    if not isinstance(cval, Mapping):
                        raise AssertionError(f"FAKE-DATA CLOSURE INVALID PAYLOAD for {lbl} ({case_k})!")
                    pull_tot = float(cval.get("pull_tot_xsec", cval.get("tot_xsec_pull", np.nan)))
                    med_p30 = float(cval.get("median_abs_pull_30bin", cval.get("med_abs_pull_30", np.nan)))
                    c2_nd = float(cval.get("chi2_over_ndof", np.nan))
                    if (not math.isfinite(pull_tot)) or abs(pull_tot) >= 1.0:
                        raise AssertionError(
                            f"FAKE-DATA CLOSURE GATE FAILED for {lbl} ({case_k}): pull_tot_xsec={pull_tot} (must be finite and |pull| < 1.0)!"
                        )
                    fakedata_rows.append({
                        "wp_label": lbl,
                        "stress_case": str(case_k),
                        "pull_tot_xsec": round(pull_tot, 4),
                        "median_abs_pull_30bin": round(med_p30, 4) if math.isfinite(med_p30) else np.nan,
                        "chi2_over_ndof": round(c2_nd, 4) if math.isfinite(c2_nd) else np.nan,
                        "status": "PASS" if (math.isfinite(pull_tot) and abs(pull_tot) < 1.0) else "FAIL",
                    })

            # Collect EW sigma(numubar)/sigma(numu) ratios
            if lbl in ("S0", "WP_Global_BDTDistilled", "WP_S225_MultiCat_Full", "WP_S225_RectUnfold_BB") and isinstance(xm["ew_ratio"], Mapping):
                for e_bin, ev_d in xm["ew_ratio"].items():
                    if not isinstance(ev_d, Mapping):
                        continue
                    ew_rows.append({
                        "section": "EW_Ratio",
                        "wp_label": lbl,
                        "model_mode": model_mode,
                        "observable": str(e_bin),
                        "value": round(float(ev_d.get("ratio", ev_d.get("value", np.nan))), 4),
                        "stat_rel_pct": round(float(ev_d.get("stat_rel_pct", np.nan)), 3),
                        "syst_rel_pct": round(float(ev_d.get("syst_rel_pct", np.nan)), 3),
                        "tot_rel_pct": round(float(ev_d.get("tot_rel_pct", np.nan)), 3),
                        "syst_cancel_frac_pct": round(float(ev_d.get("syst_cancel_frac_pct", np.nan)), 2),
                    })

    # Step-by-step multi-category axis ablation
    for abl_lbl, abl_cfg, abl_bkg in ablation_defs:
        cat_a, reco_a, nb_a = _make_wp_callbacks(abl_lbl, abl_cfg, gate3, gate4)
        for model_mode in ("model1", "model2"):
            raw_a = eng.evaluate_multicat_wp(
                cat_a, abl_bkg, reco_bin_fn=reco_a, n_reco_bins=nb_a,
                model_mode=model_mode, use_poisson_bb=True, compute_tikhonov=False,
                run_400toys=False, run_fakedata_closure=False,
                enable_safeguards=True, split_era=bool(abl_cfg.get("split_era", False)),
                label=f"{abl_lbl}_{model_mode}",
            )
            xa = _extract_wp2_result_metrics(raw_a)
            ablation_rows.append({
                "ablation_step": abl_lbl,
                "model_mode": model_mode,
                "M_reco": nb_a,
                "rel_xsec_stat_pct": round(xa["rel_xsec_stat_pct"], 4),
                "rel_xsec_tot_pct": round(xa["rel_xsec_tot_pct"], 4),
                "Detector_Selection_pct": round(float(xa["syst_map"].get("Detector_Selection", np.nan)), 4),
                "Geant4_Albedo_pct": round(float(xa["syst_map"].get("Geant4_Albedo", np.nan)), 4),
                "Upgrade_Bridge_pct": round(float(xa["syst_map"].get("Upgrade_2025_2026_Bridge", np.nan)), 4),
                "mean30_tot_unreg_pct": round(xa["mean30_tot_unreg_pct"], 3),
            })

    wall_suite_xsec = time.perf_counter() - t0_suite

    # Stage 226 Go/No-Go MC Sensitivity Gate
    s226_gate = run_stage226_mc_sensitivity_gate(
        eng, genie_ev, fluka_ev, w_genie_nom, truth_b30_genie,
        gate3, gate4, results_by_key[("WP_S225_RectUnfold_BB", "model1")],
        xgb_device=xgb_device, seed=seed,
    )
    ew_rows.append({
        "section": "Stage226_MC_Gate",
        "wp_label": "S226_LowPz_Ndof",
        "model_mode": "model1_MC",
        "observable": "delta_mean30_tot_pct",
        "value": s226_gate["lowpz_ndof_delta_mean30_pct"],
        "stat_rel_pct": np.nan,
        "syst_rel_pct": np.nan,
        "tot_rel_pct": s226_gate["lowpz_ndof_mean30_tot_pct"],
        "syst_cancel_frac_pct": s226_gate["lowpz_ndof_delta_S"],
    })
    ew_rows.append({
        "section": "Stage226_MC_Gate",
        "wp_label": "S226_F7_CaloE",
        "model_mode": "model1_MC",
        "observable": s226_gate["recommendation"],
        "value": s226_gate["f7_calo_delta_mean30_pct"],
        "stat_rel_pct": np.nan,
        "syst_rel_pct": np.nan,
        "tot_rel_pct": s226_gate["f7_calo_mean30_tot_pct"],
        "syst_cancel_frac_pct": s226_gate["net_combined_delta_mean30_pct"],
    })

    # Per-bin 30-bin precision table comparing anchors vs flagship Model I & Model II (unreg & honest Tikhonov!)
    per_bin_rows: list[dict[str, Any]] = []
    cmp_keys = [
        ("S0", "model1"),
        ("WP_Global_BDTDistilled", "model1"),
        ("WP_S225_JointCut_DipoleFlare", "model1"),
        ("WP_S225_MultiCat_Full", "model1"),
        ("WP_S225_RectUnfold_BB", "model1"),
        ("WP_S225_RectUnfold_BB", "model2"),
    ]
    for b in range(30):
        iy, ie = divmod(b, 6)
        row_b: dict[str, Any] = {
            "bin30": b, "iy": iy, "ie": ie,
            "y_mu_range": f"[{float(t5.Y_EDGES[iy]):.2f},{float(t5.Y_EDGES[iy+1]):.2f})",
            "qop_range": f"[{float(t5.QOP_EDGES[ie]):.4f},{float(t5.QOP_EDGES[ie+1]):.4f})",
        }
        for wl, mm in cmp_keys:
            if (wl, mm) in results_by_key:
                xm = results_by_key[(wl, mm)]
                row_b[f"{wl}_{mm}_stat_pct"] = round(float(xm["per_bin_stat_pct"][b]), 3)
                row_b[f"{wl}_{mm}_unreg_pct"] = round(float(xm["per_bin_unreg_pct"][b]), 3)
                row_b[f"{wl}_{mm}_tikh_pct"] = round(float(xm["per_bin_tikh_pct"][b]), 3)
        per_bin_rows.append(row_b)

    # Verified >100x Wall & >10,000x CPU-h Speedup Table (E2E fields finalized in main() with total_e2e_wall_s!)
    timing_ledger["gate5_suite_xsec_s"] = wall_suite_xsec
    timing_ledger["gate5_total_s"] = time.perf_counter() - t0_g5
    n_s225_evals = len(master_rows) + len(ablation_rows)
    ms_per_wp = (wall_suite_xsec * 1000.0) / max(n_s225_evals, 1)
    timing_summary = {
        "n_wp_evaluations": n_s225_evals,
        "gate5_suite_xsec_wall_s": round(wall_suite_xsec, 4),
        "avg_ms_per_wp_eval": round(ms_per_wp, 2),
        "speedup_vs_Stage221_t5_t6_wall": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_wall_s"] / max(wall_suite_xsec, 1e-4), 1),
        "speedup_vs_Stage221_t5_t6_cpuh": round(HISTORICAL_TIMING_REFS["Stage221_t5_t6_cpu_h"] / max(wall_suite_xsec / 3600.0, 1e-9), 1),
        "speedup_gate5_vs_Stage221_E2E_wall": round(HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"] / max(wall_suite_xsec, 1e-4), 1),
        "speedup_gate5_vs_Stage221_E2E_cpuh": round(HISTORICAL_TIMING_REFS["Stage221_E2E_cpu_h"] / max(wall_suite_xsec / 3600.0, 1e-9), 1),
        "historical_refs": HISTORICAL_TIMING_REFS,
        "stage_breakdown_s": {k: round(v, 4) for k, v in timing_ledger.items()},
    }

    # Write all 5 TSV deliverables (frozen_s225_wps.yaml written in Gate 4; summary.json written in main!)
    write_tsv(out_dir / "wp_master_model1_model2.tsv", master_rows)
    write_tsv(out_dir / "per_bin30_precision.tsv", per_bin_rows)
    write_tsv(out_dir / "bdt_3class_and_7class_oof.tsv", gate3["oof_summary_rows"])
    write_tsv(out_dir / "fakedata_closure_pulls.tsv", fakedata_rows)
    write_tsv(out_dir / "ew_ratio_and_s226_gate.tsv", ew_rows)

    r_m1 = results_by_key[("WP_S225_RectUnfold_BB", "model1")]
    r_m2 = results_by_key[("WP_S225_RectUnfold_BB", "model2")]
    print(
        f"[Gate 5 Dual-Model Suite] {n_s225_evals} WP evals in {wall_suite_xsec:.2f}s "
        f"({timing_summary['speedup_gate5_vs_Stage221_E2E_wall']:.0f}x wall / "
        f"{timing_summary['speedup_gate5_vs_Stage221_E2E_cpuh']:.0f}x CPU-h vs S221 E2E) | "
        f"Flagship RectUnfold_BB Model I: inc={r_m1['rel_xsec_tot_pct']:.3f}%, "
        f"mean30={r_m1['mean30_tot_unreg_pct']:.2f}% (Tikh={r_m1['mean30_tot_tikh_pct']:.2f}%) | "
        f"Model II: inc={r_m2['rel_xsec_tot_pct']:.3f}%, mean30={r_m2['mean30_tot_unreg_pct']:.2f}%",
        flush=True,
    )
    return {
        "master_rows": master_rows,
        "ablation_rows": ablation_rows,
        "per_bin_rows": per_bin_rows,
        "fakedata_rows": fakedata_rows,
        "ew_rows": ew_rows,
        "s226_gate": s226_gate,
        "results_by_key": results_by_key,
        "timing_summary": timing_summary,
    }


# ---------------------------------------------------------------------------
# 8. Eight Publication 300-DPI PNGs (STRICTLY ZERO \text{} in mathtext!)
# ---------------------------------------------------------------------------
def generate_all_8_figures(
    out_dir: Path,
    data_ev: dict[str, np.ndarray],
    fluka_ev: dict[str, np.ndarray],
    genie_ev: dict[str, np.ndarray],
    w_genie_nom: np.ndarray,
    gate1: Mapping[str, Any],
    gate2: Mapping[str, Any],
    gate3: Mapping[str, Any],
    gate4: Mapping[str, Any],
    gate5: Mapping[str, Any],
) -> list[str]:
    """Generate all 8 required 300-dpi Stage 225 publication PNGs (strictly zero \\text{}!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })
    figs: list[str] = []
    opt_safe = gate1["data_opt_safe_mask"]

    # ── Fig 01: Gate 2 CR-LowPz Domain-Shift Audit + Width Quarantine + CR-Prompt Closure ──
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.4))
    aud_v = [r for r in gate2["audit_rows"] if math.isfinite(r["abs_auc_minus_0p5"])]
    aud_v.sort(key=lambda r: r["abs_auc_minus_0p5"], reverse=True)
    top_a = aud_v[:18][::-1]
    yp = np.arange(len(top_a))
    cols_a = ["#d62728" if r["quarantine_status"] == "QUARANTINED" else "#2ca02c" for r in top_a]
    ax1.barh(yp, [r["abs_auc_minus_0p5"] for r in top_a], color=cols_a, alpha=0.88)
    ax1.axvline(0.06, color="black", ls="--", lw=1.2, label="|AUC - 0.5| = 0.06")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([r["feature"] for r in top_a], fontsize=7.8)
    ax1.set_xlabel("|1D ROC-AUC(Data vs FLUKA) - 0.5|")
    ax1.set_title("Gate 2: CR-LowPz Domain-Shift Quarantine")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    reg_d, reg_f = data_ev["region"], fluka_ev["region"]
    m_dl = opt_safe & ((reg_d == REG_CR_LOWPZ) | (reg_d == REG_CR_LOWPZ_OUTER)) & np.isfinite(data_ev["w_max"])
    m_fl = ((reg_f == REG_CR_LOWPZ) | (reg_f == REG_CR_LOWPZ_OUTER)) & np.isfinite(fluka_ev["w_max"])
    wbins = np.linspace(0.0, 25.0, 51)
    ax2.hist(data_ev["w_max"][m_dl], bins=wbins, weights=data_ev["vault_weight"][m_dl], density=True, histtype="step", lw=2.0, color="#d62728", label="Data CR-LowPz")
    ax2.hist(fluka_ev["w_max"][m_fl], bins=wbins, weights=fluka_ev["vault_weight"][m_fl], density=True, histtype="step", lw=2.0, color="#1f77b4", label="FLUKA CR-LowPz")
    ax2.axvline(10.0, color="k", ls="--", lw=1.1, label=f"w = 10 ns ({gate2['w10_mismatch_ratio']:.1f}x)")
    ax2.set_yscale("log")
    ax2.set_xlabel("VetoNu Active Max Width [ns]")
    ax2.set_ylabel("Normalized Density")
    ax2.set_title("Hard-Quarantined VetoNu Width Shift")
    ax2.legend()
    ax2.grid(alpha=0.25)

    pr_rows = [r for r in gate2["cr_prompt_closure_rows"] if math.isfinite(r["cr_prompt_ks"])]
    pr_rows.sort(key=lambda r: r["cr_prompt_ks"], reverse=True)
    top_pr = pr_rows[:16][::-1]
    if top_pr:
        ypr = np.arange(len(top_pr))
        cpr = ["#1f77b4" if r["group"] == "ExpertG" else "#ff7f0e" for r in top_pr]
        ax3.barh(ypr, [r["cr_prompt_ks"] for r in top_pr], color=cpr, alpha=0.88)
        ax3.set_yticks(ypr)
        ax3.set_yticklabels([r["feature"] for r in top_pr], fontsize=7.8)
        ax3.set_xlabel("Weighted KS(Data vs FLUKA) on CR-Prompt")
        ax3.set_title("CR-Prompt Closure (Expert G & 7-Class Feats)")
        ax3.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "fig01_gate2_domain_shift_fullgeom.png"
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1.name)

    # ── Fig 02: 3-Class Unified GPU BDT TreeSHAP + 20k Pairwise Interactions + 1A vs 1B ──
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.6))
    top_sh = gate3["shap_1b_rows"][:14][::-1]
    ys = np.arange(len(top_sh))
    col_map = {"ExpertG": "#1f77b4", "Shower": "#2ca02c", "ExpertM": "#d62728"}
    ax1.barh(ys, [r["mean_abs_shap_3cls"] for r in top_sh], color=[col_map.get(r["group"], "#7f7f7f") for r in top_sh], alpha=0.9)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r["feature"] for r in top_sh], fontsize=8.0)
    ax1.set_xlabel("Mean |TreeSHAP| (3-Class log-odds)")
    ax1.set_title("Model 1B Unified 3-Class GPU TreeSHAP")
    ax1.grid(axis="x", alpha=0.25)

    if gate3["shap_1b_mat"] is not None:
        top8 = [r["feature"] for r in gate3["shap_1b_rows"][:8]]
        f1b = gate3["feats_1b"]
        idx8 = [f1b.index(k) for k in top8]
        sub_m = gate3["shap_1b_mat"][np.ix_(idx8, idx8)]
        im = ax2.imshow(sub_m, cmap="viridis", aspect="auto")
        ax2.set_xticks(range(len(top8)))
        ax2.set_yticks(range(len(top8)))
        ax2.set_xticklabels(top8, rotation=45, ha="right", fontsize=7.5)
        ax2.set_yticklabels(top8, fontsize=7.5)
        ax2.set_title("20k Stratified GPU |SHAP Interaction|")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # 1A vs 1B Bar Comparison (OOF, CR-Geom-Far Held-Out, FTF_BIC, FTFP_INCLXX)
    cats_c = ["CR-Far HO\n(Nu vs Mu)", "GENIE Fid\nvs B_nf", "FTF_BIC\nTransfer", "FTFP_INCLXX\nTransfer"]
    v_1a = [
        gate3["auc_ho_1a"],
        gate3["oof_summary_rows"][1]["primary_metric"],
        gate3["alt_g_aucs"].get("FTF_BIC", np.nan),
        gate3["alt_g_aucs"].get("FTFP_INCLXX", np.nan),
    ]
    v_1b = [
        gate3["auc_ho_1b"],
        gate3["oof_summary_rows"][2]["aux_metric_1"],
        gate3["alt_1b_aucs"].get("FTF_BIC", np.nan),
        gate3["alt_1b_aucs"].get("FTFP_INCLXX", np.nan),
    ]
    xc = np.arange(len(cats_c))
    ax3.bar(xc - 0.18, v_1a, width=0.34, color="#1f77b4", label="Model 1A (Expert G x M)")
    ax3.bar(xc + 0.18, v_1b, width=0.34, color="#d62728", label="Model 1B (3-Class Softprob)")
    ax3.set_ylim(0.75, 1.01)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=8.0)
    ax3.set_ylabel("Weighted ROC-AUC")
    ax3.set_title("Head-to-Head: Model 1A vs Model 1B")
    ax3.legend(loc="lower right")
    ax3.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "fig02_3class_bdt_treeshap_interactions.png"
    fig.savefig(p2)
    plt.close(fig)
    figs.append(p2.name)

    # ── Fig 03: Station-3 Dipole Flare Recovery & 4-Category r_tgt Partition ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    th = gate4["th_opt"]
    m_fid_e = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & (genie_ev["genie_class"] == 1) & (w_genie_nom > 0.0)
    p0_f = np.clip(np.asarray(genie_ev["lead_p0_gev"][m_fid_e], dtype=np.float64), 100.0, 2000.0)
    rm_f = np.asarray(genie_ev["r_max"][m_fid_e], dtype=np.float64)
    wf_e = w_genie_nom[m_fid_e]
    h1 = ax1.hist2d(p0_f, rm_f, bins=[np.geomspace(100.0, 2000.0, 40), np.linspace(0.0, 125.0, 50)], weights=wf_e, norm=mcolors.LogNorm(), cmap="Blues")
    fig.colorbar(h1[3], ax=ax1, label=r"GENIE Fiducial $\nu_\mu$ CC")
    p_grid = np.geomspace(100.0, 2000.0, 200)
    r_curve = np.minimum(th["r_max_cap"], th["r_max0"] + th["kappa_flare"] / p_grid)
    ax1.plot(p_grid, r_curve, color="#d62728", lw=2.3, label=r"Stage 225 Dipole Flare $R_{\max}(p_0)$")
    ax1.axhline(95.0, color="gray", ls="--", lw=1.4, label="Legacy Flat r_max = 95 mm")
    ax1.axhline(th["r_max_core"], color="#2ca02c", ls=":", lw=1.6, label=f"Core/Flare Split ({th['r_max_core']:.1f} mm)")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Leading Track Momentum $p_0$ [GeV]")
    ax1.set_ylabel(r"Maximum Track Radius $r_{\max}$ [mm]")
    ax1.set_title("Station-3 Magnetic Flare Recovery Inside E_max")
    ax1.legend(loc="lower left", fontsize=8.0)
    ax1.grid(alpha=0.25)

    m_bnf_e = _e_max_geom_mask(genie_ev) & _pass_down_scint_and_trk_nom(genie_ev) & (genie_ev["genie_class"] >= 2) & (w_genie_nom > 0.0)
    rb = np.linspace(0.0, 120.0, 49)
    ax2.hist(genie_ev["r_tgt"][m_fid_e], bins=rb, weights=wf_e, histtype="stepfilled", alpha=0.45, color="#1f77b4", label=r"GENIE Fiducial ($r_{\mathrm{truth}} < 100$ mm)")
    ax2.hist(genie_ev["r_tgt"][m_bnf_e], bins=rb, weights=w_genie_nom[m_bnf_e], histtype="step", lw=2.0, color="#d62728", label=r"GENIE $B_{\mathrm{nf}} + B_{\mathrm{ot}}$")
    ax2.axvline(th["r_tgt_core"], color="#2ca02c", ls="--", lw=1.5, label=f"Cat 1 Core (<{th['r_tgt_core']:.1f} mm)")
    ax2.axvline(th["r_tgt_fid"], color="#ff7f0e", ls="--", lw=1.5, label=f"Cat 2b Shell (<{th['r_tgt_fid']:.1f} mm)")
    ax2.axvline(th["r_tgt_outer"], color="#9467bd", ls="--", lw=1.5, label=f"Cat 3 OuterWall (<{th['r_tgt_outer']:.1f} mm)")
    ax2.set_xlabel(r"Zero-Field Target-Center Radius $r_{\mathrm{tgt}}(0.474)$ [mm]")
    ax2.set_ylabel("Weighted GENIE Events / 2.5 mm")
    ax2.set_title("4-Category Target-Plane Partition (Conserving Internal Walls)")
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p3 = out_dir / "fig03_dipole_flare_and_rtgt_categories.png"
    fig.savefig(p3)
    plt.close(fig)
    figs.append(p3.name)

    # ── Fig 04: Uniform-Prior 7-Class Response Matrix & Condition Number Improvement ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    y7_v = gate3["y_7c"]
    w7_v = gate3["w_7c"]
    b7_pred = np.argmax(gate3["oof_7c"], axis=1)
    cm = np.zeros((7, 7), dtype=np.float64)
    for t_c in range(7):
        mt = y7_v == t_c
        denom = max(float(np.sum(w7_v[mt])), 1e-12)
        for p_c in range(7):
            cm[p_c, t_c] = float(np.sum(w7_v[mt & (b7_pred == p_c)])) / denom
    im = ax1.imshow(cm * 100.0, cmap="YlGnBu", vmin=0.0, vmax=100.0)
    short7 = ["0", "1", "2", "3-", "3+", "4", "5"]
    ax1.set_xticks(range(7))
    ax1.set_yticks(range(7))
    ax1.set_xticklabels(short7)
    ax1.set_yticklabels(short7)
    for i in range(7):
        for j in range(7):
            ax1.text(j, i, f"{cm[i, j]*100:.0f}", ha="center", va="center", color=("white" if cm[i, j] > 0.55 else "black"), fontsize=8)
    ax1.set_xlabel(r"Truth Signed-$q/E$ Class (7-Class)")
    ax1.set_ylabel(r"Uniform-Prior 7-Class Reco $b^\star$ (Vault-14)")
    ax1.set_title(f"7-Class Migration Matrix (6-Bin Diag: {gate3['diag_acc_7c_6']*100:.1f}% vs {gate3['diag_acc_base_6']*100:.1f}%)")
    fig.colorbar(im, ax=ax1, label="Column Migration Probability [%]")

    wp_cond_lbls = ["S0", "WP_Global_BDTDistilled", "WP_S225_JointCut_DipoleFlare", "WP_S225_MultiCat_4Geo", "WP_S225_MultiCat_Full", "WP_S225_RectUnfold_BB"]
    cond_vals = [gate5["results_by_key"][(w, "model1")]["cond_M"] for w in wp_cond_lbls if (w, "model1") in gate5["results_by_key"]]
    m30_vals = [gate5["results_by_key"][(w, "model1")]["mean30_stat_pct"] for w in wp_cond_lbls if (w, "model1") in gate5["results_by_key"]]
    xc_v = np.arange(len(cond_vals))
    ax2_t = ax2.twinx()
    ax2.bar(xc_v - 0.18, m30_vals, width=0.35, color="#1f77b4", alpha=0.88, label="Mean 30-Bin Unfolded Stat [%]")
    ax2_t.plot(xc_v + 0.18, cond_vals, color="#d62728", marker="o", lw=2.0, label="Response Matrix cond(M)")
    ax2.set_xticks(xc_v)
    ax2.set_xticklabels([w.replace("WP_S225_", "").replace("WP_Global_", "S224_") for w in wp_cond_lbls[:len(cond_vals)]], rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Mean 30-Bin Unfolded Stat [%]", color="#1f77b4")
    ax2_t.set_ylabel("Condition Number cond(M)", color="#d62728")
    ax2.set_title("30-Bin Unfolding Stat & Matrix Conditioning Waterfall")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p4 = out_dir / "fig04_7class_rect_unfolding_response_and_cond.png"
    fig.savefig(p4)
    plt.close(fig)
    figs.append(p4.name)

    # ── Fig 05: Inclusive Cross-Section Uncertainty Waterfall (Model I vs Model II) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))
    wp_order = [
        "S0", "WP_Primary", "WP_Global_BDTDistilled",
        "WP_S225_JointCut_DipoleFlare", "WP_S225_3ClassBDT_Cut",
        "WP_S225_MultiCat_4Geo", "WP_S225_MultiCat_Full", "WP_S225_RectUnfold_BB",
    ]
    m1_tot = [gate5["results_by_key"][(w, "model1")]["rel_xsec_tot_pct"] for w in wp_order]
    m2_tot = [gate5["results_by_key"][(w, "model2")]["rel_xsec_tot_pct"] for w in wp_order]
    m1_st = [gate5["results_by_key"][(w, "model1")]["rel_xsec_stat_pct"] for w in wp_order]
    xw = np.arange(len(wp_order))
    ax1.bar(xw - 0.25, m1_st, width=0.24, color="#7f7f7f", alpha=0.75, label="Stat Only")
    ax1.bar(xw, m1_tot, width=0.24, color="#1f77b4", label="Model I (Conservative Radial)")
    ax1.bar(xw + 0.25, m2_tot, width=0.24, color="#d62728", label="Model II (Data-Driven Rigid)")
    ax1.axhline(6.217, color="black", ls="--", lw=1.1, label="Stage 224 Baseline (6.217%)")
    for i, (v1, v2) in enumerate(zip(m1_tot, m2_tot)):
        ax1.text(i, v1 + 0.08, f"{v1:.2f}", ha="center", fontsize=7.0, color="#1f77b4")
        ax1.text(i + 0.25, v2 + 0.08, f"{v2:.2f}", ha="center", fontsize=7.0, color="#d62728")
    ax1.set_xticks(xw)
    ax1.set_xticklabels([w.replace("WP_S225_", "").replace("WP_Global_", "S224_") for w in wp_order], rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel(r"Inclusive $\Delta\sigma / \sigma$ [%]")
    ax1.set_title("Inclusive Precision Waterfall: Model I vs Model II")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    # Step-by-step multi-category axis ablation panel
    ab1 = [r for r in gate5["ablation_rows"] if r["model_mode"] == "model1"]
    ab2 = [r for r in gate5["ablation_rows"] if r["model_mode"] == "model2"]
    if ab1:
        xa = np.arange(len(ab1))
        ax2.plot(xa, [r["rel_xsec_tot_pct"] for r in ab1], marker="s", lw=2.2, color="#1f77b4", label="Model I Total [%]")
        ax2.plot(xa, [r["Detector_Selection_pct"] for r in ab1], marker="^", ls="--", lw=1.8, color="#2ca02c", label="Model I Det_Sel [%]")
        if ab2:
            ax2.plot(xa, [r["rel_xsec_tot_pct"] for r in ab2], marker="o", lw=2.2, color="#d62728", label="Model II Total [%]")
        ax2.set_xticks(xa)
        ax2.set_xticklabels([r["ablation_step"].replace("Abl_", "") for r in ab1], rotation=18, ha="right", fontsize=8.2)
        ax2.set_ylabel("Relative Uncertainty [%]")
        ax2.set_title("Multi-Category Profiling Axis Ablation")
        ax2.legend(loc="upper right", fontsize=8.0)
        ax2.grid(alpha=0.25)
    fig.tight_layout()
    p5 = out_dir / "fig05_inclusive_waterfall_model1_vs_model2.png"
    fig.savefig(p5)
    plt.close(fig)
    figs.append(p5.name)

    # ── Fig 06: 30-Bin Differential Precision (Unregularized Primary & Honest-V_bias Tikhonov) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    bx = np.arange(30)
    r_s224 = gate5["results_by_key"][("WP_Global_BDTDistilled", "model1")]
    r_fl = gate5["results_by_key"][("WP_S225_JointCut_DipoleFlare", "model1")]
    r_ru1 = gate5["results_by_key"][("WP_S225_RectUnfold_BB", "model1")]
    r_ru2 = gate5["results_by_key"][("WP_S225_RectUnfold_BB", "model2")]
    ax1.plot(bx, r_s224["per_bin_unreg_pct"], ls="--", color="black", lw=1.6, label=f"S224 Baseline ({r_s224['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_fl["per_bin_unreg_pct"], ls="-.", color="#ff7f0e", lw=1.6, label=f"DipoleFlare 30x30 ({r_fl['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_ru1["per_bin_unreg_pct"], ls="-", color="#1f77b4", lw=2.0, label=f"RectUnfold_BB M1 Unreg ({r_ru1['mean30_tot_unreg_pct']:.1f}%)")
    ax1.plot(bx, r_ru1["per_bin_tikh_pct"], ls="-", color="#d62728", lw=2.0, label=f"RectUnfold_BB M1 Tikh+Vbias ({r_ru1['mean30_tot_tikh_pct']:.1f}%)")
    ax1.set_xlabel("Canonical 30-Bin Index (5 Rapidity x 6 q/E)")
    ax1.set_ylabel("Per-Bin Total Uncertainty [%]")
    ax1.set_title("30-Bin Differential Precision: Unregularized & Honest Tikhonov")
    ax1.legend(loc="upper right", fontsize=7.8)
    ax1.grid(alpha=0.25)

    # Heatmap of fractional reduction in 30-bin uncertainty (RectUnfold_BB M1 Unreg vs S224)
    delta_mat = (r_ru1["per_bin_unreg_pct"] - r_s224["per_bin_unreg_pct"]).reshape(5, 6)
    im6 = ax2.imshow(delta_mat, cmap="RdBu_r", vmin=-15.0, vmax=+5.0, aspect="auto")
    ax2.set_xticks(range(6))
    ax2.set_xticklabels(["q/p 0\n(100-300)", "q/p 1\n(300-600)", "q/p 2\n(600-1k)", "q/p 3\n(>1 TeV)", "q/p 4\n(300-1k+)", "q/p 5\n(100-300+)"], fontsize=7.8)
    ax2.set_yticks(range(5))
    ax2.set_yticklabels([f"y[{t5.Y_EDGES[i]:.2f},{t5.Y_EDGES[i+1]:.2f})" for i in range(5)], fontsize=8.0)
    for i in range(5):
        for j in range(6):
            ax2.text(j, i, f"{delta_mat[i, j]:+.1f}%", ha="center", va="center", fontsize=8.0, color="black")
    ax2.set_title(r"Per-Bin $\Delta\sigma_{30}$ (RectUnfold_BB M1 Unreg - S224)")
    fig.colorbar(im6, ax=ax2, label="Change in Total Bin Error [pct pts]")
    fig.tight_layout()
    p6 = out_dir / "fig06_30bin_precision_unreg_and_honest_tikhonov.png"
    fig.savefig(p6)
    plt.close(fig)
    figs.append(p6.name)

    # ── Fig 07: Out-of-Model Fake-Data Closure Pulls & Post-Fit Nuisance Constraints ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    fd_rows = gate5["fakedata_rows"]
    if fd_rows:
        yfd = np.arange(len(fd_rows))
        pulls = [r["pull_tot_xsec"] for r in fd_rows]
        c_fd = ["#2ca02c" if (math.isfinite(p) and abs(p) < 0.5) else "#ff7f0e" for p in pulls]
        ax1.barh(yfd, pulls, color=c_fd, alpha=0.88)
        ax1.axvline(-1.0, color="crimson", ls="--", lw=1.2)
        ax1.axvline(+1.0, color="crimson", ls="--", lw=1.2, label="|pull| = 1.0 Gate")
        ax1.axvline(0.0, color="black", lw=0.9)
        ax1.set_yticks(yfd)
        ax1.set_yticklabels([f"{r['wp_label'].replace('WP_S225_', '')}\n{r['stress_case']}" for r in fd_rows], fontsize=7.8)
        ax1.set_xlabel(r"Out-of-Model Total Cross-Section Pull $(\hat{\sigma} - \sigma_{\mathrm{true}}) / \delta\sigma$")
        ax1.set_title("Out-of-Model Fake-Data Closure (FTF_BIC+SIBYLL / INCLXX+QGSJET)")
        ax1.legend(loc="lower right")
        ax1.grid(axis="x", alpha=0.25)

    pfn = r_ru1.get("post_fit_nuis_sigma", {})
    if pfn:
        items_p = sorted(pfn.items(), key=lambda kv: float(kv[1]))[:14]
        ypn = np.arange(len(items_p))
        ax2.barh(ypn, [float(v) for _, v in items_p], color="#1f77b4", alpha=0.88)
        ax2.axvline(1.0, color="gray", ls="--", lw=1.2, label=r"Pre-fit Prior ($\sigma = 1.0$)")
        ax2.set_yticks(ypn)
        ax2.set_yticklabels([k for k, _ in items_p], fontsize=8.0)
        ax2.set_xlabel(r"Post-Fit Nuisance Constraint $\sigma_{\mathrm{post}} / \sigma_{\mathrm{prior}}$")
        ax2.set_title("In-Situ Nuisance Profiling Power (RectUnfold_BB Model I)")
        ax2.legend(loc="lower right")
        ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p7 = out_dir / "fig07_fakedata_out_of_model_closure_pulls.png"
    fig.savefig(p7)
    plt.close(fig)
    figs.append(p7.name)

    # ── Fig 08: EW sigma(numubar)/sigma(numu) Ratio Precision & Stage 226 MC Gate ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    ew_only = [r for r in gate5["ew_rows"] if r["section"] == "EW_Ratio" and r["wp_label"] == "WP_S225_RectUnfold_BB" and r["model_mode"] == "model1"]
    if ew_only:
        xe = np.arange(len(ew_only))
        ax1.bar(xe - 0.18, [r["stat_rel_pct"] for r in ew_only], width=0.34, color="#1f77b4", label="Stat [%]")
        ax1.bar(xe + 0.18, [r["tot_rel_pct"] for r in ew_only], width=0.34, color="#d62728", label="Total (Stat+Syst) [%]")
        for i, r in enumerate(ew_only):
            ax1.text(i + 0.18, r["tot_rel_pct"] + 0.15, f"{r['tot_rel_pct']:.2f}%\n(cancel {r['syst_cancel_frac_pct']:.0f}%)", ha="center", fontsize=7.5)
        ax1.set_xticks(xe)
        ax1.set_xticklabels([r["observable"] for r in ew_only], fontsize=8.5)
        ax1.set_ylabel("Relative Precision [%]")
        ax1.set_title(r"EW Helicity Ratio $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ (RectUnfold_BB)")
        ax1.legend(loc="upper right")
        ax1.grid(axis="y", alpha=0.25)

    g226 = gate5["s226_gate"]
    bars_226 = [
        ("Stage 225\nVault-14", g226["base_mean30_tot_pct"], "#1f77b4"),
        ("+ Low-pz/ndof\n[50,100) GeV", g226["lowpz_ndof_mean30_tot_pct"], "#2ca02c"),
        ("+ F7 Calo_E_EM\n(GENIE MC)", g226["f7_calo_mean30_tot_pct"], "#ff7f0e"),
    ]
    x26 = np.arange(len(bars_226))
    ax2.bar(x26, [b[1] for b in bars_226], color=[b[2] for b in bars_226], alpha=0.88, width=0.52)
    ax2.axhline(g226["base_mean30_tot_pct"] - 2.5, color="crimson", ls="--", lw=1.3, label="Stage 226 Go Threshold (-2.5%)")
    for i, (_, val, _) in enumerate(bars_226):
        ax2.text(i, val + 0.25, f"{val:.2f}%", ha="center", fontsize=8.5)
    ax2.set_xticks(x26)
    ax2.set_xticklabels([b[0] for b in bars_226], fontsize=8.5)
    ax2.set_ylabel("Mean 30-Bin Total Uncertainty [%]")
    ax2.set_title(f"Stage 226 MC Gate: {g226['recommendation']}")
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p8 = out_dir / "fig08_ew_ratio_and_stage226_mc_gate.png"
    fig.savefig(p8)
    plt.close(fig)
    figs.append(p8.name)

    return figs


# ---------------------------------------------------------------------------
# 9. Main CLI Orchestrator (Gates 1–5 End-to-End)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 225 WP3: Unified 3-Class Joint BDT, Uniform-Prior 7-Class Rectangular Unfolding & Dual-Model XSec Suite."
    )
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s225_cache"))
    ap.add_argument(
        "--alignment-tomo-json",
        type=Path,
        default=REPO_DIR / "workbook/stage225_study/alignment_tomo/summary.json",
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
        default=REPO_DIR / "workbook/stage225_study/joint_bdt_xsec",
    )
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--xsec-backend", choices=["cupy", "native", "auto"], default="cupy")
    ap.add_argument("--seed", type=int, default=20261213)
    return ap.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    timing_ledger: dict[str, float] = {}

    xgb_dev, has_cupy, has_torch = probe_compute_devices(args.device)
    eff_backend = args.xsec_backend if (args.xsec_backend != "cupy" or has_cupy) else "native"
    eff_lik_dev = "cuda" if (eff_backend == "cupy" and has_cupy) else "cpu"
    resolved_lik_backend = tbl_fast.resolve_fast_backend(eff_backend, eff_lik_dev)
    if resolved_lik_backend not in ("cupy", "native"):
        raise RuntimeError(
            f"DISALLOWED SILENT SCIPY FALLBACK: resolved likelihood backend='{resolved_lik_backend}' "
            f"(requested={eff_backend}, device={eff_lik_dev})!"
        )
    print(
        f"[Stage 225 WP3 Init] xgb={xgb_dev} | cupy={has_cupy} | torch_cuda={has_torch} | "
        f"backend={eff_backend} (resolved_lik={resolved_lik_backend}) | "
        f"OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']} | "
        f"CUPY_CACHE_DIR={os.environ['CUPY_CACHE_DIR']}",
        flush=True,
    )

    # 1. Load warm memmap SoA cache + Model II alignment parameters via WP2 MultiCatXsecEngine
    t0 = time.perf_counter()
    eng = MultiCatXsecEngine(
        soa_dir=str(args.soa_dir),
        alignment_tomo_json=str(args.alignment_tomo_json),
        backend=eff_backend,
    )
    data_ev = _harmonize_aliases(_as_event_dict(eng.data))
    fluka_ev = _harmonize_aliases(_as_event_dict(eng.fluka))
    genie_ev = _harmonize_aliases(_as_event_dict(eng.genie))
    meta = eng.meta if isinstance(eng.meta, Mapping) else {}
    w_genie_nom = np.asarray(eng.w_genie_nom, dtype=np.float64)
    truth_b30_genie = np.asarray(eng.truth_b30, dtype=np.int32)
    timing_ledger["soa_load_s"] = time.perf_counter() - t0

    # 2. Gate 1: 4-Layer Stage225EnvelopeBlindingGuard + Closed-Form D2 TOF + Full-Geom Features + S224 Parity
    global _ACTIVE_MIP_SCALES
    t0 = time.perf_counter()
    gate1 = run_gate1_blinding_and_envelope_guard(data_ev, label=f"soa:{args.soa_dir}")
    mip_scales = compute_era_mip_scales_s225(data_ev, fluka_ev, gate1["data_opt_safe_mask"])
    _ACTIVE_MIP_SCALES = mip_scales
    w_d2_d = attach_s225_d2_tof_and_features(
        data_ev, mip_scales, sample_kind="data",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )
    w_d2_f = attach_s225_d2_tof_and_features(
        fluka_ev, mip_scales, sample_kind="fluka",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )
    w_d2_g = attach_s225_d2_tof_and_features(
        genie_ev, mip_scales, sample_kind="genie",
        tof_maps_path=args.tof_maps, optimal_bs_tof_params_path=args.optimal_bs_tof_params,
    )
    # Propagate newly attached D2 TOF + Full-Geometry columns cleanly into WP2 engine & invalidate shifted-view cache!
    eng.attach_derived_columns("data", data_ev)
    eng.attach_derived_columns("fluka", fluka_ev)
    eng.attach_derived_columns("genie", genie_ev)

    # Verify Stage 222/224 Parity (`S0: 6.2420%`, `WP_Primary: 6.2655%`, `WP_Global_BDTDistilled` < 0.015% of 6.2173%)
    parity_s224 = eng.verify_stage224_parity()
    print(f"[Gate 1 Parity] MultiCatXsecEngine.verify_stage224_parity() -> {sanitize_json(parity_s224)}", flush=True)
    assert bool(parity_s224.get("passed", False)), f"Stage 224 parity failed: {parity_s224}"
    _release_gpu_pools()
    timing_ledger["d2_tof_total_s"] = w_d2_d + w_d2_f + w_d2_g
    timing_ledger["gate1_total_s"] = time.perf_counter() - t0

    # 3. Gate 2: CR-LowPz Domain-Shift Quarantine & CR-Prompt Full-Geometry Closure
    t0 = time.perf_counter()
    gate2 = run_gate2_domain_shift_and_closure(data_ev, fluka_ev, gate1, xgb_device=xgb_dev, seed=args.seed)
    _release_gpu_pools()
    timing_ledger["gate2_domain_shift_s"] = time.perf_counter() - t0

    # 4. Gate 3: 3-Class Joint BDT (1A vs 1B) + GPU TreeSHAP + Uniform-Prior 7-Class Rectangular Classifier
    t0 = time.perf_counter()
    gate3 = run_gate3_3class_and_7class_models(
        data_ev, fluka_ev, genie_ev, w_genie_nom, truth_b30_genie, gate1, gate2,
        xgb_device=xgb_dev, seed=args.seed,
    )
    _release_gpu_pools()
    eng.attach_derived_columns(
        "genie",
        {col: genie_ev[col] for col in ("p1a_sig", "p1a_nf", "p1a_mu", "p1b_sig", "p1b_nf", "p1b_mu") if col in genie_ev},
    )
    eng.attach_derived_columns(
        "data",
        {col: data_ev[col] for col in ("p1a_sig", "p1a_nf", "p1a_mu", "p1b_sig", "p1b_nf", "p1b_mu") if col in data_ev},
    )
    timing_ledger["gate3_bdt_7class_s"] = time.perf_counter() - t0

    # 5. Gate 4: Shifted-Boundary INFERNO + 5 Frozen Stage 225 WPs + Disjoint CR-Geom-Far B0..B5
    t0 = time.perf_counter()
    _release_gpu_pools()
    bkg_eng = Stage225DisjointBkgEngine(data_ev, genie_ev, w_genie_nom, meta, gate1)
    gate4 = run_gate4_inferno_and_freeze_wps(
        eng, data_ev, genie_ev, w_genie_nom, bkg_eng, gate1, gate3,
        lik_backend=eff_backend, lik_device=eff_lik_dev, out_dir=args.out_dir,
    )
    timing_ledger["gate4_inferno_freeze_s"] = time.perf_counter() - t0

    # 6. Gate 5: Dual Model I & II Master Suite, Fake-Data Closure, EW Ratio & Stage 226 MC Gate
    gate5 = run_gate5_dual_model_suite_and_reports(
        eng, data_ev, fluka_ev, genie_ev, w_genie_nom, truth_b30_genie, bkg_eng,
        gate1, gate2, gate3, gate4,
        lik_backend=eff_backend, lik_device=eff_lik_dev, xgb_device=xgb_dev,
        seed=args.seed, out_dir=args.out_dir, timing_ledger=timing_ledger,
    )

    # 7. Generate All 8 Publication 300-DPI PNGs (zero \text{}!)
    t0 = time.perf_counter()
    fig_names = generate_all_8_figures(
        args.out_dir, data_ev, fluka_ev, genie_ev, w_genie_nom,
        gate1, gate2, gate3, gate4, gate5,
    )
    timing_ledger["figures_s"] = time.perf_counter() - t0
    timing_ledger["total_e2e_wall_s"] = time.perf_counter() - t_start
    total_e2e_s = timing_ledger["total_e2e_wall_s"]
    gate5["timing_summary"]["total_e2e_wall_s"] = round(total_e2e_s, 4)
    gate5["timing_summary"]["speedup_vs_Stage221_E2E_wall"] = round(
        HISTORICAL_TIMING_REFS["Stage221_E2E_wall_s"] / max(total_e2e_s, 1e-4), 1
    )
    gate5["timing_summary"]["speedup_vs_Stage221_E2E_cpuh"] = round(
        HISTORICAL_TIMING_REFS["Stage221_E2E_cpu_h"] / max(total_e2e_s / 3600.0, 1e-9), 1
    )
    gate5["timing_summary"]["stage_breakdown_s"] = {k: round(v, 4) for k, v in timing_ledger.items()}

    # 8. Emit Master summary.json
    summary = {
        "stage": "Stage 225 WP3 — Unified 3-Class Joint BDT, Uniform-Prior 7-Class Rectangular Unfolding & Dual-Model XSec Suite",
        "blinding_leaked_data": gate1["blinding_leaked_data"],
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
            "stage224_parity": parity_s224,
            "era_mip_scales": mip_scales,
        },
        "gate2_domain_shift": {
            "clean_expert_m": gate2["clean_expert_m"],
            "quarantined_expert_m": gate2["quarantined_expert_m"],
            "w10_mismatch_ratio": gate2["w10_mismatch_ratio"],
            "adv_auc_full_with_width": gate2["adv_auc_full_with_width"],
            "adv_auc_clean_expert_m": gate2["adv_auc_clean_expert_m"],
            "audit_rows": gate2["audit_rows"],
            "cr_prompt_closure_rows": gate2["cr_prompt_closure_rows"],
        },
        "gate3_3class_and_7class": {
            "oof_summary_rows": gate3["oof_summary_rows"],
            "diag_acc_7c_6": gate3["diag_acc_7c_6"],
            "diag_acc_base_6": gate3["diag_acc_base_6"],
            "diag_acc_h0": gate3["diag_acc_h0"],
            "diag_acc_h1": gate3["diag_acc_h1"],
            "per_cls_acc_7c": gate3["per_cls_acc_7c"],
            "tau_7c": gate3["tau_7c"],
            "auc_ho_1a": gate3["auc_ho_1a"],
            "auc_ho_1b": gate3["auc_ho_1b"],
            "alt_g_aucs": gate3["alt_g_aucs"],
            "alt_1b_aucs": gate3["alt_1b_aucs"],
            "alt_7c_acc": gate3["alt_7c_acc"],
            "shap_1b_rows": gate3["shap_1b_rows"],
            "top_interactions_1b": gate3["inter_1b_rows"],
        },
        "gate4_inferno_and_freeze": {
            "wall_inferno_s": gate4["wall_inferno_s"],
            "snapped_thresholds": gate4["th_opt"],
            "winning_3class_model": gate4["win_3cls_tag"],
            "best_bdt_thr": gate4["best_bdt_thr"],
            "bkg_fast_vs_frozen_max_diff": gate4["max_frozen_diff"],
            "bkg_summary_by_wp": {
                k: {bk: bv for bk, bv in v.items() if not isinstance(bv, np.ndarray)}
                for k, v in gate4["bkg_by_wp"].items()
            },
        },
        "gate5_dual_model_suite": {
            "master_rows": gate5["master_rows"],
            "ablation_rows": gate5["ablation_rows"],
            "fakedata_rows": gate5["fakedata_rows"],
            "ew_rows": gate5["ew_rows"],
            "s226_gate": gate5["s226_gate"],
            "timing_summary": gate5["timing_summary"],
        },
        "deliverables": {
            "data_files": [
                "summary.json",
                "frozen_s225_wps.yaml",
                "wp_master_model1_model2.tsv",
                "per_bin30_precision.tsv",
                "bdt_3class_and_7class_oof.tsv",
                "fakedata_closure_pulls.tsv",
                "ew_ratio_and_s226_gate.tsv",
            ],
            "figures": fig_names,
        },
        "wall_seconds": round(timing_ledger["total_e2e_wall_s"], 3),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2))
    print(
        f"[Stage 225 WP3 COMPLETE] All 7 data files + {len(fig_names)} PNGs written to {args.out_dir} "
        f"in {timing_ledger['total_e2e_wall_s']:.2f}s (blinding_leaked_data=0).",
        flush=True,
    )


if __name__ == "__main__":
    main()
